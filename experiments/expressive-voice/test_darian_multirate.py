"""CPU regressions for the compact acoustic and subframe decoder."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from tiny_voca.config import Config
from tiny_voca.model import SourceFilter, TinyVoca
from tiny_voca.train import TrainingSystem

from calibrate_multirate import calibrate, export, render_window
from darian_cycle_loss import cycle_loss
from darian_multirate import RANK, SubframeFilter, convert, load_export
from fit_darian_windows import objective, window_batch


class MultirateTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(72)
        self.c = Config(
            channels=96,
            feedforward=144,
            encoder_layers=1,
            prosody_layers=1,
            acoustic_layers=1,
            predictor_channels=32,
        )

    def test_deployment_budget_including_full_dizione(self):
        config = Config(speakers=tuple(map(str, range(11))), feedforward=632)
        model = convert(TinyVoca(config))
        count = sum(p.numel() for p in model.parameters())
        self.assertLess(count + 458682 + 3044, 4_200_000)

    def test_zero_detail_keeps_native_filter_and_trained_padding_is_inaudible(self):
        decoder = SubframeFilter(self.c).eval()
        parent = SourceFilter(self.c)
        with torch.no_grad():
            parent.harmonic.weight.normal_(std=0.01)
            parent.noise.weight.normal_(std=0.01)
        decoder.harmonic, decoder.noise = parent.harmonic, parent.noise
        state, f0 = torch.randn(2, 11, 96), torch.rand(2, 11) * 220 + 95
        noise = torch.randn(2, 11 * 256)
        args = (state, f0, torch.tensor([4, 11]), noise)
        torch.testing.assert_close(decoder(*args), parent(*args), atol=1e-6, rtol=1e-5)
        with torch.no_grad():
            decoder.detail[-1].weight.normal_(std=0.02)
        wave = decoder(*args)
        self.assertFalse(torch.equal(wave, parent(*args)))
        self.assertEqual(wave.shape, (2, 2816))
        self.assertFalse(wave[0, 1024:].any())
        alone = decoder(state[:1, :4], f0[:1, :4], args[2][:1], noise[:1, :1024])
        torch.testing.assert_close(wave[:1, :1024], alone, atol=3e-6, rtol=1e-4)

    def test_calibrate_and_reload_preserves_timing_and_seed(self):
        model = TinyVoca(self.c).eval()
        tokens = torch.full((1, 24), 20)
        inputs = (tokens, torch.zeros_like(tokens), torch.tensor([24]), torch.tensor([0]))
        with torch.no_grad():
            model.duration.out.weight.zero_()
            model.duration.out.bias.fill_(1.6)
        _, _, base = model.synthesize(*inputs)
        row = {"tokens": tokens[0].tolist(), "stress": [0] * 24, "speaker": "F2"}
        calibrate(model, [row])
        wave, lengths, meta = model.synthesize(*inputs, seed=5)
        self.assertTrue(torch.equal(meta["durations"], base["durations"]))
        self.assertTrue(torch.equal(meta["prosody"], base["prosody"]))
        self.assertEqual(wave.shape[1], lengths.item())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.pt"
            export(model, path, 1, "test")
            saved = torch.load(path, weights_only=True)
            restored = load_export(saved)
            self.assertTrue(torch.equal(wave, restored.synthesize(*inputs, seed=5)[0]))
            self.assertFalse(torch.equal(wave, restored.synthesize(*inputs, seed=6)[0]))
            saved["rank"] = RANK + 1
            with self.assertRaises(ValueError):
                load_export(saved)

    def test_aligned_training_step_and_crop(self):
        system = TrainingSystem(self.c)
        system.model = convert(system.model)
        system.multirate = True

        class Readings(list):
            config = self.c

        data = Readings()
        for n in (40, 8):
            data.append(
                {
                    "tokens": torch.tensor([1, 20, 2]),
                    "stress": torch.tensor([0, 1, 0]),
                    "speaker": 0,
                    "durations": torch.tensor([0, n, 0]),
                    "pitch_trusted": torch.ones(n),
                    "mel": torch.randn(n, 80),
                    "prosody": torch.tensor([[0.0, 1.0, 0.0]]).repeat(n, 1),
                    "wave": torch.randn(n * 256) * 0.1,
                }
            )
        b = window_batch(data, [0, 1], 16, 3, np.random.default_rng(123), "cpu", full_context=True)
        b["window_start"][0] = 20
        loss, _, wave, _ = objective(system, b, 0.5)
        loss.backward()
        self.assertEqual(wave.shape, b["wave"].shape)
        self.assertFalse(wave[1, 8 * 256 :].any())
        for p in system.parameters():
            self.assertIsNotNone(p.grad)
            self.assertTrue(torch.isfinite(p.grad).all())
        self.assertGreater(system.model.vocoder.detail[-1].weight.grad.norm().item(), 0)
        self.assertGreater(system.model.acoustic_stack.blocks[0].project[0].weight.grad.norm().item(), 0)

    @torch.no_grad()
    def test_training_window_matches_full_render_with_shared_excitation(self):
        model = convert(TinyVoca(self.c)).eval()
        model.vocoder.detail[-1].weight.normal_(std=0.01)
        state = torch.randn(1, 64, 96)
        # Exactly two cycles per hop keeps phase fixed at every crop start.
        hz = torch.full((1, 64), 187.5)
        noise = torch.randn(1, 64 * 256)
        lengths = torch.tensor([64])
        full = model.vocoder(state, hz, lengths, noise=noise)
        for start in (0, 5, 24, 48):
            batch = {
                "window_start": torch.tensor([start]),
                "context_length": lengths,
                "mel": torch.zeros(1, 16, 80),
            }
            offset = max(start - 10, 0) * 256
            chunk = torch.nn.functional.pad(noise[:, offset:], (0, 36 * 256))[:, : 36 * 256]
            with patch("torch.randn", return_value=chunk):
                result = render_window(model, state, hz, batch, torch.zeros(1))
            torch.testing.assert_close(
                result, full[:, start * 256 : (start + 16) * 256], atol=1e-5, rtol=1e-4
            )

    def test_private_screen_requires_matching_style_order(self):
        from types import SimpleNamespace

        from check_private_darian import multirate_voice

        model = convert(TinyVoca(self.c))
        voice = SimpleNamespace(model=TinyVoca(self.c), direct=True, pronunciation=torch.nn.Linear(1, 1))
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("check_private_darian.Voice", return_value=voice),
        ):
            path = Path(directory) / "voice.pt"
            export(model, path, 1, "fixture")
            screened = multirate_voice(Path(directory), path)
            self.assertIsInstance(screened.model.vocoder, SubframeFilter)
            voice.model = TinyVoca(Config(speakers=tuple(reversed(self.c.speakers))))
            with self.assertRaisesRegex(ValueError, "style IDs"):
                multirate_voice(Path(directory), path)

    def test_cycle_loss_is_polarity_invariant_and_ignores_untrusted_pitch(self):
        w = torch.randn(2, 4096, requires_grad=True)
        f0 = torch.full((2, 16), 175.0)
        lengths = torch.tensor([16, 10])

        def loss(ref, mask):
            return cycle_loss(w, ref, f0, mask, lengths, self.c)

        self.assertLess(loss(-w.detach(), torch.ones_like(f0)).item(), 1e-8)
        self.assertEqual(loss(torch.randn_like(w), torch.zeros_like(f0)).item(), 0.0)
        loss(torch.randn_like(w), torch.ones_like(f0)).backward()
        self.assertTrue(torch.isfinite(w.grad).all())
        self.assertGreater(w.grad.norm().item(), 0)
        self.assertFalse(w.grad[1, 2560:].any())
