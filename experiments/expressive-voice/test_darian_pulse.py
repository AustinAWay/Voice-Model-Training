import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from tiny_voca.config import Config
from tiny_voca.model import SourceFilter

from darian_pulse import PulseVocoder
from fit_darian_pulse import fit


class PulseTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(37)
        torch.set_num_threads(1)
        self.c = Config(channels=16, heads=2)
        source = SourceFilter(self.c).requires_grad_(False)
        self.vocoder = PulseVocoder(source)
        self.hidden = torch.randn(2, 17, 16)
        self.pitch = torch.linspace(95, 310, 17).expand(2, -1)
        self.lengths = torch.tensor([17, 10])
        self.noise = torch.randn(2, 17 * self.c.hop)
        self.phase = torch.tensor([0.4, 2.1])

    def render(self, vocoder):
        return vocoder(self.hidden, self.pitch, self.lengths, self.noise, self.phase)

    def test_pulse_shape_and_padding(self):
        native = self.render(self.vocoder.source)
        torch.testing.assert_close(self.render(self.vocoder), native, rtol=0, atol=0)
        with torch.no_grad():
            self.vocoder.pulse.controls[-1].bias.fill_(0.25)
        changed = self.render(self.vocoder)
        self.assertGreater((changed - native).abs().max().item(), 0.01)
        size = 10 * self.c.hop
        alone = self.vocoder(self.hidden[1:, :10], self.pitch[1:, :10], self.lengths[1:],
                             self.noise[1:, :size], self.phase[1:])
        torch.testing.assert_close(changed[1, :size], alone[0], atol=1e-6, rtol=1e-5)
        self.assertFalse(changed[1, size:].any())
        changed.square().mean().backward()
        self.assertTrue(all(p.grad is None for p in self.vocoder.source.parameters()))
        self.assertGreater(self.vocoder.pulse.controls[-1].weight.grad.abs().sum().item(), 0)

    def test_restart_replays_sampling_without_optimizer_updates(self):
        class FakeDataset(list):
            rows = [{"id": "six-1"}, {"id": "chapter-1"}]

        ds = FakeDataset([dict(hidden=self.hidden[i], frequency=self.pitch[i], target=self.noise[i])
                          for i in range(2)])
        model = SimpleNamespace(config=self.c, vocoder=self.vocoder)
        recipe = {"parent": "test"}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = SimpleNamespace(output=root, parent=root / "base.pt", steps=2, save_every=1,
                                   batch=2, frames=16, learning_rate=.0005, seed=9)
            torch.save({}, args.parent)
            with patch("fit_darian_pulse.example", side_effect=lambda model, item: item), \
                 patch.object(torch.optim.AdamW, "step", autospec=True) as update:
                fit(args, model, ds, recipe)
                state = torch.load(root / "last.pt", weights_only=True)
                args.output = root / "split"
                args.output.mkdir()
                args.steps = 1
                fit(args, model, ds, recipe)
                args.steps = 2
                fit(args, model, ds, recipe)
                resumed = torch.load(args.output / "last.pt", weights_only=True)
                self.assertEqual(update.call_count, 4)
                self.assertEqual(resumed["step"], 2)
                self.assertEqual(state["rng"], resumed["rng"])
                self.assertTrue(torch.equal(state["torch_rng"], resumed["torch_rng"]))
                with self.assertRaisesRegex(ValueError, "settings differ"):
                    fit(args, model, ds, {"parent": "another"})
                exported = torch.load(args.output / "voice-00002.pt", weights_only=True)
                self.assertEqual(exported["pulse_parent"], "test")
                self.assertEqual(exported["pulse_step"], 2)


if __name__ == "__main__":
    unittest.main()
