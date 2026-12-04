"""Regression checks for alignment-preserving training crops."""
import unittest

import numpy as np
import torch
from tiny_voca.config import Config
from tiny_voca.model import TinyVoca

from fit_darian_windows import window_batch


class FixedStart:
    def __init__(self, start):
        self.start = start

    def integers(self, high):
        assert self.start < high
        return self.start


class OneReading(list):
    config = Config()


class WindowTests(unittest.TestCase):
    def test_crop_retains_full_phone_position_and_text(self):
        c = Config(channels=8, heads=1, feedforward=16, encoder_layers=1,
                   prosody_layers=1, acoustic_layers=1, predictor_channels=8)
        model = TinyVoca(c).eval()
        durations = torch.tensor([0, 3, 0, 5, 2])
        length = int(durations.sum())
        row = dict(tokens=torch.tensor([1, 18, 3, 20, 2]), stress=torch.tensor([0, 0, 0, 1, 0]),
                   speaker=0, durations=durations, pitch_trusted=torch.ones(length),
                   mel=torch.zeros(length, c.n_mels), prosody=torch.zeros(length, 3),
                   wave=torch.arange(length * c.hop).float())
        batch = window_batch(OneReading([row]), [0], 5, 7, FixedStart(2), "cpu")
        hidden, token_mask = model.encode(batch["tokens"], batch["stress"], batch["token_length"], batch["speaker"])
        full, _, _ = model.expand(hidden, batch["durations"], token_mask, batch["speaker"])
        cropped = hidden[0, batch["owner"][0]] + model.frame_position(batch["position"][0]) + model.frame_voices.weight[0]
        torch.testing.assert_close(cropped, full[0, 2:7])
        torch.testing.assert_close(batch["wave"][0], row["wave"][2*c.hop:7*c.hop])
        context = window_batch(OneReading([row]), [0], 5, 7, FixedStart(2), "cpu", full_context=True)
        self.assertEqual(context["context_length"].item(), length)
        self.assertEqual(context["window_start"].item(), 2)
        torch.testing.assert_close(context["owner"][:, 2:7], batch["owner"])
        torch.testing.assert_close(context["position"][:, 2:7], batch["position"])
        torch.testing.assert_close(context["prosody"][0, :length], row["prosody"])
        torch.testing.assert_close(context["mel"], batch["mel"])
        torch.testing.assert_close(context["wave"], batch["wave"])
        padded = window_batch(OneReading([row]), [0], 16, 7, np.random.default_rng(1), "cpu")
        self.assertEqual(padded["frame_length"].item(), length)
        self.assertEqual(float(padded["wave"][0, length*c.hop:].abs().sum()), 0.)


if __name__ == "__main__":
    unittest.main()
