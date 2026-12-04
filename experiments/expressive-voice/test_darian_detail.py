import unittest
from types import SimpleNamespace

import torch
from torch import nn
from darian_detail import DetailFilter
from darian_pulse import smooth_oscillator_pitch


class FixedWave(nn.Module):
    def forward(self, hidden, f0, lengths, noise=None, phase=None):
        return noise


class DetailTest(unittest.TestCase):
    def test_neutral_and_padded_synthesis(self):
        torch.manual_seed(145)
        filt = DetailFilter(FixedWave(), 24000)
        x = torch.randn(2, 4096)
        x[1, 2048:] = 0
        h = torch.zeros(2, 16, 4)
        f = torch.full((2, 16), 120.)
        n = torch.tensor([16, 8])
        neutral = filt(h, f, n, noise=x)
        torch.testing.assert_close(x, neutral, atol=2e-6, rtol=1e-5)
        filt.scales.normal_(std=.15)
        changed = filt(h, f, n, noise=x)
        single = filt(h[1:, :8], f[1:, :8], n[1:], noise=x[1:, :2048])
        torch.testing.assert_close(changed[1, :2048], single[0])
        self.assertFalse(changed[1, 2048:].any())
        self.assertGreater((changed - neutral).abs().mean().item(), .01)

    def test_oscillator_smoothing_respects_jumps_and_padding(self):
        f0 = torch.tensor([[120., 120., 127., 120., 120., 240., 240., 480.]])
        bounds = SimpleNamespace(f0_min=50, f0_max=600)
        y = smooth_oscillator_pitch(f0, torch.tensor([7]), .3, bounds)
        self.assertLess(y[0, 2], 127.)
        self.assertGreater(y[0, 2], 120.)
        torch.testing.assert_close(y[0, 5:], torch.full((3,), 240.))


if __name__ == "__main__":
    unittest.main()
