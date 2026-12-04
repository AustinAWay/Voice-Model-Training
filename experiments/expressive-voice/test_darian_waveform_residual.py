import unittest

import torch
from torch.nn import functional as F

from darian_waveform_residual import WaveformResidual


class ResidualTests(unittest.TestCase):
    def test_zero_start_and_independence_from_batch_padding(self):
        torch.manual_seed(73)
        net = WaveformResidual(8, 64)
        hidden = torch.randn(1, 5, 8)
        hz = torch.full((1, 5), 180.)
        wave = torch.randn(1, 320) * 0.1
        lengths = torch.tensor([5])
        self.assertTrue(torch.equal(net(wave, hidden, hz, lengths), wave))
        with torch.no_grad():
            net.output.weight.normal_(std=.02)
        small = net(wave, hidden, hz, lengths)
        padded = net(F.pad(wave, (0, 192)), F.pad(hidden, (0, 0, 0, 3)), F.pad(hz, (0, 3)), lengths)
        torch.testing.assert_close(small, padded[:, :320], rtol=1e-5, atol=1e-6)
        self.assertEqual(float(padded[:, 320:].detach().abs().sum()), 0.)
