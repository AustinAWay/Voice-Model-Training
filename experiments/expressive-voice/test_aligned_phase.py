import unittest

import torch
from fit_aligned_phase import FFT, HOP, join_frames, targets


class PulseAlignmentTest(unittest.TestCase):
    def test_rejoining_aligned_voiced_frames_preserves_pitch_and_level(self):
        # A period that does not divide the hop exposes a join locked to frame boundaries.
        samples = torch.arange(HOP * 64)
        wave = (2 * torch.pi * samples / 109).cos()
        phase, amplitude = targets(wave, torch.hann_window(FFT))
        output = join_frames(amplitude, phase)
        self.assertEqual(output.shape, wave.shape)
        body = output[FFT:-FFT]
        peak = torch.fft.rfft(body * torch.hann_window(len(body))).abs().argmax().item()
        self.assertLess(abs(peak - len(body) / 109), 2)
        self.assertGreater(float(body.square().mean()), .35)
