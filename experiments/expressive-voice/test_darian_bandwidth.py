import unittest

import numpy as np
import torch
from scipy.signal import resample_poly

from learn_bandwidth import Bandwidth, extend


class BandwidthOutput(unittest.TestCase):
    def test_resamples_odd_length_and_retains_low_tone(self):
        torch.manual_seed(35)
        model = Bandwidth().eval()
        with torch.no_grad():
            for value in model.parameters():
                value.zero_()
            model.target_mean.fill_(-30)
        narrow = 0.1 * np.sin(np.arange(1001) * 2 * np.pi * 200 / 16000)
        actual = extend(model, narrow)
        expected = resample_poly(narrow, 3, 2)
        self.assertEqual(actual.shape, expected.shape)
        self.assertTrue(np.isfinite(actual).all())
        self.assertLess(
            abs(np.vdot(actual - expected, expected)) / np.vdot(expected, expected),
            0.01,
        )
        np.testing.assert_array_equal(actual, extend(model, narrow))

    def test_silent_input_stays_silent_at_pcm_precision(self):
        actual = extend(Bandwidth().eval(), np.zeros(8000))
        self.assertFalse(np.any((actual * 32767).round().astype("int16")))


if __name__ == "__main__":
    unittest.main()
