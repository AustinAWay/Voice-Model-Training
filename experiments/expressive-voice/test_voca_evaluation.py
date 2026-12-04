import unittest
from unittest.mock import patch

import numpy as np

from compare_continuity import measure
from evaluate_darian_voca import spectral_profile


class SpeechMeasurementTests(unittest.TestCase):
    def test_unvoiced_render_keeps_duration_without_inventing_pitch(self):
        audio = np.random.default_rng(42).normal(size=16000)
        with patch("compare_continuity.world.stonemask", return_value=np.zeros(101)):
            summary, contour = measure(audio)
        self.assertAlmostEqual(summary["active_span_s"], 1.)
        self.assertIsNone(summary["pitch_span_semitones"])
        self.assertIsNone(contour)

    def test_spectral_profile_ignores_gain_and_detects_lowpass_filter(self):
        noise = np.random.default_rng(42).normal(size=16000)
        np.testing.assert_allclose(spectral_profile(noise), spectral_profile(noise * .1), atol=1e-5)
        filtered = np.convolve(noise, np.ones(16) / 16, mode="same")
        self.assertGreater(np.abs(spectral_profile(filtered) - spectral_profile(noise)).mean(), 1.)


if __name__ == "__main__":
    unittest.main()
