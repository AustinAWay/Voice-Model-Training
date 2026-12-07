import unittest
import torch
from render_root_cause import analyze, interventions


class RecordingOracleTest(unittest.TestCase):
    def test_endpoints_and_component_identity(self):
        torch.manual_seed(4)
        real = torch.randn(1, 8192) * .1
        own = torch.randn(1, 8192) * .07
        waves, spectra = interventions(real, own)
        torch.testing.assert_close(waves['1'], real, atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(waves['2'], own, atol=2e-6, rtol=2e-5)
        r, o = analyze(real), analyze(own)
        torch.testing.assert_close(spectra['3'].abs(), o.abs())
        torch.testing.assert_close(spectra['4'].abs(), r.abs())
        torch.testing.assert_close(spectra['3']/spectra['3'].abs(), r/r.abs(), atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(spectra['4']/spectra['4'].abs(), o/o.abs(), atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(spectra['5'][:, :50], r[:, :50])
        torch.testing.assert_close(spectra['5'][:, 80:], o[:, 80:])
        torch.testing.assert_close(spectra['6'][:, :50], o[:, :50])
        torch.testing.assert_close(spectra['6'][:, 80:], r[:, 80:])
        torch.testing.assert_close(spectra['5']+spectra['6'], r+o)
        for wave in waves.values():
            self.assertEqual(wave.shape, real.shape)
            self.assertTrue(torch.isfinite(wave).all())

    def test_identical_sources_cannot_introduce_artifacts(self):
        torch.manual_seed(5)
        wave = torch.randn(1, 8192) * .1
        waves, _ = interventions(wave, wave)
        for result in waves.values():
            torch.testing.assert_close(result, wave, atol=2e-6, rtol=2e-5)


if __name__ == '__main__':
    unittest.main()
