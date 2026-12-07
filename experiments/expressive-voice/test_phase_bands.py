import unittest
import torch
from render_phase_bands import phase_spectra
from render_root_cause import analyze, synthesize


class PhaseBandsTest(unittest.TestCase):
    def test_magnitudes_fixed_and_phase_sources_correct(self):
        torch.manual_seed(8)
        real, own = torch.randn(2,8192), torch.randn(2,8192)
        r, o = analyze(real), analyze(own)
        spectra = phase_spectra(real, own)
        unit = lambda x: x/x.abs()
        for z in spectra.values():
            torch.testing.assert_close(z.abs(), o.abs())
        torch.testing.assert_close(unit(spectra['7'][:,:50]), unit(r[:,:50]), atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(unit(spectra['7'][:,80:]), unit(o[:,80:]), atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(unit(spectra['8'][:,:50]), unit(o[:,:50]), atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(unit(spectra['8'][:,80:]), unit(r[:,80:]), atol=1e-6, rtol=1e-5)

    def test_identical_input_unchanged(self):
        wave = torch.randn(1,8192)
        for z in phase_spectra(wave,wave).values():
            torch.testing.assert_close(synthesize(z,8192), wave, atol=2e-6, rtol=2e-5)


if __name__ == '__main__':
    unittest.main()
