import unittest
import torch
from darian_compact_decoder import CompactDecoder
from refine_decoder_phase import refine_phase


class PhaseRefinementTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(21)
        self.model = CompactDecoder(channels=8, hidden=16, layers=1)
        self.wave = torch.randn(2,8192)*.02
        self.spectrum = torch.stft(self.wave,1024,256,window=self.model.window,
                                   center=True,pad_mode='constant',return_complex=True)
        self.logmag = self.spectrum.abs().clamp_min(1e-12).log()

    def test_an_already_correct_phase_preserves_the_waveform(self):
        actual, _, errors = refine_phase(self.model,self.logmag,self.spectrum.angle(),16)
        torch.testing.assert_close(actual,self.wave,atol=1e-6,rtol=1e-4)
        self.assertLess(errors[-1],1e-5)

    def test_fixed_magnitude_reconstruction_improves_without_reference_phase(self):
        initial = torch.rand_like(self.logmag)*6.283185-3.1415925
        before = self.logmag.clone()
        wave, phase, errors = refine_phase(self.model,self.logmag,initial,64)
        self.assertLess(errors[-1],errors[0]*.5)
        torch.testing.assert_close(before,self.logmag,atol=0,rtol=0)
        again, again_phase, _ = refine_phase(self.model,self.logmag,initial,64)
        torch.testing.assert_close(wave,again,atol=0,rtol=0)
        torch.testing.assert_close(phase,again_phase,atol=0,rtol=0)


if __name__=='__main__':
    unittest.main()
