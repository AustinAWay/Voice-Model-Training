import unittest
import torch
from darian_compact_decoder import CompactDecoder
from darian_phase_clock import PhaseClockDecoder,continuity_losses,wrapped_l1


class PhaseClockTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9)
        torch.set_num_threads(2)
        self.parent = CompactDecoder().eval()
        self.model = PhaseClockDecoder(self.parent.config).eval()
        self.model.magnitude.load_compact(self.parent.state_dict())
        self.mel = torch.randn(1,40,80)-5

    def test_magnitudes_identical_and_budget_smaller(self):
        with torch.no_grad():
            expected,_ = self.parent.spectra(self.mel)
            actual,_ = self.model.spectra(self.mel)
        torch.testing.assert_close(actual,expected,atol=0,rtol=0)
        self.assertEqual(sum(p.numel() for p in self.model.parameters()),736323)
        self.assertEqual(sum(p.numel() for p in self.model.phase.parameters()),59202)

    def test_state_preserves_phase_across_chunks(self):
        torch.nn.init.normal_(self.model.phase.advance.weight,std=.03)
        torch.nn.init.normal_(self.model.phase.initial.weight,std=.03)
        mag = self.model.magnitude(self.mel)
        mel = torch.cat((self.mel,self.mel[:,-1:]),1)
        full,_ = self.model.phase(mag,mel)
        first,state = self.model.phase(mag[:,:,:17],mel[:,:17])
        rest,_ = self.model.phase(mag[:,:,17:],mel[:,17:],state)
        joined = torch.cat((first,rest),2)
        torch.testing.assert_close(full.sin(),joined.sin(),atol=1e-5,rtol=1e-5)
        torch.testing.assert_close(full.cos(),joined.cos(),atol=1e-5,rtol=1e-5)

    def test_expanded_generator_preserves_initial_output_and_frozen_magnitude(self):
        expanded=PhaseClockDecoder(self.parent.config,phase_hidden=256).eval()
        expanded.magnitude.load_compact(self.parent.state_dict())
        with torch.no_grad():
            small_mag,small_phase=self.model.spectra(self.mel)
            large_mag,large_phase=expanded.spectra(self.mel)
        torch.testing.assert_close(small_mag,large_mag,atol=0,rtol=0)
        torch.testing.assert_close(small_phase,large_phase,atol=0,rtol=0)
        self.assertEqual(sum(p.numel() for p in expanded.phase.parameters()),810498)
        self.assertEqual(sum(p.numel() for p in expanded.parameters()),1487619)

    def test_update_trains_phase_without_changing_magnitude(self):
        before = {k:v.clone() for k,v in self.model.magnitude.state_dict().items()}
        optimizer = torch.optim.AdamW(self.model.phase.parameters(),lr=.001)
        mag,phase = self.model.spectra(self.mel)
        target = torch.randn_like(phase)
        a,b = continuity_losses(phase,target,mag.exp())
        loss = a+b+self.model.render(mag,phase).square().mean()
        loss.backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().max()>0 for p in self.model.phase.parameters()))
        optimizer.step()
        for name,value in self.model.magnitude.state_dict().items():
            torch.testing.assert_close(value,before[name],atol=0,rtol=0)

    def test_wrapping_does_not_create_artificial_error(self):
        x = torch.randn(4,10)
        self.assertLess(float(wrapped_l1(x,x+2*torch.pi,torch.ones_like(x))),1e-6)


if __name__=='__main__':
    unittest.main()
