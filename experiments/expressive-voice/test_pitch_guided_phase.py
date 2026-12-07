import importlib.util
import unittest
import torch


class PitchClockTest(unittest.TestCase):
    def module(self):
        self.assertIsNotNone(importlib.util.find_spec('pitch_guided_phase'),'Pitch-guided phase is not implemented')
        import pitch_guided_phase
        return pitch_guided_phase

    def test_constant_pitch_has_the_expected_period(self):
        mod=self.module()
        for hz,lag in [(200,120),(250,96)]:
            f0=torch.full((1,40),float(hz));v=torch.ones_like(f0)
            wave=mod.excitation(f0,v,noise_level=0)[0]
            a,b=wave[1024:-1024-lag],wave[1024+lag:-1024]
            correlation=(a*b).sum()/(a.square().sum()*b.square().sum()).sqrt()
            self.assertGreater(float(correlation),.999)

    def test_voiceless_noise_does_not_depend_on_pitch(self):
        mod=self.module();f0=torch.full((1,30),150.);v=torch.zeros_like(f0)
        torch.testing.assert_close(mod.excitation(f0,v),mod.excitation(f0*2,v),atol=0,rtol=0)

    def test_prefix_clock_keeps_its_phase_across_frames(self):
        mod=self.module();f0=torch.linspace(140,230,80)[None];v=torch.ones_like(f0)
        full=mod.excitation(f0,v,noise_level=0)
        part=mod.excitation(f0[:,:40],v[:,:40],noise_level=0)
        torch.testing.assert_close(full[:,:39*256],part[:,:39*256],atol=0,rtol=0)

    def test_guidance_is_finite_and_differentiable(self):
        mod=self.module();f0=torch.full((1,30),170.,requires_grad=True);v=torch.ones_like(f0)
        mag=torch.randn(1,513,31)*.1-2
        phase=mod.guided_phase(mag,f0,v)
        self.assertEqual(phase.shape,mag.shape);self.assertTrue(torch.isfinite(phase).all())
        phase.sin().square().mean().backward()
        self.assertTrue(torch.isfinite(f0.grad).all());self.assertGreater(float(f0.grad.abs().sum()),0)

    def test_flat_envelope_has_no_filter_phase(self):
        phase=self.module().envelope_phase(torch.full((1,513,20),-2.))
        torch.testing.assert_close(phase,torch.zeros_like(phase),atol=1e-6,rtol=0)


if __name__=='__main__':
    torch.set_num_threads(2);unittest.main()
