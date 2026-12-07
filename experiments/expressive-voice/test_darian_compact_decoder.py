import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
import torch


class CompactDecoderTest(unittest.TestCase):
    def module(self):
        self.assertIsNotNone(importlib.util.find_spec('darian_compact_decoder'), 'Compact decoder is not implemented')
        import darian_compact_decoder
        return darian_compact_decoder

    def test_features_produce_exact_24khz_sample_lengths(self):
        torch.manual_seed(73)
        m = self.module().CompactDecoder().eval()
        for frames in (1, 17, 65):
            with self.subTest(frames=frames):
                y = m(torch.randn(2, frames, 80) - 5)
                self.assertEqual(y.shape, (2, frames * 256))
                self.assertTrue(torch.isfinite(y).all())

    def test_decoder_stays_under_reserved_parameter_budget(self):
        n = sum(p.numel() for p in self.module().CompactDecoder().parameters())
        self.assertLessEqual(n, 800_000)
        self.assertGreater(n, 500_000)

    def test_waveform_loss_reaches_the_learned_generator(self):
        m = self.module().CompactDecoder()
        y = m(torch.randn(1, 32, 80) - 5)
        y.square().mean().backward()
        for name, p in m.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all(), name)
        self.assertGreater(float(m.output.weight.grad.abs().sum()), 0)

    def test_checkpoint_runs_without_importing_vocos(self):
        mod = self.module(); m = mod.CompactDecoder().eval()
        x = torch.randn(1, 20, 80) - 5
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / 'decoder.pt'
            torch.save({'config': m.config, 'model': m.state_dict(), 'input': x, 'expected': m(x).detach()}, p)
            code = '''import builtins,sys,torch
original=builtins.__import__
def blocked(name,*a,**k):
 if name.startswith('vocos'): raise AssertionError('Vocos required at inference')
 return original(name,*a,**k)
builtins.__import__=blocked
from darian_compact_decoder import CompactDecoder
s=torch.load(sys.argv[1],weights_only=True);m=CompactDecoder(**s['config']).eval();m.load_state_dict(s['model'])
torch.testing.assert_close(m(s['input']),s['expected'],atol=1e-6,rtol=1e-5)
'''
            result = subprocess.run([sys.executable, '-c', code, str(p)], cwd=Path(__file__).parent, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)




class PhaseOnlyTest(unittest.TestCase):
    def make_model(self):
        from darian_compact_decoder import CompactDecoder
        self.assertIn('phase_channels', __import__('inspect').signature(CompactDecoder).parameters,
                      'Phase-only branch is not implemented')
        return CompactDecoder(phase_channels=28)

    def test_phase_training_changes_only_phase_predictions(self):
        torch.manual_seed(73);m=self.make_model()
        x=torch.randn(1,24,80)-5
        with torch.no_grad():before_mag,before_phase=m.spectra(x)
        m.enable_phase_training()
        optimizer=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=.001,weight_decay=0)
        before=m.magnitude_fingerprint()
        for _ in range(3):
            optimizer.zero_grad();mag,phase=m.spectra(x)
            # Include a magnitude term to prove the freeze survives pressure to change it.
            loss=(phase-1).square().mean()+mag.square().mean()
            loss.backward();optimizer.step()
        after_mag,after_phase=m.spectra(x)
        torch.testing.assert_close(before_mag,after_mag,atol=0,rtol=0)
        self.assertEqual(before,m.magnitude_fingerprint())
        self.assertGreater(float((after_phase-before_phase).detach().abs().mean()),1e-4)
        self.assertLessEqual(sum(p.numel() for p in m.parameters()),800000)

    def test_zero_residual_starts_at_the_exact_parent_output(self):
        from darian_compact_decoder import CompactDecoder
        base=CompactDecoder().eval();child=self.make_model().eval()
        missing,unexpected=child.load_state_dict(base.state_dict(),strict=False)
        self.assertFalse(unexpected)
        self.assertTrue(all(k.startswith('phase_adapter.') for k in missing))
        x=torch.randn(1,30,80)-5
        with torch.no_grad():
            for a,b in zip(base.spectra(x),child.spectra(x)):
                torch.testing.assert_close(a,b,atol=0,rtol=0)


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
