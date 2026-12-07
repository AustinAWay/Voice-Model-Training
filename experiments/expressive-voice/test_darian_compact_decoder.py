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


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
