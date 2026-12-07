import unittest
import torch
from darian_compact_decoder import CompactDecoder
from widen_darian_decoder import widen_decoder


class WideningTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)

    def test_integer_expansion_preserves_initial_spectra_and_wave(self):
        torch.manual_seed(7);parent=CompactDecoder(channels=8,hidden=16,layers=2).eval()
        with torch.no_grad():
            parent.output.weight.normal_(std=.1)
            parent.norm.weight.uniform_(.8,1.2);parent.norm.bias.normal_(std=.1)
        x=torch.randn(2,45,80)-5
        original={k:v.clone() for k,v in parent.state_dict().items()}
        with torch.no_grad():
            a,b=parent.spectra(x);wave=parent(x)
            for factor in (2,3):
                wider=widen_decoder(parent,factor).eval();c,d=wider.spectra(x)
                torch.testing.assert_close(c,a,atol=2e-6,rtol=1e-5)
                torch.testing.assert_close(d,b,atol=2e-6,rtol=1e-5)
                torch.testing.assert_close(wider(x),wave,atol=2e-6,rtol=1e-4)
                self.assertGreater(sum(p.numel() for p in wider.parameters()),sum(p.numel() for p in parent.parameters()))
        for key,value in original.items():torch.testing.assert_close(parent.state_dict()[key],value,atol=0,rtol=0)

    def test_replicated_channels_can_diverge_under_training(self):
        torch.manual_seed(3);parent=CompactDecoder(channels=8,hidden=16,layers=2)
        wider=widen_decoder(parent,2);x=torch.randn(2,40,80)-5
        optimizer=torch.optim.AdamW(wider.parameters(),lr=.001)
        before=wider.input.weight.detach().clone()
        wider(x).square().mean().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in wider.parameters()))
        optimizer.step()
        self.assertFalse(torch.equal(before,wider.input.weight))
        self.assertGreater(float((wider.input.weight[:8]-wider.input.weight[8:]).detach().abs().max()),1e-7)

    def test_rejects_unsupported_expansions(self):
        parent=CompactDecoder(channels=8,hidden=16,layers=1)
        with self.assertRaises(ValueError):widen_decoder(parent,4)
        with self.assertRaises(ValueError):widen_decoder(parent,2,noise_fraction=0)
        with self.assertRaises(ValueError):widen_decoder(CompactDecoder(channels=8,hidden=16,layers=1,phase_channels=2),2)


if __name__=='__main__':unittest.main()
