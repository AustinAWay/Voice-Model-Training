import importlib.util
import random
import tempfile
import unittest
from pathlib import Path
import torch
from darian_compact_decoder import CompactDecoder


class RecoveryTest(unittest.TestCase):
    def module(self):
        self.assertIsNotNone(importlib.util.find_spec('fit_darian_compact_decoder'), 'Compact decoder trainer is not implemented')
        import fit_darian_compact_decoder
        return fit_darian_compact_decoder

    def test_resume_reproduces_next_update_and_sampler(self):
        trainer=self.module();torch.manual_seed(7)
        a=CompactDecoder(channels=16,hidden=32,layers=1)
        optimizer=torch.optim.AdamW(a.parameters(),lr=.001)
        rng=random.Random(73);x=torch.randn(1,12,80)-5
        a(x).square().mean().backward();optimizer.step();optimizer.zero_grad()
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'last.pt'
            trainer.save_checkpoint(p,a,optimizer,rng,1,{'units':'log_power'})
            next_choice=rng.randrange(999)
            a(x).square().mean().backward();optimizer.step()
            b=CompactDecoder(channels=16,hidden=32,layers=1)
            other=torch.optim.AdamW(b.parameters(),lr=.001);r=random.Random()
            step=trainer.restore_checkpoint(p,b,other,r,{'units':'log_power'})
            self.assertEqual(step,1);self.assertEqual(r.randrange(999),next_choice)
            b(x).square().mean().backward();other.step()
            for key,value in a.state_dict().items():
                torch.testing.assert_close(value,b.state_dict()[key],atol=0,rtol=0)

    def test_training_crop_matches_full_clip_synthesis_at_its_edges(self):
        trainer=self.module();torch.manual_seed(12)
        m=CompactDecoder(channels=16,hidden=32,layers=1,phase_channels=28).eval()
        with torch.no_grad():
            m.phase_adapter[-1].weight.normal_(std=.03)
        features=torch.randn(1,150,80)-5
        with torch.no_grad():
            mag,phase=m.spectra(features);full=m(features)
        item=dict(mel=features[0],wave=full[0],logmag=mag[0],phase=phase[0])
        class FixedStart:
            def randrange(self,n):
                return min(40,n-1)
        class Capture:
            def __call__(self,predicted,target,lengths):
                self.predicted=predicted.detach()
                return (predicted-target).abs().mean(),predicted.square().mean()
        capture=Capture()
        trainer.loss_step(m,[item],FixedStart(),capture,torch.device('cpu'),width=64)
        torch.testing.assert_close(capture.predicted,full[:,40*256:104*256],atol=1e-7,rtol=1e-5)

    def test_phase_losses_are_circular_and_detect_frame_jumps(self):
        trainer=self.module()
        self.assertTrue(hasattr(trainer,'phase_terms'),'Phase-coherence objective is missing')
        target=torch.randn(1,8,12);weights=torch.ones_like(target)
        same=trainer.phase_terms(target+2*torch.pi,target,weights)
        self.assertLess(max(float(v) for v in same.values()),1e-6)
        shifted=target+torch.arange(12)[None,None,:]*.7
        changed=trainer.phase_terms(shifted,target,weights)
        self.assertGreater(float(changed['phase_advance']),.1)

    def test_feature_identity_detects_replaced_contents(self):
        trainer=self.module()
        with tempfile.TemporaryDirectory() as temp:
            corpus=Path(temp);(corpus/'features').mkdir()
            p=corpus/'features'/'one.pt';p.write_bytes(b'original')
            rows=[{'path':'one.pt'}]
            self.assertTrue(hasattr(trainer,'feature_inventory'),'Feature-content binding is missing')
            before=trainer.feature_inventory(corpus,rows)
            p.write_bytes(b'changed!')
            self.assertNotEqual(before,trainer.feature_inventory(corpus,rows))

    def test_resume_rejects_a_different_feature_recipe(self):
        trainer=self.module();m=CompactDecoder(channels=8,hidden=16,layers=1)
        o=torch.optim.AdamW(m.parameters());rng=random.Random(1)
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'last.pt';trainer.save_checkpoint(p,m,o,rng,0,{'units':'log_power'})
            with self.assertRaisesRegex(ValueError,'recipe'):
                trainer.restore_checkpoint(p,m,o,rng,{'units':'log_amplitude'})


if __name__=='__main__':
    torch.set_num_threads(2)
    unittest.main()
