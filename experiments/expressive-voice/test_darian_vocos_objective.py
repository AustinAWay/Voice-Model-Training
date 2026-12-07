import contextlib
import io
import json
from unittest import mock
import random
import tempfile
import unittest
from pathlib import Path
import torch
from torch import nn
from darian_compact_decoder import CompactDecoder
from darian_vocos_objective import VocosCritics, CPUFFTDiscriminatorR, native_mel_loss
from vocos.loss import GeneratorLoss, DiscriminatorLoss, FeatureMatchingLoss, MelSpecReconstructionLoss
import fit_darian_compact_decoder as trainer


class NativeObjectiveTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def fixture(self,device='cpu'):
        # Thin official complex band fixtures avoid a full training benchmark.
        c=VocosCritics.__new__(VocosCritics);nn.Module.__init__(c)
        from vocos.discriminators import MultiResolutionDiscriminator
        def group():
            g=MultiResolutionDiscriminator.__new__(MultiResolutionDiscriminator);nn.Module.__init__(g)
            d=CPUFFTDiscriminatorR(128,channels=2)
            d.band_convs.to(device);d.conv_post.to(device)
            g.discriminators=nn.ModuleList([d]);return g
        c.mp=group();c.mr=group();c.device=torch.device(device)
        c.discriminator_loss=DiscriminatorLoss();c.generator_loss=GeneratorLoss();c.feature_loss=FeatureMatchingLoss()
        return c

    def test_raw_losses_match_official_and_native_mel(self):
        torch.manual_seed(4);c=self.fixture();real=torch.randn(1,1024);fake=torch.randn(1,1024,requires_grad=True)
        groups=tuple(tuple(values*count for values in group)
                     for count,group in zip((5,3),c(real,fake)))
        d,_=c.discriminator_terms(groups);g,_=c.generator_terms(groups)
        expected_d=0;expected_g=0
        for weight,(r,f,rm,fm) in zip((1.,.1),groups):
            expected_d+=weight*DiscriminatorLoss()(r,f)[0]/len(r)
            expected_g+=weight*(GeneratorLoss()(f)[0]/len(f)+FeatureMatchingLoss()(rm,fm)/len(rm))
        torch.testing.assert_close(d,expected_d,atol=0,rtol=0);torch.testing.assert_close(g,expected_g,atol=1e-7,rtol=1e-7)
        criterion=native_mel_loss();official=MelSpecReconstructionLoss()
        torch.testing.assert_close(criterion(fake,real),official(fake,real),atol=0,rtol=0)
        self.assertEqual(criterion.mel_spec.mel_scale.mel_scale,'htk')
        self.assertEqual(criterion.mel_spec.spectrogram.power,1)

    def test_complex_bands_keep_phase_sensitive_gradient(self):
        c=CPUFFTDiscriminatorR(128,channels=2);t=torch.arange(1024)
        x=(torch.sin(t*.15)+.2*torch.sin(t*.31))[None].requires_grad_()
        shifted=torch.roll(x.detach(),3,dims=-1)
        self.assertTrue(any(not torch.allclose(u,v) for u,v in zip(c.spectrogram(x),c.spectrogram(shifted))))
        score,_=c(x);grad=torch.autograd.grad(score.square().mean(),x)[0]
        self.assertTrue(torch.isfinite(grad).all());self.assertGreater(float(grad.norm()),0)

    def setup_fit(self):
        torch.manual_seed(42);m=CompactDecoder(channels=8,hidden=16,layers=1)
        o=torch.optim.AdamW(m.parameters(),lr=.0005,betas=(.8,.9),weight_decay=.01)
        c=self.fixture();co=torch.optim.AdamW(c.parameters(),lr=.0005,betas=(.8,.9),weight_decay=.01)
        sample=dict(mel=torch.randn(24,80)-5,wave=.02*torch.randn(24*256))
        from tiny_voca.losses import SpectralLoss
        report=SpectralLoss(24000,resolutions=((128,32),),mel=(128,32,16))
        return m,o,c,co,sample,report,native_mel_loss()

    def update(self,setup,rng,step=0,objective='vocos-adversarial'):
        m,o,c,co,sample,report,criterion=setup
        return trainer.optimize_step(m,o,[sample],rng,report,torch.device('cpu'),step=step,
                                     objective=objective,critics=c,critic_optimizer=co,width=8,native_mel=criterion)

    def test_both_heads_and_critics_update_and_exact_cpu_resume(self):
        setup=self.setup_fit();m,o,c,co,*_=setup;rng=random.Random(73)
        before=m.output.weight.detach().clone();critic_before={k:v.clone() for k,v in c.state_dict().items()}
        _,metrics=self.update(setup,rng)
        for rows in (slice(None,513),slice(513,None)):
            self.assertFalse(torch.equal(before[rows],m.output.weight[rows]))
        self.assertTrue(any(not torch.equal(v,c.state_dict()[k]) for k,v in critic_before.items()))
        self.assertEqual(metrics['generator_learning_rate'],.0005/200)
        self.assertEqual(metrics['critic_learning_rate'],.0005/200)
        self.assertNotIn('gan_scale',metrics)
        self.assertGreater(metrics['reconstruction_phase_head_grad_norm'],0)
        self.assertGreater(metrics['gan_phase_head_grad_norm'],0)
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'last.pt';recipe={'objective':'vocos-adversarial'}
            trainer.save_checkpoint(path,m,o,rng,1,recipe,c,co)
            expected=self.update(setup,rng,step=1)
            other=self.setup_fit();sampler=random.Random()
            trainer.restore_checkpoint(path,other[0],other[1],sampler,recipe,other[2],other[3])
            self.assertEqual(self.update(other,sampler,step=1),expected)
            self.assertEqual(rng.getstate(),sampler.getstate())
            for left,right in ((o,other[1]),(co,other[3])):
                for index,values in left.state_dict()['state'].items():
                    for key,value in values.items():
                        torch.testing.assert_close(value,right.state_dict()['state'][index][key],atol=0,rtol=0)
            for left,right in ((m,other[0]),(c,other[2])):
                for k,v in left.state_dict().items():torch.testing.assert_close(v,right.state_dict()[k],atol=0,rtol=0)

    def test_mel_control_is_only_native_loss_and_same_warmup(self):
        setup=self.setup_fit();value,metrics=self.update(setup,random.Random(73),objective='vocos-mel')
        self.assertEqual(value,metrics['native_mel_weighted'])
        self.assertAlmostEqual(metrics['native_mel_weighted'],45*metrics['native_mel'],places=4)
        self.assertEqual(metrics['generator_learning_rate'],.0005/200)
        self.assertEqual(len(setup[3].state),0)
        self.assertNotIn('fourier',metrics);self.assertNotIn('phase',metrics)

    def test_native_cli_exports_final_generator_and_avoids_teacher_assets(self):
        for objective in trainer.NATIVE_OBJECTIVES:
            with self.subTest(objective=objective),tempfile.TemporaryDirectory() as temp:
                root=Path(temp);corpus=root/'corpus'
                (corpus/'features').mkdir(parents=True);(corpus/'annotations').mkdir()
                setup=self.setup_fit();torch.save(setup[4],corpus/'features/one.pt')
                for split in ('train','validation'):
                    (corpus/f'annotations/{split}.jsonl').write_text(json.dumps(dict(path='one.pt',text_hash=split))+'\n')
                args=trainer.parse_args(['--objective',objective,'--corpus',str(corpus),'--out',str(root/'out'),
                                         '--steps','1','--seconds','60','--lock',str(root/'lock'),
                                         '--vocos-config','/tmp/darian-vocos-upstream/configs/vocos.yaml'])
                critics=(setup[2],setup[3]) if objective=='vocos-adversarial' else (None,None)
                with mock.patch.object(trainer,'Targets',side_effect=AssertionError('teacher assets requested')), \
                     mock.patch('vocos.Vocos.from_hparams',side_effect=AssertionError('teacher loaded')), \
                     mock.patch.object(trainer,'CompactDecoder',return_value=setup[0]), \
                     mock.patch.object(trainer,'make_critics',return_value=critics), \
                     contextlib.redirect_stdout(io.StringIO()):
                    trainer.main(args)
                exported=torch.load(root/'out/decoder.pt',weights_only=True)
                saved=torch.load(root/'out/last.pt',weights_only=True)
                self.assertEqual(exported['step'],1)
                self.assertNotIn('critics',exported);self.assertNotIn('optimizer',exported)
                self.assertEqual('critics' in saved,objective=='vocos-adversarial')
                self.assertFalse((root/'out/best.pt').exists())
                recipe=exported['recipe']
                self.assertEqual(recipe['mrd_group_weight'],.1)
                self.assertEqual(recipe['optimizer_betas'],[.8,.9])
                self.assertEqual(recipe['learning_rate'],.0005)
                self.assertIn('vocos_config_sha256',recipe)
                self.assertIn('native_objective_sha256',recipe)
                self.assertNotIn('teacher_sha256',recipe)

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS unavailable')
    def test_mps_weightnorm_and_cpu_complex_fft_keep_autograd(self):
        from vocos.discriminators import DiscriminatorP
        mp=DiscriminatorP(2).to('mps');x=torch.randn(1,1024,requires_grad=True)
        score,_=mp(x.to('mps'));score.mean().backward();self.assertGreater(float(x.grad.norm()),0)
        del mp,score
        c=self.fixture('mps');real=torch.randn(1,1024);fake=torch.randn(1,1024,requires_grad=True)
        loss,_=c.generator_terms(c(real,fake));loss.backward()
        self.assertTrue(torch.isfinite(fake.grad).all());self.assertGreater(float(fake.grad.norm()),0)
        self.assertEqual(c.mr.discriminators[0].spec_fn.window.device.type,'cpu')

if __name__=='__main__':unittest.main()
