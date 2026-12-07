import builtins
import contextlib
import importlib.util
import io
import json
import random
import tempfile
import unittest
from unittest import mock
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
        for objective in ('legacy','joint-reconstruction','joint-adversarial'):
            trainer.loss_step(m,[item],FixedStart(),capture,torch.device('cpu'),width=64,objective=objective)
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


class JointTrainingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setup_fit(self):
        import fit_darian_compact_decoder as trainer
        from tiny_voca.losses import SpectralLoss,Discriminators
        torch.manual_seed(17)
        model=CompactDecoder(channels=8,hidden=16,layers=1)
        optimizer=torch.optim.AdamW(model.parameters(),lr=.0002,betas=(.8,.99))
        spectral=SpectralLoss(24000,resolutions=((128,32),(256,64)),mel=(256,64,16))
        sample=dict(mel=torch.randn(32,80)-5,wave=.02*torch.randn(32*256))
        critics=Discriminators(periods=(2,),resolutions=((128,32),))
        critic_optimizer=torch.optim.AdamW(critics.parameters(),lr=.0002,betas=(.8,.99))
        return trainer,model,optimizer,spectral,sample,critics,critic_optimizer

    def update(self,setup,rng,step=0,objective='joint-adversarial',**kwargs):
        trainer,model,optimizer,spectral,sample,critics,critic_optimizer=setup
        return trainer.optimize_step(model,optimizer,[sample],rng,spectral,torch.device('cpu'),
                                     step=step,objective=objective,critics=critics,
                                     critic_optimizer=critic_optimizer,width=16,**kwargs)

    def test_recording_only_updates_both_heads_and_critics_only_for_gan(self):
        setup=self.setup_fit();_,model,_,_,_,critics,critic_optimizer=setup
        before={k:v.clone() for k,v in critics.state_dict().items()}
        initial=model.output.weight.detach().clone()
        loss,metrics=self.update(setup,random.Random(73),objective='joint-reconstruction')
        self.assertTrue(torch.isfinite(torch.tensor(loss)))
        self.assertEqual(len(critic_optimizer.state),0)
        for key,value in before.items():
            torch.testing.assert_close(value,critics.state_dict()[key],atol=0,rtol=0)
        self.assertNotIn('phase',metrics);self.assertNotIn('fourier',metrics)
        for rows in (slice(None,513),slice(513,None)):
            self.assertFalse(torch.equal(initial[rows],model.output.weight[rows]))
        for name in ('magnitude_output_grad_norm','phase_output_grad_norm'):
            self.assertGreater(metrics[name],0)
        loss,metrics=self.update(setup,random.Random(73),gan_ramp=1,gan_scale_max=1e8)
        self.assertTrue(torch.isfinite(torch.tensor(loss)))
        self.assertGreater(len(critic_optimizer.state),0)
        self.assertTrue(any(not torch.equal(value,critics.state_dict()[key]) for key,value in before.items()))
        self.assertAlmostEqual(metrics['gan_gradient_ratio_realized'],.5,places=5)
        self.assertGreater(metrics['grad_norm'],0)
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
        self.assertTrue(all(p.requires_grad for p in critics.parameters()))

    def test_gan_warmup_and_scale_cap_are_observable(self):
        setup=self.setup_fit()
        _,metrics=self.update(setup,random.Random(73),step=1,gan_ramp=200,gan_scale_max=1e-8)
        self.assertEqual(metrics['gan_ramp'],.01)
        self.assertAlmostEqual(metrics['critic_learning_rate'],.000002,places=12)
        self.assertAlmostEqual(metrics['gan_gradient_ratio_requested'],.005)
        self.assertTrue(metrics['gan_scale_capped'])
        self.assertLess(metrics['gan_gradient_ratio_realized'],metrics['gan_gradient_ratio_requested'])

    def test_joint_resume_restores_critics_optimizers_rng_and_next_update(self):
        setup=self.setup_fit();trainer,a,optimizer,_,_,critics,critic_optimizer=setup
        rng=random.Random(73);recipe={'objective':'joint-adversarial'}
        self.update(setup,rng)
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'last.pt'
            trainer.save_checkpoint(path,a,optimizer,rng,1,recipe,critics,critic_optimizer)
            next_random=torch.rand(3)
            expected=self.update(setup,rng,step=1)
            restored=self.setup_fit();_,b,other,_,_,other_critics,other_optimizer=restored
            sampler=random.Random(1)
            self.assertEqual(trainer.restore_checkpoint(path,b,other,sampler,recipe,other_critics,other_optimizer),1)
            torch.testing.assert_close(torch.rand(3),next_random,atol=0,rtol=0)
            actual=self.update(restored,sampler,step=1)
            self.assertEqual(actual,expected)
            for left,right in ((a,b),(critics,other_critics)):
                for key,value in left.state_dict().items():
                    torch.testing.assert_close(value,right.state_dict()[key],atol=0,rtol=0)
            self.assertEqual(sampler.getstate(),rng.getstate())
            for left,right in ((optimizer,other),(critic_optimizer,other_optimizer)):
                for index,values in left.state_dict()['state'].items():
                    for key,value in values.items():
                        torch.testing.assert_close(value,right.state_dict()['state'][index][key],atol=0,rtol=0)

    def test_balance_option_preserves_reconstruction_and_waveform_defaults(self):
        for objective,options in (('joint-reconstruction',{'gan_balance_space':'parameters'}),
                                  ('joint-adversarial',{'gan_balance_space':'waveform'})):
            first=self.setup_fit();second=self.setup_fit()
            expected=self.update(first,random.Random(73),objective=objective)
            actual=self.update(second,random.Random(73),objective=objective,**options)
            self.assertEqual(actual,expected)
            for left,right in ((first[1],second[1]),(first[5],second[5])):
                for key,value in left.state_dict().items():
                    torch.testing.assert_close(value,right.state_dict()[key],atol=0,rtol=0)

    def test_parameter_balance_controls_all_parameter_gradients_not_waveform_ratio(self):
        from tiny_voca.losses import generator_gan_loss
        setup=self.setup_fit();trainer,model,_,spectral,sample,critics,_=setup
        initial={key:value.clone() for key,value in model.state_dict().items()}
        _,metrics=self.update(setup,random.Random(73),gan_balance_space='parameters',
                              gan_ratio=.1,gan_ramp=1,gan_scale_max=100000.)
        observed=torch.cat([p.grad.flatten() for p in model.parameters()])
        self.assertAlmostEqual(metrics['gan_parameter_gradient_ratio_realized'],.1,places=5)
        self.assertGreater(abs(metrics['gan_gradient_ratio_realized']-.1),1e-4)
        self.assertTrue(-1.00001<=metrics['gan_parameter_gradient_cosine']<=1.00001)
        self.assertEqual(metrics['model_grad_clipped'],metrics['model_grad_norm_preclip']>10)
        model.load_state_dict(initial)
        _,_,auxiliary=trainer.loss_step(model,[sample],random.Random(73),spectral,torch.device('cpu'),
                                        width=16,objective='joint-adversarial',return_auxiliary=True)
        with torch.no_grad():
            real=critics(auxiliary['real'])
        adversarial,matching=generator_gan_loss(real,critics(auxiliary['wave']))
        parameters=tuple(model.parameters())
        rec=torch.cat([g.flatten() for g in torch.autograd.grad(auxiliary['reconstruction'],parameters,retain_graph=True)])
        gan=torch.cat([g.flatten() for g in torch.autograd.grad(adversarial+2*matching,parameters)])
        scaled=metrics['gan_scale']*gan
        self.assertAlmostEqual(float(scaled.norm()/rec.norm()),.1,places=5)
        expected=rec+scaled
        torch.testing.assert_close(observed/observed.norm(),expected/expected.norm(),atol=1e-6,rtol=1e-5)
        self.assertTrue(torch.isfinite(observed).all())
        self.assertGreater(metrics['gan_magnitude_head_gradient_ratio_realized'],0)
        self.assertGreater(metrics['gan_phase_head_gradient_ratio_realized'],0)
        self.assertEqual(sum(p.numel() for p in CompactDecoder().parameters()),743298)

    def test_parameter_balanced_resume_reproduces_next_update(self):
        setup=self.setup_fit();trainer,model,optimizer,_,_,critics,critic_optimizer=setup
        rng=random.Random(73)
        options=dict(gan_balance_space='parameters',gan_ratio=.1,gan_scale_max=100000.)
        self.update(setup,rng,**options)
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'last.pt';recipe={'gan_balance_space':'parameters'}
            trainer.save_checkpoint(path,model,optimizer,rng,1,recipe,critics,critic_optimizer)
            expected=self.update(setup,rng,step=1,**options)
            restored=self.setup_fit();_,other,other_optimizer,_,_,other_critics,other_critic_optimizer=restored
            sampler=random.Random()
            self.assertEqual(trainer.restore_checkpoint(path,other,other_optimizer,sampler,recipe,
                                                        other_critics,other_critic_optimizer),1)
            self.assertEqual(self.update(restored,sampler,step=1,**options),expected)
            for left,right in ((model,other),(critics,other_critics)):
                for key,value in left.state_dict().items():
                    torch.testing.assert_close(value,right.state_dict()[key],atol=0,rtol=0)

    def test_critic_initialization_does_not_change_paired_random_sequence(self):
        import fit_darian_compact_decoder as trainer
        before=torch.get_rng_state().clone()
        self.assertEqual(trainer.make_critics('joint-reconstruction'),(None,None))
        critics,optimizer=trainer.make_critics('joint-adversarial')
        self.assertIsNotNone(critics);self.assertIsNotNone(optimizer)
        torch.testing.assert_close(torch.get_rng_state(),before,atol=0,rtol=0)

    def test_decoder_budget_requires_positive_explicit_authorization(self):
        import fit_darian_compact_decoder as trainer
        base=['--objective','joint-reconstruction','--corpus','unused','--out','unused','--lock','unused']
        self.assertEqual(trainer.parse_args(base).max_decoder_parameters,800000)
        for budget in ('0','-1'):
            with self.subTest(budget=budget),contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                trainer.parse_args(base+['--max-decoder-parameters',budget])

    def test_joint_larger_budget_and_widening_provenance(self):
        import fit_darian_compact_decoder as trainer
        for budget in (800000,900000):
            with self.subTest(budget=budget),tempfile.TemporaryDirectory() as temp:
                setup=self.setup_fit();model=setup[1]
                model.register_parameter('budget_test_padding',torch.nn.Parameter(torch.zeros(
                    800001-sum(p.numel() for p in model.parameters()))))
                root=Path(temp);corpus=root/'corpus'
                (corpus/'features').mkdir(parents=True);(corpus/'annotations').mkdir()
                torch.save(setup[4],corpus/'features/one.pt')
                for split in ('train','validation'):
                    (corpus/f'annotations/{split}.jsonl').write_text(json.dumps(dict(path='one.pt',text_hash=split))+'\n')
                widening=dict(source_checkpoint_sha256='abc123',multiplier=2,initialization='replication')
                parent=root/'parent.pt'
                torch.save(dict(config=model.config,model=model.state_dict(),step=0,
                                recipe=dict(train_annotation_sha256=trainer.sha(corpus/'annotations/train.jsonl'),
                                            widening=widening)),parent)
                argv=['--objective','joint-reconstruction','--corpus',str(corpus),'--out',str(root/'out'),
                      '--steps','1','--seconds','60','--lock',str(root/'lock'),'--init-from',str(parent)]
                if budget!=800000:argv+=['--max-decoder-parameters',str(budget)]
                args=trainer.parse_args(argv)
                with mock.patch.object(trainer,'CompactDecoder',return_value=model), \
                     mock.patch.object(trainer,'make_critics',return_value=(None,None)), \
                     contextlib.redirect_stdout(io.StringIO()):
                    if budget==800000:
                        with self.assertRaisesRegex(ValueError,'800000 parameter budget'):trainer.main(args)
                        self.assertFalse((root/'out/recipe.json').exists())
                        continue
                    trainer.main(args)
                exported=torch.load(root/'out/decoder.pt',weights_only=True)
                self.assertEqual(exported['step'],1)
                self.assertEqual(exported['recipe']['decoder_parameters'],800001)
                self.assertEqual(exported['recipe']['max_decoder_parameters'],budget)
                self.assertEqual(exported['recipe']['initial_widening'],widening)

    def test_joint_cli_runs_without_teacher_assets_targets_or_imports(self):
        import fit_darian_compact_decoder as trainer
        setup=self.setup_fit();sample=setup[4]
        original_import=builtins.__import__
        def teacher_forbidden(name,*args,**kwargs):
            if name == 'vocos' or name.startswith('vocos.'):
                raise AssertionError('Joint training imported the teacher')
            return original_import(name,*args,**kwargs)
        for objective,balance in (('joint-reconstruction','waveform'),('joint-adversarial','waveform'),
                                  ('joint-adversarial','parameters')):
            with self.subTest(objective=objective,balance=balance),tempfile.TemporaryDirectory() as temp:
                setup=self.setup_fit();sample=setup[4]
                root=Path(temp);corpus=root/'corpus'
                (corpus/'features').mkdir(parents=True);(corpus/'annotations').mkdir()
                torch.save(sample,corpus/'features/one.pt')
                for split in ('train','validation'):
                    (corpus/f'annotations/{split}.jsonl').write_text(json.dumps(dict(path='one.pt',text_hash=split))+'\n')
                args=trainer.parse_args(['--objective',objective,'--corpus',str(corpus),
                                         '--out',str(root/'out'),'--steps','1','--seconds','60','--lock',str(root/'lock'),
                                         '--gan-balance-space',balance])
                critic_pair=(setup[5],setup[6]) if objective == 'joint-adversarial' else (None,None)
                with mock.patch.object(trainer,'Targets',side_effect=AssertionError('Teacher targets constructed')), \
                     mock.patch('builtins.__import__',side_effect=teacher_forbidden), \
                     mock.patch.object(trainer,'CompactDecoder',return_value=setup[1]), \
                     mock.patch.object(trainer,'make_critics',return_value=critic_pair), \
                     contextlib.redirect_stdout(io.StringIO()):
                    trainer.main(args)
                state=torch.load(root/'out/last.pt',weights_only=True)
                exported=torch.load(root/'out/decoder.pt',weights_only=True)
                self.assertEqual(state['step'],1)
                self.assertNotIn('max_decoder_parameters',state['recipe'])
                self.assertNotIn('initial_widening',state['recipe'])
                self.assertEqual(state['recipe'].get('gan_balance_space','waveform'),balance)
                self.assertEqual('gan_balance_space' in state['recipe'],balance == 'parameters')
                self.assertEqual('critics' in state,objective == 'joint-adversarial')
                self.assertEqual('critic_optimizer' in state,objective == 'joint-adversarial')
                self.assertFalse(any('teacher_sha' in key for key in state['recipe']))
                self.assertNotIn('critics',exported);self.assertNotIn('optimizer',exported)
                self.assertEqual(exported['step'],1)
                self.assertTrue((root/'out/best.pt').exists())


if __name__=='__main__':
    torch.set_num_threads(2)
    unittest.main()
