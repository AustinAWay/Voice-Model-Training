"""Local, resumable decoder-only fit. Existing performer weights are never loaded.

Joint objectives use recordings alone and train magnitude and phase together.
Legacy objectives retain frozen Vocos coefficient targets. Critics are training
only. FFT synthesis and spectral loss stay on CPU; native critics may use MPS
with CPU complex FFT. No network calls.
"""
import argparse
from collections import OrderedDict
import fcntl
import hashlib
import inspect
import json
import math
from pathlib import Path
import random
import shutil
import signal
import time
import torch
from torch.nn import functional as F
from darian_compact_decoder import CompactDecoder
from tiny_voca.losses import SpectralLoss, Discriminators, discriminator_loss, generator_gan_loss
from tiny_voca.train import atomic_save


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def feature_inventory(corpus, rows):
    return {name:sha(corpus/'features'/name) for name in sorted({r['path'] for r in rows})}


def save_checkpoint(path, model, optimizer, rng, step, recipe, critics=None, critic_optimizer=None):
    if shutil.disk_usage(Path(path).parent).free < 5*1024**3:
        raise RuntimeError('Less than 5 GiB free; stopping without pruning data')
    state=dict(config=model.config, model=model.state_dict(), optimizer=optimizer.state_dict(),
               rng=rng.getstate(), torch_rng=torch.get_rng_state(), step=step, recipe=recipe)
    if critics is not None:
        state.update(critics=critics.state_dict(), critic_optimizer=critic_optimizer.state_dict())
    if next(model.parameters()).device.type == 'mps' or (critics is not None and next(critics.parameters()).device.type == 'mps'):
        state['mps_rng']=torch.mps.get_rng_state()
    atomic_save(state, Path(path))


def restore_checkpoint(path, model, optimizer, rng, recipe, critics=None, critic_optimizer=None):
    state=torch.load(path,map_location='cpu',weights_only=True)
    if state['recipe'] != recipe:
        raise ValueError('Checkpoint recipe differs from requested recipe')
    model.load_state_dict(state['model'],strict=True)
    optimizer.load_state_dict(state['optimizer'])
    if critics is not None:
        critics.load_state_dict(state['critics'],strict=True)
        critic_optimizer.load_state_dict(state['critic_optimizer'])
    rng.setstate(state['rng']);torch.set_rng_state(state['torch_rng'])
    if 'mps_rng' in state and (next(model.parameters()).device.type == 'mps' or (critics is not None and next(critics.parameters()).device.type == 'mps')):
        torch.mps.set_rng_state(state['mps_rng'])
    return state['step']


NATIVE_OBJECTIVES=('vocos-mel','vocos-adversarial')
JOINT_OBJECTIVES=('joint-reconstruction','joint-adversarial',*NATIVE_OBJECTIVES)


class Recordings:
    """Bounded feature cache for objectives using only the recorded wave."""
    bytes=0

    def __init__(self, corpus):
        self.corpus=corpus
        self.loaded=OrderedDict()

    def get(self, row):
        key=row['path']
        if key not in self.loaded:
            self.loaded[key]=torch.load(self.corpus/'features'/key,map_location='cpu',weights_only=True)
        self.loaded.move_to_end(key)
        while len(self.loaded)>32:
            self.loaded.popitem(last=False)
        return self.loaded[key]


def make_critics(objective, critic_device='cpu'):
    if objective == 'vocos-adversarial':
        from darian_vocos_objective import VocosCritics
        with torch.random.fork_rng(devices=[]):
            critics=VocosCritics(critic_device)
        return critics,torch.optim.AdamW(critics.parameters(),lr=.0005,betas=(.8,.9),weight_decay=.01)
    if objective != 'joint-adversarial':
        return None,None
    # Critic initialization must not change the paired generator RNG sequence.
    # The spectrogram critics perform complex FFTs unsupported by MPS.
    with torch.random.fork_rng(devices=[]):
        critics=Discriminators().cpu()
    optimizer=torch.optim.AdamW(critics.parameters(),lr=.0002,betas=(.8,.99),weight_decay=.01)
    return critics,optimizer


class Targets:
    def __init__(self, corpus, out, teacher_assets, device, cache=None):
        from vocos import Vocos
        self.corpus,self.out,self.device=corpus,out,device
        self.teacher=Vocos.from_hparams(teacher_assets/'config.yaml').eval().requires_grad_(False)
        self.teacher.load_state_dict(torch.load(teacher_assets/'pytorch_model.bin',map_location='cpu',weights_only=True),strict=True)
        # FFT feature extraction stays on CPU. Only the frozen neural network uses MPS.
        self.teacher.backbone.to(device);self.teacher.head.out.to(device)
        self.teacher_sha=sha(teacher_assets/'pytorch_model.bin')
        self.cache=cache or out/'teacher-targets';self.cache.mkdir(parents=True,exist_ok=True)
        self.bytes=sum(p.stat().st_size for p in self.cache.glob('*.pt'))
        self.loaded=OrderedDict()

    def get(self, row):
        key=row['path']
        if key in self.loaded:
            self.loaded.move_to_end(key);return self.loaded[key]
        path=self.corpus/'features'/key;feature_sha=sha(path)
        value=torch.load(path,map_location='cpu',weights_only=True)
        cached=self.cache/(feature_sha+'-'+self.teacher_sha[:12]+'.pt')
        if cached.exists():
            target=torch.load(cached,map_location='cpu',weights_only=True)
            if target['feature_sha256']!=feature_sha or target['teacher_sha256']!=self.teacher_sha:
                raise ValueError('Derived target identity mismatch')
        else:
            if shutil.disk_usage(self.out).free < 5*1024**3:
                raise RuntimeError('Less than 5 GiB free; stopping without pruning data')
            with torch.no_grad():
                features=self.teacher.feature_extractor(value['wave'][None])
                raw=self.teacher.head.out(self.teacher.backbone(features.to(self.device))).transpose(1,2).cpu()
                logmag,phase=raw.chunk(2,dim=1)
                logmag=logmag[0].clamp(-12,math.log(100))
                phase=torch.remainder(phase[0]+math.pi,2*math.pi)-math.pi
            target=dict(feature_sha256=feature_sha,teacher_sha256=self.teacher_sha,
                        logmag=logmag.half(),phase=phase.half())
            if self.bytes + logmag.numel()*4 + 8192 > 2*1024**3:
                raise RuntimeError('Derived target cache reached 2 GiB cap')
            atomic_save(target,cached);self.bytes+=cached.stat().st_size
        value.update(logmag=target['logmag'].float(),phase=target['phase'].float())
        if value['logmag'].shape[-1] != len(value['mel'])+1:
            raise ValueError('Teacher and recorded feature frame counts differ')
        self.loaded[key]=value
        while len(self.loaded)>32:
            self.loaded.popitem(last=False)
        return value


def phase_weights(log_magnitude, voicing):
    if voicing.shape[-1] == log_magnitude.shape[-1]-1:
        voicing=F.pad(voicing,(0,1),mode='replicate')
    if voicing.shape[-1] != log_magnitude.shape[-1]:
        raise ValueError('Phase weights and voiced frame count differ')
    return log_magnitude.exp().clamp(max=20) * (.1+.9*voicing[:,None])


def phase_terms(prediction, target, weights):
    def circular(a,b,w):
        return ((1-torch.cos(a-b))*w).sum()/w.sum().clamp_min(1e-8)
    result={'phase':circular(prediction,target,weights)}
    for name,dimension in [('phase_advance',2),('group_delay',1)]:
        first=weights.narrow(dimension,0,weights.shape[dimension]-1)
        second=weights.narrow(dimension,1,weights.shape[dimension]-1)
        result[name]=circular(torch.diff(prediction,dim=dimension),torch.diff(target,dim=dimension),(first*second).sqrt())
    return result


def loss_step(model, samples, rng, spectral, device, width=64, phase_only=False,
              objective='legacy', return_auxiliary=False, native_mel=None):
    joint=objective in JOINT_OBJECTIVES
    width=min(width,min(len(x['mel']) for x in samples))
    # Each crop carries the complete 27-frame receptive field on both sides.
    # Variable context avoids inventing padded frame positions at recording edges.
    magnitude,phase,targets,angles,waves,generated_waves,weighted=[],[],[],[],[],[],[]
    for item in samples:
        n=len(item['mel']);start=rng.randrange(n-width+1)
        radius=model.receptive_radius+1
        lo,hi=max(0,start-radius),min(n,start+width+radius+1)
        mag,p=model.spectra(item['mel'][None,lo:hi].to(device))
        j=start-lo
        context_wave=model.render(mag.cpu(),p.cpu())
        generated_waves.append(context_wave[:,j*256:(j+width)*256])
        magnitude.append(mag[:,:,j:j+width+1].cpu());phase.append(p[:,:,j:j+width+1].cpu())
        if not joint:
            targets.append(item['logmag'][None,:,start:start+width+1]);angles.append(item['phase'][None,:,start:start+width+1])
        waves.append(item['wave'][None,start*256:(start+width)*256])
        if phase_only:
            voice=item['prosody'][None,start:min(n,start+width+1),1]
            weighted.append(phase_weights(targets[-1],voice))
    generated=torch.cat(generated_waves)
    original=torch.cat(waves)
    with torch.set_grad_enabled(torch.is_grad_enabled() and objective not in NATIVE_OBJECTIVES):
        stft,mel=spectral(generated if objective not in NATIVE_OBJECTIVES else generated.detach(),original,torch.full((len(samples),),width*256,dtype=torch.long))
    reconstruction=2*stft+10*mel
    terms=dict(stft=float(stft.detach()),mel=float(mel.detach()))
    if objective in NATIVE_OBJECTIVES:
        if native_mel is None:
            raise ValueError('Native objective requires a persistent native mel criterion')
        native=native_mel(generated,original)
        reconstruction=45*native
        loss=reconstruction
        terms.update(native_mel=float(native.detach()),native_mel_weighted=float(reconstruction.detach()))
    elif joint:
        loss=reconstruction
    else:
        mag,p=torch.cat(magnitude),torch.cat(phase)
        desired,angle=torch.cat(targets),torch.cat(angles)
        weights=torch.cat(weighted) if phase_only else desired.exp().pow(.3).clamp(.05,4)
        phase_errors=phase_terms(p,angle,weights)
        phase_loss=phase_errors['phase']
        fourier=(mag-desired).abs().mean()
        loss=(20*phase_loss+10*phase_errors['phase_advance']+5*phase_errors['group_delay']+2*stft+10*mel
              if phase_only else 2*fourier+2*phase_loss+2*stft+10*mel)
        terms.update(fourier=float(fourier.detach()),phase=float(phase_loss.detach()))
        if phase_only:
            terms.update({key:float(value.detach()) for key,value in phase_errors.items()})
    if return_auxiliary:
        return loss,terms,dict(wave=generated,real=original,reconstruction=reconstruction)
    return loss,terms


def optimize_step(model, optimizer, samples, rng, spectral, device, step=0,
                  objective='legacy', phase_only=False, critics=None, critic_optimizer=None,
                  gan_ramp=200, gan_ratio=.5, gan_scale_max=100., width=64, gan_balance_space='waveform', native_mel=None):
    optimizer.zero_grad(set_to_none=True)
    loss,terms,auxiliary=loss_step(model,samples,rng,spectral,device,width,phase_only,
                                 objective,return_auxiliary=True,native_mel=native_mel)
    if objective in NATIVE_OBJECTIVES:
        from darian_vocos_objective import gradient_diagnostics
        ramp=min(1.,(step+1)/200)
        for group in optimizer.param_groups:
            group['lr']=.0005*ramp
        terms['generator_learning_rate']=.0005*ramp
        if objective == 'vocos-adversarial':
            if critics is None or critic_optimizer is None:
                raise ValueError('Adversarial objective requires critics and their optimizer')
            for group in critic_optimizer.param_groups:
                group['lr']=.0005*ramp
            wave,real=auxiliary['wave'],auxiliary['real']
            critic_optimizer.zero_grad(set_to_none=True)
            d_loss,d_terms=critics.discriminator_terms(critics(real,wave.detach()))
            if not torch.isfinite(d_loss):raise FloatingPointError('Non-finite discriminator loss')
            d_loss.backward()
            critic_grad=torch.nn.utils.clip_grad_norm_(critics.parameters(),10,error_if_nonfinite=True)
            critic_optimizer.step()
            critics.requires_grad_(False)
            try:
                gan,g_terms=critics.generator_terms(critics(real,wave))
                gan=gan.cpu()
                if step<3 or (step+1)%25==0:
                    terms.update(gradient_diagnostics(model,auxiliary['reconstruction'],gan))
                loss=loss+gan
                terms.update({key:float(value.detach()) for key,value in {**d_terms,**g_terms}.items()})
                terms.update(discriminator=float(d_loss.detach()),critic_grad_norm=float(critic_grad),
                             critic_learning_rate=.0005*ramp)
                if not torch.isfinite(loss):raise FloatingPointError('Non-finite training loss')
                loss.backward()
            finally:
                critics.requires_grad_(True)
        else:
            if step<3 or (step+1)%25==0:
                terms.update(gradient_diagnostics(model,auxiliary['reconstruction']))
            if not torch.isfinite(loss):raise FloatingPointError('Non-finite training loss')
            loss.backward()
    elif objective == 'joint-adversarial':
        if critics is None or critic_optimizer is None:
            raise ValueError('Adversarial objective requires critics and their optimizer')
        ramp=min(1.,(step+1)/max(gan_ramp,1))
        for group in critic_optimizer.param_groups:
            group['lr']=.0002*ramp
        wave,real=auxiliary['wave'],auxiliary['real']
        critic_optimizer.zero_grad(set_to_none=True)
        d_loss=discriminator_loss(critics(real),critics(wave.detach()))
        if not torch.isfinite(d_loss):
            raise FloatingPointError('Non-finite discriminator loss')
        d_loss.backward()
        critic_grad=torch.nn.utils.clip_grad_norm_(critics.parameters(),10,error_if_nonfinite=True)
        critic_optimizer.step()
        critics.requires_grad_(False)
        try:
            with torch.no_grad():
                real_features=critics(real)
            adversarial,matching=generator_gan_loss(real_features,critics(wave))
            gan=adversarial+2*matching
            reconstruction_gradient=torch.autograd.grad(auxiliary['reconstruction'],wave,retain_graph=True)[0]
            gan_gradient=torch.autograd.grad(gan,wave,retain_graph=True)[0]
            rec_norm=reconstruction_gradient.norm()
            gan_norm=gan_gradient.norm()
            requested=gan_ratio*ramp
            balance_rec,balance_gan=rec_norm,gan_norm
            if gan_balance_space == 'parameters':
                parameters=tuple(p for p in model.parameters() if p.requires_grad)
                rec_grads=torch.autograd.grad(auxiliary['reconstruction'],parameters,retain_graph=True,allow_unused=True)
                gan_grads=torch.autograd.grad(gan,parameters,retain_graph=True,allow_unused=True)
                def norm(gradients):
                    return sum((g.detach().square().sum() for g in gradients if g is not None),
                               parameters[0].new_zeros(())).sqrt()
                balance_rec,balance_gan=norm(rec_grads),norm(gan_grads)
                dot=sum((r.detach().mul(g.detach()).sum() for r,g in zip(rec_grads,gan_grads)
                         if r is not None and g is not None),parameters[0].new_zeros(()))
                terms.update(reconstruction_parameter_grad_norm=float(balance_rec),
                             gan_parameter_grad_norm=float(balance_gan),
                             gan_parameter_gradient_cosine=float(dot/(balance_rec*balance_gan).clamp_min(1e-12)),
                             gan_parameter_gradient_ratio_requested=requested)
            elif gan_balance_space != 'waveform':
                raise ValueError('Unknown GAN balance space')
            if not all(bool(torch.isfinite(n)) for n in (rec_norm,gan_norm,balance_rec,balance_gan)):
                raise FloatingPointError('Non-finite GAN balancing gradient norm')
            unbounded_scale=(requested*balance_rec/balance_gan.clamp_min(1e-12)).detach().cpu()
            scale=unbounded_scale.clamp(max=gan_scale_max)
            if gan_balance_space == 'parameters':
                terms['gan_parameter_gradient_ratio_realized']=float(scale*balance_gan.cpu()/balance_rec.cpu().clamp_min(1e-12))
                bins=model.fft//2+1
                for name,rows in (('magnitude',slice(None,bins)),('phase',slice(bins,None))):
                    rec_head=[r[rows] for p,r in zip(parameters,rec_grads)
                              if (p is model.output.weight or p is model.output.bias) and r is not None]
                    gan_head=[g[rows] for p,g in zip(parameters,gan_grads)
                              if (p is model.output.weight or p is model.output.bias) and g is not None]
                    r,g=norm(rec_head),norm(gan_head)
                    terms.update({f'reconstruction_{name}_head_grad_norm':float(r),
                                  f'gan_{name}_head_grad_norm':float(g),
                                  f'gan_{name}_head_gradient_ratio_realized':float(scale*g.cpu()/r.cpu().clamp_min(1e-12))})
            loss=loss+scale*gan
            terms.update(discriminator=float(d_loss.detach()),adversarial=float(adversarial.detach()),
                         feature_matching=float(matching.detach()),gan_scale=float(scale),gan_ramp=ramp,
                         reconstruction_wave_grad_norm=float(rec_norm),gan_wave_grad_norm=float(gan_norm),
                         gan_gradient_ratio_requested=(requested if gan_balance_space == 'waveform' else
                                                       float(unbounded_scale*gan_norm/rec_norm.clamp_min(1e-12))),
                         gan_gradient_ratio_realized=float(scale*gan_norm/rec_norm.clamp_min(1e-12)),
                         gan_scale_capped=bool(scale>=gan_scale_max),
                         critic_grad_norm=float(critic_grad),critic_learning_rate=.0002*ramp)
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite training loss')
            loss.backward()
        finally:
            critics.requires_grad_(True)
    else:
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite training loss')
        loss.backward()
    grad=torch.nn.utils.clip_grad_norm_(model.parameters(),10,error_if_nonfinite=True)
    bins=model.fft//2+1
    terms.update(magnitude_output_grad_norm=float(model.output.weight.grad[:bins].norm()),
                 phase_output_grad_norm=float(model.output.weight.grad[bins:].norm()))
    optimizer.step()
    return float(loss.detach()),dict(terms,grad_norm=float(grad),
                                    model_grad_norm_preclip=float(grad),model_grad_clipped=bool(grad>10))


def evaluate(model, rows, targets, spectral, device, phase_only=False, native_mel=None):
    model.eval();scores=[];angles=[];native_scores=[]
    with torch.no_grad():
        for row in rows:
            item=targets.get(row);mag,phase=model.spectra(item['mel'][None].to(device));wave=model.render(mag,phase)
            stft,mel=spectral(wave,item['wave'][None],torch.tensor([len(item['wave'])]))
            scores.append((float(stft),float(mel)))
            if native_mel is not None:
                native_scores.append(float(native_mel(wave,item['wave'][None])))
            if phase_only:
                weight=phase_weights(item['logmag'][None],item['prosody'][None,:,1])
                angles.append({k:float(v) for k,v in phase_terms(phase.cpu(),item['phase'][None],weight).items()})
    model.train()
    result=dict(readings=len(scores),stft=sum(x[0] for x in scores)/len(scores),mel=sum(x[1] for x in scores)/len(scores))
    if native_scores:
        result['native_mel']=sum(native_scores)/len(native_scores)
    if phase_only:
        result.update({k:sum(x[k] for x in angles)/len(angles) for k in angles[0]})
    return result


def main(args):
    torch.set_num_threads(getattr(args,'cpu_threads',2));torch.manual_seed(73);rng=random.Random(73)
    objective=getattr(args,'objective','legacy');joint=objective in JOINT_OBJECTIVES
    args.out.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(args.out).free < 5*1024**3:
        raise RuntimeError('Less than 5 GiB free')
    train_path=args.corpus/'annotations/train.jsonl';valid_path=args.corpus/'annotations/validation.jsonl'
    train=[json.loads(x) for x in train_path.read_text().splitlines()]
    valid=[json.loads(x) for x in valid_path.read_text().splitlines()]
    if {x['text_hash'] for x in train}&{x['text_hash'] for x in valid}:
        raise ValueError('Train/validation texts overlap')
    inventory=feature_inventory(args.corpus,train+valid)
    inventory_sha=hashlib.sha256(json.dumps(inventory,sort_keys=True).encode()).hexdigest()
    initial=torch.load(args.init_from,map_location='cpu',weights_only=True) if args.init_from else None
    device=torch.device(args.device)
    config=initial['config'] if joint and initial else dict(phase_channels=28 if args.phase_only else 0)
    model=CompactDecoder(**config).to(device);count=sum(p.numel() for p in model.parameters())
    budget=getattr(args,'max_decoder_parameters',800000)
    if count>budget:raise ValueError(f'Decoder exceeds its {budget} parameter budget')
    recipe=dict(kind='phase-only-decoder' if args.phase_only else 'recorded-feature-decoder-only',model=model.config,decoder_parameters=count,
                input_units='natural log Slaney area-normalized 80-bin mel POWER',sample_rate=24000,hop=256,
                train_annotation_sha256=sha(train_path),validation_annotation_sha256=sha(valid_path),
                feature_inventory_sha256=inventory_sha,parent_checkpoint_sha256=sha(args.init_from) if args.init_from else None,
                parent_updates=initial['step'] if initial else 0,
                parent_lineage_updates=(initial['step']+initial['recipe'].get('parent_lineage_updates',initial['recipe'].get('parent_updates',0))) if initial else 0,initialization='parent_weights_optimizer_reset' if initial else 'random',
                training_readings=len(train),validation_readings=len(valid),seed=73,batch=4,crop_frames=64,
                learning_rate=.0003 if args.phase_only else .0002,weight_decay=0. if args.phase_only else .01,phase_only=args.phase_only,device=args.device,teacher_sha256=sha(args.teacher/'pytorch_model.bin') if not joint else None,
                teacher_config_sha256=sha(args.teacher/'config.yaml') if not joint else None,model_source_sha256=sha(Path(__file__).with_name('darian_compact_decoder.py')),
                trainer_source_sha256=sha(__file__),performer_training=False,teacher_at_inference=False,
                full_5m_pipeline=False,loss=('20*voiced_energy_weighted_phase + 10*phase_advance + 5*group_delay + 2*recorded_STFT + 10*recorded_log_mel' if args.phase_only else '2*teacher_log_magnitude_L1 + 2*teacher_weighted_phase + 2*recorded_multiresolution_STFT + 10*recorded_log_mel'))
    if joint:
        if budget!=800000:recipe['max_decoder_parameters']=budget
        if initial:
            widening=initial['recipe'].get('widening',initial['recipe'].get('initial_widening'))
            if widening is not None:recipe['initial_widening']=widening
        recipe.pop('teacher_sha256');recipe.pop('teacher_config_sha256')
        recipe.update(kind=objective,objective=objective,loss='2*recorded_multiresolution_STFT + 10*recorded_log_mel',
                      teacher_at_training=False,cpu_threads=getattr(args,'cpu_threads',2),
                      tiny_voca_losses_sha256=sha(inspect.getfile(SpectralLoss)),
                      tiny_voca_train_sha256=sha(inspect.getfile(atomic_save)))
        if objective == 'joint-adversarial':
            recipe.update(loss=recipe['loss']+' + gradient_scaled_LSGAN_and_feature_matching',
                          critics='tiny_voca.losses.Discriminators: 5 period + 3 magnitude spectrogram',
                          critic_device='cpu',critic_learning_rate=.0002,critic_warmup='linear learning rate',
                          feature_matching=2.,gan_ramp=args.gan_ramp,gan_ratio=args.gan_ratio,
                          gan_scale_max=args.gan_scale_max)
            if args.gan_balance_space == 'parameters':
                recipe['gan_balance_space']='parameters'
    if objective in NATIVE_OBJECTIVES:
        from darian_vocos_objective import provenance
        recipe.update(provenance(args.vocos_config))
        recipe.update(loss='45*native_HTK_log_amplitude_mel_L1'+(' + G_MP/5 + .1*G_MR/3 + FM_MP/5 + .1*FM_MR/3' if objective == 'vocos-adversarial' else ''),
                      optimizer_betas=[.8,.9],learning_rate=.0005,weight_decay=.01,
                      mrd_group_weight=.1,recipe_adaptation='Vocos style fine-tune: fixed compact generator/input80; 200-update warmup instead of upstream zero',
                      warmup_updates=200,warmup='shared linear learning rate',
                      native_mel=dict(sample_rate=24000,n_fft=1024,hop_length=256,n_mels=100,power=1,mel_scale='htk',norm=None,center=True,log_clip=1e-7),
                      selection='final bounded updates; validation metrics diagnostic only',
                      gradient_diagnostics='model parameters, first 3 and every 25 updates; no dynamic scaling')
        if objective == 'vocos-adversarial':
            recipe.update(critics='official Vocos 5 MPD (2,3,5,7,11) + 3 complex band MRD (2048,1024,512)',
                          critic_device=args.critic_device,critic_fft_device='cpu',critic_learning_rate=.0005)
    recipe_path=args.out/'recipe.json';last=args.out/'last.pt'
    if recipe_path.exists() and json.loads(recipe_path.read_text())!=recipe:
        raise ValueError('Saved recipe differs; preserve this run and choose another output')
    recipe_path.write_text(json.dumps(recipe,indent=2)+'\n')
    (args.out/'feature-manifest.json').write_text(json.dumps(inventory,indent=2)+'\n')
    if args.phase_only:model.enable_phase_training()
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=recipe['learning_rate'],betas=(.8,.9) if objective in NATIVE_OBJECTIVES else (.8,.99),weight_decay=recipe['weight_decay'])
    critics,critic_optimizer=(make_critics(objective,args.critic_device) if objective in NATIVE_OBJECTIVES else make_critics(objective))
    step=restore_checkpoint(last,model,optimizer,rng,recipe,critics,critic_optimizer) if last.exists() else 0
    if initial and not last.exists():
        prior={k:v for k,v in initial['config'].items() if k!='phase_channels'}
        current={k:v for k,v in model.config.items() if k!='phase_channels'}
        if prior!=current or initial['recipe']['train_annotation_sha256']!=recipe['train_annotation_sha256']:
            raise ValueError('Parent architecture or training annotation differs')
        if initial['recipe'].get('feature_inventory_sha256',inventory_sha)!=inventory_sha:
            raise ValueError('Parent was trained on different feature contents')
        missing,unexpected=model.load_state_dict(initial['model'],strict=False)
        if unexpected or any(not k.startswith('phase_adapter.') for k in missing) or (missing and not args.phase_only):
            raise ValueError('Parent model state is incompatible')
    spectral=SpectralLoss(24000)
    native_mel=None
    if objective in NATIVE_OBJECTIVES:
        from darian_vocos_objective import native_mel_loss
        native_mel=native_mel_loss()
    targets=(Recordings(args.corpus) if joint else
             Targets(args.corpus,args.out,args.teacher,device,args.target_cache))
    stopped=False
    def stop(_signum,_frame):
        nonlocal stopped
        stopped=True
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    start=time.monotonic();last_save=start;best=float('inf');validation=None
    if (args.out/'best-metrics.json').exists():best=json.loads((args.out/'best-metrics.json').read_text())['mel']
    print(json.dumps(dict(event='start',step=step,parameters=count,train=len(train),validation=len(valid),device=args.device,phase_only=args.phase_only,objective=objective,critic_device=(args.critic_device if objective in NATIVE_OBJECTIVES else 'cpu') if critics is not None else None)),flush=True)
    frozen_signature=model.magnitude_fingerprint()
    if args.phase_only and not (args.out/'baseline.json').exists():
        baseline=evaluate(model,valid,targets,spectral,device,phase_only=True)
        (args.out/'baseline.json').write_text(json.dumps(dict(magnitude_fingerprint=frozen_signature,**baseline),indent=2)+'\n')
        print(json.dumps(dict(event='baseline',**baseline)),flush=True)
    try:
        while step<args.steps and time.monotonic()-start<args.seconds and not stopped:
            samples=[targets.get(train[rng.randrange(len(train))]) for _ in range(recipe['batch'])]
            model.train()
            loss,terms=optimize_step(model,optimizer,samples,rng,spectral,device,step,objective,args.phase_only,
                                     critics,critic_optimizer,getattr(args,'gan_ramp',200),
                                     getattr(args,'gan_ratio',.5),getattr(args,'gan_scale_max',100.),
                                     gan_balance_space=getattr(args,'gan_balance_space','waveform'),native_mel=native_mel)
            step+=1
            if step%100==0 and shutil.disk_usage(args.out).free < 5*1024**3:
                raise RuntimeError('Less than 5 GiB free; stopping without pruning data')
            if step<=3 or step%25==0:
                metric=dict(event='train',step=step,seconds=round(time.monotonic()-start,2),loss=loss,cache_bytes=targets.bytes,**terms)
                print(json.dumps(metric),flush=True)
                with (args.out/'metrics.jsonl').open('a') as f:f.write(json.dumps(metric)+'\n')
            if step%200==0 or step==args.steps:
                validation=evaluate(model,valid,targets,spectral,device,phase_only=args.phase_only,native_mel=native_mel)
                print(json.dumps(dict(event='validation',step=step,**validation)),flush=True)
                with (args.out/'validation.jsonl').open('a') as f:f.write(json.dumps(dict(step=step,**validation))+'\n')
                if objective in NATIVE_OBJECTIVES:
                    atomic_save(dict(config=model.config,model=model.state_dict(),step=step,recipe=recipe),args.out/f'step-{step:06d}.pt')
                if objective not in NATIVE_OBJECTIVES and validation['mel']<best:
                    best=validation['mel']
                    atomic_save(dict(config=model.config,model=model.state_dict(),step=step,recipe=recipe),args.out/'best.pt')
                    (args.out/'best-metrics.json').write_text(json.dumps(dict(step=step,**validation),indent=2)+'\n')
            if step%100==0 or time.monotonic()-last_save>30:
                if args.phase_only and model.magnitude_fingerprint()!=frozen_signature:
                    raise RuntimeError('Frozen magnitude weights changed')
                save_checkpoint(last,model,optimizer,rng,step,recipe,critics,critic_optimizer);last_save=time.monotonic()
        validation=evaluate(model,valid,targets,spectral,device,phase_only=args.phase_only,native_mel=native_mel)
        if args.phase_only and model.magnitude_fingerprint()!=frozen_signature:
            raise RuntimeError('Frozen magnitude weights changed')
        save_checkpoint(last,model,optimizer,rng,step,recipe,critics,critic_optimizer)
        atomic_save(dict(config=model.config,model=model.state_dict(),step=step,recipe=recipe),args.out/'decoder.pt')
        result=dict(status='awaiting_listening_review',step=step,parent_updates=recipe['parent_updates'],
                    lineage_total_updates=recipe['parent_lineage_updates']+step,seconds=time.monotonic()-start,decoder_parameters=count,
                    training_readings=len(train),validation=validation,cache_bytes=targets.bytes,phase_only=args.phase_only,
                    **({'objective':objective} if joint else {}),
                    magnitude_fingerprint_unchanged=model.magnitude_fingerprint()==frozen_signature,
                    performer_unchanged=True,vocos_required_at_inference=False,full_5m_pipeline=False,
                    quality=('Unrated joint recording fit; listening review required' if joint else
                             'Unrated phase-only fit; listening review required' if args.phase_only else
                             'Unrated first decoder fit; losses are not proof of acceptable speech'),
                    checkpoint_sha256=sha(args.out/'decoder.pt'),stop_reason='signal' if stopped else 'step_limit' if step>=args.steps else 'time_limit')
        (args.out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(dict(event='finished',**result)),flush=True)
    except BaseException as exc:
        (args.out/'failure.json').write_text(json.dumps(dict(step=step,error=repr(exc),last_checkpoint=str(last)),indent=2)+'\n')
        raise


def parse_args(argv=None):
    p=argparse.ArgumentParser();p.add_argument('--corpus',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--teacher',type=Path);p.add_argument('--device',choices=['cpu','mps'],default='cpu')
    p.add_argument('--steps',type=int,default=2000);p.add_argument('--seconds',type=float,default=900)
    p.add_argument('--init-from',type=Path);p.add_argument('--target-cache',type=Path);p.add_argument('--phase-only',action='store_true')
    p.add_argument('--objective',choices=['legacy',*JOINT_OBJECTIVES],default='legacy')
    p.add_argument('--gan-ramp',type=int,default=200);p.add_argument('--gan-ratio',type=float,default=.5)
    p.add_argument('--gan-scale-max',type=float,default=100.)
    p.add_argument('--gan-balance-space',choices=['waveform','parameters'],default='waveform')
    p.add_argument('--vocos-config',type=Path,help='Audited upstream configs/vocos.yaml, hashed into native recipes')
    p.add_argument('--critic-device',choices=['cpu','mps'],default='cpu')
    p.add_argument('--cpu-threads',type=int,default=2)
    p.add_argument('--max-decoder-parameters',type=int,default=800000)
    p.add_argument('--lock',type=Path,required=True);args=p.parse_args(argv)
    if args.steps<1 or args.seconds<=0:p.error('Positive step and time bounds required')
    if args.cpu_threads<1:p.error('CPU threads must be positive')
    if args.max_decoder_parameters<1:p.error('Decoder parameter budget must be positive')
    if args.gan_ramp<0 or not math.isfinite(args.gan_ratio) or args.gan_ratio<0 or not math.isfinite(args.gan_scale_max) or args.gan_scale_max<0:
        p.error('GAN ramp, ratio and scale cap must be finite and nonnegative')
    if args.phase_only and not args.init_from:p.error('Phase-only training requires a frozen-magnitude parent')
    if args.phase_only and args.objective in JOINT_OBJECTIVES:p.error('Joint training requires magnitude and phase to remain trainable')
    if args.objective in NATIVE_OBJECTIVES and args.vocos_config is None:p.error('Native training requires --vocos-config for recipe provenance')
    if args.objective == 'legacy' and args.teacher is None:p.error('Legacy training requires --teacher')
    return args


if __name__=='__main__':
    args=parse_args()
    with args.lock.open('r') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main(args)
