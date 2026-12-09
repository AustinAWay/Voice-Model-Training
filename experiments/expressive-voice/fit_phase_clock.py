"""Bounded real-recording training of the recurrent phase program only.

Reuses local recording loading, spectral losses and atomic checkpoint writes.
The frozen magnitude predictions are held fixed. Whole utterances go through
the recurrent program before waveform crops are selected for spectral losses.
"""
import argparse
from collections import OrderedDict
import fcntl
import hashlib
import json
from pathlib import Path
import random
import shutil
import signal
import time

import torch
from torch.nn import functional as F
from tiny_voca.losses import SpectralLoss
from tiny_voca.train import atomic_save
from darian_sandbox import sha
from darian_phase_clock import PhaseClockDecoder,continuity_losses
from fit_darian_compact_decoder import Recordings,feature_inventory


def frozen_hash(model):
    digest=hashlib.sha256()
    for key,value in model.magnitude.state_dict().items():
        digest.update(key.encode());digest.update(value.cpu().numpy().tobytes())
    return digest.hexdigest()


def evaluator_hash(critic):
    digest=hashlib.sha256()
    for key,value in critic.state_dict().items():
        digest.update(key.encode());digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


class Examples:
    def __init__(self,model,corpus):
        self.model=model
        self.recordings=Recordings(corpus)
        self.cache=OrderedDict()

    def get(self,row):
        key=row['path']
        if key not in self.cache:
            data=self.recordings.get(row)
            with torch.inference_mode(False),torch.no_grad():
                mel=data['mel'][None]
                magnitude=self.model.magnitude(mel)
                spectrum=torch.stft(data['wave'][None],1024,256,window=self.model.window,
                                    center=True,pad_mode='constant',return_complex=True)
                padded=F.pad(mel.transpose(1,2),(0,1),mode='replicate').transpose(1,2)
                self.cache[key]=(magnitude,padded,data['wave'][None],spectrum.angle(),spectrum.abs())
        self.cache.move_to_end(key)
        while len(self.cache)>32:
            self.cache.popitem(last=False)
        return self.cache[key]


def objective(model,example,spectral,rng=None,mode='joint',critic=None):
    magnitude,mel,real,target,amplitude=example
    phase,_=model.phase(magnitude,mel)
    advance,group=continuity_losses(phase,target,amplitude)
    if mode=='perceptual' and critic is None:
        raise ValueError('Perceptual training requires a fixed waveform evaluator')
    with torch.set_grad_enabled(torch.is_grad_enabled() and mode in ('joint','perceptual')):
        generated=model.render(magnitude,phase)
        if mode=='perceptual':
            # P-style targets use recording phase only as a TRAINING target.
            # At inference the phase generator receives mel features alone.
            with torch.no_grad():
                real=model.render(magnitude,target)
        if rng is not None or mode=='perceptual':
            width=min(64 if mode=='perceptual' else 128,mel.shape[1]-1)
            start=rng.randrange(mel.shape[1]-width) if rng is not None else (mel.shape[1]-1-width)//2
            generated=generated[:,start*256:(start+width)*256]
            real=real[:,start*256:(start+width)*256]
        stft,mel_loss=spectral(generated,real,torch.tensor([real.shape[-1]]))
        if mode=='perceptual':
            perceptual,terms=critic.generator_terms(critic(real,generated))
            perceptual=perceptual.cpu()
    if mode=='perceptual':
        loss=.1*advance+2*stft+10*mel_loss+perceptual
    else:
        loss=4*advance+group+2*stft+10*mel_loss if mode=='joint' else 10*advance+.1*group
    metrics=dict(phase_advance=float(advance.detach()),group_delay=float(group.detach()),
                 stft=float(stft.detach()),mel=float(mel_loss.detach()))
    if mode=='perceptual':
        metrics.update(perceptual=float(perceptual.detach()),**{k:float(v.detach()) for k,v in terms.items()})
    return loss,metrics


@torch.inference_mode()
def evaluate(model,examples,rows,spectral,mode='joint',critic=None):
    model.eval();totals=[]
    for row in rows:
        loss,metrics=objective(model,examples.get(row),spectral,mode=mode,critic=critic)
        totals.append(dict(loss=float(loss),**metrics))
    return {k:sum(x[k] for x in totals)/len(totals) for k in totals[0]}


def main(args):
    torch.set_num_threads(2);torch.manual_seed(1209)
    rng=random.Random(1209)
    if args.out.exists():
        raise ValueError('Preserve previous phase program experiment')
    args.out.mkdir(parents=True)
    if shutil.disk_usage(args.out).free<5*1024**3:
        raise RuntimeError('Less than5GiB free')
    parent=torch.load(args.parent,map_location='cpu',weights_only=True)
    model=PhaseClockDecoder(parent['config'],phase_hidden=args.phase_hidden)
    model.magnitude.load_compact(parent['model'])
    count=sum(p.numel() for p in model.parameters())
    if count>args.max_decoder_parameters:
        raise ValueError('Phase program exceeds the configured decoder budget')
    original=frozen_hash(model)
    phase_parent_step=0
    if args.phase_init:
        phase_parent=torch.load(args.phase_init,map_location='cpu',weights_only=True)
        if phase_parent['config']!=model.config:raise ValueError('Phase initializer architecture differs')
        model.load_state_dict(phase_parent['model'],strict=True)
        if frozen_hash(model)!=original:raise ValueError('Phase initializer has different magnitude weights')
        phase_parent_step=phase_parent['step']
    critic=None;critic_hash=None
    if args.loss_mode=='perceptual':
        if args.critic_checkpoint is None:raise ValueError('Supply the local waveform-evaluator checkpoint')
        from darian_vocos_objective import VocosCritics
        critic=VocosCritics(args.critic_device).eval().requires_grad_(False)
        critic_saved=torch.load(args.critic_checkpoint,map_location='cpu',mmap=True,weights_only=True)
        if critic_saved['recipe'].get('train_annotation_sha256')!=sha(args.corpus/'annotations/train.jsonl'):
            raise ValueError('Waveform evaluator was trained on a different manifest')
        critic.load_state_dict(critic_saved['critics'],strict=True)
        critic_hash=evaluator_hash(critic)
    train_path=args.corpus/'annotations/train.jsonl'
    valid_path=args.corpus/'annotations/validation.jsonl'
    train=[json.loads(s) for s in train_path.read_text().split('\n') if s.strip()]
    valid=[json.loads(s) for s in valid_path.read_text().split('\n') if s.strip()]
    if {r['text_hash'] for r in train}&{r['text_hash'] for r in valid}:
        raise ValueError('Training texts overlap validation')
    recipe=dict(kind='recurrent_phase_advance_program',config=model.config,decoder_parameters=count,
                trainable_phase_parameters=sum(p.numel() for p in model.phase.parameters()),
                max_decoder_parameters=args.max_decoder_parameters,
                parent_sha256=sha(args.parent),frozen_magnitude_sha256=original,
                train_sha256=sha(train_path),validation_sha256=sha(valid_path),
                features=feature_inventory(args.corpus,train+valid),training_readings=len(train),
                validation_readings=len(valid),seed=1209,device='cpu',threads=2,
                steps=args.steps,seconds=args.seconds,optimizer=f'AdamW {args.learning_rate} betas(.9,.99) weight_decay0 clip5',
                phase_init_sha256=sha(args.phase_init) if args.phase_init else None,
                phase_parent_step=phase_parent_step,
                selection='Final bounded checkpoint; validation scores do not select a checkpoint',
                loss_mode=args.loss_mode,
                loss=('.1*phase_advance +2*STFT +10*mel + fixed_local_critic_generator_and_feature_matching'
                      if args.loss_mode=='perceptual' else
                      '4*wrapped_L1_phase_advance + wrapped_L1_group_delay +2*STFT +10*mel'
                      if args.loss_mode=='joint' else '10*wrapped_L1_phase_advance +.1*wrapped_L1_group_delay; waveform losses diagnostic only'),
                phase_weights='sqrt(recorded amplitude), only bins above .03of that frame peak',
                context=f'Complete utterance phase state; waveform reconstruction crops up to {64 if args.loss_mode=="perceptual" else 128} frames',
                inference_inputs='Recorded or predicted80binmel only; no reference phase or F0',
                waveform_targets='P-style oracle waveforms built from training recordings' if critic is not None else 'existing real training recordings; no Vocos targets',
                evaluator_checkpoint_sha256=sha(args.critic_checkpoint) if critic is not None else None,
                evaluator_state_sha256=critic_hash,evaluator_frozen=critic is not None,
                evaluator_code_sha256=sha(Path(__file__).with_name('darian_vocos_objective.py')) if critic is not None else None,
                evaluator_parameters=sum(p.numel() for p in critic.parameters()) if critic is not None else 0,
                source_sha256={n:sha(Path(__file__).with_name(n)) for n in ('fit_phase_clock.py','darian_phase_clock.py')},
                prior_art=['https://arxiv.org/abs/2403.17378','https://arxiv.org/abs/2311.11545'],
                limitations=['Small unvalidated prototype, not a reproduction of the cited models.',
                             'Frozen magnitude parent previously fitted the old Curious development sentence.',
                             'Current three test texts are excluded from phase training.',
                             'Loss values do not establish natural speech.'])
    (args.out/'recipe.json').write_text(json.dumps(recipe,indent=2)+'\n')
    optimizer=torch.optim.AdamW(model.phase.parameters(),lr=args.learning_rate,betas=(.9,.99),weight_decay=0)
    spectral=SpectralLoss(24000)
    examples=Examples(model,args.corpus)
    def save(name,step):
        if frozen_hash(model)!=original:
            raise RuntimeError('Frozen magnitude weights changed')
        if shutil.disk_usage(args.out).free<5*1024**3:
            raise RuntimeError('Disk floor reached; preserve existing files')
        atomic_save(dict(config=model.config,model=model.state_dict(),optimizer=optimizer.state_dict(),
                         step=step,recipe=recipe,rng=rng.getstate(),torch_rng=torch.get_rng_state()),args.out/name)
    save('initial.pt',0)
    baseline=evaluate(model,examples,valid,spectral,args.loss_mode,critic)
    (args.out/'baseline.json').write_text(json.dumps(baseline,indent=2)+'\n')
    print(json.dumps(dict(event='baseline',**baseline)),flush=True)
    stopped=False
    def stop(*unused):
        nonlocal stopped
        stopped=True
    signal.signal(signal.SIGINT,stop);signal.signal(signal.SIGTERM,stop)
    start=time.monotonic();step=0
    try:
        while step<args.steps and time.monotonic()-start<args.seconds and not stopped:
            model.train()
            optimizer.zero_grad(set_to_none=True)
            row=train[rng.randrange(len(train))]
            loss,metrics=objective(model,examples.get(row),spectral,rng,args.loss_mode,critic)
            if not torch.isfinite(loss):raise FloatingPointError('Non-finite phase training loss')
            loss.backward()
            gradient=torch.nn.utils.clip_grad_norm_(model.phase.parameters(),5,error_if_nonfinite=True)
            optimizer.step();step+=1
            if step<=3 or step%25==0:
                entry=dict(step=step,seconds=time.monotonic()-start,loss=float(loss.detach()),gradient=float(gradient),**metrics)
                with (args.out/'metrics.jsonl').open('a') as log:log.write(json.dumps(entry)+'\n')
                print(json.dumps(entry),flush=True)
            if step%100==0:save('last.pt',step)
            if step%250==0:
                scores=evaluate(model,examples,valid,spectral,args.loss_mode,critic)
                with (args.out/'validation.jsonl').open('a') as log:log.write(json.dumps(dict(step=step,**scores))+'\n')
                save(f'step-{step:06d}.pt',step)
        scores=evaluate(model,examples,valid,spectral,args.loss_mode,critic)
        if critic is not None and evaluator_hash(critic)!=critic_hash:
            raise RuntimeError('Frozen waveform evaluator changed')
        save('last.pt',step);save('decoder.pt',step)
        result=dict(status='awaiting_listening',step=step,seconds=time.monotonic()-start,
                    stop_reason='signal' if stopped else 'step_limit' if step>=args.steps else 'time_limit',
                    baseline=baseline,validation=scores,decoder_parameters=count,
                    trainable_phase_parameters=recipe['trainable_phase_parameters'],
                    magnitude_unchanged=frozen_hash(model)==original,checkpoint_sha256=sha(args.out/'decoder.pt'))
        result.update(phase_parent_step=phase_parent_step,total_phase_updates=phase_parent_step+step,
                      evaluator_unchanged=critic is not None and evaluator_hash(critic)==critic_hash)
        (args.out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(dict(event='finished',**result)),flush=True)
    except BaseException as error:
        (args.out/'failure.json').write_text(json.dumps(dict(step=step,error=repr(error)),indent=2)+'\n')
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for key in ('corpus','parent','out','lock'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--steps',type=int,default=2000)
    parser.add_argument('--seconds',type=float,default=420)
    parser.add_argument('--loss-mode',choices=['joint','continuity','perceptual'],default='joint')
    parser.add_argument('--phase-hidden',type=int,default=32)
    parser.add_argument('--max-decoder-parameters',type=int,default=743298)
    parser.add_argument('--learning-rate',type=float,default=.0003)
    parser.add_argument('--phase-init',type=Path)
    parser.add_argument('--critic-checkpoint',type=Path)
    parser.add_argument('--critic-device',choices=['cpu','mps'],default='mps')
    args=parser.parse_args()
    with args.lock.open('r') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main(args)
