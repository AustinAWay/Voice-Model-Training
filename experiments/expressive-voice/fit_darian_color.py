"""Fit resonance controls to the recorded speaker on ordinary text-only parent synthesis."""
import argparse
import fcntl
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.nn import functional as F
from tiny_voca.train import atomic_save

from darian_envelope import SpeakerColorHead
from darian_speaker_loss import SpeakerFeatureLoss
from fit_darian_windows import frontend_size, sampling_weights
from pilot import fingerprint
from speak_darian import load_voice, speak_text


@torch.no_grad()
def prepare(model, speaker, rows):
    data = []
    hop = model.config.hop
    count = 160 * hop
    for i,row in enumerate(rows):
        if row["split"] != "train":
            raise ValueError("Expected only train rows")
        wave,_ = speak_text(model,row["text"],row["voice_id"],seed=73+i)
        recorded, rate = sf.read(row["audio"],dtype="float32")
        if rate!=model.config.sample_rate or recorded.ndim!=1:
            raise ValueError(f"Unexpected reference format for {row['id']}")
        ref=torch.from_numpy(recorded)
        # Two corresponding positions per line, no recorded timings or F0 supplied to synthesis.
        for fraction in (.30,.70):
            def crop(x):
                origin = int(fraction*max(0,len(x)-count))
                piece = x[origin:origin+count]
                return F.pad(piece,(0,count-len(piece)))
            x,y=crop(wave),crop(ref)
            if min(x.square().mean(),y.square().mean()) < 1e-5:
                continue
            data.append((i,x.half(),y.half()))
    if not data:
        raise ValueError("No voiced training clips")
    owners,synthetic,recorded=zip(*data)
    targets=[]
    for group in torch.stack(recorded).split(16):
        targets.append(speaker.embed(group.float(),torch.full((len(group),),count)))
    return dict(owner=torch.tensor(owners),wave=torch.stack(synthetic),target=torch.stack(recorded),
                embedding=torch.cat(targets))


def fit(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    rng=np.random.default_rng(args.seed)
    model=load_voice(args.parent,args.phonemizer)
    head=SpeakerColorHead(model.config)
    total=sum(p.numel() for m in (model,head) for p in m.parameters())+sum(frontend_size(args.phonemizer))
    if total>5_000_000:
        raise ValueError("Inference budget exceeded")
    speaker=SpeakerFeatureLoss().eval()
    raw=args.corpus/"train.jsonl"
    ann=args.corpus/"annotations/train.jsonl"
    approved={r["id"] for r in map(json.loads,ann.read_text().splitlines())}
    rows=[r for r in map(json.loads,raw.read_text().splitlines()) if r["id"] in approved]
    if len(rows)!=len(approved): raise ValueError("Training feature/source mismatch")
    held={r['text'].strip().casefold() for split in ('validation','test')
          for r in map(json.loads,(args.corpus/(split+'.jsonl')).read_text().splitlines())}
    if any(r['text'].strip().casefold() in held or r['split']!='train' for r in rows):
        raise ValueError("Training/held-out text overlap")
    recipe=dict(version=1,parent=fingerprint(args.parent),train=fingerprint(raw),annotation=fingerprint(ann),
                seed=args.seed,batch=args.batch,lr=args.lr)
    cache=args.output/'pairs.pt'
    if not cache.exists():
        data=prepare(model,speaker,rows)
        atomic_save(dict(recipe=recipe,data=data),cache)
    else:
        saved=torch.load(cache,weights_only=True)
        if saved['recipe']!=recipe:raise ValueError("Feature cache does not match fit")
        data=saved['data']
    owner=data['owner'].numpy()
    probs=sampling_weights(rows,.5)[owner]/np.bincount(owner,minlength=len(rows))[owner]
    probs /= probs.sum()
    opt=torch.optim.AdamW(head.parameters(),lr=args.lr)
    step=0
    last=args.output/'last.pt'
    if last.exists():
        saved=torch.load(last,weights_only=True)
        if saved['recipe']!=recipe:raise ValueError("Resume settings differ")
        head.load_state_dict(saved['head']);opt.load_state_dict(saved['opt'])
        rng.bit_generator.state=saved['rng'];step=saved['step']
    parent=torch.load(args.parent,weights_only=True)
    if 'speaker_color' in parent:raise ValueError("Choose a parent without a speaker-color head")
    print(f'{len(rows)} train readings, {len(owner)} clip pairs, {total} deployed parameters',flush=True)
    while step<args.steps:
        ix=rng.choice(len(owner),size=args.batch,p=probs)
        x,y=data['wave'][ix].float(),data['target'][ix].float()
        n=x.shape[1]//head.hop
        lengths=torch.full((len(x),),n)
        spec,color=head.analyze(x)
        g=head.gains(None,color[:,:n],lengths)
        output=head.render(spec,g,lengths)
        embed=speaker.embed(output,lengths*head.hop)
        identity=1-(embed*data['embedding'][ix]).sum(1).mean()
        # Match the distribution of spectral color on active frames of the same line;
        # the reference can speak faster or slower than the text-only prediction.
        def moments(signal):
            spectrum,c=head.analyze(signal)
            power=spectrum.abs().square().mean(1)
            active=(power>power.amax(1,keepdim=True)*.002)[...,None]
            active=active/active.sum(1,keepdim=True).clamp_min(1)
            mu=(active*c).sum(1,keepdim=True)
            spread=((active*(c-mu).square()).sum(1)+.01).sqrt()
            return mu[:,0],spread
        p,sd=moments(output);q,rd=moments(y)
        loss=4*identity+F.smooth_l1_loss(p,q,beta=.35)+.5*F.smooth_l1_loss(sd,rd,beta=.35)+.22*g.square().mean()
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(),4,error_if_nonfinite=True)
        opt.step();step+=1
        if step%50==0:print(step,'identity loss',round(float(identity.detach()),4),flush=True)
        if step%args.save_every==0 or step==args.steps:
            atomic_save(dict(parent,speaker_color=head.state_dict(),color_step=step,color_parent=recipe['parent']),
                        args.output/f'voice-{step:05d}.pt')
            atomic_save(dict(recipe=recipe,head=head.state_dict(),opt=opt.state_dict(),step=step,rng=rng.bit_generator.state),last)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('parent','phonemizer','corpus','output'): parser.add_argument(name,type=Path)
    parser.add_argument('--steps',type=int,default=600)
    parser.add_argument('--save-every',type=int,default=200)
    parser.add_argument('--batch',type=int,default=6)
    parser.add_argument('--lr',type=float,default=.0015)
    parser.add_argument('--seed',type=int,default=610)
    args=parser.parse_args()
    if min(args.steps,args.save_every,args.batch,args.lr)<=0:parser.error("Use positive fit settings")
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/'fit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fit(args)
