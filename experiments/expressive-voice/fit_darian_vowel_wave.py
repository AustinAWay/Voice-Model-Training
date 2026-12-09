"""Fit a waveform residual on pitch-normalized vowel cycles from aligned speech."""
import argparse
import fcntl
import json
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F
from tiny_voca.data import VOWEL_IDS

from darian_voice import Voice
from darian_waveform_residual import WaveformResidual


def cycles(wave, hz):
    # Sample six periods in the center of the crop. Normalize source and target
    # separately so a pitch mismatch cannot masquerade as a timbre difference.
    t = torch.arange(384,device=wave.device)/64-3
    x = (wave.size(1)//2+t[None,:]*24000/hz[:,None].clamp(55,540)).clamp(0,wave.size(1)-2)
    i = x.long()
    y = torch.lerp(wave.gather(1,i),wave.gather(1,i+1),x-i)
    return y/(y.square().mean(1,keepdim=True)+1e-6).sqrt()


def texture(y):
    # Harmonic levels, and energy between adjacent pitch harmonics.
    spec = torch.fft.rfft(y*torch.hann_window(y.size(1)),dim=-1).abs()
    bands = spec[:,3:183].reshape(-1,30,6)
    return (bands.square().mean(-1)+.02).log(),(bands.mean(-1)/(bands.square().mean(-1)+1e-5).sqrt()).clamp(0,1)


class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([nn.Conv1d(a,b,7,stride=2,padding=3) for a,b in [(1,16),(16,32),(32,48),(48,64)]])
        self.out = nn.Conv1d(64,1,5,padding=2)

    def forward(self,y):
        h=y[:,None]
        for layer in self.blocks:
            h=F.leaky_relu(layer(h),.2)
        return self.out(h)


def fit(base,out,steps):
    torch.manual_seed(2719)
    torch.set_num_threads(3)
    student=base/'student'
    corpus=student/'darian-tiny-voca-wide'
    voice=Voice(student/'darian-pulse-repair/bundle')
    model=voice.model
    width=48
    net=WaveformResidual(model.config.channels,256,width=width)
    critic=Critic()
    opt=torch.optim.AdamW(net.parameters(),lr=.0007,betas=(.8,.99))
    dopt=torch.optim.AdamW(critic.parameters(),lr=.0004,betas=(.5,.95))
    rows={s:[json.loads(l) for l in (corpus/'annotations'/f'{s}.jsonl').read_text().splitlines()] for s in ('train','validation','test')}
    seen=set()
    for seq in rows.values():
        h={r['text_hash'] for r in seq}
        assert h.isdisjoint(seen)
        seen.update(h)

    @torch.inference_mode()
    def prepare(group):
        bank=[]; indices=[]
        for row in group:
            data=torch.load(corpus/'features'/row['path'],weights_only=True)
            tokens,stress,dur=(torch.tensor(row[k]) for k in ('tokens','stress','durations'))
            owner=torch.arange(len(tokens)).repeat_interleave(dur)
            valid=torch.tensor([int(t) in VOWEL_IDS for t in tokens])[owner] & (data['prosody'][:,1]>.5)
            if len(owner)<16:
                continue
            centers=torch.arange(8,len(owner)-7)
            centers=centers[valid[centers] & (owner[centers-2]==owner[centers+2])]
            if not len(centers):
                continue
            style=torch.tensor([model.config.speakers.index(row['speaker'])])
            cond=[]
            def capture(module,args):cond.append(args)
            with patch.object(model,'predict_durations',return_value=dur[None]),model.vocoder.register_forward_pre_hook(capture):
                wave=model.synthesize(tokens[None],stress[None],torch.tensor([len(tokens)]),style)[0][0]
            h,hz,_=cond[0]
            ref=data['wave']
            idx=len(bank)
            indices.extend((idx,int(c)) for c in centers)
            bank.append((wave.half(),ref.half(),h[0].half(),hz[0].half(),200*data['prosody'][:,0].exp()))
        return bank,indices

    train=prepare(rows['train'])
    valid=prepare(rows['validation'])
    print('Prepared',len(train[1]),'training vowel centers',flush=True)
    def batch(data,ids):
        bank,indices=data
        crops=[]
        for j in ids:
            k,c=indices[j]
            a=c-8; b=c+8
            x,y,h,f,g=bank[k]
            crops.append((x[a*256:b*256],y[a*256:b*256],h[a:b],f[a:b],g[c]))
        return [torch.stack(t).float() for t in zip(*crops)]

    def terms(batch):
        x,y,h,f,g=batch
        z=net(x,h,f,torch.full((len(x),),16))
        yf=cycles(y,g)
        zf=cycles(z,f[:,8])
        ys,yt=texture(yf)
        zs,zt=texture(zf)
        # Broad spectral color on actual time grid plus pitch-normalized detail.
        band=[]
        for wav in [z,y]:
            frames=wav[:,768:-768].unfold(1,512,128)
            mag=torch.fft.rfft(frames*torch.hann_window(512)).abs().mean(1)[:,:256].reshape(len(x),32,8).mean(-1)
            band.append((mag+.008).log())
        harmonic=(zs-ys).abs().mean()
        interpulse=(zt-yt).abs().mean()
        color=(band[0]-band[1]).abs().mean()
        return harmonic,interpulse,color,yf,zf

    val_ids=torch.randperm(len(valid[1]),generator=torch.Generator().manual_seed(655))[:384].tolist()
    @torch.no_grad()
    def validate():
        values=[]
        for i in range(0,len(val_ids),12):
            values.append(torch.stack(terms(batch(valid,val_ids[i:i+12]))[:3]))
        return torch.stack(values).mean(0).tolist()
    out.mkdir(exist_ok=True)
    initial=validate()
    best=float('inf'); history=[]
    for step in range(1,steps+1):
        samples=batch(train,torch.randint(len(train[1]),(12,)).tolist())
        harmonic,inter,color,real,fake=terms(samples)
        dloss=F.relu(1-critic(real)).mean()+F.relu(1+critic(fake.detach())).mean()
        dopt.zero_grad(); dloss.backward(); dopt.step()
        critic.requires_grad_(False)
        loss=harmonic+2*inter+color-.15*critic(fake).mean()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),3,error_if_nonfinite=True)
        opt.step(); critic.requires_grad_(True)
        if step%300==0 or step==steps:
            vals=validate()
            history.append([step,vals]); print(history[-1],flush=True)
            metric=vals[0]+2*vals[1]+vals[2]
            if metric<best:
                best=metric
                torch.save(dict(width=width,model=net.state_dict(),step=step),out/'wave.pt')
    (out/'fit.json').write_text(json.dumps(dict(steps=steps,initial=initial,history=history,seed=2719,
        training_readings=len(rows['train']),training_centers=len(train[1]),parameters=sum(p.numel() for p in net.parameters())),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('base',type=Path); p.add_argument('out',type=Path)
    p.add_argument('--steps',type=int,default=1500)
    a=p.parse_args()
    with (a.base/'student/compute.lock').open() as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fit(a.base,a.out,a.steps)
