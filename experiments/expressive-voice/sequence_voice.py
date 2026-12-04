"""Train a contextual phone encoder and harmonic/noise waveform head from scratch."""
import fcntl
import json
import math
import random
import re
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from pilot import fingerprint, save_json
from sequence_voice_data import BINS, FFT, HOP, OUT, load, spelling
from six_emotions import CUES
from student import RATE, ROOT, pronunciation

WINDOW = 96


class Reader(nn.Module):
    def __init__(self, vocabulary):
        super().__init__()
        hidden = 320
        self.vocabulary = vocabulary
        self.phones = nn.Embedding(len(vocabulary)+1,hidden,padding_idx=0)
        self.emotions = nn.Embedding(len(CUES),hidden)
        self.layers = nn.ModuleList([nn.TransformerEncoderLayer(hidden,5,1408,.1,batch_first=True,norm_first=True)
                                     for _ in range(3)])
        self.length = nn.Linear(hidden,1)
        self.frames = nn.Sequential(nn.Conv1d(hidden+1,192,5,padding=2),nn.GELU(),
                                    nn.Conv1d(192,192,5,padding=2),nn.GELU(),
                                    nn.Conv1d(192,BINS+3,1))
        self.register_buffer("window",torch.hann_window(FFT))
        self.register_buffer("freq",torch.exp(-math.log(10000)*torch.arange(0,hidden,2)/hidden))

    def encode(self, phones, cues):
        positions=torch.arange(phones.shape[1])[:,None]*self.freq
        position=torch.stack([positions.sin(),positions.cos()],dim=-1).flatten(1)
        emotion=self.emotions(cues)
        h=self.phones(phones)+(emotion[:,None] if cues.ndim==1 else emotion)+position
        for layer in self.layers:h=layer(h,src_key_padding_mask=phones.eq(0))
        return h,self.length(h).squeeze(-1)

    def acoustics(self,h,owner,position):
        selected=h.gather(1,owner[:,:,None].expand(-1,-1,h.shape[-1]))
        frame=self.frames(torch.cat((selected,position[:,:,None]),-1).transpose(1,2)).transpose(1,2)
        return frame[:,:,:BINS]-2,frame[:,:,BINS]+5,frame[:,:,BINS+1],frame[:,:,BINS+2]

    def waveform(self, bands, log_pitch, voiced, mixture):
        # The learned head controls magnitude and excitation mix. Phase advances continuously.
        # Supervision for pitch comes from recordings. No recording is needed for inference.
        n=(bands.shape[1]-1)*HOP
        pitch=F.interpolate(log_pitch.clamp(4,6.25).exp()[:,None],size=n,mode="linear",align_corners=False)[:,0]
        phase=torch.cumsum(pitch/RATE,dim=-1)
        pulse=(phase.floor()!=F.pad(phase[:,:-1].floor(),(1,0))).float()
        source=torch.stft(pulse,FFT,HOP,window=self.window,return_complex=True)
        noise=torch.stft(torch.randn_like(pulse),FFT,HOP,window=self.window,return_complex=True)
        mix=(voiced.sigmoid()*mixture.sigmoid())[:,None]
        phasor=mix*source/(source.abs()+1e-5)+(1-mix)*noise/(noise.abs()+1e-5)
        magnitude=F.interpolate(bands,size=FFT//2+1,mode="linear",align_corners=True).clamp(-8,6).exp().transpose(1,2)
        return torch.istft(magnitude*phasor,FFT,HOP,window=self.window,length=n)


def ownership(durations):
    return np.repeat(np.arange(len(durations)),durations),np.concatenate(
        [np.linspace(-1,1,n,dtype='float32') for n in durations if n])


def batch(rows,vocabulary,rng,starts=None):
    ids=torch.nn.utils.rnn.pad_sequence([torch.tensor([vocabulary.get(p,0) for p in r['phones']]) for r in rows],batch_first=True)
    durations=torch.nn.utils.rnn.pad_sequence([torch.from_numpy(r['durations']) for r in rows],batch_first=True)
    owners=[];positions=[];spectra=[];pitches=[];waves=[]
    for i,r in enumerate(rows):
        start=rng.randrange(len(r['pitch'])-WINDOW+1) if starts is None else starts[i]
        sl=slice(start,start+WINDOW)
        o,pos=ownership(r['durations'])
        owners.append(o[sl]);positions.append(pos[sl]);spectra.append(r['bands'][sl]);pitches.append(r['pitch'][sl])
        waves.append(r['wave'][start*HOP:(start+WINDOW-1)*HOP])
    return (ids,torch.tensor([CUES.index(r['cue']) for r in rows]),durations,
            *(torch.from_numpy(np.stack(v)) for v in (owners,positions,spectra,pitches,waves)))


def loss(model,data):
    ids,cues,durations,owner,pos,target,f0,wave=data
    h,dt=model.encode(ids,cues)
    bands,p,v,mix=model.acoustics(h,owner,pos)
    voiced=f0>0
    value=F.smooth_l1_loss(dt[ids!=0],torch.log1p(durations.float())[ids!=0])+F.l1_loss(bands,target)
    value+=F.binary_cross_entropy_with_logits(v,voiced.float())
    if voiced.any():value+=F.l1_loss(p[voiced],f0[voiced].log())
    pred=model.waveform(bands,p,v,mix)
    for size in (256,512):
        window=torch.hann_window(size)
        def spec(x):return torch.stft(x,size,size//4,window=window,return_complex=True).abs()
        a,b=spec(pred),spec(wave)
        value=value+.2*F.l1_loss(torch.log(a+.01),torch.log(b+.01))
    return value


def train():
    rows,skipped=load()
    usable=[r for r in rows if len(r['pitch'])>=WINDOW]
    training=[r for r in usable if r['split']=='train']
    dev=[r for r in usable if r['split']=='dev']
    for name,split in (("training",training),("development",dev)):
        if {r["cue"] for r in split} != set(CUES):
            raise ValueError(f"Aligned {name} readings must include all six cues.")
    vocab={p:i+1 for i,p in enumerate(sorted({p for r in training for p in r['phones']}))}
    model=Reader(vocab);optim=torch.optim.AdamW(model.parameters(),lr=.0004)
    gen=random.Random(127);best=float('inf');curve=[]
    start=time.monotonic()
    for epoch in range(1,26):
        model.train();gen.shuffle(training)
        for i in range(0,len(training),8):
            data=batch(training[i:i+8],vocab,gen);optim.zero_grad()
            error=loss(model,data);error.backward();nn.utils.clip_grad_norm_(model.parameters(),2.);optim.step()
        model.eval()
        with torch.no_grad(),torch.random.fork_rng():
            torch.manual_seed(61);validation_rng=random.Random(61)
            score=sum(len(dev[i:i+8])*loss(model,batch(dev[i:i+8],vocab,validation_rng)).item()
                      for i in range(0,len(dev),8))/len(dev)
        curve.append(score)
        if score<best:
            best=score;best_epoch=epoch
            tmp=OUT/'reader.tmp';torch.save(dict(state=model.state_dict(),vocabulary=vocab),tmp);tmp.replace(OUT/'reader.pt')
        print(epoch,round(score,4),flush=True)
        if epoch-best_epoch>=6:break
    save_json(OUT/'training.json',dict(parameters=sum(p.numel() for p in model.parameters()),train_clips=len(training),
              train_seconds=sum(len(r['wave']) for r in training)/RATE,dev_clips=len(dev),alignment_failures=len(skipped),
              best_epoch=best_epoch,loss_curve=curve,wall_seconds=time.monotonic()-start,sha256=fingerprint(OUT/'reader.pt')))


@torch.inference_mode()
def speak(model,text,cue="curious"):
    phones=[];emotion=[]
    for segment in re.split(r"(\[[^\]]+\])",text):
        if segment.startswith("["):
            cue=segment[1:-1].lower()
            if cue not in CUES:raise ValueError("Choose one of: "+", ".join(CUES))
            continue
        words,marks=spelling(segment)
        new=[p for w,mark in zip(words,marks) for p in [*pronunciation(w).split(),'break'+mark]]
        phones.extend(new);emotion.extend([CUES.index(cue)]*len(new))
    if not phones: raise ValueError("Enter English text.")
    ids=torch.tensor([[model.vocabulary.get(p,0) for p in phones]])
    h,dt=model.encode(ids,torch.tensor([emotion]))
    lengths=np.rint(np.expm1(dt[0].numpy().clip(0,4.3))).astype(int)
    lengths=np.maximum(lengths,[0 if p.startswith('break') else 2 for p in phones])
    if lengths.sum()<4:lengths[0]+=4-lengths.sum()
    o,pos=ownership(lengths)
    bands,p,v,mix=model.acoustics(h,torch.from_numpy(o[None]),torch.from_numpy(pos[None]))
    samples=model.waveform(bands,p,v,mix)[0].numpy()
    return np.asarray(samples*(29000/max(1e-6,np.abs(samples).max())),dtype='<i2')


def restore(checkpoint=OUT/'reader.pt'):
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
    model=Reader(saved['vocabulary']);model.load_state_dict(saved['state']);return model.eval()


if __name__=='__main__':
    torch.set_num_threads(2);torch.manual_seed(127)
    with (ROOT/'compute.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        train()
