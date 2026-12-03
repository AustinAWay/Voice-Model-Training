"""Joint neural passage reader. All encoder and prediction weights start random."""
import hashlib
import json
import random
import re
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, trainers

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data/emotion-v2/prepared'
SPEECH=ROOT/'data/readings-v3'
OUT=ROOT/'models/passage-v3'
VOICE=['anger','disgust','fear','joy','neutral','sadness']
BOUND=re.compile(r'(?<=[.!?;])\s+|\n+|\s+(?=(?:but|yet|although|however)\b)',re.I)
def read(path):
    return [json.loads(line) for line in path.open()]
def spans(text):
    start=0
    for end in [m.end() for m in BOUND.finditer(text)]+[len(text)]:
        a=start+len(text[start:end])-len(text[start:end].lstrip())
        b=start+len(text[start:end].rstrip())
        if a<b:yield a,b
        start=end
def ids(tok,text):
    return tok.encode(text).ids
def windows(tok,text,a,b):
    center=ids(tok,text[a:b])
    left=ids(tok,text[max(0,a-800):a])[-48:]
    right=ids(tok,text[b:b+800])[:48]
    return [(center[i:i+96],left,right) for i in range(0,max(1,len(center)),96)]
def pad(seq):
    out=torch.zeros((len(seq),max(1,max(map(len,seq)))),dtype=torch.long)
    for i,s in enumerate(seq):
        if s:out[i,:len(s)]=torch.tensor(s)
    return out
class Reader(nn.Module):
    def __init__(self,size,n):
        super().__init__()
        self.emb=nn.Embedding(size,72,padding_idx=0)
        self.conv=nn.Conv1d(72,96,3,padding=1)
        self.mix=nn.Sequential(nn.Linear(96*2,128),nn.LayerNorm(128),nn.GELU(),nn.Dropout(.20))
        self.emotion=nn.Linear(128,n)
        self.context=nn.Linear(72*2,n,bias=False)
        self.performed=nn.Linear(128,len(VOICE))
        self.acoustic=nn.Linear(128,2)
    def average(self,x):
        return self.emb(x).sum(1)/x.ne(0).sum(1,keepdim=True).clamp_min(1)
    def forward(self,targets,left,right):
        z=F.gelu(self.conv(self.emb(targets).transpose(1,2))).transpose(1,2)
        mask=targets.ne(0).unsqueeze(2)
        mean=(z*mask).sum(1)/mask.sum(1).clamp_min(1)
        peak=z.masked_fill(~mask,-1e4).amax(1)
        h=self.mix(torch.cat([mean,peak],1))
        scene=self.context(torch.cat([self.average(left),self.average(right)],1))
        return self.emotion(h)+scene.tanh(),self.performed(h),self.acoustic(h)

class Predictor:
    def __init__(self):
        self.tok=Tokenizer.from_file(str(OUT/'tokenizer.json'))
        ck=torch.load(OUT/'reader.pt',map_location='cpu',weights_only=True)
        self.labels=ck['labels']; self.cut=ck['threshold']
        self.cuts=dict.fromkeys(self.labels,self.cut)
        self.neutral_weight=1.
        cal=OUT/'calibration.json'
        if cal.exists():
            config=json.loads(cal.read_text())
            if config['checkpoint_sha256']==hashlib.sha256((OUT/'reader.pt').read_bytes()).hexdigest():
                self.cuts.update(config['thresholds']);self.neutral_weight=config['neutral_weight']
        self.model=Reader(self.tok.get_vocab_size(),len(self.labels));self.model.load_state_dict(ck['weights']);self.model.eval()
    @torch.inference_mode()
    def predict(self,text,include_scores=False):
        output=[]
        for a,b in spans(text):
            chunks=windows(self.tok,text,a,b)
            scores=self.model(*[pad(s) for s in zip(*chunks)])[0].sigmoid().mean(0).tolist()
            tagged={e:s for e,s in sorted(zip(self.labels,scores),key=lambda p:-p[1]) if e!='neutral' and s>=self.cuts[e] and s>self.neutral_weight*scores[-1]}
            span=dict(start=a,end=b,text=text[a:b],emotions=tagged)
            if include_scores:
                span['scores']=dict(zip(self.labels,scores))
            output.append(span)
        return output
