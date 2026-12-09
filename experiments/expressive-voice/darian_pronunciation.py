"""Dictionary-trained fallback for English words outside the bundled lexicon."""
import argparse
import fcntl
import hashlib
import json
import string
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


class LetterPhones(nn.Module):
    letters = "'" + string.ascii_lowercase

    def __init__(self, phones):
        super().__init__()
        self.phones = phones
        self.embed = nn.Embedding(28,64,padding_idx=0)
        self.blocks = nn.ModuleList(nn.Conv1d(64,64,5,padding=2*d,dilation=d) for d in (1,2,1))
        self.output = nn.Linear(64,2*(len(phones)+1))

    def forward(self, ids):
        mask = (ids>0)[:,None]
        h = self.embed(ids).transpose(1,2)
        for block in self.blocks:
            h = (h + F.gelu(block(h)))*mask
        return self.output(h.transpose(1,2)).reshape(len(ids),-1,len(self.phones)+1)

    def ids(self, word):
        return [self.letters.index(c)+1 for c in word if c in self.letters]

    def pronounce(self, word):
        ids = self.ids(word.lower())
        if not ids:
            return []
        labels = self(torch.tensor([ids]))[0].argmax(-1).unique_consecutive().tolist()
        return [self.phones[i-1] for i in labels if i]


def fit(source,out):
    torch.set_num_threads(3)
    torch.manual_seed(913)
    entries = [(w,p.split()) for w,p in (s.split('\t',1) for s in source.read_text().splitlines() if s)
               if 1<=len(w)<=24 and all(c in LetterPhones.letters for c in w) and len(p.split())<=2*len(w)]
    held = [i for i,(w,_) in enumerate(entries) if hashlib.sha256(w.encode()).digest()[0]==0]
    exclude = set(held)
    train = [i for i in range(len(entries)) if i not in exclude]
    phones = sorted({p for i in train for p in entries[i][1]})
    model = LetterPhones(phones)
    phone_ids = {p:i+1 for i,p in enumerate(phones)}
    x=torch.zeros(len(train),24,dtype=torch.long)
    y=torch.zeros(len(train),48,dtype=torch.long)
    for k,i in enumerate(train):
        w,ps=entries[i]
        x[k,:len(w)] = torch.tensor(model.ids(w))
        y[k,:len(ps)] = torch.tensor([phone_ids[p] for p in ps])
    nx,ny = (x!=0).sum(1),(y!=0).sum(1)
    opt=torch.optim.AdamW(model.parameters(),lr=.0015)
    for step in range(4000):
        ids=torch.randint(len(x),(64,))
        scores=model(x[ids,:int(nx[ids].max())]).log_softmax(-1).transpose(0,1)
        loss=F.ctc_loss(scores,y[ids],2*nx[ids],ny[ids],zero_infinity=True)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
        opt.param_groups[0]['lr'] = .0015 if step<2800 else .00045
        opt.step()
    with torch.inference_mode():
        exact=sum(model.pronounce(entries[i][0])==entries[i][1] for i in held)
    torch.save(dict(model=model.state_dict(),phones=phones),out/'pronunciation.pt')
    (out/'pronunciation.json').write_text(json.dumps(dict(initialization='random',steps=4000,
        train_words=len(train),heldout_words=len(held),exact_heldout=exact,seed=913,
        lexicon_sha256=hashlib.sha256(source.read_bytes()).hexdigest()),indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('out',type=Path)
    args=p.parse_args()
    with (args.out.parent/'compute.lock').open() as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fit(args.source,args.out)
