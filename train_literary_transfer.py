"""Learn a text representation from reader votes before fitting literary emotion labels."""
import json

import numpy as np
import torch
from sklearn.feature_extraction.text import HashingVectorizer
from torch import nn
from torch.nn import functional as F

from literary_segments import LABELS, additional_cues, examples, partitions, shingles
from literary_tales import training_sentences
from train_go_votes import load
from train_literary_segments import OUT, ROOT

BINS = 32768


def encode(texts):
    return HashingVectorizer(n_features=BINS, ngram_range=(1, 2), alternate_sign=False,
                             norm='l1').transform(texts).astype('float32')


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.EmbeddingBag(BINS, 64, mode='sum')
        self.shared = nn.Sequential(nn.Linear(64, 64), nn.ReLU())
        self.votes = nn.Linear(64, 28)
        self.emotions = nn.Linear(64, len(LABELS))

    def forward(self, x, head):
        ids = torch.from_numpy(x.indices.astype('int64'))
        offsets = torch.from_numpy(x.indptr[:-1].astype('int64'))
        pooled = self.embedding(ids, offsets, per_sample_weights=torch.from_numpy(x.data))
        return head(self.shared(pooled))


def updates(net, x, targets, weights, epochs, rate, pretrain):
    opt = torch.optim.Adam(net.parameters(), lr=rate)
    rng = np.random.default_rng(17)
    for epoch in range(1, epochs+1):
        for batch in np.array_split(rng.permutation(x.shape[0]), (x.shape[0]+127)//128):
            head = net.votes if pretrain else net.emotions
            scores = net(x[batch], head)
            if pretrain:
                loss = F.binary_cross_entropy_with_logits(scores, targets[batch])
            else:
                loss = (F.cross_entropy(scores, targets[batch], reduction='none') * weights[batch]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        yield epoch


def run():
    torch.set_num_threads(2)
    torch.manual_seed(17)
    tr, dv, _, test = partitions()
    raw, targets, _ = load('train')
    blocked = set().union(*(shingles(r['text']) for r in dv+test))
    keep = [i for i,t in enumerate(raw) if blocked.isdisjoint(shingles(t))]
    pre_x = encode([raw[i] for i in keep])
    pre_y = torch.tensor(targets[keep], dtype=torch.float32)
    rows = examples(tr)
    fit = [(r[i],r[2],1.) for r in rows for i in (0,1)] + additional_cues(tr)
    fit += [(t,y,.7*w) for t,y,w in training_sentences(dv+test,individual=True)]
    x = encode([r[0] for r in fit])
    y = torch.tensor([LABELS.index(r[1]) for r in fit])
    w = torch.tensor([r[2] for r in fit])
    dev = examples(dv)
    dx = encode([r[0] for r in dev])
    dy = torch.tensor([LABELS.index(r[2]) for r in dev])
    best = -1
    curves = []
    base = Reader()
    for stage in (0, 5, 15):
        if stage:
            for epoch in updates(base,pre_x,pre_y,None,5 if stage==5 else 10,.001,True):
                print('Vote pretraining',stage,epoch,flush=True)
        for rate in (.001,.004):
            net = Reader()
            net.load_state_dict(base.state_dict())
            curve = []
            for epoch in updates(net,x,y,w,30,rate,False):
                with torch.no_grad():
                    correct = int((net(dx,net.emotions).argmax(1)==dy).sum())
                curve.append(correct)
                if correct > best:
                    best = correct
                    torch.save(dict(state=net.state_dict(),labels=LABELS,pretraining_epochs=stage,
                                    epoch=epoch,rate=rate),ROOT/'models/literary-transfer.pt')
            curves.append(dict(pretraining_epochs=stage,rate=rate,correct=curve))
            (OUT/'vote-pretraining.json').write_text(json.dumps(dict(dev=len(dev),curves=curves,
                pretraining_comments=len(keep),best=best),indent=2)+'\n')
            print(stage,rate,max(curve),flush=True)


if __name__=='__main__':
    run()
