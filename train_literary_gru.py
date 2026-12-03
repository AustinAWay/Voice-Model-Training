"""Train a bidirectional GRU on full passages and pool token scores per segment."""
import hashlib
import json
import re
from functools import lru_cache

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from literary_segments import LABELS, bounds, partitions
from predict_go_votes import model
from train_literary_segments import OUT, ROOT

CK = ROOT / 'models/literary-gru.pt'


@lru_cache(maxsize=1600)
def encode(text):
    tokens = list(re.finditer(r"\w+(?:['’]\w+)*|[^\w\s]", text))
    words = [m.group() for m in tokens]
    reader = model()
    features = []
    for width in (0, 2):
        snippets = [' '.join(words[max(0,i-width):i+width+1]) for i in range(len(words))]
        values = reader['vectorizer'].transform(snippets) @ reader['weights'].T
        features.append(np.asarray(values))
    x = torch.from_numpy(np.concatenate(features, axis=1)).float()
    return x, [(t.start(), t.end()) for t in tokens]


def token_range(tokens, a, b):
    indices = [i for i, (left, right) in enumerate(tokens) if left < b and right > a]
    return min(indices), max(indices)+1


def documents(rows):
    docs = []
    for row in rows:
        text = row['text']
        x, tokens = encode(text)
        segments = bounds(text)
        cues = {(c['start'], c['end'], c['type']) for edge in row['relations']
                for c in [edge['cue']] if edge['relation_annotators'] and
                c['modifier'] != 'negated' and c['type'] in LABELS}
        targets = []
        for a, b, label in sorted(cues):
            left, right = max(segments, key=lambda s: max(0, min(b,s[1])-max(a,s[0])))
            targets.append((token_range(tokens,left,right), token_range(tokens,a,b), LABELS.index(label)))
        if targets:
            docs.append((x, targets))
    return docs


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(56, 24, batch_first=True, bidirectional=True)
        self.head = nn.Linear(48, len(LABELS))

    def forward(self, sequences):
        packed = nn.utils.rnn.pack_sequence(sequences, enforce_sorted=False)
        packed, _ = self.gru(packed)
        hidden, _ = nn.utils.rnn.pad_packed_sequence(packed, batch_first=True)
        return self.head(hidden)


def batch(net, docs, auxiliary):
    logits = net([x for x,_ in docs])
    segment_logits, cue_logits, gold = [], [], []
    for i, (_, targets) in enumerate(docs):
        for (a,b), (l,r), label in targets:
            segment_logits.append(logits[i,a:b].logsumexp(0))
            if auxiliary:
                cue_logits.append(logits[i,l:r].mean(0))
            gold.append(label)
    scores, y = torch.stack(segment_logits), torch.tensor(gold)
    loss = F.cross_entropy(scores,y)
    if auxiliary:
        loss = loss + .5 * F.cross_entropy(torch.stack(cue_logits),y)
    return loss, int((scores.argmax(1)==y).sum()), len(y)


def train(docs, dev, auxiliary, epochs):
    torch.manual_seed(17)
    rng = np.random.default_rng(17)
    net = Reader()
    opt = torch.optim.AdamW(net.parameters(), lr=.003)
    curve = []
    for epoch in range(epochs):
        order = rng.permutation(len(docs))
        for indices in np.array_split(order, (len(order)+15)//16):
            opt.zero_grad()
            loss, _, _ = batch(net, [docs[i] for i in indices], auxiliary)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.)
            opt.step()
        if dev:
            curve.append(evaluate(net, dev)[0])
    return net, curve


@torch.no_grad()
def evaluate(net, docs):
    correct = total = 0
    for i in range(0,len(docs),16):
        _, hits, n = batch(net, docs[i:i+16], False)
        correct += hits
        total += n
    return correct, total


def run():
    torch.set_num_threads(2)
    tr, dv, pool, test = partitions()
    train_docs, dev_docs = documents(tr), documents(dv)
    curves = {}
    for auxiliary in (False, True):
        _, curves[auxiliary] = train(train_docs, dev_docs, auxiliary, 16)
    aux, epoch = max(((a, i) for a in curves for i in range(16)), key=lambda p: curves[p[0]][p[1]])
    net, _ = train(documents(pool), [], aux, epoch+1)
    torch.save(dict(state=net.state_dict(), labels=LABELS), CK)
    correct, total = evaluate(net, documents(test))
    report = dict(dev_correct=curves, dev_total=evaluate(net,dev_docs)[1], selected_epoch=epoch+1,
                  selected_auxiliary=aux, correct=correct, total=total,
                  checkpoint_sha256=hashlib.sha256(CK.read_bytes()).hexdigest())
    (OUT/'gru.json').write_text(json.dumps(report, indent=2)+'\n')
    print(report)


if __name__ == '__main__':
    run()
