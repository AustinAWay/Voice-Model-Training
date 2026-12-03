"""Pretrain on missing words, then fine-tune on literary emotions."""
import json
from copy import deepcopy

import torch
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, trainers
from torch import nn
from torch.nn import functional as F

from literary_segments import LABELS, additional_cues, examples, partitions, shingles
from literary_tales import primary_votes, training_sentences
from train_go_votes import load
from train_literary_segments import OUT, ROOT

WIDTH = 96
LENGTH = 80
DIRECTORY = ROOT/'models/literary-masked'


class Reader(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.words = nn.Embedding(size, WIDTH, padding_idx=0)
        self.positions = nn.Embedding(LENGTH, WIDTH)
        layer = nn.TransformerEncoderLayer(WIDTH, 4, 192, dropout=.1, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, 3, enable_nested_tensor=False)
        self.emotions = nn.Linear(WIDTH, len(LABELS))

    def forward(self, tokens):
        keep = tokens != 0
        x = self.words(tokens) + self.positions(torch.arange(tokens.size(1)))
        return self.encoder(x, src_key_padding_mask=~keep)

    def classify(self, tokens):
        hidden = self(tokens)
        return self.emotions(hidden.masked_fill(tokens.eq(0).unsqueeze(-1), -1e4).amax(1))


def encode(tokenizer, texts):
    ids = [t.ids[:LENGTH] or [1] for t in tokenizer.encode_batch(texts)]
    return nn.utils.rnn.pad_sequence([torch.tensor(t) for t in ids],batch_first=True)


def minibatches(array, size):
    for group in torch.randperm(len(array)).split(size):
        tokens = array[group]
        yield group, tokens[:, :tokens.ne(0).sum(1).max()]


def train():
    torch.set_num_threads(3)
    torch.manual_seed(17)
    tr, dv, _, test = partitions()
    blocked = set().union(*(shingles(r['text']) for r in dv+test))
    corpus = [t for t in list(load('train')[0])+[text for text, _ in primary_votes()]+[r['text'] for r in tr]
              if t.strip() and blocked.isdisjoint(shingles(t))]
    tok = Tokenizer(models.BPE(unk_token='[UNK]'))
    tok.normalizer = normalizers.Lowercase()
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.train_from_iterator(corpus,trainers.BpeTrainer(vocab_size=4096,special_tokens=['[PAD]','[UNK]','[MASK]'],show_progress=False))
    DIRECTORY.mkdir(exist_ok=True)
    tok.save(str(DIRECTORY/'tokenizer.json'))
    x = encode(tok,corpus)
    rows = examples(tr)
    supervised = [(r[i],r[2],1.) for r in rows for i in (0,1)]+additional_cues(tr)
    supervised += [(t,y,.7*w) for t,y,w in training_sentences(dv+test,individual=True)]
    sx = encode(tok,[r[0] for r in supervised])
    sy = torch.tensor([LABELS.index(r[1]) for r in supervised])
    weight = torch.tensor([r[2] for r in supervised])
    dev = examples(dv)
    dx = encode(tok,[r[0] for r in dev])
    dy = torch.tensor([LABELS.index(r[2]) for r in dev])
    base = Reader(tok.get_vocab_size())
    optimizer = torch.optim.AdamW(base.parameters(),lr=.0006)
    best = -1
    results = []
    for epoch in range(21):
        if epoch:
            total = count = 0
            for _, batch in minibatches(x,64):
                mask = batch.ne(0) & (torch.rand(batch.shape)<.15)
                if not mask.any():
                    continue
                h = base(batch.masked_fill(mask,2))[mask]
                loss = F.cross_entropy(F.linear(h,base.words.weight),batch[mask])
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(base.parameters(),1.)
                optimizer.step()
                total += loss.item()*int(mask.sum())
                count += int(mask.sum())
            print('Masked epoch',epoch,'loss',round(total/count,4),flush=True)
        if epoch not in (0,1,5,10,20):
            continue
        for lr in (.0003,.001):
            net = deepcopy(base)
            opt = torch.optim.AdamW(net.parameters(),lr=lr)
            curve = []
            for step in range(12):
                net.train()
                for ids,batch in minibatches(sx,48):
                    loss = (F.cross_entropy(net.classify(batch),sy[ids],reduction='none')*weight[ids]).mean()
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(),1.)
                    opt.step()
                net.eval()
                with torch.no_grad():
                    hits = int((net.classify(dx).argmax(1)==dy).sum())
                curve.append(hits)
                if hits>best:
                    best=hits
                    torch.save(dict(state=net.state_dict(),epoch=epoch,step=step+1,lr=lr,dev=hits),DIRECTORY/'selected.pt')
            results.append(dict(pretraining_epochs=epoch,lr=lr,dev_correct=curve))
            (OUT/'masked.json').write_text(json.dumps(dict(dev=len(dev),pretraining_texts=len(corpus),runs=results),indent=2)+'\n')
            print('Fine-tuned',epoch,lr,max(curve),flush=True)


if __name__=='__main__':
    train()
