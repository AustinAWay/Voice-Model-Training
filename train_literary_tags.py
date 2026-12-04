"""Predict masked narrative tokens, then tag emotion cues from passage text."""
import argparse
import hashlib
import json
import os
from collections import defaultdict
from copy import deepcopy

import torch
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, trainers
from torch.nn import functional as F

from literary_segments import LABELS, examples, partitions, shingles
from literary_tales import primary_votes, story_cues
from train_literary_masked import LENGTH, Reader, encode, minibatches
from train_literary_segments import OUT, ROOT

DIRECTORY = ROOT / 'models/literary-tags'


def save(value, path):
    temporary = path.with_suffix('.tmp')
    torch.save(value, temporary)
    os.replace(temporary, path)


def targets(tokenizer, passages):
    sequences, labels = [], []
    for text, spans in passages.items():
        encoding = tokenizer.encode(text)
        for start in range(0, len(encoding.ids), LENGTH):
            offsets = encoding.offsets[start:start + LENGTH]
            target = torch.zeros(len(offsets), len(LABELS))
            for a, b, label in spans:
                for i, (left, right) in enumerate(offsets):
                    if left < b and right > a:
                        target[i, LABELS.index(label)] = 1
            sequences.append(torch.tensor(encoding.ids[start:start + LENGTH]))
            labels.append(target)
    pad = torch.nn.utils.rnn.pad_sequence
    return pad(sequences, batch_first=True), pad(labels, batch_first=True)


def chunks(tokenizer, texts):
    chunks = [torch.tensor(encoded.ids[i:i+LENGTH]) for encoded in tokenizer.encode_batch(texts)
              for i in range(0,len(encoded.ids),LENGTH)]
    return torch.nn.utils.rnn.pad_sequence(chunks, batch_first=True)


def ranking_examples(rows, held):
    from literary_events import event_examples
    from literary_tales import training_sentences
    protected = {r['text'].casefold() for r in held}
    blocked = set().union(*(shingles(t) for t in protected))
    examples_by_label = [(r[0],r[2],1.) for r in examples(rows)]
    examples_by_label.extend((t,y,.7*w) for t,y,w in training_sentences(held,individual=True))
    examples_by_label.extend((t,y,.175*w) for t,y,w in event_examples()
                             if t not in protected and blocked.isdisjoint(shingles(t)))
    return examples_by_label


def adjacent_loss(model, batch):
    lengths = batch.ne(0).sum(1)
    valid = lengths >= 8
    if valid.sum() < 2:
        return None
    batch, lengths = batch[valid], lengths[valid]
    middle = lengths // 2
    width = int((lengths-middle).max())
    offsets = torch.arange(width)[None,:]
    left = batch[:, :width].masked_fill(offsets >= middle[:,None], 0)
    indices = (middle[:,None] + offsets).clamp(max=batch.size(1)-1)
    right = batch.gather(1, indices).masked_fill(offsets >= (lengths-middle)[:,None], 0)
    views = torch.cat((left,right))
    hidden = model(views).masked_fill(views.eq(0).unsqueeze(-1),0)
    pooled = F.normalize(hidden.sum(1),dim=1)
    first, second = pooled.chunk(2)
    similarity = first @ second.T / .08
    target = torch.arange(len(first))
    return (F.cross_entropy(similarity,target) + F.cross_entropy(similarity.T,target))/2


def run(joint=False, adjacent=False, extended=False):
    if extended and not adjacent:
        raise ValueError('Extended corpus comparison requires adjacent pretraining')
    joint = joint or adjacent
    directory = DIRECTORY.with_name('literary-novel-joint') if joint else DIRECTORY
    if adjacent:
        directory = DIRECTORY.with_name('literary-adjacent-extended' if extended else 'literary-adjacent')
    torch.manual_seed(17)
    torch.set_num_threads(3)
    train, dev, _, historical = partitions()
    protected = [r['text'] for r in dev + historical]
    blocked = set().union(*(shingles(t) for t in protected))
    exact = {t.casefold() for t in protected}

    def allowed(text):
        return text.casefold() not in exact and blocked.isdisjoint(shingles(text))

    corpus = sorted({r['text'] for r in train} | {t for t, _ in primary_votes() if t and allowed(t)})
    ranking = []
    if joint:
        from literary_books import training_paragraphs
        corpus = sorted(set(corpus).union(training_paragraphs(dev+historical, extended=extended)))
        ranking = ranking_examples(train,dev+historical)
    passages = defaultdict(set)
    for row in train:
        for edge in row['relations']:
            cue = edge['cue']
            if edge['relation_annotators'] and cue['type'] in LABELS and cue['modifier'] != 'negated':
                passages[row['text']].add((cue['start'], cue['end'], cue['type']))
    for text, cue, label in story_cues():
        if allowed(text) and text.count(cue) == 1:
            a = text.index(cue)
            passages[text].add((a, a + len(cue), label))

    directory.mkdir(exist_ok=True)
    token_path = directory / 'tokenizer.json'
    if token_path.exists():
        tok = Tokenizer.from_file(str(token_path))
    else:
        tok = Tokenizer(models.BPE(unk_token='[UNK]'))
        tok.normalizer = normalizers.Lowercase()
        tok.pre_tokenizer = pre_tokenizers.Whitespace()
        tok.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=2048,
            special_tokens=['[PAD]', '[UNK]', '[MASK]'], show_progress=False))
        tok.save(str(token_path))
    x = chunks(tok, corpus) if joint else encode(tok, corpus)
    if joint:
        rx = encode(tok,[t for t,_,_ in ranking])
        ry = torch.tensor([LABELS.index(y) for _,y,_ in ranking])
        rw = torch.tensor([w for _,_,w in ranking])
    sx, sy = targets(tok, passages)
    dev_rows = examples(dev)
    dx = encode(tok, [r[0] for r in dev_rows])
    dy = torch.tensor([LABELS.index(r[2]) for r in dev_rows])
    model = Reader(tok.get_vocab_size())
    opt = torch.optim.AdamW(model.parameters(), lr=.0006)
    fingerprint = hashlib.sha256(json.dumps([corpus, [(t, sorted(s)) for t, s in passages.items()],
        token_path.read_text(), dev_rows], ensure_ascii=False).encode()).hexdigest()
    if joint:
        fingerprint = hashlib.sha256((fingerprint + json.dumps(ranking)).encode()).hexdigest()
    state_path = directory / 'resume.pt'
    start, best, results = 0, -1, []
    if state_path.exists():
        state = torch.load(state_path, map_location='cpu', weights_only=True)
        if state['fingerprint'] != fingerprint:
            raise ValueError('Training inputs changed')
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['rng'])
        start, best, results = state['next_epoch'], state['best'], state['results']
    print(f'{len(corpus)} narrative texts, {len(passages)} tagged passages, starting epoch {start}', flush=True)
    for epoch in range(start, 9):
        if epoch:
            for _, batch in minibatches(x, 48):
                if adjacent:
                    loss = adjacent_loss(model,batch)
                else:
                    mask = batch.ne(0) & (torch.rand(batch.shape) < .15)
                    if not mask.any():
                        continue
                    hidden = model(batch.masked_fill(mask, 2))[mask]
                    loss = F.cross_entropy(F.linear(hidden, model.words.weight), batch[mask])
                if loss is None:
                    continue
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                opt.step()
        if epoch in ((1, 4, 8) if adjacent else (0, 1, 4, 8)):
            net = deepcopy(model)
            tune = torch.optim.AdamW(net.parameters(), lr=.001)
            curve = []
            for step in range(12):
                net.train()
                for ids, batch in minibatches(sx, 32):
                    logits = net.emotions(net(batch))
                    valid = batch.ne(0)
                    gold = sy[ids, :batch.size(1)][valid]
                    if joint:
                        annotated = gold.sum(1)>0
                        if not annotated.any():
                            continue
                        soft = gold[annotated]
                        soft = soft / soft.sum(1,keepdim=True)
                        loss = -(soft*logits[valid][annotated].log_softmax(1)).sum(1).mean()
                    else:
                        loss = F.binary_cross_entropy_with_logits(logits[valid], gold,
                            pos_weight=torch.full((len(LABELS),), 12.))
                    tune.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
                    tune.step()
                if joint:
                    for ids,batch in minibatches(rx,48):
                        logits = net.emotions(net(batch)).masked_fill(batch.eq(0).unsqueeze(-1),-1e4).amax(1)
                        loss = (F.cross_entropy(logits,ry[ids],reduction='none')*rw[ids]).mean()
                        tune.zero_grad()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
                        tune.step()
                net.eval()
                with torch.no_grad():
                    scores = net.emotions(net(dx)).masked_fill(dx.eq(0).unsqueeze(-1), -1e4).amax(1)
                    hits = int((scores.argmax(1) == dy).sum())
                curve.append(hits)
                if hits > best:
                    best = hits
                    save(dict(state=net.state_dict(), epoch=epoch, step=step+1, dev=hits), directory/'selected.pt')
            results.append({('adjacent_epochs' if adjacent else 'masked_epochs'): epoch, 'dev_correct': curve})
        save(dict(model=model.state_dict(), optimizer=opt.state_dict(), rng=torch.get_rng_state(),
            next_epoch=epoch+1, best=best, results=results, fingerprint=fingerprint), directory/'resume.pt')
        report = OUT / ('novel-joint.json' if joint else 'narrative-tags.json')
        if adjacent:
            report = OUT / (directory.name.removeprefix('literary-')+'.json')
        tmp = report.with_suffix('.tmp')
        tmp.write_text(json.dumps(dict(dev=len(dy), narratives=len(corpus), tagged_passages=len(passages),
            completed_epoch=epoch, best=best, runs=results), indent=2) + '\n')
        tmp.replace(report)
        print('Completed epoch', epoch, 'best development hits', best, flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--joint',action='store_true')
    parser.add_argument('--adjacent',action='store_true')
    parser.add_argument('--extended',action='store_true')
    run(**vars(parser.parse_args()))
