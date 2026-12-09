"""Train an additional text-context predictor for level-independent vowel shape."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F
from darian_voice import Voice
from darian_vowel_context import VowelContext


@torch.no_grad()
def cache(voice, corpus, rows):
    model = voice.model
    renderer = model.renderer
    cache = []
    for row in rows:
        data = torch.load(corpus/'features'/row['path'],weights_only=True)
        tokens, stress, durations = (torch.tensor(row[k]) for k in ('tokens','stress','durations'))
        arguments = []
        def capture(module,inputs):
            arguments.extend(inputs[:2])
        # Call the frozen text performer directly to get deployment-time inputs.
        from tiny_voca.model import TinyVoca
        speaker = torch.tensor([model.config.speakers.index(row['speaker'])])
        with patch.object(model,'predict_durations',return_value=durations[None]),model.vocoder.register_forward_pre_hook(capture):
            wave = TinyVoca.synthesize(model,tokens[None],stress[None],torch.tensor([len(tokens)]),speaker)[0][0]
        hidden,hz = (x[0] for x in arguments)
        prior = renderer.predict(hidden,hz,renderer.analyze(wave,hz)[0])[:,:80]
        target = renderer.analyze(data['wave'],200*data['prosody'][:,0].exp())[0][:,:80]
        context,phones,timing = VowelContext.gather_frames(hidden,tokens,durations)
        mask = model.vowel_tokens[tokens.repeat_interleave(durations)]
        cache.append((context[mask].half(),phones[mask].short(),timing[mask],prior[mask],target[mask]))
    return [torch.cat(column) for column in zip(*cache)]


def fit(base,out):
    torch.manual_seed(617)
    corpus = base/'student/darian-tiny-voca-wide'
    voice = Voice(base/'student/darian-pulse-repair/bundle',renderer_weights=out/'envelope/renderer.pt')
    config = voice.model.config
    network = VowelContext(config.channels,config.vocab_size)
    rows = {s:[json.loads(line) for line in (corpus/'annotations'/f'{s}.jsonl').read_text().splitlines()]
            for s in ('train','validation','test')}
    hashes = {s:{r['text_hash'] for r in items} for s,items in rows.items()}
    assert hashes['train'].isdisjoint(hashes['validation']|hashes['test'])
    train, dev = [cache(voice,corpus,rows[s]) for s in ('train','validation')]
    optimizer = torch.optim.AdamW(network.parameters(),lr=.0007)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,3000,eta_min=.00005)
    def loss(context,phones,timing,prior,target):
        delta = network(context.float(),phones.long(),timing,prior)
        difference = prior+delta-target
        # This objective measures vowel color independently of recording level.
        centered = difference-difference.mean(1,keepdim=True)
        return F.smooth_l1_loss(centered,torch.zeros_like(centered),beta=.3)+.06*delta.mean(1).abs().mean()
    best = float('inf')
    history = []
    dest = out/'context'
    dest.mkdir(exist_ok=True)
    for step in range(3001):
        if step%150==0:
            with torch.no_grad():
                value = float(loss(*dev))
            history.append([step,value])
            if value<best:
                best=value
                state=torch.load(out/'envelope/renderer.pt',weights_only=True)
                state.update(context=network.state_dict(),context_step=step)
                torch.save(state,dest/'renderer.pt')
        if step==3000:break
        idx = torch.randint(len(train[0]),(384,))
        optimizer.zero_grad()
        loss(*(x[idx] for x in train)).backward()
        optimizer.step()
        schedule.step()
    report=dict(frames=len(train[0]),loss=history,total_parameters=voice.parameters+sum(p.numel() for p in network.parameters()))
    (dest/'fit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('base',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    fit(a.base,a.out)
