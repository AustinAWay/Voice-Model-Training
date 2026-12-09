"""Train spectral and aperiodicity predictions on aligned project vowel frames."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

from darian_voice import Voice
from darian_vowel_resynthesis import VowelRenderer


@torch.no_grad()
def extract(rows, corpus, model, renderer, pulse=False):
    parts = []
    for row in rows:
        data = torch.load(corpus/'features'/row['path'], weights_only=True)
        t, s, d = (torch.tensor(row[k]) for k in ('tokens','stress','durations'))
        style = torch.tensor([model.config.speakers.index(row['speaker'])])
        args = []
        def capture(module, inputs):
            args.extend(inputs[:2])
        with patch.object(model, 'predict_durations', return_value=d[None]), model.vocoder.register_forward_pre_hook(capture):
            wave = model.synthesize(t[None], s[None], torch.tensor([len(t)]), style)[0][0]
        hidden, hz = (v[0] for v in args)
        active = model.vowel_tokens[t.repeat_interleave(d)]
        if pulse:
            from darian_vowel_pulse_shape import relative_harmonics
            unit, amplitude = relative_harmonics(wave, hz)
            target, strength = relative_harmonics(data['wave'], 200*data['prosody'][:,0].exp())
            active &= data['prosody'][:,1] > .5
            weight = (strength/(strength.amax(-1,keepdim=True)+1e-5)).sqrt()
            parts.append(torch.cat((hidden,unit.real,unit.imag,amplitude,target.real,target.imag,weight),-1)[active])
            continue
        base = renderer.analyze(wave, hz)[0]
        target = renderer.analyze(data['wave'], 200*data['prosody'][:,0].exp())[0]
        parts.append(torch.cat((hidden, hz[:,None], base, target), -1)[active])
    return torch.cat(parts)


def main(root, out, steps, pulse=False):
    torch.manual_seed(241)
    out.mkdir(exist_ok=True)
    corpus = root/'student/darian-tiny-voca-wide'
    voice = Voice(root/'student/darian-pulse-repair/bundle')
    model = voice.model
    hidden = model.config.channels
    renderer = VowelRenderer(hidden)
    rows = {s:[json.loads(l) for l in (corpus/'annotations'/f'{s}.jsonl').read_text().splitlines()]
            for s in ('train','validation','test')}
    hashes = {s:{r['text_hash'] for r in rr} for s,rr in rows.items()}
    assert hashes['train'].isdisjoint(hashes['validation'] | hashes['test'])
    train, dev = [extract(rows[s], corpus, model, renderer, pulse) for s in ('train','validation')]
    from darian_vowel_pulse_shape import VowelPulseShape
    head = VowelPulseShape(hidden) if pulse else renderer.head
    opt = torch.optim.AdamW(head.parameters(), lr=.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.0001)
    def loss(batch):
        if pulse:
            h, re, im, amp, tr, ti, weight = batch.split((hidden,16,16,16,16,16,16),-1)
            err = (head(h,torch.complex(re,im),amp)-torch.complex(tr,ti)).abs().square()
            return (err*weight).sum()/weight.sum().clamp_min(1)
        h, f, base, target = batch.split((hidden,1,160,160), -1)
        err = F.smooth_l1_loss(renderer.predict(h, f[:,0], base), target, reduction='none')
        return err[:,:80].mean() + .45*err[:,80:].mean()
    best = float('inf')
    record = []
    for step in range(steps+1):
        if step%100==0 or step==steps:
            with torch.no_grad():
                value = float(loss(dev))
            record.append([step, value])
            if value < best:
                best = value
                torch.save(dict(hidden=hidden, head=head.state_dict(), step=step), out/('pulse.pt' if pulse else 'renderer.pt'))
        if step==steps:
            break
        opt.zero_grad()
        loss(train[torch.randint(len(train),(384,))]).backward()
        opt.step()
        schedule.step()
    report = dict(train_readings=len(rows['train']), train_frames=len(train), validation_frames=len(dev),
                  curves=record, renderer_parameters=sum(p.numel() for p in head.parameters()),
                  total_parameters=voice.parameters+sum(p.numel() for p in head.parameters()))
    (out/('pulse-fit.json' if pulse else 'fit.json')).write_text(json.dumps(report, indent=2)+'\n')
    print(report, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('base', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--steps', type=int, default=2400)
    p.add_argument('--pulse', action='store_true')
    a = p.parse_args()
    main(a.base, a.out, a.steps, a.pulse)
