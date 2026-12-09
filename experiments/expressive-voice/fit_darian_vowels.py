"""Learn vowel texture from time-aligned performer predictions and corpus audio."""
import argparse
import fcntl
import json
from pathlib import Path
from unittest.mock import patch

import torch

from darian_voice import Voice
from darian_vowel_filter import HOP, VowelFilter
from render_compact_decoder import sha


def run(base, out, steps):
    torch.manual_seed(591)
    student = base/'student'
    bundle = student/'darian-excitation-20261209/bundle'
    corpus = student/'darian-tiny-voca-wide'
    voice = Voice(bundle)
    voice.model.vocoder.decoder.gate_pulses = True
    config = voice.model.config
    net = VowelFilter(config.vocab_size, len(config.speakers))
    paths = {s: corpus/'annotations'/f'{s}.jsonl' for s in ('train','validation','test')}
    splits = {s: [json.loads(line) for line in path.read_text().splitlines()] for s,path in paths.items()}
    seen = set()
    for rows in splits.values():
        hashes = {row['text_hash'] for row in rows}
        assert hashes.isdisjoint(seen)
        seen.update(hashes)
    out.mkdir()
    @torch.no_grad()
    def pair(row):
        data = torch.load(corpus/'features'/row['path'], weights_only=True)
        tokens = torch.tensor(row['tokens'])
        durations = torch.tensor(row['durations'])
        style = torch.tensor(config.speakers.index(row['speaker']))
        with patch.object(voice.model, 'predict_durations', return_value=durations[None]):
            wave = voice.model.synthesize(tokens[None], torch.tensor([row['stress']]), torch.tensor([len(tokens)]), style[None])[0][0]
        assert wave.shape == data['wave'].shape
        phones = tokens.repeat_interleave(durations)
        # Only score/train interiors with an entire analysis window inside one vowel.
        owners = torch.arange(len(tokens)).repeat_interleave(durations)
        active = net.vowels[phones].clone()
        active[:2] = active[-2:] = False
        active[2:-2] &= owners[:-4] == owners[4:]
        target = net.describe(net.spectrum(data['wave']).abs().square()[:-1])
        return wave, tokens, durations, phones, style, active, target

    chunks = []
    for idx, row in enumerate(splits['train']):
        wave, _, _, phones, style, active, target = pair(row)
        active[1::2] = False
        src = net.spectrum(wave).abs().square()[:-1]
        chunks.append((src[active].half(), phones[active], style.expand_as(phones)[active], target[active]))
        if (idx+1)%250 == 0:
            print('Prepared',idx+1,flush=True)
    power, phones, styles, targets = map(torch.cat, zip(*chunks))
    del chunks
    val = [pair(row) for row in splits['validation']]
    @torch.no_grad()
    def evaluate(examples):
        scores = []
        for wave, tokens, durations, _, style, active, target in examples:
            if not active.any():
                continue
            changed = net.render(wave, tokens, durations, style)
            outside = ~net.vowels[tokens.repeat_interleave(durations*HOP)]
            assert torch.equal(wave[outside], changed[outside])
            scores.append(torch.stack([(net.describe(net.spectrum(x).abs().square()[:-1])[active]-target[active]).abs().mean(0)
                                       for x in (wave, changed)]))
        energy, flatness = torch.stack(scores).mean(0).chunk(2,dim=-1)
        return torch.stack((energy.mean(1), flatness.mean(1)),dim=-1).tolist()
    optimizer = torch.optim.AdamW(net.parameters(), lr=.0015)
    best = float('inf')
    history = []
    for step in range(1, steps+1):
        index = torch.randint(len(power),(192,))
        p = power[index].float()
        direct, noise = net.coefficients(p, phones[index], styles[index])
        # Random complex noise models what the deployed filter adds to each bin.
        x, y = torch.randn(2,*p.shape) * (.5**.5)
        predicted = (direct*p.sqrt()+noise*x).square()+(noise*y).square()
        energy, flatness = (net.describe(predicted)-targets[index]).abs().chunk(2,-1)
        loss = energy.mean() + flatness.mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2, error_if_nonfinite=True)
        optimizer.step()
        if step%300 == 0 or step == steps:
            scores = evaluate(val)
            print(step,scores,flush=True)
            history.append([step,scores])
            if sum(scores[1]) < best:
                best = sum(scores[1])
                torch.save({'model': net.state_dict(), 'step':step},out/'vowels.pt')
    saved = torch.load(out/'vowels.pt',weights_only=True)
    net.load_state_dict(saved['model'])
    test = evaluate([pair(row) for row in splits['test']])
    report = dict(seed=591, training_frames=len(power), steps=steps, selected_step=saved['step'],
                  parameters=voice.parameters+sum(p.numel() for p in net.parameters()),
                  readings={s:len(rows) for s,rows in splits.items()}, validation_history=history, test=test,
                  metrics='Equal weight per reading, vowel interiors, recorded durations and predicted acoustics. Rows: gated, corrected. Columns: band log-power MAE, log-flatness MAE.',
                  source_sha256=sha(bundle/'voice.pt'), filter_sha256=sha(out/'vowels.pt'),
                  manifests={s:sha(p) for s,p in paths.items()})
    (out/'result.json').write_text(json.dumps(report, indent=2)+'\n')
    print('Held out',test,flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('base',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--steps',type=int,default=1500)
    args=parser.parse_args()
    with (args.base/'student/compute.lock').open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.base,args.out,args.steps)
