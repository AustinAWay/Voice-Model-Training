"""Fit a conditional acoustic correction on training texts, select on validation."""
import argparse
import fcntl
import json
from pathlib import Path
from unittest.mock import patch

import torch
from darian_excitation import analyze
from darian_voice import Voice
from darian_vowel_input import InputCorrection
from render_compact_decoder import sha


def run(base, out):
    torch.manual_seed(2561)
    student = base/'student'
    corpus = student/'darian-tiny-voca-wide'
    voice = Voice(student/'darian-excitation-20261209/bundle',student/'darian-trained-vowels-20261209/vowels.pt')
    model = voice.model
    model.use_vowel_filter = True
    decoder = model.vocoder.decoder
    decoder.gate_pulses = True
    net = InputCorrection(model.config.vocab_size,len(model.config.speakers))
    post = model.vowel_filter
    rows = {s:[json.loads(x) for x in (corpus/'annotations'/f'{s}.jsonl').read_text().splitlines()] for s in ('train','validation','test')}
    seen = set()
    for group in rows.values():
        hashes = {r['text_hash'] for r in group}
        assert hashes.isdisjoint(seen)
        seen.update(hashes)
    @torch.no_grad()
    def prepare(row):
        tokens,durations,stress = (torch.tensor(row[k]) for k in ('tokens','durations','stress'))
        speaker = torch.tensor(model.config.speakers.index(row['speaker']))
        saved = []
        def capture(module,args,output):
            saved.append((args[0],output[1]))
        hook = decoder.register_forward_hook(capture)
        try:
            with patch.object(model,'predict_durations',return_value=durations[None]):
                original = model.synthesize(tokens[None],stress[None],torch.tensor([len(tokens)]),speaker[None])[0][0]
        finally:
            hook.remove()
        features,pitch = saved[0]
        ref = torch.load(corpus/'features'/row['path'],weights_only=True)['wave']
        return original,features,pitch,tokens,durations,speaker,ref

    out.mkdir()
    parts = []
    for row in rows['train']:
        _,features,_,tokens,durations,speaker,ref = prepare(row)
        cols = net.columns(features,tokens,durations,speaker)
        mask = post.vowels[cols[1][:,1]]
        target = analyze(ref[None])[0,:-1].reshape(-1,25,4).mean(-1)-cols[0]
        parts.append(tuple(t[mask] for t in (*cols,target)))
    *cols, targets = map(torch.cat,zip(*parts))
    del parts
    validation = list(map(prepare,rows['validation']))
    @torch.no_grad()
    def evaluate(examples):
        errors = []
        for original,features,pitch,tokens,durations,speaker,ref in examples:
            changed = net.render(model,original,features,pitch,tokens,durations,speaker)
            ids = tokens.repeat_interleave(durations)
            mask = post.vowels[ids]
            outside = ~mask.repeat_interleave(256)
            assert torch.equal(changed[outside],original[outside])
            owners = torch.arange(len(tokens)).repeat_interleave(durations)
            mask[:2] = mask[-2:] = False
            mask[2:-2] &= owners[:-4]==owners[4:]
            if mask.any():
                desc = [post.describe(post.spectrum(w).abs().square()[:-1])[mask] for w in (ref,original,changed)]
                errors.append(torch.stack([torch.stack([a.mean() for a in (x-desc[0]).abs().chunk(2,-1)]) for x in desc[1:]]))
        return torch.stack(errors).mean(0).tolist()

    opt = torch.optim.AdamW(net.parameters(),lr=.001)
    best = float('inf')
    history = []
    for step in range(1,1501):
        idx = torch.randint(len(targets),(256,))
        correction = net(*(x[idx] for x in cols))
        err = (correction-targets[idx]).abs()
        loss = (err*(.4+.6*(cols[0][idx]+targets[idx]+5).sigmoid())).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step%300==0:
            scores = evaluate(validation)
            history.append([step,scores])
            print(history[-1],flush=True)
            if sum(scores[1])<best:
                best = sum(scores[1])
                torch.save(dict(model=net.state_dict(),step=step),out/'input.pt')
    best = torch.load(out/'input.pt',weights_only=True)
    net.load_state_dict(best['model'])
    test = evaluate(map(prepare,rows['test']))
    report = dict(training_frames=len(targets),readings={k:len(v) for k,v in rows.items()},history=history,
                  selected=best['step'],test=test,parameters=voice.parameters+sum(p.numel() for p in net.parameters()),
                  metrics='Rows: current and input correction. Columns: vowel log-power and log-flatness MAE. Fixed durations, predicted acoustics and original oscillator pitch.',
                  checkpoint=sha(out/'input.pt'))
    (out/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('base',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    with (a.base/'student/compute.lock').open() as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(a.base,a.out)
