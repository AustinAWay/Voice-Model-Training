"""Held-out listening for the two matched phase-generator training variants."""
import argparse
import fcntl
import html
import json
from pathlib import Path
import shutil
import time

import torch
from darian_sandbox import sha
from darian_phase_clock import PhaseClockDecoder
from render_compact_decoder import write_wave


LABELS={'B':'Previous decoder B · unchanged',
        'P':'Recording-phase reference · unchanged diagnostic',
        'V':'Our trained phase program · joint phase and waveform losses',
        'W':'Our trained phase program · continuity-first loss',
        '0':'Phase program before training · diagnostic'}


def load(path):
    saved=torch.load(path,map_location='cpu',weights_only=True)
    model=PhaseClockDecoder(**saved['config']).eval().requires_grad_(False)
    model.load_state_dict(saved['model'],strict=True)
    return model,saved


def main(args):
    torch.set_num_threads(2)
    if args.out.exists():raise ValueError('Preserve previous listening outputs')
    base=args.root/'outputs/expressive-voice'
    audition=base/'vocos-audition-20261207'
    previous=audition/'phase-refinement-controls-20261208'
    refs=json.loads((previous/'manifest.json').read_text())
    paths={'V':base/'student/phase-clock-20261209','W':base/'student/phase-clock-continuity-20261209'}
    models={};saved={};fits={}
    for key,path in paths.items():
        models[key],saved[key]=load(path/'decoder.pt')
        fits[key]=json.loads((path/'result.json').read_text())
        assert fits[key]['magnitude_unchanged'] and fits[key]['step']==4000
    models['0'],initial=load(paths['V']/'initial.pt')
    _,other_initial=load(paths['W']/'initial.pt')
    for key,value in initial['model'].items():
        torch.testing.assert_close(value,other_initial['model'][key],atol=0,rtol=0)
    assert saved['V']['rng']==saved['W']['rng']
    assert saved['V']['recipe']['features']==saved['W']['recipe']['features']
    assert saved['V']['recipe']['parent_sha256']==saved['W']['recipe']['parent_sha256']
    count=sum(p.numel() for p in models['V'].parameters())
    assert count==736323
    corpus=base/'student/darian-tiny-voca-wide'
    rows=[json.loads(s) for s in (corpus/'annotations/validation.jsonl').read_text().split('\n') if s.strip()]
    args.out.mkdir(parents=True)
    report=dict(kind='trained_recurrent_phase_program',labels=LABELS,decoder_parameters=count,
                phase_program_parameters=59202,recording_phase_used_for_V_W=False,
                matched_initial_weights=True,matched_sampler_state=True,updates_each=4000,
                phase_targets='Existing real training recordings only',fits=fits,items=[],
                checkpoint_sha256={k:sha(p/'decoder.pt') for k,p in paths.items()},
                limitations=['V and W still receive recorded mel features; this is not full text-to-speech.',
                             'P borrows recording phase; V and W do not.',
                             'Phase program test texts are excluded from training.',
                             'Magnitude parent previously fitted the older Curious development sentence.',
                             'Validation improvements do not establish naturalness; awaiting listening.',
                             'Only the internal phase state is causal; the magnitude network still needs future context.'])
    page=['''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Darian · trained phase program</title><style>body{font:18px/1.5 'Avenir Next',sans-serif;background:#f7f6ef;color:#172a28;margin:0}main{max-width:880px;margin:auto;padding:30px 20px 70px}h1{font:40px Georgia}section{border-top:1px solid #bdc9c0;margin-top:32px;padding-top:20px}article{background:white;border:1px solid #c5cec6;border-radius:8px;padding:18px;margin:18px 0}audio{width:100%}summary{cursor:pointer}a{color:#17584c}</style><main><h1>A trained phase program</h1><p>V and W generate their own phase. They replace the previous phase head with a small recurrent program that carries state and integrates phase advances across frames. No recording phase or Vocos generator is used for V or W.</p><p>The frequency-strength network stays frozen. Each variant trained for 4,000 updates on the same training examples, with these test texts excluded. Only their training loss differs. Each complete decoder has 736,323 parameters, of which 59,202 form the phase program.</p><p>Start with line 1: compare V and W with P and B. These are still recorded-feature decoder tests; the text sandbox has not been changed. Quality is awaiting your verdict.</p>''']
    with torch.inference_mode():
        for number,ref in enumerate(refs['items'],1):
            row=next(r for r in rows if r['id']==ref['annotation_id'])
            feature=corpus/'features'/row['path']
            assert sha(feature)==ref['feature_sha256']
            item=torch.load(feature,map_location='cpu',weights_only=True)
            current=dict(annotation_id=row['id'],text=row['text'],style=row['speaker'],clips={})
            for key in ('B','P'):
                clip=ref['clips'][key];source=previous/clip['file']
                assert sha(source)==clip['sha256']
                target=args.out/f'{number}-{key}.wav';shutil.copyfile(source,target)
                current['clips'][key]=dict(clip,file=target.name)
            for key,model in models.items():
                started=time.monotonic();wave=model(item['mel'][None])
                current['clips'][key]=write_wave(wave,args.out/f'{number}-{key}.wav')
                current['clips'][key]['inference_seconds']=time.monotonic()-started
            page.append(f'<section><h2>Line {number} · {html.escape(row["speaker"].title())}</h2><p>{html.escape(row["text"])}</p>')
            for key in ('B','P','V','W'):
                page.append(f'<article><b>{number}{key} · {html.escape(LABELS[key])}</b><audio controls preload="metadata" src="{number}-{key}.wav"></audio></article>')
            page.append(f'<details><summary>Before phase training</summary><article><b>{number}0 · {LABELS["0"]}</b><audio controls preload="metadata" src="{number}-0.wav"></audio></article></details></section>')
            report['items'].append(current)
    sources=args.out/'sources';sources.mkdir()
    for name in ('darian_phase_clock.py','fit_phase_clock.py','render_phase_clock.py'):
        shutil.copyfile(Path(__file__).with_name(name),sources/name)
    for key,path in paths.items():
        shutil.copyfile(path/'recipe.json',args.out/f'recipe-{key}.json')
    report['sources']={p.name:sha(p) for p in sources.iterdir()}
    (args.out/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    page.append('<p><a href="manifest.json">Training, counts and limits</a></p></main><script>document.addEventListener("play",e=>{if(e.target.tagName==="AUDIO")document.querySelectorAll("audio").forEach(a=>{if(a!==e.target)a.pause()})},true)</script></html>')
    (args.out/'index.html').write_text('\n'.join(page))
    print(json.dumps(dict(out=str(args.out),clips=15,decoder_parameters=count)))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    with (args.root/'outputs/expressive-voice/student/compute.lock').open('r') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main(args)
