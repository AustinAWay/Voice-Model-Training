"""Fixed-input comparison of small and expanded recurrent phase programs."""
import argparse
import fcntl
import html
import json
from pathlib import Path
import shutil
import time

import torch
from darian_sandbox import sha
from render_phase_clock import load
from render_compact_decoder import write_wave


LABELS={'P':'Recording-phase reference · diagnostic',
        'W':'Small phase generator · 59,202 phase parameters · unchanged audio',
        'L':'Expanded phase generator · 810,498 phase parameters',
        'V':'Small phase generator · joint-loss variant · unchanged audio',
        'B':'Earlier decoder baseline · unchanged audio'}


def main(args):
    torch.set_num_threads(2)
    if args.out.exists():raise ValueError('Preserve previous listening output')
    base=args.root/'outputs/expressive-voice'
    audition=base/'vocos-audition-20261207'
    old=audition/'phase-program-20261209'
    refs=json.loads((old/'manifest.json').read_text())
    small_path=base/'student/phase-clock-continuity-20261209'
    large_path=base/'student/phase-clock-wide256-20261209'
    model,large=load(large_path/'decoder.pt')
    small_model,small=load(small_path/'decoder.pt')
    small_initial,_=load(small_path/'initial.pt')
    large_initial,_=load(large_path/'initial.pt')
    assert small['step']==large['step']==4000
    assert small['rng']==large['rng']
    assert small['recipe']['features']==large['recipe']['features']
    assert small['recipe']['loss']==large['recipe']['loss']
    for key,value in small_model.magnitude.state_dict().items():
        torch.testing.assert_close(value,model.magnitude.state_dict()[key],atol=0,rtol=0)
    count=sum(p.numel() for p in model.parameters());assert count==1487619
    corpus=base/'student/darian-tiny-voca-wide'
    rows=[json.loads(s) for s in (corpus/'annotations/validation.jsonl').read_text().split('\n') if s.strip()]
    args.out.mkdir(parents=True)
    report=dict(kind='phase_width_expansion',labels=LABELS,decoder_parameters=count,
                small_phase_parameters=59202,expanded_phase_parameters=810498,
                hypothetical_complete_voice_neural_parameters=5698425-743298+count,
                identical_magnitude_weights=True,identical_sampler_state=True,
                matched_small_control='W',identical_objective=True,updates_each=4000,items=[],
                small_checkpoint_sha256=sha(small_path/'decoder.pt'),
                expanded_checkpoint_sha256=sha(large_path/'decoder.pt'),
                training=json.loads((large_path/'result.json').read_text()),
                quality='Awaiting human listening; parameter count and losses do not establish better sound.',
                limitations=['Recorded mel features isolate the decoder; this is not free-text generation.',
                             'P borrows recording phase. W and L generate phase from features.',
                             'Width changes initialization geometry and optimizer dynamics; one matched run is not an optimal-size study.',
                             'These test texts are excluded from phase training.',
                             'Magnitude parent previously fitted the old Curious development sentence.'])
    page=['''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Darian · expanded phase generator</title><style>body{font:18px/1.5 'Avenir Next',sans-serif;background:#f7f6ef;color:#172a28;margin:0}main{max-width:880px;margin:auto;padding:30px 20px 70px}h1{font:40px Georgia}section{border-top:1px solid #bdc9c0;margin-top:32px;padding-top:20px}article{background:white;border:1px solid #c5cec6;border-radius:8px;padding:18px;margin:18px 0}audio{width:100%}summary{cursor:pointer}a{color:#17584c}</style><main><h1>A larger phase generator</h1><p>L expands the phase program from 59,202 to 810,498 parameters. Its complete decoder has 1,487,619 parameters. The frequency-strength network is unchanged.</p><p>L uses the same continuity-first objective, 4,000 updates and sampling as W. Both start with identical output behavior, and these test texts are excluded from training. P and W are unchanged reference WAVs.</p><p>Start with line 1: compare L with W and P. W and L generate their own phase. P borrows recording phase. All use recorded sound features to isolate this stage; the text sandbox has not been changed.</p>''']
    with torch.inference_mode():
        for number,ref in enumerate(refs['items'],1):
            row=next(r for r in rows if r['id']==ref['annotation_id'])
            feature=corpus/'features'/row['path']
            assert sha(feature)==large['recipe']['features'][row['path']]
            data=torch.load(feature,map_location='cpu',weights_only=True)
            mel=data['mel'][None]
            sm,sp=small_initial.spectra(mel);lm,lp=large_initial.spectra(mel)
            torch.testing.assert_close(sm,lm,atol=0,rtol=0)
            torch.testing.assert_close(sp,lp,atol=0,rtol=0)
            current=dict(annotation_id=row['id'],text=row['text'],style=row['speaker'],
                           feature_sha256=sha(feature),clips={})
            for key in ('P','W','V','B'):
                clip=ref['clips'][key];source=old/clip['file'];assert sha(source)==clip['sha256']
                destination=args.out/f'{number}-{key}.wav';shutil.copyfile(source,destination)
                current['clips'][key]=dict(clip,file=destination.name)
            started=time.monotonic();wave=model(mel)
            current['clips']['L']=write_wave(wave,args.out/f'{number}-L.wav')
            current['clips']['L']['inference_seconds']=time.monotonic()-started
            page.append(f'<section><h2>Line {number} · {html.escape(row["speaker"].title())}</h2><p>{html.escape(row["text"])}</p>')
            for key in ('P','W','L'):
                page.append(f'<article><b>{number}{key} · {html.escape(LABELS[key])}</b><audio controls preload="metadata" src="{number}-{key}.wav"></audio></article>')
            page.append('<details><summary>Earlier V and B controls</summary>')
            for key in ('V','B'):
                page.append(f'<article><b>{number}{key} · {html.escape(LABELS[key])}</b><audio controls preload="metadata" src="{number}-{key}.wav"></audio></article>')
            page.append('</details></section>')
            report['items'].append(current)
    sources=args.out/'sources';sources.mkdir()
    for name in ('darian_phase_clock.py','fit_phase_clock.py','render_phase_expansion.py'):
        shutil.copyfile(Path(__file__).with_name(name),sources/name)
    shutil.copyfile(large_path/'recipe.json',args.out/'recipe.json')
    report['sources']={p.name:sha(p) for p in sources.iterdir()}
    (args.out/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    page.append('<p><a href="manifest.json">Training and limits</a> · <a href="../phase-program-20261209/">Earlier V/W comparison</a></p></main><script>document.addEventListener("play",e=>{if(e.target.tagName==="AUDIO")document.querySelectorAll("audio").forEach(a=>{if(a!==e.target)a.pause()})},true)</script></html>')
    (args.out/'index.html').write_text('\n'.join(page))
    print(json.dumps(dict(out=str(args.out),clips=15,phase_parameters=810498,decoder_parameters=count)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    with (args.root/'outputs/expressive-voice/student/compute.lock').open('r') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main(args)
