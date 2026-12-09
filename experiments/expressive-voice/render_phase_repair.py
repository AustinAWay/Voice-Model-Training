"""Compare corrected waveform-level training with the unchanged failed model."""
import argparse
import fcntl
import html
import json
from pathlib import Path
import shutil

import torch
from darian_sandbox import sha
from render_phase_clock import load
from render_compact_decoder import write_wave


LABELS={'P':'Recording-phase reference · unchanged',
        'L':'Previous large program · unchanged',
        'F':'Same-size program · waveform-supervised follow-up · unaccepted',
        'W':'Previous small program · unchanged'}


def main(args):
    torch.set_num_threads(2)
    if args.out.exists():raise ValueError('Preserve existing comparison')
    base=args.root/'outputs/expressive-voice'
    audition=base/'vocos-audition-20261207'
    previous=audition/'phase-expanded-20261209'
    refs=json.loads((previous/'manifest.json').read_text())
    path=base/'student/phase-perceptual-repair-20261209'
    model,saved=load(path/'decoder.pt')
    parent_path=base/'student/phase-clock-wide256-20261209/decoder.pt'
    parent,parent_saved=load(parent_path)
    _,initial=load(path/'initial.pt')
    for key,value in initial['model'].items():
        torch.testing.assert_close(value,parent_saved['model'][key],atol=0,rtol=0)
    assert saved['recipe']['phase_init_sha256']==sha(parent_path)
    fit=json.loads((path/'result.json').read_text())
    assert fit['magnitude_unchanged'] and fit['evaluator_unchanged']
    assert sum(p.numel() for p in model.parameters())==1487619
    corpus=base/'student/darian-tiny-voca-wide'
    rows=[json.loads(s) for s in (corpus/'annotations/validation.jsonl').read_text().split('\n') if s.strip()]
    args.out.mkdir(parents=True)
    report=dict(kind='waveform_supervised_phase_repair',labels=LABELS,
                decoder_parameters=1487619,phase_parameters=810498,
                prior_phase_updates=4000,additional_updates=fit['step'],training=fit,
                checkpoint_sha256=sha(path/'decoder.pt'),parent_sha256=sha(parent_path),
                initial_checkpoint_exactly_matches_parent=True,items=[],
                heldout_objective_improved=fit['validation']['loss']<fit['baseline']['loss'],
                quality='Awaiting human listening; corrected gradients are not proof of better sound.',
                limitations=['Recorded mel features isolate the decoder; this is not free-text TTS.',
                             'P uses recording phase. F generates phase from features.',
                             'P-style targets use recording phase during TRAINING only, on training recordings.',
                             'Fixed waveform evaluators reuse locally trained critics; they are absent from exported inference.',
                             'Training objective and exposure both differ from L; this is a repair attempt, not a pure loss ablation.',
                             'The audit proves an objective blind spot, not the sole physical cause of robotics.'])
    page=['''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Darian · test the training signal</title><style>body{font:18px/1.5 'Avenir Next',sans-serif;background:#f7f6ef;color:#172a28;margin:0}main{max-width:880px;margin:auto;padding:30px 20px 70px}h1{font:40px Georgia}section{border-top:1px solid #bdc9c0;margin-top:32px;padding-top:20px}article{background:white;border:1px solid #c5cec6;border-radius:8px;padding:18px;margin:18px 0}audio{width:100%}a{color:#17584c}</style><main><h1>Test the training signal</h1><p>You heard no improvement between L and W. Their files and trained checkpoints were different, but their dominant loss was insensitive to time-constant phase offsets between frequency bands. Cross-frequency alignment stayed near its original score.</p><p>F keeps the same 1,487,619 parameters and starts from L. Its training uses waveform reconstruction and fixed local waveform evaluators, targeting P-style waveforms made from training recordings. The evaluators are training-only. F receives no recording phase at inference.</p><p><b>The follow-up did not improve its held-out objective and is not an accepted fix.</b> Compare F with unchanged L and P. These clips still receive recorded mel features to isolate the decoder. Loss values do not establish better sound; your rating is the quality check.</p>''']
    with torch.inference_mode():
        for number,ref in enumerate(refs['items'],1):
            row=next(r for r in rows if r['id']==ref['annotation_id'])
            feature=corpus/'features'/row['path'];assert sha(feature)==saved['recipe']['features'][row['path']]
            data=torch.load(feature,map_location='cpu',weights_only=True);mel=data['mel'][None]
            torch.testing.assert_close(model.magnitude(mel),parent.magnitude(mel),atol=0,rtol=0)
            current=dict(annotation_id=row['id'],text=row['text'],style=row['speaker'],clips={})
            for key in ('P','L','W'):
                clip=ref['clips'][key];source=previous/clip['file'];assert sha(source)==clip['sha256']
                target=args.out/f'{number}-{key}.wav';shutil.copyfile(source,target)
                current['clips'][key]=dict(clip,file=target.name)
            current['clips']['F']=write_wave(model(mel),args.out/f'{number}-F.wav')
            page.append(f'<section><h2>Line {number} · {html.escape(row["speaker"].title())}</h2><p>{html.escape(row["text"])}</p>')
            for key in ('P','L','F'):
                page.append(f'<article><b>{number}{key} · {html.escape(LABELS[key])}</b><audio controls preload="metadata" src="{number}-{key}.wav"></audio></article>')
            page.append(f'<details><summary>Earlier small W</summary><audio controls preload="metadata" src="{number}-W.wav"></audio></details></section>')
            report['items'].append(current)
    sources=args.out/'sources';sources.mkdir()
    for name in ('fit_phase_clock.py','darian_phase_clock.py','render_phase_repair.py','darian_vocos_objective.py'):
        shutil.copyfile(Path(__file__).with_name(name),sources/name)
    report['sources']={p.name:sha(p) for p in sources.iterdir()}
    shutil.copyfile(path/'recipe.json',args.out/'recipe.json')
    (args.out/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    page.append('<p><a href="manifest.json">Exact training and limits</a></p></main><script>document.addEventListener("play",e=>{if(e.target.tagName==="AUDIO")document.querySelectorAll("audio").forEach(a=>{if(a!==e.target)a.pause()})},true)</script></html>')
    (args.out/'index.html').write_text('\n'.join(page))
    print(json.dumps(dict(out=str(args.out),clips=12,additional_updates=fit['step'])))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    with (args.root/'outputs/expressive-voice/student/compute.lock').open('r') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main(args)
