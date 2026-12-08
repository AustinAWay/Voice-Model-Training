"""Listen to parameter-free phase reconstruction beside the accepted oracle."""
import argparse
import fcntl
import html
import json
import math
from pathlib import Path
import shutil
import time

import torch
from darian_sandbox import sha
from refine_decoder_phase import refine_phase
from render_compact_decoder import write_wave
from render_decoder_generalization import load_decoder


LABELS = {'B': 'Unchanged decoder B',
          'P': 'Recording phase · accepted diagnostic reference on line 1',
          'R': '128 phase-reconstruction iterations · starts from our phase',
          'S': '128 phase-reconstruction iterations · starts from seeded random phase',
          'U': 'Recording phase, then the same 128 iterations · diagnostic control'}


def main(args):
    torch.set_num_threads(2)
    if args.out.exists():
        raise ValueError('Preserve existing experiment output')
    base = args.root/'outputs/expressive-voice'
    audition = base/'vocos-audition-20261207'
    previous = audition/'decoder-cause-20261208'
    refs = json.loads((previous/'manifest.json').read_text())
    checkpoint = audition/'causal-investigation/matched-overfit/G-diagnostic-only.pt'
    diagnosis = json.loads((audition/'decoder-components-20261208/diagnosis.json').read_text())
    assert sha(checkpoint)==diagnosis['checkpoint_sha256']
    model, _ = load_decoder(checkpoint)
    corpus = base/'student/darian-tiny-voca-wide'
    rows = [json.loads(s) for s in (corpus/'annotations/validation.jsonl').read_text().split('\n') if s.strip()]
    args.out.mkdir(parents=True)
    report = dict(kind='fixed_magnitude_iterative_phase_reconstruction', training=False,
                  checkpoint_sha256=sha(checkpoint), decoder_parameters=743298,
                  added_learned_parameters=0, iterations=128, labels=LABELS, items=[],
                  limitations=['The decoder still receives recorded mel features; this is not free-text TTS.',
                               'R and S never consume recording phase or recording waveform.',
                               'P uses recording phase and remains a non-deployable diagnostic.',
                               'U also starts from recording phase; it tests whether refinement damages the good starting point.',
                               'Requested magnitudes are fixed before final inverse STFT; actual waveform magnitudes can differ.',
                               'A smaller magnitude reconstruction error does not establish natural speech.',
                               'R versus S changes only the initial phase at the same iteration budget.'])
    page = ['''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Can phase repair work without recording phase?</title><style>body{font:18px/1.5 'Avenir Next',sans-serif;background:#f7f6ef;color:#172a28;margin:0}main{max-width:880px;margin:auto;padding:30px 20px 70px}h1{font:40px Georgia}section{border-top:1px solid #bdc9c0;margin-top:32px;padding-top:20px}article{background:white;border:1px solid #c5cec6;padding:18px;border-radius:8px;margin:18px 0}audio{width:100%}a{color:#17584c}</style><main><h1>Repair phase without borrowing it</h1><p>You rated 1P pretty good. B and P below are unchanged. R and S estimate phase from our fixed predicted magnitudes by repeatedly reconstructing a waveform and analyzing it again. They borrow no recording phase and add no learned parameters.</p><p>These still use recorded mel features to isolate the decoder. This is a standard iterative phase-reconstruction prototype; no architectural novelty or sound-quality win is claimed.</p><p>Start with line 1: compare R and S with P and B. Do either reduce the robotics? U starts from the same recording phase as P, then runs those iterations. If U gets worse, the refinement target can damage a good starting point. R, S and U differ only in initial phase, at the same 128-iteration budget.</p>''']
    with torch.inference_mode():
        for number, reference in enumerate(refs['items'],1):
            row = next(r for r in rows if r['id']==reference['annotation_id'])
            feature = corpus/'features'/row['path']
            data = torch.load(feature,map_location='cpu',weights_only=True)
            mag, phase = model.spectra(data['mel'][None])
            current = dict(annotation_id=row['id'],text=row['text'],style=row['speaker'],
                           feature_sha256=sha(feature),clips={},refinement={})
            path = args.out/f'{number}-B.wav'
            current['clips']['B'] = write_wave(model.render(mag,phase),path)
            assert current['clips']['B']['sha256']==reference['clips']['B']['sha256']
            source = previous/reference['clips']['P']['file']
            assert sha(source)==reference['clips']['P']['sha256']
            recording_phase = torch.stft(data['wave'][None],model.fft,model.hop,window=model.window,
                                         center=True,pad_mode='constant',return_complex=True).angle()
            current['clips']['P'] = write_wave(model.render(mag,recording_phase),args.out/f'{number}-P.wav')
            assert current['clips']['P']['sha256']==reference['clips']['P']['sha256']
            random_phase = torch.rand(phase.shape,generator=torch.Generator().manual_seed(73+number))*2*math.pi-math.pi
            for key, initial in [('R',phase),('S',random_phase),('U',recording_phase)]:
                before = time.monotonic()
                wave, _, errors = refine_phase(model,mag,initial,128)
                elapsed = time.monotonic()-before
                current['clips'][key] = write_wave(wave,args.out/f'{number}-{key}.wav')
                current['refinement'][key] = dict(seconds=elapsed,real_time_factor=elapsed/(wave.numel()/24000),
                                                  magnitude_relative_error_initial=errors[0],
                                                  magnitude_relative_error_final=errors[-1],trace=errors)
            page.append(f'<section><h2>Line {number} · {html.escape(row["speaker"].title())}</h2><p>{html.escape(row["text"])}</p>')
            for key,label in LABELS.items():
                page.append(f'<article><b>{number}{key} · {html.escape(label)}</b><audio controls preload="metadata" src="{number}-{key}.wav"></audio></article>')
            page.append('</section>')
            report['items'].append(current)
    sources = args.out/'sources'
    sources.mkdir()
    for name in ('refine_decoder_phase.py','render_phase_refinement.py','darian_compact_decoder.py'):
        shutil.copyfile(Path(__file__).with_name(name),sources/name)
    report['sources'] = {p.name:sha(p) for p in sources.iterdir()}
    (args.out/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    page.append('<p><a href="manifest.json">Inputs, iteration traces and limits</a> · <a href="../decoder-cause-20261208/">Earlier controls</a></p></main><script>document.addEventListener("play",e=>{if(e.target.tagName==="AUDIO")document.querySelectorAll("audio").forEach(a=>{if(a!==e.target)a.pause()})},true)</script></html>')
    (args.out/'index.html').write_text('\n'.join(page))
    print(json.dumps(dict(out=str(args.out),clips=15,training=False)))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    with (args.root/'outputs/expressive-voice/student/compute.lock').open('r') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main(args)
