"""Narrow phase interventions after the user's recording-oracle ranking.

Input waveforms [1,N]; outputs [1,513,T+1] complex spectra. All interventions
keep generated magnitudes before ISTFT. Only frozen decoder inference is used.
"""
import argparse
import json
from pathlib import Path
import shutil

import soundfile as sf
import torch
from render_root_cause import analyze, synthesize, page, sha
from render_compact_decoder import write_wave


LABELS = {'1': 'Earlier recording control, unchanged',
          '2': 'Earlier rejected output, unchanged',
          '3': 'Earlier full recording alignment with our frequency strengths, unchanged',
          '7': 'Our frequency strengths; replace only low-frequency wave alignment',
          '8': 'Our frequency strengths; replace only high-frequency wave alignment'}


def phase_spectra(recorded, own):
    if recorded.shape != own.shape or recorded.ndim != 2:
        raise ValueError('Expected matched waveform tensors [batch,samples]')
    real, generated = analyze(recorded), analyze(own)
    hz = torch.arange(513) * (24000/1024)
    low = (.5+.5*torch.cos(((hz-1250)/500).clamp(0, 1)*torch.pi))[None, :, None]
    delta = (real * generated.conj()).angle()
    return {key: torch.polar(generated.abs(), generated.angle()+mask*delta)
            for key, mask in [('7', low), ('8', 1-low)]}


def main(args):
    torch.set_num_threads(2)
    prior = json.loads(args.references.read_text())
    feedback = json.loads(args.feedback.read_text())
    if args.out.exists():
        raise ValueError('Preserve existing output')
    args.out.mkdir(parents=True)
    report = dict(kind='phase_only_frequency_interventions', training=False,
                  model_calls='Frozen decoder inference only; no Vocos or training',
                  prior_manifest_sha256=sha(args.references), feedback=feedback, labels=LABELS,
                  phase_interpolation='Shortest angular path; low weight1 below1250Hz, cosine fade to0 at1750Hz; high=1-low',
                  magnitude='Generated magnitude retained before ISTFT; mixed spectra need not be consistent afterward',
                  source_waveforms='Original float32 recording and rejectedY float32 rendering, saved locally in prior features/checkpoint',
                  limitations=['Recorded features and timing supplied; not free-running TTS.',
                               'Failed hybrid alone does not establish component fault.',
                               'A successful intervention does not establish the training root cause.'], items=[])
    # Recreate the float waveforms so the new intervention has the same source as old clip3.
    from darian_compact_decoder import CompactDecoder
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if sha(args.checkpoint) != prior['checkpoint_sha256']:
        raise ValueError('Checkpoint changed')
    model = CompactDecoder(**state['config']).eval().requires_grad_(False)
    model.load_state_dict(state['model'], strict=True)
    rows = [json.loads(x) for x in (args.corpus/'annotations/validation.jsonl').read_text().splitlines()]
    with torch.inference_mode():
        for idx, item in enumerate(prior['items'], 1):
            row = next(r for r in rows if r['id'] == item['annotation_id'])
            path = args.corpus/'features'/row['path']
            if sha(path) != item['feature_sha256']:
                raise ValueError('Feature changed')
            data = torch.load(path, map_location='cpu', weights_only=True)
            own = model(data['mel'][None])
            check = args.out/f'.endpoint-{idx}.wav'
            write_wave(own, check)
            if sha(check) != item['clips']['2']['sha256']:
                raise ValueError('Decoder no longer reproduces the rejected control')
            check.unlink()
            current = {key: item[key] for key in ('style','text','annotation_id','feature_sha256')}
            current['clips'] = {}
            for key in ('1','2','3'):
                old = item['clips'][key]
                source = args.references.parent/old['file']
                if sha(source) != old['sha256']:
                    raise ValueError('Control changed')
                dest = args.out/source.name
                shutil.copyfile(source, dest)
                current['clips'][key] = dict(old, file=dest.name)
            spectra = phase_spectra(data['wave'][None], own)
            for key, spectrum in spectra.items():
                dest = args.out/f'{idx:02d}-{item["style"]}-{key}.wav'
                current['clips'][key] = write_wave(synthesize(spectrum, own.shape[-1]), dest)
                saved, rate = sf.read(dest)
                if rate != 24000 or saved.ndim != 1 or len(saved) != own.numel() or not torch.isfinite(torch.from_numpy(saved)).all():
                    raise ValueError('Invalid audio')
            report['items'].append(current)
    report['checkpoint_sha256'] = sha(args.checkpoint)
    source_dir = args.out/'sources'
    source_dir.mkdir()
    for name in ('render_phase_bands.py','render_root_cause.py','render_compact_decoder.py','darian_compact_decoder.py'):
        shutil.copyfile(Path(__file__).with_name(name), source_dir/name)
    report['sources'] = {p.name: sha(p) for p in source_dir.iterdir()}
    (args.out/'manifest.json').write_text(json.dumps(report, indent=2)+'\n')
    (args.out/'index.html').write_text(page(report['items'], labels=LABELS, phase_bands=True))
    print(json.dumps(dict(out=str(args.out), wavs=15)))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for name in ('references','feedback','out','checkpoint','corpus'):
        p.add_argument('--'+name, type=Path, required=True)
    main(p.parse_args())
