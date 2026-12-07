"""Present frozen matched diagnostic fits, with byte-identical audio controls."""
import argparse
import html
import json
from pathlib import Path
import shutil

import soundfile as sf
import torch
from render_root_cause import sha


def main(args):
    root = args.investigation
    matched = json.loads((root/'matched-overfit/results.json').read_text())
    protocol = json.loads((root/'matched-overfit/recipe.json').read_text())
    capacity = json.loads((root/'one-clip-capacity/result.json').read_text())
    references = json.loads(args.references.read_text())
    if set(matched) != {'M', 'G', 'W'} or {r['updates'] for r in matched.values()} != {600}:
        raise ValueError('Require all three completed600-update arms')
    if len({r['sampler_state_sha256'] for r in matched.values()}) != 1:
        raise ValueError('Paired crop schedules differ')
    for key, result in matched.items():
        checkpoint = root/'matched-overfit'/f'{key}-diagnostic-only.pt'
        saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if saved['step'] != 600 or saved['arm'] != key or saved['recipe'] != protocol:
            raise ValueError('Checkpoint recipe differs')
        if sum(v.numel() for v in saved['model'].values()) != 743298:
            raise ValueError('Decoder size changed')
        result['checkpoint_sha256'] = sha(checkpoint)
        result['checkpoint'] = str(checkpoint)
    if args.out.exists():
        raise ValueError('Preserve previous output')
    item = next(x for x in references['items'] if x['annotation_id'] == protocol['annotation_id'])
    if item['style'] != 'curious' or capacity['recipe']['annotation_id'] != item['annotation_id']:
        raise ValueError('Diagnostic sources differ')
    clips = {}
    sources = {'1': (args.references.parent, item['clips']['1'], 'Recording reference'),
               '2': (args.references.parent, item['clips']['2'], 'Earlier rejected Y baseline'),
               '9': (root/'matched-overfit', matched['M']['clip'], 'Original mel objective;600updates'),
               '10': (root/'matched-overfit', matched['G']['clip'], 'Original mel plus full co-trained audio critics;600updates'),
               '11': (root/'matched-overfit', matched['W']['clip'], 'Normalized waveform-aligned objective;600updates'),
               '12': (root/'one-clip-capacity', capacity['final_clip'], 'Representation check;2500updates on waveform and raw complex-coefficient targets. Different budget/objective; excluded from matched causal comparison')}
    args.out.mkdir(parents=True)
    for key, (folder, clip, label) in sources.items():
        source = folder/clip['file']
        if sha(source) != clip['sha256']:
            raise ValueError('Audio source changed')
        target = args.out/f'clip-{key}.wav'
        shutil.copyfile(source, target)
        wave, rate = sf.read(target)
        if rate != 24000 or wave.ndim != 1 or not torch.isfinite(torch.from_numpy(wave)).all():
            raise ValueError('Invalid saved audio')
        clips[key] = dict(clip, file=target.name, recipe=label)
    if len({x['seconds'] for x in clips.values()}) != 1:
        raise ValueError('Durations differ')
    report = dict(kind='controlled_single_clip_training_objective_test', clips=clips,
                  annotation_id=item['annotation_id'], text=item['text'],
                  decoder_parameters=743298, matched_protocol=protocol,
                  matched_results=matched, capacity_control=capacity,
                  no_vocos_at_inference=True, performer_involved=False,
                  quality='Awaiting human comparison. No perceptual winner assumed.',
                  limitations=['All new fits deliberately memorize this development clip. No generalization or production fix is claimed.',
                               'Clips9/10/11 have equal updates, seeds, data and optimizer. Equal updates do not imply equal compute.',
                               'Clip 12 has a larger update budget and different objective. It tests one-clip representation, not the cause by itself.',
                               'Phase-aligned waveform supervision is a diagnostic. Mel conditioning does not uniquely determine recording phase; it is not automatically suitable for production training.'])
    cards = []
    for key in ('9', '10', '11'):
        cards.append(f'<article><h2>Clip {key}</h2><audio controls preload="metadata" src="{clips[key]["file"]}"></audio><details><summary>Training recipe</summary><p>{html.escape(clips[key]["recipe"])}</p></details></article>')
    controls = []
    for key in ('1', '2', '12'):
        controls.append(f'<article><h2>Clip {key}</h2><p>{html.escape(clips[key]["recipe"])}</p><audio controls preload="none" src="{clips[key]["file"]}"></audio></article>')
    page = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Test the training cause</title><style>body{font:18px/1.5 system-ui;background:#f5f4f0;color:#202526;margin:0}main{max-width:850px;margin:auto;padding:28px 20px 70px}h1{font-size:34px;line-height:1.2}article{background:white;padding:18px;border:1px solid #cbd5cc;border-radius:10px;margin:18px 0}audio{width:100%;display:block;margin:12px 0}summary{cursor:pointer;font-weight:600}details{margin-top:16px}.note{background:#e1ece4;padding:18px;border-radius:10px}.small{font-size:15px;color:#526054}</style><main><p>Darian · controlled training diagnostic</p><h1>Test the training cause</h1><div class="note"><b>Compare clips 9, 10 and 11 for robotic sound.</b><p>All three use the same 743k decoder, initialization, 600 updates, audio crops and optimizer. The training objective changes. Open recipes after listening if you want to avoid knowing which is which.</p><p>Reply with each clip's quality and a best-to-worst ranking. Ties are useful.</p></div><p>These fits deliberately memorize one sentence. This isolates learning behavior; it is not a claim that unseen speech is fixed.</p><p>“TEXT”</p>CARDS<details><summary>Earlier controls and representation check</summary>CONTROLS</details><details><summary>How the comparison identifies a cause</summary><p>If the waveform-aligned arm improves while the original objectives do not, that is evidence that the learning objective matters under matched exposure. If the original objectives also improve over clip 2, extra exposure to the sentence matters. Neither outcome alone proves the fix will generalize.</p><p>Clip 12 checks whether this exact decoder can represent this recording under stronger direct supervision. It is outside the matched comparison and must not be used to attribute the difference to a single variable.</p><p>These clips run through our decoder alone. No Vocos generator, recording phase replacement or borrowed waveform is used to synthesize 9 through 12. Training uses the recording as the target.</p><p><a href="manifest.json">Exact protocol, checkpoint provenance and metrics</a></p></details></main><script>document.addEventListener('play',e=>{if(e.target.tagName==='AUDIO')document.querySelectorAll('audio').forEach(a=>{if(a!==e.target)a.pause()})},true)</script></html>'''
    page = page.replace('TEXT', html.escape(item['text'])).replace('CARDS', '\n'.join(cards)).replace('CONTROLS', '\n'.join(controls))
    (args.out/'index.html').write_text(page)
    (args.out/'manifest.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(dict(out=str(args.out), clips=list(clips))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('investigation', 'references', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    main(parser.parse_args())
