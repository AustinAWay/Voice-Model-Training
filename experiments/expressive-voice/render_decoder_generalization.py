"""Compare held-out decoder training with recorded magnitude/phase repairs.

Reuses the original B files and the existing synthesis diagnostic. Recorded
components are labeled oracle controls; the shared candidate never trains on
these test texts. This page tests the decoder, not arbitrary-text TTS.
"""
import argparse
import fcntl
import html
import json
from pathlib import Path
import shutil

import torch
from darian_compact_decoder import CompactDecoder
from darian_sandbox import sha
from render_compact_decoder import write_wave


LABELS = {'A': 'Human recording · reference',
          'B': 'The same decoder B you rated · unchanged WAV',
          'P': 'Our magnitude + recording phase · phase repair only',
          'Q': 'Recording magnitude + our phase · magnitude repair only',
          'N': 'New shared decoder · recorded features · test text excluded from training',
          'T': 'Earlier shared decoder · parent of N · recorded features'}


def load_decoder(path):
    state = torch.load(path, map_location='cpu', weights_only=True)
    model = CompactDecoder(**state['config']).eval().requires_grad_(False)
    model.load_state_dict(state['model'], strict=True)
    assert sum(p.numel() for p in model.parameters())==743298
    return model, state


def main(args):
    torch.set_num_threads(2)
    if args.out.exists():
        raise ValueError('Preserve existing listening output')
    base = args.root/'outputs/expressive-voice'
    audition = base/'vocos-audition-20261207'
    original = audition/'other-lines-heads-20261208'
    references = json.loads((original/'manifest.json').read_text())
    diagnostic = audition/'decoder-components-20261208'
    controls = json.loads((diagnostic/'diagnosis.json').read_text())
    training = base/'student/decoder-generalization-20261208'
    fit = json.loads((training/'result.json').read_text())
    candidate, saved = load_decoder(training/'decoder.pt')
    parent_path = base/'student/native-vocos-adversarial-20261207/decoder.pt'
    parent, _ = load_decoder(parent_path)
    assert sha(parent_path)==saved['recipe']['parent_checkpoint_sha256']
    assert saved['step']==fit['step'] and sha(training/'decoder.pt')==fit['checkpoint_sha256']
    corpus = base/'student/darian-tiny-voca-wide'
    train = [json.loads(s) for s in (corpus/'annotations/train.jsonl').read_text().split('\n') if s.strip()]
    valid = [json.loads(s) for s in (corpus/'annotations/validation.jsonl').read_text().split('\n') if s.strip()]
    assert not ({r['text_hash'] for r in train} & {r['text_hash'] for r in valid})
    args.out.mkdir(parents=True)
    result = dict(kind='decoder_generalization_and_component_repairs', labels=LABELS,
                  decoder_parameters=743298, emotion_labels_consumed_by_decoder=False,
                  training=fit, recipe=saved['recipe'], candidate_sha256=sha(training/'decoder.pt'),
                  component_diagnosis_sha256=sha(diagnostic/'diagnosis.json'),
                  heldout_text_overlap=0, complete_text_to_speech=False, items=[],
                  quality='Awaiting listening; validation losses are not naturalness scores.',
                  limitations=['P and Q borrow recording components; they are not deployable fixes.',
                               'Oracle components can conflict; failure of a hybrid does not rule out its repaired branch.',
                               'N is continued training with a mel-only objective; exposure and objective both differ from T.',
                               'B was fitted to the earlier Curious sentence; N starts from the earlier corpus-trained Y.',
                               'N uses recorded sound features; the sandbox still has upstream prediction errors.'])
    page = ['''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Isolate B's robotic sound</title><style>body{font:18px/1.5 'Avenir Next',sans-serif;background:#f7f6ef;color:#172a28;margin:0}main{max-width:880px;margin:auto;padding:30px 20px 70px}h1{font:40px Georgia}section{border-top:1px solid #bdc9c0;margin-top:32px;padding-top:20px}article{background:white;border:1px solid #c5cec6;border-radius:8px;padding:18px;margin:18px 0}audio{width:100%}summary{cursor:pointer}a{color:#17584c}</style><main><h1>What makes B robotic?</h1><p>Every generated clip here bypasses text prediction. The decoder receives recorded sound features and no emotion label. B is the exact WAV you rated.</p><p>Compare <b>P and Q against B</b>: P restores recording phase (fine timing); Q restores recording magnitude (frequency strength). These are diagnostic swaps. Improvement supports that branch as a source of the audible defect; a failed swap can also reflect incompatible components.</p>''',
            f'<p><b>N</b> is one shared {743298:,}-parameter decoder after {fit["step"]:,} additional updates on {len(train)} training readings. All three test texts were excluded. It uses only our decoder at inference. This tests recorded-feature reconstruction, not free-text quality.</p>']
    with torch.inference_mode():
        for number, reference in enumerate(references['items'], 1):
            row = next(r for r in valid if r['id']==reference['annotation_id'])
            item = torch.load(corpus/'features'/row['path'], map_location='cpu', weights_only=True)
            assert sha(corpus/'features'/row['path'])==reference['feature_sha256']
            diag = next(r for r in controls['items'] if r['annotation_id']==row['id'])
            current = dict(annotation_id=row['id'], text=row['text'], style=row['speaker'], clips={})
            page.append(f'<section><h2>Line {number} · {html.escape(row["speaker"].title())}</h2><p>{html.escape(row["text"])}</p>')
            for key in LABELS:
                target = args.out/f'{number}-{key}.wav'
                if key in ('N','T'):
                    model = candidate if key=='N' else parent
                    current['clips'][key] = write_wave(model(item['mel'][None]), target)
                else:
                    clip = reference['clips'][key] if key in ('A','B') else diag['clips'][key]
                    source = (original if key in ('A','B') else diagnostic)/clip['file']
                    assert sha(source)==clip['sha256']
                    shutil.copyfile(source, target)
                    current['clips'][key] = dict(clip, file=target.name)
            for key in ('B','P','Q','N'):
                page.append(f'<article><b>{number}{key} · {html.escape(LABELS[key])}</b><audio controls preload="metadata" src="{number}-{key}.wav"></audio></article>')
            page.append('<details><summary>Human reference and earlier shared-decoder baseline</summary>')
            for key in ('A','T'):
                page.append(f'<article><b>{number}{key} · {html.escape(LABELS[key])}</b><audio controls preload="metadata" src="{number}-{key}.wav"></audio></article>')
            page.append('</details></section>')
            result['items'].append(current)
    sources = args.out/'sources'
    sources.mkdir()
    for name in ('render_decoder_generalization.py','diagnose_decoder_synthesis.py','fit_darian_compact_decoder.py','darian_compact_decoder.py'):
        shutil.copyfile(Path(__file__).with_name(name),sources/name)
    result['sources'] = {p.name:sha(p) for p in sources.iterdir()}
    (args.out/'manifest.json').write_text(json.dumps(result,indent=2)+'\n')
    page.append('<p><a href="manifest.json">Exact inputs, training and limitations</a> · <a href="../other-lines-heads-20261208/">Earlier text-path comparisons</a></p></main><script>document.addEventListener("play",e=>{if(e.target.tagName==="AUDIO")document.querySelectorAll("audio").forEach(a=>{if(a!==e.target)a.pause()})},true)</script></html>')
    (args.out/'index.html').write_text('\n'.join(page))
    print(json.dumps(dict(out=str(args.out), clips=18, candidate_sha256=result['candidate_sha256'])))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    with (args.root/'outputs/expressive-voice/student/compute.lock').open('r') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main(args)
