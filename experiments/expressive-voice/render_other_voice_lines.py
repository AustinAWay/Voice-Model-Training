"""Different texts, unchanged checkpoints: recorded-feature and free-text controls."""
import argparse
import fcntl
import html
import json
from pathlib import Path
import shutil

import torch
from tiny_voca.data import AnnotatedDataset
from darian_sandbox import SandboxVoice, sha
from render_compact_decoder import write_wave


IDS = ['six-ae063e3856d30b6e-excited', 'six-cb33565cbf2a1546-curious',
       'six-cf3761d0526df76e-sad']
LABELS = {'A': 'Human recording',
          'B': 'Recorded sound features through our decoder 10',
          'C': 'Original sentence-fit head weights · new text · fully predicted',
          'D': 'Corpus head · fully predicted · same path as sandbox'}


def main(args):
    torch.set_num_threads(2)
    if args.out.exists():
        raise ValueError('Preserve the existing listening output')
    voice = SandboxVoice(args.root)
    corpus = args.root/'outputs/expressive-voice/student/darian-tiny-voca-wide'
    dataset = AnnotatedDataset(corpus/'annotations/validation.jsonl', voice.model.config,
                               acoustic_root=corpus/'features', cache=False, voiced_vowels=True)
    args.out.mkdir(parents=True)
    report = dict(kind='different_text_fixed_checkpoint_controls', training_performed=False,
                  decoder_sha256=voice.decoder_hashes['10'],
                  performer_sha256=voice.setup['performer_checkpoint_sha256'],
                  shape_head_sha256=voice.shape_hashes, labels=LABELS, items=[],
                  caveats=['C uses the exact clip19 head weights; no head is refitted to these new lines.',
                           'C and D predict timing/prosody; clip19 used recorded timing/prosody.',
                           'B borrows recorded sound features and is not text-to-speech.',
                           'Decoder10 was fitted on the original Curious sentence; B tests other recordings.',
                           'No naturalness result is claimed before listening.'])
    page = ['''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Darian · other voice lines</title><style>body{font:18px/1.5 'Avenir Next',sans-serif;background:#f7f6ef;color:#172a28;margin:0}main{max-width:880px;padding:30px 20px 70px;margin:auto}h1{font:40px Georgia}section{border-top:1px solid #bdc9c0;margin-top:34px;padding-top:18px}article{background:white;border:1px solid #c5cec6;border-radius:8px;padding:18px;margin:18px 0}audio{width:100%}a{color:#17584c}</style><main><h1>Different words. Same models.</h1><p>No additional training. The sentence-fit head is the exact one used for clip 19. Here C and D predict their own timing and prosody. The earlier clip 19 borrowed both from a recording.</p><p>Compare A and B first: B tests whether decoder 10 can reconstruct other recordings. Then rate C and D for each line. D can be reproduced in the sandbox with the corpus head and decoder 10.</p>''']
    with torch.inference_mode():
        for number, ident in enumerate(IDS, 1):
            index = next(i for i,r in enumerate(dataset.rows) if r['id']==ident)
            row, item = dataset.rows[index], dataset[index]
            assert row['text'] != 'That was the first time she had ever called me by my name.'
            path = corpus/'features'/row['path']
            before = sha(path)
            waves = {'A': item['wave'], 'B': voice.model.vocoder.decoder(item['mel'][None]),
                     'C': voice.generate(row['text'], row['speaker'], '10', 'sentence')[0],
                     'D': voice.generate(row['text'], row['speaker'], '10', 'corpus')[0]}
            current = dict(annotation_id=ident, text=row['text'], style=row['speaker'],
                           feature_sha256=before, clips={})
            page.append(f'<section><h2>Line {number} · {html.escape(row["speaker"].title())}</h2><p>{html.escape(row["text"])}</p>')
            for label, wave in waves.items():
                name = f'{number}-{label}.wav'
                current['clips'][label] = write_wave(wave, args.out/name)
                page.append(f'<article><b>{number}{label} · {html.escape(LABELS[label])}</b><audio controls preload="metadata" src="{name}"></audio></article>')
            assert sha(path)==before
            report['items'].append(current)
            page.append('</section>')
    sources = args.out/'sources'
    sources.mkdir()
    for name in ('render_other_voice_lines.py', 'darian_sandbox.py', 'darian_compact_decoder.py'):
        shutil.copyfile(Path(__file__).with_name(name), sources/name)
    report['sources'] = {p.name:sha(p) for p in sources.iterdir()}
    (args.out/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    page.append('<p><a href="manifest.json">Exact controls</a> · <a href="http://127.0.0.1:18790/">Text sandbox</a> · <a href="../mel-head-probe/">Earlier clips 19–21</a></p></main><script>document.addEventListener("play",e=>{if(e.target.tagName==="AUDIO")document.querySelectorAll("audio").forEach(a=>{if(a!==e.target)a.pause()})},true)</script></html>')
    (args.out/'index.html').write_text('\n'.join(page))
    print(json.dumps(dict(out=str(args.out), lines=len(report['items']), clips=12, training=False)))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    with (args.root/'outputs/expressive-voice/student/compute.lock').open('r') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main(args)
