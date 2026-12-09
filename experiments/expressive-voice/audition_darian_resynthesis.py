"""Compare the renderer and a recording-assisted control with identical vowel masks."""
import argparse
import html
import json
from pathlib import Path
from unittest.mock import patch

import soundfile as sf
import torch

from darian_voice import Voice
from darian_vowel_mask import vowel_mask
from voice_tester import document


@torch.inference_mode()
def generate(base, weights):
    student = base/'student'
    corpus = student/'darian-tiny-voca-wide'
    from darian_promotion import require_qualified
    require_qualified(weights, student/'darian-pulse-repair/bundle')
    audition = base/'vocos-audition-20261207'
    page = audition/'darian-vowel-resynthesis'
    page.mkdir(exist_ok=True)
    bundle = student/'darian-pulse-repair/bundle'
    voice = Voice(bundle, renderer_weights=weights)
    direct = Voice(bundle)
    previous = Voice(bundle, cycle_balance=student/'darian-cycle-balance/balance.pt')
    old = json.loads((audition/'darian-vowel-test/result.json').read_text())['lines']
    rows = {r['id']:r for l in (corpus/'annotations/validation.jsonl').read_text().splitlines() if (r:=json.loads(l))}
    body = '<h1>Vowel listening comparison</h1><p><a href="http://127.0.0.1:18792/?version=resynthesis">Try your own text</a></p>'
    for i, item in enumerate(old, 1):
        row = rows[item['recording']]
        data = torch.load(corpus/'features'/row['path'], weights_only=True)
        t, s, d = (torch.tensor(row[k]) for k in ('tokens','stress','durations'))
        style = torch.tensor([voice.model.config.speakers.index(row['speaker'])])
        def aligned(v):
            with patch.object(v.model, 'predict_durations', return_value=d[None]):
                return v.model.synthesize(t[None], s[None], torch.tensor([len(t)]), style)[0][0]
        raw, new, prev = [aligned(v) for v in (direct, voice, previous)]
        mask = vowel_mask(row)
        ref = data['wave']
        c = torch.lerp(raw, ref*((raw*mask).norm()/(ref*mask).norm()), mask)
        for w in (new, prev, c):
            assert torch.equal(raw[mask==0], w[mask==0])
        gain = min(.95/max(w.abs().max().item() for w in (new,prev,c)), .08/raw.square().mean().sqrt().item())
        body += f'<h2>Line {i}</h2><p>{html.escape(row["text"])}</p>'
        for key, label, wave in [('new','New trained vowels',new),('prev','Previous sandbox',prev),
                                 ('c','C control · recorded vowels in the same sentence',c)]:
            sf.write(page/f'{i}-{key}.wav', gain*wave.numpy(), 24000)
            body += f'<p>{label}<audio controls preload="none" src="{i}-{key}.wav"></audio></p>'
        body += f'<p><a href="../darian-vowel-test/{i}-C.wav">Original clip C</a></p>'
    (page/'index.html').write_text(document('Compare trained vowels with C', body))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('base', type=Path)
    p.add_argument('weights', type=Path)
    args = p.parse_args()
    generate(args.base, args.weights)
