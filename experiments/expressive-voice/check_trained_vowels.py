"""Check the learned correction on the two previously rated reconstructions."""
import argparse
import html
import json
import shutil
from pathlib import Path

import soundfile as sf
import torch

from darian_voice import Voice
from native_acoustics import NativeHead, add_last_frame, predict_padded
from render_compact_decoder import sha
from voice_tester import document


@torch.inference_mode()
def run(base, weights, out):
    student = base/'student'
    corpus = student/'darian-tiny-voca-wide'
    old = base/'vocos-audition-20261207/darian-vowel-test'
    manifest = json.loads((old/'result.json').read_text())
    rows = {r['id']:r for line in (corpus/'annotations/validation.jsonl').read_text().splitlines() if (r:=json.loads(line))}
    voice = Voice(student/'darian-excitation-20261209/bundle', weights)
    decoder = voice.model.vocoder.decoder
    decoder.gate_pulses = True
    learned = torch.load(student/'native-acoustics-20261209/bridge.pt',weights_only=True)
    bridge = NativeHead(learned['inputs']).eval()
    bridge.load_state_dict(learned['model'])
    out.mkdir(exist_ok=True)
    body = '<h1>Compare against C</h1><p><a href="http://127.0.0.1:18792/">Try your own text</a></p>'
    for i, saved in enumerate(manifest['lines'],1):
        row = rows[saved['recording']]
        data = torch.load(corpus/'features'/row['path'],weights_only=True)
        feat = predict_padded(bridge,add_last_frame((data['mel'][None]+5)/5))
        baseline = decoder(feat)[0][0]
        style = voice.model.config.speakers.index(row['speaker'])
        candidate = voice.model.vowel_filter.render(baseline, torch.tensor(row['tokens']),torch.tensor(row['durations']),torch.tensor(style))
        # Recover the original common playback gain from the stored PCM baseline.
        reference, rate = sf.read(old/f'{i}-A.wav')
        reference = torch.from_numpy(reference)
        scale = (reference*baseline).sum() / baseline.square().sum()
        assert rate==24000 and (baseline*scale-reference).abs().max() < 5e-5
        headroom = min(1., .95 / float((candidate*scale).abs().max()))
        sf.write(out/f'{i}-trained.wav',(candidate*scale*headroom).numpy(),24000,subtype='PCM_16')
        body += f'<h2>Line {i}</h2><p>{html.escape(row["text"])}</p>'
        for name, label in [('A','A · pulse suppression'),('trained','Trained vowels'),('C','C · source vowels')]:
            file = f'{i}-{name}.wav'
            if name != 'trained':
                assert saved['clips'][name] == sha(old/file)
                if headroom == 1:
                    shutil.copyfile(old/file,out/file)
                else:
                    audio, rate = sf.read(old/file)
                    sf.write(out/file,audio*headroom,rate,subtype="PCM_16")
            body += f'<p>{label}<audio controls src="{file}"></audio></p>'
    (out/'index.html').write_text(document('Compare against C',body))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('base','weights','out'):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    run(a.base,a.weights,a.out)
