"""Trace the vowel error across the acoustic predictor and waveform renderer."""
import argparse
import html
import json
from pathlib import Path
from unittest.mock import patch

import soundfile as sf
import torch

from darian_vowel_mask import vowel_mask
from darian_excitation import analyze
from darian_voice import Voice
from render_compact_decoder import sha
from voice_tester import document


@torch.inference_mode()
def run(base, out):
    student = base / 'student'
    corpus = student / 'darian-tiny-voca-wide'
    audition = base / 'vocos-audition-20261207'
    voice = Voice(student/'darian-excitation-20261209/bundle', student/'darian-trained-vowels-20261209/vowels.pt')
    performer = voice.model
    decoder = performer.vocoder.decoder
    post = performer.vowel_filter
    decoder.gate_pulses = True
    performer.use_vowel_filter = True

    labels = ['Text prediction', 'Measured vowel features, original pitch',
              'Measured vowel features, newly inferred pitch', 'Source vowels']
    out.mkdir(exist_ok=True)
    body = '<h1>Vowel input comparison</h1><p>Which clip first loses the robotic sound? Timing and audio outside the marked vowels match across all four.</p>'
    rated = json.loads((audition/'darian-vowel-test/result.json').read_text())['lines']
    validation = [json.loads(x) for x in (corpus/'annotations/validation.jsonl').read_text().splitlines()]
    examples = [next(r for r in validation if r['id'] == a['recording']) for a in rated]
    test = [json.loads(x) for x in (corpus/'annotations/test.jsonl').read_text().splitlines()]
    scores = []
    clips = {}
    for index, row in enumerate(examples + test):
        data = torch.load(corpus/'features'/row['path'],weights_only=True)
        ref = data['wave']
        tokens, durations, stress = (torch.tensor(row[k]) for k in ('tokens','durations','stress'))
        speaker = torch.tensor(performer.config.speakers.index(row['speaker']))
        pitches = []
        def capture(module, args, outputs):
            pitches.append(outputs[1].clone())
        handle = decoder.register_forward_hook(capture)
        try:
            with patch.object(performer,'predict_durations',return_value=durations[None]):
                original = performer.synthesize(tokens[None],stress[None],torch.tensor([len(tokens)]),speaker[None])[0][0]
        finally:
            handle.remove()
        pitch, = pitches
        measured = analyze(ref[None])
        def hold_pitch(module, args, controls):
            return torch.cat((pitch[...,None],controls[...,1:]), dim=-1)
        handle = decoder.controls.register_forward_hook(hold_pitch)
        try:
            fixed, same_pitch, _ = decoder(measured)
            torch.testing.assert_close(same_pitch,pitch,atol=0,rtol=0)
        finally:
            handle.remove()
        measured_wave = decoder(measured)[0]
        fixed, measured_wave = [post.render(w[0], tokens, durations, speaker) for w in (fixed,measured_wave)]
        waves = [original, fixed, measured_wave, ref]
        mask = vowel_mask(row)
        assert all(w.shape == mask.shape and w.isfinite().all() for w in waves)
        # A centered analysis window must fit within the same vowel.
        interior = torch.nn.functional.pad(mask,(512,512)).unfold(0,1024,256).amin(-1) == 1
        desc = [post.describe(post.spectrum(w).abs().square())[interior] for w in waves]
        if index >= len(examples):
            errors = [torch.stack([z.mean() for z in (x-desc[-1]).abs().chunk(2,-1)]) for x in desc[:-1]]
            if interior.any():
                scores.append(torch.stack(errors))
            continue

        # Match vowel RMS and use one final playback gain for every condition.
        variants = [original]
        for wave in waves[1:]:
            scale = (original*mask).norm() / (wave*mask).norm()
            mixed = torch.lerp(original, wave*scale, mask)
            assert torch.equal(original[mask==0], mixed[mask==0])
            variants.append(mixed)
        gain = .86 / max(w.abs().max().item() for w in variants)
        body += f'<h2>Line {index+1}</h2><p>{html.escape(row["text"])}</p>'
        for n,(wave,label) in enumerate(zip(variants,labels),1):
            file = f'{index+1}-{n}.wav'
            sf.write(out/file, (wave*gain).numpy(),24000,subtype='PCM_16')
            body += f'<p>{n}. {label}<audio controls preload="none" src="{file}"></audio></p>'
            clips[file] = sha(out/file)
    report = dict(clips=clips, lines=[r['id'] for r in examples], conditions=labels, scored_readings=len(scores),
                  metrics=['24-band log-power MAE','24-band log-flatness MAE'], scores=torch.stack(scores).mean(0).tolist(),
                  notes='Held-out vowel interiors. Recorded durations. Metrics before listening gain. No training or Vocos.')
    (out/'index.html').write_text(document('Vowel input comparison',body))
    (out/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report['scored_readings'],report['scores'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('base',type=Path)
    parser.add_argument('out',type=Path)
    args = parser.parse_args()
    run(args.base,args.out)
