"""Localize residual voice texture on time-aligned, pulse-gated renders."""
import argparse
import json
from pathlib import Path

import soundfile as sf
import torch
from tiny_voca.data import VOWEL_IDS

from darian_voice import Voice
from native_acoustics import NativeHead, add_last_frame, predict_padded
from render_compact_decoder import sha, write_wave
from voice_tester import document

RATE = 24000


def vowel_mask(row):
    # Ramp inside each annotated vowel so other phones remain bit-identical.
    chunks = []
    for token, frames in zip(row['tokens'], row['durations'], strict=True):
        n = frames * 256
        t = torch.arange(n)
        distance = torch.minimum(t, n - 1 - t).clamp(0, 144) / 144
        chunks.append((0.5 - 0.5 * (torch.pi * distance).cos()) if token in VOWEL_IDS else torch.zeros(n))
    return torch.cat(chunks)


def disperse(wave):
    # Fixed unity-gain all-pass cascade. Only its frequency-dependent delay varies.
    fft = 1 << (len(wave) + 2048).bit_length()
    delay = torch.exp(-2j * torch.pi * torch.fft.rfftfreq(fft, dtype=torch.float64))
    response = torch.ones_like(delay)
    for pole in (0.96, 0.91, 0.82, 0.70):
        response *= ((delay - pole) / (1 - pole * delay)) ** 4
    torch.testing.assert_close(response.abs(), torch.ones_like(response.real))
    return torch.fft.irfft(torch.fft.rfft(wave.double(), n=fft) * response, n=fft)[:len(wave)].float()


@torch.inference_mode()
def run(base, out):
    student = base / 'student'
    corpus = student / 'darian-tiny-voca-wide'
    audition = base / 'vocos-audition-20261207'
    voice = Voice(student / 'darian-excitation-20261209/bundle')
    decoder = voice.model.vocoder.decoder
    decoder.gate_pulses = True
    weights = torch.load(student / 'native-acoustics-20261209/bridge.pt', weights_only=True)
    bridge = NativeHead(weights['inputs']).eval()
    bridge.load_state_dict(weights['model'])
    control = json.loads((audition / 'line1-input-control/manifest.json').read_text())['recording_id']
    validation = [json.loads(s) for s in (corpus / 'annotations/validation.jsonl').read_text().splitlines()]
    first = next(row for row in validation if row['id'] == control)
    second = next(row for row in validation if row['text_hash'] != first['text_hash'] and row['speaker'] != first['speaker'])
    out.mkdir(parents=True, exist_ok=True)
    body = '<h1>Where does the robotic sound come from?</h1><p>Compare A, B, and C on the same words. D is the source recording.</p>'
    result = {'parameters': voice.parameters, 'training_steps': 0, 'lines': []}
    for i, row in enumerate((first, second), 1):
        data = torch.load(corpus / 'features' / row['path'], weights_only=True)
        features = predict_padded(bridge, add_last_frame((data['mel'][None] + 5) / 5))
        wave = decoder(features)[0].flatten()
        ref = data['wave'].flatten()
        mask = vowel_mask(row)
        assert wave.shape == ref.shape == mask.shape and (mask == 1).any()
        # Match active vowel energy for the recording-assisted control.
        gain = ((wave * mask).norm() / (ref * mask).norm()).item()
        ref = ref * gain
        variants = [wave, torch.lerp(wave, disperse(wave), mask), torch.lerp(wave, ref, mask), ref]
        for variant in variants[1:3]:
            assert torch.equal(variant[mask == 0], wave[mask == 0])
            assert (variant[mask == 1] - wave[mask == 1]).square().mean() > 1e-8
        path = out / f'{i}-control.wav'
        level = write_wave(wave, path)['gain']
        if i == 1:
            assert sha(path) == sha(audition / 'darian-texture-test/recording-gated.wav')
        path.unlink()
        level = min(level, 0.95 / max(x.abs().max().item() for x in variants))
        body += f'<h2>Line {i}</h2><p>{row["text"]}</p>'
        clips = {}
        for label, variant in zip('ABCD', variants, strict=True):
            path = out / f'{i}-{label}.wav'
            sf.write(path, (variant * level).numpy(), RATE, subtype='PCM_16')
            body += f'<p>{label}<audio controls preload="none" src="{path.name}"></audio></p>'
            clips[label] = sha(path)
        result['lines'].append(dict(recording=row['id'], text=row['text'], vowel_seconds=float((mask>0).sum())/RATE, clips=clips))
    (out / 'index.html').write_text(document('Darian vowel test', body))
    result['conditions'] = ['pulse-gated bridge reconstruction', 'same with vowel-only all-pass phase dispersion',
                            'same with level-matched source vowels', 'level-matched source']
    (out / 'result.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('base', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    run(args.base, args.out)
