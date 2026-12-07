"""Frozen-backbone linear probes of the frequency-shape defect.

Corpus probe sees training rows only, in both predicted and recorded-prosody
conditions with recorded timing. The separate sentence probe deliberately sees
the rated validation sentence: it is a representation/memorization control.
Neither changes the decoder or the running text sandbox.
"""
import argparse
import fcntl
import html
import json
from pathlib import Path
import shutil
import time
from unittest.mock import patch

import torch
from torch import nn
from tiny_voca.data import AnnotatedDataset
from darian_sandbox import SandboxVoice, sha
from render_compact_decoder import write_wave


def normalized_shape(mel):
    return mel - torch.logsumexp(mel, -1, keepdim=True)


def replace_shape(original, shape):
    return normalized_shape(shape) + torch.logsumexp(original, -1, keepdim=True)


class LinearStats:
    def __init__(self, channels, bands):
        self.xx = torch.zeros(channels + 1, channels + 1, dtype=torch.float64)
        self.xy = torch.zeros(channels + 1, bands, dtype=torch.float64)
        self.frames = 0

    def add(self, hidden, target):
        x = torch.cat((hidden.double(), torch.ones(len(hidden), 1, dtype=torch.float64)), -1)
        self.xx += x.T @ x
        self.xy += x.T @ target.double()
        self.frames += len(x)

    def solve(self, ridge):
        penalty = torch.eye(len(self.xx), dtype=torch.float64) * ridge
        penalty[-1, -1] = 0
        solution = torch.linalg.solve(self.xx / self.frames + penalty, self.xy / self.frames)
        return dict(weight=solution[:-1].T.float(), bias=solution[-1].float())


class CaptureAcoustic(nn.Module):
    def forward(self, acoustic, f0, lengths, **unused):
        self.hidden = acoustic.detach()
        return acoustic.new_zeros(len(acoustic), 1)


def acoustic_features(model, item, recorded_prosody):
    tokens = item['tokens'][None]
    capture = CaptureAcoustic()
    original_prosody = model.predict_prosody

    def oracle(frames, mask):
        hidden, _ = original_prosody(frames, mask)
        return hidden, item['prosody'][None].clone()

    with patch.object(model, 'vocoder', capture), \
         patch.object(model, 'predict_durations', return_value=item['durations'][None]):
        args = (tokens, item['stress'][None], torch.tensor([tokens.shape[1]]),
                torch.tensor([item['speaker']]))
        if recorded_prosody:
            with patch.object(model, 'predict_prosody', side_effect=oracle):
                model.synthesize(*args, seed=73)
        else:
            model.synthesize(*args, seed=73)
    return capture.hidden[0]


def apply_head(hidden, state):
    return torch.nn.functional.linear(hidden, state['weight'], state['bias'])


def errors(predicted, recorded):
    return dict(log_power_MAE=float((predicted-recorded).abs().mean()),
                normalized_shape_MAE=float((normalized_shape(predicted)-normalized_shape(recorded)).abs().mean()))


def main(args):
    torch.set_num_threads(2)
    if args.out.exists():
        raise ValueError('Preserve existing experiment outputs')
    voice = SandboxVoice(args.root)
    model, adapter = voice.model, voice.model.vocoder
    corpus = args.root/'outputs/expressive-voice/student/darian-tiny-voca-wide'
    datasets = {name: AnnotatedDataset(corpus/f'annotations/{name}.jsonl', model.config,
                                      acoustic_root=corpus/'features', cache=False, voiced_vowels=True)
                for name in ('train', 'validation')}
    texts = {r['text'].strip().casefold() for r in datasets['validation'].rows}
    if any(r['text'].strip().casefold() in texts for r in datasets['train'].rows):
        raise ValueError('Training and validation texts overlap')
    args.out.mkdir(parents=True)
    recipe = dict(kind='frozen_backbone_frequency_shape_linear_probe',
                  performer_sha256=voice.setup['performer_checkpoint_sha256'],
                  decoder_sha256=voice.decoder_hashes['10'], decoder_frozen=True,
                  head_parameters=sum(p.numel() for p in adapter.head.parameters()),
                  probe_only_extra_neural_parameters=sum(p.numel() for p in adapter.head.parameters()),
                  original_head_retained_to_hold_total_power_fixed=True,
                  corpus_ridge=1e-4, sentence_ridge=1e-6,
                  corpus_training_conditions=['recorded_timing_predicted_prosody', 'recorded_timing_recorded_prosody'],
                  corpus_validation_text_overlap=0,
                  manifests={n: sha(corpus/f'annotations/{n}.jsonl') for n in datasets},
                  original_head_preserved=True, sandbox_unchanged=True,
                  caveats=['Sentence probe fits the exact rated validation sentence; it tests memorization only.',
                           'Corpus probe uses training rows only, but the base performer already used its own validation for development.',
                           'Squared log-shape regression is a diagnostic, not an optimal perceptual training objective.',
                           'Recorded timing/prosody controls do not demonstrate autonomous text synthesis.',
                           'Decoder10 was trained on the rated sentence; arbitrary-text decoder quality is unproven.'])
    (args.out/'recipe.json').write_text(json.dumps(recipe, indent=2)+'\n')
    start = time.monotonic()
    stats = LinearStats(model.config.channels, model.config.n_mels)
    for i in range(len(datasets['train'])):
        item = datasets['train'][i]
        target = normalized_shape(item['mel'])
        for oracle in (False, True):
            stats.add(acoustic_features(model, item, oracle), target)
        if (i+1) % 100 == 0:
            print(json.dumps(dict(training_rows=i+1, seconds=time.monotonic()-start)), flush=True)
    fitted = stats.solve(recipe['corpus_ridge'])
    torch.save(dict(head=fitted, recipe=recipe, rows=len(datasets['train']), frames=stats.frames), args.out/'corpus-shape-head.pt')
    rows = datasets['validation'].rows
    index = next(i for i, r in enumerate(rows) if r['id']=='six-73ad788e6a2ee721-curious')
    item = datasets['validation'][index]
    hidden = acoustic_features(model, item, True)
    one = LinearStats(model.config.channels, model.config.n_mels)
    one.add(hidden, normalized_shape(item['mel']))
    sentence = one.solve(recipe['sentence_ridge'])
    torch.save(dict(head=sentence, recipe=recipe, validation_sentence_used_for_fitting=rows[index]['id']), args.out/'sentence-only-shape-head.pt')
    evaluation = []
    for i, row in enumerate(rows):
        current = datasets['validation'][i]
        entry = dict(id=row['id'], conditions={})
        for oracle in (False, True):
            h = acoustic_features(model, current, oracle)
            original = adapter.head(h)*adapter.scale+adapter.mean
            repaired = replace_shape(original, apply_head(h, fitted))
            entry['conditions']['recorded_prosody' if oracle else 'predicted_prosody'] = dict(
                original=errors(original, current['mel']), corpus_head=errors(repaired, current['mel']))
        evaluation.append(entry)
    original = adapter.head(hidden)*adapter.scale+adapter.mean
    sentence_mel = replace_shape(original, apply_head(hidden, sentence))
    corpus_mel = replace_shape(original, apply_head(hidden, fitted))
    labels = {'19': 'Same sentence fitted head · diagnostic memorization · recorded timing/prosody',
              '20': 'Training-corpus fitted head · recorded timing/prosody',
              '21': 'Training-corpus fitted head · fully predicted from text'}
    waves = {'19': adapter.decoder(sentence_mel[None]), '20': adapter.decoder(corpus_mel[None])}
    # Preserve the original power and substitute only the probe's predicted shape.
    def shape_forward(acoustic, f0, lengths, **unused):
        baseline = adapter.head(acoustic)*adapter.scale+adapter.mean
        mel = replace_shape(baseline, apply_head(acoustic, fitted))
        return nn.utils.rnn.pad_sequence([adapter.decoder(m[None, :int(n)])[0]
                                         for m, n in zip(mel, lengths)], batch_first=True)
    with patch.object(adapter, 'forward', side_effect=shape_forward):
        waves['21'] = voice.generate(rows[index]['text'], rows[index]['speaker'], '10')[0]
    results = dict(recipe=recipe, training_rows=len(datasets['train']), training_frames_including_two_conditions=stats.frames,
                   elapsed_seconds=time.monotonic()-start, validation=evaluation,
                   sentence_probe_error=errors(sentence_mel, item['mel']),
                   labels=labels, clips={}, quality='Awaiting listening; no naturalness conclusion from feature errors')
    for key, wave in waves.items():
        results['clips'][key] = write_wave(wave, args.out/f'clip-{key}.wav')
    sources = args.out/'sources'
    sources.mkdir()
    for name in ('probe_mel_shape_head.py', 'darian_sandbox.py', 'darian_compact_decoder.py'):
        shutil.copyfile(Path(__file__).with_name(name), sources/name)
    results['sources'] = {p.name: sha(p) for p in sources.iterdir()}
    (args.out/'results.json').write_text(json.dumps(results, indent=2)+'\n')
    page = ['<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Testing the feature head</title><style>body{font:18px/1.5 system-ui;background:#f7f6ef;color:#172a28;max-width:850px;padding:30px 20px;margin:auto}article{background:white;border:1px solid #c5cec6;padding:18px;margin:20px 0;border-radius:8px}audio{width:100%}h1{font:40px Georgia}a{color:#17584c}</style><h1>Testing the feature head</h1><p>Same fixed decoder. A small diagnostic head predicts frequency shape; the original head supplies total feature power. 19 deliberately fits this exact sentence; 20 and 21 fit only the training corpus. The running sandbox is unchanged.</p>']
    for key, label in {'13':'Recorded features · accepted reference', '16':'Recorded frequency shape · accepted near-reference', **labels}.items():
        src = f'clip-{key}.wav' if key in labels else f'../text-bridge-controls/clip-{key}.wav'
        page.append(f'<article><b>Clip {key}</b><p>{html.escape(label)}</p><audio controls preload="metadata" src="{src}"></audio></article>')
    page.append('<p><a href="results.json">Exact fit and results</a> · <a href="http://127.0.0.1:18790/">Unchanged text sandbox</a></p><script>document.addEventListener("play",e=>{if(e.target.tagName==="AUDIO")document.querySelectorAll("audio").forEach(a=>{if(a!==e.target)a.pause()})},true)</script>')
    (args.out/'index.html').write_text('\n'.join(page))
    print(json.dumps(dict(out=str(args.out), sentence_probe=results['sentence_probe_error'], seconds=results['elapsed_seconds'])), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    with (args.root/'outputs/expressive-voice/student/compute.lock').open('r') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with torch.inference_mode():
            main(args)
