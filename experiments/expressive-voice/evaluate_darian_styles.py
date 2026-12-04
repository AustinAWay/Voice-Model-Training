"""Identify the requested cue from differences between six readings of the same text."""
import argparse
import hashlib
import json
from math import gcd
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tiny_voca.infer import speak_text
import torch

from darian_voca import RUN, load_checkpoint
from diagnose_voice import measure
from evaluate_darian_voca import spectral_profile
from pilot import fingerprint, save_json
from six_emotions import CUES, DEST
from source_filter import synthesize
from student import load_voice


def features(audio):
    profile = spectral_profile(audio)
    values = measure(np.asarray(audio, dtype=float).copy())
    pitch = values['median_pitch_hz']
    return np.r_[np.log(values['active_span_s']), np.log(pitch) if pitch else np.nan,
                 values['pitch_span_semitones'] if pitch else np.nan, values['energy_span_db'],
                 values['internal_pause_s'] / values['active_span_s'], profile]


def center_by_scene(rows, table):
    """Remove text-specific duration and common timbre before comparing cues."""
    centered = np.stack([table[r["id"]] for r in rows])
    scenes = np.array([r["scene"] for r in rows])
    for scene in np.unique(scenes):
        indices = np.flatnonzero(scenes == scene)
        labels = [rows[i]["cue"] for i in indices]
        if len(labels) != len(CUES) or set(labels) != set(CUES):
            raise ValueError("Each scene needs all six cue readings, once each.")
        centered[indices] -= np.nanmean(centered[indices], axis=0)
    return centered


def recording_table(rows):
    # Cache reference features across checkpoint sweeps. Never inspect test audio
    # until explicitly evaluating that split. Invalidate on source or extractor change.
    digest = hashlib.sha256()
    for path in (Path(__file__), Path(__file__).with_name("diagnose_voice.py"),
                 Path(__file__).with_name("evaluate_darian_voca.py")):
        digest.update(path.read_bytes())
    for row in rows:
        digest.update(f"{row['id']} {fingerprint(DEST / (row['id']+'.wav'))}\n".encode())
    cache = RUN / ("cue-features-" + digest.hexdigest() + ".npz")
    if cache.exists():
        with np.load(cache, allow_pickle=False) as values:
            return dict(values), digest.hexdigest()
    table = {}
    for row in rows:
        rate, pcm = wavfile.read(DEST / (row['id'] + '.wav'))
        if rate != 24000 or pcm.dtype != np.int16 or pcm.ndim != 1:
            raise ValueError("Expected 24 kHz mono PCM.")
        table[row['id']] = features(resample_poly(pcm.astype(float) / 32768, 2, 3))
    with NamedTemporaryFile(dir=cache.parent, suffix='.npz', delete=False) as out:
        np.savez_compressed(out, **table)
    Path(out.name).replace(cache)
    return table, digest.hexdigest()


def classify_styles(speak=None, sample_rate=24000, split="dev"):
    rows = json.loads((DEST / 'manifest.json').read_text())['scripts']
    fit = [r for r in rows if r['split'] == 'train']
    held = [r for r in rows if r['split'] == split]
    if not held or {r["scene"] for r in fit}.intersection(r["scene"] for r in held):
        raise ValueError("Expected nonempty disjoint train and evaluation scenes.")
    table, cache_id = recording_table(fit + held)
    classifier = make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression(C=1., max_iter=1000))
    classifier.fit(center_by_scene(fit, table), [r['cue'] for r in fit])
    if speak is not None:
        factor = gcd(sample_rate, 16000)
        held_table = {r['id']: features(resample_poly(np.asarray(speak(r['transcript'], r['cue'])),
                                                      16000 // factor, sample_rate // factor)) for r in held}
    else:
        held_table = table
    predicted = classifier.predict(center_by_scene(held, held_table))
    labels = [r['cue'] for r in held]
    confusion = confusion_matrix(labels, predicted, labels=list(CUES))
    recall = confusion.diagonal() / confusion.sum(axis=1)
    return dict(split=split, training_scenes=len({r['scene'] for r in fit}), training_readings=len(fit),
                evaluation_scenes=len({r['scene'] for r in held}), readings=len(held), correct=int(confusion.trace()),
                accuracy=float(confusion.trace() / len(held)), macro_recall=float(recall.mean()),
                recall_by_cue=dict(zip(CUES, map(float, recall))), chance=1/len(CUES), labels=list(CUES),
                confusion_rows_true=confusion.tolist(), reference_features_sha256=cache_id)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--teacher', action='store_true')
    group.add_argument('--phrase', action='store_true')
    group.add_argument('--checkpoint', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--split', choices=('dev', 'test'), default='dev')
    args = parser.parse_args()
    torch.set_num_threads(2)
    path = RUN.parent / "six-4m5-phrase-shapes/acoustic.joblib" if args.phrase else args.checkpoint
    digest = fingerprint(path) if path else None
    rate, speak, profile_hash = 24000, None, None
    if args.phrase:
        profile_hash = fingerprint(path.with_name("prosody.json"))
        model = load_voice(path, adjusted=True, synthesizer=synthesize)
        rate = 16000

        def speak(text, cue):
            return model(f"[{cue}] {text}").astype(np.float32) / 32768

    elif path:
        model = load_checkpoint(path)

        def speak(text, cue):
            return speak_text(model, text, cue, seed=73)[0].numpy()

    with torch.inference_mode():
        report = classify_styles(speak, rate, args.split)
    if path and fingerprint(path) != digest:
        raise ValueError("Checkpoint changed during evaluation.")
    report.update(checkpoint_sha256=digest, profile_sha256=profile_hash)
    save_json(args.output, report)
    print(json.dumps(report), flush=True)
