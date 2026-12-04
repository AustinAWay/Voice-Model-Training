"""Measure spectral-envelope error on held-out scripts after aligning speech in time."""
import argparse
import json
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
from scipy.spatial.distance import cdist

from darian_voca import load_checkpoint
from pilot import fingerprint, save_json
from six_emotions import DEST
from speak_darian import speak_text


def envelope(wave):
    # Compare the spectral shape of audible speech independent of overall gain.
    trimmed, _ = librosa.effects.trim(wave, top_db=40, frame_length=512, hop_length=120)
    mel = librosa.feature.melspectrogram(y=trimmed, sr=24000, n_fft=1024, hop_length=240,
                                         n_mels=64, fmin=60, fmax=11500)
    db = librosa.power_to_db(mel, ref=np.max, top_db=65)
    return librosa.feature.mfcc(S=db, n_mfcc=21)[1:].T


def distance(a, b):
    costs = cdist(a, b, metric="euclidean") / np.sqrt(a.shape[1])
    _, path = librosa.sequence.dtw(C=costs, global_constraints=True, band_rad=0.18)
    return float(costs[path[:, 0], path[:, 1]].mean())


@torch.inference_mode()
def measure(path):
    torch.set_num_threads(2)
    voice = load_checkpoint(path)
    rows = json.loads((DEST / "manifest.json").read_text())["scripts"]
    scores = {}
    for r in rows:
        if r["split"] != "dev":
            continue
        ref, sr = sf.read(DEST / (r["id"] + ".wav"), dtype="float32")
        assert sr == voice.config.sample_rate == 24000
        generated, _ = speak_text(voice, r["transcript"], r["cue"], seed=73)
        scores[r["id"]] = distance(envelope(ref), envelope(generated.numpy()))
    return dict(checkpoint_sha256=fingerprint(path), split="dev", readings=len(scores),
                metric="DTW-aligned RMS difference of 20 log-mel cepstral coefficients, excluding energy",
                median=float(np.median(list(scores.values()))), per_reading=scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = measure(args.checkpoint)
    save_json(args.output, report)
    print(report["readings"], "readings, median spectral-envelope error", report["median"])
