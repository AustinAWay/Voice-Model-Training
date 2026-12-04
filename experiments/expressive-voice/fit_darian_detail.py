"""Fit waveform detail and estimate pitch roughness on accepted training lines."""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyworld
import soundfile as sf
import torch
from scipy.ndimage import gaussian_filter1d, minimum_filter1d
from scipy.signal import resample_poly

from darian_detail import DetailFilter
from darian_voca import load_checkpoint
from speak_darian import speak_text


def detail_stats(filt, wave):
    waveform = wave / (wave.square().mean().sqrt() + 1e-8)
    spectrum, components = filt.analyze(waveform)
    power = spectrum.abs().square()[0]
    energy = power.mean(0)
    active = energy > energy.max() * .01
    if not active.any():
        raise ValueError("Cannot estimate waveform detail from silence.")
    weights = filt.weights / filt.weights.sum(0).clamp_min(1e-6)
    detail = [(c[0, :, active].square().mean(-1) @ weights).sqrt() for c in components]
    bands = (power[:, active].mean(-1) @ weights).clamp_min(1e-6).log() * .5
    return torch.stack([*detail, bands - bands.mean()])


def residual_cents(x):
    x = np.ascontiguousarray(resample_poly(x, 2, 3), dtype=np.float64)
    pitch, time = pyworld.dio(x, 16000, frame_period=5)
    pitch = pyworld.stonemask(x, pitch, time, 16000)
    valid = minimum_filter1d(((pitch > 60) & (pitch < 500)).astype(int), size=11, mode="constant") > 0
    if valid.sum() < 12:
        return None
    cents = 1200 * np.log2(np.maximum(pitch, 50))
    return float(np.median(np.abs((cents - gaussian_filter1d(cents, 2))[valid])))


@torch.inference_mode()
def fit(checkpoint, corpus, out):
    model = load_checkpoint(checkpoint)
    filt = DetailFilter(None, model.config.sample_rate)
    accepted = {json.loads(x)["id"] for x in (corpus / "annotations/train.jsonl").read_text().splitlines()}
    groups = defaultdict(list)
    for line in (corpus / "train.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["id"] in accepted and row["split"] == "train":
            groups[row["voice_id"]].append(row)

    def sample(n):
        rng = random.Random(323)
        return {r["id"]: r for group in groups.values() for r in rng.sample(group, min(n, len(group)))}
    detail_rows, pitch_rows = sample(12), sample(10)
    details, pitches = [], []
    for key, row in (detail_rows | pitch_rows).items():
        target, rate = sf.read(row["audio"], dtype="float32")
        if rate != model.config.sample_rate:
            raise ValueError(f"Unexpected source rate for {key}")
        voice, _ = speak_text(model, row["text"], row["voice_id"], seed=73)
        if key in detail_rows:
            a, b = (detail_stats(filt, x[None]) for x in (torch.from_numpy(target), voice))
            details.append(torch.cat((a[:3] / b[:3].clamp_min(.05) - 1, (a[3] - b[3])[None])).numpy())
        if key in pitch_rows:
            a, b = residual_cents(target), residual_cents(voice.numpy())
            if a is not None and b is not None:
                pitches.append((a, b))
    target, generated = np.median(pitches, axis=0)
    result = dict(detail_readings=len(details), detail=np.median(details, axis=0).clip(-1, 1).tolist(),
                  pitch_readings=len(pitches), recorded_cents=target, generated_cents=generated,
                  pitch_smoothing=float(np.clip(1 - target / generated, 0, 1)))
    out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("checkpoint", "corpus", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    fit(args.checkpoint, args.corpus, args.out)
