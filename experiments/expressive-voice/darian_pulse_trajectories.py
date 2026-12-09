"""Learn a small dictionary of continuous pulse trajectories and text-conditioned keys."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.cluster.vq import kmeans2
from tiny_voca.data import VOWEL_IDS
from torch import nn
from torch.nn import functional as F

from darian_cycle_sequence import CycleModel, epochs, reconstruct
from darian_voice import Voice
from fit_darian_cycle_sequence import extract


def resample(values, length):
    return F.interpolate(
        values.T[None], size=length, mode="linear", align_corners=True
    )[0].T


class Trajectories(nn.Module):
    def __init__(self, state):
        super().__init__()
        for name, value in state.items():
            self.register_buffer(name, value)

    def render(self, wave, hidden, hz, tokens, durations):
        samples = wave.numpy()
        out = samples.copy()
        ends = durations.cumsum(0).numpy() * 256
        for token, start, stop in zip(tokens.tolist(), np.r_[0, ends[:-1]], ends):
            if token not in VOWEL_IDS:
                continue
            src = epochs(samples, hz.numpy(), start, stop)
            if src is None:
                continue
            marks, left, right, sign, grains, level = src
            prior = (
                (torch.from_numpy(grains) - self.center) @ self.basis.T
            ) / self.scale
            raw = torch.cat(
                (
                    hidden[marks // 256].mean(0),
                    prior.mean(0),
                    (hz[marks // 256] / 200).log().mean()[None],
                )
            )
            query = ((raw - self.key_mean) / self.key_std) @ self.projection
            nearest = (self.keys - query).square().mean(1).argmin()
            codes = resample(self.trajectories[nearest], len(marks))
            prediction = ((codes * self.scale) @ self.basis + self.center).numpy()
            out[start:stop] = reconstruct(
                samples, marks, left, right, prediction, level, sign, start, stop
            )
        return torch.from_numpy(out)


@torch.no_grad()
def fit(base, out):
    rng = np.random.default_rng(448)
    corpus = base / "student/darian-tiny-voca-wide"
    voice = Voice(base / "student/darian-pulse-repair/bundle")
    cycles = CycleModel(voice.model.config.channels)
    cycles.load_state_dict(torch.load(out / "sequence.pt", weights_only=True)["model"])
    rows = [
        json.loads(line)
        for line in (corpus / "annotations/train.jsonl").read_text().splitlines()
    ]
    keys, paths = [], []
    for hidden, native, aux, grains in extract(voice.model, corpus, rows):
        keys.append(
            torch.cat(
                (
                    hidden.float().mean(0),
                    cycles.encode(native.float()).mean(0),
                    aux[:, 1].float().mean()[None],
                )
            )
        )
        paths.append(resample(cycles.encode(grains.float()), 9))
    keys, paths = torch.stack(keys), torch.stack(paths)
    center, std = keys.mean(0), keys.std(0).clamp_min(0.03)
    features = (keys - center) / std
    _, axes = torch.linalg.eigh(features.T @ features)
    projection = axes[:, -32:]
    features = features @ projection
    centers, labels = kmeans2(
        features.numpy(),
        features[rng.choice(len(keys), 800, replace=False)].numpy(),
        minit="matrix",
        iter=30,
    )
    # Select the target trajectory nearest the median harmonic envelope in
    # each text-context cluster. Averaging waveform phase would smear harmonics.
    atoms, occupied = [], []
    for i, key in enumerate(centers):
        subset = paths[labels == i]
        if len(subset) == 0:
            continue
        harmonics = torch.fft.rfft(
            cycles.decode(subset) * torch.hann_window(257)
        ).abs()[..., 2:80:2]
        envelope = (harmonics + 0.3).log()
        error = (envelope - envelope.median(0).values).abs().mean((1, 2))
        atoms.append(subset[error.argmin()])
        occupied.append(key)
    state = dict(
        center=cycles.mean,
        basis=cycles.basis,
        scale=cycles.scale,
        key_mean=center,
        key_std=std,
        projection=projection,
        keys=torch.from_numpy(np.stack(occupied)),
        trajectories=torch.stack(atoms),
    )
    torch.save(state, out / "trajectories.pt")
    report = dict(
        training_vowels=len(paths),
        atoms=len(atoms),
        total_coefficients=voice.parameters + sum(v.numel() for v in state.values()),
    )
    (out / "trajectories-fit.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    fit(a.base, a.out)
