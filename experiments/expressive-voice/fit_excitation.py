"""Fit the harmonic/noise mixing channel to periodicity measured in voiced training audio."""
import fcntl
import time

import numpy as np
import torch

from fit_full_readings import FULL
from pilot import fingerprint, save_json
from sequence_voice import CUES, HOP, RATE, ROOT, load, ownership, restore

DESTINATION = FULL.parent / "sequence-periodicity"


def periodic_mix(wave, pitch):
    frames = np.flatnonzero(pitch > 0)
    lag = np.rint(RATE / pitch[frames]).astype(int)
    width = RATE // 32
    padded = np.pad(wave, width + int(lag.max(initial=0)))
    center = frames * HOP + width + int(lag.max(initial=0))
    before = center[:, None] - lag[:, None] // 2 + np.arange(width) - width // 2
    a, b = padded[before], padded[before + lag[:, None]]
    a -= a.mean(axis=1, keepdims=True)
    b -= b.mean(axis=1, keepdims=True)
    correlation = (a*b).sum(axis=1) / ((a*a).sum(axis=1)*(b*b).sum(axis=1)).clip(1e-12)**0.5
    power = correlation.clip(.01, .99)
    amplitude = power**0.5 / (power**0.5 + (1-power)**0.5)
    return frames, torch.from_numpy(amplitude)


def observations(model, row):
    ids = torch.tensor([[model.vocabulary.get(p, 0) for p in row["phones"]]])
    encoding, _ = model.encode(ids, torch.tensor([CUES.index(row["cue"])]))
    owners, position = ownership(row["durations"])
    frames = encoding[0, owners]
    inputs = torch.cat((frames, torch.from_numpy(position[:, None])), dim=1)
    hidden = model.frames[:-1](inputs.T[None])[0].T
    indices, target = periodic_mix(row["wave"], row["pitch"])
    x = torch.cat((hidden[indices], torch.ones(len(indices), 1)), dim=1)
    return x.double(), target.double()


@torch.no_grad()
def train():
    parent = FULL / "reader.pt"
    model = restore(parent)
    rows, _ = load()
    output = model.frames[-1]
    original = torch.cat((output.weight[-1, :, 0], output.bias[-1:])).double()
    width = len(original)
    gram, rhs = torch.zeros(width, width, dtype=torch.float64), torch.zeros_like(original)
    count = 0
    started = time.monotonic()
    for row in rows:
        if row["split"] != "train":
            continue
        x, target = observations(model, row)
        gram += x.T @ x
        rhs += x.T @ torch.logit(target)
        count += len(target)
    penalty = torch.eye(width, dtype=torch.float64) * (.05 * count)
    penalty[-1, -1] = 0
    fitted = torch.linalg.solve(gram + penalty, rhs)
    predictions = [observations(model, r) for r in rows if r["split"] == "dev"]
    x = torch.cat([p[0] for p in predictions])
    target = torch.cat([p[1] for p in predictions])
    def rmse(weight):
        return torch.mean(((x @ weight).sigmoid() - target)**2).sqrt().item()
    output.weight[-1, :, 0].copy_(fitted[:-1])
    output.bias[-1].copy_(fitted[-1])
    DESTINATION.mkdir(exist_ok=True)
    temporary = DESTINATION / "reader.tmp"
    torch.save(dict(state=model.state_dict(), vocabulary=model.vocabulary), temporary)
    temporary.replace(DESTINATION / "reader.pt")
    report = dict(parent_sha256=fingerprint(parent), sha256=fingerprint(DESTINATION / "reader.pt"),
                  train_voiced_frames=count, dev_voiced_frames=len(target), parameters_refit=width,
                  parent_mix_rmse=rmse(original), fitted_mix_rmse=rmse(fitted),
                  wall_seconds=time.monotonic()-started)
    save_json(DESTINATION / "training.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    with (ROOT / "compute.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        train()
