"""Learn Darian's 8–12 kHz spectral envelope from native 24 kHz training audio."""

import argparse
import itertools
import json
from time import monotonic

import numpy as np
import torch
from scipy.io import wavfile
from scipy.signal import resample_poly
from torch import nn
from torch.nn import functional as F

from pilot import OUTPUT, fingerprint, save_json
from six_emotions import DEST
from student import ROOT

RATE = 24_000
HOP = 240
WINDOW = np.hanning(960 + 1)[:-1]
FREQ = np.fft.rfftfreq(len(WINDOW), 1 / RATE)
HIGH_EDGES = np.arange(7750, 12001, 250)
HIGH_CENTERS = (HIGH_EDGES[:-1] + HIGH_EDGES[1:]) / 2
OUT = ROOT / "contrastive-bandwidth"


def spectrum(samples):
    padded = np.pad(samples, (len(WINDOW) // 2, len(WINDOW) // 2))
    return np.fft.rfft(
        np.lib.stride_tricks.sliding_window_view(padded, len(WINDOW))[::HOP] * WINDOW
    )


def band_power(stft, edges):
    index = np.searchsorted(FREQ, edges)
    return np.stack(
        [
            np.mean(abs(stft[:, left:right]) ** 2, axis=1)
            for left, right in itertools.pairwise(index)
        ],
        axis=1,
    )


def low_features(samples16):
    # Use the inference resampler on both sides of training so the 8 kHz rolloff matches.
    low = resample_poly(samples16, 3, 2)
    power = band_power(spectrum(low), np.arange(0, 8001, 250))
    level = power.sum(axis=1, keepdims=True).clip(min=1e-10)
    ratios = 10 * np.log10(np.maximum(power / level, 1e-8))
    f = np.concatenate([ratios, 10 * np.log10(level)], axis=1)
    padded = np.pad(f, ((1, 1), (0, 0)), mode="edge")
    features = np.concatenate([padded[i : i + len(f)] for i in range(3)], axis=1)
    return low, features.astype("float32"), level


def source_rows():
    metadata = json.loads((ROOT / "six-4m5-pooled/training.json").read_text())
    used = set(metadata["training_audio_ids"])
    groups = []
    for name in ("live", "student-data", "six-emotions"):
        folder = OUTPUT / name
        manifest = json.loads((folder / "manifest.json").read_text())
        rows = manifest if isinstance(manifest, list) else manifest["scripts"]
        groups.extend(
            (folder, r) for r in rows if r["id"] in used and r["split"] == "train"
        )
    if {r["id"] for _, r in groups} != used:
        raise ValueError("Missing sources for the aligned training corpus.")
    return groups


def arrays(rows):
    inputs = []
    targets = []
    for folder, row in rows:
        rate, pcm = wavfile.read(folder / (row["id"] + ".wav"))
        if rate != RATE or pcm.dtype != np.int16 or pcm.ndim != 1:
            raise ValueError("Expected original 24 kHz mono PCM.")
        audio = pcm.astype(float) / 32768
        reduced = resample_poly(audio, 2, 3)
        _, features, level = low_features(reduced)
        high = band_power(spectrum(audio), HIGH_EDGES)
        length = min(len(level), len(high))
        keep = level[:length, 0] > 0.01
        inputs.append(features[:length][keep])
        targets.append(
            (10 * np.log10((high[:length] / level[:length]).clip(1e-8, 1e2)))[
                keep
            ].astype("float32")
        )
    return tuple(torch.from_numpy(np.concatenate(x)) for x in (inputs, targets))


class Bandwidth(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(99, 96),
            nn.SiLU(),
            nn.Linear(96, 64),
            nn.SiLU(),
            nn.Linear(64, len(HIGH_CENTERS)),
        )
        self.register_buffer("mean", torch.zeros(99))
        self.register_buffer("std", torch.ones(99))
        self.register_buffer("target_mean", torch.zeros(len(HIGH_CENTERS)))
        self.register_buffer("target_std", torch.ones(len(HIGH_CENTERS)))

    def forward(self, x):
        return self.net((x - self.mean) / self.std) * self.target_std + self.target_mean


def train(epochs):
    start = monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    groups = source_rows()
    training = arrays(groups)
    validation = arrays(
        [
            (DEST, r)
            for r in json.loads((DEST / "manifest.json").read_text())["scripts"]
            if r["split"] == "dev"
        ]
    )
    x, y = training
    model = Bandwidth()
    model.mean.copy_(x.mean(0))
    model.std.copy_(x.std(0).clamp_min(0.05))
    model.target_mean.copy_(y.mean(0))
    model.target_std.copy_(y.std(0).clamp_min(0.05))
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    best = float("inf")
    for epoch in range(1, epochs + 1):
        for group in torch.randperm(len(x)).split(1024):
            predicted = model(x[group])
            loss = F.smooth_l1_loss(predicted, y[group], beta=3.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            score = float((model(validation[0]) - validation[1]).abs().mean())
        if score < best:
            best = score
            temp = OUT / "decoder.tmp"
            torch.save(model.state_dict(), temp)
            temp.replace(OUT / "decoder.pt")
        if epoch == 1 or epoch % 5 == 0:
            print(epoch, round(score, 3), flush=True)
    save_json(
        OUT / "bandwidth-training.json",
        {
            "parameters": sum(p.numel() for p in model.parameters()),
            "training_clips": len(groups),
            "training_frames": len(x),
            "development_frames": len(validation[0]),
            "development_high_band_mae_db": best,
            "epochs": epochs,
            "sha256": fingerprint(OUT / "decoder.pt"),
            "source_manifest_sha256": fingerprint(
                ROOT / "six-4m5-pooled/training.json"
            ),
            "elapsed_seconds": monotonic() - start,
        },
    )


@torch.inference_mode()
def extend(model, samples16):
    low, features, level = low_features(samples16)
    shape = model(torch.from_numpy(features)).numpy()
    gains = np.sqrt(level * 10 ** (np.clip(shape, -80, 10) / 10) / np.sum(WINDOW**2))
    # Filter continuous noise so adjacent synthesis windows share phase.
    noise = np.random.default_rng(73).standard_normal(len(low))
    noise_fft = spectrum(noise)
    bins = FREQ >= HIGH_EDGES[0]
    scale = np.vstack([np.interp(FREQ[bins], HIGH_CENTERS, row) for row in gains])
    rise = np.clip((FREQ[bins] - HIGH_EDGES[0]) / 250, 0, 1)
    noise_fft[:, : np.argmax(bins)] = 0
    noise_fft[:, bins] *= scale * rise
    frames = np.fft.irfft(noise_fft) * WINDOW
    out = np.zeros(len(low) + len(WINDOW))
    weights = np.zeros_like(out)
    for i, frame in enumerate(frames):
        sl = slice(i * HOP, i * HOP + len(WINDOW))
        out[sl] += frame
        weights[sl] += WINDOW**2
    sl = slice(len(WINDOW) // 2, len(WINDOW) // 2 + len(low))
    audio = low + out[sl] / weights[sl].clip(min=1e-8)
    return (audio / max(1.0, float(abs(audio).max()) / 0.99)).astype("float32")


def load_wideband_voice(checkpoint, decoder=OUT / "decoder.pt"):
    from compact_pronunciation import load_compact_voice

    read = load_compact_voice(checkpoint)
    model = Bandwidth()
    model.load_state_dict(torch.load(decoder, map_location="cpu", weights_only=True))
    model.eval()

    def speak(text):
        narrow = read(text).astype("float32") / 32768
        return (extend(model, narrow) * 32767).round().astype("<i2")

    return speak


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--epochs", type=int, default=25)
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(393)
    train(args.epochs)
