"""Fit a shared minimum-phase spectral correction on paired training readings."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile
from scipy.signal import lfilter, welch

from darian_voca import ASSETS, RUN
from pilot import fingerprint, save_json
from six_emotions import DEST
from speak_darian import load_voice, speak_text

RATE = 24000
CENTERS = 100 * 2 ** (np.arange(21) / 3)
OUT = RUN / "equalizers"


def profile(samples):
    frequency, power = welch(samples, fs=RATE, nperseg=2048, noverlap=1024)
    levels = []
    for f in CENTERS:
        band = (frequency >= f * 2 ** (-1 / 6)) & (frequency < f * 2 ** (1 / 6))
        levels.append(10 * np.log10(max(np.mean(power[band]), 1e-16)))
    levels = np.asarray(levels)
    return levels - np.mean(levels)


def active_level(samples):
    hop = RATE // 50
    blocks = samples[: len(samples) // hop * hop].reshape(-1, hop)
    power = np.mean(blocks**2, axis=1)
    # Average speech-active energy; leading/trailing silence and pause duration should not set gain.
    active = power > power.max() * 1e-3
    return 10 * np.log10(max(float(power[active].mean()), 1e-12))


def minimum_phase_response(shape_db):
    size = 4096
    frequency = np.fft.rfftfreq(size, 1 / RATE)
    response = np.interp(
        np.log(np.maximum(frequency, CENTERS[0])), np.log(CENTERS), shape_db
    )
    cepstrum = np.fft.irfft(response * np.log(10) / 20, n=size)
    causal = np.zeros_like(cepstrum)
    causal[0] = cepstrum[0]
    causal[1 : size // 2] = 2 * cepstrum[1 : size // 2]
    causal[size // 2] = cepstrum[size // 2]
    taps = np.fft.irfft(np.exp(np.fft.rfft(causal)), n=size)[:257].copy()
    taps[-32:] *= np.cos(np.linspace(0, np.pi / 2, 32)) ** 2
    return taps


def fit(checkpoint, destination):
    model = load_voice(checkpoint, ASSETS / "phonemizer")
    rows = [
        r
        for r in json.loads((DEST / "manifest.json").read_text())["scripts"]
        if r["split"] == "train"
    ]
    cache = []
    differences = []
    refs = []
    manifest = hashlib.sha256()
    for i, r in enumerate(rows):
        wav = DEST / (r["id"] + ".wav")
        rate, pcm = wavfile.read(wav)
        assert rate == RATE and pcm.dtype == np.int16 and pcm.ndim == 1
        manifest.update(f"{r['id']} {fingerprint(wav)}\n".encode())
        ref = pcm.astype(float) / 32768
        wave = speak_text(model, r["transcript"], r["cue"])[0].numpy()
        differences.append(profile(ref) - profile(wave.astype(float)))
        refs.append(active_level(ref))
        cache.append(wave)
        if (i + 1) % 64 == 0:
            print(i + 1, len(rows), flush=True)
    raw = np.median(differences, axis=0)
    # Shrink toward flat gain and penalize curvature on the log-frequency grid.
    roughness = np.diff(np.eye(len(CENTERS)), n=2, axis=0)
    shape = np.linalg.solve(
        1.2 * np.eye(len(CENTERS)) + 4 * roughness.T @ roughness, raw
    )
    shape = (shape - shape.mean()).clip(-5, 5)
    taps = minimum_phase_response(shape)
    levels = [active_level(lfilter(taps, [1], x)) for x in cache]
    gain = float(np.clip(np.median(np.asarray(refs) - levels), -3, 3))
    destination.mkdir(exist_ok=True, parents=True)
    report = {
        "parent_sha256": fingerprint(checkpoint),
        "training_readings": len(rows),
        "distinct_training_texts": len({r["scene"] for r in rows}),
        "training_wavs_sha256": manifest.hexdigest(),
        "sample_rate": RATE,
        "band_centers_hz": CENTERS.tolist(),
        "shape_db": shape.tolist(),
        "gain_db": gain,
        "taps": taps.tolist(),
        "training_median_active_ref_dbfs": float(np.median(refs)),
        "training_median_active_after_shape_dbfs": float(np.median(levels)),
    }
    save_json(destination / "equalizer.json", report)
    print(
        "level gain (dB)",
        gain,
        "shape range",
        shape.min(),
        shape.max(),
        "taps",
        len(taps),
        flush=True,
    )


def equalize(wave, report):
    output = lfilter(report["taps"], [1], wave) * 10 ** (report["gain_db"] / 20)
    return (output / max(1.0, float(abs(output).max()) / 0.99)).astype("float32")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    fit(args.checkpoint, args.output)
