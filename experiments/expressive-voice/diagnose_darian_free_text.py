"""Measure whether replacing naturally voiced intervals can close the fresh-text gap."""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.ndimage import gaussian_filter1d

from check_private_darian import scoring, vocal_region
from darian_listening_gate import HOP, describe, distances, match
from darian_voice import Voice


def time_warp(wave, mapping, length):
    """Pitch-preserving overlap-add; each grain comes from a nearby mapped time."""
    width = 960
    window = np.hanning(width)
    result = np.zeros(length)
    weights = np.zeros(length)
    for i, center in enumerate(mapping):
        start = i * HOP - width // 2
        lo = max(0, start)
        hi = min(length, start + width)
        if hi <= lo:
            continue
        target = result[lo:hi] / np.maximum(weights[lo:hi], 0.001)
        win = window[lo - start : hi - start]
        source = int(center * HOP + lo - i * HOP)
        # Local alignment keeps overlapping grains in phase.
        shifts = np.arange(-120, 121, 4)
        indices = np.clip(
            source + shifts[:, None] + np.arange(hi - lo), 0, len(wave) - 1
        )
        pieces = wave[indices]
        overlap = win * weights[lo:hi]
        similarity = (pieces * target * overlap).sum(1) / np.sqrt(
            (pieces**2 * overlap).sum(1).clip(1e-8)
        )
        best = similarity.argmax() if np.any(overlap > 0.02) else len(shifts) // 2
        result[lo:hi] += pieces[best] * win
        weights[lo:hi] += win
    return result / weights.clip(0.001)


def run(base, work, out):
    path = work / "repeated-readings"
    panel = json.loads((path / "panel.json").read_text())[::4]
    voice = Voice(base / "student/darian-vowel-resynthesis/bundle")
    scale, _, _ = scoring(out)
    results = []
    for row in panel:
        takes = []
        for i in (1, 2, 3):
            wav, rate = sf.read(
                path / "audio" / (row["id"] + f"-{i}.wav"), dtype="float32"
            )
            if rate != 24000:
                raise ValueError("Unexpected sampling rate")
            takes.append(wav)
        a, b, c = takes
        free = voice.say(row["text"], row["cue"], "direct").numpy()
        first, third, generated = map(describe, (a, c, free))
        active = vocal_region(a, first)

        def distance(wave):
            return float(
                (distances(first, describe(wave), active, False) / scale).mean()
            )

        denom = distance(b)
        # All hybrids use take three's timeline, leaving the first two takes
        # exclusively for judging the outcome. This diagnostic is never served.
        aligned = time_warp(free, match(third, generated, False), len(c))
        identity = time_warp(c, np.arange(len(third["shape"])), len(c))
        voiced = np.zeros(len(third["shape"]))
        voiced[vocal_region(c, third)] = 1
        mask = np.interp(
            np.arange(len(c)),
            np.arange(len(voiced)) * HOP,
            gaussian_filter1d(voiced, 1),
        )
        pairs = {
            "third-take": c,
            "resampled-third-control": identity,
            "live": free,
            "live-aligned": aligned,
            "third-voiced-interiors": aligned * (1 - mask) + c * mask,
            "third-surroundings": aligned * mask + c * (1 - mask),
        }
        results.append(
            dict(
                id=row["id"],
                ratios={name: distance(value) / denom for name, value in pairs.items()},
            )
        )
    report = dict(
        rows=results,
        median_ratio={
            name: float(np.median([r["ratios"][name] for r in results]))
            for name in pairs
        },
        within_10pct={
            name: sum(r["ratios"][name] <= 1.1 for r in results) for name in pairs
        },
    )
    (out / "free-text-oracles.json").write_text(json.dumps(report, indent=2))
    print(report["median_ratio"], report["within_10pct"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k in ("base", "work", "out"):
        parser.add_argument(k, type=Path)
    args = parser.parse_args()
    run(args.base, args.work, args.out)
