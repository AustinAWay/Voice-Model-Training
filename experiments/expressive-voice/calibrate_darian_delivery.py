"""Fit style-specific tempo and pitch offsets on training scripts."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
import torch
from tiny_voca.train import atomic_save

from darian_voca import load_checkpoint
from diagnose_voice import measure
from pilot import fingerprint
from six_emotions import DEST
from speak_darian import speak_text


def calibrate(parent, output):
    if output.resolve() == parent.resolve():
        raise ValueError("Keep the parent checkpoint for a paired comparison.")
    state = torch.load(parent, map_location="cpu", weights_only=True)
    if state.get("delivery"):
        raise ValueError("Calibrate the original, unprofiled checkpoint.")
    model = load_checkpoint(parent)
    training = [r for r in json.loads((DEST / "manifest.json").read_text())["scripts"] if r["split"] == "train"]
    scenes = sorted({r["scene"] for r in training})[::2]
    readings = [r for r in training if r["scene"] in scenes]
    residuals = defaultdict(list)
    for r in readings:
        cue = r["cue"]
        audio, _ = speak_text(model, r["transcript"], cue, seed=73)
        rate, pcm = wavfile.read(DEST / (r["id"] + ".wav"))
        if rate != 24000:
            raise ValueError("Expected a 24 kHz recording.")
        target = measure(resample_poly(pcm.astype(float) / 32768, 2, 3))
        generated = measure(resample_poly(audio.numpy(), 2, 3))
        if generated["median_pitch_hz"] and target["median_pitch_hz"] and generated["pitch_span_semitones"] > 0:
            residuals[cue].append((
                np.log(generated["active_span_s"] / target["active_span_s"]),
                np.log(target["median_pitch_hz"] / generated["median_pitch_hz"]),
                np.log(target["pitch_span_semitones"] / generated["pitch_span_semitones"])))
    controls = {}
    for cue in sorted({r["cue"] for r in training}):
        if len(residuals[cue]) < len(scenes) // 2:
            raise ValueError(f"Too few measurable readings for {cue}")
        speed, pitch, spread = np.median(residuals[cue], axis=0)
        controls[cue] = dict(speed=float(np.clip(np.exp(speed), 0.8, 1.25)),
                             pitch_shift=float(np.clip(pitch, -0.15, 0.15)),
                             pitch_range=float(np.clip(np.exp(spread), 0.8, 1.35)))
    state.update(delivery=controls, calibration=dict(parent_sha256=fingerprint(parent),
                 training_ids=[r["id"] for r in readings], counts={k:len(v) for k,v in residuals.items()}))
    atomic_save(state, output)
    print(json.dumps(controls), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    calibrate(args.parent, args.output)
