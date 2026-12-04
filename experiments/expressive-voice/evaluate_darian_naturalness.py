"""Score one 16 kHz waveform at a time with the evaluation-only UTMOS22 predictor."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch
from scipy.signal import resample_poly

from darian_voca import load_checkpoint
from pilot import fingerprint, save_json
from six_emotions import DEST, LIVE
from speak_darian import speak_text


class NaturalnessPredictor:
    def __init__(self, path):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])

    def score(self, wave):
        samples = resample_poly(wave, 2, 3).astype(np.float32)
        if samples.ndim != 1 or not np.isfinite(samples).all() or samples.size < 400:
            raise ValueError("Expected a finite mono speech clip at 24 kHz.")
        result, = self.session.run(None, {"wave": samples[None]})
        value = result.item()
        if not np.isfinite(value):
            raise ValueError("Nonfinite UTMOS score.")
        return value


@torch.inference_mode()
def evaluate(predictor, checkpoint, split, match_level=False):
    model = load_checkpoint(checkpoint) if checkpoint else None
    scores = {}
    source = LIVE if split == "pilot-test" else DEST
    partition = "test" if split == "pilot-test" else split
    rows = json.loads((source / "manifest.json").read_text())["scripts"]
    for row in rows:
        if row["split"] != partition:
            continue
        if model is None:
            samples, sr = sf.read(source / (row["id"] + ".wav"), dtype="float32")
        else:
            audio, _ = speak_text(model, row["transcript"], row["cue"], seed=73)
            samples, sr = audio.numpy(), model.config.sample_rate
        if sr != 24000:
            raise ValueError("Expected 24 kHz input.")
        if match_level:
            peak = np.abs(samples).max()
            active = samples[np.abs(samples) > 0.02 * peak]
            if not len(active):
                raise ValueError(f"Silent reading {row['id']}")
            samples = samples * min(0.96 / peak, 0.15 / np.sqrt(np.mean(active ** 2)))
        scores[row["id"]] = predictor.score(samples)
    return dict(split=split, readings=len(scores), matched_playback_level=match_level, predicted_mean=float(np.mean(list(scores.values()))),
                per_reading=scores, checkpoint_sha256=fingerprint(checkpoint) if checkpoint else None)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("predictor", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--split", choices=("dev", "test", "pilot-test"), default="dev")
    p.add_argument("--match-level", action="store_true", help="Use the active-RMS and peak levels of the blind ballot.")
    args = p.parse_args()
    torch.set_num_threads(2)
    report = evaluate(NaturalnessPredictor(args.predictor), args.checkpoint, args.split, args.match_level)
    report["predictor_sha256"] = fingerprint(args.predictor)
    report["predictor"] = "UTMOS22 strong, mono 16 kHz, one unpadded waveform per call"
    save_json(args.output, report)
    print(report["readings"], "readings, mean predicted naturalness", report["predicted_mean"])
