"""Check speaker resemblance with an encoder excluded from the training loss.

Use the English VoxCeleb CAMPPlus ONNX model from the sherpa-onnx
speaker-recongition-models release. All input recordings are scored locally.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import sherpa_onnx
import soundfile as sf
import torch
from scipy.signal import resample_poly

from darian_voca import load_checkpoint
from pilot import fingerprint, save_json
from six_emotions import DEST
from speak_darian import speak_text


@torch.inference_mode()
def evaluate(checkpoint, verifier_path, split):
    torch.set_num_threads(2)
    model = load_checkpoint(checkpoint)
    assert model.config.sample_rate == 24000
    config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
        model=str(verifier_path), num_threads=2, provider="cpu")
    verifier = sherpa_onnx.SpeakerEmbeddingExtractor(config)

    def embed(wave):
        stream = verifier.create_stream()
        stream.accept_waveform(16000, resample_poly(wave, 2, 3).astype(np.float32))
        stream.input_finished()
        vector = np.asarray(verifier.compute(stream))
        return vector / np.linalg.norm(vector)

    def recorded(row):
        wave, sr = sf.read(DEST / (row["id"] + ".wav"), dtype="float32")
        if sr != 24000:
            raise ValueError("Expected original 24 kHz recordings.")
        return embed(wave)

    rows = json.loads((DEST / "manifest.json").read_text())["scripts"]
    scenes = sorted({r["scene"] for r in rows if r["split"] == "train"})[:3]
    enrolled = [r for r in rows if r["scene"] in scenes]
    centroid = np.mean([recorded(r) for r in enrolled], axis=0)
    centroid /= np.linalg.norm(centroid)
    scores = []
    for row in rows:
        if row["split"] != split:
            continue
        samples, _ = speak_text(model, row["transcript"], row["cue"], seed=73)
        reference = recorded(row)
        generated = embed(samples.numpy())
        scores.append(dict(id=row["id"], paired=float(reference @ generated),
                           enrolled=float(centroid @ generated), ref_enrolled=float(centroid @ reference)))
    medians = {k: float(np.median([s[k] for s in scores])) for k in ("enrolled", "paired", "ref_enrolled")}
    return dict(checkpoint_sha256=fingerprint(checkpoint), verifier_sha256=fingerprint(verifier_path),
                verifier="3D-Speaker CAMPPlus VoxCeleb English 16k", split=split, readings=len(scores),
                median=medians, enrollment=[r["id"] for r in enrolled], rows=scores)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("verifier", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--split", choices=("dev", "test"), default="dev")
    args = p.parse_args()
    result = evaluate(args.checkpoint, args.verifier, args.split)
    save_json(args.output, result)
    print(result["median"])
