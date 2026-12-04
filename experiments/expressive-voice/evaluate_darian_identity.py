"""Compare generated speech with a Darian reference enrolled on training audio."""
import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from resemblyzer import VoiceEncoder, preprocess_wav
from speak_darian import speak_text

from darian_voca import load_checkpoint
from pilot import fingerprint, save_json
from six_emotions import DEST


def evaluate(checkpoint, split, source_voice=None):
    torch.set_num_threads(2)
    digest = fingerprint(checkpoint) if checkpoint else None
    model = load_checkpoint(checkpoint) if checkpoint else None
    def render(text, cue):
        audio, _ = speak_text(model, text, source_voice or cue, seed=73)
        return audio.numpy()

    report = evaluate_voice_identity(render if model is not None else None, split,
                                     model.config.sample_rate if model is not None else None, bool(source_voice))
    if checkpoint and fingerprint(checkpoint) != digest:
        raise ValueError("Checkpoint changed during speaker evaluation.")
    return dict(report, checkpoint_sha256=digest, voice=source_voice)


def evaluate_voice_identity(render, split, sample_rate, single_voice=False):
    """Evaluate a mono float PCM render(text, cue) against a fixed Darian enrollment."""
    encoder = VoiceEncoder("cpu", verbose=False)
    def embed(audio, rate):
        signal = preprocess_wav(np.asarray(audio, dtype=np.float32), source_sr=rate)
        if not len(signal):
            raise ValueError("The speaker verifier detected no speech.")
        return encoder.embed_utterance(signal)
    def recording(row):
        signal, rate = sf.read(DEST / (row["id"] + ".wav"), dtype="float32")
        return embed(signal, rate)

    rows = json.loads((DEST / "manifest.json").read_text())["scripts"]
    # Three complete training scenes give 18 readings, balanced across styles.
    scenes = sorted({r["scene"] for r in rows if r["split"] == "train"})[:3]
    enrolled = [r for r in rows if r["split"] == "train" and r["scene"] in scenes]
    prototype = np.mean([recording(r) for r in enrolled], axis=0)
    prototype /= np.linalg.norm(prototype)
    scores = []
    held = [r for r in rows if r["split"] == split]
    if single_voice:
        held = list({r["scene"]: r for r in held}.values())
    for r in held:
        if render is None:
            vector = recording(r)
        else:
            vector = embed(render(r["transcript"], r["cue"]), sample_rate)
        scores.append(float(vector @ prototype))
    return dict(verifier="Resemblyzer 0.1.4", split=split, enrollment=[r["id"] for r in enrolled],
                readings=len(held), distinct_texts=len({r["scene"] for r in held}),
                median_cosine=float(np.median(scores)), mean_cosine=float(np.mean(scores)),
                per_reading={r["id"]: v for r,v in zip(held, scores)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="Omit to score original recordings.")
    parser.add_argument("--source-voice", help="Score just this public voice on one copy of each text.")
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with torch.inference_mode():
        report = evaluate(args.checkpoint, args.split, args.source_voice)
    save_json(args.output, report)
    print(report["readings"], "readings; median speaker cosine", report["median_cosine"])
