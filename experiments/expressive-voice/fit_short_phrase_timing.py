"""Learn timing for punctuation-delimited phrases of at most four phones."""

import argparse
import json
import shutil
from collections import defaultdict

import numpy as np

from compact_pronunciation import pronounce
from fit_phrase_shapes import recorded_phrases
from pilot import fingerprint, save_json
from sequence_voice_data import load
from six_emotions import DEST
from student import ROOT, load_voice, tokens


def train(source, destination):
    if source.resolve() == destination.resolve():
        raise ValueError("Choose a new output directory for the timing profile.")
    checkpoint = source / "acoustic.joblib"
    predicted = []

    def count_frames(pitch, spectrum, noise, rate):
        predicted.append(len(pitch))
        return np.zeros(len(pitch) * (rate // 100))

    read = load_voice(
        checkpoint, adjusted=True, pronounce=pronounce, synthesizer=count_frames
    )
    scripts = {
        r["id"]: r["transcript"]
        for r in json.loads((DEST / "manifest.json").read_text())["scripts"]
        if r["split"] == "train"
    }
    observed = defaultdict(list)
    for row in load()[0]:
        if row["split"] != "train":
            continue
        for text, mark, pitch in recorded_phrases(row, scripts[row["id"]]):
            phone_count = sum(len(pronounce(w).split()) for w in tokens(text))
            if not (0 < phone_count <= 4) or not len(pitch):
                continue
            predicted.clear()
            read(f"[{row['cue']}] {text}")
            if len(predicted) == 1:
                observed[row["cue"]].append(len(pitch) - predicted[0])
    pooled = np.median([d for group in observed.values() for d in group])
    if not np.isfinite(pooled):
        raise ValueError("No short training phrases aligned.")
    profile = json.loads((source / "prosody.json").read_text())
    for cue, settings in profile["profiles"].items():
        values = observed[cue]
        settings["short_phrase_extra_frames"] = float(np.median([pooled] * 8 + values))
    destination.mkdir(exist_ok=True)
    temp = destination / "acoustic.tmp"
    shutil.copyfile(checkpoint, temp)
    temp.replace(destination / checkpoint.name)
    save_json(destination / "prosody.json", profile)
    meta = json.loads((source / "training.json").read_text())
    meta.update(
        short_training_phrases={k: len(v) for k, v in observed.items()},
        source_profile_sha256=fingerprint(source / "prosody.json"),
    )
    save_json(destination / "training.json", meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source")
    p.add_argument("destination")
    args = p.parse_args()
    train(ROOT / args.source, ROOT / args.destination)
