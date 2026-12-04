"""One-shot free-running test on whole recordings from the excluded authors."""
import argparse
import json
from pathlib import Path
import sqlite3
import time

import ctranslate2
import numpy as np
from rapidfuzz.distance import Levenshtein
from scipy.io import wavfile
from scipy.signal import resample_poly
import torch

from darian_voca import load_checkpoint
from evaluate_student import recognize
from pilot import OUTPUT, fingerprint, save_json
from six_emotions import DEST
from speak_darian import speak_text
from student import tokens


def test_chapters(checkpoint, corpus):
    model = load_checkpoint(checkpoint)
    six = json.loads((DEST / "manifest.json").read_text())["scripts"]
    authors = {r["source"].split("_")[0] for r in six if r["split"] != "train" and r["source"] != "original"}
    training = [json.loads(line) for line in (corpus / "train.jsonl").read_text().splitlines()]
    if any(r["origin"].split("_")[0] in authors for r in training):
        raise ValueError("Held-out chapter author present in the training manifest.")
    folder = OUTPUT / "student-data"
    with sqlite3.connect(f"file:{OUTPUT}/live/ledger.sqlite?mode=ro", uri=True) as db:
        hashes = dict(db.execute("SELECT id, sha FROM expansion WHERE sha IS NOT NULL"))
    rows = [r for r in json.loads((folder/"manifest.json").read_text())
            if r["source"].split("_")[0] in authors and r["id"] in hashes]
    if not rows:
        raise ValueError("No recorded passages are available for these held-out authors.")
    results = []
    for r in rows:
        path = folder / (r["id"] + ".wav")
        if fingerprint(path) != hashes[r["id"]]:
            raise ValueError(f"Source WAV mismatch for {r['id']}")
        rate, pcm = wavfile.read(path)
        assert rate == model.config.sample_rate == 24000
        start = time.perf_counter()
        samples, _ = speak_text(model, r["transcript"], r["cue"], seed=73)
        elapsed = time.perf_counter() - start
        words = tokens(r["transcript"])
        edits = []
        for audio in (pcm.astype(np.float32)/32768, samples.numpy()):
            ctranslate2.set_random_seed(73)
            edits.append(Levenshtein.distance(words, recognize(resample_poly(audio, 2, 3))))
        results.append(dict(id=r["id"], source=r["source"], cue=r["cue"], reference_sha256=hashes[r["id"]],
                            words=len(words), reference_edits=edits[0], model_edits=edits[1],
                            reference_seconds=len(pcm)/rate, generated_seconds=len(samples)/rate,
                            synthesis_seconds=elapsed))
    return dict(checkpoint_sha256=fingerprint(checkpoint), corpus_manifest_sha256=fingerprint(corpus/"train.jsonl"),
                test="complete original chapter excerpts; authors excluded from all voice training",
                recognizer="Whisper base.en, beam 1, seed 73, no previous-text conditioning",
                passages=len(rows), words=sum(r["words"] for r in results),
                model_edits=sum(r["model_edits"] for r in results),
                reference_edits=sum(r["reference_edits"] for r in results), readings=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    with torch.inference_mode():
        report = test_chapters(args.checkpoint, args.corpus)
    save_json(args.output, report)
    print({k:v for k,v in report.items() if k != "readings"})
