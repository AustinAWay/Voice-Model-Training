"""Compare public Tiny-Voca before and after conversion. No Darian assets."""

import argparse
import json
import os
import re
import time
from copy import deepcopy
from pathlib import Path

import torch
from faster_whisper import WhisperModel
from jiwer import process_words
from scipy.signal import resample_poly
from tiny_voca.infer import load_model, speak_text
from tiny_voca.text import phonemize, set_frontend

from calibrate_multirate import calibrate
from darian_multirate import RANK
from fit_darian_windows import frontend_size
from pilot import HERE, fingerprint, manifest
from speak_darian import load_voice


def words(text):
    return " ".join(re.findall("[a-z0-9']+", text.lower()))


def score(asr, wave, text):
    segments, _ = asr.transcribe(
        resample_poly(wave.numpy(), 2, 3),
        language="en",
        beam_size=1,
        temperature=0,
        condition_on_previous_text=False,
    )
    result = process_words(words(text), words(" ".join(s.text for s in segments)))
    return result.substitutions + result.deletions + result.insertions


def benchmark(checkpoint, phonemizer, recognizer, rank=RANK, trained=None):
    os.environ["DIZIONE_DATA"] = str(phonemizer)
    set_frontend("own")
    torch.set_num_threads(2)
    torch.manual_seed(73)
    parent = load_model(checkpoint)
    prompts = HERE / ("multirate-readings.txt" if trained else "retrain-dialogue-check.tsv")
    panel = [line.split("\t")[-1] for line in prompts.read_text().splitlines()]
    train = sorted({r["transcript"] for r in manifest() if r["split"] == "train"})
    assert not set(map(words, train)).intersection(map(words, panel))
    rows = [
        {"tokens": p.ids, "stress": p.stress, "speaker": s}
        for t in train
        for p in [phonemize(t)]
        for s in parent.config.speakers
    ]
    if trained:
        candidate = load_voice(trained, phonemizer)
        rank = candidate.acoustic_rank
    else:
        candidate = calibrate(deepcopy(parent), rows, rank)
    frontend = sum(frontend_size(phonemizer))
    asr = WhisperModel(
        str(recognizer), device="cpu", compute_type="int8", cpu_threads=2, local_files_only=True
    )
    report = {
        "scope": "Public Tiny-Voca conversion only. No Darian weights or quality claim.",
        "parent_sha256": fingerprint(checkpoint),
        "rank": rank,
        "calibration_texts": len(train),
        "panel_sha256": fingerprint(prompts),
        "panel_texts": len(panel),
        "words_per_voice": sum(len(words(t).split()) for t in panel),
        "frontend_values": frontend,
        "asr_sha256": fingerprint(recognizer / "model.bin"),
    }
    if trained:
        report.update(
            scope="Public teacher transfer smoke test on separate prompts.",
            trained_sha256=fingerprint(trained),
        )
    for name, model in (("parent", parent), ("trained" if trained else "converted", candidate)):
        total = sum(p.numel() for p in model.parameters())
        result = {"speech": total, "total_learned": total + frontend, "edits": {}}
        elapsed, audio = [], []
        for voice in model.config.speakers:
            speak_text(model, panel[0], voice, seed=73)
            edits = 0
            for text in panel:
                start = time.perf_counter()
                wave, _ = speak_text(model, text, voice, seed=73)
                elapsed.append(time.perf_counter() - start)
                audio.append(wave.numel() / model.config.sample_rate)
                edits += score(asr, wave, text)
            result["edits"][voice] = edits
        result["audio_seconds"] = round(sum(audio), 3)
        result["rtf"] = round(sum(elapsed) / sum(audio), 5)
        report[name] = result
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "phonemizer", "recognizer"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--trained", type=Path, help="Evaluate a public proxy export on separate readings.")
    parser.add_argument("--rank", type=int, choices=(64, 80, 96), default=RANK)
    args = parser.parse_args()
    print(json.dumps(benchmark(**vars(args)), indent=2))
