"""Free-running Darian evaluation on text-disjoint splits and a familiar-text probe."""
import argparse
import hashlib
import json
from math import gcd
import time
from pathlib import Path

import ctranslate2
import numpy as np
import torch
from rapidfuzz.distance import Levenshtein
from scipy.io import wavfile
from scipy.signal import resample_poly, welch
from speak_darian import speak_text

from compare_continuity import measure
from darian_voca import ASSETS, RUN, load_checkpoint
from evaluate_student import recognize
from evaluate_six_voice import dialogue_rows
from pilot import HERE, fingerprint, save_json
from six_emotions import DEST, LIVE
from student import tokens


def select_rows(split, training_probe, released):
    if split == "dialogue":
        return dialogue_rows()
    source = LIVE if split == "pilot-test" else DEST
    partition = "test" if split == "pilot-test" else split
    rows = [r for r in json.loads((source / "manifest.json").read_text())["scripts"] if r["split"] == partition]
    if training_probe:
        accepted = {json.loads(line)["id"] for line in (RUN / "annotations/train.jsonl").read_text().splitlines()}
        scenes = sorted({r["scene"] for r in rows})
        scenes = [s for s in scenes if all(r["id"] in accepted for r in rows if r["scene"] == s)][:2]
        if len(scenes) != 2:
            raise ValueError("The training probe needs two complete six-style training scenes.")
        rows = [r for r in rows if r["scene"] in scenes]
    if released:
        rows = list({r["scene"]: r for r in rows}.values())
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Empty split or duplicate recording IDs.")
    return rows


def spectral_profile(audio):
    """Relative long-term power per octave. Subtraction removes overall gain."""
    frequency, power = welch(audio, fs=16000, nperseg=512, noverlap=256)
    edges = (62.5, 125, 250, 500, 1000, 2000, 4000, 8000)
    bands = np.array([power[(frequency >= low) & (frequency < high)].sum()
                      for low, high in zip(edges, edges[1:])], dtype=float)
    levels = 10 * np.log10(np.maximum(bands, 1e-20))
    return levels - levels.mean()


@torch.inference_mode()
def evaluate(path=None, released=False, training_probe=False, split="dev"):
    if path is None:
        return evaluate_voice(None, split=split, training_probe=training_probe)
    digest = fingerprint(path)
    model = load_checkpoint(path)

    def speak(text, cue):
        samples, _ = speak_text(model, text, cue, seed=73)
        return samples.numpy()

    result = evaluate_voice(speak, checkpoint=path, parameters=sum(p.numel() for p in model.parameters()),
                            released=released, split=split, training_probe=training_probe)
    if result["checkpoint_sha256"] != digest:
        raise ValueError("Checkpoint changed during model loading.")
    return result


def evaluate_voice(speak, *, checkpoint=None, parameters=None, split="dev",
                   training_probe=False, released=False, sample_rate=24000):
    """Score a local speak(text, cue) -> mono float PCM callable. None scores recordings."""
    if training_probe:
        split = "train"
    rows = select_rows(split, training_probe, released)
    has_reference = not released and split != "dialogue"
    if speak is None and not has_reference:
        raise ValueError("No source recordings exist for these prompts.")
    digest = fingerprint(checkpoint) if checkpoint else None
    if speak is not None:
        # Exclude dictionary/model initialization. Time complete text-to-wave calls.
        speak("Good morning.", "M2" if released else rows[0]["cue"])
    counts, timing, pitch, spectral, speed = {}, [], [], [], []
    source = LIVE if split == "pilot-test" else DEST
    source_hashes = hashlib.sha256()
    for row in rows:
        text = row["transcript"]
        voice = "M2" if released else row["cue"]
        if has_reference:
            wav = source / (row["id"] + ".wav")
            source_hashes.update(f"{row['id']} {fingerprint(wav)}\n".encode())
            rate, pcm = wavfile.read(wav)
            if rate != 24000 or pcm.dtype != np.int16 or pcm.ndim != 1:
                raise ValueError(f"Expected 24 kHz mono signed 16-bit WAV: {wav}")
            reference = resample_poly(pcm.astype(np.float32) / 32768, 2, 3)
        if speak is not None:
            started = time.perf_counter()
            samples = np.asarray(speak(text, voice))
            elapsed = time.perf_counter() - started
            if (samples.ndim != 1 or not np.issubdtype(samples.dtype, np.floating)
                    or not len(samples) or not np.isfinite(samples).all() or not np.any(samples)):
                raise ValueError(f"Invalid or silent mono float waveform on {row['id']}")
            speed.append(elapsed / (len(samples) / sample_rate))
            factor = gcd(16000, sample_rate)
            audio = resample_poly(samples.astype(np.float32, copy=False), 16000 // factor, sample_rate // factor)
        else:
            audio = reference
        ctranslate2.set_random_seed(73)
        words = tokens(text)
        counts[row["scene"] if released else row["id"]] = [len(words), Levenshtein.distance(words, recognize(audio))]
        if speak is not None and has_reference:
            actual, contour = measure(audio)
            target, recorded = measure(reference)
            timing.append(abs(actual["active_span_s"] - target["active_span_s"]))
            if contour is not None and recorded is not None:
                pitch.append(float(np.mean(abs(contour - recorded))))
            spectral.append(float(np.mean(abs(spectral_profile(audio) - spectral_profile(reference)))))
    if checkpoint and fingerprint(checkpoint) != digest:
        raise ValueError("Checkpoint changed during evaluation. Evaluate a stable snapshot.")
    report = dict(checkpoint_sha256=digest, split=split, distinct_texts=len({r["scene"] for r in rows}),
                  readings=len(counts), words=sum(n for n, _ in counts.values()),
                  word_edits=sum(e for _, e in counts.values()), per_reading=counts,
                  recognizer="base.en, beam 1, seed 73; 16 kHz ASR input",
                  manifest_sha256=fingerprint(HERE / "retrain-dialogue-check.tsv" if split == "dialogue"
                                              else source / "manifest.json"))
    if has_reference:
        report["reference_wavs_sha256"] = source_hashes.hexdigest()
    if speak is not None:
        report.update(inference_parameters=parameters, sample_rate_hz=sample_rate,
                      torch_cpu_threads=torch.get_num_threads(), median_warm_rtf=float(np.median(speed)),
                      p90_warm_rtf=float(np.percentile(speed, 90)))
    if spectral:
        report.update(median_duration_error_s=float(np.median(timing)), pitch_measurable=len(pitch),
                      median_contour_error_semitones=float(np.median(pitch)) if pitch else None,
                      median_relative_octave_band_error_db=float(np.median(spectral)))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--checkpoint", type=Path, help="Evaluate a stable six-style inference checkpoint.")
    source.add_argument("--released", action="store_true")
    source.add_argument("--teacher", action="store_true", help="Transcribe the reference recordings.")
    split_group = parser.add_mutually_exclusive_group()
    split_group.add_argument("--training-probe", action="store_true")
    split_group.add_argument("--split", choices=("dev", "test", "dialogue", "pilot-test"), default="dev")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.checkpoint and not args.output:
        parser.error("--checkpoint requires --output to keep evaluations from overwriting one another")
    if args.released and args.training_probe:
        parser.error("--training-probe requires the Darian voice")
    torch.set_num_threads(2)
    path = ASSETS / "upstream.pt" if args.released else (args.checkpoint or RUN / "fit/inference.pt")
    result = evaluate(None if args.teacher else path, args.released, args.training_probe, args.split)
    name = "teacher" if args.teacher else ("released" if args.released else "darian")
    suffix = "training-probe" if args.training_probe else args.split
    save_json(args.output or RUN / f"{name}-{suffix}.json", result)
    print({k: v for k, v in result.items() if k != "per_reading"}, flush=True)
