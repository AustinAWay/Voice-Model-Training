"""Train and compare private Darian decoders on the Mac, with no network calls."""

import argparse
import fcntl
import json
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from tiny_voca.data import AnnotatedDataset
from tiny_voca.losses import SpectralLoss

from darian_cycle_loss import cycle_loss
from darian_multirate import load_export
from darian_project import Comparison, project_models
from fit_darian_windows import fit, parse_args
from pilot import fingerprint
from multirate_sandbox import Session, project_server

HERE = Path(__file__).resolve().parent


@torch.inference_mode()
def measure(model, dataset):
    """Isolate pulse and spectral errors using matched durations and oscillator pitch."""
    c = model.config
    spectral = SpectralLoss(c.sample_rate)
    rows = []
    for item in dataset:
        tokens, stress, durations = [item[key][None] for key in ("tokens", "stress", "durations")]
        lengths = torch.tensor([tokens.shape[1]])
        speakers = torch.tensor([item["speaker"]])
        prosody = item["prosody"][None]
        hz = model.frequency(prosody[..., 0])
        trusted = item["pitch_trusted"][None] * prosody[..., 1]
        target = item["wave"][None]
        with (
            patch.object(model, "predict_durations", return_value=durations),
            patch.object(model, "frequency", return_value=hz),
        ):
            wave, samples, _ = model.synthesize(tokens, stress, lengths, speakers, seed=73)
        if wave.shape != target.shape or not torch.isfinite(wave).all():
            raise ValueError("Invalid development render.")
        _, mel = spectral(wave, target, samples)
        phase, motion = cycle_loss(wave, target, hz, trusted, samples // c.hop, c, measure_motion=True)
        rows.append([float(mel), float(phase), float(motion)])
    result = np.array(rows)
    if not len(rows) or not np.isfinite(result).all():
        raise ValueError("Missing or non-finite development metrics.")
    return result


def report(comparison, dataset, output, candidate):
    record = {
        "scope": "Development only. Recorded durations and F0. No naturalness or ASR verdict.",
        "candidate_sha256": fingerprint(candidate),
        "parameters": comparison.counts,
        "readings": len(dataset),
    }
    scores = {k: measure(m, dataset) for k, m in comparison.models.items()}
    for i, key in enumerate(("log_mel_error", "phase_error", "cycle_motion_error")):
        record[key] = {k: float(x[:, i].mean()) for k, x in scores.items()}
        record[key]["compact_wins"] = int((scores["compact"][:, i] < scores["original"][:, i]).sum())
    times = {}
    prompts = (HERE / "multirate-readings.txt").read_text().splitlines()
    for mode in comparison.models:
        comparison.say(prompts[0], "curious", mode)
        samples = 0
        start = time.monotonic()
        for n, text in enumerate(prompts):
            wave = comparison.say(text, comparison.styles[n % len(comparison.styles)], mode)
            samples += wave.numel()
        times[mode] = (time.monotonic() - start) * 24000 / samples
    record["free_text_seconds_per_audio_second"] = times
    path = output / (candidate.stem + "-development.json")
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print(path, json.dumps(record, indent=2))


def run(student, steps, port):
    bundle = student / "darian-pulse-repair/bundle"
    corpus = student / "darian-tiny-voca-wide"
    source = bundle / "voice.pt"
    original, phones = project_models(source.read_bytes(), bundle / "dictionary/lexicon.tsv")
    expected = json.loads((HERE / "wide-corpus-result.json").read_text())["splits"]
    for split in ("train", "validation"):
        if fingerprint(corpus / "annotations" / f"{split}.jsonl") != expected[split]["manifest_sha256"]:
            raise ValueError(f"Expected the project's verified wide {split} split.")
    output = student / "darian-project-motion-v1"
    args = parse_args(
        [
            "--multirate",
            "--decoder-only",
            "--device",
            "cpu",
            "--steps",
            str(steps),
            "--feedforward",
            str(original.config.feedforward),
            "--batch",
            "4",
            "--frames",
            "96",
            "--learning-rate",
            "0.00005",
            "--save-every",
            "150",
            "--parent",
            str(source),
            "--corpus",
            str(corpus),
            "--output",
            str(output),
        ]
    )
    output.mkdir(exist_ok=True)
    with (student / "compute.lock").open("a") as lock, (output / "fit.lock").open("a") as local:
        for handle in (lock, local):
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fit(args, project=(original, phones))
        checkpoint = output / f"voice-{steps:05d}.pt"
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        development = AnnotatedDataset(
            corpus / "annotations/validation.jsonl",
            original.config,
            acoustic_root=corpus / "features",
            voiced_vowels=True,
        )
        if state["annotation"] != development.annotation or state["step"] != steps:
            raise ValueError("Wrong training run.")
        candidate = load_export(state)
        comparison = Comparison(original, phones, candidate)
        report(comparison, development, output, checkpoint)
    with project_server(Session(comparison), "127.0.0.1", port) as server:
        print(f"Private comparison ready at http://127.0.0.1:{server.server_port}/")
        server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("student", type=Path)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--port", type=int, default=18796)
    args = parser.parse_args()
    torch.set_num_threads(2)
    run(args.student, args.steps, args.port)
