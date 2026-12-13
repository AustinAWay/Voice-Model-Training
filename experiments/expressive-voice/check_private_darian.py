"""Private screening: duration-matched isolation and independent free-text repeats."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch

from darian_glottal_dictionary import PulseTrial
from darian_listening_gate import FFT, describe, distances, frames, vowel_frames
from darian_promotion import (
    DISTANCE_LIMIT,
    RULE,
    SCALES,
    digest,
    qualifies,
    runtime_digest,
)
from darian_voice import Voice
from fit_darian_texture_probe import load_probe


def scoring(out):
    labels = json.loads((out / "probe-anchors.json").read_text())
    pos = [r for r in labels if r["label"] == "pass"]
    neg = [r for r in labels if r["label"] == "fail"]
    scale = np.median([r["err"] for r in neg], 0)
    threshold = max((r["err"] / scale).mean() for r in pos)
    return scale, threshold, min(r["probe"] for r in pos)


def candidates(base, work, out):
    native = base / "student/darian-pulse-repair/bundle"
    live = Voice(base / "student/darian-vowel-resynthesis/bundle")
    yield "rejected-live", live
    # Two new fitted pulse sources. Neither candidate is registered in the server.
    for name in ("mixture", "modal"):
        v = Voice(base / "student/darian-vowel-resynthesis/bundle")
        renderer = v.model.renderer
        trial = PulseTrial(out / "pulses.pt", name)
        renderer._original = renderer.render
        from functools import partial

        renderer.render = partial(trial.apply, renderer)
        yield "pulse-" + name, v
    # Cross-check whether the earlier Darian performer is a stronger starting
    # point with our current pronunciation model, on the exact same evaluation.
    v = Voice(native)
    checkpoint = torch.load(
        work / "speaker-release/Darian/darian.pt", weights_only=True
    )
    v.model.load_state_dict(checkpoint["model"], strict=True)
    yield "speaker-conditioned", v
    from darian_vowel_resynthesis import ResynthesisPerformer

    class SoftVoicing(ResynthesisPerformer):
        @staticmethod
        def hard_prosody(pred):
            return torch.stack(
                (
                    pred[..., 0].clamp(-2, 1.5),
                    pred[..., 1].sigmoid(),
                    pred[..., 2].clamp(-4.5, 3),
                ),
                dim=-1,
            )

        def synthesize(self, *args, **kwargs):
            kwargs["voiced_vowels"] = False
            return super().synthesize(*args, **kwargs)

    v = Voice(base / "student/darian-vowel-resynthesis/bundle")
    v.model.__class__ = SoftVoicing
    yield "soft-voicing", v
    path = out / "magnitude.pt"
    if path.exists():
        from functools import partial

        from darian_harmonic_magnitude import HarmonicMagnitude

        for iterations in (0, 4):
            v = Voice(native)
            performer = ResynthesisPerformer(v.model.config)
            performer.load_state_dict(v.model.state_dict())
            renderer = HarmonicMagnitude(v.model.config.channels)
            renderer.load_state_dict(torch.load(path, weights_only=True)["net"])
            performer.renderer = renderer
            renderer.render = partial(renderer.render, iterations=iterations)
            v.model = performer.eval()
            yield "harmonic-magnitude-" + str(iterations), v
    for tag, temps in [("sequence", (0.35, 0.85)), ("sequence-rollout", (0.0, 0.35))]:
        path = out / (tag + ".pt")
        if not path.exists():
            continue
        from functools import partial

        from darian_cycle_sequence import CycleModel, render_cycles

        for temp in temps:
            v = Voice(native)
            performer = ResynthesisPerformer(v.model.config)
            performer.load_state_dict(v.model.state_dict())
            net = CycleModel(v.model.config.channels)
            net.load_state_dict(torch.load(path, weights_only=True)["model"])
            performer.renderer = net
            net.render = partial(render_cycles, net, temperature=temp)
            v.model = performer.eval()
            yield "cycle-" + tag + "-" + str(temp), v

    if (out / "trajectories.pt").exists():
        from darian_pulse_trajectories import Trajectories

        v = Voice(native)
        performer = ResynthesisPerformer(v.model.config)
        performer.load_state_dict(v.model.state_dict())
        performer.renderer = Trajectories(
            torch.load(out / "trajectories.pt", weights_only=True)
        )
        v.model = performer.eval()
        yield "whole-vowel-trajectories", v


def vocal_region(w, rep):
    f = frames(w, FFT)
    rms = np.sqrt(np.mean(f * f, 1))
    return np.flatnonzero(
        (rep["texture"][:, 0] > 0.72) & (rms > np.quantile(rms, 0.40))
    )


def intelligibility(base, work, out, voice, panel):
    """Full sentences through the production text path. Delete scratch audio after ASR."""
    import subprocess
    import sys
    import tempfile

    baseline = Voice(base / "student/darian-vowel-resynthesis/bundle")
    totals = []
    for model in (baseline, voice):
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            dest = Path(tmp)
            for row in panel:
                wave = model.say(row["text"], row["cue"], "direct")
                sf.write(
                    dest / (row["id"] + ".wav"), wave.numpy(), 24000, subtype="FLOAT"
                )
            (dest / "list.json").write_text(json.dumps(panel))
            subprocess.run(
                [
                    "uv",
                    "run",
                    "--offline",
                    "--no-project",
                    "--python",
                    sys.executable,
                    "--with",
                    "faster-whisper",
                    "--with",
                    "scipy",
                    "python",
                    str(work / "mac-direct-coverage/words.py"),
                    str(dest),
                ],
                check=True,
            )
            rows = json.loads((dest / "asr.json").read_text())
            if set(rows) != {r["id"] for r in panel}:
                raise ValueError("Incomplete transcription")
            totals.append(
                [sum(r[k] for r in rows.values()) for k in ("edits", "words")]
            )
    if totals[0][1] != totals[1][1] or totals[1][1] <= 0:
        raise ValueError("Reference word counts do not match.")
    return dict(
        baseline_edits=totals[0][0], candidate_edits=totals[1][0], words=totals[1][1]
    )


def multirate_voice(base, weights):
    from darian_multirate import load_export

    voice = Voice(base / "student/darian-pulse-repair/bundle")
    model = load_export(torch.load(weights, map_location="cpu", weights_only=True))
    if not voice.direct or model.config.speakers != voice.model.config.speakers:
        raise ValueError("Expected the direct Darian bundle and matching style IDs.")
    voice.model = model
    voice.parameters = sum(p.numel() for net in (model, voice.pronunciation) for p in net.parameters())
    return voice


def evaluate(base, work, out, arms=None, weights=None, confirmation=False, multirate=False):
    corpus = base / "student/darian-tiny-voca-wide"
    annotations = [
        json.loads(l)
        for l in (
            corpus
            / "annotations"
            / ("test.jsonl" if confirmation else "validation.jsonl")
        )
        .read_text()
        .splitlines()
    ]
    scale, limit, floor = scoring(out)
    probe = load_probe(out / "probe.pt")
    path = work / "repeated-readings"
    manifest = path / "panel.json"
    if (
        digest(manifest)
        != "656e8a13e8b514b66bd49d4e7dace729345de8abaa4830df96cdb450dc36b5c3"
    ):
        raise ValueError("The independent-reading benchmark has changed.")
    panel = json.loads(manifest.read_text())
    if len({r["text"].strip().casefold() for r in panel}) != 48:
        raise ValueError("Expected 48 distinct independent texts.")
    # Deterministic screening panel; the other 36 scripts are reserved.
    panel = [r for i, r in enumerate(panel) if (i % 4 != 0) == confirmation]
    train = {
        json.loads(l)["text"].casefold()
        for l in (corpus / "annotations/train.jsonl").read_text().splitlines()
    }
    if any(row["text"].casefold() in train for row in panel):
        raise ValueError("Independent texts overlap training.")
    repeat = []
    positive = []
    for row in panel:

        def read(i):
            x, sr = sf.read(path / "audio" / (row["id"] + f"-{i}.wav"), dtype="float32")
            if sr != 24000:
                raise ValueError("Reference sample rate differs from calibration.")
            return x

        first = read(1)
        ref = describe(first)
        active = vocal_region(first, ref)
        genuine = []
        natural = []
        for i in (2, 3):
            y = read(i)
            rep = describe(y)
            genuine.append(float((distances(ref, rep, active, False) / scale).mean()))
            natural.append(probe(rep, vocal_region(y, rep)))
        # Compare the synthesized reading and the third target reading to the
        # identical denominator: take two versus take one, for this script.
        positive.append([genuine[1] / genuine[0], natural[1]])
        repeat.append((row, ref, active, genuine[0], natural[1]))
    positive = np.asarray(positive)
    positive_report = dict(
        rows=positive.tolist(),
        within_10pct=int((positive[:, 0] <= 1.10).sum()),
        median_ratio=float(np.median(positive[:, 0])),
        free_ids=[r["id"] for r in panel],
    )
    (
        out
        / (
            "independent-confirmation.json"
            if confirmation
            else "independent-positive.json"
        )
    ).write_text(json.dumps(positive_report, indent=2))
    stats = {}
    if multirate:
        selected = [("candidate", multirate_voice(base, weights))]
    elif weights is None:
        selected = candidates(base, work, out)
    else:
        selected = [("candidate", Voice(base / "student/darian-pulse-repair/bundle",
                                        renderer_weights=weights))]
    for name, voice in selected:
        if arms and name not in arms:
            continue
        model = voice.model
        aligned = []
        with torch.inference_mode():
            for row in annotations:
                data = torch.load(corpus / "features" / row["path"], weights_only=True)
                ref = describe(data["wave"].numpy())
                active = vowel_frames(row, len(ref["shape"]))
                t, s, d = (
                    torch.tensor(row[k]) for k in ("tokens", "stress", "durations")
                )
                sp = torch.tensor([model.config.speakers.index(row["speaker"])])
                with patch.object(model, "predict_durations", return_value=d[None]):
                    y = model.synthesize(t[None], s[None], torch.tensor([len(t)]), sp)[
                        0
                    ][0].numpy()
                rep = describe(y)
                aligned.append(
                    [
                        float((distances(ref, rep, active, True) / scale).mean()),
                        probe(rep, active),
                    ]
                )
            free = []
            for row, ref, active, genuine, natural in repeat:
                y = voice.say(row["text"], row["cue"], "direct").numpy()
                rep = describe(y)
                value = float((distances(ref, rep, active, False) / scale).mean())
                free.append([value, genuine, probe(rep, vocal_region(y, rep)), natural])
        a, f = np.array(aligned), np.array(free)
        ok = np.mean(a[:, 0] <= limit)
        ratio = f[:, 0] / f[:, 1]
        report = dict(
            readings=len(a),
            free_texts=len(f),
            paired_mean=float(a[:, 0].mean()),
            matched_pass_fraction=float(ok),
            free_to_independent_ratio=float(np.median(ratio)),
            free_within_10pct=int((ratio <= 1.10).sum()),
            free_probe=float(f[:, 2].mean()),
            genuine_probe=float(f[:, 3].mean()),
            matched=aligned,
            free=free,
            free_ids=[r["id"] for r in panel],
            eligible=qualifies(a, f, limit),
        )
        if report["eligible"]:
            words = intelligibility(base, work, out, voice, panel)
            report["intelligibility"] = words
            report["eligible"] = words["candidate_edits"] <= words["baseline_edits"]
        stats[name] = report
        print(
            name,
            {
                k: v
                for k, v in report.items()
                if k not in ("matched", "free", "free_ids")
            },
            flush=True,
        )
        filename = (
            "private-screen.json"
            if weights is None
            else (
                digest(weights)[:12]
                + ("-confirm.json" if confirmation else "-screen.json")
            )
        )
        (out / filename).write_text(
            json.dumps(
                dict(matched_limit=limit, probe_floor=floor, arms=stats), indent=2
            )
            + "\n"
        )
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("base", "work", "out"):
        p.add_argument(k, type=Path)
    choice = p.add_mutually_exclusive_group()
    choice.add_argument("--multirate", type=Path, help="Screen a complete multirate checkpoint privately.")
    choice.add_argument(
        "--weights",
        type=Path,
        help="Privately evaluate a new vowel renderer for release.",
    )
    a = p.parse_args()
    if a.weights is None and a.multirate is None:
        evaluate(a.base, a.work, a.out)
    else:
        import sys

        scale, limit, floor = scoring(a.out)
        if (
            not np.allclose(scale, SCALES, rtol=0, atol=1e-7)
            or abs(limit - DISTANCE_LIMIT) > 1e-7
        ):
            raise ValueError("Calibration has changed. Revalidate the listening rule.")
        weights = a.weights or a.multirate
        original = digest(weights)
        record = dict(
            rule=RULE,
            weights=original,
            base=digest(a.base / "student/darian-pulse-repair/bundle/voice.pt"),
            runtime=runtime_digest(a.base / "student/darian-pulse-repair/bundle"),
        )
        for label, confirm in [("development", False), ("confirmation", True)]:
            candidate = evaluate(
                a.base, a.work, a.out, weights=weights, confirmation=confirm,
                multirate=a.multirate is not None,
            )["candidate"]
            record[label] = candidate
            if not candidate["eligible"]:
                sys.exit(1)
        if digest(weights) != original:
            raise ValueError("Candidate changed during evaluation")
        # A whole voice must never receive a vowel-overlay publication receipt.
        if a.multirate is not None:
            print("Both panels passed. Private evaluation only.", original)
            sys.exit(0)
        path = a.weights.with_suffix(".listening.json")
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, indent=2) + "\n")
        tmp.replace(path)
