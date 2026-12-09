"""Challenge proposed listening metrics against archived, explicitly rated controls."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch

from compare_darian_renderers import score
from darian_listening_gate import describe, distances, match, vowel_frames

NAME = "six-73ad788e6a2ee721"
KEY = "six-ae063e3856d30b6e"


def controls():
    # For unscoped group feedback use only the first prompted delivery. Explicit
    # two-line feedback is kept as two observations and grouped by sentence.
    rows = []

    def add(group, src, names, ratings):
        for name, rating in zip(names.split(), ratings.split(), strict=True):
            rows.append((group, src, name + ".wav", rating))

    a = NAME + "-curious"
    b = KEY + "-excited"
    add(
        "isolation",
        a,
        "01-curious-B 01-curious-C 01-curious-D 01-curious-E 01-curious-F",
        "pass fail fail fail fail",
    )
    add("causal-investigation/listen", a, "clip-9 clip-10 clip-11", "pass pass pass")
    add("text-bridge-controls", a, "clip-14 clip-15 clip-17", "fail fail fail")
    add("line1-input-control", b, "Native T", "pass fail")
    add("native-acoustics-20261209", b, "input-repaired", "pass")
    add("decoder-cause-20261208", b, "1-P 1-Q", "pass fail")
    add("phase-expanded-20261209", b, "1-W 1-L", "fail fail")
    for i, src in [(1, b), (2, NAME + "-angry")]:
        add("darian-vowel-test", src, f"{i}-C {i}-A {i}-B", "pass fail fail")
    # Latest complaint concerns the sandbox voice; paired examples are probes of
    # that rejected model, not additional independent listener votes.
    add("darian-vowel-resynthesis", b, "1-new", "rejected-model")
    add("darian-vowel-resynthesis", NAME + "-angry", "2-new", "rejected-model")
    add(
        "root-cause",
        a,
        "01-curious-1 01-curious-3 01-curious-5 01-curious-4 01-curious-6 01-curious-2",
        "rank1 rank2 rank3 rank4 rank4 rank5",
    )
    return rows


def main(base, work, out):
    out.mkdir(exist_ok=True)
    corpus = base / "student/darian-tiny-voca-wide"
    annotations = {
        r["id"]: r
        for s in ("validation", "test")
        for l in (corpus / "annotations" / f"{s}.jsonl").read_text().splitlines()
        if (r := json.loads(l))
    }
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    mos = ort.InferenceSession(
        str(work / "utmos22.onnx"), opts, providers=["CPUExecutionProvider"]
    )
    from fit_darian_texture_probe import load_probe

    probe = load_probe(out / "probe.pt") if (out / "probe.pt").exists() else None
    examples = []
    cache = {}
    for group, src, name, label in controls():
        row = annotations[src]
        if src not in cache:
            ref = describe(
                torch.load(corpus / "features" / row["path"], weights_only=True)[
                    "wave"
                ].numpy()
            )
            cache[src] = ref, vowel_frames(row, len(ref["shape"]))
        path = base / "vocos-audition-20261207" / group / name
        y, sr = sf.read(path, dtype="float32")
        assert sr == 24000
        ref, active = cache[src]
        rep = describe(y)
        err = distances(ref, rep, active, True)
        examples.append(
            dict(
                group=group,
                clip=name,
                src=src,
                text=row["text_hash"],
                label=label,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                err=err.tolist(),
                mos=score(mos, torch.tensor(y)),
            )
        )
        if probe:
            examples[-1]["probe"] = probe(rep, match(ref, rep, True)[active])
    if probe:
        (out / "probe-anchors.json").write_text(json.dumps(examples, indent=2))
    (out / "anchors.json").write_text(json.dumps(examples, indent=2) + "\n")
    # Cross-script evaluation: the normalization and threshold may only see the
    # other sentence's human-rated examples. Ambiguous ratings are rank-only.
    folds = []
    for src in sorted({r["text"] for r in examples}):
        train = [
            r for r in examples if r["text"] != src and r["label"] in ("pass", "fail")
        ]
        test = [r for r in examples if r["text"] == src]
        scale = np.median([r["err"] for r in train if r["label"] == "fail"], 0).clip(
            0.01
        )

        def value(row):
            return float(np.mean(np.array(row["err"]) / scale))

        threshold = max(value(r) for r in train if r["label"] == "pass")
        print("held-out", src[:7], "limit", round(threshold, 2))
        for r in test:
            folds.append(
                dict(
                    text=src,
                    clip=r["clip"],
                    group=r["group"],
                    label=r["label"],
                    score=value(r),
                    cutoff=threshold,
                    accepted=value(r) <= threshold,
                )
            )
    (out / "calibration.json").write_text(json.dumps(folds, indent=2))
    return examples


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("base", "work", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    main(a.base, a.work, a.out)
