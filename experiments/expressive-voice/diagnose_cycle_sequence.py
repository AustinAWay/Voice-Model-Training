"""Separate the cycle representation's reconstruction ceiling from text prediction."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from tiny_voca.data import VOWEL_IDS

from check_private_darian import scoring
from darian_cycle_sequence import CycleModel, context, epochs, reconstruct
from darian_listening_gate import describe, distances, vowel_frames
from darian_voice import Voice


@torch.inference_mode()
def run(base, out):
    corpus = base / "student/darian-tiny-voca-wide"
    model = Voice(base / "student/darian-pulse-repair/bundle").model
    net = CycleModel(model.config.channels).eval()
    net.load_state_dict(torch.load(out / "sequence.pt", weights_only=True)["model"])
    scale, limit, _ = scoring(out)
    rows = []
    for line in (corpus / "annotations/validation.jsonl").read_text().splitlines():
        row = json.loads(line)
        t, s, d = [torch.tensor(row[k]) for k in ("tokens", "stress", "durations")]
        style = torch.tensor([model.config.speakers.index(row["speaker"])])
        args = []

        def capture(module, inputs):
            args.extend(inputs[:2])

        with (
            patch.object(model, "predict_durations", return_value=d[None]),
            model.vocoder.register_forward_pre_hook(capture),
        ):
            raw = model.synthesize(t[None], s[None], torch.tensor([len(t)]), style)[0][
                0
            ]
        h, hz = (x[0] for x in args)
        data = torch.load(corpus / "features" / row["path"], weights_only=True)
        ref = data["wave"].numpy()
        pros = data["prosody"].numpy()
        voiced = pros[:, 1] > 0.5
        f = np.interp(
            np.arange(len(voiced)),
            np.flatnonzero(voiced),
            200 * np.exp(pros[voiced, 0]),
        )
        results = {
            k: raw.numpy().copy()
            for k in (
                "native",
                "recorded-timing-and-level",
                "previous-recorded-cycle",
                "encoded-recorded-cycle",
            )
        }
        ends = np.cumsum(row["durations"]) * 256
        coverage = np.zeros(len(ref), dtype=bool)
        for token, start, stop in zip(t.tolist(), np.r_[0, ends[:-1]], ends):
            if (
                token not in VOWEL_IDS
                or stop - start < 768
                or voiced[start // 256 : stop // 256].mean() < 0.7
            ):
                continue
            src = epochs(raw.numpy(), hz.numpy(), start, stop)
            target = epochs(ref, f, start, stop)
            if src is None or target is None:
                continue
            marks, l, r, sign, g, level = target
            indices = abs(src[0][None] - marks[:, None]).argmin(1)
            ctx, prior = context(
                h,
                src[4][indices],
                torch.from_numpy(f).float(),
                marks,
                l,
                r,
                start,
                stop,
                net,
            )
            target_code = net.encode(torch.tensor(g))
            state = torch.zeros(1, 144)
            pred = []
            for i, x in enumerate(ctx):
                prev = target_code[i - 1] if i else prior[0]
                mean, _, state = net.step(x[None], prev[None], state)
                pred.append(mean[0])
            gen = torch.Generator().manual_seed(617)
            free = net.sequence(
                ctx, prior[0], torch.randn(len(ctx), net.rank, generator=gen), 0.35
            )
            for key, code in [
                ("recorded-timing-and-level", free),
                ("previous-recorded-cycle", torch.stack(pred)),
                ("encoded-recorded-cycle", target_code),
            ]:
                results[key][start:stop] = reconstruct(
                    raw.numpy(),
                    marks,
                    l,
                    r,
                    net.decode(code).numpy(),
                    level,
                    sign,
                    start,
                    stop,
                )
            coverage[start:stop] = True
        rep = describe(ref)
        active = vowel_frames(row, len(rep["shape"]))
        # All four arms evaluated on the same usable vowel interiors.
        valid = active[coverage[np.minimum(active * 240, len(ref) - 1)]]
        if not len(valid):
            raise ValueError("No comparable vowel interiors")
        values = {
            k: float((distances(rep, describe(y), valid, True) / scale).mean())
            for k, y in results.items()
        }
        rows.append(
            dict(id=row["id"], coverage=len(valid) / len(active), values=values)
        )
    report = dict(
        mean_coverage=np.mean([r["coverage"] for r in rows]),
        means={k: np.mean([r["values"][k] for r in rows]) for k in results},
        pass_counts={
            k: int(sum(r["values"][k] <= limit for r in rows)) for k in results
        },
        rows=rows,
    )
    (out / "cycle-oracles.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["mean_coverage"], report["means"], report["pass_counts"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    run(a.base, a.out)
