"""Fit a text-conditioned magnitude renderer with pitch-warped recording targets."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

from darian_harmonic_magnitude import HarmonicMagnitude
from darian_voice import Voice


@torch.no_grad()
def prepare(corpus, model, net, rows):
    bank = []
    for row in rows:
        t, s, d = [torch.tensor(row[k]) for k in ("tokens", "stress", "durations")]
        sp = torch.tensor([model.config.speakers.index(row["speaker"])])
        args = []

        def capture(module, inputs):
            args.extend(inputs[:2])

        with (
            patch.object(model, "predict_durations", return_value=d[None]),
            model.vocoder.register_forward_pre_hook(capture),
        ):
            wave = model.synthesize(t[None], s[None], torch.tensor([len(t)]), sp)[0][0]
        h, hz = (x[0] for x in args)
        ref = torch.load(corpus / "features" / row["path"], weights_only=True)
        f = (200 * ref["prosody"][:, 0].exp()).clamp(50, 580)
        e, b, _ = net.analyze(wave, hz)
        ee, bb, _ = net.analyze(ref["wave"], f)
        active = model.vowel_tokens[t.repeat_interleave(d)]
        valid = ref["prosody"][:, 1] * (f < 570)
        bank.append(
            torch.cat(
                (
                    h,
                    hz[:, None],
                    e,
                    b.flatten(1),
                    ee,
                    bb.flatten(1),
                    f[:, None],
                    valid[:, None],
                ),
                1,
            )[active].half()
        )
    return torch.cat(bank)


def fit(base, out, steps):
    torch.manual_seed(1948)
    corpus = base / "student/darian-tiny-voca-wide"
    voice = Voice(base / "student/darian-pulse-repair/bundle")
    c = voice.model.config.channels
    net = HarmonicMagnitude(c)

    def rows(s):
        return [
            json.loads(x)
            for x in (corpus / "annotations" / f"{s}.jsonl").read_text().splitlines()
        ]

    train, dev = rows("train"), rows("validation")
    assert {r["text_hash"] for r in train}.isdisjoint(
        r["text_hash"] for r in dev + rows("test")
    )
    train = prepare(corpus, voice.model, net, train)
    dev = prepare(corpus, voice.model, net, dev)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.0008)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, steps, eta_min=0.00008
    )

    def objective(batch):
        h, hz, e, b, ee, bb, f, valid = batch.float().split(
            (c, 1, 80, 576, 80, 576, 1, 1), 1
        )
        est, detail = net.predict(h, hz[:, 0], e, b.reshape(-1, 48, 12))
        # The fine-structure target is measured at the recording's OWN f0.
        # Unvoiced frames still teach the broad envelope. Harmonics outside
        # either waveform's passband have no well-defined training target.
        mask = ((net.grid * f < 11800) & (net.grid * hz < 11800)) * valid
        err = F.smooth_l1_loss(detail.flatten(1), bb, reduction="none", beta=0.35)
        shape = est - ee
        return (
            (shape - shape.mean(1, keepdim=True)).abs().mean()
            + 0.25 * shape.mean(1).abs().mean()
            + (err * mask).sum() / mask.sum().clamp_min(1)
        )

    best = float("inf")
    curve = []
    for i in range(steps + 1):
        if i % 150 == 0 or i == steps:
            with torch.no_grad():
                val = sum(float(objective(b)) * len(b) for b in dev.split(256)) / len(
                    dev
                )
            curve.append([i, val])
            if val < best:
                best = val
                torch.save(
                    dict(net=net.state_dict(), step=i, channels=c), out / "magnitude.pt"
                )
        if i < steps:
            optimizer.zero_grad()
            loss = objective(train[torch.randint(len(train), (96,))])
            loss.backward()
            optimizer.step()
            schedule.step()
    (out / "magnitude-fit.json").write_text(
        json.dumps(
            dict(
                frames=len(train),
                curve=curve,
                total_parameters=voice.parameters
                + sum(v.numel() for v in net.parameters()),
            ),
            indent=2,
        )
    )
    print(curve[0], min(curve, key=lambda x: x[1]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--steps", type=int, default=1800)
    a = p.parse_args()
    fit(a.base, a.out, a.steps)
