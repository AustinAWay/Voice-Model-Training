"""Train a recording-versus-render vowel detector without fitting listener labels."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from darian_listening_gate import describe, vowel_frames
from darian_voice import Voice


def features(rep):
    x = np.c_[rep["shape"], rep["flat"], rep["phase"], rep["texture"]].astype("float32")
    padded = np.pad(x, ((2, 2), (0, 0)), mode="edge")
    return np.c_[
        x, abs(padded[4:] - padded[:-4]), abs(padded[4:] + padded[:-4] - 2 * x)
    ]


class Probe(nn.Sequential):
    def __init__(self, width):
        super().__init__(
            nn.Linear(width, 80),
            nn.LayerNorm(80),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(80, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )


def fit(base, out):
    corpus = base / "student/darian-tiny-voca-wide"
    voice = Voice(base / "student/darian-pulse-repair/bundle")
    model = voice.model
    rng = np.random.default_rng(321)
    torch.manual_seed(321)
    samples = []
    rows = [
        json.loads(l)
        for l in (corpus / "annotations/train.jsonl").read_text().splitlines()
    ]
    # Reserve entire recordings, including all their frames, for validation.
    distinct = list(dict.fromkeys(r["text_hash"] for r in rows))
    rng.shuffle(distinct)
    ids = set(distinct[:200])
    selected = [r for r in rows if r["text_hash"] in ids]
    for r in selected:
        t, s, d = (torch.tensor(r[k]) for k in ("tokens", "stress", "durations"))
        sp = torch.tensor([model.config.speakers.index(r["speaker"])])
        with (
            torch.inference_mode(),
            patch.object(model, "predict_durations", return_value=d[None]),
        ):
            synth = model.synthesize(t[None], s[None], torch.tensor([len(t)]), sp)[0][0]
        ref = torch.load(corpus / "features" / r["path"], weights_only=True)["wave"]
        pair = [features(describe(w.numpy())) for w in (synth, ref)]
        ix = vowel_frames(r, len(pair[0]))
        ix = rng.choice(ix, min(70, len(ix)), replace=False)
        samples.append((r["text_hash"], np.stack([x[ix] for x in pair], 1)))
    keep = set(distinct[:160])
    train, dev = (
        torch.tensor(np.concatenate([x for h, x in samples if (h in keep) == flag]))
        for flag in (True, False)
    )
    mean = train.mean((0, 1))
    sd = train.flatten(0, 1).std(0).clamp_min(0.03)
    train = (train - mean) / sd
    dev = (dev - mean) / sd
    net = Probe(len(mean))
    opt = torch.optim.AdamW(net.parameters(), lr=0.0008)
    y = torch.tensor([0.0, 1.0])[None, :, None]
    best = 10.0
    curve = []
    for step in range(1001):
        if step % 100 == 0:
            net.eval()
            with torch.no_grad():
                logits = net(dev)
                loss = nn.functional.binary_cross_entropy_with_logits(
                    logits, y.expand_as(logits)
                ).item()
                acc = (logits.gt(0) == y.bool()).float().mean().item()
            curve.append([step, loss, acc])
            if loss < best:
                best = loss
                torch.save(
                    dict(state=net.state_dict(), mean=mean, sd=sd, step=step),
                    out / "probe.pt",
                )
            net.train()
        if step == 1000:
            break
        b = train[torch.randint(len(train), (256,))]
        logits = net(b)
        loss = nn.functional.binary_cross_entropy_with_logits(
            logits, y.expand_as(logits)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    (out / "probe-fit.json").write_text(
        json.dumps(
            dict(curve=curve, fit_scripts=160, dev_scripts=40, readings=len(selected))
        )
    )
    print(curve[-1])


def load_probe(path):
    state = torch.load(path, weights_only=True)
    net = Probe(len(state["mean"])).eval()
    net.load_state_dict(state["state"])

    @torch.no_grad()
    def evaluate(rep, active):
        x = torch.tensor(features(rep)[active])
        return float(
            net(((x - state["mean"]) / state["sd"]).clamp(-8, 8)).sigmoid().mean()
        )

    return evaluate


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    fit(a.base, a.out)
