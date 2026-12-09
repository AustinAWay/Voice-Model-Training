"""Fit a shared waveform basis and distributions of successive voiced cycles."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from tiny_voca.data import VOWEL_IDS

from darian_cycle_sequence import CycleModel, epochs
from darian_voice import Voice


@torch.no_grad()
def extract(model, corpus, rows):
    seq = []
    for row in rows:
        t, s, d = [torch.tensor(row[k]) for k in ("tokens", "stress", "durations")]
        style = torch.tensor([model.config.speakers.index(row["speaker"])])
        args = []

        def capture(module, inputs):
            args.extend(inputs[:2])

        with (
            patch.object(model, "predict_durations", return_value=d[None]),
            model.vocoder.register_forward_pre_hook(capture),
        ):
            wav = model.synthesize(t[None], s[None], torch.tensor([len(t)]), style)[0][
                0
            ].numpy()
        h, hz = (x[0] for x in args)
        data = torch.load(corpus / "features" / row["path"], weights_only=True)
        ref = data["wave"].numpy()
        pros = data["prosody"].numpy()
        valid = pros[:, 1] > 0.5
        if not valid.any():
            continue
        f = np.interp(
            np.arange(len(valid)), np.where(valid)[0], 200 * np.exp(pros[valid, 0])
        )
        ends = np.cumsum(row["durations"]) * 256
        for phone, start, stop in zip(t.tolist(), np.r_[0, ends[:-1]], ends):
            if (
                phone not in VOWEL_IDS
                or stop - start < 768
                or valid[start // 256 : stop // 256].mean() < 0.7
            ):
                continue
            src = epochs(wav, hz.numpy(), start, stop)
            target = epochs(ref, f, start, stop)
            if src is None or target is None:
                continue
            marks, _, _, _, grains, _ = target
            # Conditioning always comes from the text model. During training
            # match its nearest native epoch by relative time, never by target audio.
            ix = abs(src[0][None] - marks[:, None]).argmin(1)
            prior = src[4][ix]
            pos = ((marks - start) / (stop - start)).astype("float32")
            frame = marks // 256
            aux = np.c_[
                pos,
                np.log(hz.numpy()[frame] / 200),
                np.log((src[1][ix] + src[2][ix]) / 240),
                np.full_like(pos, np.log((stop - start) / 2400)),
            ].astype("float32")
            seq.append(
                (
                    h[frame].half(),
                    torch.tensor(prior).half(),
                    torch.tensor(aux).half(),
                    torch.tensor(grains).half(),
                )
            )
    return seq


def fit(base, out, rollout=False):
    torch.manual_seed(118)
    corpus = base / "student/darian-tiny-voca-wide"
    voice = Voice(base / "student/darian-pulse-repair/bundle")

    def read(s):
        return [
            json.loads(l)
            for l in (corpus / "annotations" / f"{s}.jsonl").read_text().splitlines()
        ]

    rows = read("train")
    assert {r["text_hash"] for r in rows}.isdisjoint(
        r["text_hash"] for r in read("validation") + read("test")
    )
    train = extract(voice.model, corpus, rows)
    dev = extract(voice.model, corpus, read("validation"))
    net = CycleModel(voice.model.config.channels)
    pool = torch.cat([x[-1][::3] for x in train]).float()
    with torch.no_grad():
        net.mean.copy_(pool.mean(0))
        center = pool - net.mean
        val, vec = torch.linalg.eigh(center.T @ center / len(center))
        net.basis.copy_(vec[:, -net.rank :].T.flip(0))
        net.scale.copy_(val[-net.rank :].flip(0).clamp_min(0.01).sqrt())
    tag = "sequence-rollout" if rollout else "sequence"
    if rollout:
        net.load_state_dict(torch.load(out / "sequence.pt", weights_only=True)["model"])

    def pack(seqs):
        xx = []
        yy = []
        starts = []
        counts = []
        offset = 0
        for h, p, a, y in seqs:
            prior = net.encode(p.float())
            xx.append(torch.cat((h.float(), prior, a.float()), 1))
            yy.append(net.encode(y.float()))
            starts.append(offset)
            counts.append(len(h))
            offset += len(h)
        return torch.cat(xx), torch.cat(yy), torch.tensor(starts), torch.tensor(counts)

    train = pack(train)
    dev = pack(dev)

    def batch(data, indices, offsets):
        x, y, starts, counts = data
        length = counts[indices]
        pos = offsets[:, None] + torch.arange(10)[None, :]
        ii = starts[indices, None] + torch.minimum(pos, length[:, None] - 1)
        return x[ii], y[ii], pos < length[:, None]

    optimizer = torch.optim.AdamW(net.parameters(), lr=0.0003 if rollout else 0.001)
    steps = 1200 if rollout else 2100
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, steps, eta_min=0.00012
    )

    def loss(b, forced):
        x, y, valid = b
        state = x.new_zeros(len(x), 144)
        prev = x[:, 0, -44:-4]
        total = 0.0
        prev_target = None
        prev_wave = None
        for i in range(x.size(1)):
            mean, sd, state = net.step(x[:, i], prev, state)
            err = mean - y[:, i]
            cost = 0.5 * (err * (-sd).exp()).square() + sd + 0.15 * err.abs()
            cost = cost.mean(1)
            if rollout:
                # Match audible harmonic strengths on freely generated trajectories.
                # The target pulse provides supervision only. No ground-truth
                # waveform or previous target code enters the recurrent state.
                wave = net.decode(mean)
                target = net.decode(y[:, i])
                window = torch.hann_window(wave.shape[-1])

                def harmonic_shape(grains):
                    amp = torch.fft.rfft(grains * window).abs()[:, 2:82:2]
                    return (amp + 0.3).log()

                cost = (harmonic_shape(wave) - harmonic_shape(target)).abs().mean(1)
                if prev_wave is not None:
                    cost = cost + 0.25 * (
                        (wave - prev_wave) - (target - prev_target)
                    ).abs().mean(1)
                prev_wave, prev_target = wave, target
            total += (cost * valid[:, i]).sum()
            if forced:
                teacher = torch.rand(len(x), 1) < forced
                prev = torch.where(
                    teacher,
                    y[:, i],
                    mean.detach() + 0.45 * sd.exp().detach() * torch.randn_like(mean),
                )
            else:
                prev = mean
        return total / valid.sum()

    dev_ids = torch.arange(0, len(dev[2]), max(1, len(dev[2]) // 420))
    dev_batch = batch(dev, dev_ids, torch.zeros_like(dev_ids))
    best = float("inf")
    history = []
    for i in range(steps + 1):
        if i % 150 == 0:
            with torch.no_grad():
                val = float(loss(dev_batch, 0))
            history.append([i, val])
            if val < best:
                best = val
                torch.save(dict(model=net.state_dict(), step=i), out / (tag + ".pt"))
        if i < steps:
            ids = torch.randint(len(train[2]), (96,))
            offset = (torch.rand(96) * (train[3][ids] - 5).clamp_min(0)).long()
            optimizer.zero_grad()
            l = loss(
                batch(train, ids, offset), 0 if rollout else 0.8 - 0.55 * i / steps
            )
            l.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0)
            optimizer.step()
            schedule.step()
    report = dict(
        vowels=len(train[2]),
        cycles=len(train[0]),
        history=history,
        parameters_including_basis=voice.parameters
        + sum(p.numel() for p in net.parameters())
        + net.basis.numel()
        + net.mean.numel()
        + net.scale.numel(),
    )
    (out / (tag + "-fit.json")).write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--rollout", action="store_true")
    a = p.parse_args()
    fit(a.base, a.out, a.rollout)
