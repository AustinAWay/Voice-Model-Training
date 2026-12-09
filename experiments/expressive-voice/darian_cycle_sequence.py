"""Conditional autoregressive generation of learned, pitch-synchronous vowel grains."""

import numpy as np
import torch
from tiny_voca.data import VOWEL_IDS
from torch import nn


def epochs(wave, hz, start, stop):
    # Follow one consistent closure polarity per vowel. Anchoring independently
    # at the largest absolute slope on each period can flip the waveform.
    if stop - start < 600:
        return None
    diff = np.diff(wave, prepend=wave[0])
    mid = (start + stop) // 2
    period = 24000 / np.clip(hz[mid // 256], 55, 540)
    lo = max(start, int(mid - period * 0.5))
    hi = min(stop, int(mid + period * 0.5) + 1)
    anchor = lo + np.argmax(np.abs(diff[lo:hi]))
    sign = np.sign(diff[anchor]) or 1.0
    marks = [anchor]
    for direction in (-1, 1):
        mark = anchor
        while True:
            per = 24000 / np.clip(hz[mark // 256], 55, 540)
            expected = mark + direction * per
            if expected < start or expected >= stop:
                break
            lo = max(start, round(expected - 0.18 * per))
            hi = min(stop, round(expected + 0.18 * per) + 1)
            mark = lo + np.argmax(sign * diff[lo:hi])
            marks.append(mark)
    marks = np.array(sorted(marks))
    if len(marks) < 4:
        return None
    delta = np.diff(marks)
    before = np.r_[delta[0], delta]
    after = np.r_[delta, delta[-1]]
    # Neighboring Hann half-windows meet at exactly the same sample positions.
    phase = np.arange(-128, 129) / 128
    time = marks[:, None] + phase * np.where(phase < 0, before[:, None], after[:, None])
    grains = (np.interp(time, np.arange(len(wave)), wave) * sign).astype(np.float32)
    level = np.maximum(np.sqrt(np.mean(grains**2, axis=1, keepdims=True)), 1e-4)
    return marks, before, after, sign, grains / level, level


class CycleModel(nn.Module):
    def __init__(self, width, rank=40):
        super().__init__()
        self.register_buffer("basis", torch.zeros(rank, 257))
        self.register_buffer("mean", torch.zeros(257))
        self.register_buffer("scale", torch.ones(rank))
        self.rank = rank
        self.ctx = nn.Sequential(
            nn.Linear(width + rank + 4, 160), nn.LayerNorm(160), nn.SiLU()
        )
        self.cell = nn.GRUCell(160 + rank, 144)
        self.mean_head = nn.Linear(144, rank)
        self.std_head = nn.Linear(144, rank)

    def encode(self, grains):
        return ((grains - self.mean) @ self.basis.T) / self.scale

    def decode(self, code):
        return (code * self.scale) @ self.basis + self.mean

    def step(self, context, previous, state):
        state = self.cell(torch.cat((self.ctx(context), previous), -1), state)
        return self.mean_head(state), self.std_head(state).clamp(-3, 1), state

    def sequence(self, context, initial, random, temperature):
        state = context.new_zeros(1, 144)
        prev = initial[None]
        output = []
        for i, row in enumerate(context):
            mean, logsd, state = self.step(row[None], prev, state)
            prev = mean + temperature * logsd.exp() * random[i : i + 1]
            output.append(prev[0])
        return torch.stack(output)


def context(h, base, hz, marks, before, after, start, stop, model):
    ix = torch.tensor(marks // 256)
    native = model.encode(torch.from_numpy(base))
    pos = torch.tensor((marks - start) / (stop - start), dtype=torch.float32)
    aux = torch.stack(
        (
            pos,
            (hz[ix] / 200).log(),
            torch.tensor(np.log((before + after) / 240), dtype=torch.float32),
            torch.full_like(pos, np.log((stop - start) / 2400)),
        ),
        1,
    )
    return torch.cat((h[ix], native, aux), 1), native


def reconstruct(wave, marks, before, after, grains, level, sign, start, stop):
    out = np.zeros(stop - start)
    weights = np.zeros_like(out)
    phases = np.arange(-128, 129) / 128
    for mid, l, r, g, amp in zip(marks, before, after, grains, level):
        a = max(mid - l, start)
        b = min(mid + r + 1, stop)
        t = np.arange(a, b) - mid
        phase = t / np.where(t < 0, l, r)
        win = 0.5 + 0.5 * np.cos(np.pi * phase)
        out[a - start : b - start] += (
            np.interp(phase, phases, g) * float(amp[0]) * sign * win
        )
        weights[a - start : b - start] += win
    seg = wave[start:stop]
    idx = np.arange(len(seg))
    fade = (
        0.5
        - 0.5 * np.cos(np.pi * np.clip(np.minimum(idx, len(seg) - 1 - idx) / 240, 0, 1))
    ) * np.clip(weights, 0, 1)
    return seg * (1 - fade) + out / weights.clip(0.05) * fade


def render_cycles(net, wave, hidden, hz, tokens, durations, temperature=0.55):
    samples = wave.numpy()
    out = samples.copy()
    ends = durations.cumsum(0).numpy() * 256
    gen = torch.Generator().manual_seed(617)
    for token, start, stop in zip(tokens.tolist(), np.r_[0, ends[:-1]], ends):
        if token not in VOWEL_IDS:
            continue
        piece = epochs(samples, hz.numpy(), start, stop)
        if piece is None:
            continue
        marks, before, after, sign, original, level = piece
        ctx, native = context(
            hidden, original, hz, marks, before, after, start, stop, net
        )
        random = torch.randn(len(marks), net.rank, generator=gen)
        pred = net.decode(net.sequence(ctx, native[0], random, temperature)).numpy()
        pred /= np.sqrt(np.mean(pred**2, axis=1, keepdims=True)).clip(0.1)
        out[start:stop] = reconstruct(
            samples, marks, before, after, pred, level, sign, start, stop
        )
    return torch.from_numpy(out)
