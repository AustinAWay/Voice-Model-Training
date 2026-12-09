"""Private experiment: learn glottal pulse types after removing a minimum-phase envelope."""

import json
from pathlib import Path

import numpy as np
import torch
from scipy.cluster.vq import kmeans2
from torch.nn import functional as F


def pulses(wave, hz):
    bins = 32
    k = torch.arange(1, bins + 1)
    positions = torch.arange(len(hz))[:, None] * 256 + (torch.arange(-256, 256) / 128)[
        None, :
    ] * 24000 / hz[:, None].clamp(55, 540)
    positions = positions.clamp(0, len(wave) - 1)
    left = positions.long()
    sampled = torch.lerp(
        wave[left], wave[(left + 1).clamp_max(len(wave) - 1)], positions - left
    )
    spectrum = torch.fft.rfft(sampled * torch.hann_window(512))[:, 4 * k]
    amp = spectrum.abs()
    # Estimate the minimum-phase component of the tract envelope on the
    # harmonic grid. The remaining phase captures excess phase of the pulse.
    logamp = torch.cat((amp[:, :1], amp), 1).clamp_min(0.001).log()
    cep = torch.fft.irfft(logamp)
    cep[:, 1:32] *= 2
    cep[:, 33:] = 0
    tract = torch.fft.rfft(cep).imag[:, 1:]
    phase = spectrum.angle() - tract
    phase = phase - k * phase[:, :1]
    unit = torch.polar(torch.ones_like(phase), phase)
    return unit, amp


def fit(corpus, out):
    from tiny_voca.data import VOWEL_IDS

    from darian_voice import Voice

    model = Voice(corpus.parent / "darian-pulse-repair/bundle").model
    rng = np.random.default_rng(782)
    samples = []
    groups = []
    strength = []
    for line in (corpus / "annotations/train.jsonl").read_text().splitlines():
        r = json.loads(line)
        data = torch.load(corpus / "features" / r["path"], weights_only=True)
        hz = 200 * data["prosody"][:, 0].exp()
        phones = torch.tensor(r["tokens"]).repeat_interleave(
            torch.tensor(r["durations"])
        )
        valid = torch.tensor([p in VOWEL_IDS for p in phones.tolist()]) & (
            data["prosody"][:, 1] > 0.5
        )
        # Exclude mixed-phone frames and very weak fundamental estimates.
        valid[:2] = valid[-2:] = False
        valid[2:-2] &= phones[:-4] == phones[4:]
        z, amp = pulses(data["wave"], hz)
        valid &= amp[:, 0] > 0.08 * amp.amax(1)
        idx = np.flatnonzero(valid.numpy())
        if len(idx) == 0:
            continue
        idx = rng.choice(idx, min(len(idx), 90), replace=False)
        samples.append(z[idx].numpy())
        groups.append(
            torch.stack((phones[idx], (hz[idx] / 80).long().clamp(0, 6)), 1).numpy()
        )
        strength.append(
            (amp[idx] / amp[idx].amax(1, keepdim=True).clamp_min(0.001)).numpy()
        )
    z = np.concatenate(samples)
    groups = np.concatenate(groups)
    weights = np.sqrt(np.concatenate(strength))
    v = z[:, :12] * weights[:, :12]
    x = np.c_[v.real, v.imag].astype("float32")
    _, idx = kmeans2(
        x, x[rng.choice(len(x), 20, replace=False)], iter=35, minit="matrix"
    )
    centers = []
    for i in range(20):
        use = idx == i
        centers.append((z[use] * weights[use]).sum(0) / weights[use].sum(0).clip(0.01))
    counts = np.zeros((model.config.vocab_size, 7, 20), np.float32)
    np.add.at(counts, (*groups.T, idx), 1)
    counts += 0.05 * counts.sum(1, keepdims=True) + 0.0001 * counts.sum((0, 1))
    counts /= counts.sum(-1, keepdims=True).clip(0.00001)
    torch.save(
        dict(
            pulses=torch.tensor(np.array(centers)),
            prob=torch.tensor(counts),
            frames=len(x),
        ),
        out / "pulses.pt",
    )


class PulseTrial:
    def __init__(self, path, mode):
        self.state = torch.load(path, weights_only=True)
        self.mode = mode

    def apply(self, renderer, wave, hidden, hz, tokens, durations):
        from darian_vowel_mask import vowel_mask

        raw = renderer._original(wave, hidden, hz, tokens, durations)
        phones = tokens.repeat_interleave(durations)
        base, _ = pulses(raw, hz)
        freq = torch.arange(513) * 24000 / 1024
        spec, res = renderer.analysis.parts(raw, hz)
        states = self.state["pulses"]
        probs = self.state["prob"][phones, (hz / 80).long().clamp(0, 6)]
        if self.mode == "mixture":
            target = probs.to(torch.complex64) @ states
        else:
            # Select a consistent plausible type for an entire vowel. Do not
            # resample a cluster at every frame, which would add phase chatter.
            owners = torch.arange(len(tokens)).repeat_interleave(durations)
            pooled = torch.zeros(len(tokens), 20).index_add_(0, owners, probs)
            target = states[pooled.argmax(1)[owners]]
        # Rotations use confidence from training and fade above the learned
        # harmonics. They preserve the baseline's oscillator clock and energy.
        shift = (target * base.conj()).angle() * target.abs().sqrt().clamp(0, 1)
        shift[:, 0] = 0.0
        shift = F.pad(shift, (1, 1))
        order = freq[None, :] / hz[:, None]
        j = order.long().clamp(0, 32)
        rot = torch.lerp(
            shift.gather(1, j), shift.gather(1, j + 1), (order - j).clamp(0, 1)
        )
        rot = F.pad(rot.T[None], (0, 1), mode="replicate")[0].T
        rotation = torch.polar(torch.ones_like(rot), rot)
        result = torch.istft(
            ((spec - res) * rotation + res).T.contiguous(),
            1024,
            256,
            window=renderer.analysis.window,
            length=len(raw),
        )
        mask = vowel_mask(dict(tokens=tokens.tolist(), durations=durations.tolist()))
        return torch.lerp(raw, result, mask)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("corpus", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    fit(a.corpus, a.out)
