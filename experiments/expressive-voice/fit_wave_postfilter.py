"""Fit a causal waveform residual on aligned training-only Darian pairs."""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from tiny_voca.data import AnnotatedDataset
from tiny_voca.losses import SpectralLoss
from torch import nn
from torch.nn import functional as F

from darian_voca import ASSETS, STUDENT
from pilot import fingerprint, save_json
from speak_darian import load_voice

WIDE = STUDENT / "darian-tiny-voca-wide"


class CausalFilter(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.Conv1d(1, 12, 7)
        self.blocks = nn.ModuleList(
            nn.Conv1d(12, 12, 3, dilation=d) for d in (1, 4, 16, 64)
        )
        self.output = nn.Conv1d(12, 1, 1, bias=False)
        nn.init.zeros_(self.output.weight)

    def forward(self, wave):
        x = wave[:, None]
        level = F.avg_pool1d(F.pad(x.abs(), (63, 0)), 64, stride=1)
        u = (x / (level + 0.001)).clamp(-6, 6)
        h = torch.tanh(self.input(F.pad(u, (6, 0))))
        for conv in self.blocks:
            h = h + 0.5 * torch.tanh(conv(F.pad(h, (2 * conv.dilation[0], 0))))
        return (x + level * self.output(h).tanh())[:, 0]


@torch.no_grad()
def aligned_pair(m, item, seed):
    ids = item["tokens"][None]
    stress = item["stress"][None]
    d = item["durations"][None]
    voice = torch.tensor([item["speaker"]])
    encoded, mask = m.encode(ids, stress, torch.tensor([ids.shape[1]]), voice)
    frames, mask, length = m.expand(encoded, d, mask, voice)
    hidden, pred = m.predict_prosody(frames, mask)
    # Match inference conditioning. Supply recorded pitch to the oscillator
    # so each target vowel and its fundamental align in time and frequency.
    vowel = torch.repeat_interleave(m.vowel_tokens[ids[0]], d[0])
    pred[0, vowel, 1] = pred[0, vowel, 1].clamp_min(2.0)
    acoustic = m.decode(hidden, m.hard_prosody(pred), mask)
    noise = torch.randn(
        (1, len(item["wave"])), generator=torch.Generator().manual_seed(seed)
    )
    wave = m.vocoder(
        acoustic, m.frequency(item["prosody"][None, :, 0]), length, noise=noise
    )
    assert wave.shape == (1, item["wave"].numel())
    return wave[0], item["wave"]


def make_pairs(dataset, model, rng, count):
    rows = dataset.rows
    if any(row["split"] != "train" for row in rows):
        raise ValueError("Expected training annotations only.")
    # Balance style coverage, and keep matching texts out of the model-selection subset.
    train_texts = sorted({r["text_hash"] for r in rows})
    rng.shuffle(train_texts)
    holdout = set(train_texts[: max(1, len(train_texts) // 8)])
    groups = {}
    for i, row in enumerate(rows):
        groups.setdefault(row["speaker"], []).append(i)
    for indices in groups.values():
        rng.shuffle(indices)
    indices = []
    while len(indices) < min(len(rows), count):
        for key in sorted(groups):
            if groups[key] and len(indices) < count:
                indices.append(groups[key].pop())
    train = []
    valid = []
    for i in indices:
        pair = aligned_pair(model, dataset[i], 73 + i)
        (valid if rows[i]["text_hash"] in holdout else train).append(pair)
    return train, valid


def crop_batch(pairs, rng, size=6, length=4096):
    x = []
    y = []
    for i in rng.integers(len(pairs), size=size):
        a, b = pairs[i]
        offset = int(rng.integers(max(1, len(a) - length + 1)))
        x.append(F.pad(a[offset : offset + length], (0, max(0, length - len(a)))))
        y.append(F.pad(b[offset : offset + length], (0, max(0, length - len(b)))))
    return torch.stack(x), torch.stack(y)


def objective(model, spectral, x, y):
    # Skip the initial causal state and measure magnitudes, not sample phase.
    estimate = model(x)[:, 256:]
    ref = y[:, 256:]
    lengths = torch.full((len(x),), estimate.shape[1])
    stft, mel = spectral(estimate, ref, lengths)
    return stft + 2 * mel


def fit(parent, out, steps):
    start = monotonic()
    out.mkdir(exist_ok=True, parents=True)
    frozen = load_voice(parent, ASSETS / "phonemizer")
    manifest = WIDE / "annotations/train.jsonl"
    data = AnnotatedDataset(manifest, frozen.config, voiced_vowels=True)
    train, held = make_pairs(data, frozen, np.random.default_rng(848), 260)
    model = CausalFilter()
    loss_fn = SpectralLoss(24000, resolutions=((256, 64), (512, 128), (1024, 256)))
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.0001)
    rng = np.random.default_rng(909)
    val_rng = np.random.default_rng(429)
    validation = [crop_batch(held, val_rng) for _ in range(12)]

    def score():
        with torch.no_grad():
            return float(
                np.mean([objective(model, loss_fn, x, y).item() for x, y in validation])
            )

    baseline = score()
    best = baseline
    best_step = 0
    temp = out / "filter.tmp"
    torch.save(model.state_dict(), temp)
    temp.replace(out / "filter.pt")
    print("aligned pairs", len(train), len(held), "baseline", baseline, flush=True)
    for step in range(1, steps + 1):
        x, y = crop_batch(train, rng)
        loss = objective(model, loss_fn, x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        schedule.step()
        if step % 50 == 0 or step == steps:
            current = score()
            if current < best:
                best, best_step = current, step
                torch.save(model.state_dict(), temp)
                temp.replace(out / "filter.pt")
            print(step, round(current, 5), round(best, 5), flush=True)
    save_json(
        out / "training.json",
        {
            "parent_sha256": fingerprint(parent),
            "filter_sha256": fingerprint(out / "filter.pt"),
            "train_manifest_sha256": fingerprint(manifest),
            "train_pairs": len(train),
            "development_pairs_from_training_split": len(held),
            "parameters": sum(p.numel() for p in model.parameters()),
            "parent_acoustic_parameters": sum(p.numel() for p in frozen.parameters()),
            "steps": steps,
            "best_step": best_step,
            "baseline_spectral_loss": baseline,
            "best_spectral_loss": best,
            "elapsed_seconds": monotonic() - start,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--steps", default=350, type=int)
    args = p.parse_args()
    torch.manual_seed(128)
    torch.set_num_threads(1)
    fit(args.checkpoint, args.output, args.steps)
