"""Train a conditional waveform residual on aligned Darian training audio."""
import argparse
import fcntl
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from tiny_voca.data import AnnotatedDataset
from tiny_voca.losses import SpectralLoss
from tiny_voca.train import atomic_save

from darian_voca import ASSETS, load_checkpoint
from darian_waveform_residual import WaveformResidual
from fit_darian_windows import frontend_size, sampling_weights
from pilot import fingerprint


@torch.no_grad()
def aligned_conditioning(model, item):
    tokens = item["tokens"][None]
    length = torch.tensor([tokens.shape[1]])
    voice = torch.tensor([item["speaker"]])
    durations = item["durations"][None]
    hidden, mask = model.encode(tokens, item["stress"][None], length, voice)
    frames, mask, lengths = model.expand(hidden, durations, mask, voice)
    hidden, prosody = model.predict_prosody(frames, mask)
    vowels = torch.repeat_interleave(model.vowel_tokens[tokens[0]], durations[0])
    prosody[0, vowels, 1] = prosody[0, vowels, 1].clamp_min(1.)
    acoustic = model.decode(hidden, model.hard_prosody(prosody), mask)
    # The pitch and boundaries align this reconstruction with the reference for training.
    frequency = model.frequency(item["prosody"][None, :, 0])
    return acoustic, frequency, lengths


@torch.inference_mode()
def make_example(model, item, seed):
    acoustic, frequency, lengths = aligned_conditioning(model, item)
    noise = torch.randn(1, int(lengths[0]) * model.config.hop, generator=torch.Generator().manual_seed(seed))
    base = model.vocoder(acoustic, frequency, lengths, noise=noise)
    return dict(base=base[0].half(), target=item["wave"].half(), hidden=acoustic[0].half(),
                frequency=frequency[0].half(), voiced=(item["pitch_trusted"] * item["prosody"][:, 1]).half())


def batch(examples, width, hop, rng):
    rows = []
    for row in examples:
        total = len(row["frequency"])
        size = min(total, width)
        start = int(rng.integers(max(1, total - width + 1)))
        selected = {"length": torch.tensor(size)}
        for k, v in row.items():
            scale = hop if k in ("base", "target") else 1
            clip = v[start*scale:(start+size)*scale].float()
            tail = (0, (width-size)*scale)
            selected[k] = F.pad(clip, (0, 0, *tail) if clip.ndim == 2 else tail)
        rows.append(selected)
    return {k: torch.stack([r[k] for r in rows]) for k in rows[0]}


def fit(args):
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = load_checkpoint(args.parent)
    parent = torch.load(args.parent, map_location="cpu", weights_only=True)
    if "waveform_residual" in parent:
        raise ValueError("Expected the native source-filter parent.")
    c = model.config
    dataset = AnnotatedDataset(args.corpus / "annotations/train.jsonl", c, cache=False, voiced_vowels=True)
    probabilities = sampling_weights(dataset.rows, 0.5)
    recipe = dict(parent=fingerprint(args.parent), corpus=dataset.fingerprint, width=args.frames,
                  batch=args.batch, seed=args.seed, learning_rate=args.learning_rate,
                  annotation=dataset.annotation, frontend=parent["frontend"], format=1)
    if args.cycle_weight:
        recipe["cycle_weight"] = args.cycle_weight
    name = hashlib.sha256(json.dumps(recipe,sort_keys=True).encode()).hexdigest()
    cache = args.output / name
    cache.mkdir(exist_ok=True)
    for i, row in enumerate(dataset.rows):
        if row["split"] != "train":
            raise ValueError("Expected training annotations only.")
        path = cache / f"{i}.pt"
        if not path.exists():
            atomic_save(make_example(model, dataset[i], args.seed+i), path)
    print("Cached", len(dataset), "aligned training examples.", flush=True)

    @lru_cache(maxsize=24)
    def example(i):
        return torch.load(cache / f"{i}.pt", map_location="cpu", weights_only=True)

    residual = WaveformResidual(c.channels, c.hop)
    n = sum(p.numel() for p in residual.parameters())
    speech = sum(p.numel() for p in model.parameters()) + n
    total = speech + sum(frontend_size(ASSETS / "phonemizer"))
    if total > 5000000:
        raise ValueError(f"Speech network with residual has {speech} parameters before pronunciation.")
    spectral = SpectralLoss(c.sample_rate)
    from darian_periodicity import PeriodicityLoss
    periodicity = PeriodicityLoss(c.sample_rate, c.hop)
    optimizer = torch.optim.AdamW(residual.parameters(), lr=args.learning_rate, betas=(.8,.99))
    critic = None
    if args.cycle_weight:
        from darian_cycle_critic import CycleCritic, generator_loss
        critic = CycleCritic()
        critic_optimizer = torch.optim.AdamW(critic.parameters(), lr=.0004, betas=(.5,.9))
    last = args.output / "last.pt"
    step = 0
    if last.exists():
        previous = torch.load(last, map_location="cpu", weights_only=True)
        if previous["recipe"] != recipe:
            raise ValueError("Saved recipe differs from requested recipe.")
        residual.load_state_dict(previous["residual"])
        optimizer.load_state_dict(previous["optimizer"])
        rng.bit_generator.state = previous["rng"]
        step = previous["step"]
        if critic is not None:
            critic.load_state_dict(previous["critic"])
            critic_optimizer.load_state_dict(previous["critic_optimizer"])
    print("Trainable correction parameters", n, "total learned scalars", total, flush=True)
    while step < args.steps:
        indices = rng.choice(len(dataset), size=args.batch, p=probabilities)
        b = batch([example(int(i)) for i in indices], args.frames, c.hop, rng)
        wave = residual(b["base"], b["hidden"], b["frequency"], b["length"])
        # Ignore boundaries affected by zero padding at each side of a random excerpt.
        margin = min(4, args.frames // 8)
        lo, hi = margin*c.hop, -margin*c.hop
        valid_lengths = (b["length"]-2*margin).clamp_min(1)
        estimate = wave[:, lo:hi]
        target = b["target"][:, lo:hi]
        stft, mel = spectral(estimate, target, valid_lengths*c.hop)
        periodic = periodicity(estimate, target, b["frequency"][:, margin:-margin].clamp_min(50),
                               b["voiced"][:, margin:-margin], valid_lengths)
        loss = 2*stft + 10*mel + 2*periodic
        if critic is not None:
            loss = loss + args.cycle_weight * generator_loss(
                critic, critic_optimizer, estimate, target, b["frequency"][:, margin:-margin],
                b["voiced"][:, margin:-margin], valid_lengths, c.sample_rate, c.hop)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(residual.parameters(), 5., error_if_nonfinite=True)
        optimizer.step()
        step += 1
        if step % 100 == 0:
            print(step, "loss", float(loss.detach()), flush=True)
        if step % args.save_every == 0 or step == args.steps:
            export = dict(parent, waveform_residual=residual.state_dict(), context_tokens=131)
            atomic_save(export, args.output/f"voice-{step:05d}.pt")
            state = dict(step=step, recipe=recipe, optimizer=optimizer.state_dict(),
                         residual=residual.state_dict(), rng=rng.bit_generator.state)
            if critic is not None:
                state.update(critic=critic.state_dict(), critic_optimizer=critic_optimizer.state_dict())
            atomic_save(state,last)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("corpus", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--steps",type=int,default=1200)
    p.add_argument("--batch",type=int,default=4)
    p.add_argument("--frames",type=int,default=96)
    p.add_argument("--learning-rate",type=float,default=0.0003)
    p.add_argument("--cycle-weight",type=float,default=0.)
    p.add_argument("--seed",type=int,default=1204)
    p.add_argument("--save-every",type=int,default=400)
    args = p.parse_args()
    if min(args.steps,args.batch,args.save_every,args.learning_rate) <= 0 or args.frames < 16 or not np.isfinite(args.cycle_weight) or args.cycle_weight < 0:
        p.error("Use positive training settings and at least 16 frames.")
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/"fit.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fit(args)
