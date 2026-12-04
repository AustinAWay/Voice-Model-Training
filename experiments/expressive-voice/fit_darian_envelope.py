"""Fit the frame-varying envelope on paired audio with the complete Darian parent frozen."""
import argparse
import fcntl
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from tiny_voca.data import AnnotatedDataset
from tiny_voca.train import atomic_save, check_leakage

from darian_envelope import EnvelopeHead
from fit_darian_waveform_residual import aligned_conditioning
from fit_darian_windows import frontend_size, sampling_weights
from pilot import fingerprint
from speak_darian import load_voice


@torch.no_grad()
def features(dataset, model, head, seed):
    hidden, native, target, weights = [], [], [], []
    for i in range(len(dataset)):
        item = dataset[i]
        h, f0, lengths = aligned_conditioning(model, item)
        noise = torch.randn(1, int(lengths[0]) * model.config.hop,
                            generator=torch.Generator().manual_seed(seed + i))
        wave = model.vocoder(h, f0, lengths, noise=noise)
        _, color = head.analyze(wave)
        reference, desired = head.analyze(item["wave"][None])
        n = h.shape[1]
        # Downweight silence, where the normalized spectral color is undefined.
        rms = reference.abs().square().mean(1)[:, :n].sqrt()
        active = (rms / (rms.max() * .05).clamp_min(.0001)).clamp(0, 1)
        hidden.append(h[0].half())
        native.append(color[0, :n].half())
        target.append(desired[0, :n].half())
        weights.append(active[0].half())
    return [torch.cat(x) for x in (hidden, native, target, weights)]


def fit(args):
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = load_voice(args.parent, args.phonemizer).eval().requires_grad_(False)
    parent = torch.load(args.parent, map_location="cpu", weights_only=True)
    if 'envelope_head' in parent:
        raise ValueError("Choose a parent without the experimental envelope.")
    head = EnvelopeHead(model.config)
    total = sum(p.numel() for m in (head, model) for p in m.parameters()) + sum(frontend_size(args.phonemizer))
    if total > 5_000_000:
        raise ValueError(f"Budget exceeded: {total}")
    def dataset(split):
        data = AnnotatedDataset(args.corpus / "annotations" / f"{split}.jsonl", model.config,
                                cache=False, voiced_vowels=True)
        if any(r['split'] != split for r in data.rows):
            raise ValueError("Annotation split mismatch")
        return data
    train = dataset("train")
    check_leakage(train, dataset("validation"))
    recipe = dict(version=1, parent=fingerprint(args.parent), train=train.fingerprint,
                  annotation=train.annotation, seed=args.seed, batch=args.batch, lr=args.lr)
    cache = args.output / "features.pt"
    if cache.exists():
        data = torch.load(cache, weights_only=True)
        if data["recipe"] != recipe:
            raise ValueError("Choose a fresh directory for changed inputs.")
        arrays = data["arrays"]
    else:
        arrays = features(train, model, head, args.seed)
        atomic_save(dict(recipe=recipe, arrays=arrays), cache)
    sizes = np.asarray(train.lengths)
    offsets = sizes.cumsum() - sizes
    probabilities = sampling_weights(train.rows, .5)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr)
    last = args.output / "last.pt"
    step = 0
    if last.exists():
        saved = torch.load(last, weights_only=True)
        if saved["recipe"] != recipe:
            raise ValueError("Resume recipe differs.")
        head.load_state_dict(saved["head"])
        optimizer.load_state_dict(saved["optimizer"])
        rng.bit_generator.state = saved["rng"]
        step = saved["step"]
    print(f'{total:,} deployed parameters, {len(train)} training readings, starting at {step}',flush=True)
    while step < args.steps:
        rows = rng.choice(len(sizes), size=args.batch, p=probabilities)
        lengths = np.minimum(48, sizes[rows])
        start = offsets[rows] + rng.integers(sizes[rows] - lengths + 1)
        index = torch.from_numpy(start[:,None] + np.minimum(np.arange(48), lengths[:,None]-1))
        h, native, target, active = [a[index].float() for a in arrays]
        lengths = torch.from_numpy(lengths)
        valid = torch.arange(48)[None] < lengths[:,None]
        gain = head.gains(h, native, lengths)
        desired = (target - native).clamp(-1.6, 1.6)
        importance = (.3 + .7 * torch.sigmoid(target + 2)) * (valid * active)[...,None]
        error = F.smooth_l1_loss(gain, desired, reduction="none", beta=.4)
        loss = (importance * error).sum() / importance.sum().clamp_min(1)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 5, error_if_nonfinite=True)
        optimizer.step()
        step += 1
        if step % args.save_every == 0 or step == args.steps:
            atomic_save(dict(parent, envelope_head=head.state_dict(), envelope_step=step,
                             envelope_parent=recipe["parent"]), args.output / f"voice-{step:05d}.pt")
            atomic_save(dict(recipe=recipe, step=step, head=head.state_dict(), optimizer=optimizer.state_dict(),
                             rng=rng.bit_generator.state), last)
            print(f'{step}: envelope loss {loss.item():.4f}', flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for option in ("parent","phonemizer","corpus","output"):
        p.add_argument("--"+option, type=Path, required=True)
    p.add_argument("--seed",type=int,default=410)
    p.add_argument("--steps",type=int,default=2000)
    p.add_argument("--save-every",type=int,default=500)
    p.add_argument("--batch",type=int,default=32)
    p.add_argument("--lr",type=float,default=.001)
    args=p.parse_args()
    if min(args.steps,args.save_every,args.batch,args.lr)<=0:
        p.error("Training settings must be positive.")
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/"fit.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fit(args)
