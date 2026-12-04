"""Check, fit, or audition the source-only experiment on a local Darian export."""
import argparse
import fcntl
from functools import lru_cache
import math
from pathlib import Path

import numpy as np
import torch
from tiny_voca.data import AnnotatedDataset
from tiny_voca.losses import SpectralLoss
from tiny_voca.train import atomic_save, check_leakage

from darian_pulse import PulseVocoder
from fit_darian_waveform_residual import aligned_conditioning, batch
from fit_darian_windows import frontend_size, sampling_weights
from pilot import fingerprint
from speak_darian import load_voice


def prepare(args):
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    model = load_voice(args.parent, args.phonemizer).requires_grad_(False)
    model.vocoder = PulseVocoder(model.vocoder).eval()
    vocoder = model.vocoder
    learned = sum(p.numel() for p in model.parameters()) + sum(frontend_size(args.phonemizer))
    if learned > 5_000_000:
        raise ValueError(f"Parameter budget exceeded: {learned:,}.")
    datasets = {}
    for split in ("train", "validation"):
        dataset = AnnotatedDataset(args.corpus / "annotations" / f"{split}.jsonl",
                                   model.config, cache=False, voiced_vowels=True)
        if any(row["split"] != split or not (dataset.root / row["path"]).is_file() for row in dataset.rows):
            raise ValueError(f"Missing features or misplaced rows in {split}.")
        datasets[split] = dataset
    train, dev = datasets.values()
    check_leakage(train, dev)
    recipe = dict(version=1, parent=fingerprint(args.parent), train=train.fingerprint,
                  validation=dev.fingerprint, annotation=train.annotation, batch=args.batch,
                  frames=args.frames, learning_rate=args.learning_rate, seed=args.seed)
    if args.periodicity_weight:
        recipe["periodicity_weight"] = args.periodicity_weight
    print(f"{learned:,} deployed parameters, {sum(p.numel() for p in vocoder.pulse.parameters()):,} trainable. "
          f"{len(train)} train / {len(dev)} development readings.", flush=True)
    return model, train, dev, recipe


@torch.no_grad()
def example(model, item):
    hidden, frequency, _ = aligned_conditioning(model, item)
    return dict(hidden=hidden[0], frequency=frequency[0], target=item["wave"],
                voiced=item["pitch_trusted"] * item["prosody"][:, 1])


def fit(args, model, train, recipe):
    vocoder = model.vocoder
    c = model.config
    optimizer = torch.optim.AdamW(vocoder.pulse.parameters(), lr=args.learning_rate)
    spectral = SpectralLoss(c.sample_rate)
    periodicity = None
    if recipe.get("periodicity_weight", 0):
        from darian_periodicity import PeriodicityLoss
        periodicity = PeriodicityLoss(c.sample_rate, c.hop)
    rng = np.random.default_rng(args.seed)
    torch_rng = torch.Generator().manual_seed(args.seed)
    probabilities = sampling_weights(train.rows, 0.5)
    parent = torch.load(args.parent, map_location="cpu", weights_only=True)
    last = args.output / "last.pt"
    step = 0
    if last.exists():
        saved = torch.load(last, weights_only=True)
        if saved["recipe"] != recipe:
            raise ValueError("Saved training settings differ. Use a new output directory.")
        vocoder.pulse.load_state_dict(saved["pulse"])
        optimizer.load_state_dict(saved["optimizer"])
        rng.bit_generator.state = saved["rng"]
        torch_rng.set_state(saved["torch_rng"])
        step = saved["step"]
    print(f"Starting at step {step} of {args.steps}.", flush=True)

    @lru_cache(maxsize=96)
    def cached(i):
        return example(model, train[i])

    while step < args.steps:
        indices = rng.choice(len(train), args.batch, p=probabilities)
        b = batch([cached(int(i)) for i in indices], args.frames, c.hop, rng)
        noise = torch.randn(b["target"].shape, generator=torch_rng)
        phase = 2 * math.pi * torch.rand(args.batch, generator=torch_rng)
        wave = vocoder(b["hidden"], b["frequency"], b["length"], noise=noise, phase=phase)
        # Discard the crop edge where the source lacks its preceding pulse history.
        margin = 2 * c.hop
        lengths = (b["length"] * c.hop - 2 * margin).clamp_min(1)
        stft, mel = spectral(wave[:, margin:-margin], b["target"][:, margin:-margin], lengths)
        loss = 2 * stft + 10 * mel
        if periodicity is not None:
            valid_frames = (b["length"] - 4).clamp_min(1)
            texture = periodicity(wave[:, margin:-margin], b["target"][:, margin:-margin],
                                  b["frequency"][:, 2:-2].clamp_min(c.f0_min),
                                  b["voiced"][:, 2:-2], valid_frames)
            loss = loss + recipe["periodicity_weight"] * texture
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(vocoder.pulse.parameters(), 5, error_if_nonfinite=True)
        optimizer.step()
        step += 1
        if step % 25 == 0:
            print(f"Step {step}, loss {loss.detach().item():.4f}", flush=True)
        if step % args.save_every == 0 or step == args.steps:
            pulse = vocoder.pulse.state_dict()
            atomic_save(dict(parent, pulse_shape=pulse, pulse_step=step, pulse_parent=recipe["parent"]),
                        args.output / f"voice-{step:05d}.pt")
            atomic_save(dict(recipe=recipe, step=step, pulse=pulse, optimizer=optimizer.state_dict(),
                             rng=rng.bit_generator.state, torch_rng=torch_rng.get_state()), last)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "train", "review"])
    for name in ("parent", "corpus", "phonemizer", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--frames", type=int, default=96)
    parser.add_argument("--learning-rate", type=float, default=0.0005)
    parser.add_argument("--periodicity-weight", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=1204)
    parser.add_argument("--checkpoint", type=Path, help="Choose an exported pulse voice for review.")
    args = parser.parse_args()
    if min(args.batch, args.steps, args.save_every, args.learning_rate) <= 0 or args.frames < 16:
        parser.error("Use positive training settings and at least 16 frames.")
    if not math.isfinite(args.periodicity_weight) or args.periodicity_weight < 0:
        parser.error("The periodicity weight must be finite and nonnegative.")
    model, train, dev, recipe = prepare(args)
    if args.action == "check":
        # Exercise the real annotated features and both source paths without an optimizer.
        with torch.no_grad():
            row = example(model, dev[0])
            hidden = row["hidden"][None, :12]
            frequency = row["frequency"][None, :12]
            length = torch.tensor([hidden.shape[1]])
            noise = torch.randn(1, hidden.shape[1] * model.config.hop)
            torch.testing.assert_close(model.vocoder(hidden, frequency, length, noise=noise),
                                       model.vocoder.source(hidden, frequency, length, noise=noise), rtol=0, atol=0)
        print("Native waveform parity passed. No training updates.")
    elif args.action == "train":
        args.output.mkdir(parents=True, exist_ok=True)
        with (args.output / "fit.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fit(args, model, train, recipe)
    else:
        from review_darian_pulse import review
        review(args, dev, recipe["parent"])


if __name__ == "__main__":
    main()
