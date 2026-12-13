"""Train on complete text with aligned waveform windows on Apple silicon.

The text encoder sees the whole utterance. The decoder sees different excerpts
each update, with each frame still positioned inside its original phone.
Inference uses the ordinary Tiny-Voca checkpoint and full sentence decoder.
"""
import argparse
from dataclasses import replace
import fcntl
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F
from tiny_voca import model as architecture
from tiny_voca.config import Config
from tiny_voca.data import AnnotatedDataset
from tiny_voca.losses import Discriminators, discriminator_loss, generator_gan_loss, masked_mean
from tiny_voca.text import frontend_fingerprint, set_frontend
from tiny_voca.train import TrainingSystem, atomic_save, check_leakage, crops, export_model, masked_std

from darian_voca import ASSETS, RUN
from pilot import fingerprint


def window_batch(dataset, indices, width, token_width, rng, device, full_context=False):
    items = [dataset[int(i)] for i in indices]
    hop = dataset.config.hop
    context_width = width
    if full_context:
        longest = max(len(item["mel"]) for item in items)
        context_width = max(width, ((longest + 127) // 128) * 128)
    rows = []
    for item in items:
        durations = item["durations"]
        frames = len(item["mel"])
        start = int(rng.integers(max(frames - width, 0) + 1))
        count = min(width, frames)
        context_start, context_count = (0, frames) if full_context else (start, count)
        t = torch.arange(context_start, context_start + context_count)
        ends = durations.cumsum(0)
        owner = torch.searchsorted(ends, t, right=True)
        span = durations[owner]
        relative = (t - (ends[owner] - span) + 0.5) / span
        position = torch.stack((relative, 1 - relative, span.float().log1p() / 4), dim=-1)
        row = dict(speaker=torch.tensor(item["speaker"]), token_length=torch.tensor(len(durations)),
                   frame_length=torch.tensor(count), owner=F.pad(owner, (0, context_width - context_count)),
                   position=F.pad(position, (0, 0, 0, context_width - context_count)))
        if full_context:
            row.update(context_length=torch.tensor(frames), window_start=torch.tensor(start))
        for key in ("tokens", "stress", "durations"):
            row[key] = F.pad(item[key], (0, token_width - len(durations)))
        for key in ("prosody", "mel", "pitch_trusted", "wave"):
            if full_context and key in ("prosody", "pitch_trusted"):
                pad = (0, context_width - frames)
                row[key] = F.pad(item[key], (0, 0, *pad) if item[key].ndim == 2 else pad)
                continue
            scale = hop if key == "wave" else 1
            excerpt = item[key][start * scale:(start + count) * scale]
            pad = (0, (width - count) * scale)
            row[key] = F.pad(excerpt, (0, 0, *pad) if excerpt.ndim == 2 else pad)
        rows.append(row)
    return {key: torch.stack([row[key] for row in rows]).to(device) for key in rows[0]}


def objective(system, b, teacher_probability, perceptual=None, perceptual_weight=0., periodicity=None, periodicity_weight=0.):
    m, c = system.model, system.model.config
    hidden, token_mask = m.encode(b["tokens"], b["stress"], b["token_length"], b["speaker"])
    duration = m.duration(hidden, token_mask)
    present = b["durations"] > 0
    time_loss = masked_mean((duration[..., 0] - b["durations"].float().log1p()).square(),
                            token_mask & present)
    pause_loss = masked_mean(F.binary_cross_entropy_with_logits(duration[..., 1], present.float(),
                             reduction="none"), token_mask & ~m.phone_tokens[b["tokens"]])
    lengths = b.get("context_length", b["frame_length"])
    mask = torch.arange(b["owner"].shape[1], device=hidden.device)[None] < lengths[:, None]
    frames = hidden.gather(1, b["owner"][..., None].expand(-1, -1, c.channels))
    frames = frames + m.frame_position(b["position"]) + m.frame_voices(b["speaker"])[:, None]
    prosody_hidden, prediction = m.predict_prosody(frames * mask[..., None], mask)
    target = b["prosody"]
    trusted = b["pitch_trusted"]
    pitch = masked_mean((prediction[..., 0] - target[..., 0]).abs(), mask * (0.1 + 0.9 * trusted))
    voiced = mask * target[..., 1] * trusted
    spread = masked_mean((masked_std(prediction[..., 0], voiced) -
                          masked_std(target[..., 0], voiced)).abs(), voiced.sum(1) >= 10)
    voicing = masked_mean(F.binary_cross_entropy_with_logits(prediction[..., 1], target[..., 1],
                          reduction="none"), mask)
    energy = masked_mean((prediction[..., 2] - target[..., 2]).abs(), mask)
    teacher = torch.rand(len(frames), device=frames.device) < teacher_probability
    condition = torch.where(teacher[:, None, None], target, m.hard_prosody(prediction.detach()))
    acoustic = m.decode(prosody_hidden, condition, mask)
    rendered = None
    if getattr(system, "multirate", False):
        from calibrate_multirate import render_window
        phase = 2 * math.pi * torch.rand(len(frames), device=frames.device)
        rendered = render_window(m, acoustic, m.frequency(target[..., 0]), b, phase)
    # Keep full contextual attention but render the same aligned waveform excerpt.
    if "window_start" in b:
        offset = torch.arange(b["mel"].shape[1], device=hidden.device)[None]
        indices = (b["window_start"][:, None] + offset).clamp_max(acoustic.shape[1] - 1)
        mask = offset < b["frame_length"][:, None]
        acoustic = acoustic.gather(1, indices[..., None].expand(-1, -1, acoustic.shape[2])) * mask[..., None]
        target = target.gather(1, indices[..., None].expand(-1, -1, target.shape[2]))
        trusted = trusted.gather(1, indices)
    mel_head = masked_mean((system.mel_head(acoustic) - (b["mel"] - c.mel_mean) / c.mel_scale
                            ).abs().mean(-1), mask)
    frequency = m.frequency(target[..., 0])
    if rendered is None:
        phase = 2 * math.pi * torch.rand(len(frames), device=frames.device)
        wave = m.vocoder(acoustic, frequency, b["frame_length"], phase=phase)
    else:
        wave = rendered
    spectral, mel = system.spectral(wave, b["wave"], b["frame_length"] * c.hop)
    loss = time_loss + pause_loss + 2*pitch + 2*spread + voicing + energy + 2*mel_head + 2*spectral + 10*mel
    if rendered is not None:
        from darian_cycle_loss import cycle_loss
        motion = getattr(system, "motion_weight", 0.)
        terms = cycle_loss(wave, b["wave"], frequency, trusted * target[..., 1],
                           b["frame_length"], c, measure_motion=bool(motion))
        if motion:
            phase_loss, motion_loss = terms
            loss = loss + 0.5 * phase_loss + motion * motion_loss
        else:
            loss = loss + 0.5 * terms
    if periodicity is not None:
        loss = loss + periodicity_weight * periodicity(wave, b["wave"], frequency, trusted * target[..., 1], b["frame_length"])
    if perceptual is not None:
        loss = loss + perceptual_weight * perceptual(wave, b["wave"], b["frame_length"] * c.hop)
    return loss, mel, wave, 2*spectral + 10*mel


def critic_update(critics, optimizer, wave, target, sample_lengths, reconstruction, strength):
    fake, real, index = crops(wave, target, sample_lengths, 4096, 1)
    optimizer.zero_grad(set_to_none=True)
    loss = discriminator_loss(critics(real), critics(fake.detach()))
    loss.backward()
    torch.nn.utils.clip_grad_norm_(critics.parameters(), 10, error_if_nonfinite=True)
    optimizer.step()
    critics.requires_grad_(False)
    with torch.no_grad():
        real_features = critics(real)
    adversarial, matching = generator_gan_loss(real_features, critics(fake))
    gan = adversarial + 20 * matching
    # Balance the two generator gradients on exactly the samples the critics heard.
    spectral_gradient = torch.autograd.grad(reconstruction, wave, retain_graph=True)[0].gather(1, index)
    gan_gradient = torch.autograd.grad(gan, wave, retain_graph=True)[0].gather(1, index)
    ratio = (strength * spectral_gradient.norm() / gan_gradient.norm().clamp_min(1e-9)).clamp(max=1000)
    return ratio.detach() * gan


def initialize(system, parent, source_voice=None):
    if "model" in parent:
        # A deployed checkpoint omits the training-only mel projection.
        state = {k: v for k, v in system.state_dict().items() if not k.startswith("model.")}
        state.update({"model." + key: value for key, value in parent["model"].items()})
    else:
        state = dict(parent["system"])
    previous_config = parent.get("config") or parent["recipe"]["config"]
    old = tuple(previous_config["speakers"])
    new = tuple(system.model.config.speakers)
    allowed = {"speakers", "feedforward"}
    if (not source_voice and old != new[:len(old)]) or {k:v for k,v in previous_config.items() if k not in allowed} != {
            k:v for k,v in system.model.config.to_dict().items() if k not in allowed}:
        raise ValueError("Expected the same architecture and existing style IDs.")
    width = system.model.config.feedforward
    if width > previous_config["feedforward"]:
        raise ValueError("May only reduce feed-forward width.")
    if width < previous_config["feedforward"]:
        # Remove the least influential hidden units in each residual block.
        for key in list(state):
            if key.endswith(".expand.weight"):
                base = key.removesuffix("expand.weight")
                strength = state[key].norm(dim=1) * state[base + "project.weight"].norm(dim=0)
                keep = strength.topk(width).indices.sort().values
                state[key] = state[key][keep]
                state[base + "expand.bias"] = state[base + "expand.bias"][keep]
                state[base + "project.weight"] = state[base + "project.weight"][:, keep]
    for name in ("model.voices.weight", "model.frame_voices.weight"):
        previous = state[name]
        if source_voice:
            state[name] = previous[old.index(source_voice)].expand(len(new), -1).clone()
        else:
            extra = previous.mean(0, keepdim=True).expand(len(new) - len(old), -1)
            state[name] = torch.cat((previous, extra))
    system.load_state_dict(state)


def sampling_weights(rows, matched_share):
    if matched_share is None:
        return None
    matched = np.array([r["id"].startswith("six-") for r in rows])
    if not matched.any() or matched.all():
        raise ValueError("Matched sampling requires both six-style readings and additional passages.")
    return np.where(matched, matched_share / matched.sum(), (1 - matched_share) / (~matched).sum())


def frontend_size(folder):
    with np.load(folder / "g2p.npz") as arrays:
        frontend_parameters = sum(array.size for array in arrays.values())
    def numeric_entries(value):
        if isinstance(value, dict):
            return sum(numeric_entries(v) for v in value.values())
        if isinstance(value, list):
            return sum(numeric_entries(v) for v in value)
        return int(type(value) in (float, int))
    table_parameters = sum(numeric_entries(json.loads((folder / name).read_text()))
                           for name in ("align.json", "homographs.json"))
    return frontend_parameters, table_parameters


def fit(args, project=None):
    if project is None:
        os.environ["DIZIONE_DATA"] = str(ASSETS / "phonemizer")
    elif not args.multirate or args.perceptual_weight or args.speaker_weight or args.allow_intermediate_over_budget:
        raise ValueError("Project runs use only Darian weights and the full size limit.")
    set_frontend("own")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    c = Config.from_dict(json.loads((args.corpus / "config.json").read_text()))
    if args.feedforward is not None:
        c = replace(c, feedforward=args.feedforward)
    options = {"voiced_vowels": True}
    if project is not None:
        options["acoustic_root"] = args.corpus / "features"
        if project[0].config != c:
            raise ValueError("The project checkpoint and corpus configuration differ.")
    data = AnnotatedDataset(args.corpus / "annotations/train.jsonl", c, **options)
    validation = AnnotatedDataset(args.corpus / "annotations/validation.jsonl", c, **options)
    check_leakage(data, validation)
    data.preload(workers=2)
    probabilities = sampling_weights(data.rows, args.matched_share)
    token_width = max(len(r["tokens"]) for r in data.rows)
    system = TrainingSystem(c)
    last = args.output / "last.pt"
    if not last.exists():
        if any(p.name != "fit.lock" for p in args.output.iterdir()):
            raise ValueError("Incomplete output. Choose a new directory or restore last.pt.")
        if project is None:
            parent = torch.load(args.parent, map_location="cpu", weights_only=True)
        else:
            parent = dict(model=project[0].state_dict(), config=c.to_dict(), frontend=frontend_fingerprint())
        frontend = parent.get("frontend") or parent["recipe"]["frontend"]
        if isinstance(frontend, dict):
            frontend = frontend["fingerprint"]
        if frontend != frontend_fingerprint():
            raise ValueError("Parent was trained with a different frontend.")
        initialize(system, parent, args.source_voice)
        step = 0
    exporter = export_model
    if args.multirate:
        from calibrate_multirate import calibrate, export
        from darian_multirate import ARCHITECTURE, RANK, convert
        exporter = export
        system.multirate = True
        if last.exists():
            convert(system.model)
        else:
            # Uniform sample without replacement, independent of the training sampler.
            indices = np.random.default_rng(args.seed).permutation(len(data))[:96]
            calibrate(system.model, (data.rows[i] for i in indices))
    n = sum(p.numel() for p in system.model.parameters())
    if project is None:
        frontend_parameters, table_parameters = frontend_size(ASSETS / "phonemizer")
    else:
        frontend_parameters = sum(p.numel() for p in project[1].parameters())
        table_parameters = 0
        system.motion_weight = 1.0
    if n + frontend_parameters + table_parameters > 5_000_000 and not args.allow_intermediate_over_budget:
        raise ValueError(f"{n} speech + {frontend_parameters} G2P + {table_parameters} frontend table parameters exceeds the cap")
    recipe = dict(corpus=data.fingerprint, validation=validation.fingerprint, annotation=data.annotation,
                  frontend=frontend_fingerprint(), config=c.to_dict(), seed=args.seed, batch=args.batch,
                  frames=args.frames, learning_rate=args.learning_rate, device=args.device,
                  speech_parameters=n, g2p_parameters=frontend_parameters, frontend_table_parameters=table_parameters,
                  source_voice=args.source_voice, adapt=args.adapt, matched_share=args.matched_share,
                  adversarial=args.adversarial, perceptual_weight=args.perceptual_weight, parent_sha256=fingerprint(args.parent))
    if args.multirate:
        recipe.update(architecture=ARCHITECTURE, rank=RANK, cycle_weight=0.5, calibration_limit=96)
    if project is not None:
        recipe.update(project_only=True, motion_weight=system.motion_weight)
    if args.periodicity_weight:
        recipe["periodicity_weight"] = args.periodicity_weight
    if args.full_context:
        recipe["full_context"] = True
    if args.vocoder_only:
        recipe["vocoder_only"] = True
    if args.decoder_only:
        recipe["decoder_only"] = True
    if args.speaker_weight:
        recipe["speaker_weight"] = args.speaker_weight
    if last.exists():
        state = torch.load(last, map_location="cpu", weights_only=True)
        previous_recipe = dict(state["recipe"])
        previous_recipe.setdefault("matched_share", None)
        previous_recipe.setdefault("adversarial", 0.)
        if previous_recipe != recipe:
            raise ValueError("Recipe differs from the saved run. Use another directory.")
        system.load_state_dict(state["system"])
        step = state["step"]
    if args.device == "mps":
        # Metal has no float64. Preserve the upstream oscillator's phase accuracy.
        cpu_pulses = architecture.pulse_train
        def pulses(f0, sample_rate, hop, limit, phase):
            return cpu_pulses(f0.cpu(), sample_rate, hop, limit,
                              None if phase is None else phase.cpu()).to(f0.device)
        architecture.pulse_train = pulses
    perceptual = None
    if args.perceptual_weight:
        from darian_perceptual import AcousticFeatureLoss
        snapshot = ASSETS / "hf/hub/models--facebook--wav2vec2-lv-60-espeak-cv-ft/snapshots/ae45363bf3413b374fecd9dc8bc1df0e24c3b7f4"
        perceptual = AcousticFeatureLoss(snapshot).to(args.device)
    periodicity = None
    if args.periodicity_weight:
        from darian_periodicity import PeriodicityLoss
        periodicity = PeriodicityLoss(c.sample_rate, c.hop).to(args.device)
    speaker_features = None
    if args.speaker_weight:
        from darian_speaker_loss import SpeakerFeatureLoss
        speaker_features = SpeakerFeatureLoss().to(args.device)
    system.to(args.device).train()
    if args.decoder_only or args.vocoder_only:
        # The decoder sees the same text, timing and prosody features as deployment.
        trainable = {"vocoder"} if args.vocoder_only else {"prosody_projection", "acoustic_stack", "vocoder"}
        for name, module in system.model.named_children():
            if name not in trainable:
                module.requires_grad_(False).eval()
    if args.adapt:
        # Fit style vectors rapidly while keeping the pretrained phone mapping stable.
        groups = {0.15: [], 1.: [], 60.: []}
        for name, parameter in system.named_parameters():
            if name in {"model.voices.weight", "model.frame_voices.weight"}:
                scale = 60.
            elif name.startswith(("model.tokens.", "model.encoder.", "model.stress.")):
                scale = 0.15
            else:
                scale = 1.
            groups[scale].append(parameter)
        parameters = [{"params": values, "scale": scale} for scale, values in groups.items()]
    else:
        parameters = system.parameters()
    optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate, betas=(0.8, 0.99))
    critics = critic_optimizer = None
    if args.adversarial:
        critics = Discriminators(periods=(2, 3, 5), resolutions=((1024, 256),)).to(args.device)
        critic_optimizer = torch.optim.AdamW(critics.parameters(), lr=1e-4, betas=(0.8, 0.99), weight_decay=0.)
    if last.exists():
        if critics is not None:
            critics.load_state_dict(state["critics"])
            critic_optimizer.load_state_dict(state["critic_optimizer"])
        optimizer.load_state_dict(state["optimizer"])
        rng.bit_generator.state = state["rng"]
        torch.set_rng_state(state["torch_rng"])
        if args.device == "mps":
            torch.mps.set_rng_state(state["metal_rng"])
    print(json.dumps(dict(start=step, readings=len(data), **recipe), default=list), flush=True)
    if step >= args.steps:
        return
    start = time.monotonic()
    total_loss = 0.
    logged = 0
    while step < args.steps:
        indices = rng.choice(len(data), size=args.batch, p=probabilities)
        b = window_batch(data, indices, args.frames, token_width, rng, args.device, args.full_context)
        lr = args.learning_rate * min(1., (step + 1) / 30) * 0.5 ** (step / 2500)
        for group in optimizer.param_groups:
            group["lr"] = lr * group.get("scale", 1.)
        optimizer.zero_grad(set_to_none=True)
        loss, mel, wave, reconstruction = objective(system, b, max(0.05, 0.45 - step / 1400), perceptual, args.perceptual_weight,
                                                    periodicity, args.periodicity_weight)
        if speaker_features is not None:
            loss = loss + args.speaker_weight * speaker_features(wave, b["wave"], b["frame_length"] * c.hop)
        if critics is not None:
            strength = args.adversarial * min(1., (step + 1) / 300)
            loss = loss + critic_update(critics, critic_optimizer, wave, b["wave"], b["frame_length"] * c.hop,
                                        reconstruction, strength)
        loss.backward()
        if critics is not None:
            critics.requires_grad_(True)
        torch.nn.utils.clip_grad_norm_(system.parameters(), 10, error_if_nonfinite=True)
        optimizer.step()
        total_loss += float(loss.detach())
        logged += 1
        step += 1
        if step % 50 == 0 or step == args.steps:
            print(json.dumps(dict(step=step, loss=total_loss/logged, seconds=time.monotonic()-start,
                                  mel=float(mel.detach()))), flush=True)
            total_loss = logged = 0
        if step % args.save_every == 0 or step == args.steps:
            exporter(system.model, args.output / f"voice-{step:05d}.pt", step, data.annotation)
            atomic_save(dict(step=step, recipe=recipe, system=system.state_dict(), optimizer=optimizer.state_dict(),
                             critics=critics.state_dict() if critics is not None else None,
                             critic_optimizer=critic_optimizer.state_dict() if critic_optimizer is not None else None,
                             rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(),
                             metal_rng=torch.mps.get_rng_state() if args.device == "mps" else None), last)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=RUN)
    parser.add_argument("--parent", type=Path, default=RUN / "fit/last.pt")
    parser.add_argument("--allow-intermediate-over-budget", action="store_true",
                        help="Reproduce an intermediate trainer before structural pruning for deployment.")
    parser.add_argument("--source-voice", help="Initialize all style embeddings from this released voice.")
    parser.add_argument("--multirate", action="store_true",
                        help="Calibrate acoustic bottlenecks and train the subframe source-filter decoder.")
    parser.add_argument("--full-context", action="store_true",
                        help="Use full-utterance attention and prosody targets, cropping only the waveform decoder.")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--vocoder-only", action="store_true", help="Train only the harmonic and noise heads of the speech model.")
    scope.add_argument("--decoder-only", action="store_true", help="Freeze the text, duration, and prosody networks.")
    parser.add_argument("--adapt", action="store_true", help="Use separate rates for text, acoustic and style weights.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--feedforward", type=int, default=632, help="Retained units per transformer feed-forward block")
    parser.add_argument("--frames", type=int, default=192)
    parser.add_argument("--batch", type=int, default=6)
    parser.add_argument("--learning-rate", type=float, default=0.00015)
    parser.add_argument("--matched-share", type=float, help="Sampling mass for the paired six-style training scripts.")
    parser.add_argument("--adversarial", type=float, default=0., help="Critic to reconstruction gradient ratio.")
    parser.add_argument("--speaker-weight", type=float, default=0.,
                        help="Weight of the frozen speaker encoder distance on aligned excerpts.")
    parser.add_argument("--periodicity-weight", type=float, default=0., help="Weight of the pitch-lag band correlation loss.")
    parser.add_argument("--perceptual-weight", type=float, default=0.)
    parser.add_argument("--save-every", type=int, default=400)
    parser.add_argument("--device", choices=("cpu", "mps"), default="mps")
    parser.add_argument("--seed", type=int, default=1204)
    args = parser.parse_args(argv)
    if args.multirate:
        if args.allow_intermediate_over_budget:
            parser.error("Multirate training enforces the full 5M cap.")
        args.full_context = True
    if min(args.steps, args.batch, args.frames, args.save_every, args.learning_rate) <= 0:
        parser.error("steps, batch, frames, learning rate and save interval must be positive")
    if min(args.adversarial, args.perceptual_weight, args.speaker_weight, args.periodicity_weight) < 0:
        parser.error("loss weights must be nonnegative")
    if args.matched_share is not None and not 0 < args.matched_share < 1:
        parser.error("--matched-share must lie strictly between zero and one")
    return args


if __name__ == "__main__":
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fit(args)
