"""A 24 kHz contextual phone-to-trajectory network with a WORLD decoder."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from time import monotonic

import numpy as np
import pyworld as world
import torch
from tiny_voca.text import PHONE_IDS, SYMBOLS, phonemize, set_frontend
from torch import nn
from torch.nn import functional as F

from darian_voca import ASSETS, RUN
from pilot import fingerprint, save_json

RATE = 24000
HOP = 256
PERIOD = HOP / RATE * 1000
FFT = world.get_cheaptrick_fft_size(RATE)
BANDS = 36
AP = world.get_num_aperiodicities(RATE)
ANCHORS = 10
WIDTH = BANDS + AP + 2
OUT = RUN.parent / "darian-trajectory"
PHONE = np.array([i in PHONE_IDS for i in range(len(SYMBOLS))])
ANCHOR_POS = (np.arange(ANCHORS) + 0.5) / ANCHORS


def context(ids, stress):
    """Code the nearest phones across spaces alongside immediate punctuation and stress."""
    ids = np.asarray(ids)
    padded = np.pad(ids, 2)
    raw = np.lib.stride_tricks.sliding_window_view(padded, 5)
    index = np.arange(len(ids))
    observed = index[PHONE[ids]]
    augmented = np.pad(ids[observed], 2)
    insertion = np.searchsorted(observed, index)
    right = np.searchsorted(observed, index, side="right")
    neighbors = np.stack(
        [
            augmented[insertion],
            augmented[insertion + 1],
            augmented[right + 2],
            augmented[right + 3],
        ],
        axis=1,
    )
    spaces = ids == 3
    breaks = (ids > 0) & (ids < 17) & (ids != 3) & (ids != 4)
    boundaries = np.flatnonzero(breaks)
    boundaries = np.unique(np.r_[0, boundaries, len(ids) - 1])
    prev = boundaries[
        np.maximum(0, np.searchsorted(boundaries, index, side="right") - 1)
    ]
    following = boundaries[
        np.minimum(len(boundaries) - 1, np.searchsorted(boundaries, index))
    ]
    features = np.stack(
        [
            stress,
            spaces,
            (index - prev).clip(0, 15) / 15,
            (following - index).clip(0, 15) / 15,
            (index - prev) / np.maximum(1, following - prev),
        ],
        axis=1,
    )
    return np.column_stack(
        [raw, neighbors, ids[prev], ids[following]]
    ), features.astype("float32")


def analyze(row, root):
    data = torch.load(root / row["path"], map_location="cpu", weights_only=True)
    audio = np.ascontiguousarray(data["wave"].double().numpy())
    pitch, times = world.dio(audio, RATE, frame_period=PERIOD)
    pitch = world.stonemask(audio, pitch, times, RATE)
    spectrum = world.code_spectral_envelope(
        world.cheaptrick(audio, pitch, times, RATE), RATE, BANDS
    )
    noise = world.code_aperiodicity(world.d4c(audio, pitch, times, RATE), RATE)
    voice = pitch > 0
    pitch = (
        np.interp(times, times[voice], np.log(pitch[voice]))
        if voice.any()
        else np.full_like(times, np.log(160))
    )
    frames = np.column_stack([spectrum, noise, pitch, voice])
    durations = np.asarray(row["durations"])
    positions = (
        durations.cumsum()[:, None]
        - durations[:, None]
        + durations[:, None] * ANCHOR_POS
        - 0.5
    )
    positions = np.maximum(positions, durations.cumsum()[:, None] - durations[:, None])
    positions = np.minimum(
        positions, np.maximum(0, durations.cumsum()[:, None] - 1)
    ).clip(0, len(times) - 1)
    left = positions.astype(int)
    frac = positions - left
    targets = (
        frames[left] * (1 - frac[:, :, None])
        + frames[np.minimum(left + 1, len(times) - 1)] * frac[:, :, None]
    )
    ids, numeric = context(row["tokens"], row["stress"])
    return ids, numeric, durations.astype("float32"), targets.astype("float32")


def dataset(annotations, split, speakers):
    manifest = annotations / (split + ".jsonl")
    cache_id = hashlib.sha256(
        (fingerprint(manifest) + repr(speakers)).encode()
    ).hexdigest()
    cache = OUT / ("targets-v1-" + cache_id[:16] + ".npz")
    if cache.exists():
        with np.load(cache) as source:
            return tuple(
                torch.from_numpy(source[k])
                for k in ("ids", "numeric", "cue", "duration", "tracks")
            )
    root = Path(
        json.loads((annotations / "annotations.json").read_text())["acoustic_root"]
    )
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    columns = [[], [], [], [], []]
    for i, row in enumerate(rows):
        ids, features, duration, tracks = analyze(row, root)
        for col, item in zip(
            columns,
            (
                ids,
                features,
                np.full(len(ids), speakers.index(row["speaker"])),
                duration,
                tracks,
            ),
        ):
            col.append(item)
        if (i + 1) % 50 == 0:
            print("analyzed", split, i + 1, len(rows), flush=True)
    arrays = [np.concatenate(col) for col in columns]
    tmp = cache.with_suffix(".tmp.npz")
    np.savez(tmp, **dict(zip(("ids", "numeric", "cue", "duration", "tracks"), arrays)))
    tmp.replace(cache)
    return tuple(torch.from_numpy(col) for col in arrays)


class TrajectoryVoice(nn.Module):
    def __init__(self, speakers):
        super().__init__()
        self.speakers = tuple(speakers)
        self.phones = nn.Embedding(len(SYMBOLS), 24)
        self.style = nn.Embedding(len(speakers), 16)
        self.context = nn.Sequential(
            nn.Linear(11 * 24 + 5 + 16, 320),
            nn.LayerNorm(320),
            nn.SiLU(),
            nn.Linear(320, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
        )
        self.duration = nn.Linear(256, 2)
        self.acoustic = nn.Sequential(
            nn.Linear(257, 320),
            nn.LayerNorm(320),
            nn.SiLU(),
            nn.Linear(320, ANCHORS * WIDTH),
        )
        self.register_buffer("mean", torch.zeros(WIDTH))
        self.register_buffer("scale", torch.ones(WIDTH))

    def encode(self, ids, numeric, cue):
        x = torch.cat((self.phones(ids).flatten(1), numeric, self.style(cue)), dim=1)
        return self.context(x)

    def trajectories(self, h, duration):
        x = torch.cat((h, torch.log1p(duration[:, None]) * 0.5), dim=1)
        return self.acoustic(x).view(-1, ANCHORS, WIDTH)


def objective(model, batch):
    ids, numeric, cue, duration, tracks = batch
    active = duration > 0
    h = model.encode(ids, numeric, cue)
    timing = model.duration(h)
    duration_loss = F.smooth_l1_loss(timing[active, 0], torch.log1p(duration[active]))
    spaces = ids[:, 2] < 17
    if spaces.any():
        pause_loss = F.binary_cross_entropy_with_logits(
            timing[spaces, 1], active[spaces].float()
        )
    else:
        pause_loss = timing.new_zeros(())
    pred = model.trajectories(h[active], duration[active])
    target = (tracks[active] - model.mean) / model.scale
    voiced = tracks[active, :, -1]
    pitch_error = (pred[:, :, -2] - target[:, :, -2]).abs()
    spectral_loss = F.smooth_l1_loss(pred[:, :, :BANDS], target[:, :, :BANDS])
    noise_loss = F.smooth_l1_loss(pred[:, :, BANDS:-2], target[:, :, BANDS:-2])
    pitch_loss = (pitch_error * voiced).sum() / voiced.sum().clamp_min(1)
    voicing_loss = F.binary_cross_entropy_with_logits(pred[:, :, -1], voiced)
    return (
        spectral_loss
        + 0.1 * noise_loss
        + 0.1 * pitch_loss
        + 0.12 * voicing_loss
        + 0.4 * duration_loss
        + 0.12 * pause_loss
    )


def train(annotations, epochs, destination, context_dropout):
    start = monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    destination.mkdir(parents=True, exist_ok=True)
    speakers = tuple(
        sorted(
            {
                json.loads(line)["speaker"]
                for line in (annotations / "train.jsonl").read_text().splitlines()
            }
        )
    )
    training = dataset(annotations, "train", speakers)
    dev = dataset(annotations, "validation", speakers)
    model = TrajectoryVoice(speakers)
    tracks = training[-1][training[-2] > 0].reshape(-1, WIDTH)
    model.mean.copy_(tracks.mean(0))
    model.scale.copy_(tracks.std(0).clamp_min(0.015))
    optim = torch.optim.AdamW(model.parameters(), lr=0.0015)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optim, epochs, eta_min=0.00012
    )
    best = float("inf")
    for epoch in range(1, epochs + 1):
        for index in torch.randperm(len(training[0])).split(384):
            batch = [column[index] for column in training]
            if context_dropout:
                # Ambiguous rare trigrams should still produce a recognizable center phone.
                codes = batch[0]
                keep = torch.rand(codes.shape) >= context_dropout
                keep[:, 2] = True
                batch[0] = codes * keep
            loss = objective(model, batch)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            optim.step()
        scheduler.step()
        with torch.no_grad():
            score = float(objective(model, dev))
        if score < best:
            best = score
            tmp = destination / "reader.tmp"
            torch.save(
                {"speakers": speakers, "state": model.state_dict(), "epoch": epoch}, tmp
            )
            tmp.replace(destination / "reader.pt")
        if epoch % 5 == 0 or epoch == 1:
            print(epoch, round(score, 4), round(best, 4), flush=True)
    save_json(
        destination / "training.json",
        {
            "parameters": sum(p.numel() for p in model.parameters()),
            "train_tokens": len(training[0]),
            "train_frames": int(training[-2].sum()),
            "epochs": epochs,
            "best_validation_loss": best,
            "train_manifest_sha256": fingerprint(annotations / "train.jsonl"),
            "checkpoint_sha256": fingerprint(destination / "reader.pt"),
            "context_dropout": context_dropout,
            "elapsed_seconds": monotonic() - start,
        },
    )


def load_voice(path):
    os.environ["DIZIONE_DATA"] = str(ASSETS / "phonemizer")
    set_frontend("own")
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = TrajectoryVoice(state["speakers"])
    model.load_state_dict(state["state"])
    return model.eval()


@torch.inference_mode()
def speak(model, text, cue):
    from tiny_voca.infer import finished, sentences

    clips = []
    for piece in sentences(finished(text)):
        result = phonemize(piece)
        ids, features = context(result.ids, result.stress)
        cues = torch.full((len(ids),), model.speakers.index(cue), dtype=torch.long)
        h = model.encode(torch.from_numpy(ids), torch.from_numpy(features), cues)
        timing = model.duration(h).numpy()
        frames = np.clip(
            np.expm1(timing[:, 0].clip(0, 4.6)).round().astype(int), 0, 100
        )
        phones = PHONE[np.array(result.ids)]
        frames[phones] = np.maximum(2, frames[phones])
        frames[(~phones) & (timing[:, 1] < 0)] = 0
        curves = model.trajectories(h, torch.from_numpy(frames).float())
        tracks = (curves * model.scale + model.mean).numpy()
        tracks[:, :, -1] = torch.sigmoid(curves[:, :, -1]).numpy()
        stream = []
        for knots, n in zip(tracks, frames):
            if not n:
                continue
            pos = ((np.arange(n) + 0.5) * ANCHORS / n - 0.5).clip(0, ANCHORS - 1)
            left = pos.astype(int)
            w = pos - left
            stream.append(
                knots[left] * (1 - w[:, None])
                + knots[np.minimum(left + 1, ANCHORS - 1)] * w[:, None]
            )
        if not stream:
            continue
        tr = np.concatenate(stream)
        spec = world.decode_spectral_envelope(
            np.ascontiguousarray(tr[:, :BANDS]), RATE, FFT
        )
        ap = world.decode_aperiodicity(
            np.ascontiguousarray(tr[:, BANDS:-2].clip(-65, -0.001)), RATE, FFT
        )
        pitch = np.where(tr[:, -1] > 0.5, np.exp(tr[:, -2].clip(4, 6.3)), 0)
        clips.append(world.synthesize(pitch, spec, ap, RATE, PERIOD))
    if not clips:
        raise ValueError("Enter English text.")
    audio = np.concatenate(clips)
    return (audio / max(np.abs(audio).max() / 0.97, 1)).astype("float32")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, default=RUN / "annotations")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--context-dropout", type=float, default=0.0)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(329)
    train(args.annotations, args.epochs, args.output, args.context_dropout)
