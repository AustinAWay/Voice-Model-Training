"""Make a portable, level-matched blind comparison on development readings."""
import base64
from html import escape
from io import BytesIO
from pathlib import Path
import random
from tempfile import NamedTemporaryFile
import wave

import torch

from fit_darian_waveform_residual import aligned_conditioning
from speak_darian import load_voice, speak_text


def audio_players(waves, rate):
    # Equal RMS, with a shared peak ceiling so none of the three signals clips.
    normalized = [w.detach().float() / w.square().mean().sqrt().clamp_min(1e-8) for w in waves]
    gain = min(0.095, 0.98 / max(w.abs().max().clamp_min(1e-8).item() for w in normalized))
    players = []
    for w in normalized:
        buf = BytesIO()
        with wave.open(buf, "wb") as out:
            out.setparams((1, 2, rate, 0, "NONE", ""))
            out.writeframes((w * (gain * 32767)).round().short().numpy().astype("<i2").tobytes())
        data = base64.b64encode(buf.getvalue()).decode("ascii")
        players.append(f'<audio controls preload="none" src="data:audio/wav;base64,{data}"></audio>')
    return players


def reading_indices(rows):
    texts, styles = set(), set()
    indices = []
    for i, row in enumerate(rows):
        if row["text_hash"] in texts or row["speaker"] in styles:
            continue
        texts.add(row["text_hash"])
        styles.add(row["speaker"])
        indices.append(i)
        if len(indices) == 6:
            break
    return indices


@torch.inference_mode()
def make_page(dev, indices, baseline, candidate, seed, step):
    c = baseline.config
    order = [i % 2 for i in range(len(indices))]
    random.Random(seed).shuffle(order)
    sections, key = [], []
    for n, (i, swap) in enumerate(zip(indices, order), 1):
        row, item = dev.rows[i], dev[i]
        models = (candidate, baseline) if swap else (baseline, candidate)
        clip_seed = seed + i
        sentence = [speak_text(m, row["text"], row["speaker"], seed=clip_seed)[0] for m in models]
        hidden, f0, lengths = aligned_conditioning(baseline, item)
        noise = torch.randn(1, int(lengths[0]) * c.hop, generator=torch.Generator().manual_seed(clip_seed))
        # Use recorded boundaries, identical decoded features, F0 and noise for both vowels.
        durations = item["durations"]
        vowel_spans = durations * baseline.vowel_tokens[item["tokens"]]
        if not vowel_spans.any():
            raise ValueError(f"No aligned vowel in {row['id']}")
        phone = vowel_spans.argmax().item()
        start = int(durations[:phone].sum()) * c.hop
        end = start + int(durations[phone]) * c.hop
        vowel = [m.vocoder(hidden, f0, lengths, noise=noise)[0, start:end] for m in models]
        sections.append(f'<section><h2>Reading {n}</h2><p>{escape(row["text"])} ({escape(row["speaker"])})</p>')
        for title, clips in (("Sentence", [item["wave"], *sentence]),
                             ("Longest vowel", [item["wave"][start:end], *vowel])):
            sections.append(f"<h3>{title}</h3>")
            players = audio_players(clips, c.sample_rate)
            sections.extend(f'<label>{label} {player}</label>' for label, player in zip(("Recording", "A", "B"), players))
        sections.append("</section>")
        key.append(f"Reading {n}: learned pulse = {'A' if swap else 'B'}")
    return (f'<!doctype html><meta charset="utf-8"><title>Darian pulse comparison</title>'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            '<style>body{max-width:54rem;margin:2rem auto;padding:0 1rem;font:1rem system-ui}'
            'section{border-top:1px solid #aaa}label{display:inline-grid;max-width:100%;margin:.35rem}'
            'audio{width:15rem;max-width:100%}</style><h1>Darian pulse comparison</h1>'
            f'<p>Checkpoint {step}. For each reading, choose A, B, or a tie. Which voice sounds more like '
            'the recording on the vowel? Does it keep the speaker’s phrasing in the sentence?</p>'
            + "".join(sections) + '<details><summary>Reveal voices</summary><p>' +
            '<br>'.join(key) + '</p></details>')


def review(args, dev, parent_hash):
    if args.checkpoint:
        path = args.checkpoint
    else:
        last = args.output / "last.pt"
        if not last.exists():
            raise SystemExit("No pulse checkpoint yet. Review becomes available after the first save.")
        step = torch.load(last, map_location="cpu", weights_only=True)["step"]
        path = args.output / f"voice-{step:05d}.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("pulse_parent") != parent_hash or "pulse_shape" not in checkpoint:
        raise ValueError("The candidate must be a pulse export from this baseline.")
    base = load_voice(args.parent, args.phonemizer)
    candidate = load_voice(path, args.phonemizer)
    html = make_page(dev, reading_indices(dev.rows), base, candidate, args.seed, checkpoint["pulse_step"])
    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output / f"listening-{checkpoint['pulse_step']:05d}.html"
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=args.output, delete=False) as temp:
        temp.write(html)
    Path(temp.name).replace(target)
    print(target.resolve())
