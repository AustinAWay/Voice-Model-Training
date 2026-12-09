"""Learn phase relative to a local pulse, then align overlapping frames at synthesis."""
import argparse
import fcntl
import html
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from darian_phase_clock import PhaseClockDecoder
from render_compact_decoder import sha, write_wave

FFT, HOP = 1024, 256


class PulsePhase(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Linear(400, 256), nn.LayerNorm(256), nn.GELU(),
                         nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 1026))

    def forward(self, features):
        xy = super().forward(features).reshape(-1, 513, 2)
        return torch.view_as_complex(F.normalize(xy, dim=-1).contiguous())


def context(mel):
    extended = F.pad(mel.T[None], (2, 3), mode="replicate")[0]
    return ((extended.unfold(1, 5, 1).permute(1, 2, 0).flatten(1) + 5) / 5)


def targets(wave, window):
    spectrum = torch.stft(wave, FFT, HOP, window=window, pad_mode="constant",
                          return_complex=True).T.contiguous()
    low = spectrum.clone()
    low[:, 40:] = 0
    pulses = torch.fft.irfft(low)[:, 384:641]
    offsets = pulses.argmax(1) - 128
    rotation = 2 * torch.pi / FFT * offsets[:, None] * torch.arange(513)
    return torch.polar(torch.ones_like(rotation), spectrum.angle() + rotation), spectrum.abs()


def join_frames(magnitude, direction):
    """Select a circular shift maximizing correlation with the existing overlap."""
    grains = torch.fft.irfft(magnitude * direction).detach().numpy()
    window = np.hanning(FFT + 1)[:-1]
    signal = np.zeros((len(grains) - 1) * HOP + FFT)
    weights = np.zeros_like(signal)
    shifts = np.arange(-128, 129)
    for i, grain in enumerate(grains):
        section = slice(i * HOP, i * HOP + FFT)
        prior = signal[section]
        # Penalize excess candidate energy where the two estimates overlap.
        cross = np.fft.irfft(np.fft.rfft(prior * window) * np.fft.rfft(grain).conj())
        energy = np.fft.irfft(np.fft.rfft(weights[section]) * np.fft.rfft(grain**2).conj())
        shift = shifts[np.argmax((2 * cross - energy)[shifts])] if i else 0
        signal[section] += np.roll(grain, shift) * window
        weights[section] += window**2
    return torch.from_numpy((signal / np.maximum(weights, 1e-9))[512:-512].copy()).float()


def spectral_error(wave, target):
    scores = []
    for size in [256, 512, 1024, 2048]:
        def magnitude(x):
            return torch.stft(x.flatten(), size, size // 4, window=torch.hann_window(size),
                              return_complex=True).abs()
        a, b = magnitude(wave), magnitude(target)
        scores.append(float((a-b).norm() / b.norm()))
    return sum(scores) / len(scores)


def fit(rows, corpus, steps):
    torch.manual_seed(901)
    model = PulsePhase()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    features, directions, weights = [], [], []
    for row in rows:
        data = torch.load(corpus / "features" / row["path"], weights_only=True)
        direction, amplitude = targets(data["wave"].flatten(), torch.hann_window(FFT))
        features.append(context(data["mel"]).half())
        directions.append(torch.view_as_real(direction).half())
        weights.append(amplitude.half())
    x, y, w = map(torch.cat, (features, directions, weights))
    del features, directions, weights
    for step in range(steps):
        ids = torch.randint(len(x), (96,))
        pred = model(x[ids].float())
        target = torch.view_as_complex(y[ids].float())
        mass = w[ids].float()
        loss = ((pred - target).abs().square() * mass).sum() / mass.sum().clamp_min(1e-6)
        if not loss.isfinite():
            raise ValueError("Phase training diverged")
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval()


def run(base, name):
    torch.set_num_threads(2)
    student = base / "student"
    corpus = student / "darian-tiny-voca-wide"
    audition = base / "vocos-audition-20261207"
    prev = audition / "phase-training-repair-20261209"
    out = student / name
    page = audition / name
    out.mkdir()
    page.mkdir()
    manifest = json.loads((prev / "manifest.json").read_text())
    def rows(split):
        return [json.loads(s) for s in (corpus/"annotations"/(split+".jsonl")).read_text().splitlines()]
    train, val = rows("train"), rows("validation")
    assert not {r["text_hash"] for r in train}.intersection(r["text_hash"] for r in val)
    saved = torch.load(student/"phase-perceptual-repair-20261209/decoder.pt", weights_only=True)
    old = PhaseClockDecoder(**saved["config"]).eval()
    old.load_state_dict(saved["model"])
    # Uniform sample of recordings, fixed before training and evaluation.
    selected = np.random.default_rng(901).permutation(len(train))[:240].tolist()
    training = [train[i] for i in selected]
    probe = fit(training[:1], corpus, 800)
    with torch.no_grad():
        d = torch.load(corpus/"features"/training[0]["path"], weights_only=True)
        direction, mass = targets(d["wave"].flatten(), old.window)
        def phase_error(p):
            return float(((p-direction).abs().square()*mass).sum()/mass.sum())
        torch.manual_seed(901)
        initial = phase_error(PulsePhase()(context(d["mel"])))
        fitted = phase_error(probe(context(d["mel"])))
        print("same-line initial and fitted", initial, fitted, flush=True)
        assert fitted < initial * .5, "Single-line fit failed"
    model = fit(training, corpus, 3600)
    torch.save(dict(phase=model.state_dict(), magnitude=old.magnitude.state_dict(),
                    magnitude_config=saved["config"]["magnitude_config"]), out/"decoder.pt")
    result = dict(seed=901, steps=3600, training_ids=[r["id"] for r in training],
                  single_line=dict(id=training[0]["id"], steps=800, initial=initial, fitted=fitted),
                  parameters=sum(p.numel() for m in (model,old.magnitude) for p in m.parameters()),
                  checkpoint_sha256=sha(out/"decoder.pt"), rows=[])
    clips = {r["annotation_id"]: i for i,r in enumerate(manifest["items"],1)}
    body = []
    with torch.no_grad():
        for row in val:
            d = torch.load(corpus/"features"/row["path"], weights_only=True)
            mel = d["mel"]
            mag, old_phase = old.spectra(mel[None])
            ref = torch.stft(d["wave"].flatten(), FFT, HOP, window=old.window,
                             pad_mode="constant", return_complex=True)
            target = old.render(mag, ref.angle()[None]).flatten()
            baseline = old.render(mag, old_phase).flatten()
            candidate = join_frames(mag[0].T.exp(), model(context(mel)))
            assert torch.isfinite(candidate).all() and candidate.shape == target.shape
            result["rows"].append(dict(id=row["id"], F=spectral_error(baseline,target),
                                       G=spectral_error(candidate,target)))
            if row["id"] in clips:
                i = clips[row["id"]]
                write_wave(candidate, page/f"{i}-G.wav")
                for key in ("P","F"):
                    source = prev/f"{i}-{key}.wav"
                    assert sha(source)==manifest["items"][i-1]["clips"][key]["sha256"]
                    shutil.copyfile(source,page/source.name)
                body.append((i, f'<h2>Line {i}</h2><p>{html.escape(row["text"])}</p>' +
                    ''.join(f'<p>{i}{k} · {label}<br><audio controls src="{i}-{k}.wav"></audio></p>'
                    for k,label in [("G","New decoder"),("F","Previous decoder"),("P","Recording-phase reference")])))
    result["mean_spectral_error"] = {k:float(np.mean([r[k] for r in result["rows"]])) for k in ("F","G")}
    result["status"] = "awaiting_listening"
    (out/"result.json").write_text(json.dumps(result,indent=2)+"\n")
    (page/"index.html").write_text('<meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Phase listening test</title><main style="max-width:42rem;margin:3rem auto;font:18px system-ui"><h1>Phase listening test</h1><p>All three use features from the same recording. G predicts pulse-aligned phase and joins overlapping frames.</p>'+''.join(s for _,s in sorted(body))+'</main>')
    print(result["mean_spectral_error"],flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("name")
    args = parser.parse_args()
    with (args.base/"student/compute.lock").open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.base,args.name)
