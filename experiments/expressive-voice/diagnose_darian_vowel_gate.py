"""Matched oracle interventions isolate what measurement is missing from the text path."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from check_private_darian import scoring
from darian_listening_gate import describe, distances, vowel_frames
from darian_voice import Voice
from darian_vowel_mask import vowel_mask
from fit_darian_texture_probe import load_probe


@torch.inference_mode()
def run(base, out):
    voice = Voice(base / "student/darian-vowel-resynthesis/bundle")
    model = voice.model
    corpus = base / "student/darian-tiny-voca-wide"
    scale, threshold, _ = scoring(out)
    probe = load_probe(out / "probe.pt")
    rows = []
    for line in (corpus / "annotations/validation.jsonl").read_text().splitlines():
        row = json.loads(line)
        data = torch.load(corpus / "features" / row["path"], weights_only=True)
        t, s, d = [torch.tensor(row[k]) for k in ("tokens", "stress", "durations")]
        sp = torch.tensor([model.config.speakers.index(row["speaker"])])

        def generate():
            with patch.object(model, "predict_durations", return_value=d[None]):
                return model.synthesize(t[None], s[None], torch.tensor([len(t)]), sp)[
                    0
                ][0]

        base_wave = generate()
        ref = data["wave"]
        mask = vowel_mask(row)
        ref = ref * (base_wave * mask).norm() / (ref * mask).norm()
        ref_rep = describe(ref.numpy())
        ix = vowel_frames(row, len(ref_rep["shape"]))
        window = torch.hann_window(1024)

        def spec(x):
            return torch.stft(
                x, 1024, 256, window=window, pad_mode="constant", return_complex=True
            )

        def inverse(mag, ph):
            return torch.istft(
                torch.polar(mag, ph), 1024, 256, window=window, length=len(ref)
            )

        a, b = spec(base_wave), spec(ref)
        # Pitch-only control uses the project's measured period where voiced.
        voiced = torch.where(data["prosody"][:, 1] > 0.5)[0]
        realhz = 200 * data["prosody"][:, 0].exp()
        if len(voiced):
            realhz = torch.tensor(
                np.interp(
                    np.arange(len(realhz)), voiced.numpy(), realhz[voiced].numpy()
                ),
                dtype=torch.float32,
            )
        orig = model.frequency
        with patch.object(
            model,
            "frequency",
            side_effect=lambda p: realhz[None] if len(voiced) else orig(p),
        ):
            pitch = generate()
        alternatives = {
            "text": base_wave,
            "source-pitch": pitch,
            "source-magnitude": inverse(b.abs(), a.angle()),
            "source-phase": inverse(a.abs(), b.angle()),
            "recorded-vowels": ref,
        }
        values = {}
        for name, part in alternatives.items():
            wave = torch.lerp(base_wave, part, mask)
            assert torch.equal(wave[mask == 0], base_wave[mask == 0])
            rep = describe(wave.numpy())
            val = float((distances(ref_rep, rep, ix, True) / scale).mean())
            cls = probe(rep, ix)
            values[name] = [val, cls, bool(val <= threshold)]
        rows.append(values)
    means = {
        name: np.mean([r[name] for r in rows], 0).tolist() for name in alternatives
    }
    (out / "oracle.json").write_text(
        json.dumps(dict(means=means, rows=rows), indent=2) + "\n"
    )
    print(means)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    run(a.base, a.out)
