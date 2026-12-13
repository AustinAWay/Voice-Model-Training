"""Build a local training fixture from the public comparison voices and pilot texts."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
from tiny_voca.infer import load_model, speak
from tiny_voca.losses import mel_filterbank
from tiny_voca.text import frontend_fingerprint, set_frontend

from darian_voca import ASSETS
from pilot import manifest


def prepare(checkpoint, root):
    os.environ["DIZIONE_DATA"] = str(ASSETS / "phonemizer")
    set_frontend("own")
    model = load_model(checkpoint)
    c = model.config
    if c.speakers != ("F2", "M2"):
        raise ValueError("Expected the two public comparison voices.")
    annotations = root / "annotations"
    annotations.mkdir(parents=True)
    (root / "config.json").write_text(json.dumps(c.to_dict()))
    meta = {"complete": True, "fingerprint": "synthetic-smoke", "acoustic_root": str(root.resolve())}
    bank = mel_filterbank(c.sample_rate, c.n_fft, c.n_mels)
    for split, group in [("train", "train"), ("validation", "dev")]:
        rows = []
        texts = sorted({r["transcript"] for r in manifest() if r["split"] == group})
        for i, text in enumerate(texts):
            for speaker in c.speakers:
                wave, phones, details = speak(model, text, speaker, seed=73)
                frames = len(wave) // c.hop
                prosody = model.hard_prosody(details["prosody"])[0].clone()
                prosody[:, 2] = prosody[:, 2] * c.energy_scale + c.energy_mean
                spec = torch.stft(
                    wave,
                    c.n_fft,
                    c.hop,
                    window=torch.hann_window(c.n_fft),
                    pad_mode="constant",
                    return_complex=True,
                )
                mel = (bank @ spec[:, :frames].abs().square()).clamp_min(1e-5).log().T
                key = f"{group}{i}{speaker}"
                torch.save({"wave": wave, "mel": mel, "prosody": prosody}, root / (key + ".pt"))
                rows.append(
                    {
                        "id": key,
                        "tokens": phones.ids,
                        "stress": phones.stress,
                        "speaker": speaker,
                        "frames": frames,
                        "durations": details["durations"][0].tolist(),
                        "text": text,
                        "text_hash": hashlib.sha256(text.encode()).hexdigest(),
                        "path": key + ".pt",
                        "annotation": meta["fingerprint"],
                        "frontend": frontend_fingerprint(),
                        "acoustic": c.acoustic_fingerprint,
                    }
                )
        (annotations / (split + ".jsonl")).write_text("".join(json.dumps(r) + "\n" for r in rows))
    (annotations / "annotations.json").write_text(json.dumps(meta))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    prepare(args.checkpoint, args.root)
