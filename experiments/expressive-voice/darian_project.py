"""Run Darian speech and spelling weights from the verified project export only."""

import hashlib
import io
import json
import os
import random
import tempfile
from copy import deepcopy
from pathlib import Path

import dizione
import torch
from dizione.convert import from_text
from dizione.engine import Phonemizer
from dizione.symbols import VOWEL_SET
from tiny_voca.config import Config
from tiny_voca.infer import speak_text
from tiny_voca.model import TinyVoca
from tiny_voca.text import phonemize, set_frontend

from calibrate_multirate import calibrate
from darian_detail import DetailFilter
from darian_pronunciation import LetterPhones
from darian_pulse import smooth_oscillator_pitch

HERE = Path(__file__).resolve().parent
DIRECT = json.loads((HERE / "darian-direct-renderer-result.json").read_text())["direct"]
LEXICON = "3fc930345c6b3cabc533981c4b212fa309eec83913fcdbd42919338270d64b06"


def verified(data, expected, label):
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Wrong {label}. Use the Darian direct bundle from the project.")
    return data


class ProjectDictionary(Phonemizer):
    def __init__(self, lexicon, phones):
        # Use dictionary entries and deterministic text rules. No supplied
        # statistical alignments, homograph coefficients or spelling weights.
        if os.environ.get("DIZIONE_OVERRIDES"):
            raise ValueError("Disable pronunciation overrides for project-only comparisons.")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "lexicon.tsv").write_bytes(verified(lexicon.read_bytes(), LEXICON, "lexicon"))
            (root / "align.json").write_text("{}")
            super().__init__(root)
        self.phones = phones

    def guess(self, word):
        predicted = from_text(" ".join(self.phones.pronounce(word)))
        return predicted if any(p in VOWEL_SET for p, _ in predicted) else self.spell(word)


def project_models(data, lexicon):
    state = torch.load(io.BytesIO(verified(data, DIRECT, "voice.pt")), weights_only=True, map_location="cpu")
    if state.get("renderer") != "direct":
        raise ValueError("Expected a standalone direct voice.")
    model = TinyVoca(Config.from_dict(state["config"]))
    model.load_state_dict(state["speech"], strict=True)
    phones = LetterPhones(state["phones"])
    phones.load_state_dict(state["pronunciation"], strict=True)
    dizione._default = ProjectDictionary(lexicon, phones.eval())
    set_frontend("own")
    return model.eval(), phones


class Texture(DetailFilter):
    """Apply the project's measured spectral corrections and local pitch smoothing."""

    def __init__(self, source):
        super().__init__(source, source.config.sample_rate)
        profile = json.loads((HERE / "darian-wave-detail-result.json").read_text())["training"]
        self.strength = profile["pitch_smoothing"]
        with torch.no_grad():
            self.scales.copy_(torch.tensor(profile["detail"]))

    def forward(self, hidden, f0, lengths, noise=None, phase=None):
        pitch = smooth_oscillator_pitch(f0, lengths, self.strength, self.source.config)
        return super().forward(hidden, pitch, lengths, noise, phase)


def calibration_rows(styles):
    # Same original-script training split as six_emotions.scripts.
    lines = (HERE / "six-emotion-lines.txt").read_text().splitlines()
    random.Random(613).shuffle(lines)
    for i, line in enumerate(lines[:24]):
        phones = phonemize(line)
        for j in range(3):
            yield {
                "tokens": phones.ids,
                "stress": phones.stress,
                "speaker": styles[(3 * i + j) % len(styles)],
            }


def count(model):
    return sum(p.numel() for p in model.parameters())


class Comparison:
    def __init__(self, original, phones, candidate):
        if original.config != candidate.config:
            raise ValueError("Incompatible style or acoustic configuration.")
        self.models = {"compact": candidate.eval(), "original": original.eval()}
        self.styles = original.config.speakers
        self.counts = {key: count(model) + count(phones) for key, model in self.models.items()}
        if isinstance(candidate.vocoder, Texture):
            self.counts["compact"] += 1
        if max(self.counts.values()) > 5_000_000:
            raise ValueError("Model exceeds the total 5M learned-value limit.")

    @classmethod
    def from_bundle(cls, data, lexicon):
        original, phones = project_models(data, lexicon)
        compact = calibrate(deepcopy(original), calibration_rows(original.config.speakers))
        # No subframe training data in a single export. Remove the zero-initialized
        # branch entirely instead of charging parameters for an inactive head.
        compact.vocoder = Texture(deepcopy(original.vocoder))
        return cls(original, phones, compact)

    @torch.inference_mode()
    def say(self, text, style, mode):
        if (
            not isinstance(text, str)
            or not text.strip()
            or len(text) > 500
            or not any(c.isalnum() and c.isascii() for c in text)
        ):
            raise ValueError("Enter up to 500 characters of English text.")
        if style not in self.styles or mode not in ("compact", "original"):
            raise ValueError("Choose a listed style and model.")
        wave, _ = speak_text(self.models[mode], text.strip(), style, seed=73, peak=None)
        if wave.numel() < 480 or not torch.isfinite(wave).all() or wave.abs().max() < 1e-7:
            raise ValueError("Unable to speak this script.")
        return wave
