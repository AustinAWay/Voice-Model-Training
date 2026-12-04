"""Use the training lexicon directly and predict ARPAbet for unlisted English words."""

import re
from functools import lru_cache
from pathlib import Path

from pocketsphinx import get_model_path

from student import ROOT


@lru_cache(maxsize=1)
def lexicon():
    path = Path(get_model_path()) / "en-us" / "cmudict-en-us.dict"
    with path.open(encoding="utf-8") as source:
        return dict(line.rstrip().split(" ", 1) for line in source if line.strip())


@lru_cache(maxsize=1)
def spelling_model():
    from dizione.g2p import Model

    return Model(ROOT / "tiny-voca-assets" / "phonemizer")


@lru_cache(maxsize=4096)
def pronounce(word):
    word = word.lower()
    known = lexicon().get(word)
    if known:
        return known
    phones = spelling_model().predict(word)
    if not phones:
        raise ValueError(f"Could not pronounce {word!r}.")
    return " ".join(re.sub(r"[012]$", "", phone) for phone in phones)


def normalize_text(text):
    """Keep cue markers, and expand numeric phrases before the letter-only tokenizer."""
    from dizione.normalize import Word, tokens

    fragments = re.split(r"(\[[^\]]*\])", text)
    for i in range(0, len(fragments), 2):
        # Closing quotation marks otherwise hide sentence boundaries from the acoustic reader.
        fragments[i] = re.sub(r"""(?<=[.!?;,:])["”’)]+(?=\s)""", "", fragments[i])
        if not any(c.isdigit() for c in fragments[i]):
            continue
        parts = []
        for item in tokens(fragments[i]):
            if isinstance(item, Word):
                if item.spell:
                    parts.extend(item.text)
                else:
                    parts.append(item.text)
            elif parts:
                parts[-1] += item.mark
        fragments[i] = " " + " ".join(parts) + " "
    return "".join(fragments)


def load_compact_voice(checkpoint):
    from student import load_voice

    speaker = load_voice(checkpoint, adjusted=True, pronounce=pronounce)

    def read(text):
        return speaker(normalize_text(text))

    return read
