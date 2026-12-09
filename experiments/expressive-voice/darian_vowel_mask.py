import torch
from tiny_voca.data import VOWEL_IDS


def vowel_mask(row):
    # Ramp inside each annotated vowel so other phones remain bit-identical.
    chunks = []
    for token, frames in zip(row['tokens'], row['durations'], strict=True):
        n = frames * 256
        t = torch.arange(n)
        distance = torch.minimum(t, n - 1 - t).clamp(0, 144) / 144
        chunks.append((0.5 - 0.5 * (torch.pi * distance).cos()) if token in VOWEL_IDS else torch.zeros(n))
    return torch.cat(chunks)
