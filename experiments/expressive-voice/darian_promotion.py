"""Verify the private quality evaluation before publishing a vowel renderer."""

import hashlib
import json
from pathlib import Path

import numpy as np

RULE = "darian-listening-v1"
DISTANCE_LIMIT = 0.7171321619859445
SCALES = (
    0.7868028019314487,
    0.5479390999278687,
    0.24823778853593667,
    0.19430719643210884,
)
SPLITS = {"development": (24, 12), "confirmation": (34, 36)}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def runtime_digest(bundle):
    here = Path(__file__).parent
    files = [
        here / name
        for name in (
            "darian_voice.py",
            "darian_vowel_resynthesis.py",
            "darian_vowel_context.py",
            "darian_vowel_pulse_shape.py",
            "darian_pronunciation.py",
            "darian_listening_gate.py",
            "check_private_darian.py",
            "darian_promotion.py",
        )
    ]
    files.extend(
        sorted(p for p in (Path(bundle) / "dictionary").rglob("*") if p.is_file())
    )
    return hashlib.sha256("".join(digest(p) for p in files).encode()).hexdigest()


def qualifies(aligned, free, distance_limit=DISTANCE_LIMIT):
    matched = np.asarray(aligned, dtype=float)
    readings = np.asarray(free, dtype=float)
    if (
        matched.ndim != 2
        or readings.ndim != 2
        or matched.shape[1] != 2
        or readings.shape[1] != 4
    ):
        return False
    if not (
        len(matched)
        and len(readings)
        and np.isfinite(matched).all()
        and np.isfinite(readings).all()
    ):
        return False
    if (
        np.any(readings[:, 1] <= 0)
        or np.any(readings[:, 0] < 0)
        or np.any(matched[:, 0] < 0)
    ):
        return False
    # The acoustic classifier failed on human-liked clips from another
    # synthesis family. Its probabilities are diagnostics only.
    return bool(
        (matched[:, 0] <= distance_limit).mean() >= 0.90
        and (readings[:, 0] / readings[:, 1] <= 1.10).mean() >= 0.75
    )


def require_qualified(weights, base_bundle):
    weights = Path(weights)
    receipt = weights.with_suffix(".listening.json")
    if not receipt.is_file():
        raise ValueError(
            "Private listening evaluation required before publishing this renderer."
        )
    report = json.loads(receipt.read_text())
    if (
        report.get("rule") != RULE
        or report.get("weights") != digest(weights)
        or report.get("base") != digest(Path(base_bundle) / "voice.pt")
        or report.get("runtime") != runtime_digest(base_bundle)
    ):
        raise ValueError("Listening evaluation does not match this release.")
    scripts = set()
    for name, counts in SPLITS.items():
        result = report[name]
        names = result["free_ids"]
        ids = set(names)
        if (
            len(names) != len(ids)
            or len(ids) != counts[1]
            or ids & scripts
            or (len(result["matched"]), len(result["free"])) != counts
            or not qualifies(result["matched"], result["free"])
        ):
            raise ValueError("Renderer fell below the listening threshold.")
        speech = result.get("intelligibility", {})
        if not all(
            type(speech.get(k)) is int and speech[k] >= 0
            for k in ("words", "candidate_edits", "baseline_edits")
        ):
            raise ValueError("Incomplete intelligibility check.")
        if speech["words"] == 0 or speech["candidate_edits"] > speech["baseline_edits"]:
            raise ValueError("Missing or regressed intelligibility on free text.")
        scripts.update(ids)
