"""Fit the spectral readout's global variance on aligned training trajectories."""

import argparse
import json
from time import monotonic

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from continue_fit import cached_examples
from pilot import fingerprint, save_json
from student import BANDS, ROOT, STEPS


def fit(source, destination, strength):
    started = monotonic()
    if source.resolve() == destination.resolve():
        raise ValueError("Choose a new output directory for the calibrated model.")
    metadata = json.loads((source / "training.json").read_text())
    checkpoint = source / "acoustic.joblib"
    if fingerprint(checkpoint) != metadata["sha256"]:
        raise ValueError("Source checkpoint differs from its training record.")
    vectorizer, scaler, network = joblib.load(checkpoint)
    rows, targets = cached_examples(
        metadata, ROOT / "features-padded-v1", ("live", "student-data", "six-emotions")
    )
    x = vectorizer.transform(rows)
    predictions = np.concatenate(
        [network.predict(x[i : i + 512]) for i in range(0, len(x), 512)]
    )
    # Synthesis minimizes frame errors, which reduces the variance of the
    # estimated cepstrum. Fit one gain per coefficient across phone positions.
    width = (targets.shape[1] - 1) // STEPS
    actual = targets[:, 1:].reshape(-1, width)[:, 1:BANDS]
    predicted = scaler.inverse_transform(predictions)[:, 1:].reshape(-1, width)[
        :, 1:BANDS
    ]
    gains = (actual.std(axis=0) / predicted.std(axis=0).clip(1e-8)) ** strength
    columns = np.concatenate(
        [1 + i * width + np.arange(1, BANDS) for i in range(STEPS)]
    )
    gain = np.tile(gains, STEPS)
    center = predictions[:, columns].mean(0)
    network.coefs_[-1][:, columns] *= gain
    network.intercepts_[-1][columns] = (
        gain * network.intercepts_[-1][columns] + (1 - gain) * center
    )
    destination.mkdir(parents=True, exist_ok=True)
    tmp = destination / "acoustic.tmp"
    joblib.dump((vectorizer, scaler, network), tmp, compress=3)
    path = destination / "acoustic.joblib"
    tmp.replace(path)
    digest = fingerprint(path)
    profile = json.loads((source / "prosody.json").read_text())
    if profile["checkpoint"] != fingerprint(checkpoint):
        raise ValueError("Source prosody profile and checkpoint differ.")
    profile["checkpoint"] = digest
    save_json(destination / "prosody.json", profile)
    save_json(
        destination / "training.json",
        {
            **metadata,
            "sha256": digest,
            "source_sha256": fingerprint(checkpoint),
            "variance_strength": strength,
            "cepstral_gains": gains.tolist(),
            "calibration_seconds": monotonic() - started,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("output")
    parser.add_argument("--strength", type=float, default=0.5)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        fit(ROOT / args.source, ROOT / args.output, args.strength)
