"""Refit the pooled network's last layer with extra weight on infrequent speech sounds."""
import fcntl
import json
from time import perf_counter

import joblib
import numpy as np
from scipy.linalg import solve
from threadpoolctl import threadpool_limits

from continue_fit import cached_examples
from pilot import fingerprint, save_json
from student import CHECKPOINT, ROOT


def train():
    parent = ROOT / "six-4m5-pooled"
    metadata = json.loads((parent / "training.json").read_text())
    path = parent / CHECKPOINT.name
    if fingerprint(path) != metadata["sha256"]:
        raise ValueError("Pooled checkpoint and training manifest differ.")
    rows, targets = cached_examples(metadata, ROOT / "features-padded-v1", ("live","student-data","six-emotions"))
    vectorizer, scaler, model = joblib.load(path)
    inputs = vectorizer.transform(rows).astype(np.float32)
    targets = scaler.transform(targets).astype(np.float32)
    _, phone, counts = np.unique([r["phone"] for r in rows], return_inverse=True, return_counts=True)
    weights = np.clip(np.sqrt(np.median(counts) / counts[phone]), .5, 3.)
    weights /= weights.mean()

    width = model.coefs_[-1].shape[0] + 1
    gram = np.zeros((width, width))
    rhs = np.zeros((width, targets.shape[1]))
    started = perf_counter()
    for start in range(0, len(rows), 512):
        section = slice(start, start + 512)
        h = inputs[section]
        for w, b in zip(model.coefs_[:-1], model.intercepts_[:-1]):
            h = np.maximum(h @ w + b, 0.)
        errors = targets[section] - (h @ model.coefs_[-1] + model.intercepts_[-1])
        design = np.column_stack((h, np.ones(len(h))))
        weighted = design.T * weights[section]
        gram += weighted @ design
        rhs += weighted @ errors
    # Shrink changes towards the original readout, with an unpenalized bias.
    ridge = .01 * len(rows)
    gram.flat[::width+1] += ridge
    gram[-1,-1] -= ridge
    delta = solve(gram, rhs, assume_a="pos")
    model.coefs_[-1] += delta[:-1].astype(model.coefs_[-1].dtype)
    model.intercepts_[-1] += delta[-1].astype(model.intercepts_[-1].dtype)
    assert np.isfinite(model.predict(inputs[:64])).all()
    folder = ROOT / "six-4m5-balanced"
    folder.mkdir(exist_ok=True)
    temporary = folder / "acoustic.tmp"
    joblib.dump((vectorizer, scaler, model), temporary, compress=3)
    temporary.replace(folder / CHECKPOINT.name)
    report = dict(matched_baseline_sha256=metadata["sha256"], sha256=fingerprint(folder/CHECKPOINT.name),
                  training_audio_ids=metadata["training_audio_ids"], phone_examples=len(rows),
                  aligned_phone_seconds=metadata["aligned_phone_seconds"], acoustic_parameters=metadata["acoustic_parameters"],
                  parameters_refit=delta.size, regularization=.01, phone_classes=len(counts),
                  optimizer_wall_seconds=round(perf_counter()-started,2))
    save_json(folder/"training.json", report)
    print("Refit",delta.size,"weights and biases on",len(rows),"phones.",flush=True)


if __name__ == "__main__":
    with (ROOT/"compute.lock").open("a") as lock, threadpool_limits(limits=2):
        fcntl.flock(lock,fcntl.LOCK_EX)
        train()
