"""Refit acoustic outputs on matched phones, optionally using voiced frames alone for pitch."""
import argparse
import fcntl
import json
from time import perf_counter

import joblib
import numpy as np
from scipy.linalg import solve
from threadpoolctl import threadpool_limits

from continue_fit import cached_examples
from pilot import fingerprint, save_json
from student import CHECKPOINT, ROOT, STEPS


def train(voiced_pitch=False):
    parent = ROOT / "six-4m5-pooled"
    metadata = json.loads((parent / "training.json").read_text())
    path = parent / CHECKPOINT.name
    if fingerprint(path) != metadata["sha256"]:
        raise ValueError("Pooled checkpoint and training manifest differ.")
    rows, targets = cached_examples(metadata, ROOT / "features-padded-v1", ("live","student-data","six-emotions"))
    vectorizer, scaler, model = joblib.load(path)
    inputs = vectorizer.transform(rows).astype(np.float32)
    frame_width = (targets.shape[1]-1)//STEPS
    pitch_columns = [frame_width*(i+1)-1 for i in range(STEPS)]
    voiced = targets[:, np.array(pitch_columns)+1] > .5
    targets = scaler.transform(targets).astype(np.float32)
    _, phone, counts = np.unique([r["phone"] for r in rows], return_inverse=True, return_counts=True)
    weights = np.clip(np.sqrt(np.median(counts) / counts[phone]), .5, 3.)
    weights /= weights.mean()

    width = model.coefs_[-1].shape[0] + 1
    groups = [(np.arange(targets.shape[1]), weights)] if not voiced_pitch else [
        (np.array([column]), voiced[:,i].astype(float)) for i,column in enumerate(pitch_columns)]
    systems = [(cols, obs_weights, np.zeros((width,width)), np.zeros((width,len(cols)))) for cols,obs_weights in groups]
    started = perf_counter()
    for start in range(0, len(rows), 512):
        section = slice(start, start + 512)
        h = inputs[section]
        for w, b in zip(model.coefs_[:-1], model.intercepts_[:-1]):
            h = np.maximum(h @ w + b, 0.)
        errors = targets[section] - (h @ model.coefs_[-1] + model.intercepts_[-1])
        design = np.column_stack((h, np.ones(len(h))))
        for cols, obs_weights, gram, rhs in systems:
            w = obs_weights[section]
            include = w > 0
            block = design[include]
            weighted = block.T * w[include]
            gram += weighted @ block
            rhs += weighted @ errors[include][:,cols]
    # Shrink changes towards the original readout, with an unpenalized bias.
    parameters_refit = 0
    for cols, obs_weights, gram, rhs in systems:
        ridge = .01 * obs_weights.sum()
        gram.flat[::width+1] += ridge
        gram[-1,-1] -= ridge
        delta = solve(gram, rhs, assume_a="pos")
        model.coefs_[-1][:,cols] += delta[:-1].astype(model.coefs_[-1].dtype)
        model.intercepts_[-1][cols] += delta[-1].astype(model.intercepts_[-1].dtype)
        parameters_refit += delta.size
    if voiced_pitch:
        model.direct_voiced_pitch_ = True
    assert np.isfinite(model.predict(inputs[:64])).all()
    folder = ROOT / ("six-4m5-voiced" if voiced_pitch else "six-4m5-balanced")
    folder.mkdir(exist_ok=True)
    temporary = folder / "acoustic.tmp"
    joblib.dump((vectorizer, scaler, model), temporary, compress=3)
    temporary.replace(folder / CHECKPOINT.name)
    report = dict(matched_baseline_sha256=metadata["sha256"], sha256=fingerprint(folder/CHECKPOINT.name),
                  training_audio_ids=metadata["training_audio_ids"], phone_examples=len(rows),
                  aligned_phone_seconds=metadata["aligned_phone_seconds"], acoustic_parameters=metadata["acoustic_parameters"],
                  parameters_refit=parameters_refit, regularization=.01, phone_classes=len(counts),
                  optimizer_wall_seconds=round(perf_counter()-started,2))
    if voiced_pitch:
        report["voiced_training_targets"] = int(voiced.sum())
    save_json(folder/"training.json", report)
    print("Refit",parameters_refit,"weights and biases on",len(rows),"phones.",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--voiced-pitch", action="store_true")
    args = parser.parse_args()
    with (ROOT/"compute.lock").open("a") as lock, threadpool_limits(limits=2):
        fcntl.flock(lock,fcntl.LOCK_EX)
        train(args.voiced_pitch)
