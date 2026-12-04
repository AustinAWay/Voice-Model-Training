"""Train a compact acoustic MLP with an auxiliary phone recognition loss."""

import argparse
import json
from pathlib import Path
from time import monotonic

import joblib
import numpy as np
import torch
from sklearn.feature_extraction import DictVectorizer
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F

from continue_fit import cached_examples
from pilot import fingerprint, save_json
from six_emotions import CUES
from student import ROOT, STEPS

SOURCE = ROOT / "six-4m5-pooled"


def train(destination, epochs, recognition_weight):
    start = monotonic()
    destination.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((SOURCE / "training.json").read_text())
    features, tracks = cached_examples(
        metadata, ROOT / "features-padded-v1", ("live", "student-data", "six-emotions")
    )
    for row in features:
        if row["cue"] not in CUES:
            row.pop("cue")
    vec = DictVectorizer(sparse=False, dtype=np.float32)
    inputs = torch.from_numpy(vec.fit_transform(features))
    scaler = StandardScaler()
    targets = torch.from_numpy(scaler.fit_transform(tracks).astype("float32"))
    phones, indexes = np.unique([row["phone"] for row in features], return_inverse=True)
    phone_ids = torch.from_numpy(indexes)
    # A phone recognizer sees only the spectral envelope and aperiodicity.
    # Hiding timing, pitch and voicing prevents the auxiliary loss from trading
    # natural delivery for a more easily classified pitch contour.
    acoustic_dim = (targets.shape[1] - 1) // STEPS
    cols = [
        1 + t * acoustic_dim + i for t in range(STEPS) for i in range(acoustic_dim - 2)
    ]
    classifier = nn.Sequential(
        nn.Linear(len(cols), 256),
        nn.ReLU(),
        nn.Dropout(0.18),
        nn.Linear(256, 192),
        nn.ReLU(),
        nn.Linear(192, len(phones)),
    )
    optimizer = torch.optim.AdamW(classifier.parameters(), lr=0.001)
    for _ in range(16 if recognition_weight else 0):
        for batch in torch.randperm(len(inputs)).split(384):
            error = F.cross_entropy(
                classifier(targets[batch][:, cols]),
                phone_ids[batch],
                label_smoothing=0.04,
            )
            optimizer.zero_grad(set_to_none=True)
            error.backward()
            optimizer.step()
    classifier.eval().requires_grad_(False)
    net = nn.Sequential(
        nn.Linear(inputs.shape[1], 512),
        nn.ReLU(),
        nn.Linear(512, 512),
        nn.ReLU(),
        nn.Linear(512, targets.shape[1]),
    )
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.0015)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, epochs, eta_min=0.00015
    )
    for epoch in range(epochs):
        for indices in torch.randperm(len(inputs)).split(384):
            predicted = net(inputs[indices])
            loss = F.mse_loss(predicted, targets[indices])
            if recognition_weight:
                loss = loss + recognition_weight * F.cross_entropy(
                    classifier(predicted[:, cols]), phone_ids[indices]
                )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        scheduler.step()
        if (epoch + 1) % 10 == 0:
            print(epoch + 1, round(loss.item(), 4), flush=True)
    fitted = MLPRegressor(hidden_layer_sizes=(512, 512))
    fitted.coefs_ = [
        layer.weight.detach().numpy().T.copy()
        for layer in net
        if isinstance(layer, nn.Linear)
    ]
    fitted.intercepts_ = [
        layer.bias.detach().numpy().copy()
        for layer in net
        if isinstance(layer, nn.Linear)
    ]
    fitted.n_layers_ = len(fitted.coefs_) + 1
    fitted.n_outputs_ = targets.shape[1]
    fitted.n_features_in_ = inputs.shape[1]
    fitted.out_activation_ = "identity"
    with torch.inference_mode():
        np.testing.assert_allclose(
            fitted.predict(inputs[:64].numpy()),
            net(inputs[:64]).numpy(),
            rtol=1e-4,
            atol=2e-6,
        )
    temp = destination / "acoustic.tmp"
    joblib.dump((vec, scaler, fitted), temp, compress=3)
    temp.replace(destination / "acoustic.joblib")
    report = {
        "training_audio_ids": metadata["training_audio_ids"],
        "source_manifest_sha256": fingerprint(SOURCE / "training.json"),
        "phone_examples": len(inputs),
        "aligned_phone_seconds": metadata["aligned_phone_seconds"],
        "acoustic_parameters": sum(x.numel() for x in net.parameters()),
        "classifier_training_only_parameters": sum(
            x.numel() for x in classifier.parameters()
        ),
        "recognition_weight": recognition_weight,
        "epochs": epochs,
        "elapsed_seconds": monotonic() - start,
        "sha256": fingerprint(destination / "acoustic.joblib"),
    }
    save_json(destination / "training.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "contrastive-phone")
    parser.add_argument("--epochs", type=int, default=42)
    parser.add_argument("--recognition-weight", type=float, default=0.18)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(76)
    train(args.output, args.epochs, args.recognition_weight)
