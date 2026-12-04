"""Compare fixed checkpoints on the same aligned development phone targets."""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from pilot import OUTPUT, fingerprint
from student import examples


def compare(paths):
    live = OUTPUT / "live"
    rows = json.loads((live / "manifest.json").read_text())["scripts"]
    features, targets, skipped = [], [], []
    for row in rows:
        if row["split"] != "dev":
            continue
        try:
            x, y = examples(row, live / (row["id"] + ".wav"), edge_padding=True)
        except (RuntimeError, ValueError):
            skipped.append(row["id"])
            continue
        features.extend(x)
        targets.append(y)
    scores = {}
    for path in paths:
        vectorizer, scaler, model = joblib.load(path)
        error = model.predict(vectorizer.transform(features)) - scaler.transform(np.vstack(targets))
        scores[path.stem] = dict(sha256=fingerprint(path), standardized_mse=float(np.mean(error ** 2)))
    return dict(dev_phones=len(features), skipped=skipped, scores=scores)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        print(json.dumps(compare([Path(arg) for arg in sys.argv[1:]]), indent=2))
