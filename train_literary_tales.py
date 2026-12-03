"""Test adding four-agreement narrative sentences to the locally trained reader."""
import hashlib
import json

import joblib

from literary_segments import examples, partitions
from literary_tales import training_sentences
from train_literary_segments import CK, OUT, fit, score

if __name__ == '__main__':
    train, dev, pool, test = partitions()
    extra = [(text, '', label) for text, label, _ in training_sentences(dev + test)]
    train_rows, dev_rows = examples(train), examples(dev)
    def training_rows(rows):
        # Include a true marked cue only where REMAN supplies one.
        return rows + [(r[1], '', r[2]) for r in rows] + extra
    trials = []
    for c in (.5,2.,12.):
        bundle = fit(training_rows(train_rows), False, True, c)
        trials.append(dict(C=c, correct=score(bundle,dev_rows)['correct']))
    best = max(trials, key=lambda r:r['correct'])
    bundle = fit(training_rows(examples(pool)), False, True, best['C'])
    path = CK.with_name('literary-tales.joblib')
    joblib.dump(bundle, path, compress=3)
    report = dict(extra_sentences=len(extra), dev=len(dev_rows), trials=trials, chosen=best,
                  test=score(joblib.load(path),examples(test)),
                  checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (OUT/'tales.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)
