"""Measure development accuracy by whether the marked cue occurred in fitting cues."""
import json
import re
from collections import defaultdict

import joblib

from literary_segments import examples, partitions
from train_literary_windows import scores
from train_literary_wordnet import CK, OUT


def normalize(text):
    return ' '.join(re.findall(r"\w+", text.casefold()))


def run():
    train, dev, _, _ = partitions()
    fitted = {normalize(row[1]) for row in examples(train)}
    rows = examples(dev)
    reader = joblib.load(CK.with_name('literary-windows.joblib'))
    whole, _ = scores(reader, [r[0] for r in rows])
    predictions = reader['head'].classes_[whole.argmax(1)]
    groups = defaultdict(lambda: dict(correct=0, total=0))
    for row, prediction in zip(rows, predictions):
        key = 'seen_training_cue' if normalize(row[1]) in fitted else 'unseen_training_cue'
        groups[key]['correct'] += int(prediction == row[2])
        groups[key]['total'] += 1
    assert sum(g['total'] for g in groups.values()) == 118
    assert sum(g['correct'] for g in groups.values()) == 68
    (OUT/'cue-coverage.json').write_text(json.dumps(groups, indent=2)+'\n')
    print(dict(groups))


if __name__ == '__main__':
    run()
