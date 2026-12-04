"""Measure development accuracy by whether the marked cue occurred in fitting cues."""
import argparse
import hashlib
import json
import re
from collections import defaultdict

import joblib

from literary_segments import examples, partitions
from train_literary_windows import scores
from train_literary_wordnet import CK, OUT


def normalize(text):
    return ' '.join(re.findall(r"\w+", text.casefold()))


def run(model_name='windows'):
    train, dev, _, _ = partitions()
    fitted = {normalize(row[1]) for row in examples(train)}
    rows = examples(dev)
    path = CK.with_name(f'literary-{model_name}.joblib')
    reader = joblib.load(path)
    whole, peak = scores(reader, [r[0] for r in rows])
    logits = whole if model_name=='windows' else whole+peak
    predictions = reader['head'].classes_[logits.argmax(1)]
    groups = defaultdict(lambda: dict(correct=0, total=0))
    for row, prediction in zip(rows, predictions):
        key = 'seen_training_cue' if normalize(row[1]) in fitted else 'unseen_training_cue'
        groups[key]['correct'] += int(prediction == row[2])
        groups[key]['total'] += 1
    assert sum(g['total'] for g in groups.values()) == 118
    hits = sum(g['correct'] for g in groups.values())
    if model_name=='windows':
        assert hits==68
        report,path_out=groups,OUT/'cue-coverage.json'
    else:
        trials=json.loads((OUT/f'{model_name}.json').read_text())['trials']
        assert hits==max(r['hits'] for r in trials)
        report=dict(dev=len(rows),hits=hits,coverage=dict(groups),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        path_out=OUT/f'{model_name}-replay.json'
    path_out.write_text(json.dumps(report, indent=2)+'\n')
    print(dict(report))


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',choices=('windows','affect','nrc'),default='windows')
    run(parser.parse_args().model)
