"""Estimate the contribution of surrounding prose to each segment's ranking."""
import json

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression

from literary_segments import bounds, examples, partitions
from train_literary_windows import scores
from train_literary_wordnet import CK, OUT, design


def passage_features(reader, passages):
    keys, segments, context = [], [], []
    for row in passages:
        text = row['text']
        for a, b in bounds(text):
            keys.append((row['id'], a, b))
            segments.append(text[a:b])
            context.append(' '.join((text[:a].strip(), text[b:].strip())).strip())
    whole, peak = scores(reader, segments)
    focus = (1-reader['weight'])*whole + reader['weight']*peak
    context_scores = reader['head'].decision_function(
        design(reader['vec'], context))
    context_scores[np.array([not t for t in context])] = 0.
    return dict(zip(keys, np.concatenate([focus, context_scores], axis=1)))


def labeled(features, rows):
    data = examples(rows)
    return np.stack([features[(r[3],r[4],r[5])] for r in data]), np.array([r[2] for r in data])


def run():
    reader = joblib.load(CK.with_name('literary-windows.joblib'))
    train, dev, _, _ = partitions()
    x, y = labeled(passage_features(reader, train), train)
    dx, dy = labeled(passage_features(reader, dev), dev)
    classes = reader['head'].classes_
    width = len(classes)
    base = dx[:, :width]
    fitted = LogisticRegression(C=.1, max_iter=500, random_state=17).fit(x[:,width:], y)
    assert np.array_equal(fitted.classes_, classes)
    assert np.isfinite(fitted.coef_).all() and np.isfinite(dx).all()
    trials = []
    winner = None
    for mode in ('segment', 'surrounding', 'learned surrounding'):
        for weight in ((0.,) if mode=='segment' else (.125,.25,.5)):
            head = None
            extra = dx[:,width:]
            if mode=='learned surrounding':
                head = fitted
                extra = head.decision_function(extra)
            correct = classes[(base + weight*extra).argmax(1)] == dy
            previous = classes[base.argmax(1)] == dy
            trial = dict(mode=mode, weight=weight, hits=int(correct.sum()),
                         gained=int((correct & ~previous).sum()), lost=int((~correct & previous).sum()))
            trials.append(trial)
            if winner is None or trial['hits'] > winner['hits']:
                winner = trial
                joblib.dump(dict(reader=reader, head=head, **trial),CK.with_name('literary-neighbors.joblib'),compress=3)
    result = dict(dev=len(dy), trials=trials, selected=winner)
    (OUT/'neighbors.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result,flush=True)


if __name__=='__main__':
    run()
