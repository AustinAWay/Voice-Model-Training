"""Compare local context and frozen open-reader features on development authors."""
import hashlib
import json

import joblib
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dialogue_v5_open import open_scores
from literary_segments import LABELS, examples, partitions
from train_literary_segments import OUT, ROOT, emotion_features

CK = ROOT / 'models/literary-context.joblib'


def inputs(rows):
    by_id = {r['id']: r['text'] for r in rows}
    items, labels = [], []
    for segment, _, label, doc, start, end in examples(rows):
        text = by_id[doc]
        before = text[:start].split()[-18:]
        after = text[end:].split()[:18]
        items.append((segment, ' '.join([*before, segment, *after])))
        labels.append(label)
    return items, np.asarray(labels)


def extract(items):
    texts = list(dict.fromkeys(t for item in items for t in item))
    index = {t: i for i, t in enumerate(texts)}
    features = {'own': np.asarray([emotion_features(t) for t in texts])}
    for name in ('goemotions', 'hartmann'):
        features[name] = open_scores([(0, texts, None)], name, batch_size=1)
    return {name: matrix[[[index[t] for t in item] for item in items]]
            for name, matrix in features.items()}


def design(features, names, context):
    return csr_matrix(np.hstack([features[name][:, :2 if context else 1].reshape(len(features[name]), -1)
                      for name in names]))


def run():
    tr, dv, pool, test = partitions()
    items, y = inputs(tr)
    dev_items, dy = inputs(dv)
    train = extract(items + dev_items)
    trials = []
    for names in [('own',), ('goemotions','hartmann'), ('own','goemotions','hartmann')]:
        for context in (False, True):
            x = design(train, names, context)
            for c in (.01, .1, 1.):
                head = make_pipeline(StandardScaler(with_mean=False), LogisticRegression(solver='liblinear', C=c, max_iter=500))
                head.fit(x[:len(y)], y)
                correct = int(sum(head.predict(x[len(y):]) == dy))
                trials.append(dict(names=names, context=context, C=c, correct=correct))
    best = max(trials, key=lambda r: r['correct'])
    print('Selected on development', best, flush=True)
    items, y = inputs(pool)
    test_items, ty = inputs(test)
    features = extract(items + test_items)
    x = design(features, best['names'], best['context'])
    head = make_pipeline(StandardScaler(with_mean=False), LogisticRegression(solver='liblinear', C=best['C'], max_iter=500))
    head.fit(x[:len(y)], y)
    joblib.dump(dict(head=head, options=best), CK)
    predictions = joblib.load(CK)['head'].predict(x[len(y):])
    report = dict(trials=trials, selected=best, dev=len(dy), train=len(y),
                  test=dict(correct=int(sum(predictions == ty)), total=len(ty),
                            confusion=confusion_matrix(ty, predictions, labels=LABELS).tolist()),
                  labels=LABELS, checkpoint_sha256=hashlib.sha256(CK.read_bytes()).hexdigest())
    (OUT/'context.json').write_text(json.dumps(report, indent=2)+'\n')
    print(report['test'])


if __name__ == '__main__':
    run()
