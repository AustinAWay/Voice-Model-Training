"""Choose a segment classifier on development authors; evaluate the winner once."""
import hashlib
import json
import re
from functools import lru_cache

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import StandardScaler

from go_votes_data import ROOT
from literary_segments import LABELS, examples, partitions
from predict_go_votes import model

OUT = ROOT / 'evaluation/literary-segments'
CK = ROOT / 'models/literary-segments.joblib'


@lru_cache(maxsize=12000)
def emotion_features(text):
    m = model()
    words = re.findall(r"[\w’']+", text.lower())
    windows = words + [' '.join(words[i:i+3]) for i in range(0, len(words)-2, 2)]
    logits = m['vectorizer'].transform([text, *windows]) @ m['weights'].T + m['intercept']
    return np.concatenate([logits[0], logits.max(axis=0), logits.mean(axis=0)])


def design(bundle, pieces):
    matrices = [bundle['lex'].transform(pieces)]
    if bundle['scale'] is not None:
        extra = bundle['scale'].transform([emotion_features(t) for t in pieces])
        matrices.append(csr_matrix(extra * .2))
    return hstack(matrices).tocsr()


def fit(rows, augmented, transfer, strength):
    pieces = [r[0] for r in rows]
    labels = [r[2] for r in rows]
    if augmented:
        pieces.extend(r[1] for r in rows)
        labels *= 2
    lex = FeatureUnion([
        ('words', TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
        ('chars', TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), sublinear_tf=True))
    ]).fit(pieces)
    scale = StandardScaler().fit([emotion_features(t) for t in pieces]) if transfer else None
    bundle = dict(lex=lex, scale=scale)
    bundle['classifier'] = LogisticRegression(C=strength, max_iter=400, random_state=17).fit(
        design(bundle, pieces), labels)
    return bundle


def score(bundle, rows):
    pred = bundle['classifier'].predict(design(bundle, [r[0] for r in rows]))
    gold = [r[2] for r in rows]
    return dict(correct=int(np.sum(pred == gold)), total=len(gold),
                confusion=confusion_matrix(gold, pred, labels=LABELS).tolist())


def run():
    train, dev, pool, test = partitions()
    train, dev = examples(train), examples(dev)
    trials = []
    for augmented in (False, True):
        for transfer in (False, True):
            for strength in (.25, 2., 12.):
                options = dict(augmented=augmented, transfer=transfer, strength=strength)
                result = score(fit(train, **options), dev)
                trials.append(dict(options=options, correct=result['correct']))
                print(trials[-1], '/', len(dev), flush=True)
    best = max(trials, key=lambda t: t['correct'])
    pool = examples(pool)
    bundle = fit(pool, **best['options'])
    OUT.mkdir(exist_ok=True)
    joblib.dump(bundle, CK, compress=3)
    test_result = score(joblib.load(CK), examples(test))
    report = dict(labels=LABELS, train=len(train), dev=len(dev), refit=len(pool), trials=trials,
                  selected=best, test=test_result, checkpoint_sha256=hashlib.sha256(CK.read_bytes()).hexdigest())
    (OUT/'results.json').write_text(json.dumps(report, indent=2)+'\n')
    print(test_result, flush=True)


if __name__ == '__main__':
    run()
