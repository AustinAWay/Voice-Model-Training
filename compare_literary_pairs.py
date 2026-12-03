"""Estimate uncertainty in the change from the original reader, grouped by author."""
import json
from collections import defaultdict

import joblib
import numpy as np

from literary_segments import LABELS, examples, partitions
from predict_go_votes import model
from train_literary_wordnet import CK, OUT, design


def compare():
    test = partitions()[3]
    rows = examples(test)
    texts = [r[0] for r in rows]
    gold = np.asarray([r[2] for r in rows])
    authors = {r['id']:r['author'] for r in test}
    original = model()
    ix = [original['labels'].index(k) for k in LABELS]
    scores = original['vectorizer'].transform(texts) @ original['weights'][ix].T + original['intercept'][ix]
    baseline = np.asarray(LABELS)[scores.argmax(axis=1)] == gold
    assert baseline.sum() == 121
    report = {}
    for name in ('wordnet','tale-votes'):
        ck = joblib.load(CK.with_name(f'literary-{name}.joblib'))
        matches = ck['head'].predict(design(ck['vec'],texts)) == gold
        groups = defaultdict(list)
        for row, gain in zip(rows,matches.astype(int)-baseline.astype(int)):
            groups[authors[row[3]]].append(gain)
        totals = np.asarray([(sum(g),len(g)) for g in groups.values()])
        rng = np.random.default_rng(17)
        sample = totals[rng.integers(len(totals),size=(5000,len(totals)))].sum(axis=1)
        report[name] = dict(correct=int(matches.sum()), baseline=int(baseline.sum()),
                            gained=int(sum(matches & ~baseline)),lost=int(sum(~matches & baseline)),
                            authors=len(totals),total=len(gold),
                            gain_interval=np.quantile(sample[:,0]/sample[:,1],[.025,.975]).tolist())
    (OUT/'paired.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)


if __name__=='__main__':
    compare()
