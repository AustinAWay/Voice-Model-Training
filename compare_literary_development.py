"""Measure paired development gains, resampling whole authors."""
import json

import joblib
import numpy as np

from literary_segments import LABELS, examples, partitions
from train_literary_windows import scores
from train_literary_wordnet import CK, OUT


def run():
    _, dev, _, _ = partitions()
    rows = examples(dev)
    texts = [r[0] for r in rows]
    labels = np.array([r[2] for r in rows])
    authors = {r['id']:r['author'] for r in dev}
    groups = np.array([authors[r[3]] for r in rows])
    baseline = joblib.load(CK.with_name('literary-windows.joblib'))
    whole, _ = scores(baseline, texts)
    base = baseline['head'].classes_[whole.argmax(1)] == labels
    model = joblib.load(CK.with_name('literary-events.joblib'))
    whole, peak = scores(model, texts)
    hit = model['head'].classes_[((1-model['weight'])*whole + model['weight']*peak).argmax(1)] == labels
    paired = hit.astype(int) - base.astype(int)
    by_author = np.array([(paired[groups==a].sum(), (groups==a).sum()) for a in sorted(set(groups))])
    draws = np.random.default_rng(17).integers(len(by_author), size=(10000,len(by_author)))
    changes, totals = by_author[draws].sum(1).T
    low,high = np.quantile(100*changes/totals, [.025,.975])
    result = dict(dev=len(rows), authors=len(by_author), baseline=int(base.sum()), candidate=int(hit.sum()),
                  gained=int((paired==1).sum()), lost=int((paired==-1).sum()),
                  descriptive_author_bootstrap_pp=[round(low,2), round(high,2)],
                  by_label={y:dict(correct=int(hit[labels==y].sum()), total=int((labels==y).sum())) for y in LABELS})
    print(result)
    (OUT/'event-comparison.json').write_text(json.dumps(result, indent=2)+'\n')


if __name__=='__main__':
    run()
