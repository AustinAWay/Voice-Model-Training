"""Rank emotions by the probability of the segment under six character language models."""
import json
from collections import Counter, defaultdict
from math import log

import joblib
import numpy as np

from literary_events import event_training_rows
from literary_segments import LABELS, examples, partitions
from train_literary_wordnet import CK, OUT


def sequence(text):
    return '^' + ' '.join(text.casefold().split()) + '$'


def fit(rows, order):
    counts=defaultdict(Counter)
    for text,label,weight in rows:
        seq=sequence(text)
        for i in range(1,len(seq)):
            for n in range(min(i,order)+1):
                counts[label,seq[i-n:i]][seq[i]]+=weight
    totals={key:sum(c.values()) for key,c in counts.items()}
    return dict(counts),totals


def rank(model,text,order):
    counts,totals=model
    seq=sequence(text)
    result=[]
    for label in LABELS:
        score=0.
        for i in range(1,len(seq)):
            p=1/256
            for n in range(min(i,order)+1):
                key=(label,seq[i-n:i])
                c=counts.get(key)
                if c:
                    backoff=len(c)
                    p=(c.get(seq[i],0)+backoff*p)/(totals[key]+backoff)
            score+=log(p)
        result.append(score)
    return LABELS[np.argmax(result)]


def run():
    train,dev,_,historical=partitions()
    model=fit(event_training_rows(train,dev+historical),5)
    rows=examples(dev)
    trials={order:sum(rank(model,t,order)==y for t,_,y,*_ in rows) for order in (1,3,5)}
    report=dict(dev=len(rows),correct_by_order=trials)
    joblib.dump(dict(language_models=model,order=max(trials,key=trials.get)),CK.with_name('literary-language-odds.joblib'),compress=3)
    (OUT/'language-odds.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report,flush=True)


if __name__=='__main__':
    run()
