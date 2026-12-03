"""Balance fairy-tale and event votes before transferring them to literary text."""
import json
from collections import Counter

import joblib
import numpy as np

from literary_events import event_examples
from literary_segments import examples, partitions, shingles
from literary_tales import training_sentences
from train_literary_tale_votes import fit_grid
from train_literary_windows import scores
from train_literary_wordnet import CK, OUT


def balance(rows, exponent):
    mass = Counter()
    for _, label, weight in rows:
        mass[label] += weight
    total = sum(mass.values())
    weights = {y:(total/(len(mass)*w))**exponent for y,w in mass.items()}
    norm = total/sum(weights[y]*w for y,w in mass.items())
    return [(t,y,w*weights[y]*norm) for t,y,w in rows]


def run():
    tr,dv,_,historical=partitions()
    protected=[r['text'] for r in dv+historical]
    blocked=set().union(*(shingles(t) for t in protected))
    exact={t.casefold() for t in protected}
    events=[(t,y,.25*w) for t,y,w in event_examples() if t not in exact and blocked.isdisjoint(shingles(t))]
    tales=list(training_sentences(dv+historical,individual=True))
    rows=examples(dv)
    gold=np.array([r[2] for r in rows])
    trials=[]
    best=-1
    for power in (0.,.5,1.):
        extra=balance(tales,power)+balance(events,power)
        model=next(fit_grid(examples(tr),extra,[('logistic',4.,.7)]))
        whole,peak=scores(model,[r[0] for r in rows])
        pred=model['head'].classes_[(whole+peak).argmax(1)]
        hits=int((pred==gold).sum())
        trials.append(dict(power=power,hits=hits,per_class={y:int(((pred==gold)&(gold==y)).sum()) for y in model['head'].classes_}))
        if hits>best:
            best=hits
            joblib.dump(dict(**model,weight=.5), CK.with_name('literary-balanced.joblib'),compress=3)
    result=dict(dev=len(rows),trials=trials)
    (OUT/'balanced.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result,flush=True)


if __name__=='__main__':
    run()
