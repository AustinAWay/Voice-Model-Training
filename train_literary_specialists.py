"""Train an independent reader for each emotion and emphasize its hardest negatives."""
import json

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression

from literary_events import event_training_rows
from literary_segments import LABELS, examples, partitions
from train_literary_windows import phrase_windows
from train_literary_wordnet import CK, OUT, design


def specialist_scores(heads, design_matrix):
    return np.column_stack([head.decision_function(design_matrix) for head in heads])


def run():
    tr,dev,_,historical=partitions()
    texts,labels,weights=zip(*event_training_rows(tr,dev+historical))
    gold=np.array(labels)
    weights=np.array(weights)
    vec=joblib.load(CK.with_name('literary-events.joblib'))['vec']
    x=design(vec,texts)
    rows=examples(dev)
    targets=np.array([r[2] for r in rows])
    starts,windows=phrase_windows([r[0] for r in rows])
    dx=design(vec,windows)
    base=[LogisticRegression(C=4.,solver='liblinear',random_state=17).fit(x,gold==y,sample_weight=weights) for y in LABELS]
    strength=specialist_scores(base,x)
    trials=[]
    best=-1
    for multiplier in (1.,2.,4.):
        if multiplier==1.:
            heads=base
        else:
            heads=[]
            for i,label in enumerate(LABELS):
                negative=gold!=label
                threshold=np.quantile(strength[negative,i],.8)
                hard=negative & (strength[:,i]>=threshold)
                adjusted=weights*np.where(hard,multiplier,1.)
                adjusted[negative]*=weights[negative].sum()/adjusted[negative].sum()
                heads.append(LogisticRegression(C=4.,solver='liblinear',random_state=17).fit(
                    x,~negative,sample_weight=adjusted))
        logits=specialist_scores(heads,dx)
        pred=np.array(LABELS)[(logits[starts]+np.maximum.reduceat(logits,starts,axis=0)).argmax(1)]
        hits=int((pred==targets).sum())
        trials.append(dict(multiplier=multiplier,hits=hits))
        if hits>best:
            best=hits
            joblib.dump(dict(vec=vec,heads=heads,labels=LABELS,multiplier=multiplier),
                        CK.with_name('literary-specialists.joblib'),compress=3)
    report=dict(dev=len(rows),trials=trials)
    (OUT/'specialists.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report,flush=True)


if __name__=='__main__':
    run()
