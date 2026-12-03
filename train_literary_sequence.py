"""Estimate transitions between emotions in adjacent labeled training segments."""
import json
from collections import defaultdict

import joblib
import numpy as np
from scipy.special import logsumexp

from literary_segments import LABELS, bounds, examples, partitions
from train_literary_windows import scores
from train_literary_wordnet import CK, OUT


def transitions(rows):
    targets=defaultdict(lambda:np.zeros(len(LABELS)))
    for _,_,label,pid,a,b in examples(rows):
        targets[pid,a,b][LABELS.index(label)]+=1
    counts=np.zeros((len(LABELS),len(LABELS)))
    pairs=0
    for row in rows:
        keys=[(row['id'],a,b) for a,b in bounds(row['text'])]
        for left,right in zip(keys,keys[1:]):
            if left in targets and right in targets:
                x,y=targets[left],targets[right]
                counts+=np.outer(x/x.sum(),y/y.sum())
                pairs+=1
    counts+=1.
    return np.log(counts*counts.sum()/np.outer(counts.sum(1),counts.sum(0))),pairs


def smooth(logits,interaction):
    forward=logits.copy()
    for t in range(1,len(logits)):
        forward[t]+=logsumexp(forward[t-1,:,None]+interaction,axis=0)
        forward[t]-=forward[t].max()
    backward=np.zeros_like(logits)
    for t in reversed(range(len(logits)-1)):
        backward[t]=logsumexp(interaction+logits[t+1]+backward[t+1],axis=1)
        backward[t]-=backward[t].max()
    return forward+backward


def run():
    tr,dv,_,_=partitions()
    transition,pairs=transitions(tr)
    model=joblib.load(CK.with_name('literary-events.joblib'))
    assert list(model['head'].classes_)==list(LABELS)
    passages,segments=[],[]
    for r in dv:
        spans=bounds(r['text'])
        passages.append((r['id'],spans,len(segments)))
        segments.extend(r['text'][a:b] for a,b in spans)
    whole,peak=scores(model,segments)
    logits=(whole+peak)*.5
    rows=examples(dv)
    trials=[]
    best=-1
    for weight in (0.,.25,.5,1.,2.):
        pred={}
        for pid,spans,first in passages:
            ids=smooth(logits[first:first+len(spans)],weight*transition).argmax(1)
            pred.update({(pid,a,b):LABELS[i] for (a,b),i in zip(spans,ids)})
        hits=sum(pred[pid,a,b]==y for _,_,y,pid,a,b in rows)
        trials.append(dict(weight=weight,hits=hits))
        if hits>best:
            best=hits
            joblib.dump(dict(reader=model,transition=transition,weight=weight),CK.with_name('literary-sequence.joblib'),compress=3)
    result=dict(dev=len(rows),adjacent_labeled_training_pairs=pairs,trials=trials)
    (OUT/'sequence.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result,flush=True)


if __name__=='__main__':
    run()
