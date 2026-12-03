"""Test whether nearest labeled literary examples add evidence beyond a linear reader."""
import json
from collections import defaultdict

import joblib
import numpy as np
from sklearn.preprocessing import normalize

from literary_segments import LABELS, examples, partitions
from literary_tales import training_sentences
from train_literary_windows import scores
from train_literary_wordnet import CK, OUT, design


def neighbors(query, support, votes, k):
    similarity = (query @ support.T).toarray()
    nearest = np.argpartition(similarity, -k, axis=1)[:, -k:]
    strength = np.take_along_axis(similarity, nearest, axis=1)**4
    return (strength[:,:,None]*votes[nearest]).sum(1)/np.maximum(strength.sum(1,keepdims=True),1e-9)


def run():
    tr,dev,_,historical=partitions()
    base=joblib.load(CK.with_name('literary-events.joblib'))
    rows=examples(tr)
    texts=defaultdict(lambda:np.zeros(len(LABELS)))
    for r in rows:
        for text in {r[0],r[1]}:
            texts[text][LABELS.index(r[2])] += 1.
    for t,y,w in training_sentences(dev+historical,individual=True):
        texts[t][LABELS.index(y)] += w
    support=normalize(design(base['vec'],list(texts)))
    votes=normalize(np.stack(list(texts.values())),norm='l1')
    rows=examples(dev)
    segments=[r[0] for r in rows]
    gold=np.array([r[2] for r in rows])
    query=normalize(design(base['vec'],segments))
    whole,peak=scores(base,segments)
    logits=(whole+peak)*.5
    assert list(base['head'].classes_)==list(LABELS)
    trials=[]
    best=-1
    for k in (3,15,63):
        density=neighbors(query,support,votes,k)
        for weight in (0.,.25,1.):
            pred=np.array(LABELS)[(logits+weight*density).argmax(1)]
            hits=int((pred==gold).sum())
            trials.append(dict(k=k,weight=weight,hits=hits))
            if hits>best:
                best=hits
                checkpoint=dict(reader=base,k=k,weight=weight,support=support,votes=votes)
                joblib.dump(checkpoint, CK.with_name('literary-retrieval.joblib'),compress=3)
    result=dict(dev=len(rows), unique_support=len(texts),trials=trials)
    (OUT/'retrieval.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result,flush=True)


if __name__=='__main__':
    run()
