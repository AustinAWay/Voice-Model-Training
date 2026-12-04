"""Infer a latent supporting phrase per weak passage label using soft EM."""
import json

import joblib
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

from literary_events import event_training_rows
from literary_segments import LABELS, examples, partitions
from train_literary_windows import phrase_windows
from train_literary_wordnet import CK, OUT, features


def bags(texts):
    starts, phrases = phrase_windows(texts)
    vocab = {}
    ids = np.array([vocab.setdefault(t,len(vocab)) for t in phrases])
    return np.array(starts), list(vocab), ids


def run():
    train,dev,_,historical=partitions()
    texts,labels,weights=zip(*event_training_rows(train,dev+historical))
    gold=np.array([LABELS.index(y) for y in labels])
    starts,phrases,ids=bags(texts)
    owner=np.repeat(np.arange(len(starts)),np.diff(np.r_[starts,len(ids)]))
    vec=DictVectorizer()
    x=normalize(vec.fit_transform([features(t) for t in phrases]))
    rows=examples(dev)
    ds,dp,di=bags([r[0] for r in rows])
    dx=normalize(vec.transform([features(t) for t in dp]))
    dy=np.array([LABELS.index(r[2]) for r in rows])
    # Give half of each bag's prior probability to its whole segment.
    prior=1./(2*np.bincount(owner)[owner])
    prior[starts]+=.5
    responsibility=np.zeros(len(ids))
    responsibility[starts]=1.
    best=-1
    curve=[]
    for step in range(6):
        # Collapse identical phrase/label pairs before the weighted fit.
        mass=np.bincount(ids*len(LABELS)+gold[owner],weights=responsibility*np.asarray(weights)[owner],
                         minlength=len(phrases)*len(LABELS)).reshape(len(phrases),len(LABELS))
        i,j=np.nonzero(mass)
        head=LogisticRegression(C=4.,max_iter=400,random_state=17).fit(x[i],j,sample_weight=mass[i,j])
        p=head.predict_proba(dx)[di]
        dev_owner=np.repeat(np.arange(len(ds)),np.diff(np.r_[ds,len(di)]))
        prob=.5*(p[ds]+np.add.reduceat(p,ds)/np.bincount(dev_owner)[:,None])
        hits=int((prob.argmax(1)==dy).sum())
        curve.append(hits)
        if hits>best:
            best=hits
            joblib.dump(dict(vec=vec,head=head,step=step),CK.with_name('literary-latent.joblib'),compress=3)
        likelihood=head.predict_proba(x)[ids,gold[owner]]*prior
        responsibility=likelihood/np.add.reduceat(likelihood,starts)[owner]
        print(step,hits,flush=True)
    (OUT/'latent.json').write_text(json.dumps(dict(dev=len(rows),bags=len(starts),dev_correct=curve),indent=2)+'\n')


if __name__=='__main__':
    run()
