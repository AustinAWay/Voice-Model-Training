"""Test whether training authors with fewer examples or higher loss need more influence."""
import json
from collections import Counter

import joblib
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

from literary_events import event_training_rows
from literary_segments import examples, partitions, shingles
from literary_synonyms import cue_paraphrases
from train_literary_windows import phrase_windows
from train_literary_wordnet import CK, OUT, design, features


def run():
    train,dev,_,historical=partitions()
    labeled=event_training_rows(train,dev+historical)
    held={r['text'].casefold() for r in dev+historical}
    blocked=set().union(*(shingles(t) for t in held))
    labeled.extend((t,y,2.8*w) for t,y,w in cue_paraphrases(train) if t not in held and blocked.isdisjoint(shingles(t)))
    texts,labels,weights=zip(*labeled)
    weights=np.array(weights)
    vec=DictVectorizer().fit([features(t) for t in texts])
    x=design(vec,texts)
    rows=examples(dev)
    starts,windows=phrase_windows([r[0] for r in rows])
    dx=design(vec,windows)
    target=np.array([r[2] for r in rows])
    by_id={r['id']:r['author'] for r in train}
    authors=np.array([by_id[r[3]] for r in examples(train)]*2)
    count=Counter(authors)
    def fit(w):
        return LogisticRegression(C=4.,max_iter=500,random_state=17).fit(x,labels,sample_weight=w)
    base=fit(weights)
    probs=base.predict_proba(x[:len(authors)])
    col=np.searchsorted(base.classes_,labels[:len(authors)])
    loss=-np.log(probs[np.arange(len(authors)),col].clip(1e-10))
    means={author:loss[authors==author].mean() for author in count}
    trials=[]
    best=-1
    for mode in ('pooled','equal_author','higher_loss'):
        if mode=='pooled':
            model=base
        else:
            factors=np.array([1/count[a] if mode=='equal_author' else np.exp(means[a]) for a in authors])
            w=weights.copy()
            w[:len(authors)]*=factors/factors.mean()
            model=fit(w)
        z=model.decision_function(dx)
        hits=int((model.classes_[(z[starts]+np.maximum.reduceat(z,starts,axis=0)).argmax(1)]==target).sum())
        trials.append(dict(mode=mode,hits=hits))
        if hits>best:
            best=hits
            joblib.dump(dict(vec=vec,head=model,weight=.5,mode=mode),CK.with_name('literary-author-weights.joblib'),compress=3)
        print(trials[-1],flush=True)
    (OUT/'author-weights.json').write_text(json.dumps(dict(dev=len(rows),authors=len(count),trials=trials),indent=2)+'\n')


if __name__=='__main__':
    run()
