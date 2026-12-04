"""Learn word relationships from entailments and contradictions between caption pairs."""
import hashlib
import json
from functools import lru_cache

import joblib
import numpy as np
import pyarrow.parquet as pq
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

from literary_segments import LABELS,examples,partitions,protected_prose,shingles
from train_literary_glosses import training_mix
from train_literary_windows import phrase_windows,scores
from train_literary_wordnet import ROOT,CK,OUT


def pretrain(held):
    path=ROOT/'data/snli/raw/train.parquet'
    if hashlib.sha256(path.read_bytes()).hexdigest()!='ef9a7b25d97390a62aeda7abe26aec8640600f50b818eaeb9107097d60ac6620':
        raise ValueError('Unexpected SNLI training split')
    exact,blocked=protected_prose(held)
    @lru_cache(maxsize=200000)
    def allowed(t):
        return t.casefold() not in exact and blocked.isdisjoint(shingles(t))
    premises,hypotheses,labels=[],[],[]
    for batch in pq.ParquetFile(path).iter_batches(batch_size=8192):
        cols=batch.to_pydict()
        for p,h,y in zip(cols['premise'],cols['hypothesis'],cols['label']):
            if y in (0,2) and allowed(p) and allowed(h):
                premises.append(p)
                hypotheses.append(h)
                labels.append(y)
    allowed.cache_clear()
    vocabulary=TfidfVectorizer(min_df=3,max_features=16000,dtype=np.float32)
    vocabulary.fit(sorted(set(premises).union(hypotheses)))
    p,h=(vocabulary.transform(texts) for texts in (premises,hypotheses))
    signs=np.where(np.array(labels)==0,1.,-1.).astype(np.float32)
    relations=(p.T @ h.multiply(signs[:,None])).tocsr()
    relations.setdiag(0)
    relations.eliminate_zeros()
    relations.data=np.sign(relations.data)*np.log1p(abs(relations.data))
    space=TruncatedSVD(96,n_iter=5,random_state=17).fit_transform(normalize(relations))
    assert np.isfinite(space).all()
    return vocabulary,normalize(space),dict(entailments=labels.count(0),contradictions=labels.count(2),vocabulary=len(space))


def logits(model,texts):
    return model['head'].decision_function(normalize(model['vec'].transform(texts)@model['space']))


def run():
    train,dev,_,hist=partitions()
    vec,space,counts=pretrain(dev+hist)
    print(counts,flush=True)
    fixed,terms,_=training_mix('affect',train,dev+hist)
    rows=examples(train)
    supervised=[(r[i],r[2],1.) for r in rows for i in (0,1)]
    supervised.extend((t,y,.7*w) for t,y,w in fixed)
    supervised.extend((t,y,2.8*w) for t,y,w in terms)
    text,labels,weights=zip(*supervised)
    x=normalize(vec.transform(text)@space)
    head=LogisticRegression(C=4,max_iter=500,random_state=17).fit(x,labels,sample_weight=weights)
    assert tuple(head.classes_)==LABELS
    path=CK.with_name('literary-entailment.joblib')
    joblib.dump(dict(vec=vec,space=space,head=head),path,compress=3)
    rows=examples(dev)
    segments=[r[0] for r in rows]
    starts,windows=phrase_windows(segments)
    z=logits(joblib.load(path),windows)
    aux=(z[starts]+np.maximum.reduceat(z,starts,axis=0))/2
    base=np.mean(scores(joblib.load(CK.with_name('literary-affect.joblib')),segments),axis=0)
    assert np.isfinite(aux).all() and np.isfinite(base).all()
    gold=np.array([r[2] for r in rows])
    trials=[]
    for w in (0.,.125,.25,.5,1.):
        pred=head.classes_[((1-w)*base+w*aux).argmax(1)]
        trials.append(dict(weight=w,hits=int((pred==gold).sum())))
    report=dict(dev=len(gold),pretraining=counts,trials=trials)
    (OUT/'entailment.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report,flush=True)


if __name__=='__main__':
    run()
