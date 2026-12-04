"""Learn separate score corrections for literary segments and isolated cue phrases."""
import argparse
import json

import joblib
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from literary_segments import LABELS,examples,independent,partitions
from train_literary_glosses import training_mix
from train_literary_windows import phrase_windows
from train_literary_wordnet import CK,OUT,design,features


def augmented(x,roles,strength):
    if not strength:
        return x
    return hstack([x,*[x.multiply((strength*(roles==i))[:,None]) for i in (1,2)]],format='csr')


def evaluate(train,held,validated,strengths,source,save=False):
    target=examples(train)
    extra,terms,_=training_mix(source,train,held)
    data=[(r[i],r[2],1.,role) for i,role in ((0,1),(1,2)) for r in target]
    data.extend((t,y,.7*w,0) for t,y,w in extra)
    weight = 4. if source=='affect' else 1.
    data.extend((t,y,.7*weight*w,0) for t,y,w in terms)
    texts,labels,weights,roles=zip(*data)
    vec=DictVectorizer().fit([features(t) for t in texts])
    x=design(vec,texts)
    rows=examples(validated)
    starts,windows=phrase_windows([r[0] for r in rows])
    dx=design(vec,windows)
    y=np.array([r[2] for r in rows])
    trials=[]
    best=-1
    for strength in strengths:
        head=LogisticRegression(C=4.,max_iter=500,random_state=17)
        head.fit(augmented(x,np.asarray(roles),strength),labels,sample_weight=weights)
        assert tuple(head.classes_)==LABELS
        # Whole segments and candidate phrases have different learned offsets.
        whole=head.decision_function(augmented(dx[starts],np.ones(len(starts)),strength))
        local=head.decision_function(augmented(dx,np.full(dx.shape[0],2),strength))
        logits=whole+np.maximum.reduceat(local,starts,axis=0)
        assert np.isfinite(logits).all()
        hits=int((head.classes_[logits.argmax(1)]==y).sum())
        trials.append(dict(strength=strength,hits=hits))
        if save and hits>best:
            best=hits
            joblib.dump(dict(vec=vec,head=head,strength=strength),CK.with_name(f'literary-{source}-domains.joblib'),compress=3)
    return trials,len(y)


def run(folds=False,source='affect'):
    train,dev,_,historical=partitions()
    path=OUT/f'{source}-domains.json'
    if not folds:
        trials,n=evaluate(train,dev+historical,dev,(0.,.5,1.,2.),source,save=True)
        assert n==118 and trials[0]['hits']==(74 if source=='affect' else 77)
        result=dict(dev=n,trials=trials)
        path.write_text(json.dumps(result,indent=2)+'\n')
        print(result,flush=True)
        return
    selected=max(json.loads(path.read_text())['trials'],key=lambda r:r['hits'])
    if not selected['strength']:
        raise ValueError('No development gain')
    reference_name='affect-4-author-folds.json' if source=='affect' else 'nrc-1-author-folds.json'
    reference=json.loads((OUT/reference_name).read_text())
    path=OUT/f'{source}-domains-author-folds.json'
    results=json.loads(path.read_text()) if path.exists() else []
    for fold,(tr,va) in enumerate(GroupKFold(5).split(train,groups=[r['author'] for r in train])):
        if fold<len(results):
            assert results[fold]['strength']==selected['strength']
            continue
        validation=[train[i] for i in va]
        fit=independent([train[i] for i in tr],validation)
        trials,n=evaluate(fit,validation+dev+historical,validation,(0.,selected['strength']),source)
        assert n==reference[fold]['cues'] and trials[0]['hits']==reference[fold][source]
        results.append(dict(fold=fold,cues=n,control=trials[0]['hits'],domains=trials[1]['hits'],strength=selected['strength']))
        tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(results,indent=2)+'\n');tmp.replace(path)
        print(results[-1],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--folds',action='store_true')
    parser.add_argument('--source',choices=('affect','nrc'),default='affect')
    run(**vars(parser.parse_args()))
