"""Learn how much to trust each score from predictions on excluded training authors."""
import argparse
import hashlib
import json

import joblib
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.model_selection import GroupKFold

from train_literary_glosses import training_mix
from literary_segments import LABELS, examples, independent, partitions
from train_literary_tale_votes import fit_grid
from train_literary_windows import scores
from train_literary_wordnet import CK, OUT


def fitting_scores(train,held):
    fixed,additional,_ = training_mix('affect',train,held)
    fixed.extend((t,y,4*w) for t,y,w in additional)
    return next(fit_grid(examples(train),fixed,[('logistic',4.,.7)]))


def inputs(model,rows):
    assert tuple(model['head'].classes_)==LABELS
    whole,peak = scores(model,[r[0] for r in rows])
    return (whole+peak)/2,np.column_stack([np.ones(len(rows)),whole,peak])


def fit(base,x,gold,penalty):
    def objective(flat):
        w=flat.reshape(x.shape[1],len(LABELS))
        z=base+x@w
        logp=z-logsumexp(z,axis=1,keepdims=True)
        loss=-logp[np.arange(len(gold)),gold].sum()+penalty*(w*w).sum()/2
        residual=np.exp(logp)
        residual[np.arange(len(gold)),gold]-=1
        return loss,(x.T@residual+penalty*w).ravel()
    result=minimize(objective,np.zeros(x.shape[1]*len(LABELS)),jac=True,method='L-BFGS-B')
    if not result.success:
        raise RuntimeError(result.message)
    return result.x.reshape(x.shape[1],len(LABELS))


def crossfit(train,held,reference=None):
    blocks=[]
    for fold,(tr,va) in enumerate(GroupKFold(5).split(train,groups=[r['author'] for r in train])):
        validation=[train[i] for i in va]
        fitting=independent([train[i] for i in tr],validation)
        model=fitting_scores(fitting,validation+held)
        rows=examples(validation)
        base,x=inputs(model,rows)
        y=np.array([LABELS.index(r[2]) for r in rows])
        hits=int((base.argmax(1)==y).sum())
        if reference is not None:
            assert hits==reference[fold]['affect']
        blocks.append((base,x,y))
        print('Verified author fold',fold,hits,flush=True)
    return tuple(map(np.concatenate,zip(*blocks)))


def run():
    train,dev,_,historical=partitions()
    reference=json.loads((OUT/'affect-4-author-folds.json').read_text())
    base,x,y=crossfit(train,dev+historical,reference)
    path=CK.with_name('literary-affect.joblib')
    reader=joblib.load(path)
    rows=examples(dev)
    raw,dx=inputs(reader,rows)
    gold=np.array([LABELS.index(r[2]) for r in rows])
    trials=[]
    best=None
    for width in (0,1,x.shape[1]):
        for penalty in ((0,) if width==0 else (10,50)):
            w=fit(base,x[:,:width],y,penalty) if width else np.zeros((0,len(LABELS)))
            pred=(raw+dx[:,:width]@w).argmax(1)
            hits=int((pred==gold).sum())
            trials.append(dict(width=width,penalty=penalty,hits=hits))
            if best is None or hits>best[0]:
                best=hits,w
    path_out=CK.with_name('literary-readout.joblib')
    joblib.dump(dict(reader=reader,weights=best[1]),path_out,compress=3)
    restored=joblib.load(path_out)
    raw,dx=inputs(restored['reader'],rows)
    w=restored['weights']
    assert int(((raw+dx[:,:len(w)]@w).argmax(1)==gold).sum())==best[0]
    report=dict(dev=len(rows),calibration_examples=len(y),trials=trials,sha256=hashlib.sha256(path_out.read_bytes()).hexdigest())
    (OUT/'readout.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report,flush=True)


def nested_folds():
    train,dev,_,historical=partitions()
    trials=json.loads((OUT/'readout.json').read_text())['trials']
    selected=max(trials,key=lambda r:r['hits'])
    width=selected['width']
    if not width:
        raise ValueError('Calibration did not improve on the control')
    reference=json.loads((OUT/'affect-4-author-folds.json').read_text())
    path=OUT/'readout-author-folds.json'
    results=json.loads(path.read_text()) if path.exists() else []
    groups=[r['author'] for r in train]
    for fold,(tr,va) in enumerate(GroupKFold(5).split(train,groups=groups)):
        if fold<len(results):
            assert results[fold]['fold']==fold and results[fold]['settings']==selected
            continue
        validation=[train[i] for i in va]
        fitting=independent([train[i] for i in tr],validation)
        held=validation+dev+historical
        base,x,y=crossfit(fitting,held)
        w=fit(base,x[:,:width],y,selected['penalty'])
        reader=fitting_scores(fitting,held)
        rows=examples(validation)
        raw,dx=inputs(reader,rows)
        gold=np.array([LABELS.index(r[2]) for r in rows])
        control=int((raw.argmax(1)==gold).sum())
        assert control==reference[fold]['affect']
        hits=int(((raw+dx[:,:width]@w).argmax(1)==gold).sum())
        results.append(dict(fold=fold,settings=selected,cues=len(rows),affect=control,readout=hits))
        tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(results,indent=2)+'\n')
        tmp.replace(path)
        print(results[-1],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--folds',action='store_true')
    if parser.parse_args().folds:
        nested_folds()
    else:
        run()
