import hashlib,json,joblib
import numpy as np
from sklearn.svm import LinearSVC
from dialogue_v5 import vectorizer,features,calibrate,metric
from dialogue_v5_data import partitions,OUT,AUDIT

def train(extend=False):
    ds=partitions()
    train=[t for _,t,_ in ds['train']]; dev=[t for _,t,_ in ds['validation']]
    y=np.concatenate([y for _,_,y in ds['train']]); gold=np.concatenate([y for _,_,y in ds['validation']])
    vec=vectorizer().fit([t for d in train for t in d])
    previous=AUDIT/'training.json'
    runs=json.loads(previous.read_text())['runs'] if extend else []
    OUT.mkdir(parents=True,exist_ok=True)
    for context in (False,True):
        x=features(vec,train,context);v=features(vec,dev,context)
        best=max((r['validation_micro_f1'] for r in runs if r['context']==context),default=-1)
        for c in ((.015,.05) if extend else (.15,1.,4.)):
            model=LinearSVC(C=c,dual=True,max_iter=2000,random_state=71)
            model.fit(x,y)
            scores=model.decision_function(v); offsets=calibrate(scores,gold)
            f=metric(gold,(scores+offsets).argmax(1))
            runs.append(dict(context=context,C=c,validation_micro_f1=f));print(runs[-1],flush=True)
            if f>best:
                best=f
                name='context' if context else 'isolated'
                joblib.dump(dict(model=model,offsets=offsets,vectorizer=vec,context=context),OUT/(name+'.joblib'),compress=3)
    summary=dict(runs=runs,selected=max(runs,key=lambda r:r['validation_micro_f1']),
                 hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.glob('*.joblib')})
    (AUDIT/'training.json').write_text(json.dumps(summary,indent=2)+'\n')
if __name__=='__main__':
    import sys
    train('--extend' in sys.argv)
