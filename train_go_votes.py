"""Match the fraction of valid annotators selecting each independent emotion."""
import hashlib,json
import joblib
import numpy as np
from scipy import sparse
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from dialogue_v5 import vectorizer
from go_votes_data import LABELS,ROOT,RAW,OUT

def load(split):
    rows=list(map(json.loads,(RAW/f'{split}.jsonl').read_text().splitlines()))
    counts=np.asarray([r['counts'] for r in rows])
    return [r['text'] for r in rows],counts/np.asarray([r['readers'] for r in rows])[:,None],counts

def metrics(y,p):
    p=np.clip(p,1.e-8,1-1.e-8)
    return dict(log_loss=float(-(y*np.log(p)+(1-y)*np.log1p(-p)).mean()),
                vote_share_rmse=float(np.sqrt(((y-p)**2).mean())))

def fit(x,target,c):
    weights=[];bias=[]
    for y in target.T:
        pos=y>0;neg=y<1
        design=sparse.vstack([x[pos],x[neg]],format='csr')
        estimator=LogisticRegression(C=c,solver='liblinear',max_iter=150,random_state=17)
        estimator.fit(design,np.r_[np.ones(pos.sum()),np.zeros(neg.sum())],sample_weight=np.r_[y[pos],1-y[neg]])
        weights.append(estimator.coef_[0]);bias.append(estimator.intercept_[0])
    return np.asarray(weights),np.asarray(bias)

def train():
    t,y,counts=load('train');dev,dy,_=load('dev')
    vec=vectorizer();x=vec.fit_transform(t);v=vec.transform(dev)
    out=ROOT/'models/go-votes';out.mkdir(exist_ok=True,parents=True)
    results={};selected={}
    for name,target in [('two-vote',counts>=2),('vote-share',y)]:
        results[name]=[]
        best=float('inf')
        for c in (2.,12.):
            w,b=fit(x,target.astype(float),c)
            dev_metrics=metrics(dy,expit(v@w.T+b))
            results[name].append(dict(C=c,**dev_metrics));print(name,c,dev_metrics,flush=True)
            if dev_metrics['log_loss']<best:
                best=dev_metrics['log_loss'];selected[name]=dict(C=c,weights=w,intercept=b)
    test,ty,_=load('test');z=vec.transform(test)
    scores={'train-prevalence':np.broadcast_to(y.mean(0),ty.shape)}
    for name,m in selected.items():scores[name]=expit(z@m['weights'].T+m['intercept'])
    m=selected['vote-share'];ck=out/'reader.joblib'
    joblib.dump(dict(vectorizer=vec,labels=LABELS,weights=m['weights'],intercept=m['intercept']),ck,compress=3)
    disputed=((ty>0)&(ty<1)).any(1)
    report=dict(validation=results,chosen={k:v['C'] for k,v in selected.items()},
                test={k:metrics(ty,p) for k,p in scores.items()},
                disputed_comments={k:metrics(ty[disputed],p[disputed]) for k,p in scores.items()},
                per_label={label:metrics(ty[:,i],scores['vote-share'][:,i]) for i,label in enumerate(LABELS)},
                sha256=hashlib.sha256(ck.read_bytes()).hexdigest())
    (OUT/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report['test'],flush=True)
if __name__=='__main__': train()
