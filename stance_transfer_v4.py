"""Select a stance head using out-of-fold predictions on natural training comments."""
import csv,json
import numpy as np, joblib
from sklearn.pipeline import FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from train_dislike_v4 import ROOT, OUT, AUDIT, DB, DATA, read, norm, dump, digest, reviewed
from reader_v4 import skip_words
from passage_v3 import spans
from scipy import sparse

def fit():
    raw={r['id']:r for r in read(DATA/'comments-train.jsonl')}
    labels={k:int(y) for s,y,k in reviewed(DB/'dislike-reviewed.tsv')}
    labels.update({k:int(y) for y,k in reviewed(DB/'dislike-extra.tsv')})
    sample=[(raw[k]['text'],y) for k,y in labels.items()]
    synthetic=[(r['text'],int('dislike' in r['positive'])) for r in read(DB/'scope.jsonl') if 'dislike' in r['assessed']]
    extras=synthetic+[(r['text'],0) for r in sorted(raw.values(),key=lambda r:r['id']) if r['valid_readers']>=3 and r['positive_votes'].get('neutral',0)==r['valid_readers'] and r['id'] not in labels][:180]
    # Preserve provenance and the exact training text for overlap checks.
    dump(DB/'stance-transfer.json',dict(natural=sample,auxiliary=extras))
    y=np.array([v for _,v in sample])
    def train(ix,C):
        records=[sample[i] for i in ix]+extras
        v=FeatureUnion([('skip',TfidfVectorizer(analyzer=skip_words,sublinear_tf=True)),('char',TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5)))])
        x=v.fit_transform([t for t,_ in records])
        g=np.array([z for _,z in records]);w=np.array([4.]*len(ix)+[.20]*len(extras))
        for val in [0,1]:w[g==val]*=len(g)/(2*w[g==val].sum())
        m=LogisticRegression(C=C,solver='liblinear',random_state=31).fit(x,g,sample_weight=w)
        return v,m
    trials=[]
    for C in (1.,6.,25.):
        p=np.zeros(len(y))
        for a,b in StratifiedKFold(5,shuffle=True,random_state=923).split(y,y):
            vec,model=train(a,C)
            for i in b:
                t=sample[i][0];p[i]=max(model.predict_proba(vec.transform([t[a:b] for a,b in spans(t)]))[:,1])
        for cut in np.arange(.15,.86,.025):
            z=p>=cut
            balanced=(z[y==1].mean()+(~z[y==0]).mean())/2
            trials.append((balanced,-abs(cut-.5),C,cut))
    quality,_,C,cut=max(trials);vec,model=train(range(len(y)),C)
    joblib.dump(dict(vec=vec,model=model,cut=cut),OUT/'stance-transfer.joblib',compress=3)
    dump(OUT/'stance-transfer-training.json',dict(natural=len(y),auxiliary=len(extras),balanced_cv=quality,C=C,cut=cut,checkpoint_sha256=digest(OUT/'stance-transfer.joblib'),test_sha256=digest(AUDIT/'literary-gold.tsv'),pool_sha256=digest(AUDIT/'literary-pool.json')))
if __name__=='__main__':fit()
