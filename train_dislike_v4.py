"""Train a new stance head. All other v4 outputs remain available from the locked checkpoint."""
import csv,json
from collections import Counter
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from reader_v4 import OUT, ROOT, predict
from train_v4 import DATA, DB, AUDIT, norm, dump, digest, read

def reviewed(path):
    for row in csv.reader(path.open(),delimiter='\t'):
        for code in row[-1].split():
            yield (*row[:-1],code)

def run():
    all_base={r['id']:r for r in read(DATA/'comments-train.jsonl')}
    rows=list(reviewed(DB/'dislike-reviewed.tsv'))
    originals=[(all_base[k]['text'],int(y),6.) for s,y,k in rows if s=='train']
    validation=[(all_base[k]['text'],int(y)) for s,y,k in rows if s=='dev']
    # Keep ordinary negatives in training alongside natural hard negatives.
    originals += [(r['text'],0,.5) for r in sorted(all_base.values(),key=lambda r:r['id']) if r['valid_readers']>=3 and r['positive_votes'].get('neutral',0)==r['valid_readers']][:500]
    synthetic=[(r['text'],int('dislike' in r['positive']),.45) for r in read(DB/'scope.jsonl') if 'dislike' in r['assessed']]
    forbidden={norm(x) for x,_ in validation}
    data=[r for r in originals+synthetic if norm(r[0]) not in forbidden]
    dump(DB/'stance-training.json',data)
    texts,y,w=zip(*data)
    # Character features smooth over spelling and inflection. Word bigrams express scope.
    vec=FeatureUnion([('word',TfidfVectorizer(ngram_range=(1,3),sublinear_tf=True)),('char',TfidfVectorizer(analyzer='char_wb',ngram_range=(2,5),sublinear_tf=True))])
    x=vec.fit_transform(texts); val=vec.transform([t for t,_ in validation])
    g=np.array([v for _,v in validation]);candidates=[]
    for c in (0.5,2.,8.):
        model=LogisticRegression(C=c,max_iter=300,solver='liblinear',random_state=42).fit(x,y,sample_weight=w)
        scores=model.predict_proba(val)[:,1]
        for cut in (.30,.40,.50,.60,.70):
            p=scores>=cut
            candidates.append((float(((p==g).mean())), -abs(.5-cut), -c,cut,model))
    best=max(candidates,key=lambda z:z[:3]);bundle=dict(vec=vec,model=best[-1],cut=best[3])
    joblib.dump(bundle,OUT/'stance.joblib',compress=3)
    dump(OUT/'stance-training.json',dict(rows=len(data),reviewed_train=sum(s=='train' for s,_,_ in rows),dev_n=len(g),dev_accuracy=best[0],cut=bundle['cut'],sha256=digest(OUT/'stance.joblib'),fresh_sha256=digest(AUDIT/'dislike-fresh.tsv')))
if __name__=='__main__':run()
