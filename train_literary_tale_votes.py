"""Test whether individually labeled narrative sentences transfer to cue ranking."""
import hashlib
import json
from collections import Counter

import joblib
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix

from literary_segments import LABELS, examples, partitions, shingles
from literary_tale_votes import CODES, primary_votes
from literary_tales import load
from train_literary_wordnet import CK, OUT, design, features


def fit_grid(rows, extra, settings):
    texts = [r[0] for r in rows] + [r[1] for r in rows] + [t for t,_,_ in extra]
    labels = [r[2] for r in rows]*2 + [y for _,y,_ in extra]
    vec = DictVectorizer().fit([features(t) for t in texts])
    x = design(vec,texts)
    for c, weight in settings:
        w = np.r_[np.ones(2*len(rows)),[weight*p for _,_,p in extra]]
        head = LogisticRegression(C=c,max_iter=500,random_state=17).fit(x,labels,sample_weight=w)
        yield dict(vec=vec, head=head)


def run():
    tr,dv,pool,test=partitions()
    reserved=[r['text'] for r in dv+test]+[t for t,_ in load()['GrimmsAll4labsagree.txt']]
    seen={t.casefold() for t in reserved}
    protected=set().union(*(shingles(t) for t in reserved))
    extra=[]
    for t,votes in primary_votes().items():
        if t.casefold() in seen or not protected.isdisjoint(shingles(t)):
            continue
        seen.add(t.casefold())
        for code,n in Counter(votes).items():
            if code in CODES:
                extra.append((t,CODES[code],n/len(votes)))
    dev=examples(dv)
    settings=[(c,w) for c in (4.,32.) for w in (.2,.7,2.)]
    trials=[]
    for (c,w),m in zip(settings,fit_grid(examples(tr),extra,settings)):
        pred=m['head'].predict(design(m['vec'],[r[0] for r in dev]))
        trials.append(dict(C=c, weight=w,correct=int(sum(pred==[r[2] for r in dev]))))
    best=max(trials,key=lambda t:t['correct'])
    model=next(fit_grid(examples(pool),extra,[(best['C'],best['weight'])]))
    path=CK.with_name('literary-tale-votes.joblib')
    joblib.dump(model,path,compress=3)
    m=joblib.load(path);rows=examples(test)
    pred=m['head'].predict(design(m['vec'],[r[0] for r in rows]))
    cm=confusion_matrix([r[2] for r in rows],pred,labels=LABELS)
    report=dict(extra_texts=len({t for t,_,_ in extra}),dev=len(dev),trials=trials,selected=best,
                test=dict(correct=int(cm.trace()),total=int(cm.sum()),confusion=cm.tolist()),labels=LABELS,
                checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (OUT/'tale-votes.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)


if __name__=='__main__':
    run()
