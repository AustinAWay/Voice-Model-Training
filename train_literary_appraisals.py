"""Learn event properties from human ratings, then transfer them to literary ranking."""
import csv
import io
import json
from zipfile import ZipFile

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

from literary_events import event_examples
from literary_segments import LABELS, examples, partitions, shingles
from literary_tales import training_sentences
from train_literary_windows import phrase_windows
from train_literary_wordnet import CK, OUT, ROOT, design

DIMENSIONS = ('suddenness','familiarity','predict_event','pleasantness','unpleasantness',
              'goal_relevance','chance_responsblt','self_responsblt','other_responsblt',
              'predict_conseq','goal_support','urgency','self_control','other_control',
              'chance_control','accept_conseq','standards','social_norms','attention',
              'not_consider','effort')


def run():
    tr,dv,_,historical=partitions()
    held=[r['text'].casefold() for r in dv+historical]
    blocked=set().union(*(shingles(t) for t in held))
    exact=set(held)
    event_rows=event_examples()
    extra=list(training_sentences(dv+historical,individual=True))
    extra.extend((t,y,.25*w) for t,y,w in event_rows if t not in exact and blocked.isdisjoint(shingles(t)))
    rows=examples(tr)
    texts=[r[i] for i in (0,1) for r in rows]+[t for t,_,_ in extra]
    labels=[r[2] for r in rows]*2+[y for _,y,_ in extra]
    weights=[1.]*(2*len(rows))+[.7*w for _,_,w in extra]
    exact.update(t.casefold() for t in texts)
    ratings={}
    with ZipFile(ROOT/'data/crowd-envent/raw/crowd-enVent2023.zip') as z:
        with z.open('corpus/crowd-enVent_generation.tsv') as raw:
            for r in csv.DictReader(io.TextIOWrapper(raw,encoding='utf-8-sig'),delimiter='\t'):
                t=r['hidden_emo_text'].strip().casefold()
                if t and r['emotion'] not in LABELS and t not in exact and blocked.isdisjoint(shingles(t)):
                    v=np.array([float(r[k]) for k in DIMENSIONS])
                    if np.all(np.isfinite(v)):
                        ratings.setdefault(t,[]).append(v)
    vec=joblib.load(CK.with_name('literary-events.joblib'))['vec']
    appraisal=Ridge(alpha=2.,solver='lsqr').fit(design(vec,list(ratings)),[np.mean(v,axis=0) for v in ratings.values()])
    main=design(vec,texts)
    latent=appraisal.predict(main)
    scale=StandardScaler().fit(latent)
    latent=csr_matrix(scale.transform(latent)/np.sqrt(len(DIMENSIONS)))
    dev=examples(dv)
    starts,windows=phrase_windows([r[0] for r in dev])
    dmain=design(vec,windows)
    dlatent=csr_matrix(scale.transform(appraisal.predict(dmain))/np.sqrt(len(DIMENSIONS)))
    gold=np.array([r[2] for r in dev])
    best=-1
    trials=[]
    for weight in (0.,.25,1.,2.):
        model=LogisticRegression(C=4.,max_iter=500,random_state=17)
        model.fit(hstack([main,weight*latent],format='csr'),labels,sample_weight=weights)
        logits=model.decision_function(hstack([dmain,weight*dlatent],format='csr'))
        assert np.isfinite(logits).all()
        pred=model.classes_[(logits[starts]+np.maximum.reduceat(logits,starts,axis=0)).argmax(1)]
        hits=int((pred==gold).sum())
        trials.append(dict(weight=weight,hits=hits))
        if hits>best:
            best=hits
            joblib.dump(dict(vec=vec,appraisal=appraisal,scale=scale,head=model,weight=weight),
                        CK.with_name('literary-appraisals.joblib'),compress=3)
    result=dict(dev=len(dev),auxiliary_events=len(ratings),dimensions=list(DIMENSIONS),trials=trials)
    (OUT/'appraisals.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result,flush=True)


if __name__=='__main__':
    run()
