"""Compare preserving and removing the marked expression in training segments."""
import json
import re

import joblib
from literary_segments import examples, partitions, shingles
from literary_events import event_examples
from literary_synonyms import cue_paraphrases
from literary_tales import training_sentences
from train_literary_tale_votes import fit_grid
from train_literary_windows import scores
from train_literary_wordnet import CK, OUT, wordnet


def variants(rows, mode):
    additions=set()
    for text, cue, label, *_ in rows:
        if not cue or text.count(cue)!=1:
            continue
        if mode=='omit':
            options=['']
        else:
            senses=wordnet.synsets('_'.join(re.findall(r'[a-z]+',cue.lower())))
            options=sorted({lemma.replace('_',' ') for s in senses[:2] for lemma in s.lemma_names()
                            if lemma.replace('_',' ').casefold()!=cue.casefold()})[:6]
        for replacement in options:
            phrase=' '.join(text.replace(cue,replacement,1).split())
            if len(phrase.split())>=3:
                additions.add((phrase,label))
    return [(t,y,1.) for t,y in sorted(additions)]


def run():
    tr,dev,_,hist=partitions()
    held={r['text'].casefold() for r in dev+hist}
    blocked=set().union(*(shingles(t) for t in held))
    def keep(t):
        return t.casefold() not in held and blocked.isdisjoint(shingles(t))
    extra=list(training_sentences(dev+hist,individual=True))
    extra.extend((t,y,.25*w) for t,y,w in event_examples() if keep(t))
    extra.extend((t,y,4*w) for t,y,w in cue_paraphrases(tr) if keep(t))
    training=examples(tr)
    rows=examples(dev)
    trials=[]
    best=-1
    for mode in ('control','replace','omit'):
        aug=[] if mode=='control' else [r for r in variants(training,mode) if keep(r[0])]
        model=next(fit_grid(training,extra+aug,[('logistic',4.,.7)]))
        a,b=scores(model,[r[0] for r in rows])
        hits=int((model['head'].classes_[(a+b).argmax(1)]==[r[2] for r in rows]).sum())
        trials.append(dict(mode=mode,extra=len(aug),hits=hits))
        if hits>best:
            best=hits
            joblib.dump(dict(**model,weight=.5,mode=mode),CK.with_name('literary-controls.joblib'),compress=3)
        print(trials[-1],flush=True)
    (OUT/'training-controls.json').write_text(json.dumps(dict(dev=len(rows),trials=trials),indent=2)+'\n')


if __name__=='__main__':
    run()
