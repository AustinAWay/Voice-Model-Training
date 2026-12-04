"""Learn the language of emotion-bearing dictionary definitions from training cues."""
import json
import re
from functools import lru_cache

import joblib
import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from literary_segments import examples, partitions
from literary_tales import story_cues, training_sentences
from train_literary_windows import scores
from train_literary_wordnet import CK, OUT, wordnet


@lru_cache(maxsize=32000)
def definitions(term):
    senses=wordnet.synsets(term)
    return ' '.join(s.definition() for s in senses[:2])


def explain(text):
    terms=re.findall(r"[a-z]+",text.lower())
    whole=definitions('_'.join(terms))
    if whole:
        return [whole]
    return [entry for term in terms if term not in ENGLISH_STOP_WORDS for entry in [definitions(term)] if entry]


def run():
    train,dev,_,hist=partitions()
    allowed={t for t,_,_ in training_sentences(dev+hist,individual=True)}
    cues={(r[1].lower(),r[2]) for r in examples(train)}
    cues.update((cue.lower(),y) for t,cue,y in story_cues() if t in allowed)
    rows=[(' '.join(ds),y) for cue,y in sorted(cues) for ds in [explain(cue)] if ds]
    text,labels=zip(*rows)
    head=make_pipeline(TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True),
                       LogisticRegression(C=4.,class_weight='balanced',max_iter=400,random_state=17))
    head.fit(text,labels)
    reader=joblib.load(CK.with_name('literary-synonyms.joblib'))
    devrows=examples(dev)
    texts=[r[0] for r in devrows]
    a,b=scores(reader,texts)
    base=(a+b)/2
    extra=np.stack([head.decision_function(explain(t) or ['']).max(0) for t in texts])
    assert np.array_equal(head.classes_,reader['head'].classes_)
    gold=[r[2] for r in devrows]
    def hits(z):
        return int((head.classes_[z.argmax(1)]==gold).sum())
    trials=[dict(weight=w,hits=hits(base+w*extra)) for w in (0.,.25,.5,1.)]
    selected=max(trials,key=lambda r:r['hits'])
    joblib.dump(dict(definitions=head,reader=reader,weight=selected['weight']),CK.with_name('literary-definitions.joblib'),compress=3)
    report=dict(dev=len(gold),training_glosses=len(rows),gloss_only=hits(extra),trials=trials)
    (OUT/'definitions.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report,flush=True)


if __name__=='__main__':
    run()
