"""Use lexical supervision to learn from the surrounding words in licensed novels."""
import json
import re
from collections import Counter, defaultdict

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from literary_affect import training_terms
from literary_books import training_paragraphs
from literary_segments import LABELS, examples, partitions, protected_prose, shingles
from train_literary_windows import scores
from train_literary_wordnet import CK, OUT


def contexts(held):
    exact, blocked = protected_prose(held)
    lexicon = defaultdict(set)
    for term,label,_ in training_terms(exact,blocked):
        lexicon[term].add(label)
    terms = {t:next(iter(ys)) for t,ys in lexicon.items() if len(ys)==1}
    pattern = re.compile(r'\b(?:'+'|'.join(map(re.escape,sorted(terms,key=lambda s:(-len(s),s))))+r')\b')
    pairs = defaultdict(set)
    for paragraph in training_paragraphs(held,extended=True):
        for sentence in re.split(r'(?<=[.!?])\s+',paragraph):
            matches = list(pattern.finditer(sentence))
            labels = {terms[m.group()] for m in matches}
            if len(labels)!=1 or re.search(r"\b(?:not|never|without|no)\b|n’t\b",sentence):
                continue
            hidden = ' '.join(pattern.sub(' ',sentence).split())
            if 4<=len(hidden.split())<=80 and hidden not in exact and blocked.isdisjoint(shingles(hidden)):
                pairs[hidden].update(labels)
    return [(t,next(iter(v))) for t,v in sorted(pairs.items()) if len(v)==1]


def run():
    train,dev,_,historical = partitions()
    texts,labels = zip(*contexts(dev+historical))
    model = make_pipeline(TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True),
                          LogisticRegression(C=2,class_weight='balanced',max_iter=450,random_state=17))
    model.fit(texts,labels)
    assert tuple(model.classes_)==LABELS
    path = CK.with_name('literary-novel-contexts.joblib')
    joblib.dump(model,path,compress=3)
    rows = examples(dev)
    segments = [r[0] for r in rows]
    aux = joblib.load(path).decision_function(segments)
    gold = np.array([r[2] for r in rows])
    seen = {r[1].casefold() for r in examples(train)}
    novel = [r[1].casefold() not in seen for r in rows]
    trials = []
    for name in ('synonyms','affect'):
        reader = joblib.load(CK.with_name('literary-'+name+'.joblib'))
        base = np.mean(scores(reader,segments),axis=0)
        for weight in (0.,.125,.25,.5,1.):
            correct = model.classes_[((1-weight)*base+weight*aux).argmax(1)]==gold
            trials.append(dict(reference=name,weight=weight,correct=int(correct.sum()),unseen_correct=int(correct[novel].sum())))
    report = dict(dev=len(rows),unseen=sum(novel),weak_training_counts=Counter(labels),trials=trials)
    (OUT/'novel-contexts.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report,flush=True)


if __name__=='__main__':
    run()
