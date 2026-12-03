"""Fit a literary classifier using synonyms, word classes and reader predictions."""
import hashlib
import json
import re
from collections import Counter
from functools import lru_cache

import joblib
import nltk
import numpy as np
from nltk.corpus import wordnet
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import normalize

from literary_segments import LABELS, examples, partitions, shingles
from literary_tales import load
from train_literary_segments import CK, OUT, ROOT, emotion_features

nltk.data.path.insert(0, str(ROOT/'data/wordnet/raw'))


@lru_cache(maxsize=30000)
def concepts(word):
    features = Counter()
    for rank, sense in enumerate(wordnet.synsets(word)[:4]):
        weight = 1 / (1 + rank)
        features['sense/'+sense.name()] += weight
        for lemma in sense.lemma_names():
            features['word/'+lemma] += weight
        for parent in sense.hypernyms() + sense.similar_tos():
            features['sense/'+parent.name()] += weight
        for token in re.findall(r'[a-z]+',sense.definition().lower()):
            if token not in ENGLISH_STOP_WORDS:
                features['gloss/'+token] += weight * .4
    features['word/'+word] += 1
    return features


@lru_cache(maxsize=12000)
def features(text):
    counts = Counter()
    for word in re.findall(r'[a-z]+',text.lower()):
        if word not in ENGLISH_STOP_WORDS:
            counts.update(concepts(word))
    return counts


def design(vec, texts):
    semantic = normalize(vec.transform([features(t) for t in texts]))
    responses = normalize(np.stack([emotion_features(t) for t in texts]))
    return hstack([semantic, csr_matrix(responses)],format='csr')


def train(rows, extra, c):
    texts = [r[0] for r in rows] + [r[1] for r in rows] + [t for t,y in extra]
    labels = [r[2] for r in rows]*2 + [y for t,y in extra]
    vec = DictVectorizer().fit([features(t) for t in texts])
    head = LogisticRegression(C=c,max_iter=300,random_state=17).fit(design(vec,texts),labels)
    return dict(vec=vec,head=head)


def score(bundle, rows):
    pred = bundle['head'].predict(design(bundle['vec'],[r[0] for r in rows]))
    return confusion_matrix([r[2] for r in rows],pred,labels=LABELS)


def run():
    tr,dv,pool,test = partitions()
    data = load()
    protected = [r['text'] for r in test+dv] + [t for t,y in data.pop('GrimmsAll4labsagree.txt')]
    avoid = set().union(*(shingles(t) for t in protected))
    seen = {t.casefold() for t in protected}
    extra = []
    for group in data.values():
        for t,y in group:
            if t.casefold() not in seen and avoid.isdisjoint(shingles(t)):
                extra.append((t,y))
                seen.add(t.casefold())
    train_rows, dev = examples(tr), examples(dv)
    trials = []
    for additions in (False,True):
        for c in (2.,12.,64.):
            bundle = train(train_rows,extra if additions else [],c)
            trials.append(dict(tales=additions,C=c,correct=int(score(bundle,dev).trace())))
    best=max(trials,key=lambda t:t['correct'])
    path=CK.with_name('literary-wordnet.joblib')
    joblib.dump(train(examples(pool),extra if best['tales'] else [],best['C']),path,compress=3)
    cm=score(joblib.load(path),examples(test))
    report=dict(dev=len(dev),trials=trials,selected=best,test=dict(correct=int(cm.trace()),total=int(cm.sum()),confusion=cm.tolist()),
                labels=LABELS,checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                wordnet_sha256=hashlib.sha256((ROOT/'data/wordnet/raw/corpora/wordnet.zip').read_bytes()).hexdigest())
    (OUT/'wordnet.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)


if __name__=='__main__':
    run()
