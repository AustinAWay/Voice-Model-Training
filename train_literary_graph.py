"""Learn dense word vectors from the WordNet graph and test them on literary segments."""
import argparse
import hashlib
import json
import re
from collections import Counter

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

from literary_events import event_examples
from literary_segments import examples, partitions, shingles
from literary_tales import training_sentences
from train_literary_windows import phrase_windows
from train_literary_wordnet import CK, OUT, design, wordnet


def tokens(text):
    return re.findall(r"[a-z]+", text.lower())


def graph_vectors(texts):
    vocab = sorted({token for text in texts for token in tokens(text)})
    rows = []
    for term in vocab:
        row = Counter()
        for rank,sense in enumerate(wordnet.synsets(term)[:4], 1):
            row[sense.name()] += 1/rank
            neighbors = sense.hypernyms()+sense.hyponyms()+sense.similar_tos()+sense.also_sees()
            for neighbor in neighbors:
                row[neighbor.name()] += .5/rank
            for parent in sense.hypernyms():
                for ancestor in parent.hypernyms():
                    row[ancestor.name()] += .25/rank
        rows.append(row)
    graph = normalize(DictVectorizer(dtype=np.float32).fit_transform(rows))
    vectors = TruncatedSVD(n_components=128, n_iter=6, random_state=17).fit_transform(graph)
    return dict(zip(vocab, normalize(vectors)))


def pooled(vectors, texts):
    out = []
    zero = np.zeros(128, dtype=np.float32)
    for text in texts:
        words = np.stack([vectors.get(t, zero) for t in tokens(text)] or [zero])
        out.append(np.concatenate([words.mean(0), words.max(0), words.min(0)]))
    return csr_matrix(normalize(np.stack(out)))


def book_vectors(held, method):
    from gensim.models import Word2Vec
    from literary_books import training_paragraphs

    paragraphs = [tokens(t) for t in training_paragraphs(held)]
    model = Word2Vec(paragraphs, vector_size=128, window=5, min_count=2, workers=1,
                     epochs=30, sg=int(method=='skipgram'), seed=17,
                     hashfxn=lambda word:int.from_bytes(hashlib.sha256(word.encode()).digest()[:4],'little'))
    return dict(zip(model.wv.index_to_key, model.wv.get_normed_vectors()))


def run(method='graph'):
    tr,dv,_,historical = partitions()
    protected = [r['text'] for r in dv+historical]
    exact = {t.casefold() for t in protected}
    blocked = set().union(*(shingles(t) for t in protected))
    train = examples(tr)
    extra = list(training_sentences(dv+historical,individual=True))
    extra.extend((t,y,.25*w) for t,y,w in event_examples() if t not in exact and blocked.isdisjoint(shingles(t)))
    texts = [r[0] for r in train]+[r[1] for r in train]+[t for t,_,_ in extra]
    y = [r[2] for r in train]*2+[y for _,y,_ in extra]
    weights = [1.]*(2*len(train))+[.7*w for _,_,w in extra]
    vectors = graph_vectors(texts) if method=='graph' else book_vectors(dv+historical, method)
    vec = joblib.load(CK.with_name('literary-events.joblib'))['vec']
    main = design(vec,texts)
    graph = pooled(vectors,texts)
    dev = examples(dv)
    pieces = [r[0] for r in dev]
    starts, windows = phrase_windows(pieces)
    dmain, dgraph = design(vec,windows), pooled(vectors,windows)
    gold = np.array([r[2] for r in dev])
    best = -1
    trials = []
    for weight in (0., .5, 1., 2.):
        head=LogisticRegression(C=4.,max_iter=500,random_state=17)
        head.fit(hstack([main,weight*graph],format='csr'),y,sample_weight=weights)
        logits=head.decision_function(hstack([dmain,weight*dgraph],format='csr'))
        pred=head.classes_[(logits[starts]+np.maximum.reduceat(logits,starts,axis=0)).argmax(1)]
        hits=int((pred==gold).sum())
        trials.append(dict(graph_weight=weight,hits=hits))
        if hits>best:
            best=hits
            joblib.dump(dict(head=head,vec=vec,vectors=vectors,graph_weight=weight),CK.with_name(f'literary-{method}.joblib'),compress=3)
    report=dict(dev=len(dev), training_vocabulary=len(vectors),trials=trials)
    (OUT/f'{method}.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--method',choices=('graph','skipgram','cbow'),default='graph')
    run(parser.parse_args().method)
