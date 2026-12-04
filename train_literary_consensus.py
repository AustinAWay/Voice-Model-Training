"""Learn from all curator-accepted cue spans on fitting authors, weighted by votes."""
import json
from collections import Counter, defaultdict
from xml.etree import ElementTree
from zipfile import ZipFile

import joblib
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

from literary_segments import LABELS, examples, partitions, shingles
from train_literary_windows import scores
from train_literary_wordnet import CK, OUT, ROOT, design, features


def annotations(train, held):
    authors = {r['author'] for r in train}
    assert authors.isdisjoint(r['author'] for r in held)
    blocked = set().union(*(shingles(r['text']) for r in held))
    seen = {r['text'].casefold() for r in held}
    votes = defaultdict(Counter)
    passages = 0
    with ZipFile(ROOT/'data/emotion-v2/raw/reman.zip') as archive:
        docs = ElementTree.fromstring(archive.read('reman/reman-version1.0.xml'))
    for doc in docs:
        if doc.get('author') not in authors:
            continue
        text = doc.findtext('text')
        if text.casefold() in seen or not blocked.isdisjoint(shingles(text)):
            continue
        seen.add(text.casefold())
        used = False
        for span in doc.findall('adjudicated/spans/span'):
            cue, label = span.text, span.get('type')
            if label in LABELS and span.get('modifier') != 'negated' and cue:
                a,b = int(span.get('cbegin')), int(span.get('cend'))
                if text[a:b] == cue:
                    votes[cue.casefold()][label] += len(set(span.get('annotatorId').split('|')))
                    used = True
        passages += int(used)
    return votes, passages


def run():
    train, dev, _, historical = partitions()
    votes, source_count = annotations(train,dev+historical)
    texts, labels, weights = zip(*[(t,y,n) for t,v in sorted(votes.items()) for y,n in sorted(v.items())])
    vec = DictVectorizer().fit([features(t) for t in texts])
    head = LogisticRegression(C=4., max_iter=500, random_state=17)
    head.fit(design(vec,texts),labels,sample_weight=weights)
    assert tuple(head.classes_) == LABELS
    path = CK.with_name('literary-consensus.joblib')
    joblib.dump(dict(head=head,vec=vec),path,compress=3)
    rows = examples(dev)
    segments = [r[0] for r in rows]
    base = np.mean(scores(joblib.load(CK.with_name('literary-synonyms.joblib')),segments),axis=0)
    _, peak = scores(joblib.load(path),segments)
    known = {r[1].casefold() for r in examples(train)}
    novel = np.array([r[1].casefold() not in known for r in rows])
    trials = []
    for weight in (0.,.25,.5,1.):
        pred = head.classes_[((1-weight)*base+weight*peak).argmax(1)]
        correct = pred == [r[2] for r in rows]
        trials.append(dict(weight=weight,correct=int(correct.sum()),unseen_correct=int(correct[novel].sum())))
    report = dict(dev=len(rows),unseen=int(novel.sum()),training_passages=source_count,unique_cues=len(votes),trials=trials)
    (OUT/'consensus.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report,flush=True)


if __name__ == '__main__':
    run()
