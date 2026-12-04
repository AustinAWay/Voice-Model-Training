"""Transfer human-annotated causes of emotion into text-only segment ranking."""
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


def causes(train, held):
    authors = {row['author'] for row in train}
    assert authors.isdisjoint(row['author'] for row in held)
    blocked = set().union(*(shingles(row['text']) for row in held))
    excluded = {row['text'].casefold() for row in held}
    with ZipFile(ROOT/'data/emotion-v2/raw/reman.zip') as archive:
        documents = ElementTree.fromstring(archive.read('reman/reman-version1.0.xml'))
    labels = defaultdict(Counter)
    for doc in documents:
        if doc.get('author') not in authors:
            continue
        passage = doc.findtext('text')
        if passage.casefold() in excluded or not blocked.isdisjoint(shingles(passage)):
            continue
        spans = {s.get('annotation_id'): s for s in doc.findall('adjudicated/spans/span')}
        for edge in doc.findall("adjudicated/relations/relation[@type='cause']"):
            cue = spans.get(edge.get('source_annotation_id'))
            event = spans.get(edge.get('target_annotation_id'))
            if cue is None or event is None:
                continue
            label = cue.get('type')
            if label in LABELS and cue.get('modifier') != 'negated' and event.text and len(event.text.split()) >= 2:
                labels[event.text.casefold()][label] += len(edge.get('annotatorId').split('|'))
    return [(text, label, count/sum(votes.values())) for text,votes in sorted(labels.items())
            for label,count in sorted(votes.items())]


def run():
    train, dev, _, historical = partitions()
    texts, labels, weights = zip(*causes(train, dev+historical))
    vec = DictVectorizer().fit([features(t) for t in texts])
    head = LogisticRegression(C=4., class_weight='balanced', max_iter=500, random_state=17)
    head.fit(design(vec,texts), labels, sample_weight=weights)
    model = dict(vec=vec,head=head)
    path = CK.with_name('literary-causes.joblib')
    joblib.dump(model,path,compress=3)
    baseline = joblib.load(CK.with_name('literary-synonyms.joblib'))
    rows = examples(dev)
    segments = [r[0] for r in rows]
    base = np.mean(scores(baseline,segments),axis=0)
    aux = np.mean(scores(joblib.load(path),segments),axis=0)
    assert tuple(head.classes_) == tuple(baseline['head'].classes_) == LABELS
    known = {r[1].casefold() for r in examples(train)}
    novel = np.array([r[1].casefold() not in known for r in rows])
    trials = []
    for weight in (0.,.25,.5,1.):
        pred = head.classes_[((1-weight)*base+weight*aux).argmax(1)]
        correct = pred == [r[2] for r in rows]
        trials.append(dict(cause_weight=weight,correct=int(correct.sum()),unseen_correct=int(correct[novel].sum())))
    result = dict(dev=len(rows),unseen=int(novel.sum()),distinct_causes=len(set(texts)),trials=trials)
    (OUT/'causes.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result,flush=True)


if __name__ == '__main__':
    run()
