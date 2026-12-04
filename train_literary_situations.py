"""Test transfer from speaker-written situations to literary emotion ranking."""
import csv
import hashlib
import io
import json
import tarfile
from collections import Counter

import joblib
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

from literary_segments import LABELS, examples, partitions, shingles
from train_literary_windows import scores
from train_literary_wordnet import CK, OUT, ROOT, design, features

SOURCE = ROOT / 'data/empathetic-dialogues/raw/voice-empathic-narratives.tar.gz'
DIGEST = '56f234d77b7dd1f005fd365bb17769cfe346c3c84295b69bc069c8ccb83be03d'
LABEL = dict(angry='anger', disgusted='disgust', afraid='fear', joyful='joy', sad='sadness', surprised='surprise')


def protected_prose(held):
    excluded = {r['text'].casefold() for r in held}
    with tarfile.open(ROOT/'data/literary-tales/raw/Grimms-other.tar.gz') as archive:
        for member in archive:
            if member.isfile():
                for line in archive.extractfile(member):
                    fields = line.decode('cp1252',errors='replace').split('\t',14)
                    if len(fields)>=14:
                        excluded.add(fields[13].strip().casefold())
    blocked = set().union(*(shingles(t) for t in excluded))
    return excluded, blocked


def situations(held):
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != DIGEST:
        raise ValueError('Unexpected EmpatheticDialogues archive')
    excluded, blocked = protected_prose(held)
    samples = {}
    speakers = set()
    with tarfile.open(SOURCE) as archive:
        with archive.extractfile('empatheticdialogues/train.csv') as stream:
            for row in csv.DictReader(io.TextIOWrapper(stream,encoding='utf8')):
                if row['utterance_idx'] != '1' or row['context'] not in LABEL:
                    continue
                for column in ('prompt','utterance'):
                    text = row[column].replace('_comma_',',').strip().casefold()
                    if text and text not in excluded and blocked.isdisjoint(shingles(text)):
                        samples.setdefault(text,set()).add(LABEL[row['context']])
                        speakers.add(row['speaker_idx'])
    return [(t,next(iter(v))) for t,v in sorted(samples.items()) if len(v)==1],len(speakers)


def run():
    train, dev, _, historical = partitions()
    samples, speakers = situations(dev+historical)
    texts, labels = zip(*samples)
    vec = DictVectorizer().fit([features(t) for t in texts])
    head = LogisticRegression(C=4.,max_iter=500,class_weight='balanced',random_state=17)
    head.fit(design(vec,texts),labels)
    assert tuple(head.classes_) == LABELS
    path = CK.with_name('literary-situations.joblib')
    joblib.dump(dict(vec=vec,head=head),path,compress=3)
    rows = examples(dev)
    segments = [r[0] for r in rows]
    base = np.mean(scores(joblib.load(CK.with_name('literary-synonyms.joblib')),segments),axis=0)
    whole, peak = scores(joblib.load(path),segments)
    known = {r[1].casefold() for r in examples(train)}
    novel = np.array([r[1].casefold() not in known for r in rows])
    trials = []
    for weight in (0.,.125,.25,.5,1.):
        correct = head.classes_[((1-weight)*base+weight*(whole+peak)/2).argmax(1)] == [r[2] for r in rows]
        trials.append(dict(weight=weight,correct=int(correct.sum()),unseen_correct=int(correct[novel].sum())))
    report = dict(dev=len(rows),unseen=int(novel.sum()),speakers=speakers,training_counts=Counter(labels),trials=trials)
    (OUT/'situations.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report,flush=True)


if __name__ == '__main__':
    run()
