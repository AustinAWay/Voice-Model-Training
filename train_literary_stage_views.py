"""Learn to predict a playwright's direction from the spoken dialogue."""
import json
from collections import Counter

import joblib
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import normalize

from build_data import plays
from literary_events import event_training_rows
from literary_segments import examples, partitions, shingles
from train_literary_situations import protected_prose
from train_literary_windows import scores
from train_literary_wordnet import CK, OUT


def run():
    train,dev,_,historical = partitions()
    held = dev+historical
    surnames = {r['author'].split(',')[0].casefold() for r in held}
    excluded, blocked = protected_prose(held)
    pairs = {}
    books = Counter()
    for row in plays(classifier=bool):
        author = row['book'].split('_')[0]
        if author not in ('george-bernard-shaw','oscar-wilde') or author.split('-')[-1] in surnames:
            continue
        key = (row['line'].casefold(),row['evidence'].casefold())
        if key in pairs or any(t in excluded or not blocked.isdisjoint(shingles(t)) for t in key):
            continue
        pairs[key] = row['book']
        books[row['book']] += 1
    lines,directions = zip(*pairs)
    spoken = TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True)
    written = TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True)
    axes = TruncatedSVD(n_components=48,random_state=17)
    targets = axes.fit_transform(written.fit_transform(directions))
    mapping = Ridge(alpha=1.,solver='lsqr').fit(spoken.fit_transform(lines),targets)
    def representation(texts):
        return normalize(mapping.predict(spoken.transform(texts)))
    texts,labels,weights = zip(*event_training_rows(train,held))
    head = LogisticRegression(C=4.,max_iter=500,random_state=17)
    head.fit(representation(texts),labels,sample_weight=weights)
    path = CK.with_name('literary-stage-views.joblib')
    joblib.dump(dict(spoken=spoken,mapping=mapping,head=head),path,compress=3)
    devrows = examples(dev)
    segments = [r[0] for r in devrows]
    novel = {r[1].casefold() for r in examples(train)}
    unfamiliar = [r[1].casefold() not in novel for r in devrows]
    base = joblib.load(CK.with_name('literary-synonyms.joblib'))
    assert np.array_equal(head.classes_,base['head'].classes_)
    logits = np.mean(scores(base,segments),axis=0)
    restored = joblib.load(path)
    aux = restored['head'].decision_function(normalize(restored['mapping'].predict(restored['spoken'].transform(segments))))
    assert np.isfinite(logits).all() and np.isfinite(aux).all()
    trials = []
    for weight in (0.,.125,.25,.5,1.):
        correct = head.classes_[((1-weight)*logits+weight*aux).argmax(1)] == [r[2] for r in devrows]
        trials.append(dict(weight=weight,correct=int(correct.sum()),unseen_correct=int(correct[unfamiliar].sum())))
    result = dict(dev=len(devrows),unseen=sum(unfamiliar),paired_lines=len(lines),books=books,trials=trials)
    (OUT/'stage-views.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result,flush=True)


if __name__ == '__main__':
    run()
