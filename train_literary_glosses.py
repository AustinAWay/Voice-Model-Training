"""Add dictionary examples descended from the six emotion senses."""
import json
from collections import defaultdict

import joblib
import numpy as np

from literary_segments import LABELS, examples, partitions, shingles
from literary_tales import training_sentences
from train_literary_tale_votes import fit_grid
from train_literary_windows import scores
from train_literary_wordnet import CK, OUT, wordnet


def glossary():
    labels = defaultdict(set)
    for label in LABELS:
        root = wordnet.synset(label + '.n.01')
        for sense in [root, *root.closure(lambda s: s.hyponyms())]:
            terms = sense.lemma_names() + [sense.definition()] + sense.examples()
            for lemma in sense.lemmas():
                terms.extend(form.name() for form in lemma.derivationally_related_forms())
            for term in terms:
                labels[term.replace('_', ' ').casefold()].add(label)
    return [(t, next(iter(ys)), 1.) for t, ys in sorted(labels.items()) if len(ys) == 1]


def run():
    train, dev, _, historical = partitions()
    protected = [r['text'] for r in dev + historical]
    exact = {t.casefold() for t in protected}
    blocked = set().union(*(shingles(t) for t in protected))
    additions = [(t,y,w) for t,y,w in glossary() if t not in exact and blocked.isdisjoint(shingles(t))]
    extra = list(training_sentences(dev + historical, individual=True))
    rows = examples(dev)
    texts = [r[0] for r in rows]
    gold = np.array([r[2] for r in rows])
    trials = []
    best = -1
    for weight in (.25, 1., 4.):
        mix = extra + [(t,y,w*weight) for t,y,w in additions]
        model = next(fit_grid(examples(train), mix, [('logistic',4.,.7)]))
        whole, peak = scores(model, texts)
        hits = int((model['head'].classes_[(whole+peak).argmax(1)] == gold).sum())
        trials.append(dict(weight=weight, hits=hits))
        if hits > best:
            best = hits
            joblib.dump(dict(**model,weight=.5), CK.with_name('literary-glosses.joblib'),compress=3)
    result = dict(dev=len(rows), added_dictionary_examples=len(additions), trials=trials)
    (OUT/'glosses.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result,flush=True)


if __name__=='__main__':
    run()
