"""Add dictionary examples descended from the six emotion senses."""
import argparse
import json
from collections import defaultdict

import joblib
import numpy as np

from literary_events import event_examples
from literary_unlinked import extra_segments
from literary_synonyms import cue_paraphrases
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


def training_mix(source,train,held):
    protected = {r['text'].casefold() for r in held}
    blocked = set().union(*(shingles(t) for t in protected))
    def allowed(rows):
        return [(t,y,w) for t,y,w in rows if t.casefold() not in protected and blocked.isdisjoint(shingles(t))]
    fixed = list(training_sentences(held,individual=True))
    if source=='glosses':
        return fixed,allowed(glossary()),{}
    events = allowed(event_examples(reader_votes=source=='readers'))
    if source in ('events','readers'):
        return fixed,events,{}
    fixed.extend((t,y,.25*w) for t,y,w in events)
    if source=='unlinked':
        rows = [(part,label,1.) for _,segment,cue,label in extra_segments(train,held)
                for part in dict.fromkeys((segment,cue))]
        return fixed,rows,{}
    synonyms = allowed(cue_paraphrases(train))
    if source=='synonyms':
        return fixed,synonyms,{}
    from literary_affect import training_terms
    fixed.extend((t,y,4*w) for t,y,w in synonyms)
    affect = training_terms(protected,blocked)
    if source=='affect':
        return fixed,affect,{}
    fixed.extend((t,y,4*w) for t,y,w in affect)
    if source=='senses':
        return fixed,training_terms(protected,blocked,'senses.tsv'),{}
    if source=='nrc':
        from literary_nrc import associations
        return fixed,associations(protected,blocked),{}
    if source=='reactions':
        from literary_reactions import associations
        rows,graph = associations(train,held)
        return fixed,rows,graph
    raise ValueError(source)


def run(source='glosses'):
    train, dev, _, historical = partitions()
    extra,additions,metadata = training_mix(source,train,dev+historical)
    rows = examples(dev)
    texts = [r[0] for r in rows]
    gold = np.array([r[2] for r in rows])
    trials = []
    best = -1
    for weight in ((0., .25, 1., 4.) if source in ('affect','senses','reactions','nrc') else (.25, 1., 4.)):
        mix = extra + ([(t,y,w*weight) for t,y,w in additions] if weight else [])
        model = next(fit_grid(examples(train), mix, [('logistic',4.,.7)]))
        whole, peak = scores(model, texts)
        hits = int((model['head'].classes_[(whole+peak).argmax(1)] == gold).sum())
        trials.append(dict(weight=weight, hits=hits))
        if hits > best:
            best = hits
            joblib.dump(dict(**model,weight=.5), CK.with_name(f'literary-{source}.joblib'),compress=3)
    result = dict(dev=len(rows), **{f"added_{source}": len(additions)}, trials=trials)
    result.update(metadata)
    (OUT/f'{source}.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', choices=('glosses', 'events', 'readers', 'unlinked', 'synonyms', 'affect', 'senses', 'reactions', 'nrc'), default='glosses')
    run(parser.parse_args().source)
