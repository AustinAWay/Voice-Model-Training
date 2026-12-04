"""Learn adjacent segment emotion associations and decode full passages jointly."""
import json
from collections import defaultdict

import joblib
import numpy as np
from scipy.special import logsumexp

from literary_segments import LABELS, bounds, examples, partitions
from train_literary_windows import scores
from train_literary_wordnet import CK, OUT


def transitions(rows):
    labels = defaultdict(set)
    for _, _, label, doc, left, right in examples(rows):
        labels[doc, left, right].add(LABELS.index(label))
    counts = np.ones((len(LABELS), len(LABELS)))
    pairs = 0
    for row in rows:
        annotations = [labels[row['id'], a, b] for a, b in bounds(row['text'])]
        for first, second in zip(annotations, annotations[1:]):
            if first and second:
                pairs += 1
                for i in first:
                    for j in second:
                        counts[i, j] += 1 / (len(first) * len(second))
    marginal = counts.sum(0) / counts.sum()
    return np.log(counts / counts.sum(1, keepdims=True) / marginal), pairs


def decode(logits, association):
    forward = logits.copy()
    backward = np.zeros_like(logits)
    for i in range(1, len(logits)):
        forward[i] += logsumexp(forward[i-1, :, None] + association, axis=0)
    for i in reversed(range(len(logits)-1)):
        backward[i] = logsumexp(association + logits[i+1] + backward[i+1], axis=1)
    return (forward + backward).argmax(1)


def run():
    train, dev, _, _ = partitions()
    association, pairs = transitions(train)
    reader = joblib.load(CK.with_name('literary-synonyms.joblib'))
    assert tuple(reader['head'].classes_) == LABELS
    segments = [(row['id'], a, b, row['text'][a:b]) for row in dev for a,b in bounds(row['text'])]
    whole, peak = scores(reader, [r[3] for r in segments])
    passages = defaultdict(dict)
    for (doc, a, b, _), logit in zip(segments, (whole + peak)/2):
        passages[doc][a,b] = logit
    gold = examples(dev)
    trials = []
    for weight in (0., .25, .5, 1.):
        predicted = {}
        for doc, parts in passages.items():
            indices = decode(np.stack(list(parts.values())), weight * association)
            predicted.update({(doc,a,b): LABELS[i] for (a,b),i in zip(parts,indices)})
        hits = sum(predicted[doc,a,b] == label for _,_,label,doc,a,b in gold)
        trials.append(dict(weight=weight, hits=hits))
    result = dict(adjacent_training_pairs=pairs, dev=len(gold), trials=trials)
    (OUT/'transitions.json').write_text(json.dumps(result, indent=2)+'\n')
    np.save(CK.with_name('literary-transitions.npy'), association)
    print(result)


if __name__ == '__main__':
    run()
