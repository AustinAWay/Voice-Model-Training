"""Compare whole-segment emotion scores with evidence from short phrases."""
import json
import re

import joblib
import numpy as np

from literary_segments import examples, partitions
from literary_tales import training_sentences
from train_literary_tale_votes import fit_grid
from train_literary_wordnet import CK, OUT, design


def phrase_windows(texts):
    windows = []
    starts = []
    for text in texts:
        starts.append(len(windows))
        words = re.findall(r"\b[\w’'-]+\b", text)
        windows.append(text)
        windows.extend(dict.fromkeys(" ".join(words[i:i + width])
                       for width in (1, 3) for i in range(len(words) - width + 1)))
    return starts, windows


def scores(model, texts):
    starts, windows = phrase_windows(texts)
    logits = model['head'].decision_function(design(model['vec'], windows))
    return logits[starts], np.maximum.reduceat(logits, starts, axis=0)


def run():
    train, dev, _, historical = partitions()
    rows = examples(dev)
    settings = [('logistic', 4., .7)]
    model = next(fit_grid(examples(train), list(training_sentences(dev + historical, individual=True)), settings))
    texts = [r[0] for r in rows]
    labels = np.array([r[2] for r in rows])
    whole, peak = scores(model, texts)
    classes = model['head'].classes_
    baseline = classes[whole.argmax(1)] == labels
    trials = []
    for weight in (0., .25, .5, .75, 1.):
        correct = classes[((1 - weight)*whole + weight*peak).argmax(1)] == labels
        trials.append(dict(weight=weight, hits=int(correct.sum()),
                           gained=int((correct & ~baseline).sum()), lost=int((~correct & baseline).sum())))
    selected = max(trials, key=lambda r: r['hits'])
    path = CK.with_name('literary-windows.joblib')
    joblib.dump(dict(**model, weight=selected['weight']), path, compress=3)
    restored = joblib.load(path)
    a,b = scores(restored,texts)
    assert np.array_equal(a,whole) and np.array_equal(b,peak)
    result = dict(dev=len(labels), trials=trials, selected=selected)
    (OUT/'windows.json').write_text(json.dumps(result, indent=2)+'\n')
    print(result, flush=True)


if __name__ == '__main__':
    run()
