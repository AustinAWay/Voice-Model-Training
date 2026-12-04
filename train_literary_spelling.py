"""Test sharing emotion evidence across inflections with character n-grams."""
import json

import joblib
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from literary_events import event_training_rows
from literary_segments import examples, partitions
from train_literary_windows import phrase_windows
from train_literary_wordnet import CK, OUT, design


def run():
    tr, dev, _, historical = partitions()
    texts, labels, weights = zip(*event_training_rows(tr, dev+historical))
    semantic = joblib.load(CK.with_name('literary-events.joblib'))['vec']
    spelling = TfidfVectorizer(analyzer='char_wb', ngram_range=(3,5), min_df=2, sublinear_tf=True)
    x_sem, x_char = design(semantic,texts), spelling.fit_transform(texts)
    rows = examples(dev)
    starts, windows = phrase_windows([r[0] for r in rows])
    gold = np.array([r[2] for r in rows])
    d_sem, d_char = design(semantic,windows), spelling.transform(windows)
    trials, best = [], -1
    for weight in (0.,.25,.5,1.):
        model = LogisticRegression(C=4.,max_iter=500,random_state=17)
        model.fit(hstack([x_sem,weight*x_char],format='csr'),labels,sample_weight=weights)
        z = model.decision_function(hstack([d_sem,weight*d_char],format='csr'))
        hits = int((model.classes_[(z[starts]+np.maximum.reduceat(z,starts,axis=0)).argmax(1)]==gold).sum())
        trials.append(dict(weight=weight,hits=hits))
        if hits>best:
            best = hits
            joblib.dump(dict(head=model,semantic=semantic,spelling=spelling,weight=weight),
                        CK.with_name('literary-spelling.joblib'),compress=3)
    (OUT/'spelling.json').write_text(json.dumps(dict(dev=len(rows),trials=trials),indent=2)+'\n')
    print(trials,flush=True)


if __name__=='__main__':
    run()
