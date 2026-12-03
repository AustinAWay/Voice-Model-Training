"""Test whether individually labeled narrative sentences transfer to cue ranking."""
import argparse
import hashlib
import json

import joblib
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC, SVC
from sklearn.metrics import confusion_matrix

from literary_segments import LABELS, additional_cues, examples, partitions
from literary_tales import story_cues, training_sentences
from train_literary_wordnet import CK, OUT, design, features


def fit_grid(rows, extra, settings):
    texts = [r[0] for r in rows] + [r[1] for r in rows] + [t for t,_,_ in extra]
    labels = [r[2] for r in rows]*2 + [y for _,y,_ in extra]
    vec = DictVectorizer().fit([features(t) for t in texts])
    x = design(vec,texts)
    for method, c, weight in settings:
        w = np.r_[np.ones(2*len(rows)),[weight*p for _,_,p in extra]]
        if method == 'boosting':
            head = make_pipeline(TruncatedSVD(n_components=64, random_state=17),
                                 HistGradientBoostingClassifier(max_leaf_nodes=int(c), random_state=17))
            head.fit(x, labels, histgradientboostingclassifier__sample_weight=w)
            yield dict(vec=vec, head=head)
            continue
        if method == 'kernel-svm':
            head = SVC(C=c, kernel='rbf')
        elif method == 'linear-svm':
            head = LinearSVC(C=c, random_state=17, max_iter=5000)
        else:
            head = LogisticRegression(C=c, max_iter=500, random_state=17)
        head.fit(x, labels, sample_weight=w)
        yield dict(vec=vec, head=head)


def run(compare_methods=False, cues=False, highlights=False):
    tr,dv,pool,test=partitions()
    extra = list(training_sentences(dv + test, individual=True))
    if highlights:
        allowed = {text.casefold() for text, _, _ in extra}
        extra += sorted({(cue, label, .5) for sentence, cue, label in story_cues()
                         if sentence.casefold() in allowed})
    dev=examples(dv)
    fitting_extra = extra + additional_cues(tr) if cues else extra
    if cues:
        settings = [('logistic', c, w) for c in (2., 8.) for w in (.4, 1.)]
        settings += [('boosting', leaves, .7) for leaves in (7, 15)]
    elif compare_methods:
        settings = [(method, c, .7) for method in ('logistic', 'linear-svm', 'kernel-svm') for c in (1., 4.)]
    else:
        settings = [('logistic', c, w) for c in (4.,32.) for w in (.2,.7,2.)]
    trials=[]
    for (method,c,w),m in zip(settings,fit_grid(examples(tr),fitting_extra,settings)):
        pred=m['head'].predict(design(m['vec'],[r[0] for r in dev]))
        trials.append(dict(method=method, C=c, weight=w,correct=int(sum(pred==[r[2] for r in dev]))))
    best=max(trials,key=lambda t:t['correct'])
    if cues:
        extra.extend(additional_cues(pool))
    model=next(fit_grid(examples(pool),extra,[(best['method'],best['C'],best['weight'])]))
    name = 'expanded-cues' if cues else ('tale-methods' if compare_methods else 'tale-votes')
    if highlights:
        name = 'story-highlights'
    path=CK.with_name(f'literary-{name}.joblib')
    joblib.dump(model,path,compress=3)
    m=joblib.load(path);rows=examples(test)
    pred=m['head'].predict(design(m['vec'],[r[0] for r in rows]))
    cm=confusion_matrix([r[2] for r in rows],pred,labels=LABELS)
    report=dict(extra_texts=len({t for t,_,_ in extra}),dev=len(dev),trials=trials,selected=best,
                test=dict(correct=int(cm.trace()),total=int(cm.sum()),confusion=cm.tolist()),labels=LABELS,
                checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (OUT/f'{name}.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--compare-methods", action="store_true")
    parser.add_argument("--cues", action="store_true")
    parser.add_argument("--highlights", action="store_true")
    run(**vars(parser.parse_args()))
