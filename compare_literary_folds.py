"""Compare the baseline and event reader with entire training authors held out in turn."""
import argparse
import json
import os

import numpy as np
from sklearn.model_selection import GroupKFold

from literary_synonyms import cue_paraphrases
from literary_events import event_examples
from literary_segments import examples, independent, partitions, shingles
from literary_tales import training_sentences
from train_literary_tale_votes import fit_grid
from train_literary_windows import scores
from train_literary_wordnet import OUT


def run(synonyms=False, affect_weight=None, source=None, weight=None):
    tr,dev,_,historical = partitions()
    groups=[r['author'] for r in tr]
    path=OUT/('synonym-author-folds.json' if synonyms else 'event-author-folds.json')
    if affect_weight is not None:
        if affect_weight <= 0:
            raise ValueError('Use a positive development-selected weight')
        synonyms = True
        path = OUT/f'affect-{affect_weight:g}-author-folds.json'
    if source is not None:
        if weight is None or weight <= 0 or affect_weight is not None or synonyms:
            raise ValueError('Specify --source and its positive development-selected --weight')
        path = OUT/f'{source}-{weight:g}-author-folds.json'
    results=json.loads(path.read_text()) if path.exists() else []
    for index,(fit,valid) in enumerate(GroupKFold(5).split(tr,groups=groups)):
        if index<len(results):
            assert results[index]['fold']==index
            continue
        validation=[tr[i] for i in valid]
        train=independent([tr[i] for i in fit], validation)
        held=validation+dev+historical
        rows=examples(validation)
        gold=np.array([r[2] for r in rows])
        result=dict(fold=index,authors=len({r['author'] for r in validation}),cues=len(rows))
        if source:
            from train_literary_glosses import training_mix
            fixed,extra,_ = training_mix(source,train,held)
            mixes=[(source,fixed+[(t,y,weight*w) for t,y,w in extra])]
            prior=json.loads((OUT/'affect-4-author-folds.json').read_text())[index]
            assert prior['fold']==index and prior['cues']==len(rows)
            result['affect']=prior['affect']
        else:
            extra=list(training_sentences(held,individual=True))
            excluded={r['text'].casefold() for r in held}
            blocked=set().union(*(shingles(text) for text in excluded))
            events=[(t,y,.25*w) for t,y,w in event_examples() if t not in excluded and blocked.isdisjoint(shingles(t))]
            mixes=[('baseline',extra),('events',extra+events)]
            if synonyms:
                augmented=[(t,y,4*w) for t,y,w in cue_paraphrases(train)
                           if t not in excluded and blocked.isdisjoint(shingles(t))]
                mixes=[('events',extra+events),('synonyms',extra+events+augmented)]
            if affect_weight is not None:
                from literary_affect import training_terms
                base = extra+events+augmented
                terms = training_terms(excluded,blocked)
                mixes = [('synonyms',base),('affect',base+[(t,y,affect_weight*w) for t,y,w in terms])]
        for name,mix in mixes:
            model=next(fit_grid(examples(train),mix,[('logistic',4.,.7)]))
            whole,peak=scores(model,[r[0] for r in rows])
            logits=whole if name=='baseline' else whole+peak
            result[name]=int((model['head'].classes_[logits.argmax(1)]==gold).sum())
        results.append(result)
        tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(results,indent=2)+'\n')
        os.replace(tmp,path)
        print(result,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--synonyms',action='store_true')
    parser.add_argument('--affect-weight',type=float)
    parser.add_argument('--source',choices=('reactions','nrc','senses'))
    parser.add_argument('--weight',type=float)
    run(**vars(parser.parse_args()))
