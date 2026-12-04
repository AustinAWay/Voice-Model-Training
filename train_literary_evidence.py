"""Compare generative emotion likelihoods and a separately supervised evidence selector."""
import argparse
import json
import re
from collections import defaultdict

import joblib
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.preprocessing import normalize

from literary_events import event_training_rows
from literary_segments import examples, partitions
from train_literary_wordnet import CK, OUT, concepts, design, features


def words(text):
    return list(re.finditer(r"[\w’'-]+", text))


def location_features(matches, index):
    word = matches[index].group().lower()
    row = dict(concepts(word))
    row['left=' + (matches[index-1].group().lower() if index else '<start>')] = 1.
    row['right=' + (matches[index+1].group().lower() if index+1<len(matches) else '<end>')] = 1.
    return row


def fit_locator(train, stories=()):
    spans = defaultdict(list)
    for text,cue,_,pid,a,b in examples(train):
        if text.count(cue)==1:
            i=text.index(cue)
            spans[pid,a,b,text].append((i,i+len(cue)))
    for text,cue,_ in stories:
        if text.count(cue)==1:
            i=text.index(cue)
            spans['story',0,len(text),text].append((i,i+len(cue)))
    features_by_token, labels = [], []
    for (_,_,_,text),ranges in spans.items():
        tokens=words(text)
        for i,token in enumerate(tokens):
            features_by_token.append(location_features(tokens,i))
            labels.append(any(token.start()<b and token.end()>a for a,b in ranges))
    vec=DictVectorizer()
    head=LogisticRegression(C=1.,class_weight='balanced',solver='liblinear',random_state=17)
    head.fit(normalize(vec.fit_transform(features_by_token)),labels)
    return vec,head


def select(locator,text):
    tokens=words(text)
    if not tokens:
        return text,(-1,-1)
    vec,head=locator
    matrix=vec.transform([location_features(tokens,i) for i in range(len(tokens))])
    token=tokens[head.decision_function(normalize(matrix)).argmax()]
    return token.group(),token.span()


def run(story_labels=False):
    train,dev,_,historical=partitions()
    texts,labels,weights=zip(*event_training_rows(train,dev+historical))
    vec=DictVectorizer()
    x=vec.fit_transform([features(t) for t in texts])
    nb=ComplementNB(alpha=.2).fit(x,labels,sample_weight=weights)
    stories = []
    if story_labels:
        from literary_tales import story_cues, training_sentences
        allowed = {t for t,_,_ in training_sentences(dev+historical,individual=True)}
        stories = [r for r in story_cues() if r[0] in allowed]
    locator=fit_locator(train, stories)
    reader=joblib.load(CK.with_name('literary-synonyms.joblib'))
    rows=examples(dev)
    pieces=[r[0] for r in rows]
    gold=np.array([r[2] for r in rows])
    selected=[select(locator,t) for t in pieces]
    phrases=[s[0] for s in selected]
    predictions={
        'generative_segment': nb.predict(vec.transform([features(t) for t in pieces])),
        'generative_selected_word': nb.predict(vec.transform([features(t) for t in phrases])),
        'synonym_selected_word': reader['head'].predict(design(reader['vec'],phrases)),
    }
    a=reader['head'].decision_function(design(reader['vec'],pieces))
    b=reader['head'].decision_function(design(reader['vec'],phrases))
    predictions['segment_plus_selected_word']=reader['head'].classes_[(a+b).argmax(1)]
    hits={name:int((pred==gold).sum()) for name,pred in predictions.items()}
    identified=0
    for (_,(_,end)),(text,cue,_,_,_,_) in zip(selected,rows):
        # Score against all occurrences because the legacy rows retain the cue text only.
        identified+=any(m.start()<end<=m.end() for m in re.finditer(re.escape(cue),text))
    report=dict(dev=len(rows),hits=hits,selected_word_ends_in_cue_text=identified)
    report['story_passages'] = len({r[0] for r in stories})
    name = 'story-evidence' if story_labels else 'evidence'
    joblib.dump(dict(locator=locator,vec=vec,generative=nb),CK.with_name(f'literary-{name}.joblib'),compress=3)
    (OUT/f'{name}.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--story-labels',action='store_true')
    run(parser.parse_args().story_labels)
