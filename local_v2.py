"""A CPU phrase classifier trained from scratch with masked multilabel targets."""
import json
import re
from pathlib import Path

import joblib
import numpy as np
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data/emotion-v2/prepared'
OUT=ROOT/'models/local-v2'
boundary=re.compile(r'(?<=[.!?;])\s+|\n+|\s+(?=(?:but|yet|although|however)\b)',re.I)

def rows(name):
    with (DATA/name).open() as stream:
        for line in stream:
            yield json.loads(line)

def predict(bundle,line,before='',after='',include_scores=False):
    vectorizer,weights,bias,labels,cutoff=bundle
    context=vectorizer.transform([before+' '+after])
    output=[]
    start=0
    for end in [m.end() for m in boundary.finditer(line)]+[len(line)]:
        phrase=line[start:end].rstrip()
        if phrase.strip():
            x=vectorizer.transform([phrase])+0.30*context
            scores=expit((x@weights+bias)[0])
            emotions={labels[i]:float(scores[i]) for i in np.argsort(-scores)
                      if labels[i]!='neutral' and scores[i]>=cutoff and scores[i]>scores[-1]}
            span=dict(start=start,end=start+len(phrase),text=phrase,emotions=emotions)
            if include_scores:
                span['scores']=dict(zip(labels,map(float,scores)))
            output.append(span)
        start=end
    return output

def train():
    OUT.mkdir(exist_ok=True)
    manifest=json.loads((DATA/'manifest.json').read_text())
    labels=manifest['vocabulary']+['neutral']
    public=manifest['comment_assessed']
    comments=list(rows('comments-train.jsonl'))
    phrases=[];contexts=[];targets=[];masks=[]
    def example(text,context,positive,assessed):
        phrases.append(text);contexts.append(context)
        targets.append([positive.get(k,0.) for k in labels])
        masks.append([float(k in assessed) for k in labels])
    for r in comments:
        example(r['text'],'',{k:n/r['valid_readers'] for k,n in r['positive_votes'].items()},public)
    comment_count=len(phrases)
    for r in rows('roles-train.jsonl'):
        for edge in r['relations']:
            cue=edge['cue'];label=cue['type']
            if label in labels and cue['modifier']!='negated':
                example(cue['text'],'',{label:1},[label])
    aux_end=len(phrases)
    for r in rows('spans-train.jsonl'):
        for s in r['targets']:
            if s['state']=='unclear':continue
            positive={k:1 for k in s['positive']}
            positive['neutral']=int(s['state']=='neutral')
            example(r['line'][s['start']:s['end']],' '.join(r['before']+r['after']),positive,set(s['assessed'])|{'neutral'})
    vec=FeatureUnion([('word',TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True,dtype=np.float32)),('char',TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),min_df=4,max_features=22000,dtype=np.float32))],transformer_weights={'char':0.60})
    vec.fit(phrases+[c for c in contexts if c])
    x=(vec.transform(phrases)+0.30*vec.transform(contexts)).tocsr()
    y=np.array(targets,np.float32);mask=np.array(masks,np.float32)
    # Weight the small spoken and cue datasets separately from the large comment task.
    mask[comment_count:aux_end]*=0.5
    mask[aux_end:]*=5
    bias=np.log((0.5+(mask*y).sum(0))/(0.5+(mask*(1-y)).sum(0)))
    w=np.zeros((x.shape[1],len(labels)),np.float32)
    rng=np.random.default_rng(3241)
    for epoch in range(35):
        for batch in np.array_split(rng.permutation(x.shape[0]),20):
            xb=x[batch]
            err=(expit(xb@w+bias)-y[batch])*mask[batch]
            w*=0.9997
            w-=0.065*(xb.T@err)
            bias-=0.0007*err.sum(0)
    bundle=(vec,w,bias,labels,0.40)
    joblib.dump(bundle,OUT/'reader.joblib',compress=3)
    print('Training rows:',comment_count,aux_end-comment_count,len(phrases)-aux_end,flush=True)
if __name__=='__main__':
    train()
