"""CPU-only supervised phrase classifier. Inference uses the fitted features and weights."""
from pathlib import Path
import joblib
import numpy as np
from scipy.special import expit
from passage_v3 import spans

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'models/passage-v4'

def features(bundle, texts):
    return bundle['vectorizer'].transform(texts)

def span_scores(bundle, texts):
    phrases, owners, bounds = [], [], []
    for i, text in enumerate(texts):
        for a,b in spans(text):
            phrases.append(text[a:b])
            owners.append(i)
            bounds.append((a,b))
    owners = np.asarray(owners, dtype=int)
    local = features(bundle, phrases) @ bundle['weight'].T
    whole = features(bundle, texts) @ bundle['weight'].T
    mix = bundle['context_mix']
    scores = expit((1-mix)*local + mix*whole[owners] + bundle['intercept'])
    return scores, owners, bounds

def predict(bundle, text):
    if not text.strip():
        return []
    scores, _, bounds = span_scores(bundle, [text])
    out = []
    for p,(a,b) in zip(scores,bounds):
        values = dict(zip(bundle['labels'],map(float,p)))
        tags = {k:v for k,v in sorted(values.items(),key=lambda kv:-kv[1])
                if k!='neutral' and v>=bundle['cuts'][k]}
        out.append(dict(start=a,end=b,text=text[a:b],scores=values,emotions=tags))
    return out

def predict_stance(bundle, stance, text):
    outputs=predict(bundle,text)
    if not outputs:return []
    scores=stance['model'].predict_proba(stance['vec'].transform([s['text'] for s in outputs]))[:,1]
    for s,v in zip(outputs,scores):
        s['scores']['dislike']=float(v)
        s['emotions'].pop('dislike',None)
        if v>=stance['cut']:s['emotions']['dislike']=float(v)
    return outputs

def skip_words(text):
    import re
    words=re.findall(r"[a-z]+",text.lower().replace("’","'"))
    for i,w in enumerate(words):
        yield w
        for v in words[i+1:i+6]:yield w+'~'+v
