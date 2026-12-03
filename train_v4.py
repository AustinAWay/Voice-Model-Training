"""Fit three independent versions on nested training corpora; select only on development."""
import csv, hashlib, json, random, re
from collections import Counter
from pathlib import Path
import joblib
import numpy as np
from sklearn.pipeline import FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from reader_v4 import ROOT, OUT, span_scores
from passage_v3 import DATA, read, spans

AUDIT=ROOT/'evaluation/v4'
DB=ROOT/'data/reader-v4'
def norm(t):
    return ' '.join(re.findall(r"\w+",t.casefold()))
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,obj):
    p.write_text(json.dumps(obj,indent=2))
def freeze(train,dev):
    test=read(DATA/'comments-test.jsonl')
    used={r['id'] for seed,n in [(7913,768),(319,256)] for r in random.Random(seed).sample(test,n)}
    for seed in (70451,88173,4869):
        used.update(r['id'] for r in random.Random(seed).sample([r for r in test if r['id'] not in used],768))
    blocked={norm(r['text']) for r in train+dev}
    threads={r['thread'] for r in train+dev}
    clean=[]
    for r in test:
        k=norm(r['text'])
        if r['id'] not in used and k and k not in blocked and r['thread'] not in threads:
            clean.append(r['id']);blocked.add(k)
    ids=AUDIT/'test-ids.json'
    if ids.exists(): assert json.loads(ids.read_text())==clean
    else: dump(ids,clean)
    return {norm(r['text']) for r in test if r['id'] in set(clean)}
def scope_rows(labels):
    rows=[]
    def add(text,yes,no):
        rows.append(dict(text=text,positive=yes,assessed=sorted(set(yes+no))))
    pairs=list(csv.reader((ROOT/'data/readings-v3/scope-examples.tsv').open(),delimiter='\t'))
    for em,*verbs in pairs:
        if em not in labels:continue
        for verb in verbs:
            for prefix in ['I','I really','Honestly I','Sometimes I','I definitely']:
                add(prefix+' '+verb+'.',[em],['neutral','dislike'] if em not in ['disapproval','anger','disgust'] else ['neutral'])
            for prefix in ['I do not','I no longer','I never','I hardly ever','I used to']:
                add(prefix+' '+verb+'.',[],[em,'dislike'])
            add('The worksheet says to write “I '+verb+'”.',[],[em,'dislike'])
    objects=['that presenter','the weekly briefing','my new neighbor','them','this arrangement','the new format','his attitude','our landlord']
    for obj in objects:
        for verb in ['dislike','hate','detest','loathe',"can't stand",'despise']:
            for prefix in ['I','I honestly','I strongly','I actually like','I really']:
                add(f'{prefix} {verb} {obj}.',['dislike'],['neutral','love','approval'])
            for prefix in ["I don't",'I never','I do not','I used to']:
                add(f'{prefix} {verb} {obj}.',[],['dislike'])
            add(f'Transcribe the sentence "I {verb} {obj}".',[],['dislike'])
        for verb in ['like','admire','respect','forgive','understand','saw','called','love','spoke to']:
            add(f'I {verb} {obj}.',[],['dislike'])
    return rows

def literary_rows(labels):
    grouped={}
    for r in read(DATA/'roles-train.jsonl'):
        for rel in r['relations']:
            cue=rel['cue']
            if len(set(rel['relation_annotators']))<2 or cue['type'] not in labels:
                continue
            text=cue['text'].strip()
            if len(text.split())<2:continue
            grouped.setdefault(text,set()).add(cue['type'])
    return [dict(text=t,positive=sorted(y),assessed=sorted(y)) for t,y in sorted(grouped.items())]

def run(resume=False):
    train=read(DATA/'comments-train.jsonl');dev=read(DATA/'comments-dev.jsonl')
    frozen=freeze(train,dev)
    challenge=list(csv.DictReader((AUDIT/'challenge.tsv').open(),delimiter='\t'))
    frozen.update(norm(r['passage']) for r in challenge)
    frozen.update(norm(r['passage'][a:b]) for r in challenge for a,b in spans(r['passage']))
    frozen.update(norm(r['text']) for r in dev)
    labels=sorted({e for r in train for e in r['positive_votes']}|{'dislike'})
    common=[e for e in labels if e!='dislike']
    base=[dict(text=r['text'],positive=[e for e,n in r['positive_votes'].items() if n>=2],assessed=common) for r in train if r['valid_readers']>=2]
    # Additional stage uses partially annotated phrases and audited synthetic counterexamples.
    phrases=[]
    for r in read(DATA/'spans-train.jsonl'):
        for t in r['targets']:
            if t['state']=='unclear':continue
            yes=set(t['positive']) & set(labels)
            assessed=set(t['assessed']) & set(labels)
            if t['state']=='neutral':yes.add('neutral');assessed.update(['neutral','dislike'])
            if yes or assessed:phrases.append(dict(text=r['line'][t['start']:t['end']],positive=sorted(yes),assessed=sorted(assessed|yes)))
    scope=scope_rows(labels)
    versions=[('comments',base),('phrases',phrases),('scope',scope),('literature',literary_rows(labels))]
    samples=[]; logs=json.loads((OUT/'runs.json').read_text()) if resume else []
    gold=np.array([[r['positive_votes'].get(e,0)>=2 for e in labels] for r in dev])
    idx=[labels.index(e) for e in common if e!='neutral']
    for version,rows in versions:
        rows=[r for r in rows if norm(r['text']) and norm(r['text']) not in frozen]
        shard=DB/(version+'.jsonl')
        shard.write_text(''.join(json.dumps(r)+'\n' for r in rows))
        samples+=rows
        vec=FeatureUnion([('word',TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True)),('char',TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),min_df=3,max_features=60000,sublinear_tf=True))])
        if resume and any(r['version']==version for r in logs):continue
        X=vec.fit_transform([r['text'] for r in samples]).tocsr()
        W=[];B=[]
        for e in labels:
            mask=np.array([e in r['assessed'] for r in samples]); y=np.array([e in r['positive'] for r in samples])[mask]
            if y.size==0 or y.min()==y.max():
                W.append(np.zeros(X.shape[1])); B.append(-15);continue
            x=X[mask]; pos=x[y].sum(axis=0).A1; neg=x[~y].sum(axis=0).A1
            ratio=np.log1p(pos)-np.log1p(neg*(pos.sum()/neg.sum()))
            ratio=np.minimum(np.abs(ratio),5)+0.4
            clf=LogisticRegression(C=4,solver='liblinear',class_weight='balanced',max_iter=100,random_state=77)
            clf.fit(x.multiply(ratio),y)
            W.append(clf.coef_[0]*ratio);B.append(clf.intercept_[0])
        bundle=dict(vectorizer=vec,labels=labels,weight=np.array(W),intercept=np.array(B),context_mix=0.)
        trials=[]
        for mix in (0.,.35,.7):
            bundle['context_mix']=mix
            scores,owners,_=span_scores(bundle,[r['text'] for r in dev])
            pooled=np.zeros_like(gold,dtype=float);np.maximum.at(pooled,owners,scores)
            for floor in (.0,.02):
                cuts={}
                for j,e in enumerate(labels):
                    choices=np.arange(.30,.94,.025)
                    def utility(c):
                        p=pooled[:,j]>=c;g=gold[:,j]
                        return (2*(p&g).sum())/max(1,p.sum()+g.sum())
                    cuts[e]=float(min(.975,max(choices,key=utility)+floor))
                cuts['dislike']=.80
                pred=pooled[:,idx]>=np.array([cuts[labels[i]] for i in idx])
                g=gold[:,idx]; f=float(2*(pred&g).sum()/(pred.sum()+g.sum()))
                trials.append((f,mix,cuts))
        f,mix,cuts=max(trials,key=lambda t:t[0])
        bundle.update(context_mix=mix,cuts=cuts)
        ck=OUT/(version+'.joblib');joblib.dump(bundle,ck,compress=3)
        logs.append(dict(version=version,added=len(rows),rows=len(samples),sha256=digest(ck),shard_sha256=digest(shard),dev_micro_f1=f,mix=mix))
        # The production candidate must support the additional stance label.
        print(logs[-1],flush=True)
        dump(OUT/'runs.json',logs)
    winner=max((r for r in logs if r['version'] in ('scope','literature')),key=lambda r:r['dev_micro_f1'])
    dump(OUT/'selection.json',dict(checkpoint=winner['version']+'.joblib',reason='Best validation micro-F1 among checkpoints with supervised dislike; mixing and cutoffs selected on validation.',challenge_sha256=digest(AUDIT/'challenge.tsv'),test_ids_sha256=digest(AUDIT/'test-ids.json')))
if __name__=='__main__':
    import sys
    run('--resume' in sys.argv)
