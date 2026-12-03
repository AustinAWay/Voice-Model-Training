"""Length stress test. Joined held-out comments have known source-level vote shares."""
import json,random
import joblib
import numpy as np
from scipy.special import expit
from train_go_votes import metrics
from go_votes_data import ROOT,RAW,OUT
from segment_reader import segment_ranges

def experiment():
    m=joblib.load(ROOT/'models/go-votes/reader.joblib')
    def scores(texts):
        return expit(m['vectorizer'].transform(texts)@m['weights'].T+m['intercept'])
    rows=list(map(json.loads,(RAW/'test.jsonl').read_text().splitlines()))
    random.Random(1203).shuffle(rows)
    runs={}
    for size in [4,12]:
        gold=[];oracle=[];local=[];whole=[];char_counts=[]
        for i in range(32):
            parts=rows[i*size:(i+1)*size];pieces=[];bounds=[];pos=0
            for r in parts:
                t=r['text'].strip()
                pieces.append(t if t.endswith(('.','?','!')) else t+'.')
                bounds.append((pos,pos+len(t)))
                pos+=len(pieces[-1])+1
            passage=' '.join(pieces);char_counts.append(len(passage))
            intervals=list(segment_ranges(passage));p=scores([passage[a:b] for a,b in intervals])
            for a,b in bounds:
                weights=np.array([max(0,min(b,e)-max(a,s)) for s,e in intervals])
                local.append(np.average(p,axis=0,weights=weights))
            whole.extend(np.repeat(scores([passage]),size,axis=0))
            oracle.extend(scores([r['text'] for r in parts]))
            gold.extend(np.array(r['counts'])/r['readers'] for r in parts)
        y=np.array(gold)
        runs[size]=dict(passages=32,comments=len(y),mean_characters=float(np.mean(char_counts)),
            whole=metrics(y,np.array(whole)),segments=metrics(y,np.array(local)),source_boundaries=metrics(y,np.array(oracle)))
    (OUT/'passages.json').write_text(json.dumps(runs,indent=2)+'\n')
    print(runs)
if __name__=='__main__':experiment()
