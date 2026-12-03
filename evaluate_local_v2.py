"""Compare current deployed decision rules without using the blind benchmark."""
import json
import random
from collections import defaultdict

import joblib
from emotion_reader import interpret
from local_v2 import OUT, predict, rows

bundle=joblib.load(OUT/'reader.joblib')
models={'custom':lambda line,b,a:predict(bundle,line,b,a),'pretrained':lambda line,b,a:interpret(line)}
report={}
for name,model in models.items():
    results=defaultdict(lambda:[0,0])
    for r in rows('spans-validation.jsonl'):
        if r['source'] not in ('authored shifts','authored context triplet','original request'):continue
        spans=model(r['line'],' '.join(r['before']),' '.join(r['after']))
        for target in r['targets']:
            pred={e for s in spans if s['start']<target['end'] and target['start']<s['end'] for e in s['emotions']}
            score=results[r['source']]
            score[0]+=pred==set(target['positive']);score[1]+=1
    tp=fp=fn=0
    sample=random.Random(319).sample(list(rows('comments-test.jsonl')),256)
    for r in sample:
        gold={k for k,n in r['positive_votes'].items() if k!='neutral' and n>=2}
        pred={e for s in model(r['text'],'','') for e in s['emotions']}
        tp+=len(gold&pred);fp+=len(pred-gold);fn+=len(gold-pred)
    report[name]=dict(exact_matches=results,comment_sample=256,comment_micro_f1=2*tp/(2*tp+fp+fn))
print(json.dumps(report,indent=2))
(OUT/'evaluation.json').write_text(json.dumps(report,indent=2))
