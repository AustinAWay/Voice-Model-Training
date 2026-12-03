"""Describe neutral errors, rare classes and repeated lines using frozen predictions."""
import json,re
from collections import defaultdict
from dialogue_v5_data import AUDIT

def inspect():
    docs=[json.loads(line) for line in (AUDIT/'predictions.jsonl').read_text().splitlines()]
    variants=defaultdict(set)
    rows=[]
    for d in docs:
        for i,t in enumerate(d['turns']):
            key=' '.join(re.findall(r'\w+',t.casefold()))
            gold=d['gold'][i]
            variants[key].add(gold)
            rows.append((key,gold,{k:v[i] for k,v in d['predictions'].items()}))
    repeated=[r for r in rows if len(variants[r[0]])>1]
    scores={}
    for k in docs[0]['predictions']:
        scores[k]=dict(neutral_false_alarms=sum(g==0 and p[k]!=0 for _,g,p in rows),
                       repeated_correct=sum(g==p[k] for _,g,p in repeated))
    (AUDIT/'error-slices.json').write_text(json.dumps(dict(neutral_turns=sum(g==0 for _,g,_ in rows),
        repeated_turns=len(repeated),repeated_phrases=len({r[0] for r in repeated}),models=scores),indent=2)+'\n')
if __name__=='__main__':inspect()
