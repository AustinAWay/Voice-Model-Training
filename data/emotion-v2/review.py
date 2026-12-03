"""Choose development cases, produce blind packets, and validate returned judgments."""
import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

HERE=Path(__file__).resolve().parent
OUT=HERE/'prepared'
def read(name):
    return [json.loads(l) for l in (OUT/name).read_text().splitlines()]

def generate():
    sys.path.insert(0,str(HERE.parent.parent))
    from emotion_reader import interpret
    rng=random.Random(7849)
    intents=defaultdict(list)
    for r in read('request-annotation-pool.jsonl'):
        intents[r['intent']].append(r)
    selected=[]
    for intent,candidates in sorted(intents.items()):
        sample=rng.sample(candidates,min(5,len(candidates)))
        def evidence(row):
            return max((score for s in interpret(row['text']) for score in s['emotions'].values()),default=0)
        score,r=max(((evidence(r),r) for r in sample),key=lambda item:item[0])
        selected.append(dict(id=r['id'],before=[],line=r['text'],after=[],speaker='Requester',reason=intent,model_score=score))
    selected.extend(dict(r,reason=r['source']) for r in read('spans-train.jsonl') if r['source'] in ('authored context triplet','authored shifts'))
    blind=[]; mapping=[]
    for r in selected:
        id=hashlib.sha256(('emotion-v2/'+r['id']).encode()).hexdigest()[:14]
        blind.append(dict(id=id,**{k:r[k] for k in ('before','line','after','speaker')}))
        mapping.append(dict(id=id,source_id=r['id'],reason=r['reason'],model_score=r.get('model_score')))
    (OUT/'review-key.json').write_text(json.dumps(mapping,indent=2))
    template=(HERE.parent/'emotion-v1/reader-template.html').read_text()
    for i in range(1,4):
        rng.shuffle(blind)
        name=f'emotion-v2-reader-{i}'
        (OUT/f'{name}.html').write_text(template.replace('PACKET_JSON',json.dumps(blind).replace('<','\\u003c')).replace('TASK_NAME',name))
    (OUT/'review-blind.json').write_text(json.dumps(blind,ensure_ascii=False,indent=2))
    print('Review cases',len(blind),'source intents',len(intents))
    results=[]
    for r in read('spans-validation.jsonl'):
        if r['source'] not in ('authored shifts','authored context triplet'):continue
        prediction=interpret(r['line'])
        for t in r['targets']:
            labels={e for s in prediction if s['start']<t['end'] and t['start']<s['end'] for e in s['emotions']}
            results.append(dict(id=r['id'],group=r['source'],expected=t['positive'],predicted=sorted(labels),range=[t['start'],t['end']]))
    (OUT/'baseline-diagnostic.json').write_text(json.dumps(results,indent=2))

def ingest(paths):
    corpus={r['id']:r for r in json.loads((OUT/'review-blind.json').read_text())}
    annotations=[];packets=set()
    for path in paths:
        raw=json.loads(Path(path).read_text()); packet=raw['packet']
        if packet not in {f'emotion-v2-reader-{i}' for i in (1,2,3)} or packet in packets:
            raise ValueError('Unrecognized or duplicate reader packet')
        packets.add(packet)
        for id,answers in raw['answers'].items():
            line=corpus[id]['line'];end=0
            for s in sorted(answers,key=lambda x:x['start']):
                a,b=s['start'],s['end'];labels=s['labels']
                if not (end<=a<b<=len(line) and line[a:b]==s['text'] and isinstance(labels,list) and labels and all(isinstance(x,str) and x.strip() for x in labels) and not (len(labels)>1 and {'neutral','unclear'}&set(labels))):
                    raise ValueError(f'Invalid judgment in {packet}, {id}')
                end=b
                annotations.append(dict(packet=packet,id=id,**s))
    print('\n'.join(json.dumps(r,ensure_ascii=False) for r in annotations))

if __name__=='__main__':
    if len(sys.argv)>1:ingest(sys.argv[1:])
    else:generate()
