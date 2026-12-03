"""Build the emotion corpus from archived inputs. Run with Python 3."""
import csv
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

D = Path(__file__).resolve().parent
rng = random.Random(4101)
def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]
def save(name, rows):
    (D/name).write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows))
def shuffled(rows):
    rows = list(rows)
    rng.shuffle(rows)
    return rows
def span(line, a, b, labels, scope):
    return dict(start=a,end=b,text=line[a:b],emotions=labels,scope=scope)
def make(key,group,context,line,source,case,spans,speaker='Speaker'):
    return dict(id=key,group=group,before=context,line=line,after=[],speaker=speaker,source=source,case=case,spans=spans)
def norm(s):
    return re.sub(r'[^\w]+',' ',s.casefold()).strip()

# Exact transition boundaries are authored, never inferred from punctuation alone.
second=['I\'m so grateful.', 'I envy the time she gets with you.', "I'll miss you.", 'scared of starting over.', 'Now I can breathe again.', "I'll miss our mornings."]
parts={k:[] for k in ('train','validation','test')}
for i,(split,family,ctx,line,response,case) in enumerate(csv.reader((D/'contrast.tsv').open(),delimiter='\t')):
    if '|' in response:
        cut=next(line.index(s) for s in second if s in line)
        ranges=[(0,len(line[:cut].rstrip())),(cut,len(line))]
    else:
        ranges=[(0,len(line))]
    spans=[span(line,a,b,None if l=='?' else [] if l=='-' else l.split('+'),'authored reading') for (a,b),l in zip(ranges,response.split('|'))]
    parts[split].append(make('contrast-'+str(i),'contrast/'+family,[ctx],line,'synthetic contrast',case,spans))
for i,action in enumerate((D/'routine-train.txt').read_text().splitlines()):
    for j,template in enumerate(['Please {}.', 'Could you {}?', 'I need you to {}.', 'Would you {} when you have a moment?']):
        line=template.format(action)
        parts['train'].append(make(f'routine-{i}-{j}',f'action/{i}',[],line,'synthetic routine','routine',[span(line,0,len(line),[],'authored neutral')]))
for i,line in enumerate((D/'routine-test.txt').read_text().splitlines()):
    parts['test'].append(make('request-'+str(i),'benchmark-requests',[],line,'original request','routine',[]))
for i,line in enumerate(['Roll the poster into a tube.','Which entrance opens first?','Could you log the mileage?', 'Please place the coaster under the cup.', 'Set the dial to low.', 'May I use the coat rack?', 'Can you note the batch number?', 'Bring the small tripod.', 'Put the puzzle pieces back.', 'How do I select a different font?']):
    parts['validation'].append(make('dev-request-'+str(i),'dev-requests',[],line,'original request','routine',[span(line,0,len(line),[],'authored neutral')]))
for i,(label,ctx,line) in enumerate(csv.reader((D/'facets.tsv').open(),delimiter='\t')):
    parts['train'].append(make('facet-'+str(i),'facet/'+str(i),[ctx],line,'original emotion vignette','blend' if '+' in label else 'contextual example',[span(line,0,len(line),label.split('+'),'authored reading')]))
for split in ['train','validation']:
    candidates=read(D.parent/'expanded'/f'{split}.jsonl')
    groups=shuffled(x for x in candidates if x['annotation_source']=='authored_spans')
    groups+=shuffled(x for x in candidates if x['annotation_source']=='exact_stage_direction')
    groups+=shuffled(x for x in candidates if x['annotation_source']=='authored_line')
    limit=500 if split=='train' else 100
    for x in groups:
        if len(parts[split])>=limit:break
        raw=x['spans']; source=x['annotation_source']
        spans=[span(x['line'],s['start'],s['end'],s['emotions'],'source positives only' if s['emotions'] else 'source neutral') for s in raw if s['emotions'] is not None]
        if not spans:continue
        case='mixed' if any(len(s['emotions'])>1 for s in spans) else 'span'
        r=make(x['id'],x.get('book') or x['id'].rsplit('/',1)[0],x['before'],x['line'],source,case,spans,x.get('speaker') or 'Speaker')
        r['after']=x['after'];parts[split].append(r)
for book in sorted({r['book'] for r in read(D.parent/'human-reserve.jsonl')}):
    for x in shuffled(r for r in read(D.parent/'human-reserve.jsonl') if r['book']==book)[:20]:
        r=make(x['id'],book,[x['before']],x['line'],'reserved novel','literature',[],'Speaker of the marked quotation')
        r['after']=[x['after']];parts['test'].append(r)
for a,b in [('train','test'),('validation','test'),('train','validation')]:
    assert not {norm(x['line']) for x in parts[a]} & {norm(x['line']) for x in parts[b]}
    assert not {x['group'] for x in parts[a]} & {x['group'] for x in parts[b]} - {'scenes','performance','changes','blends'}
for split,rows in parts.items():
    assert len(rows)=={'train':500,'test':200,'validation':100}[split]
    for r in rows:
        for s in r['spans']:
            assert r['line'][s['start']:s['end']]==s['text'] and s['text']
    parts[split]=shuffled(rows)

# Interleave sources for the learning curve while preserving nested sample membership.
train=parts['train']
sources=sorted({r['source'] for r in train})
queues=[[r for r in train if r['source']==src] for src in sources]
ordered=sorted(((i+.5)/len(q),j,i,r) for j,q in enumerate(queues) for i,r in enumerate(q))
train=[v[-1] for v in ordered]
for n in [100,250,500]:save(f'train-{n}.jsonl',train[:n])
save('validation.jsonl',parts['validation'])
blind=lambda r:{'id':hashlib.sha256(r['id'].encode()).hexdigest()[:14],**{k:r[k] for k in ('before','speaker','line','after')}}
pilot=[r for r in train if r['source']=='synthetic contrast']+[r for r in train if r['source']=='synthetic routine'][:8]+[r for r in train if r['source']=='authored_spans'][:16]+[r for r in train if r['source']=='exact_stage_direction'][:8]
assert len(pilot)==50
for task,rows in [('pilot',pilot),('benchmark',parts['test'])]:
    save(task+'-blind.jsonl',[blind(r) for r in rows])
    save(task+'-key.jsonl',[{'blind_id':blind(r)['id'],'source_id':r['id'],'source':r['source'],'case':r['case'],'group':r['group']} for r in rows])
    for reader in range(1,4):
        packet=shuffled([blind(r) for r in rows])
        (D/f'{task}-reader-{reader}.html').write_text((D/'reader-template.html').read_text().replace('PACKET_JSON',json.dumps(packet).replace('<','\\u003c')).replace('TASK_NAME',f'{task}-reader-{reader}'))
go=D/'goemotions'
labels=(go/'emotions.txt').read_text().splitlines()
counts={};seen=set()
for split,n in [('train',43410),('dev',5426),('test',5427)]:
    lines=list(csv.reader((go/f'{split}.tsv').open(),delimiter='\t',quoting=csv.QUOTE_NONE))
    assert len(lines)==n
    freq=Counter()
    for line,ids,key in lines:
        assert key not in seen and line
        seen.add(key);freq.update(labels[int(i)] for i in ids.split(','))
    counts[split]=dict(freq)
audit={'goemotions_label_counts':counts,'goemotions_revision':'2adf640a14f11025ae5a9d0ec493b78530d276d3','sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(go.glob('*'))},'local_source_counts':{k:dict(Counter(r['source'] for r in v)) for k,v in parts.items()},'local_case_counts':{k:dict(Counter(r['case'] for r in v)) for k,v in parts.items()},'train_assigned_labels':dict(Counter(e for r in train for s in r['spans'] for e in s['emotions'] or [])),'human_votes_collected':0}
(D/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
print(audit['local_source_counts'])
