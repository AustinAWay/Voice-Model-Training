"""Build scoped training targets and a separate, unlabeled collection queue."""
import csv
import hashlib
from itertools import combinations
from roles import import_roles
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE / 'raw'
OLD = HERE.parent / 'emotion-v1'
OUT = HERE / 'prepared'
OUT.mkdir(exist_ok=True)

def read(path):
    with path.open() as f:
        return [json.loads(line) for line in f]

def save(name, rows):
    with (OUT/name).open('w') as f:
        for row in rows:
            print(json.dumps(row,ensure_ascii=False,separators=(',',':')),file=f)

def key(text):
    return ' '.join(re.findall(r'\w+',unicodedata.normalize('NFKC',text).casefold()))

def tsv(path):
    return csv.reader(path.read_text().splitlines(),delimiter='\t',quoting=csv.QUOTE_NONE)

public=(OLD/'goemotions/emotions.txt').read_text().splitlines()
vocab=sorted(set(public)-{'neutral'}|set('acceptance anxious awe boredom compassion contempt envy hope jealousy loneliness longing suspicion'.split()))
aliases={'sad':'sadness','amused':'amusement','surprised':'surprise'}
def judgment(a,b,state,yes=(),assessed=()):
    assert set(yes)<=set(assessed)<=set(vocab)
    return dict(start=a,end=b,state=state,positive=sorted(yes),assessed=sorted(assessed))

def authored(a,b,value):
    if value=='neutral':return judgment(a,b,'neutral',[],vocab)
    if value=='unclear':return judgment(a,b,'unclear')
    labels=value.split('+')
    return judgment(a,b,'positive',labels,labels)

def record(id,line,before,after,speaker,source,group,case,targets):
    return dict(id=id,line=line,before=before,after=after,speaker=speaker,source=source,group=group,case=case,targets=targets)

rows={}; stats=Counter()
for split,file in [('train','train-500.jsonl'),('validation','validation.jsonl')]:
    rows[split]=[]
    for r in read(OLD/file):
        targets=[]
        for s in r['spans']:
            a,b=s['start'],s['end']
            assert r['line'][a:b]==s['text']
            labels=s['emotions']
            if labels is None: targets.append(judgment(a,b,'unclear'));continue
            if not labels:targets.append(authored(a,b,'neutral'));continue
            yes={aliases.get(e,e) for e in labels}-{'hostile','warm'}
            if yes:targets.append(judgment(a,b,'positive',yes,yes))
            else:stats['tone_only_targets_omitted']+=1
        if targets:
            rows[split].append(record('v1/'+r['id'],r['line'],r['before'],r['after'],r['speaker'],r['source'],r['group'],r['case'],targets))

absences={}
for group,i,left,j,right in tsv(HERE/'checked-absences.tsv'):
    absences[group,int(i)]=left.split(',')
    absences[group,int(j)]=right.split(',')
for split,group,line,*pairs in tsv(HERE/'context.tsv'):
    for i in range(0,len(pairs),2):
        target=authored(0,len(line),pairs[i+1])
        negatives=absences.get((group,i//2),[])
        assert not set(negatives)&set(target['positive']) and set(negatives)<=set(vocab)
        target['assessed']=sorted(set(target['assessed'])|set(negatives))
        rows[split].append(record(f'context/{group}/{i//2}',line,[pairs[i]],[],'speaker','authored context triplet',group,'same words, different context',[target]))
for i,(split,context,*parts) in enumerate(tsv(HERE/'shifts.tsv')):
    line=' '.join(parts[::2]);offset=0;targets=[]
    for phrase,value in zip(parts[::2],parts[1::2]):
        targets.append(authored(offset,offset+len(phrase),value));offset+=len(phrase)+1
    rows[split].append(record(f'shift/{i}',line,[context],[],'speaker','authored shifts',f'shift/{i}','within-line changes',targets))

for i,(label,absent,context,phrase,tail) in enumerate(tsv(HERE/'coverage.tsv')):
    line=phrase+' '+tail
    target=judgment(0,len(phrase),'positive',[label],[label,absent])
    rows['train'].append(record(f'coverage/{i}',line,[context],[],'speaker','authored rare-label span',f'coverage/{i}','reviewed contrast',[target]))
review={id:state for state,ids in tsv(HERE/'reviewed-massive.tsv') for id in ids.split()}
requests=read(RAW/'massive-en-US.jsonl')
assert set(review)<={r['id'] for r in requests if r['partition']=='train'}
protected={key(r['line']) for r in read(OLD/'benchmark-blind.jsonl')}
reserved=set(protected)|{key(r['line']) for r in rows['validation']}
for r in requests:
    if r['id'] not in review or key(r['utt']) in reserved:continue
    rows['train'].append(record('massive/'+r['id'],r['utt'],[],[],'requester','MASSIVE · assistant-reviewed',r['intent'],'assistant request',[authored(0,len(r['utt']),review[r['id']])]))
for split,items in rows.items():
    assert not {key(r['line']) for r in items}&protected
    assert len({r['id'] for r in items})==len(items)
    for r in items:
        last=0
        for s in r['targets']:
            assert last<=s['start']<s['end']<=len(r['line']);last=s['end']
    save('spans-'+split+'.jsonl',items)
assert not {key(r['line']) for r in rows['train']}&reserved
# Preserve all actual votes. Unclear/empty votes have no emotion supervision.
raw={};seen_votes=set()
for p in sorted(RAW.glob('goemotions_*.csv')):
    for x in csv.DictReader(p.open()):
        id=x['id']; r=raw.setdefault(id,dict(id=id,text=x['text'],thread=x['link_id'],votes=[]))
        assert r['text']==x['text'] and r['thread']==x['link_id']
        labels=[e for e in public if x[e]=='1']
        vote=(x['rater_id'],x['example_very_unclear']=='True',tuple(labels))
        if (id,vote) in seen_votes:
            stats['duplicate_identical_votes']+=1;continue
        seen_votes.add((id,vote))
        r['votes'].append(dict(rater=vote[0],unclear=vote[1],labels=labels))
assert len(raw)>58000
official={}
for split in ['test','dev','train']:
    for _,__,id in tsv(OLD/'goemotions'/f'{split}.tsv'):
        official[id]=split
assert set(official)<=raw.keys()
# A rater with inconsistent submissions cannot count twice in the soft target.
def summarize(r):
    votes=defaultdict(list)
    for v in r['votes']:votes[v['rater']].append(v)
    valid=[v[0]['labels'] for v in votes.values() if len(v)==1 and not v[0]['unclear'] and v[0]['labels'] and not ('neutral' in v[0]['labels'] and len(v[0]['labels'])>1)]
    counts=Counter(e for labels in valid for e in labels)
    return dict(valid_readers=len(valid),positive_votes=dict(sorted(counts.items())),mixed_readers=sum(len(labels)>1 for labels in valid))
# Keep official split direction. Drop overlaps with protected downstream texts,
# previous splits' threads, or any already-used normalized comment.
blocked_text=reserved|{key(r['line']) for r in rows['train']};thread_owner={}
all_counts={}; registered=set()
for split in ['test','dev','train']:
    out=[]
    for id in sorted(i for i in official if official[i]==split):
        r=raw[id];k=key(r['text'])
        if not k or k in blocked_text or k in registered:stats['duplicate_or_reserved_comments']+=1;continue
        if thread_owner.get(r['thread'],split)!=split:stats['cross_split_thread_comments_removed']+=1;continue
        sums=summarize(r)
        if not sums['valid_readers']:stats['no_valid_votes']+=1;continue
        thread_owner[r['thread']]=split;registered.add(k)
        out.append(dict(**r,**sums))
    save('comments-'+split+'.jsonl',out);all_counts[split]=len(out)
    if split=='train':
        stats['train_comments_with_unanimous_neutral']=sum(r['valid_readers']>=2 and r['positive_votes'].get('neutral',0)==r['valid_readers'] for r in out)
        stats['train_comments_two_readers_same_blend']=sum(any(n>=2 for n in Counter(pair for v in r['votes'] if not v['unclear'] for pair in combinations(sorted(set(v['labels'])-{'neutral'}),2)).values()) for r in out if len({v['rater'] for v in r['votes']})==len(r['votes']))
# Intent is useful for balanced collection; the unreviewed utterances have no emotion labels.
queue=[dict(id='massive/'+r['id'],text=r['utt'],intent=r['intent'],scenario=r['scenario'],source_split=r['partition']) for r in requests if r['partition']=='train' and r['id'] not in review and key(r['utt']) not in blocked_text]
save('request-annotation-pool.jsonl',queue)
save('benchmark-blind.jsonl',read(OLD/'benchmark-blind.jsonl'))
manifest=dict(vocabulary=vocab,comment_assessed=public,raw_votes=sum(len(r['votes']) for r in raw.values()),raw_comments=len(raw),comment_rows=all_counts,span_rows={k:len(v) for k,v in rows.items()},span_targets={k:sum(len(r['targets']) for r in v) for k,v in rows.items()},span_support={k:dict(Counter(e for r in v for s in r['targets'] for e in s['positive'])) for k,v in rows.items()},raw_massive=len(requests),request_annotation_pool=len(queue),pool_intents=len(set(r['intent'] for r in queue)),reviewed_requests=sum(r['id'].startswith('massive/') for r in rows['train']),audit=dict(stats),raw_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(RAW.iterdir()) if p.is_file()})
roles,role_audit=import_roles(RAW/'reman.zip',[r['line'] for r in read(OLD/'benchmark-blind.jsonl')])
for split,docs in roles.items():
    save('roles-'+split+'.jsonl',docs)
manifest['roles']={k:{'passages':len(v),'cue_experiencer_links':sum(len(r['relations']) for r in v)} for k,v in roles.items()}
manifest['role_audit']=role_audit
(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print({k:v for k,v in manifest.items() if k not in ('vocabulary','comment_assessed','span_support','raw_sha256')})
