import hashlib,json
from pathlib import Path
from collections import Counter,defaultdict
from literary_tales import annotated_cues,agreed_sentences,primary_votes
from literary_segments import partitions,shingles
from train_go_votes import load
digest='f2e885934c53a8bde8f4fd98eed43106ac8e1a718881c7f03d534b829293f06f'
_,_,pool,test=partitions()
used=[r['text'] for r in pool+test]+[t for t,y in primary_votes()]+[t for t,y in agreed_sentences('GrimmsAll4labsagree.txt')]+list(load('train')[0])
seen={t.casefold() for t in used}
blocked=set().union(*(shingles(t) for t in used))
rows=defaultdict(dict)
for member,t,k,y in annotated_cues('Grimms-other.tar.gz',digest):
 if t.casefold() in seen or not blocked.isdisjoint(shingles(t)) or t.casefold().count(k.casefold())!=1:continue
 rows[t,k.casefold()][Path(member).parent.name]=y
sealed=sorted((hashlib.sha256(t.encode()).hexdigest(),t.casefold().index(k),len(k),next(iter(v.values()))) for (t,k),v in rows.items() if len(v)==2 and len(set(v.values()))==1)
r=dict(archive_sha256=digest,scheme='Two annotators marked the same unique phrase and primary emotion; exclude trained and previously scored sentences and eight-word overlaps.',count=len(sealed),labels=dict(Counter(r[-1] for r in sealed)),rows_sha256=hashlib.sha256(json.dumps(sealed).encode()).hexdigest())
print(r)
Path('evaluation/literary-segments/grimm-reserve.json').write_text(json.dumps(r,indent=2)+'\n')
