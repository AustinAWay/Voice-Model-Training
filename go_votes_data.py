"""Fetch the individual ratings and reconstruct the previous thread-disjoint splits."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent
DATA = ROOT/'data/emotion-v2/prepared'
RAW = ROOT/'data/go-votes/raw'
OUT = ROOT/'evaluation/go-votes'
LABELS = (ROOT/'data/emotion-v1/goemotions/emotions.txt').read_text().splitlines()
SOURCE = 'https://storage.googleapis.com/gresearch/goemotions/data/full_dataset/'

def prepare():
    manifest = json.loads((DATA/'manifest.json').read_text())
    votes = defaultdict(lambda: defaultdict(set))
    raw_rows = 0
    RAW.mkdir(parents=True,exist_ok=True)
    for i in range(1,4):
        name=f'goemotions_{i}.csv'
        path=RAW/name
        if not path.exists():
            response=requests.get(SOURCE+name,timeout=90)
            response.raise_for_status()
            assert hashlib.sha256(response.content).hexdigest()==manifest['raw_sha256'][name]
            path.write_bytes(response.content)
        assert hashlib.sha256(path.read_bytes()).hexdigest()==manifest['raw_sha256'][name]
        with path.open() as stream:
            for row in csv.DictReader(stream):
                raw_rows+=1
                selected=tuple(e for e in LABELS if row[e]=='1')
                votes[row['id']][row['rater_id']].add((row['example_very_unclear']=='True',selected))
    report=dict(raw_rows=raw_rows,unique_comments=len(votes),splits={})
    used_threads=set();used_text=set()
    for split in ['train','dev','test']:
        data=[];threads=set()
        for line in (DATA/f'comments-{split}.jsonl').open():
            r=json.loads(line)
            valid=[]
            for judgments in votes[r['id']].values():
                if len(judgments)!=1: continue
                unclear,selected=next(iter(judgments))
                if not unclear and selected and not ('neutral' in selected and len(selected)>1):
                    valid.append(selected)
            counts=Counter(e for selected in valid for e in selected)
            assert len(valid)==r['valid_readers'] and counts==r['positive_votes']
            assert r['thread'] not in used_threads and r['text'] not in used_text
            threads.add(r['thread'])
            data.append(dict(id=r['id'],text=r['text'],readers=len(valid),counts=[counts[e] for e in LABELS]))
        used_threads.update(threads);used_text.update(r['text'] for r in data)
        (RAW/f'{split}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in data))
        report['splits'][split]=dict(comments=len(data),valid_votes=sum(r['readers'] for r in data),
            disputed=sum(any(0<c<r['readers'] for c in r['counts']) for r in data))
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'data.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)

if __name__=='__main__':prepare()
