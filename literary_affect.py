"""Recover six-class training terms from WordNet-Affect and its original WordNet version."""
import csv
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from collections import defaultdict

import requests

from go_votes_data import ROOT
from literary_segments import LABELS

DIRECTORY = ROOT/'data/wordnet-affect'
BASE = 'https://raw.githubusercontent.com/leslie-huang/r-corpus/1d09062e01c68be6d4dfbe5d62e4a09a6c5c069b/data/affect_wordnet/'


def training_terms(exact, blocked, filename='terms.tsv'):
    from literary_segments import shingles
    with (DIRECTORY/filename).open() as f:
        return [(t,y,1.) for t,y in csv.reader(f,delimiter='\t')
                if t not in exact and blocked.isdisjoint(shingles(t))]


def prepare():
    for name,digest in json.loads((DIRECTORY/'sources.json').read_text()).items():
        path = DIRECTORY/'raw'/name.split('/')[-1]
        if not path.exists():
            response = requests.get(BASE+name, timeout=60)
            response.raise_for_status()
            path.parent.mkdir(exist_ok=True)
            if hashlib.sha256(response.content).hexdigest() != digest:
                raise ValueError(name)
            path.write_bytes(response.content)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(name)
    parents = defaultdict(set)
    for n in ET.parse(DIRECTORY/'raw/a-hierarchy.xml').getroot().iter('categ'):
        parents[n.get('name')].add(n.get('isa'))
    def emotions(name):
        pending,seen,labels = [name],set(),set()
        while pending:
            item = pending.pop()
            if item in seen:
                continue
            seen.add(item)
            if item in LABELS:
                labels.add(item)
            elif item in ('negative-fear','positive-fear'):
                labels.add('fear')
            else:
                pending.extend(parents[item])
        return labels
    nodes = ET.parse(DIRECTORY/'raw/a-synsets.xml').getroot()
    synsets = defaultdict(set)
    for node in nodes.iter('noun-syn'):
        synsets[node.get('id')].update(emotions(node.get('categ')))
    for node in nodes.iter():
        if node.get('noun-id'):
            synsets[node.get('id')].update(synsets[node.get('noun-id')])
    terms = defaultdict(set)
    glosses = defaultdict(set)
    for pos in ('noun','verb','adj','adv'):
        prefix = dict(noun='n',verb='v',adj='a',adv='r')[pos]
        for line in (DIRECTORY/'raw'/('data.'+pos)).read_text(encoding='latin1').splitlines():
            if not line[:1].isdigit():
                continue
            fields = line.split('|',1)[0].split()
            labels = synsets.get(prefix+'#'+fields[0])
            if labels:
                gloss = line.partition('|')[2].strip()
                definition = gloss.split('; "')[0].strip()
                for text in [definition, *re.findall(r'"([^"]+)"',gloss)]:
                    if text:
                        glosses[text.casefold()].update(labels)
                for lemma in fields[4:4+2*int(fields[3],16):2]:
                    term = re.sub(r'\((?:p|a|ip)\)$','',lemma).replace('_',' ').casefold()
                    terms[term].update(labels)
    for name,items in [('terms.tsv',terms),('senses.tsv',glosses)]:
        with (DIRECTORY/name).open('w') as f:
            writer = csv.writer(f,delimiter='\t',lineterminator='\n')
            writer.writerows((t,y) for t,ys in sorted(items.items()) for y in sorted(ys))


if __name__ == '__main__':
    prepare()
