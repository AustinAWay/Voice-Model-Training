"""Propagate fitting labels between independently supplied reactions to the same event."""
import csv
import hashlib
import io
import json
import re
import tarfile
from collections import Counter, defaultdict

import numpy as np
from scipy.sparse import coo_matrix, diags

from go_votes_data import ROOT
from literary_affect import training_terms
from literary_segments import LABELS, examples, protected_prose, shingles

DIRECTORY = ROOT/'data/atomic'
DIGEST = 'f22779944e6613044d530875dd9592a333be2e3cb83d25493b36bba7c59b2ba9'


def associations(train, held):
    archive = DIRECTORY/'raw/atomic_data.tgz'
    if hashlib.sha256(archive.read_bytes()).hexdigest()!=DIGEST:
        raise ValueError('Unexpected ATOMIC archive')
    excluded, blocked = protected_prose(held)
    groups = defaultdict(list)
    with tarfile.open(archive) as source:
        stream = io.TextIOWrapper(source.extractfile('v4_atomic_trn.csv'),encoding='utf8')
        for row in csv.DictReader(stream):
            assert row['split']=='trn'
            event = row['event'].strip().casefold()
            if event in excluded or not blocked.isdisjoint(shingles(event)):
                continue
            for role in ('xReact','oReact'):
                answers = {re.sub(r'^(?:feel(?:ing|s)?|to feel)\s+','',t.casefold().strip())
                           for t in json.loads(row[role])}
                answers = {t for t in answers if t not in ('','none') and t not in excluded and blocked.isdisjoint(shingles(t))}
                if answers:
                    groups[event,role].append(answers)
    edges = Counter()
    for ballots in groups.values():
        for i,first in enumerate(ballots):
            for second in ballots[:i]:
                scale = 1/(len(first)*len(second))
                for a in first:
                    for b in second:
                        if a!=b:
                            edges[tuple(sorted((a,b)))] += scale
    vocab = sorted({t for pair in edges for t in pair})
    ids = {t:i for i,t in enumerate(vocab)}
    i,j = zip(*[(ids[a],ids[b]) for a,b in edges])
    matrix = coo_matrix((list(edges.values()),(i,j)),shape=(len(ids),len(ids))).tocsr()
    matrix = matrix + matrix.T
    degree = np.asarray(matrix.sum(1)).ravel()
    transition = diags(1/degree) @ matrix
    seeds = np.zeros((len(ids),len(LABELS)))
    for t,y,_ in training_terms(excluded,blocked):
        if t in ids:
            seeds[ids[t],LABELS.index(y)] += 1
    for _,term,y,*_ in examples(train):
        if term.casefold() in ids:
            seeds[ids[term.casefold()],LABELS.index(y)] += 1
    seeds = (seeds>0).astype(float)
    seeded = seeds.any(1)
    seed_counts = seeds.sum(0)
    assert np.all(seed_counts>0)
    seeds /= seed_counts
    distributions = seeds.copy()
    for _ in range(8):
        distributions = .3*seeds + .7*(transition @ distributions)
    totals = distributions.sum(1,keepdims=True)
    probabilities = np.divide(distributions,totals,out=np.zeros_like(distributions),where=totals>0)
    output = [(term,LABELS[int(p.argmax())],float(p.max())) for term,p,known,freq in zip(vocab,probabilities,seeded,degree)
              if not known and freq>=3 and p.max()>=.6]
    return output,dict(roles_with_responses=len(groups),response_phrases=len(ids),seeded_phrases=int(seeded.sum()),
                       inferred_phrases=len(output),seed_counts=seed_counts.astype(int).tolist())
