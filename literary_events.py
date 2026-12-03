"""Load six self-reported emotions from the licensed crowd-enVent release."""
import csv
import hashlib
import io
from collections import Counter, defaultdict
from zipfile import ZipFile

from literary_segments import LABELS, examples, shingles
from literary_tales import training_sentences
from go_votes_data import ROOT


def event_examples(reader_votes=False):
    path = ROOT/'data/crowd-envent/raw/crowd-enVent2023.zip'
    if hashlib.sha256(path.read_bytes()).hexdigest() != '61c22527795669a0556df8d7441d3a7bf13ef8b2266b0433881645e92bf885e6':
        raise ValueError('Unexpected crowd-enVent archive')
    responses = defaultdict(set)
    texts = {}
    with ZipFile(path) as archive, archive.open('corpus/crowd-enVent_generation.tsv') as raw:
        for row in csv.DictReader(io.TextIOWrapper(raw, encoding='utf-8-sig'), delimiter='\t'):
            text = row['hidden_emo_text'].strip().casefold()
            if text:
                texts[row['text_id']] = text
            if text and row['emotion'] in LABELS:
                responses[text].add(row['emotion'])
    if reader_votes:
        votes = defaultdict(Counter)
        with ZipFile(path) as archive, archive.open('corpus/crowd-enVent_validation.tsv') as raw:
            for row in csv.DictReader(io.TextIOWrapper(raw, encoding='utf-8-sig'), delimiter='\t'):
                text = texts.get(row['text_id'])
                if text:
                    votes[text][row['emotion']] += 1
        return [(text, label, count/sum(counts.values())) for text, counts in sorted(votes.items())
                for label, count in counts.items() if label in LABELS]
    return [(t,next(iter(ys)),1.) for t,ys in sorted(responses.items()) if len(ys)==1]


def event_training_rows(train, held):
    """Segment, cue and auxiliary passage labels in baseline fitting order."""
    rows = examples(train)
    texts = [(r[i], r[2], 1.) for i in (0,1) for r in rows]
    texts.extend((t,y,.7*w) for t,y,w in training_sentences(held, individual=True))
    protected = {r['text'].casefold() for r in held}
    blocked = set().union(*(shingles(t) for t in protected))
    texts.extend((t,y,.175*w) for t,y,w in event_examples()
                 if t not in protected and blocked.isdisjoint(shingles(t)))
    return texts
