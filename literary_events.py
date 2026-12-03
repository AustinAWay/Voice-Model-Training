"""Load six self-reported emotions from the licensed crowd-enVent release."""
import csv
import hashlib
import io
from collections import defaultdict
from zipfile import ZipFile

from literary_segments import LABELS
from go_votes_data import ROOT


def event_examples():
    path = ROOT/'data/crowd-envent/raw/crowd-enVent2023.zip'
    if hashlib.sha256(path.read_bytes()).hexdigest() != '61c22527795669a0556df8d7441d3a7bf13ef8b2266b0433881645e92bf885e6':
        raise ValueError('Unexpected crowd-enVent archive')
    responses = defaultdict(set)
    with ZipFile(path) as archive, archive.open('corpus/crowd-enVent_generation.tsv') as raw:
        for row in csv.DictReader(io.TextIOWrapper(raw, encoding='utf-8-sig'), delimiter='\t'):
            text = row['hidden_emo_text'].strip().casefold()
            if text and row['emotion'] in LABELS:
                responses[text].add(row['emotion'])
    return [(t,next(iter(ys)),1.) for t,ys in sorted(responses.items()) if len(ys)==1]
