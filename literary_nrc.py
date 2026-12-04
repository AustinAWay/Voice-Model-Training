"""Load word-level human associations for noncommercial research training."""
import csv
import hashlib
import io
from collections import defaultdict
from zipfile import ZipFile

from go_votes_data import ROOT
from literary_segments import LABELS, shingles


def associations(excluded,blocked):
    path=ROOT/'data/nrc-emolex/raw/EmoLex.zip'
    with ZipFile(path) as archive:
        data=archive.read('NRC-Emotion-Lexicon/NRC-Emotion-Lexicon-Wordlevel-v0.92.txt')
    if hashlib.sha256(data).hexdigest()!='02c661544f4f12ae0c14f9576a10959e8d39a151bb091e455a71a08dcaa2535a':
        raise ValueError('Unexpected English EmoLex table')
    labels=defaultdict(set)
    for term,emotion,value in csv.reader(io.StringIO(data.decode()),delimiter='\t'):
        if emotion in LABELS and value=='1' and term not in excluded and blocked.isdisjoint(shingles(term)):
            labels[term].add(emotion)
    return [(term,label,1/len(ys)) for term,ys in sorted(labels.items()) for label in sorted(ys)]
