"""Recover adjudicated cues from additional passages by training authors."""
from xml.etree import ElementTree
from zipfile import ZipFile

from go_votes_data import ROOT
from literary_segments import LABELS, bounds, shingles


def extra_segments(train, held):
    authors = {r['author'] for r in train}
    seen = {r['text'].casefold() for r in train+held}
    blocked = set().union(*(shingles(r['text']) for r in train+held))
    known = {r['id'] for r in train+held}
    with ZipFile(ROOT/'data/emotion-v2/raw/reman.zip') as archive:
        documents = ElementTree.fromstring(archive.read('reman/reman-version1.0.xml'))
    additions = []
    for doc in documents:
        if doc.get('author') not in authors or doc.get('doc_id') in known:
            continue
        text = doc.findtext('text')
        grams = shingles(text)
        if text.casefold() in seen or not blocked.isdisjoint(grams):
            continue
        cues = set()
        for span in doc.findall('adjudicated/spans/span'):
            label = span.get('type')
            if label not in LABELS or span.get('modifier')=='negated':
                continue
            a,b = int(span.get('cbegin')),int(span.get('cend'))
            if 0<=a<b<=len(text) and span.text==text[a:b]:
                cues.add((a,b,label))
        if cues:
            seen.add(text.casefold())
            blocked.update(grams)
            for a,b,label in sorted(cues):
                start,end=max(bounds(text),key=lambda span:max(0,min(span[1],b)-max(span[0],a)))
                if start<b and end>a:
                    additions.append((doc.get('doc_id'),text[start:end],text[a:b],label))
    return additions
