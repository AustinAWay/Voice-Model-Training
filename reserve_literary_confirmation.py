"""Seal a second set of source passages before any further reader development."""
import hashlib
import json
import unicodedata
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile

from literary_segments import LABELS, records, shingles

ROOT = Path(__file__).resolve().parent
original = records('train') + records('validation')
authors = {row['author'] for row in original}
seen = set().union(*(shingles(row['text']) for row in original))
archive = ROOT/'data/emotion-v2/raw/reman.zip'
selected = []
with ZipFile(archive) as source:
    root = ET.fromstring(source.read('reman/reman-version1.0.xml'))
for doc in root:
    author = doc.get('author')
    normal = unicodedata.normalize('NFKD', author).encode('ascii','ignore').decode().lower()
    if author in authors or not any(s in normal for s in ('austen','bronte','dickens','shaw, george','wilde, oscar','ibsen')):
        continue
    text = doc.findtext('text')
    phrases = shingles(text)
    if not phrases or not seen.isdisjoint(phrases):
        continue
    spans = {s.get('annotation_id'):s for s in doc.findall('adjudicated/spans/span')
             if s.text == text[int(s.get('cbegin')):int(s.get('cend'))]}
    cues = set()
    for edge in doc.findall('adjudicated/relations/relation'):
        cue = spans.get(edge.get('source_annotation_id'))
        who = spans.get(edge.get('target_annotation_id'))
        if (cue is not None and who is not None and who.get('type') == 'character' and
            edge.get('type') == 'experiencer' and edge.get('annotatorId') and
            cue.get('type') in LABELS and cue.get('modifier') != 'negated'):
            cues.add((cue.get('cbegin'),cue.get('cend'),cue.get('type')))
    if cues:
        selected.append(dict(id=doc.get('doc_id'), author=author,
                             sha256=hashlib.sha256(text.encode()).hexdigest(), cues=len(cues)))
        seen.update(phrases)
manifest = dict(archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(), passages=selected)
path = ROOT/'evaluation/literary-segments/confirmation.json'
encoded = json.dumps(manifest,indent=2)+'\n'
if path.exists() and path.read_text()!=encoded:
    raise ValueError('Confirmation set already sealed with different content')
assert selected
path.write_text(encoded)
print(len(selected), 'passages;',sum(r['cues'] for r in selected),'cue labels; authors:', sorted({r['author'] for r in selected}))
