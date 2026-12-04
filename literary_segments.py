"""Preserve the historical cue-weighted test while training on distinct authors."""
import json
import re
from collections import Counter
from functools import lru_cache

from sklearn.model_selection import GroupShuffleSplit
from go_votes_data import DATA
from segment_reader import segment_ranges

LABELS = ('anger', 'disgust', 'fear', 'joy', 'sadness', 'surprise')


def records(split):
    path = DATA / f'roles-{split}.jsonl'
    return [json.loads(line) for line in path.read_text().splitlines()]


def shingles(text):
    words = re.findall(r"\w+", text.casefold())
    return {tuple(words[i:i+8]) for i in range(len(words)-7)}


def protected_prose(held):
    from go_votes_data import ROOT
    import tarfile
    excluded = {r['text'].casefold() for r in held}
    with tarfile.open(ROOT/'data/literary-tales/raw/Grimms-other.tar.gz') as archive:
        for member in archive:
            if member.isfile():
                for line in archive.extractfile(member):
                    fields = line.decode('cp1252',errors='replace').split('\t',14)
                    if len(fields)>=14:
                        excluded.add(fields[13].strip().casefold())
    blocked = set().union(*(shingles(t) for t in excluded))
    return excluded, blocked


def independent(rows, reserved):
    authors = {r['author'] for r in reserved}
    phrases = set().union(*(shingles(r['text']) for r in reserved))
    return [r for r in rows if r['author'] not in authors and
            phrases.isdisjoint(shingles(r['text']))]


def partitions():
    test = records('validation')
    pool = independent(records('train'), test)
    train_ids, dev_ids = next(GroupShuffleSplit(n_splits=1, test_size=.22, random_state=17)
                              .split(pool, groups=[r['author'] for r in pool]))
    dev = [pool[i] for i in dev_ids]
    return independent([pool[i] for i in train_ids], dev), dev, pool, test


@lru_cache(maxsize=2048)
def bounds(text):
    return tuple(segment_ranges(text))


def examples(rows):
    result = []
    for r in rows:
        text = r['text']
        spans = bounds(text)
        cues = sorted({(c['start'], c['end'], c['type']) for edge in r['relations']
                       for c in [edge['cue']] if edge['relation_annotators'] and
                       c['modifier'] != 'negated' and c['type'] in LABELS})
        for left, right, label in cues:
            def overlap(pair):
                return max(0, min(right, pair[1]) - max(left, pair[0]))
            a, b = max(spans, key=overlap)
            assert overlap((a, b)) > 0
            result.append((text[a:b], text[left:right], label, r['id'], a, b))
    return result


if __name__ == '__main__':
    train, dev, pool, test = partitions()
    held = examples(test)
    assert len(held) == 256
    groups = {}
    for _, _, label, passage, a, b in held:
        groups.setdefault((passage, a, b), Counter())[label] += 1
    print('Passages by partition:', list(map(len, (train, dev, pool, test))))
    print('Best possible one label per segment:', sum(max(c.values()) for c in groups.values()), '/', len(held))


def additional_cues(rows):
    """Collect verified standalone and alternative cue spans in fitting passages."""
    import xml.etree.ElementTree as ET
    from zipfile import ZipFile
    from go_votes_data import ROOT

    passages = {r['id']: r for r in rows}
    result = []
    with ZipFile(ROOT / 'data/emotion-v2/raw/reman.zip') as archive:
        docs = ET.fromstring(archive.read('reman/reman-version1.0.xml'))
    for doc in docs:
        row = passages.get(doc.get('doc_id'))
        if row is None or doc.findtext('text') != row['text']:
            continue
        seen = {(c['start'], c['end'], c['type']) for edge in row['relations'] for c in [edge['cue']]}
        for cue in doc.findall('./*/spans/span'):
            label = cue.get('type')
            if label not in LABELS or cue.get('modifier') == 'negated':
                continue
            a, b = int(cue.get('cbegin')), int(cue.get('cend'))
            if (a,b,label) in seen or not cue.text or cue.text != row['text'][a:b]:
                continue
            seen.add((a,b,label))
            result.append((cue.text, label, 1.0))
    return result
