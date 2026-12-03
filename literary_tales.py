"""Use Alm's Potter and Andersen high-agreement sentences; reserve Grimm."""
import ast
import hashlib
import re
import tarfile
from collections import Counter, defaultdict

import requests
from go_votes_data import ROOT
from literary_segments import shingles

SOURCE = 'https://people.rc.rit.edu/coagla/affectdata/'
FILES = {
    'Potter167All4labsagree.txt':'2d943055e6d26311f1ebd19b1b0a8616beaf33766f9ba4dedd07b9ea6b7035b7',
    'hcand460All4labsagree.txt':'1d59a14f5362dfa47ce286c88c5c3795e6a1aab6aeab7d5a21f7cd54e1c10ffc',
    'GrimmsAll4labsagree.txt':'b4c0bc1e6c7dd919a68c47f5d8f586f3245949f21af4044a7f1caaac397d20b3',
}
LABEL = {'3':'fear', '4':'joy', '6':'sadness', '7':'surprise'}


ARCHIVES = {'Potter.tar.gz':'463819280e040d55674f24efe36ca562f152b016b15f0cc56cae76854e15db10',
            'HCAndersen.tar.gz':'199758298e936b46d0a0ff8160410c67621135391c70da4b098da3a9c1f88a81'}
CODES = {'A':'anger','D':'disgust','F':'fear','H':'joy','Sa':'sadness','Su+':'surprise','Su-':'surprise'}


def source_file(name, digest):
    path = ROOT / 'data/literary-tales/raw' / name
    if not path.exists():
        response = requests.get(SOURCE + name, timeout=30)
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest() != digest:
            raise ValueError(f'Unexpected download for {name}')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(response.content)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f'Unexpected local contents for {name}')
    return path


def agreed_sentences(name):
    text = source_file(name, FILES[name]).read_text(encoding='cp1252')
    for line in text.splitlines():
        match = re.fullmatch(r'\d+@(\d+)@(.+)', line.strip())
        if match and match[1] in LABEL:
            yield match[2], LABEL[match[1]]


def primary_votes():
    votes = defaultdict(list)
    for name, digest in ARCHIVES.items():
        with tarfile.open(source_file(name, digest)) as archive:
            for member in archive:
                if member.isfile() and member.name.endswith('.emmood'):
                    for line in archive.extractfile(member):
                        fields = line.decode('cp1252', errors='replace').split('\t', 3)
                        if len(fields) == 4:
                            votes[fields[3].strip()].extend(fields[1].split(':'))
    return votes.items()


def training_sentences(held_out, *, individual=False):
    grimm = 'GrimmsAll4labsagree.txt'
    protected = [row['text'] for row in held_out] + [text for text, _ in agreed_sentences(grimm)]
    seen = {text.casefold() for text in protected}
    blocked = set().union(*(shingles(text) for text in protected))
    rows = primary_votes() if individual else (
        row for name in FILES if name != grimm for row in agreed_sentences(name)
    )
    for text, target in rows:
        if text.casefold() in seen or not blocked.isdisjoint(shingles(text)):
            continue
        seen.add(text.casefold())
        if individual:
            for code, count in Counter(target).items():
                if code in CODES:
                    yield text, CODES[code], count / len(target)
        else:
            yield text, target, 1.0


def story_cues():
    archives = {
        'Potter-other.tar.gz': '6b9d857d5d0818e77bc6dfe4622c9c94f9ab5e084e2a8d2b38a582dc3e681a2d',
        'HCAndersen-other.tar.gz': '6fd76babaa8585bfc34f66dc2ce991814aa6191ad768e164f270e0d202372672',
    }
    for name, digest in archives.items():
        for _, sentence, cue, label in annotated_cues(name, digest):
            yield sentence, cue, label


def annotated_cues(name, digest):
    with tarfile.open(source_file(name, digest)) as archive:
        for member in archive:
            if not member.isfile():
                continue
            for line in archive.extractfile(member):
                fields = line.decode('cp1252', errors='replace').split('\t')
                if len(fields) < 14 or fields[1] not in CODES or not fields[11].startswith('['):
                    continue
                for cue in ast.literal_eval(fields[11]):
                    cue = cue.strip()
                    if cue and cue.casefold() in fields[13].casefold():
                        yield member.name, fields[13].strip(), cue, CODES[fields[1]]
