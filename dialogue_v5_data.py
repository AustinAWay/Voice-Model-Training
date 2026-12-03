import hashlib
import json
import re
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / 'data/dialogue-v5/raw/data.zip'
OUT = ROOT / 'models/dialogue-v5'
AUDIT = ROOT / 'evaluation/dialogue-v5'
LABELS = ['no emotion', 'anger', 'disgust', 'fear', 'happiness', 'sadness', 'surprise']

def partitions():
    with ZipFile(ARCHIVE) as z:
        documents = json.loads(z.read('data/dialogues.json'))
    splits, seen = {}, set()
    for split in ('test', 'validation', 'train'):
        kept, signatures = [], set()
        for doc in documents:
            if doc['data_split'] != split:
                continue
            text = [t['utterance'] for t in doc['turns']]
            long_turns = {' '.join(words) for t in text for words in [re.findall(r'\w+', t.casefold())] if len(words) >= 6}
            signatures.update(long_turns)
            if long_turns & seen:
                continue
            kept.append((doc['dialogue_id'], text, [LABELS.index(t['emotion']) for t in doc['turns']]))
        seen.update(signatures)
        splits[split] = kept
    return splits

if __name__ == '__main__':
    report = {s: {'dialogs': len(ds), 'turns': sum(len(t) for _,t,_ in ds)}
              for s,ds in partitions().items()}
    report['archive_sha256'] = hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()
    (AUDIT/'split.json').write_text(json.dumps(report, indent=2)+'\n')
    print(report)
