"""Use Alm's Potter and Andersen high-agreement sentences; reserve Grimm."""
import hashlib
import re

import requests
from go_votes_data import ROOT

SOURCE = 'https://people.rc.rit.edu/coagla/affectdata/'
FILES = {
    'Potter167All4labsagree.txt':'2d943055e6d26311f1ebd19b1b0a8616beaf33766f9ba4dedd07b9ea6b7035b7',
    'hcand460All4labsagree.txt':'1d59a14f5362dfa47ce286c88c5c3795e6a1aab6aeab7d5a21f7cd54e1c10ffc',
    'GrimmsAll4labsagree.txt':'b4c0bc1e6c7dd919a68c47f5d8f586f3245949f21af4044a7f1caaac397d20b3',
}
LABEL = {'3':'fear', '4':'joy', '6':'sadness', '7':'surprise'}


def load():
    data = {}
    for name, digest in FILES.items():
        path = ROOT/'data/literary-tales/raw'/name
        if not path.exists():
            response = requests.get(SOURCE+name, timeout=30)
            response.raise_for_status()
            assert hashlib.sha256(response.content).hexdigest() == digest
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(response.content)
        content = path.read_bytes()
        assert hashlib.sha256(content).hexdigest() == digest
        rows = []
        for line in content.decode('cp1252').splitlines():
            match = re.match(r'^(\d+)@(\d+)@(.+)$', line.strip())
            if match and match[2] in LABEL:
                rows.append((match[3], LABEL[match[2]]))
        data[name] = rows
    return data


if __name__ == '__main__':
    print({k:len(v) for k,v in load().items()})
