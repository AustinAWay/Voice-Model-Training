"""Read both primary-emotion votes separately from Alm's original archives."""
import hashlib
import tarfile
from collections import defaultdict

import requests

from literary_tales import ROOT, SOURCE

ARCHIVES = {'Potter.tar.gz':'463819280e040d55674f24efe36ca562f152b016b15f0cc56cae76854e15db10',
            'HCAndersen.tar.gz':'199758298e936b46d0a0ff8160410c67621135391c70da4b098da3a9c1f88a81'}
CODES = {'A':'anger','D':'disgust','F':'fear','H':'joy','Sa':'sadness','Su+':'surprise','Su-':'surprise'}


def primary_votes():
    votes = defaultdict(list)
    for name,digest in ARCHIVES.items():
        path = ROOT/'data/literary-tales/raw'/name
        if not path.exists():
            response=requests.get(SOURCE+name,timeout=30)
            response.raise_for_status()
            assert hashlib.sha256(response.content).hexdigest()==digest
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(response.content)
        assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
        with tarfile.open(path) as archive:
            for member in archive:
                if not member.isfile() or not member.name.endswith('.emmood'):
                    continue
                for line in archive.extractfile(member).read().decode('cp1252',errors='replace').splitlines():
                    fields=line.split('\t',3)
                    if len(fields)!=4:
                        continue
                    _,primary,_,text=fields
                    votes[text.strip()].extend(primary.split(':'))
    return votes


if __name__=='__main__':
    votes=primary_votes()
    print(len(votes),'distinct sentences;',sum(any(v in CODES for v in group) for group in votes.values()),'with emotional votes')
