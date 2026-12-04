"""Snapshot a completed audition and verify every archived byte."""
import argparse
import fcntl
import hashlib
from pathlib import Path
import tempfile
import zipfile

from pilot import OUTPUT, fingerprint
from review import package


def backup(root, dest):
    if root.resolve() in dest.resolve().parents:
        raise ValueError("Choose a backup location outside the run folder.")
    with (root/"worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        package(root)
        files=[p for p in root.iterdir() if p.is_file() and p.name!="worker.lock"]
        with tempfile.NamedTemporaryFile(dir=dest.parent) as tmp:
            with zipfile.ZipFile(tmp.name,"w") as z:
                for p in files:
                    z.write(p,p.name)
            with zipfile.ZipFile(tmp.name) as z:
                for p in files:
                    if hashlib.sha256(z.read(p.name)).hexdigest()!=fingerprint(p):
                        raise ValueError(f"Backup mismatch: {p.name}")
            import os
            os.link(tmp.name,dest)
    print(f"Verified {len(files)} files in {dest}")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",choices=["live","rehearsal"])
    p.add_argument("destination",type=Path)
    a=p.parse_args()
    backup(OUTPUT/a.run,a.destination)
