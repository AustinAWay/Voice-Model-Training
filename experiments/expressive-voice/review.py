"""Build private blind ballots and export verified, listener-approved training rows."""
import argparse
import base64
import collections
import hashlib
import json
from pathlib import Path
import random
import sqlite3

from pilot import OUTPUT, fingerprint, save_json


def package(root):
    config = json.loads((root/"manifest.json").read_text())
    db = sqlite3.connect(f"file:{root/'ledger.sqlite'}?mode=ro", uri=True)
    try:
        stored = {i:(sha,frames) for i,sha,frames in db.execute("SELECT id,sha,frames FROM clips")}
    finally:
        db.close()
    rows = []
    for item in config["scripts"]:
        path = root / (item["id"]+".wav")
        sha, frames = stored.get(item["id"], (None,None))
        if not sha or not path.exists() or fingerprint(path)!=sha:
            raise ValueError("Incomplete or damaged audio: "+item["id"])
        rows.append(dict(item, audio=path.name, sha256=sha, seconds=frames/24000))
    run = hashlib.sha256(json.dumps([config,rows],sort_keys=True).encode()).hexdigest()
    return config,rows,run


def token(run, rid):
    return hashlib.sha256((run+rid).encode()).hexdigest()[:20]


def ballot(root, rows, run, listener):
    rng = random.Random(run+str(listener))
    groups = collections.defaultdict(list)
    for r in rows:
        if r["split"] != "test":
            groups[r["scene"]].append(r)
    for variants in groups.values():
        rng.shuffle(variants)
    trials = []
    for j in range(3):
        scenes = list(groups)
        rng.shuffle(scenes)
        for scene in scenes:
            r = groups[scene][j]
            choices = r["options"].copy()
            rng.shuffle(choices)
            audio = base64.b64encode((root/r["audio"]).read_bytes()).decode()
            trials.append(dict(id=token(run,r["id"]),choices=choices,transcript=r["transcript"],audio=audio, shift=r["offset"]>0))
    header="Offline rehearsal · test tones" if root.name=="rehearsal" else "Voice audition"
    template=Path(__file__).with_name("ballot.html").read_text()
    page=template.replace("PILOT_TITLE",header).replace("PILOT_STATE",json.dumps(dict(run=run,listener=listener,trials=trials)))
    (root/f"listener-{listener}.html").write_text(page)


def score(root, config, rows, run, paths):
    items={token(run,r["id"]):r for r in rows if r["split"]!="test"}
    ratings=collections.defaultdict(list)
    listeners=set()
    for p in paths:
        b=json.loads(p.read_text())
        if b["run"]!=run or b["listener"] not in (1,2,3) or b["listener"] in listeners:
            raise ValueError("Wrong run or duplicate listener.")
        listeners.add(b["listener"])
        if set(b["answers"])!=set(items):
            raise ValueError("Incomplete ballot or unexpected trials.")
        for k,a in b["answers"].items():
            if a["cue"] not in [*items[k]["options"],"none"] or type(a["naturalness"])!=int or not 1<=a["naturalness"]<=5 or type(a["words_ok"])!=bool:
                raise ValueError("Invalid rating.")
            ratings[k].append(a)
    if len(listeners)!=3:
        raise ValueError("Three separate completed ballots required.")
    counts=collections.defaultdict(lambda:[0,0])
    approved=[]
    for k,r in items.items():
        votes=ratings[k]
        keep=sum(a["cue"]==r["cue"] and a["naturalness"]>=4 and a["words_ok"] for a in votes)>=2
        counts[r["cue"]][0]+=int(keep)
        counts[r["cue"]][1]+=1
        if keep:
            approved.append(dict(r,voice=config["voice"],model=config["model"],ratings=votes))
    report=dict(run=run,approved=len(approved),reviewed=len(items),by_cue=dict(counts),
                meets_overall_gate=len(approved)>=.8*len(items), reserved_test=sum(r["split"]=="test" for r in rows))
    for split in ("train","dev"):
        out=root/f"approved-{split}.jsonl"
        tmp=out.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r)+"\n" for r in approved if r["split"]==split))
        tmp.replace(out)
    save_json(root/"ratings-summary.json",report)
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",choices=["live","rehearsal"])
    p.add_argument("action",choices=["ballots","score"])
    p.add_argument("files",nargs="*",type=Path)
    args=p.parse_args()
    root=OUTPUT/args.run
    config,rows,run=package(root)
    if args.action=="ballots":
        for n in (1,2,3):
            ballot(root,rows,run,n)
    else:
        score(root,config,rows,run,args.files)
