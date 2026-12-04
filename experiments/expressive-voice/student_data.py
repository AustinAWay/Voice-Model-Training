"""Acquire disjoint, reusable narrated paragraphs within the existing pilot ledger."""
import fcntl
import getpass
import json
import random
import re
import sqlite3
import sys
import wave
import xml.etree.ElementTree as ET
from decimal import Decimal
from pilot import CAP, HERE, OUTPUT, charge, reserved_spend, fingerprint, save_json, synthesis

LIVE = OUTPUT / "live"
DATA = OUTPUT / "student-data"


def plan():
    base = HERE.parents[1]/"data/narrative-pretraining/raw"
    chapters = sorted(base.glob("*/chapter-*.xhtml"))
    rng = random.Random(1204)
    rng.shuffle(chapters)
    rows = []
    for chapter in chapters:
        paragraphs = [" ".join("".join(p.itertext()).split()) for p in ET.parse(chapter).iter() if p.tag.endswith("}p")]
        parts = [p for p in paragraphs if 110 <= len(p) <= 550 and not re.search(r"[\[\]0-9]",p)]
        if len(parts)<6:
            continue
        rng.shuffle(parts)
        text = ""
        for p in parts:
            if len(text)+len(p)>1400:
                continue
            text += ("\n" if text else "")+p
        cue = rng.choice(["neutral","neutral","curious","relieved","worried","amused","disappointed"])
        prompt = text if cue=="neutral" else f"[{cue}] {text}"
        rows.append(dict(id=f"chapter-{len(rows):03}",source=str(chapter.relative_to(base)),transcript=text,cue=cue,text=prompt,split="train"))
        if sum(len(r["text"]) for r in rows)>122000:
            break
    return rows


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--plan",action="store_true")
    parser.add_argument("--new-clips",type=int,help="Generate up to this many new clips, leaving unresolved reservations charged.")
    args=parser.parse_args()
    if args.new_clips is not None and args.new_clips<1:
        parser.error("--new-clips must be positive")
    DATA.mkdir(exist_ok=True)
    lock=(LIVE/"worker.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    path=DATA/"manifest.json"
    if not path.exists():
        save_json(path,plan())
    rows=json.loads(path.read_text())
    config=json.loads((LIVE/"manifest.json").read_text())
    rate=Decimal(config["usd_per_1000"])
    print(len(rows),"paragraph groups planned",flush=True)
    if args.plan:
        sys.exit()
    key=getpass.getpass("ElevenLabs credential: ")
    db=sqlite3.connect(LIVE/"ledger.sqlite")
    db.execute("CREATE TABLE IF NOT EXISTS expansion(id TEXT PRIMARY KEY,reserved INTEGER,sha TEXT,credits TEXT,request TEXT)")
    generated=0
    for r in rows:
        prior=db.execute("SELECT sha FROM expansion WHERE id=?",(r["id"],)).fetchone()
        dest=DATA/(r["id"]+".wav")
        if prior:
            if prior[0] is None and args.new_clips is not None:
                print("Keeping outstanding reservation",r["id"],flush=True)
                continue
            if not prior[0] or fingerprint(dest)!=prior[0]:
                raise SystemExit("Reconcile outstanding request "+r["id"])
            continue
        cost=charge(r["text"],rate)
        with db:
            db.execute("BEGIN IMMEDIATE")
            used=reserved_spend(db)
            if used+cost>CAP:
                print("Reached pilot budget",flush=True)
                break
            db.execute("INSERT INTO expansion(id,reserved) VALUES (?,?)",(r["id"],cost))
        pcm,req,credits=synthesis(config["voice"],r["text"],key)
        if len(pcm)<48000 or len(pcm)%2:
            raise ValueError("Invalid PCM")
        tmp=dest.with_suffix(".partial")
        with wave.open(str(tmp),"wb") as f:
            f.setparams((1,2,24000,0,"NONE","")); f.writeframes(pcm)
        tmp.replace(dest)
        with db:
            db.execute("UPDATE expansion SET sha=?,credits=?,request=? WHERE id=?",(fingerprint(dest),credits,req,r["id"]))
        print(r["id"],round(len(pcm)/48000),"sec",flush=True)
        generated+=1
        if generated==args.new_clips:
            break
