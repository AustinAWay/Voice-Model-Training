"""Refit on completed acquisition milestones. Resume using the saved run records."""
import fcntl
import json
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

from decimal import Decimal
from pilot import OUTPUT, CAP, charge, reserved_spend, save_json
from student_data import LIVE,DATA

ROOT=OUTPUT/"student"
HERE=Path(__file__).resolve().parent


def state():
    rows=json.loads((DATA/"manifest.json").read_text())
    with sqlite3.connect(LIVE/"ledger.sqlite") as db:
        done,pending=db.execute("SELECT COUNT(sha),COUNT(*)-COUNT(sha) FROM expansion").fetchone()
        spent=reserved_spend(db)
    end=done==len(rows) or (not pending and spent+charge(rows[done]["text"],Decimal(".08"))>CAP)
    return done,end


if __name__=="__main__":
    lock=(ROOT/"fit.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for target in (12,32,60,90):
        record=ROOT/f"fit-{target}.json"
        if record.exists():continue
        while True:
            n,finished=state()
            if n>=target or finished:break
            time.sleep(5)
        subprocess.run([sys.executable,"student.py"],cwd=HERE,check=True)
        subprocess.run([sys.executable,"evaluate_student.py"],cwd=HERE,check=True)
        training=json.loads((ROOT/"training.json").read_text())
        dev=json.loads((ROOT/"dev.json").read_text())
        assert training["sha256"]==dev["sha256"]
        save_json(record,dict(chapters_available=n,acquisition_finished=finished,training=training,development=dev))
        if finished:break
