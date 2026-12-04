"""Generate the one-voice audition and retain each paid request exactly once locally."""
import argparse
import csv
import hashlib
import json
import os
import random
import re
import sqlite3
import struct
import subprocess
import urllib.request
import wave
from decimal import Decimal, ROUND_CEILING
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUTPUT = HERE.parents[1] / "outputs" / "expressive-voice"
CAP = 10_000_000  # microdollars
MODEL = "eleven_v4"
FORMAT = "pcm_24000"
TAGS = dict(neutral="matter-of-fact", relieved="relieved", worried="worried",
            annoyed="annoyed", surprised="surprised", amused="amused",
            curious="curious", disappointed="disappointed")


def manifest():
    with (HERE / "scenes.tsv").open() as src:
        scenes = list(csv.DictReader(src, delimiter="\t"))
    order = list(range(len(scenes)))
    random.Random(6313).shuffle(order)
    rows = []
    for n, row in enumerate(scenes):
        parts = row["line"].split(" | ")
        options = row["deliveries"].split(",")
        for cue in options:
            prefix = parts[0] + " " if len(parts) == 2 else ""
            text = prefix + "[" + TAGS[cue] + "] " + parts[-1]
            rows.append(dict(id=f"s{n+1:02}-{cue}", scene=n+1, options=options, cue=cue,
                             offset=len(prefix), transcript=prefix+parts[-1], text=text,
                             split="test" if n in order[:5] else "dev" if n in order[5:10] else "train"))
    return rows


def charge(text, rate):
    return int((Decimal(len(text)) * rate * 1000).to_integral_value(rounding=ROUND_CEILING))


def reserved_spend(db):
    tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    return sum(db.execute(f"SELECT COALESCE(SUM(reserved),0) FROM {name}").fetchone()[0]
               for name in ("clips","playground","expansion") if name in tables)


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def synthesis(voice, text, key):
    url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice}?output_format={FORMAT}"
    req = urllib.request.Request(url, json.dumps(dict(text=text, model_id=MODEL)).encode(),
                                 {"xi-api-key": key, "Content-Type": "application/json"})
    with urllib.request.build_opener(NoRedirect).open(req, timeout=90) as response:
        data = response.read()
        if response.headers.get_content_type() not in {"audio/pcm","audio/l16","application/octet-stream","audio/raw","audio/x-pcm"}:
            raise ValueError("Unexpected audio content type; check provider history.")
        return data, response.headers.get("request-id"), response.headers.get("character-cost")


def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def generate(root, voice, rate, limit, fetch, *, rows=None, ledger_root=None):
    rows = manifest() if rows is None else rows
    ledger_root = root if ledger_root is None else ledger_root
    root.mkdir(parents=True, exist_ok=True)
    identity = dict(voice=voice, model=MODEL, output_format=FORMAT, usd_per_1000=str(rate.normalize()),
                    cap_micro_usd=CAP, scripts=rows)
    # The Mac process lock also covers manifest creation and file finalization.
    import fcntl
    with (ledger_root / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = root / "manifest.json"
        if config.exists() and json.loads(config.read_text()) != identity:
            raise ValueError("Voice, rate or scripts differ from the locked run.")
        save_json(config, identity)
        db = sqlite3.connect(ledger_root / "ledger.sqlite")
        try:
            db.execute("""CREATE TABLE IF NOT EXISTS clips
                (id TEXT PRIMARY KEY, reserved INTEGER, sha TEXT, request_id TEXT, credits TEXT, frames INTEGER)""")
            count = 0
            for row in rows:
                rid = row["id"]
                path = root / (rid + ".wav")
                prior = db.execute("SELECT sha FROM clips WHERE id=?", (rid,)).fetchone()
                if prior:
                    if not prior[0]:
                        raise ValueError(f"{rid} has uncertain billing. Reconcile provider history before continuing.")
                    if not path.exists() or fingerprint(path) != prior[0]:
                        raise ValueError(f"Restore {rid} from backup; hash mismatch.")
                    continue
                if count == limit:
                    break
                reserve = charge(row["text"], rate)
                used = reserved_spend(db)
                if used + reserve > CAP:
                    raise ValueError("Next request would exceed $10 at the specified all-in character rate.")
                with db:
                    db.execute("INSERT INTO clips(id,reserved) VALUES (?,?)", (rid,reserve))
                pcm, reqid, credits = fetch(voice,row["text"])
                if len(pcm) < 4800 or len(pcm)%2 or pcm.startswith((b"RIFF",b"ID3",b"OggS")) or not any(pcm):
                    raise ValueError(f"Invalid PCM for {rid}; check provider history.")
                tmp = path.with_suffix(".part")
                with wave.open(str(tmp),"wb") as wav:
                    wav.setparams((1,2,24000,0,"NONE",""))
                    wav.writeframes(pcm)
                tmp.replace(path)
                with db:
                    db.execute("UPDATE clips SET sha=?,request_id=?,credits=?,frames=? WHERE id=?",
                               (fingerprint(path),reqid,credits,len(pcm)//2,rid))
                count += 1
            print(f"{count} new files in {root}")
        finally:
            db.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan","rehearse","generate"])
    parser.add_argument("--voice")
    parser.add_argument("--usd-per-1000", type=Decimal)
    parser.add_argument("--limit", type=int, default=1, help="Maximum new requests for this invocation")
    args = parser.parse_args()
    rate = args.usd_per_1000 if args.usd_per_1000 is not None else Decimal(".08")
    if not rate.is_finite() or rate <= 0 or args.limit < 1:
        parser.error("Use a positive price and request limit.")
    rows = manifest()
    estimate = sum(charge(r["text"],rate) for r in rows)/1e6
    print(f"{len(rows)} clips. {sum(len(r['text']) for r in rows)} characters including tags. Estimated ${estimate:.4f}.")
    if args.action == "plan":
        return
    if args.action == "rehearse":
        def fixture(voice,text):
            return struct.pack("<hh",400,-400)*6000, "fixture", None
        generate(OUTPUT/"rehearsal", "OFFLINE-FIXTURE",rate,args.limit,fixture)
        return
    if not args.voice or not re.fullmatch("[A-Za-z0-9_-]+",args.voice) or args.usd_per_1000 is None:
        parser.error("Supply the licensed voice ID and its confirmed all-in USD price per 1,000 characters.")
    key = os.environ.get("ELEVENLABS_API_KEY")
    if not key:
        found = subprocess.run(["/usr/bin/security", "find-generic-password",
                                "-s", "Voice-Model-Training ElevenLabs", "-w"],
                               stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        if found.returncode == 0:
            key = found.stdout.decode().strip()
    if not key:
        parser.error("Set ELEVENLABS_API_KEY locally or use the project Keychain item.")
    generate(OUTPUT/"live",args.voice,rate,args.limit,lambda v,t:synthesis(v,t,key))


if __name__ == "__main__":
    main()
