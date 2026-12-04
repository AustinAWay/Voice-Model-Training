"""Generate matched readings from the pilot's shared credit ledger."""
import argparse
from decimal import Decimal
import getpass
import hashlib
import json
import random
import sqlite3
import xml.etree.ElementTree as ET

from pilot import CAP, HERE, OUTPUT, charge, fingerprint, generate, reserved_spend, save_json, synthesis

CUES = ("angry", "excited", "sad", "curious", "amused", "worried")
LIVE = OUTPUT / "live"
DEST = OUTPUT / "six-emotions"


def scripts():
    rng = random.Random(613)
    lines = (HERE / "six-emotion-lines.txt").read_text().splitlines()
    rng.shuffle(lines)
    passages = [(text, "original", "train" if i < 24 else "dev" if i < 27 else "test")
                for i, text in enumerate(lines)]
    books = HERE.parents[1] / "data/narrative-pretraining/raw"
    seen = set()
    previous = [r["transcript"].casefold() for r in json.loads((OUTPUT / "student-data/manifest.json").read_text())]
    for split, authors, count in [
        ("train", {"jane-austen", "charles-dickens", "jack-london", "charlotte-bronte"}, 24),
        ("dev", {"frances-hodgson-burnett"}, 3), ("test", {"l-frank-baum"}, 3)
    ]:
        files = sorted(f for f in books.glob("*/chapter-*.xhtml") if f.parent.name.split("_")[0] in authors)
        rng.shuffle(files)
        selected = 0
        for f in files:
            texts = [" ".join("".join(p.itertext()).split()) for p in ET.parse(f).getroot().iter()
                     if p.tag.endswith("}p")]
            eligible = [t for t in texts if 75 <= len(t) <= 170 and t[-1] in '.!?”'
                        and '[' not in t and t not in seen and all(t.casefold() not in old for old in previous)]
            if eligible:
                t = rng.choice(eligible)
                seen.add(t)
                passages.append((t, str(f.relative_to(books)), split))
                selected += 1
            if selected == count:
                break
        assert selected == count
    rows = []
    for text, source, split in passages:
        scene = hashlib.sha256(text.encode()).hexdigest()[:16]
        for cue in CUES:
            rows.append(dict(id=f"six-{scene}-{cue}", scene=scene, cue=cue, split=split,
                             offset=0, transcript=text, text=f"[{cue}] {text}", source=source))
    assert len({r["id"] for r in rows}) == 360
    return rows


def verified_rows():
    rows = scripts()
    with sqlite3.connect(LIVE / "ledger.sqlite") as db:
        hashes = dict(db.execute("SELECT id,sha FROM clips WHERE id LIKE 'six-%'"))
    missing = [r["id"] for r in rows if not hashes.get(r["id"])]
    if missing:
        raise SystemExit(f"Awaiting {len(missing)} of {len(rows)} six-emotion recordings.")
    for r in rows:
        if fingerprint(DEST / (r["id"] + ".wav")) != hashes[r["id"]]:
            raise ValueError(f"Restore the recording for {r['id']}.")
    if json.loads((DEST/"manifest.json").read_text())["scripts"] != rows:
        raise ValueError("Recorded manifest differs from the planned scripts.")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--generate", action="store_true")
    args = parser.parse_args()
    config = json.loads((LIVE / "manifest.json").read_text())
    rate = Decimal(config["usd_per_1000"])
    rows = scripts()
    DEST.mkdir(exist_ok=True)
    cost = sum(charge(r["text"], rate) for r in rows)
    with sqlite3.connect(LIVE / "ledger.sqlite") as db:
        available = CAP - reserved_spend(db)
    print(f"{len(rows)} readings, estimated USD {cost / 1e6:.2f}, available USD {available / 1e6:.2f}", flush=True)
    if args.generate:
        key = getpass.getpass("ElevenLabs credential: ")
        generate(DEST, config["voice"], rate, len(rows), lambda v,t: synthesis(v,t,key), rows=rows, ledger_root=LIVE)
    else:
        save_json(DEST / "planned.json", rows)
