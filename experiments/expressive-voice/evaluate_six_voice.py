"""Compare intelligibility across every paired six-emotion development recording."""
import json
import sys
from pathlib import Path

import joblib
from rapidfuzz.distance import Levenshtein
from evaluate_student import recognize
from pilot import fingerprint, save_json
from six_emotions import DEST
from student import ROOT, render, tokens

def evaluate(version, adjusted=False):
    folder = ROOT / version
    path = folder / "acoustic.joblib"
    model = joblib.load(path)
    profile = json.loads((folder/"prosody.json").read_text())["profiles"] if adjusted else None
    scores = {}
    for row in json.loads((DEST / "manifest.json").read_text())["scripts"]:
        if row["split"] != "dev":
            continue
        words = tokens(row["transcript"])
        heard = recognize(render(row["text"], model, conditional_pitch=adjusted, prosody=profile).astype("float32") / 32768)
        scores[row["id"]] = [len(words), Levenshtein.distance(words, heard)]
    report = dict(checkpoint=fingerprint(path), clips=len(scores),
                  words=sum(v[0] for v in scores.values()), edits=sum(v[1] for v in scores.values()),
                  per_clip=scores)
    save_json(folder / ("prosody-dev.json" if adjusted else "six-dev.json"), report)
    print(version, report["clips"], report["words"], report["edits"], flush=True)

if __name__ == "__main__":
    for version in sys.argv[1:]:
        evaluate(version)
