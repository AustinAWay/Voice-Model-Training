"""Compare intelligibility across every paired six-emotion development recording."""
import argparse
import json

from rapidfuzz.distance import Levenshtein
from evaluate_student import recognize
from pilot import fingerprint, save_json
from six_emotions import DEST
from student import ROOT, load_voice, tokens, world_waveform
from source_filter import synthesize

def evaluate(version, adjusted=False, waveform="world"):
    folder = ROOT / version
    path = folder / "acoustic.joblib"
    speak = load_voice(path, adjusted=adjusted, synthesizer={"world": world_waveform, "project": synthesize}[waveform])
    scores = {}
    for row in json.loads((DEST / "manifest.json").read_text())["scripts"]:
        if row["split"] != "dev":
            continue
        words = tokens(row["transcript"])
        heard = recognize(speak(row["text"]).astype("float32") / 32768)
        scores[row["id"]] = [len(words), Levenshtein.distance(words, heard)]
    report = dict(checkpoint=fingerprint(path), clips=len(scores),
                  words=sum(v[0] for v in scores.values()), edits=sum(v[1] for v in scores.values()),
                  per_clip=scores)
    name = "prosody-dev" if adjusted else "six-dev"
    suffix = "" if waveform == "world" else "-" + waveform
    save_json(folder / (name + suffix + ".json"), report)
    print(version, waveform, report["clips"], report["words"], report["edits"], flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("versions", nargs="+")
    parser.add_argument("--adjusted", action="store_true")
    parser.add_argument("--waveform", choices=("world","project"), default="world")
    args = parser.parse_args()
    for version in args.versions:
        evaluate(version, args.adjusted, args.waveform)
