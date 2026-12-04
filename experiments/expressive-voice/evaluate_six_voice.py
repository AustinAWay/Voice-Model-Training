"""Compare intelligibility across every paired six-emotion development recording."""
import argparse
import json
from math import gcd

import ctranslate2
import numpy as np
from rapidfuzz.distance import Levenshtein
from scipy.io import wavfile
from scipy.signal import resample_poly
from diagnose_voice import measure
from evaluate_student import recognize
from pilot import HERE, fingerprint, save_json
from six_emotions import DEST
from student import RATE, ROOT, load_voice, tokens, world_waveform
from source_filter import synthesize

def dialogue_rows():
    rows = []
    for i, line in enumerate((HERE / "retrain-dialogue-check.tsv").read_text().splitlines()):
        cue, transcript = line.split("\t")
        rows.append(dict(id=f"dialogue-{i}", scene=f"dialogue-{i}", cue=cue,
                         transcript=transcript, text=f"[{cue}] {transcript}"))
    return rows


def evaluate(version, adjusted=False, waveform="world", split="dev"):
    folder = ROOT / version
    path = folder / "acoustic.joblib"
    speak = load_voice(path, adjusted=adjusted, synthesizer={"world": world_waveform, "project": synthesize}[waveform])
    scores = {}
    differences = {}
    if split == "dialogue":
        rows = dialogue_rows()
    else:
        rows = [r for r in json.loads((DEST/"manifest.json").read_text())["scripts"] if r["split"] == split]
    for row in rows:
        words = tokens(row["transcript"])
        samples = speak(row["text"])
        ctranslate2.set_random_seed(73)
        heard = recognize(samples.astype("float32") / 32768)
        scores[row["id"]] = [len(words), Levenshtein.distance(words, heard)]
        if split == "dialogue":
            continue
        sr, reference = wavfile.read(DEST / (row["id"] + ".wav"))
        divisor = gcd(sr, RATE)
        actual = measure(samples)
        target = measure(resample_poly(reference.astype(float), RATE//divisor, sr//divisor))
        for key in target:
            if actual[key] is not None and target[key] is not None:
                differences.setdefault(key, []).append(abs(actual[key] - target[key]))
    report = dict(checkpoint=fingerprint(path), clips=len(scores), split=split,
                  words=sum(v[0] for v in scores.values()), edits=sum(v[1] for v in scores.values()),
                  median_absolute_error={key:float(np.median(values)) for key,values in differences.items()},
                  measured_clips={key:len(values) for key,values in differences.items()},
                  per_clip=scores)
    name = ("prosody-" if adjusted else "six-") + split
    suffix = "" if waveform == "world" else "-" + waveform
    save_json(folder / (name + suffix + ".json"), report)
    print(version, waveform, report["clips"], report["words"], report["edits"], flush=True)
    return report

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("versions", nargs="+")
    parser.add_argument("--adjusted", action="store_true")
    parser.add_argument("--waveform", choices=("world","project"), default="world")
    parser.add_argument("--split", choices=("dev","test","dialogue"), default="dev")
    args = parser.parse_args()
    for version in args.versions:
        evaluate(version, args.adjusted, args.waveform, args.split)
