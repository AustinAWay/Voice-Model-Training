"""Measure dev transcription edits with one line per scene and matched teacher audio."""
import json
from pathlib import Path
import joblib
import numpy as np
from rapidfuzz.distance import Levenshtein
from scipy.io import wavfile
from scipy.signal import resample_poly
from chapter_features import aligner
from pilot import OUTPUT, fingerprint, save_json
from student import CHECKPOINT,ROOT,render,tokens


def recognize(signal):
    parts,_=aligner().transcribe(signal,language="en",beam_size=1,condition_on_previous_text=False)
    return tokens(" ".join(x.text for x in parts))


def evaluate(checkpoint):
    model=joblib.load(checkpoint)
    digest=fingerprint(checkpoint)
    live=OUTPUT/"live"
    rows=json.loads((live/"manifest.json").read_text())["scripts"]
    results=[]; seen=set()
    for row in rows:
        if row["split"]!="dev" or row["scene"] in seen:continue
        seen.add(row["scene"])
        label=tokens(row["transcript"])
        synth=render(row["text"],model).astype(np.float32)/32768
        sr,raw=wavfile.read(live/(row["id"]+".wav"))
        teacher=resample_poly(raw.astype(np.float32)/32768,16000,sr)
        readings=[recognize(s) for s in [teacher,synth]]
        results.append(dict(scene=row["scene"],words=len(label),teacher=Levenshtein.distance(label,readings[0]),
                            student=Levenshtein.distance(label,readings[1]),heard=readings[1]))
    report=dict(sha256=digest,scenes=len(results),words=sum(r["words"] for r in results),
                teacher_edits=sum(r["teacher"] for r in results),student_edits=sum(r["student"] for r in results),
                per_scene=results)
    return report


if __name__=="__main__":
    report=evaluate(CHECKPOINT)
    save_json(ROOT/"dev.json",report)
    print(json.dumps(report))
