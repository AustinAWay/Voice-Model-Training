"""Learn duration and intonation corrections from complete aligned training phrases."""
import fcntl
import json
import shutil
from collections import defaultdict

import numpy as np

from pilot import fingerprint, save_json
from sequence_voice_data import load, spelling
from six_emotions import DEST
from student import ROOT, load_voice


def recorded_phrases(row, transcript):
    words, marks = spelling(transcript)
    cursor = start = first_word = word = 0
    for phone, duration in zip(row["phones"],row["durations"]):
        if phone.startswith("break"):
            mark = marks[word]
            if mark != " " or word + 1 == len(words):
                text = " ".join(words[first_word:word+1]) + mark.strip()
                yield text, mark.strip(), row["pitch"][start:cursor]
                start = cursor + duration
                first_word = word + 1
            word += 1
        cursor += duration
    if word != len(words):
        raise ValueError("Word alignment differs from transcript.")


def contour(pitch):
    bins = np.array_split(pitch, 5)
    values = np.array([np.median(12*np.log2(b[b>0])) if (b>0).any() else np.nan for b in bins])
    valid = np.flatnonzero(np.isfinite(values))
    if len(valid) < 3 or (pitch>0).sum() < 8:
        return None
    curve = np.interp(np.arange(5),valid,values[valid])
    return curve - curve.mean()


def train():
    parent = ROOT / "six-4m5-pauses"
    destination = ROOT / "six-4m5-phrase-shapes"
    source = parent / "acoustic.joblib"
    captured = []
    def capture(pitch, spectrum, noise, rate):
        captured.append(pitch.copy())
        return np.zeros(len(pitch) * (rate//100))
    predict = load_voice(source,adjusted=True,synthesizer=capture)
    scripts = {r["id"]:r["transcript"] for r in json.loads((DEST/"manifest.json").read_text())["scripts"]
               if r["split"]=="train"}
    rows,_ = load()
    samples = defaultdict(list)
    readings = set()
    for row in rows:
        if row["split"] != "train":
            continue
        for text, mark, pitch in recorded_phrases(row,scripts[row["id"]]):
            target = contour(pitch)
            if target is None:
                continue
            captured.clear()
            predict(f"[{row['cue']}] {text}")
            if len(captured) != 1:
                raise ValueError("Each training phrase must produce one acoustic stream.")
            predicted = contour(captured[0])
            if predicted is None:
                continue
            readings.add(row["id"])
            samples[mark].append(np.r_[np.log(len(pitch)/len(captured[0])), target-predicted])
    prior = np.median(np.vstack([v for v in samples.values()]),axis=0)
    def profile(vector):
        return dict(duration_ratio=float(np.clip(np.exp(vector[0]), .8, 1.25)),
                    pitch_semitones=np.clip(vector[1:],-4.,4.).tolist())
    shapes = {"fallback":profile(prior)}
    for mark, values in samples.items():
        # Pool eight observations towards the common trajectory for rare endings.
        shapes[mark] = profile((len(values)*np.median(values,axis=0) + 8*prior)/(len(values)+8))
    destination.mkdir(exist_ok=True)
    temporary = destination/"acoustic.tmp"
    shutil.copyfile(source,temporary)
    temporary.replace(destination/source.name)
    saved=json.loads((parent/"prosody.json").read_text())
    saved["phrase_shapes"]=shapes
    save_json(destination/"prosody.json",saved)
    metadata=json.loads((parent/"training.json").read_text())
    metadata.update(phrase_parent_profile_sha256=fingerprint(parent/"prosody.json"),
                    shape_training_readings=len(readings), shape_training_phrases={k:len(v) for k,v in samples.items()})
    save_json(destination/"training.json",metadata)
    print(metadata["shape_training_readings"],metadata["shape_training_phrases"],flush=True)


if __name__ == "__main__":
    with (ROOT/"compute.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        train()
