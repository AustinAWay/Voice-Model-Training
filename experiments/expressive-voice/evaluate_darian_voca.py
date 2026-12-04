"""Free-running text-to-speech evaluation with the playground's development texts."""
import argparse
import json
import os

import ctranslate2
import numpy as np
import torch
from rapidfuzz.distance import Levenshtein
from scipy.signal import resample_poly
from scipy.io import wavfile
from tiny_voca.infer import load_model, speak_text
from tiny_voca.text import set_frontend

from compare_continuity import measure
from darian_voca import ASSETS, RUN
from evaluate_student import recognize
from pilot import fingerprint, save_json
from six_emotions import DEST
from student import tokens


def evaluate(path, released=False):
    os.environ["DIZIONE_DATA"] = str(ASSETS/"phonemizer")
    set_frontend("own")
    model = load_model(path)
    rows = [r for r in json.loads((DEST/"manifest.json").read_text())["scripts"] if r["split"] == "dev"]
    if released:
        rows = list({r["scene"]: r for r in rows}.values())
    counts, timing, pitch = {}, [], []
    for r in rows:
        text = r["transcript"]
        voice = "M2" if released else r["cue"]
        samples, _ = speak_text(model, text, voice, seed=73)
        audio = resample_poly(samples.numpy(), 2, 3)
        ctranslate2.set_random_seed(73)
        words = tokens(text)
        counts[r["scene"] if released else r["id"]] = [len(words), Levenshtein.distance(words, recognize(audio))]
        if not released:
            ref_rate, pcm = wavfile.read(DEST/(r["id"]+".wav"))
            assert ref_rate == 24000
            actual, contour = measure(audio)
            target, recording = measure(resample_poly(pcm.astype(float)/32768, 2, 3))
            timing.append(abs(actual["active_span_s"]-target["active_span_s"]))
            if contour is not None and recording is not None:
                pitch.append(float(np.mean(abs(contour-recording))))
    report = dict(checkpoint_sha256=fingerprint(path), distinct_texts=len({r["scene"] for r in rows}),
                  readings=len(counts), words=sum(n for n,_ in counts.values()),
                  word_edits=sum(e for _,e in counts.values()), per_reading=counts,
                  recognizer="base.en, beam 1, seed 73; 16 kHz ASR input")
    if not released:
        report.update(median_duration_error_s=float(np.median(timing)), pitch_measurable=len(pitch),
                      median_contour_error_semitones=float(np.median(pitch)) if pitch else None)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--released", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    path = ASSETS/"upstream.pt" if args.released else RUN/"fit/inference.pt"
    result = evaluate(path, args.released)
    save_json(RUN/("released-dev.json" if args.released else "darian-dev.json"), result)
    print({k:v for k,v in result.items() if k != "per_reading"}, flush=True)
