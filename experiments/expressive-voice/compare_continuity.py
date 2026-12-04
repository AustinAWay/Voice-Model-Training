"""Measure timing and pitch for recorded, reconstructed, and text-predicted speech."""
import json
from itertools import groupby
from math import gcd

import numpy as np
import pyworld as world
from scipy.io import wavfile
from scipy.signal import resample_poly

from compare_resynthesis import reconstruct
from fit_phrase_shapes import contour
from pilot import HERE, fingerprint, save_json
from six_emotions import DEST
from source_filter import synthesize
from student import RATE, ROOT, load_voice, world_waveform


def measure(signal):
    signal = np.ascontiguousarray(signal, dtype=float)
    signal = signal / max(np.max(np.abs(signal)), 1e-9)
    pitch, times = world.dio(signal, RATE, frame_period=10.)
    pitch = world.stonemask(signal, pitch, times, RATE)
    voiced = pitch > 0
    islands = [len(list(group)) for on, group in groupby(voiced) if on]
    hop = RATE // 100
    energy = np.sqrt(np.mean(signal[:len(signal)//hop*hop].reshape(-1, hop)**2, axis=1))
    active = energy > .01 * energy.max()
    activity = np.flatnonzero(active)
    if not activity.size:
        return dict(active_span_s=0., pitch_span_semitones=None, short_voiced_runs_per_voiced_s=None,
                    short_gaps_per_active_s=0., internal_pause_s=0.), None
    first, last = activity[[0, -1]]
    duration = (last - first + 1) / 100
    gaps = [len(list(group)) for on, group in groupby(active[first:last+1]) if not on]
    spread = short_runs = None
    if voiced.any():
        lo, hi = np.percentile(pitch[voiced], [10, 90])
        spread = 12*np.log2(hi/lo)
        short_runs = 100*sum(n <= 3 for n in islands)/voiced.sum()
    return dict(active_span_s=duration, pitch_span_semitones=spread,
                short_voiced_runs_per_voiced_s=short_runs,
                short_gaps_per_active_s=sum(2 <= n <= 8 for n in gaps)/duration,
                internal_pause_s=sum(n for n in gaps if n >= 12)/100), contour(pitch[first:last+1])


def compare():
    renderers = {"world": world_waveform, "project": synthesize}
    profiles = {"pause": ROOT/"six-4m5-pauses", "phrase": ROOT/"six-4m5-phrase-shapes"}
    voices = {name+"_"+renderer: load_voice(folder/"acoustic.joblib", adjusted=True, synthesizer=fn)
              for name, folder in profiles.items() for renderer, fn in renderers.items()}
    rows = [r for r in json.loads((DEST/"manifest.json").read_text())["scripts"] if r["split"] == "dev"]
    measurements = []
    for row in rows:
        rate, pcm = wavfile.read(DEST/(row["id"]+".wav"))
        divisor = gcd(rate, RATE)
        recording = resample_poly(pcm.astype(float)/32768, RATE//divisor, rate//divisor)
        signals = {"recording": recording}
        signals.update({"recorded_controls_"+name: reconstruct(recording, fn) for name, fn in renderers.items()})
        signals.update({name: speak(row["text"]) for name, speak in voices.items()})
        measurements.append({name: measure(signal) for name, signal in signals.items()})
    medians, errors = {}, {}
    for name in measurements[0]:
        medians[name], errors[name] = {}, {}
        for key in measurements[0][name][0]:
            values = np.array([r[name][0][key] for r in measurements])
            references = np.array([r["recording"][0][key] for r in measurements])
            medians[name][key] = round(float(np.median(values)), 3)
            errors[name][key] = round(float(np.median(abs(values-references))), 3)
        curves = [(r["recording"][1], r[name][1]) for r in measurements]
        valid = [np.mean(abs(actual-predicted)) for actual, predicted in curves
                 if actual is not None and predicted is not None]
        errors[name]["contour_mae_semitones"] = round(float(np.median(valid)), 3)
        errors[name]["contour_readings"] = len(valid)
    word_scores = {}
    for name, folder in profiles.items():
        score = json.loads((folder/"prosody-dev-project.json").read_text())
        if set(score["per_clip"]) != {r["id"] for r in rows} or score["checkpoint"] != fingerprint(folder/"acoustic.joblib"):
            raise ValueError("Recognition and continuity evaluations cover different material.")
        word_scores[name] = {"words": score["words"], "edits": score["edits"]}
    save_json(HERE/"phrase-continuity-result.json", dict(split="dev", recordings=len(rows),
              distinct_texts=len({r["transcript"] for r in rows}), medians=medians,
              paired_median_absolute_errors=errors,
              project_renderer_word_scores=word_scores, human_naturalness="unmeasured",
              profile_sha256={name: fingerprint(folder/"prosody.json") for name, folder in profiles.items()},
              acoustic_sha256={name: fingerprint(folder/"acoustic.joblib") for name, folder in profiles.items()}))


if __name__ == "__main__":
    compare()
