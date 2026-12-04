"""Compare the same held-out line before synthesis, after WORLD, and after prediction."""
import io
import json
import wave
from base64 import b64encode
from html import escape
from math import gcd

import joblib
import numpy as np
import pyworld as world
from scipy.io import wavfile
from scipy.signal import resample_poly

from six_emotions import DEST
from student import ROOT, RATE, BANDS, render


def player(signal):
    samples = np.asarray(signal * (29000 / max(np.max(np.abs(signal)), 1e-6)), dtype="<i2")
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setparams((1, 2, RATE, 0, "NONE", "NONE"))
        wav.writeframes(samples.tobytes())
    return '<audio controls src="data:audio/wav;base64,' + b64encode(out.getvalue()).decode() + '"></audio>'


def reconstruct(signal):
    pitch, times = world.dio(signal, RATE, frame_period=10.)
    pitch = world.stonemask(signal, pitch, times, RATE)
    fft = world.get_cheaptrick_fft_size(RATE)
    spectrum = world.code_spectral_envelope(world.cheaptrick(signal, pitch, times, RATE), RATE, BANDS)
    noise = world.code_aperiodicity(world.d4c(signal, pitch, times, RATE), RATE)
    reconstructed = world.synthesize(pitch, world.decode_spectral_envelope(spectrum, RATE, fft),
                                      world.decode_aperiodicity(noise, RATE, fft), RATE, frame_period=10.)
    return reconstructed


def compare():
    rows = json.loads((DEST / "manifest.json").read_text())["scripts"]
    row = next(r for r in rows if r["split"] == "dev" and r["cue"] == "excited")
    sr, raw = wavfile.read(DEST / (row["id"] + ".wav"))
    divisor = gcd(sr, RATE)
    signal = resample_poly(raw.astype(float) / 32768, RATE // divisor, sr // divisor)
    reconstructed = reconstruct(signal)
    clips = [("ElevenLabs recording", signal), ("WORLD reconstruction of the ElevenLabs recording", reconstructed)]
    for label, version in [("Our text-to-speech model · 18 min 29 s of training audio", "six-4m5"),
                           ("Our text-to-speech model · 47 min 02 s of training audio", "six-4m5-pooled")]:
        clips.append((label, render(row["text"], joblib.load(ROOT / version / "acoustic.joblib")).astype(float)))
    profile_path = ROOT / "six-4m5-pooled" / "prosody.json"
    if profile_path.exists():
        profile = json.loads(profile_path.read_text())["profiles"]
        trial = render(row["text"], joblib.load(profile_path.with_name("acoustic.joblib")),
                       conditional_pitch=True, prosody=profile)
        clips.append(("Our 47-minute audio model with learned pitch and timing adjustments", trial.astype(float)))
    page = "<title>Speech comparison</title><h1>Speech comparison</h1><p>" + escape(row["text"]) + "</p>"
    for label, clip in clips:
        page += "<h2>" + label + "</h2>" + player(clip)
    (ROOT / "resynthesis.html").write_text(page)


if __name__ == "__main__":
    compare()
