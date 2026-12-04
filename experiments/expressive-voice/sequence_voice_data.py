"""Turn complete paired recordings into timed phone, word-boundary and acoustic targets."""
import hashlib
import json
import re
from collections import Counter

import joblib
import numpy as np
import pyworld
from pocketsphinx import Decoder
from scipy.io import wavfile
from scipy.signal import resample_poly

from six_emotions import DEST
from student import ROOT, RATE, tokens, pronunciation

HOP = 160
FFT = 512
BINS = 96
OUT = ROOT / "sequence-wave"
PUNCT = re.compile(r"[a-z]+(?:'[a-z]+)?|[.,:;?!]", re.I)


def spelling(text):
    words, boundaries = [], []
    for token in PUNCT.findall(text.replace("’","'").lower()):
        if token in ".,:;?!":
            if boundaries: boundaries[-1] = token
        else:
            words.append(token); boundaries.append(" ")
    return words, boundaries


def acoustic_targets(y):
    pitch,t=pyworld.dio(y,RATE,frame_period=10.)
    pitch=pyworld.stonemask(y,pitch,t,RATE)[:len(y)//HOP]
    frames=np.lib.stride_tricks.sliding_window_view(np.pad(y,(FFT//2,FFT//2)),FFT)[::HOP][:len(pitch)]
    magnitude=np.abs(np.fft.rfft(frames*np.hanning(FFT)))
    # Smoothed amplitudes on a linear-frequency grid. Output phase is generated separately.
    xp=np.linspace(0,FFT//2,BINS)
    bands=np.stack([np.interp(xp,np.arange(FFT//2+1),a) for a in magnitude])
    return pitch.astype("float32"),np.log(bands+.001).astype("float32")


def targets(row):
    path = DEST / (row["id"] + ".wav")
    sr, raw = wavfile.read(path)
    audio = resample_poly(raw.astype(float)/32768, RATE//np.gcd(sr,RATE), sr//np.gcd(sr,RATE))
    words, marks = spelling(row["transcript"])
    if words != tokens(row["transcript"]): raise ValueError("unsupported spelling")
    dec = Decoder(loglevel="FATAL")
    for word in set(words):
        if not dec.lookup_word(word): dec.add_word(word,pronunciation(word))
    dec.set_align_text(" ".join(words))
    pad = 15
    pcm = (np.pad(audio, pad*HOP).clip(-1,.9999)*32768).astype("<i2").tobytes()
    for i in range(2):
        dec.start_utt(); dec.process_raw(pcm,False,True); dec.end_utt()
        if not i: dec.set_alignment()
    alignment = [(w.name,w.start,[(p.name,p.start,p.duration) for p in w])
                 for w in dec.get_alignment() if not w.name.startswith("<")]
    if [re.sub(r"\(\d+\)$","",w[0]) for w in alignment] != words: raise ValueError("incomplete word alignment")
    phones, counts = [], []
    start = max(0,alignment[0][1]-pad)
    end = start
    for i, word in enumerate(alignment):
        for phone, onset, duration in word[2]:
            lo=max(start,onset-pad); hi=min(len(audio)//HOP,onset+duration-pad)
            if hi<=lo:raise ValueError("clipped phone")
            if lo!=end:raise ValueError("unaccounted phone gap")
            phones.append(phone);counts.append(hi-lo);end=hi
        gap=max(0,alignment[i+1][1]-pad-end) if i+1<len(words) else 0
        phones.append("break"+marks[i]);counts.append(gap);end+=gap
    y=np.ascontiguousarray(audio[start*HOP:end*HOP])
    pitch,bands=acoustic_targets(y)
    return dict(id=row["id"],cue=row["cue"],split=row["split"],phones=phones,durations=np.array(counts),
                pitch=pitch,bands=bands,wave=y.astype("float32"))


def load():
    OUT.mkdir(exist_ok=True)
    manifest=json.loads((DEST/"manifest.json").read_text())["scripts"]
    rows=[r for r in manifest if r["split"] in {"train","dev"}]
    digest=hashlib.sha256()
    for r in rows:
        digest.update(json.dumps(r,sort_keys=True).encode());digest.update((DEST/(r["id"]+".wav")).read_bytes())
    cache=OUT/("aligned-v2-"+digest.hexdigest()[:16]+".joblib")
    if cache.exists():return joblib.load(cache)
    previous=OUT/("aligned-v1-"+digest.hexdigest()[:16]+".joblib")
    good=joblib.load(previous)[0] if previous.exists() else []
    done={r["id"] for r in good};skipped={}
    for r in rows:
        if r["id"] in done:continue
        try:good.append(targets(r))
        except (RuntimeError,ValueError) as exc:skipped[r["id"]]=str(exc)
    from tempfile import NamedTemporaryFile
    from pathlib import Path
    with NamedTemporaryFile(dir=OUT,delete=False) as temp:
        joblib.dump((good,skipped),temp)
    Path(temp.name).replace(cache)
    print("Aligned:",Counter(r["split"] for r in good),flush=True)
    return good,skipped
