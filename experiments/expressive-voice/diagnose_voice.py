"""Paired development measurements of pitch, active duration, pauses and dynamics."""
import json
from pathlib import Path
from itertools import groupby

import joblib
import numpy as np
import pyworld as world
from scipy.io import wavfile
from scipy.signal import resample_poly

from six_emotions import DEST
from compare_resynthesis import reconstruct
from student import ROOT, RATE, render
from pilot import fingerprint, save_json


def measure(x):
    x = np.ascontiguousarray(x, dtype=float)
    x /= max(np.abs(x).max(), 1e-9)
    f,t = world.dio(x, RATE, frame_period=10.)
    pitch = world.stonemask(x,f,t,RATE)
    pitch = pitch[pitch > 0]
    levels = np.sqrt(np.mean(x[:len(x)//160*160].reshape(-1,160)**2, axis=1))
    active = levels > .01 * levels.max()
    ix = np.flatnonzero(active)
    pauses = [len(list(g)) for silent,g in groupby(~active[ix[0]:ix[-1]+1]) if silent]
    p10,p50,p90 = np.percentile(pitch,[10,50,90]) if pitch.size else (None,None,None)
    lo,hi = np.percentile(levels[active],[10,90])
    return dict(median_pitch_hz=p50, pitch_span_semitones=12*np.log2(p90/p10) if pitch.size else None,
                active_span_s=(ix[-1]-ix[0]+1)*.01,
                internal_pause_s=.01*sum(n for n in pauses if n>=12),
                energy_span_db=20*np.log10(hi/lo))


def run(profile=None):
    path=ROOT/'six-4m5-pooled'/'acoustic.joblib'
    model=joblib.load(path)
    rows=[]
    for r in json.loads((DEST/'manifest.json').read_text())['scripts']:
        if r['split']!='dev':continue
        sr,x=wavfile.read(DEST/(r['id']+'.wav'))
        reference=resample_poly(x.astype(float),RATE//np.gcd(sr,RATE),sr//np.gcd(sr,RATE))
        rows.append(dict(id=r['id'],reference=measure(reference),reconstruction=measure(reconstruct(reference)),original=measure(render(r['text'],model)),
                         conditional=measure(render(r['text'],model,conditional_pitch=True))))
    if profile:
        for r,src in zip(rows,[s for s in json.loads((DEST/"manifest.json").read_text())["scripts"] if s["split"]=="dev"]):
            r["adjusted"]=measure(render(src["text"],model,conditional_pitch=True,prosody=profile))
    variants=[k for k in rows[0] if k!="id"]
    medians={key:{metric:float(np.median([r[key][metric] for r in rows])) for metric in rows[0][key]}
             for key in variants}
    errors={key:{metric:float(np.median([abs(r[key][metric]-r['reference'][metric]) for r in rows])) for metric in rows[0][key]}
            for key in variants if key!='reference'}
    save_json(ROOT/'diagnostic-rows.json',rows)
    save_json(Path('six-voice-diagnosis.json'),dict(checkpoint=fingerprint(path),clips=len(rows),
              texts=len({r['id'].rsplit('-',1)[0] for r in rows}), medians=medians, median_absolute_errors=errors))
    print(json.dumps(medians),json.dumps(errors),flush=True)

if __name__=='__main__':
    path=ROOT/"six-4m5-pooled"/"prosody.json"
    run(json.loads(path.read_text())["profiles"] if path.exists() else None)
