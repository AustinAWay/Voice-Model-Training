"""Estimate six pitch and timing profiles on paired training readings."""
import argparse
import json
import re
import joblib
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from diagnose_voice import measure
from pilot import fingerprint, save_json
from six_emotions import DEST
from student import ROOT, RATE, render

def fit(version="six-4m5-pooled"):
    path=ROOT/version/'acoustic.joblib'
    model=joblib.load(path)
    samples={}
    for row in json.loads((DEST/'manifest.json').read_text())['scripts']:
        if row['split']!='train': continue
        sr,raw=wavfile.read(DEST/(row['id']+'.wav'))
        ref=measure(resample_poly(raw.astype(float),RATE//np.gcd(RATE,sr),sr//np.gcd(RATE,sr)))
        src=measure(render(row['text'],model,conditional_pitch=True))
        group=samples.setdefault(row['cue'],{})
        values=dict(source_log_center=np.log(src['median_pitch_hz']),target_log_center=np.log(ref['median_pitch_hz']),
                    pitch_scale=ref['pitch_span_semitones']/max(.1,src['pitch_span_semitones']),
                    duration_scale=(ref['active_span_s']-ref['internal_pause_s'])/(src['active_span_s']-src['internal_pause_s']))
        breaks=len(re.findall(r'[.!?;,:]\s+',row['transcript']))
        if breaks:values['pause_s']=ref['internal_pause_s']/breaks
        for k,v in values.items():group.setdefault(k,[]).append(v)
    profiles={cue:{k:float(np.median(v)) for k,v in group.items()} for cue,group in samples.items()}
    save_json(path.with_name('prosody.json'),dict(checkpoint=fingerprint(path),profiles=profiles))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument("version",nargs="?",default="six-4m5-pooled")
    fit(parser.parse_args().version)
