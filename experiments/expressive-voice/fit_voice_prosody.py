"""Estimate six pitch and timing profiles on paired training readings."""
import argparse
from collections import defaultdict
import fcntl
import json
import re
import shutil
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


def fit_boundaries(version, dest=None):
    from sequence_voice_data import load
    parent=ROOT/version
    source=parent/"acoustic.joblib"
    profile=json.loads((parent/"prosody.json").read_text())
    if profile["checkpoint"] != fingerprint(source):
        raise ValueError("The parent delivery profile does not match the acoustic model.")
    pooled=defaultdict(list)
    by_cue=defaultdict(list)
    rows,_=load()
    train_ids=[]
    for row in rows:
        if row["split"]!="train":continue
        train_ids.append(row["id"])
        for phone,gap in zip(row["phones"][:-1],row["durations"][:-1]):
            if phone.startswith("break") and phone[-1] in ",.:;?!":
                mark=phone[-1]
                seconds=float(gap)*.01
                pooled[mark].append(seconds)
                by_cue[row["cue"],mark].append(seconds)
    for cue,settings in profile["profiles"].items():
        settings["boundary_pauses"]={}
        for mark,gaps in pooled.items():
            group=by_cue[cue,mark]
            # Eight pooled observations stabilize combinations with few examples.
            settings["boundary_pauses"][mark]=(sum(group)+8*np.mean(gaps))/(len(group)+8)
    if dest is None:
        dest=ROOT/"six-4m5-pauses"
    dest.mkdir(exist_ok=True)
    tmp=dest/"acoustic.tmp"
    shutil.copyfile(source,tmp)
    tmp.replace(dest/source.name)
    metadata=json.loads((parent/"training.json").read_text())
    metadata.update(parent_version=version,parent_profile_sha256=fingerprint(parent/"prosody.json"),
                    boundary_training_readings=len(train_ids),boundary_targets={m:len(g) for m,g in pooled.items()})
    save_json(dest/"training.json",metadata)
    save_json(dest/"prosody.json",profile)
    print("Fit pause durations to",sum(map(len,pooled.values())),"training boundaries.",flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument("version",nargs="?",default="six-4m5-pooled")
    parser.add_argument("--boundary-pauses",action="store_true")
    args=parser.parse_args()
    with (ROOT/"compute.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        (fit_boundaries if args.boundary_pauses else fit)(args.version)
