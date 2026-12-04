"""Estimate per-style register offsets on accepted training recordings."""
from collections import defaultdict
from pathlib import Path
import argparse
import json
import random
import numpy as np
import soundfile as sf
import torch
import pyworld
from scipy.signal import resample_poly
from darian_voca import load_checkpoint
from speak_darian import speak_text

def hz(x):
    a=np.ascontiguousarray(resample_poly(x,2,3),dtype=np.float64)
    f,t=pyworld.dio(a,16000,frame_period=10.)
    f=pyworld.stonemask(a,f,t,16000)
    f=f[(f>55)&(f<540)]
    return float(np.median(f)) if len(f)>5 else None


def measure_register(parent, corpus, out):
    torch.set_num_threads(2)
    model=load_checkpoint(parent)
    accepted={r['id'] for r in map(json.loads,(corpus/'annotations/train.jsonl').read_text().splitlines())}
    groups=defaultdict(list)
    for r in map(json.loads,(corpus/'train.jsonl').read_text().splitlines()):
        if r['id'] in accepted and r['split']=='train':groups[r['voice_id']].append(r)
    rng=random.Random(409)
    result={}
    for style,rows in groups.items():
        pairs=[]
        for r in rng.sample(rows,min(48,len(rows))):
            x,sr=sf.read(r['audio'],dtype='float32'); assert sr==24000
            y,_=speak_text(model,r['text'],style,seed=73)
            a,b=hz(x),hz(y.numpy())
            if a and b:pairs.append([a,b])
        v=np.array(pairs)
        result[style]=dict(clips=len(v),reference_hz=float(np.median(v[:,0])),generated_hz=float(np.median(v[:,1])),
                           offset_semitones=float(np.median(12*np.log2(v[:,0]/v[:,1]))))
    out.write_text(json.dumps(result,indent=2))
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "corpus", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    measure_register(args.parent, args.corpus, args.out)
