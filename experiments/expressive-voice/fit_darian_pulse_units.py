"""Fit a shared pulse basis and encode training-only vowel trajectories."""
import argparse
import collections
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from darian_pulse_units import HOP, RATE, WIDTH, VOWEL_IDS


def extract(samples,frequency,start,stop):
    median = float(np.median(frequency))
    period = RATE/median
    # Anchor at the strongest closure near the vowel midpoint. Follow closures
    # forward and backward to avoid accumulated pitch-tracker drift.
    mid = (start+stop)//2
    deriv = np.diff(samples,prepend=samples[0])
    def strongest(center,tol):
        lo=max(1,round(center-tol))
        hi=min(len(samples)-1,round(center+tol)+1)
        return lo+int(np.argmax(np.abs(deriv[lo:hi])))
    anchor = strongest(mid,.5*period)
    marks = [anchor]
    for direction in (-1,1):
        current = anchor
        while start<=current<stop:
            frame = min(max((current-start)//HOP,0),len(frequency)-1)
            gap = RATE/frequency[frame]
            guess = current+direction*gap
            if guess<start or guess>=stop:
                break
            following = strongest(guess,.16*gap)
            if not start<=following<stop:
                break
            marks.append(following)
            current = following
    marks = np.asarray(sorted(marks))
    if len(marks)<4:
        return None
    delta = np.diff(marks)
    periods = np.r_[delta[0],.5*(delta[:-1]+delta[1:]),delta[-1]].astype('float32')
    points = marks[:,None]+periods[:,None]*np.linspace(-1,1,WIDTH)
    idx = np.clip(points,0,len(samples)-1.001)
    l = idx.astype(int)
    grains = (samples[l]+(idx-l)*(samples[l+1]-samples[l])).astype('float32')
    rms = np.sqrt(np.mean(grains**2,axis=1)).clip(.0001)
    if np.median(rms)<.006:
        return None
    return grains/rms[:,None],periods,rms


def fit(base,out):
    student = base/'student'
    corpus = student/'darian-tiny-voca-wide'
    src = student/'darian-pulse-repair/bundle/voice.pt'
    config = torch.load(src,weights_only=True)['config']
    speakers = config['speakers']
    manifest=corpus/'annotations/train.jsonl'
    rows=[json.loads(l) for l in manifest.read_text().splitlines()]
    train_texts={r['text_hash'] for r in rows}
    for split in ('validation','test'):
        assert train_texts.isdisjoint(json.loads(l)['text_hash'] for l in (corpus/'annotations'/f'{split}.jsonl').read_text().splitlines())
    rng=np.random.default_rng(614)
    groups=collections.defaultdict(list)
    for r in rows:
        d=torch.load(corpus/'features'/r['path'],weights_only=True)
        spans=np.asarray(r['durations'])
        ends=spans.cumsum()
        valid=np.flatnonzero(spans)
        for j,i in enumerate(valid):
            phone=r['tokens'][i]
            if phone not in VOWEL_IDS or not 4<=spans[i]<=45:
                continue
            end=ends[i]
            start=end-spans[i]
            prosody=d['prosody'][start:end].numpy()
            voiced=prosody[:,1]>.5
            if voiced.mean()<.75:
                continue
            hz=np.interp(np.arange(len(voiced)),np.flatnonzero(voiced),200*np.exp(prosody[voiced,0])).clip(55,540)
            data=extract(d['wave'].numpy(),hz,start*HOP,end*HOP)
            if data is None:
                continue
            style=speakers.index(r['speaker'])
            meta=[phone,style,r['tokens'][valid[max(0,j-1)]],r['tokens'][valid[min(j+1,len(valid)-1)]],r['stress'][i],float(np.median(hz)),spans[i]]
            groups[phone,style].append((meta,data))
    chosen=[]
    for group,units in sorted(groups.items()):
        # Sample balanced styles and vowels, retaining varied neighbors.
        rng.shuffle(units)
        counts=collections.Counter()
        def priority(item):
            m=item[0]
            k=tuple(m[2:5])
            counts[k]+=1
            return counts[k]
        chosen.extend(sorted(units,key=priority)[:40])
    grains=np.concatenate([x[1][0] for x in chosen])
    mean=grains.mean(0)
    centered=grains-mean
    _,vectors=np.linalg.eigh(centered.T@centered)
    basis=vectors[:,-48:][:,::-1].T.copy()
    latent=centered@basis.T
    steps=np.maximum(np.quantile(np.abs(latent),.999,axis=0)/127,1e-6).astype('float32')
    codes=np.rint(latent/steps).clip(-127,127).astype('int8')
    decoded=(codes.astype('float32')*steps)@basis+mean
    snr=float(10*np.log10(np.mean(grains**2)/np.mean((decoded-grains)**2)))
    metadata=[]
    offset=0
    for m,(g,_,_) in chosen:
        metadata.append(m+[offset,offset+len(g)])
        offset+=len(g)
    np.savez_compressed(out,basis=basis,mean=mean,steps=steps,codes=codes,
                        levels=np.concatenate([x[1][2] for x in chosen]),periods=np.concatenate([x[1][1] for x in chosen]),
                        metadata=np.asarray(metadata,dtype='float32'))
    report=dict(readings=len(rows),units=len(chosen),grains=len(grains),phones=len(set(m[0] for m in metadata)),styles=len(speakers),
                train_pulse_reconstruction_snr_db=snr,bytes=out.stat().st_size,
                provenance='Project training recordings (includes synthetic speech). Inventory contains encoded vowel fragments.',
                manifest=hashlib.sha256(manifest.read_bytes()).hexdigest())
    out.with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('base',type=Path)
    p.add_argument('out',type=Path)
    args=p.parse_args()
    fit(args.base,args.out)
