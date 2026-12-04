"""Train and run a compact phoneme-to-WORLD acoustic model on local Darian audio."""
import functools
import json
import os
from pathlib import Path
import re
import sys
import unicodedata
import warnings
from time import perf_counter

import joblib
import numpy as np
from pocketsphinx import Decoder
import pyworld as world
from scipy.io import wavfile
from scipy.signal import resample_poly
from sklearn.feature_extraction import DictVectorizer
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from pilot import OUTPUT, fingerprint, save_json

ROOT=OUTPUT/"student"
RATE=16000
BANDS=24
STEPS=5
CHECKPOINT=ROOT/"acoustic.joblib"
CUES={"neutral","curious","worried","relieved","surprised","amused","disappointed","annoyed"}


def tokens(text):
    text=unicodedata.normalize("NFKD",text.replace("’","'")).encode("ascii","ignore").decode()
    return re.findall(r"[a-z]+(?:'[a-z]+)?",text.lower())


@functools.lru_cache(maxsize=1)
def dictionary():
    return Decoder(loglevel="FATAL")


def pronunciation(word):
    dec=dictionary()
    return dec.lookup_word(word) or " ".join(dec.lookup_word(c) or "AH" for c in word)


def features(phones,cues):
    return [dict(phone=p,left=phones[i-1] if i else "SIL",right=phones[i+1] if i+1<len(phones) else "SIL",
                 cue=cue, initial=i==0, final=i==len(phones)-1) for i,(p,cue) in enumerate(zip(phones,cues))]


def phrase_context(rows):
    """Keep context within each aligned phrase, including chunks stored together in the chapter cache."""
    result = []
    start = 0
    for end, row in enumerate(rows):
        if not row["final"]:
            continue
        for i in range(start, end + 1):
            result.append(dict(rows[i],
                               previous_two=rows[i-2]["phone"] if i >= start+2 else "SIL",
                               next_two=rows[i+2]["phone"] if i+2 <= end else "SIL",
                               start_distance=min(i-start, 12)/12,
                               end_distance=min(end-i, 12)/12))
        start = end + 1
    if start != len(rows):
        raise ValueError("Incomplete aligned phrase.")
    return result


def examples(row,path,edge_padding=False):
    if row["id"].startswith("chapter-"):
        from chapter_features import chunks
        xs=[]; ys=[]
        for words,audio in chunks(path,row["transcript"],tokens):
            try:
                x,y=aligned(row,words,audio,edge_padding)
            except (RuntimeError,ValueError):
                continue
            xs.extend(x); ys.append(y)
        if not ys:
            raise ValueError("No matching word groups aligned")
        return xs,np.vstack(ys)
    sr,raw=wavfile.read(path)
    audio=np.ascontiguousarray(resample_poly(raw.astype(float)/32768,RATE,sr))
    return aligned(row,tokens(row["transcript"]),audio,edge_padding)


def aligned(row,words,audio,edge_padding=False):
    dec=dictionary()
    for w in set(words):
        if not dec.lookup_word(w):
            dec.add_word(w,pronunciation(w))
    dec.set_align_text(" ".join(words))
    pad=2400 if edge_padding else 0
    alignment_audio=np.pad(audio,pad) if pad else audio
    pcm=(alignment_audio.clip(-1,.9999)*32768).astype("<i2").tobytes()
    for pass_i in range(2):
        dec.start_utt(); dec.process_raw(pcm,False,True); dec.end_utt()
        if pass_i==0:
            dec.set_alignment()
    phones=[]; spans=[]; cues=[]
    offset=len(tokens(row["transcript"][:row.get("offset",0)]))
    nword=0
    for word in dec.get_alignment():
        if word.name.startswith("<"):
            continue
        for p in word:
            start=p.start-pad//160
            end=start+p.duration
            if edge_padding:
                start=max(0,start)
                end=min(len(audio)//160,end)
            if end>start:
                phones.append(p.name)
                spans.append((start,end-start))
                cues.append("neutral" if nword<offset else row["cue"])
        nword+=1
    if nword!=len(words) or not phones:
        raise ValueError("Incomplete alignment")
    f,t=world.dio(audio,RATE,frame_period=10.)
    f=world.stonemask(audio,f,t,RATE)
    spec=world.code_spectral_envelope(world.cheaptrick(audio,f,t,RATE),RATE,BANDS)
    ap=world.code_aperiodicity(world.d4c(audio,f,t,RATE),RATE)
    tracks=np.column_stack([spec,ap, np.log(np.maximum(60,f)),(f>0).astype(float)])
    ys=[]
    for start,duration in spans:
        ix=(start+(np.arange(STEPS)+.5)*duration/STEPS).astype(int).clip(0,len(t)-1)
        ys.append(np.r_[np.log(duration),tracks[ix].ravel()])
    return features(phones,cues),np.asarray(ys)


def tiny_voca_width(inputs, outputs):
    # Two equally wide hidden layers, counting every bias as a parameter.
    from math import sqrt
    linear = inputs + outputs + 2
    return round((sqrt(linear ** 2 + 4 * (4_500_000 - outputs)) - linear) / 2)


def train(expanded=False, six=False, pooled=False, contextual=False):
    pooled = pooled or contextual
    six = six or pooled
    ROOT.mkdir(exist_ok=True)
    destination=ROOT/"expanded-300k" if expanded else ROOT
    if six:
        from six_emotions import verified_rows
        six_rows = verified_rows()
        destination = ROOT/("six-4m5-pooled" if pooled else "six-4m5")
        heldout = [r for r in six_rows if r["split"] != "train"]
        heldout_authors = {r["source"].split("_")[0] for r in heldout if r["source"] != "original"}
        heldout_texts = [" ".join(tokens(r["transcript"])) for r in heldout]
        wanted_cues = {r["cue"] for r in six_rows}
        expanded = True
    baseline = None
    if contextual:
        baseline = json.loads((destination / "training.json").read_text())
        baseline_ids = set(baseline["training_audio_ids"])
        if fingerprint(destination / CHECKPOINT.name) != baseline["sha256"]:
            raise ValueError("Pooled training manifest and checkpoint differ.")
        destination = ROOT / "six-4m5-context"
    destination.mkdir(exist_ok=True)
    checkpoint=destination/CHECKPOINT.name
    cache=ROOT/("features-padded-v1" if expanded else "features-v1")
    cache.mkdir(exist_ok=True)
    xs=[]; ys=[]; used=[]; skipped={}; duration_frames=0
    from hashlib import sha256
    groups=("live","student-data","six-emotions") if pooled else (("six-emotions",) if six else ("live","student-data"))
    for group in groups:
        folder=OUTPUT/group
        manifest=json.loads((folder/"manifest.json").read_text())
        rows=six_rows if group=="six-emotions" else (manifest["scripts"] if group=="live" else manifest)
        for r in rows:
            p=folder/(r["id"]+".wav")
            if r["split"]!="train" or not p.exists():
                continue
            if contextual and r["id"] not in baseline_ids:
                continue
            if pooled and group!="six-emotions":
                if r.get("source","").split("_")[0] in heldout_authors:
                    continue
                text=" ".join(tokens(r["transcript"]))
                if any(t in text or text in t for t in heldout_texts):
                    continue
            token=sha256((fingerprint(p)+json.dumps(r,sort_keys=True)).encode()).hexdigest()
            c=cache/(token+".joblib")
            try:
                if not c.exists():
                    batch=examples(r,p,expanded)
                    joblib.dump(batch,c)
                x,y=joblib.load(c)
            except (RuntimeError,ValueError) as err:
                skipped[r["id"]]=str(err)
                continue
            if pooled:
                x=[f if f["cue"] in wanted_cues else {k:v for k,v in f.items() if k!="cue"} for f in x]
            if contextual:
                x=phrase_context(x)
            xs.extend(x); ys.append(y)
            duration_frames+=int(np.rint(np.exp(y[:,0])).sum())
            used.append(r["id"])
    if six and {f["cue"] for f in xs if "cue" in f} != {r["cue"] for r in six_rows}:
        raise ValueError("The aligned training examples must cover all six emotions.")
    if contextual and (set(used) != baseline_ids or len(xs) != baseline["phone_examples"]):
        raise ValueError("Matched-data retraining requires all baseline training recordings and phones.")
    vec=DictVectorizer(sparse=False)
    X=vec.fit_transform(xs).astype("float32")
    scale=StandardScaler()
    Y=scale.fit_transform(np.concatenate(ys)).astype("float32")
    width=tiny_voca_width(X.shape[1],Y.shape[1]) if six else (428 if expanded else 160)
    model=MLPRegressor(hidden_layer_sizes=(width,width),random_state=42,max_iter=85,
                       batch_size=min(128,len(X)),early_stopping=True,validation_fraction=.08)
    with threadpool_limits(limits=2),warnings.catch_warnings():
        warnings.simplefilter("ignore",ConvergenceWarning)
        fit_started = perf_counter()
        model.fit(X,Y)
        fit_seconds = perf_counter() - fit_started
    tmp=checkpoint.with_suffix(".tmp")
    joblib.dump((vec,scale,model),tmp,compress=3)
    os.replace(tmp,checkpoint)
    report=dict(optimizer_wall_seconds=round(fit_seconds,2), optimizer_steps=model._optimizer.t, training_audio_ids=used,skipped=skipped,phone_examples=len(X),aligned_phone_seconds=round(duration_frames/100,2),epochs=model.n_iter_,
                acoustic_parameters=sum(x.size for x in model.coefs_+model.intercepts_),sha256=fingerprint(checkpoint))
    if contextual:
        report["matched_baseline_sha256"] = baseline["sha256"]
    save_json(destination/"training.json",report)
    print(len(used),"training files;",len(X),"phones;",report["acoustic_parameters"],"parameters",flush=True)


world_waveform = functools.partial(world.synthesize, frame_period=10.)


def load_voice(checkpoint, *, adjusted=False, synthesizer=world_waveform, pronounce=pronunciation):
    """Bind one acoustic checkpoint to its renderer and optional learned delivery profile."""
    profile = None
    phrase_shapes = None
    if adjusted:
        saved = json.loads(checkpoint.with_name("prosody.json").read_text())
        if saved["checkpoint"] != fingerprint(checkpoint):
            raise ValueError("The pitch and pause settings belong to a different checkpoint.")
        profile = saved["profiles"]
        phrase_shapes = saved.get("phrase_shapes")
    return functools.partial(render, checkpoint=joblib.load(checkpoint), conditional_pitch=adjusted,
                             prosody=profile, synthesizer=synthesizer, phrase_shapes=phrase_shapes, pronounce=pronounce)


def phrasing(text, cues, pronounce=pronunciation):
    cue="neutral" if "neutral" in cues else "curious"
    phones, phone_cues, ending = [], [], ""
    for fragment in re.split(r"(\[[a-zA-Z -]{1,40}\])",text):
        if fragment.startswith("["):
            name=fragment[1:-1].lower()
            if name=="matter-of-fact":name="neutral"
            if name not in cues: raise ValueError("Supported cues: "+", ".join(sorted(cues)))
            cue=name;continue
        for segment in re.split(r"(?<=[.!?;,:])\s+",fragment):
            addition=[p for w in tokens(segment) for p in pronounce(w).split()]
            if addition and phones and ending:
                yield phones, phone_cues, ending
                phones, phone_cues = [], []
            mark=segment.rstrip(" \t\r\n\"'”’)]")[-1:]
            if addition or mark:
                ending=mark if mark in {".","!","?",";",",",":"} else ""
            phones.extend(addition)
            phone_cues.extend([cue]*len(addition))
    if phones:
        yield phones, phone_cues, ending


def render(text, checkpoint, *, conditional_pitch=False, prosody=None, synthesizer=world_waveform, phrase_shapes=None, pronounce=pronunciation):
    vec,scale,model=checkpoint
    cues={key[4:] for key in vec.vocabulary_ if key.startswith("cue=")}
    blocks=[]
    for phones,phone_cues,ending in phrasing(text,cues,pronounce):
        shape=phrase_shapes.get(ending,phrase_shapes["fallback"]) if phrase_shapes else None
        inputs=features(phones,phone_cues)
        if "start_distance" in vec.vocabulary_:
            inputs=phrase_context(inputs)
        with threadpool_limits(limits=1):
            y=scale.inverse_transform(model.predict(vec.transform(inputs)))
        track=[]
        # Anchor the short-phrase correction on the vowel so consonant closures keep their timing.
        vowel_index = next((i for i, phone in enumerate(phones) if phone[0] in "AEIOU"), None) if len(phones) <= 4 else None
        for index,(row,cue) in enumerate(zip(y,phone_cues)):
            profile=prosody.get(cue,{}) if prosody else {}
            duration=int(np.clip(np.exp(row[0])*profile.get("duration_scale",1.),3,30))
            if index == vowel_index and "short_phrase_extra_frames" in profile:
                duration=max(3,duration+round(profile["short_phrase_extra_frames"]))
            frame=row[1:].reshape(STEPS,-1)
            pos=np.linspace(0,STEPS-1,duration)
            track.append(np.column_stack([np.interp(pos,np.arange(STEPS),col) for col in frame.T]))
        tr=np.vstack(track)
        frame_cues=np.repeat(phone_cues,[len(frames) for frames in track]) if prosody else None
        if shape:
            positions=np.linspace(0,len(tr)-1,max(2,round(len(tr)*shape["duration_ratio"])))
            left=positions.astype(int)
            fraction=(positions-left)[:,None]
            tr=tr[left]*(1-fraction)+tr[np.minimum(left+1,len(tr)-1)]*fraction
            if frame_cues is not None:
                frame_cues=frame_cues[np.rint(positions).astype(int)]
        spec=world.decode_spectral_envelope(np.ascontiguousarray(tr[:,:BANDS]),RATE,world.get_cheaptrick_fft_size(RATE))
        ap=world.decode_aperiodicity(np.ascontiguousarray(tr[:,BANDS:-2].clip(-60,-.001)),RATE,world.get_cheaptrick_fft_size(RATE))
        log_pitch = tr[:,-2]
        if conditional_pitch and not getattr(model,"direct_voiced_pitch_",False):
            # Training used log(60 Hz) on unvoiced frames. Undo that mixture on voiced frames.
            voiced = np.clip(tr[:,-1], .48, 1.)
            log_pitch = (log_pitch - (1 - voiced) * np.log(60.)) / voiced
        if prosody:
            log_pitch=log_pitch.copy()
            for cue in set(phone_cues):
                if cue in prosody:
                    profile=prosody[cue]
                    use=frame_cues==cue
                    log_pitch[use]=profile["target_log_center"]+profile["pitch_scale"]*(log_pitch[use]-profile["source_log_center"])
        if shape:
            knots=shape["pitch_semitones"]
            correction=np.interp((np.arange(len(tr))+.5)/len(tr),(np.arange(len(knots))+.5)/len(knots),knots)
            log_pitch=log_pitch+np.log(2)*correction/12
        f=np.where(tr[:,-1]>.48,np.exp(log_pitch).clip(65,350),0.)
        sound=synthesizer(f,spec,ap,RATE)
        profile=prosody.get(phone_cues[-1],{}) if prosody else {}
        pause=profile.get("pause_s",.10)
        if "boundary_pauses" in profile:
            pause=profile["boundary_pauses"].get(ending,pause)
        blocks.extend([sound,np.zeros(int(RATE*pause))])
    if not blocks:raise ValueError("Enter English words to read aloud.")
    signal=np.concatenate(blocks)
    return np.asarray(signal*(29000/max(1e-6,np.abs(signal).max())),dtype="<i2")


if __name__=="__main__":
    import fcntl
    ROOT.mkdir(exist_ok=True)
    with (ROOT/"compute.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        import argparse
        parser=argparse.ArgumentParser()
        parser.add_argument("--expanded",action="store_true")
        parser.add_argument("--six",action="store_true")
        parser.add_argument("--pooled",action="store_true")
        parser.add_argument("--context",action="store_true")
        args=parser.parse_args()
        train(args.expanded,args.six,args.pooled,args.context)
