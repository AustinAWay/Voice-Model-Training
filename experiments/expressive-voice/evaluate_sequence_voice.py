"""Transcribe fresh text-to-waveform predictions for the full matched development set."""
import argparse
import json
import numpy as np
import torch
from scipy.io import wavfile
from scipy.signal import resample_poly
from rapidfuzz.distance import Levenshtein
from evaluate_student import recognize
from diagnose_voice import measure
from pilot import fingerprint, save_json
from sequence_voice import OUT, restore, speak
from six_emotions import DEST
from student import RATE,tokens
from sequence_voice_data import acoustic_targets


def evaluate(directory=OUT):
    torch.manual_seed(31);torch.set_num_threads(2)
    model=restore(directory/"reader.pt");scores={};measured_edits=0;recording_edits=0
    prosody={"synthesis": [], "recording": []}
    for row in json.loads((DEST/"manifest.json").read_text())["scripts"]:
        if row["split"]!="dev":continue
        words=tokens(row["transcript"])
        audio=speak(model,row["text"])
        heard=recognize(audio.astype(np.float32)/32768)
        sr,raw=wavfile.read(DEST/(row["id"]+".wav"))
        reference=resample_poly(raw.astype(float)/32768,RATE//np.gcd(RATE,sr),sr//np.gcd(RATE,sr))
        prosody["synthesis"].append(measure(audio))
        prosody["recording"].append(measure(reference.copy()))
        pitch,bands=acoustic_targets(reference)
        pitch=torch.from_numpy(pitch[None])
        with torch.no_grad():
            control=model.waveform(torch.from_numpy(bands[None]),pitch.clamp(min=60).log(),
                                   (pitch.gt(0).float()-.5)*20,torch.full_like(pitch,4))[0].numpy()
        measured_edits+=Levenshtein.distance(words,recognize(control/max(1e-6,np.abs(control).max())*.885))
        recording_edits+=Levenshtein.distance(words,recognize(reference.astype("float32")))
        scores[row["id"]]=[len(words),Levenshtein.distance(words,heard)]
    report=dict(checkpoint=fingerprint(directory/"reader.pt"),clips=len(scores),
                words=sum(x[0] for x in scores.values()),edits=sum(x[1] for x in scores.values()),
                measured_acoustics_edits=measured_edits,recording_edits=recording_edits, per_clip=scores)
    report["median_prosody"]={}
    for name,readings in prosody.items():
        measures={}
        for key in readings[0]:
            available=[r[key] for r in readings if r[key] is not None]
            measures[key]=float(np.median(available)) if available else None
        measures["clips_with_measurable_pitch"]=sum(r["median_pitch_hz"] is not None for r in readings)
        report["median_prosody"][name]=measures
    save_json(directory/"dev.json",report)
    print(report['clips'],report['words'],report['edits'],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--version",choices=("sequence-wave","sequence-full","sequence-periodicity"),default="sequence-wave")
    evaluate(OUT.parent/parser.parse_args().version)
