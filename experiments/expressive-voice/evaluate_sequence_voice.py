"""Transcribe fresh text-to-waveform predictions for the full matched development set."""
import json
import numpy as np
import torch
from scipy.io import wavfile
from scipy.signal import resample_poly
from rapidfuzz.distance import Levenshtein
from evaluate_student import recognize
from pilot import fingerprint, save_json
from sequence_voice import OUT, restore, speak
from six_emotions import DEST
from student import RATE,tokens
from sequence_voice_data import acoustic_targets


def evaluate():
    torch.manual_seed(31);torch.set_num_threads(2)
    model=restore();scores={};measured_edits=0;recording_edits=0
    for row in json.loads((DEST/"manifest.json").read_text())["scripts"]:
        if row["split"]!="dev":continue
        words=tokens(row["transcript"])
        audio=speak(model,row["text"])
        heard=recognize(audio.astype(np.float32)/32768)
        sr,raw=wavfile.read(DEST/(row["id"]+".wav"))
        reference=resample_poly(raw.astype(float)/32768,RATE//np.gcd(RATE,sr),sr//np.gcd(RATE,sr))
        pitch,bands=acoustic_targets(reference)
        pitch=torch.from_numpy(pitch[None])
        with torch.no_grad():
            control=model.waveform(torch.from_numpy(bands[None]),pitch.clamp(min=60).log(),
                                   (pitch.gt(0).float()-.5)*20,torch.full_like(pitch,4))[0].numpy()
        measured_edits+=Levenshtein.distance(words,recognize(control/max(1e-6,np.abs(control).max())*.885))
        recording_edits+=Levenshtein.distance(words,recognize(reference.astype("float32")))
        scores[row["id"]]=[len(words),Levenshtein.distance(words,heard)]
    report=dict(checkpoint=fingerprint(OUT/"reader.pt"),clips=len(scores),
                words=sum(x[0] for x in scores.values()),edits=sum(x[1] for x in scores.values()),
                measured_acoustics_edits=measured_edits,recording_edits=recording_edits, per_clip=scores)
    save_json(OUT/"dev.json",report)
    print(report['clips'],report['words'],report['edits'],flush=True)


if __name__=="__main__":evaluate()
