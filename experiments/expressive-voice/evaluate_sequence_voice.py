"""Transcribe fresh text-to-waveform predictions for the full matched development set."""
import json
import numpy as np
import torch
from rapidfuzz.distance import Levenshtein
from evaluate_student import recognize
from pilot import fingerprint, save_json
from sequence_voice import OUT, restore, speak
from six_emotions import DEST
from student import tokens


def evaluate():
    torch.manual_seed(31);torch.set_num_threads(2)
    model=restore();scores={}
    for row in json.loads((DEST/"manifest.json").read_text())["scripts"]:
        if row["split"]!="dev":continue
        words=tokens(row["transcript"])
        audio=speak(model,row["text"])
        heard=recognize(audio.astype(np.float32)/32768)
        scores[row["id"]]=[len(words),Levenshtein.distance(words,heard)]
    report=dict(checkpoint=fingerprint(OUT/"reader.pt"),clips=len(scores),
                words=sum(x[0] for x in scores.values()),edits=sum(x[1] for x in scores.values()),
                per_clip=scores)
    save_json(OUT/"dev.json",report)
    print(report['clips'],report['words'],report['edits'],flush=True)


if __name__=="__main__":evaluate()
