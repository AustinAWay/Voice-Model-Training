"""Convert narrated chapters to phone training examples using local word timestamps."""
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from faster_whisper import WhisperModel


@lru_cache(maxsize=1)
def aligner():
    snapshots=Path.home()/".cache/huggingface/hub/models--Systran--faster-whisper-base.en/snapshots"
    return WhisperModel(str(sorted(snapshots.iterdir())[0]),device="cpu",compute_type="int8",cpu_threads=2)


def chunks(path, transcript, tokenize):
    sr,raw=wavfile.read(path)
    signal=np.ascontiguousarray(resample_poly(raw.astype(np.float32)/32768,16000,sr))
    segments,_=aligner().transcribe(signal,language="en",beam_size=1,word_timestamps=True,
                                     condition_on_previous_text=False)
    heard=[]
    for seg in segments:
        for word in seg.words:
            for token in tokenize(word.word):
                heard.append((token,word.start,word.end))
    expected=tokenize(transcript)
    matching=SequenceMatcher(None,expected,[h[0] for h in heard],autojunk=False)
    for _,j,n in matching.get_matching_blocks():
        end=j+n
        while j<end:
            k=j+1
            while k<end and k-j<14 and heard[k][2]-heard[j][1]<7:
                k+=1
            if k-j>=3:
                start=max(0,int(16000*(heard[j][1]-.02)))
                stop=int(16000*(heard[k-1][2]+.02))
                yield [w[0] for w in heard[j:k]],signal[start:stop].astype(float)
            j=k
