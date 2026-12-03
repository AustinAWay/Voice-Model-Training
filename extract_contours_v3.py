"""Store time-aligned acoustic features for subsequent voice-model experiments."""
import io
import tarfile
import wave
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from scipy.signal import resample_poly
from math import gcd
from passage_v3 import SPEECH

def contour(data):
    with wave.open(io.BytesIO(data)) as w:
        assert w.getsampwidth()==2 and w.getnchannels()==1
        rate=w.getframerate()
        x=np.frombuffer(w.readframes(w.getnframes()),'<i2').astype(np.float32)/32768
    factor=gcd(rate,8000);x=resample_poly(x,8000//factor,rate//factor)
    # 50-ms frames every 20 ms, zero padded at the edges. First frame centered at t=0.
    frames=np.lib.stride_tricks.sliding_window_view(np.pad(x,(200,200)),400)[::160]
    energy=(frames**2).mean(1)
    z=frames-frames.mean(1,keepdims=True)
    spectrum=np.fft.rfft(z,n=1024)
    ac=np.fft.irfft(abs(spectrum)**2,n=1024)[:,:128]
    cumulative=np.column_stack([np.zeros(len(z)),np.cumsum(z*z,axis=1)])
    lags=np.arange(16,125)  # 65–500 Hz
    denom=np.sqrt(np.maximum(1e-14,cumulative[:,400-lags]*(cumulative[:,-1:]-cumulative[:,lags])))
    corr=ac[:,lags]/denom
    peaks=(corr[:,1:-1]>=corr[:,:-2]) & (corr[:,1:-1]>corr[:,2:])
    scores=np.where(peaks,corr[:,1:-1],-1)
    idx=(scores>=np.maximum(.70,.92*scores.max(axis=1,keepdims=True))).argmax(1)
    best=scores[np.arange(len(z)),idx];f0=8000/lags[1:-1][idx]
    level=10*np.log10(energy+1e-12)
    voiced=(best>=.70)&(level>-55)
    return np.column_stack([np.where(voiced,f0,0),level,np.where(voiced,best,0)]).astype('<f4')

def add(out,key,data):
    buf=io.BytesIO();np.save(buf,contour(data),allow_pickle=False);out.writestr(key+'.npy',buf.getvalue())
if __name__=='__main__':
    tmp=SPEECH/'contours.tmp'
    with ZipFile(tmp,'w',compression=ZIP_DEFLATED,compresslevel=2) as out:
        with tarfile.open(SPEECH/'dev-clean.tar.gz','r|gz') as archive:
            for m in archive:
                if m.name.endswith('.wav'):
                    add(out,'libri/'+m.name.split('/')[-1][:-4],archive.extractfile(m).read())
        for p in sorted((SPEECH/'crema-audio').glob('*.wav')):add(out,'crema/'+p.stem,p.read_bytes())
    tmp.replace(SPEECH/'contours.zip')
