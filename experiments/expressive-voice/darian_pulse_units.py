"""Pitch-synchronous vowel rendering from a compressed project-corpus inventory."""
import numpy as np
import torch
from tiny_voca.data import VOWEL_IDS
from tiny_voca.model import TinyVoca

RATE, HOP, WIDTH = 24000, 256, 256


class PulseUnits:
    def __init__(self, path):
        with np.load(path,allow_pickle=False) as bank:
            self.basis = bank['basis']
            self.mean = bank['mean']
            self.steps = bank['steps']
            self.codes = bank['codes']
            self.periods = bank['periods']
            self.levels = bank['levels']
            self.metadata = bank['metadata']
        self.by_phone = {p: np.flatnonzero(self.metadata[:,0]==p) for p in VOWEL_IDS}

    def choose(self,phone,left,right,stress,style,hz,duration):
        indices = self.by_phone[phone]
        if not len(indices):
            return None
        rows = self.metadata[indices]
        cost = (1.6*(rows[:,1]!=style) + .65*(rows[:,2]!=left) + .75*(rows[:,3]!=right)
                + .45*(rows[:,4]!=stress) + 3.8*np.abs(np.log(rows[:,5]/hz))
                + .95*np.abs(np.log(rows[:,6]/duration)))
        return rows[np.argmin(cost)]

    def render(self,wave,tokens,durations,stress,style,frame_hz):
        samples = wave.detach().numpy().copy()
        phones = tokens.numpy()
        spans = durations.numpy()
        nonempty = np.flatnonzero(spans)
        ends = spans.cumsum()*HOP
        for j,i in enumerate(nonempty):
            phone = phones[i]
            if phone not in VOWEL_IDS or spans[i]<3:
                continue
            stop = int(ends[i])
            start = stop-int(spans[i])*HOP
            hz = frame_hz[start//HOP:stop//HOP].numpy()
            row = self.choose(phone,phones[nonempty[max(j-1,0)]],phones[nonempty[min(j+1,len(nonempty)-1)]],
                              int(stress[i]),style,np.median(hz),spans[i])
            if row is None:
                continue
            lo,hi = row[-2:].astype(int)
            periods = self.periods[lo:hi]
            grains = (self.codes[lo:hi].astype(np.float32)*self.steps) @ self.basis + self.mean
            grains *= self.levels[lo:hi,None]
            segment = samples[start:stop]
            length = len(segment)
            output = np.zeros(length)
            weights = np.zeros(length)
            # Grain widths follow the donor period. Placement follows the performer.
            # This preserves formant frequencies when duration and pitch differ.
            mark = 0.
            while mark < length+periods[-1]:
                fraction = min(mark/max(1,length-1),1.)
                g = min(round(fraction*(len(grains)-1)),len(grains)-1)
                radius = periods[g]
                a,b = max(0,int(np.ceil(mark-radius))),min(length,int(np.floor(mark+radius))+1)
                if b>a:
                    phase = (np.arange(a,b)-mark)/radius
                    win = .5+.5*np.cos(np.pi*phase)
                    output[a:b] += np.interp((phase+1)*(WIDTH-1)/2,np.arange(WIDTH),grains[g])*win
                    weights[a:b] += win
                f0 = np.interp(mark/HOP,np.arange(len(hz)),hz)
                mark += RATE/np.clip(f0,55,540)
            output /= np.maximum(weights,.25)
            ratio = np.sqrt((np.mean(segment**2)+1e-10)/(np.mean(output**2)+1e-10))
            output *= np.clip(ratio,.20,4.)
            # Leave phone boundaries to the existing performer.
            t = np.arange(length)
            edge = min(.24*length,288.)
            blend = .5-.5*np.cos(np.pi*np.clip(np.minimum(t,length-1-t)/edge,0,1))
            segment += blend*(output-segment)
        return torch.from_numpy(samples)


class PulseUnitPerformer(TinyVoca):
    @torch.inference_mode()
    def synthesize(self,tokens,stress,lengths,speakers,*args,**kwargs):
        pitch=[]
        def capture(module,inputs):
            pitch.append(inputs[1])
        with self.vocoder.register_forward_pre_hook(capture):
            wave,n,details=super().synthesize(tokens,stress,lengths,speakers,*args,**kwargs)
        for i,size in enumerate(n.tolist()):
            wave[i,:size]=self.units.render(wave[i,:size],tokens[i],details['durations'][i],stress[i],
                                            int(speakers[i]),pitch[0][i])
        return wave,n,details
