"""Rebalance existing periodic and non-repeating vowel energy by frequency."""
import torch
from torch import nn
from torch.nn import functional as F
from tiny_voca.model import TinyVoca

from darian_vowel_mask import vowel_mask


class CycleBalance(nn.Module):
    def __init__(self,vocab,styles):
        super().__init__()
        self.register_buffer('gain',torch.zeros(vocab,styles,12))
        self.register_buffer('color',torch.zeros(vocab,styles,12))
        centers=torch.tensor([0,180,350,550,820,1150,1600,2200,3000,4150,6200,12000.])
        hz=torch.linspace(0,12000,513)
        right=torch.searchsorted(centers,hz).clamp(1,len(centers)-1)
        pct=(hz-centers[right-1])/(centers[right]-centers[right-1])
        bins=F.one_hot(right-1,12)*(1-pct[:,None])+F.one_hot(right,12)*pct[:,None]
        self.register_buffer('bins',bins)
        self.register_buffer('window',torch.hann_window(1024))
        self.color_amount=1.

    def parts(self,wave,hz):
        # Align neighboring cycles using the integral of the local pitch contour.
        time=torch.arange(len(wave))
        f=time//256
        per_sample=torch.lerp(hz[f],hz[(f+1).clamp_max(len(hz)-1)],(time%256)/256)
        clock=per_sample.double().cumsum(0)/24000
        neighbors=[]
        for offset in (-2,-1,1,2):
            q=clock+offset
            j=torch.searchsorted(clock,q).clamp(1,len(clock)-1)
            frac=((q-clock[j-1])/(clock[j]-clock[j-1])).clamp(0,1).float()
            neighbors.append(torch.lerp(wave[j-1],wave[j],frac))
        smooth=(wave+sum(neighbors))/5
        def spec(x):
            return torch.stft(x,1024,256,window=self.window,pad_mode='constant',return_complex=True).T.contiguous()
        return spec(wave),spec(wave-smooth)

    def stats(self,src,res):
        pool=self.bins/self.bins.sum(0)
        power=(src.abs().square()@pool).clamp_min(1e-6)
        leftover=(res.abs().square()@pool).clamp_min(1e-6)
        return .5*power.log(),.5*(leftover/power).clamp(.0001,2).log()

    def render(self,wave,tokens,durations,speaker,hz):
        phones=tokens.repeat_interleave(durations)
        phones=F.pad(phones,(0,1),value=int(phones[-1]))
        src,res=self.parts(wave,hz)
        change=self.gain[phones,speaker]@self.bins.T
        changed=src+res*change.expm1()
        # Compensate gain per band, then apply the independently fitted tone correction.
        old,_=self.stats(src,res); new,_=self.stats(changed,res)
        correction=(old-new).clamp(-1,1)+self.color_amount*self.color[phones,speaker]
        changed=changed*(correction@self.bins.T).exp()
        result=torch.istft(changed.T.contiguous(),1024,256,window=self.window,length=len(wave))
        mask=vowel_mask(dict(tokens=tokens.tolist(),durations=durations.tolist()))
        return torch.lerp(wave,result,mask)


class CycleBalancePerformer(TinyVoca):
    @torch.inference_mode()
    def synthesize(self,tokens,stress,lengths,speakers,*args,**kwargs):
        pitch=[]
        def capture(module,inputs):pitch.append(inputs[1])
        with self.vocoder.register_forward_pre_hook(capture):
            wave,sizes,details=super().synthesize(tokens,stress,lengths,speakers,*args,**kwargs)
        for i,n in enumerate(sizes.tolist()):
            durations=details['durations'][i]
            wave[i,:n]=self.balance.render(wave[i,:n],tokens[i],durations,speakers[i],pitch[0][i,:n//256])
        return wave,sizes,details
