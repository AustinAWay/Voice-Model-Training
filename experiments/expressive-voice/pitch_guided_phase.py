"""Differentiable pitch-clock scaffold. Standard DSP, no learned parameters.

Shapes: log magnitude [B,513,T+1], continuous F0/voicing [B,T]. Integrate one
pitch clock over the whole utterance, derive harmonic-plus-noise source phase,
and add smooth minimum-phase envelope shaping from the fixed predicted spectrum.
This is an untrained mechanism prototype, not a claim of architectural novelty.
"""
import math
import torch
from torch.nn import functional as F

SAMPLE_RATE,HOP,FFT=24000,256,1024


def excitation(f0, voicing, seed=73, noise_level=.03):
    if f0.ndim!=2 or f0.shape!=voicing.shape or f0.shape[1]<1:
        raise ValueError('Expected F0 and voicing [batch,frames]')
    if not torch.isfinite(f0).all() or not torch.isfinite(voicing).all():
        raise ValueError('Non-finite pitch or voicing')
    if (f0<50).any() or (f0>600).any() or (voicing<0).any() or (voicing>1).any() or noise_level<0:
        raise ValueError('Expected F0 in 50..600 Hz and voicing in 0..1')
    f0,voicing=f0.cpu(),voicing.cpu()
    frames=f0.shape[1];samples=frames*HOP
    position=torch.arange(samples,dtype=torch.float64)/HOP
    low=position.floor().long();fraction=position-low
    knots=F.pad(f0.double().log(),(0,1),mode='replicate')
    frequency=(knots[:,low]*(1-fraction)+knots[:,low+1]*fraction).exp()
    phase=torch.remainder(2*math.pi*torch.cumsum(frequency/SAMPLE_RATE,dim=1),2*math.pi)
    # Closed-form sum of harmonics, with a fading top harmonic below Nyquist.
    count=(.45*SAMPLE_RATE/frequency).clamp_min(1);whole=count.floor()
    denominator=2*torch.sin(phase/2);tiny=denominator.abs()<1e-7
    core=torch.where(tiny,whole,
        torch.sin((whole+.5)*phase)/torch.where(tiny,torch.ones_like(denominator),denominator)-.5)
    pulse=(core+(count-whole)*torch.cos((whole+1)*phase))*torch.sqrt(2/count)
    voiced=F.pad(voicing.double(),(0,1),mode='replicate')
    voiced=voiced[:,low]*(1-fraction)+voiced[:,low+1]*fraction
    noise=torch.stack([torch.randn(samples,generator=torch.Generator().manual_seed(seed+i)) for i in range(len(f0))])
    return (voiced*pulse+(1-voiced+noise_level*voiced)*noise).float()


def envelope_phase(log_magnitude, coefficients=32):
    if log_magnitude.ndim!=3 or log_magnitude.shape[1]!=FFT//2+1:
        raise ValueError('Expected log magnitude [batch,513,frames+1]')
    if not 1<=coefficients<FFT//2:
        raise ValueError('Envelope coefficient count outside FFT support')
    log_magnitude=log_magnitude.cpu()
    cepstrum=torch.fft.irfft(log_magnitude,n=FFT,dim=1)
    lifter=torch.zeros(FFT,dtype=cepstrum.dtype)
    lifter[0]=1
    q=torch.arange(1,coefficients+1,dtype=cepstrum.dtype)
    lifter[1:coefficients+1]=1+torch.cos(math.pi*q/coefficients)
    return torch.fft.rfft(cepstrum*lifter[None,:,None],n=FFT,dim=1).imag


def guided_phase(log_magnitude, f0, voicing, seed=73, coefficients=32):
    if log_magnitude.shape!=(f0.shape[0],FFT//2+1,f0.shape[1]+1):
        raise ValueError('Pitch and magnitude frame grids differ')
    source=excitation(f0,voicing,seed=seed)
    z=torch.stft(source,FFT,HOP,window=torch.hann_window(FFT),center=True,pad_mode='constant',return_complex=True)
    phase=z.angle()+envelope_phase(log_magnitude,coefficients)
    if not torch.isfinite(phase).all():raise ValueError('Non-finite guided phase')
    return phase
