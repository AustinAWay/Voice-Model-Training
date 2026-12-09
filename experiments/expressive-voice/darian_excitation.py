"""A learned mixed-excitation decoder for 100-band log magnitude features."""
import math
import torch
from torch import nn
from torch.nn import functional as F

FFT, HOP, RATE = 1024, 256, 24000


def mel_weights():
    # HTK triangular magnitude bands, without area normalization.
    edges = 700 * torch.expm1(torch.linspace(0, math.log1p(12000/700), 102))
    bins = torch.linspace(0, 12000, 513)[:,None]
    rising = (bins-edges[:-2])/(edges[1:-1]-edges[:-2])
    falling = (edges[2:]-bins)/(edges[2:]-edges[1:-1])
    return torch.minimum(rising,falling).clamp_min(0)


def analyze(wave):
    spectrum = torch.stft(wave,FFT,HOP,window=torch.hann_window(FFT),return_complex=True)
    return (spectrum.abs().transpose(1,2) @ mel_weights()).clamp_min(1e-5).log()


class ExcitationDecoder(nn.Module):
    def __init__(self,width=96, *, gate_pulses=False):
        super().__init__()
        self.gate_pulses = gate_pulses
        self.embed = nn.Linear(100,width)
        self.context = nn.ModuleList(nn.Conv1d(width,width,5,padding=2*d,dilation=d) for d in (1,2,4))
        self.norms = nn.ModuleList(nn.LayerNorm(width) for _ in self.context)
        self.controls = nn.Linear(width,202)
        nn.init.zeros_(self.controls.weight)
        nn.init.zeros_(self.controls.bias)
        weights = mel_weights()
        interpolation = weights / weights.sum(1,keepdim=True).clamp_min(1e-8)
        interpolation[0,0] = interpolation[-1,-1] = 1
        self.register_buffer('interpolation',interpolation.T.contiguous())
        self.register_buffer('band_sum',weights.sum(0).clamp_min(.1).log())
        self.register_buffer('window',torch.hann_window(FFT))

    def cycle_phase(self,hz):
        return (hz.double()/RATE).cumsum(-1).remainder(1).float()

    def forward(self,features,noise=None):
        h = self.embed((features+4)*.25)
        for conv,norm in zip(self.context,self.norms):
            h = h + F.silu(conv(norm(h).transpose(1,2)).transpose(1,2))
        pitch,voiced,correction,mixture = self.controls(h).split((1,1,100,100),-1)
        pitch = pitch.squeeze(-1).clamp(-1.6,1.2)
        n = (features.size(1)-1)*HOP
        frame_hz = 200*pitch.detach().exp()
        ramp = torch.arange(HOP,device=h.device)/HOP
        hz = torch.lerp(frame_hz[:,:-1,None],frame_hz[:,1:,None],ramp).reshape(-1,n)
        cycles = self.cycle_phase(hz)
        # Band-limited pulse train (finite sum of equal-amplitude harmonics).
        harmonics = (RATE*.46/hz).floor()
        theta = cycles*math.pi
        denom = theta.sin()
        small = denom.abs()<1e-5
        pulses = torch.where(small,harmonics,
                             ((2*harmonics+1)*theta).sin()/(2*torch.where(small,1.,denom))-.5)
        pulses = pulses*(2/harmonics).sqrt()
        if noise is None:
            noise = torch.randn((len(features),n),generator=torch.Generator().manual_seed(692)).to(h.device)
        def stft(wave):
            return torch.stft(wave,FFT,HOP,window=self.window,pad_mode='constant',return_complex=True)
        mix = (mixture+voiced+1.5).sigmoid() @ self.interpolation
        if self.gate_pulses:
            # Suppress the oscillator on confident unvoiced frames. A smooth
            # transition preserves mixed excitation around consonant boundaries.
            t = ((voiced.sigmoid() - .25) * 2).clamp(0,1)
            mix = mix * (t.square() * (3 - 2*t))
        envelope = ((features-self.band_sum+correction.clamp(-6,6)) @ self.interpolation).clamp(-14,6)
        # A causal filter with this magnitude supplies a consistent spectral phase.
        cepstrum = torch.fft.irfft(envelope,dim=-1)
        causal = F.pad(torch.cat((cepstrum[:,:,:1],2*cepstrum[:,:,1:512],cepstrum[:,:,512:513]),-1),(0,511))
        response = torch.polar(envelope.exp(),torch.fft.rfft(causal).imag)
        spectrum = (stft(pulses)*mix.transpose(1,2).sqrt() +
                    stft(noise)*(1-mix).clamp_min(1e-7).transpose(1,2).sqrt())
        spectrum = spectrum*response.transpose(1,2)/self.window.norm()
        wave = torch.istft(spectrum,FFT,HOP,window=self.window,length=n)
        return wave,pitch,voiced.squeeze(-1)
