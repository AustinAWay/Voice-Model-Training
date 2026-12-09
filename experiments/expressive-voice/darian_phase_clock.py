"""Frozen compact magnitude predictor plus a small recurrent phase generator.

Phase advances are integrated across the complete frame sequence. The recurrent
state carries between chunks; the magnitude backbone still needs its original
noncausal context. No recording phase is an inference input.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from darian_compact_decoder import CompactDecoder


class FrozenMagnitude(nn.Module):
    def __init__(self, config):
        super().__init__()
        if config.get('phase_channels',0):
            raise ValueError('Use the unadapted compact decoder as magnitude parent')
        original = CompactDecoder(**config)
        for name in ('input','norm','blocks','final_norm'):
            setattr(self,name,getattr(original,name))
        self.output = nn.Linear(config['channels'],513)
        self.requires_grad_(False)

    def load_compact(self, state):
        selected = {k:v for k,v in state.items() if not k.startswith('phase_adapter.')}
        selected['output.weight'] = state['output.weight'][:513]
        selected['output.bias'] = state['output.bias'][:513]
        self.load_state_dict(selected,strict=True)

    def forward(self, mel):
        features = ((mel+5)/5).transpose(1,2)
        features = F.pad(features,(0,1),mode='replicate')
        hidden = self.norm(self.input(features).transpose(1,2)).transpose(1,2)
        hidden = self.final_norm(self.blocks(hidden).transpose(1,2))
        return self.output(hidden).transpose(1,2).clamp(-12,math.log(100))


def minimum_phase(log_magnitude):
    cepstrum = torch.fft.irfft(log_magnitude,n=1024,dim=-1)
    lifter = cepstrum.new_zeros(1024)
    lifter[0] = lifter[512] = 1
    lifter[1:512] = 2
    return torch.fft.rfft(cepstrum*lifter,n=1024,dim=-1).imag


class PhaseClock(nn.Module):
    def __init__(self, hidden=32):
        super().__init__()
        self.project = nn.Linear(593,hidden)
        self.recurrent = nn.GRU(hidden,hidden,batch_first=True)
        self.advance = nn.Linear(hidden,513)
        self.initial = nn.Linear(hidden,513)
        nn.init.zeros_(self.advance.weight);nn.init.zeros_(self.advance.bias)
        nn.init.zeros_(self.initial.weight);nn.init.zeros_(self.initial.bias)
        omega = torch.remainder(2*math.pi*torch.arange(513,dtype=torch.float64)*256/1024,2*math.pi)
        self.register_buffer('bin_advance',omega.float(),persistent=False)

    def forward(self, log_magnitude, mel, state=None):
        if log_magnitude.ndim!=3 or mel.ndim!=3 or log_magnitude.shape[1]!=513 or mel.shape[-1]!=80:
            raise ValueError('Require log magnitude[B,513,T] and mel[B,T,80]')
        if log_magnitude.shape[0]!=mel.shape[0] or log_magnitude.shape[2]!=mel.shape[1]:
            raise ValueError('Phase features have different frame grids')
        features = torch.cat(((log_magnitude.transpose(1,2)+3)/4,(mel+5)/5),dim=-1)
        hidden, recurrent = self.recurrent(F.gelu(self.project(features)),None if state is None else state[0])
        advances = self.bin_advance + math.pi*torch.tanh(self.advance(hidden))
        if state is None:
            start = minimum_phase(log_magnitude[:,:,0]) + math.pi*torch.tanh(self.initial(hidden[:,0]))
            phase = torch.cat((start[:,None].double(),start[:,None].double()+advances[:,1:].double().cumsum(1)),dim=1)
        else:
            phase = state[1][:,None] + advances.double().cumsum(1)
        phase = torch.remainder(phase,2*math.pi)
        return phase.transpose(1,2).float(), (recurrent,phase[:,-1])


class PhaseClockDecoder(nn.Module):
    fft,hop,sample_rate = 1024,256,24000

    def __init__(self, magnitude_config, phase_hidden=32):
        super().__init__()
        self.config = dict(magnitude_config=magnitude_config,phase_hidden=phase_hidden)
        self.magnitude = FrozenMagnitude(magnitude_config)
        self.phase = PhaseClock(phase_hidden)
        self.register_buffer('window',torch.hann_window(1024),persistent=False)

    def spectra(self, mel):
        with torch.no_grad():
            magnitude = self.magnitude(mel)
        padded = F.pad(mel.transpose(1,2),(0,1),mode='replicate').transpose(1,2)
        phase, _ = self.phase(magnitude,padded)
        return magnitude,phase

    def render(self, magnitude, phase):
        spectrum = torch.polar(magnitude.float().exp(),phase.float())
        return torch.istft(spectrum,1024,256,window=self.window,
                           center=True,length=(spectrum.shape[-1]-1)*256)

    def forward(self, mel):
        return self.render(*self.spectra(mel))


def wrapped_l1(predicted, target, weights):
    delta = predicted-target
    error = torch.atan2(delta.sin(),delta.cos()).abs()
    return (error*weights).sum()/weights.sum().clamp_min(1e-8)


def continuity_losses(phase, target, amplitude):
    amplitude = amplitude.detach()
    weights = amplitude.sqrt()*(amplitude>amplitude.amax(dim=1,keepdim=True)*.03)
    temporal = torch.minimum(weights[:,:,1:],weights[:,:,:-1])
    frequency = torch.minimum(weights[:,1:],weights[:,:-1])
    return (wrapped_l1(torch.diff(phase,dim=2),torch.diff(target,dim=2),temporal),
            wrapped_l1(torch.diff(phase,dim=1),torch.diff(target,dim=1),frequency))
