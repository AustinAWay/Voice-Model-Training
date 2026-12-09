"""Learn vowel pulse shape independently of the unknown recording time offset."""
import torch
from torch import nn
from torch.nn import functional as F


def relative_harmonics(wave, hz):
    # Four periods put consecutive harmonics four FFT bins apart. Removing the
    # fundamental phase makes a delay of the entire pulse invisible to the loss.
    k = torch.arange(1, 17)
    unit = torch.arange(-256, 256) / 128
    pos = torch.arange(len(hz))[:,None]*256 + unit*24000/hz[:,None].clamp(55,550)
    pos = pos.clamp(0, len(wave)-1)
    low = pos.long()
    frames = torch.lerp(wave[low],wave[(low+1).clamp_max(len(wave)-1)],pos-low)
    h = torch.fft.rfft(frames*torch.hann_window(512))[:,4*k]
    phase = h.angle() - k*h[:,:1].angle()
    return torch.polar(torch.ones_like(phase),phase), h.abs()


class VowelPulseShape(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(hidden+48,192), nn.LayerNorm(192), nn.SiLU(),
                                 nn.Linear(192,128), nn.SiLU(), nn.Linear(128,32))

    def forward(self, hidden, base, amplitude):
        cond = torch.cat((hidden, base.real, base.imag, amplitude.clamp_min(.001).log()*.25),-1)
        real, imag = self.net(cond).chunk(2,-1)
        return torch.complex(real,imag)

    def rotate(self, wave, hidden, hz, spectrum):
        base, amplitude = relative_harmonics(wave,hz)
        predicted = self(hidden,base,amplitude)
        # Conditional averages near zero indicate disagreement about phase.
        # Back off to the existing pulse when there is no consistent target.
        shift = (predicted*base.conj()).angle()*predicted.abs().clamp(0,1)
        shift[:,0] = 0
        shift = F.pad(shift,(1,1))
        order = torch.fft.rfftfreq(1024,1/24000)[None,:] / hz[:,None]
        index = order.long().clamp(0,16)
        phase = torch.lerp(shift.gather(1,index),shift.gather(1,index+1), (order-index).clamp(0,1))
        phase = torch.cat((phase,phase[-1:]),0)
        return spectrum * torch.polar(torch.ones_like(phase),phase)
