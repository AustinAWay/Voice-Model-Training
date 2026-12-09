"""Small speech decoder learned from a teacher's unwrapped Fourier outputs."""
import torch
from torch import nn
from torch.nn import functional as F


class MatchedDecoder(nn.Module):
    def __init__(self, width=192):
        super().__init__()
        self.register_buffer("inverse_bank", torch.zeros(513,80))
        self.register_buffer("magnitude_bank", torch.zeros(100,513))
        self.register_buffer("center", torch.zeros(1026))
        self.register_buffer("scale", torch.ones(1026))
        self.input = nn.Linear(100,width)
        self.temporal = nn.ModuleList(nn.Conv1d(width,width,5,padding=2*d,dilation=d)
                                      for d in (1,2,4,1,2))
        self.norm = nn.ModuleList(nn.LayerNorm(width) for _ in self.temporal)
        self.output = nn.Linear(width,1026)

    def convert(self, mel):
        power = mel.exp() @ self.inverse_bank.T
        log_amplitude = (power.clamp_min(0).sqrt() @ self.magnitude_bank.T).clamp_min(1e-5).log()
        return torch.cat((log_amplitude,log_amplitude[:,-1:]),dim=1)

    def predict(self, converted):
        h = self.input((converted + 3) / 4)
        for conv,norm in zip(self.temporal,self.norm):
            h = h + F.gelu(conv(norm(h).transpose(1,2)).transpose(1,2))
        return self.output(h)*self.scale + self.center

    def forward(self, mel):
        mag,phase = self.predict(self.convert(mel)).transpose(1,2).chunk(2,1)
        spectrum = torch.polar(mag.clamp(-16,4.60517).exp(),phase)
        return torch.istft(spectrum,1024,256,window=torch.hann_window(1024,device=mel.device),
                           length=mel.shape[1]*256)
