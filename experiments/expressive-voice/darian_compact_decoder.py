"""Standalone learned decoder for 24 kHz speech. Inference requires PyTorch only.

Input is natural-log, Slaney area-normalized 80-band MEL POWER, [B,T,80].
The Fourier synthesis approach is inspired by Siuzdak's Vocos paper, but this
module contains no Vocos imports or pretrained weights. All learned weights are
trained in the local compact-decoder experiment. The waveform stays on CPU when
using MPS because PyTorch's complex FFT synthesis is not implemented on MPS.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F


class TemporalBlock(nn.Module):
    def __init__(self, channels, hidden, scale):
        super().__init__()
        self.temporal = nn.Conv1d(channels, channels, 7, padding=3, groups=channels)
        self.norm = nn.LayerNorm(channels, eps=1e-6)
        self.expand = nn.Linear(channels, hidden)
        self.project = nn.Linear(hidden, channels)
        self.scale = nn.Parameter(torch.full((channels,), scale))

    def forward(self, x):
        z = self.temporal(x).transpose(1, 2)
        z = self.project(F.gelu(self.expand(self.norm(z))))
        return x + (z * self.scale).transpose(1, 2)


class CompactDecoder(nn.Module):
    sample_rate, hop, fft, bands = 24000, 256, 1024, 80
    feature_mean, feature_scale = -5., 5.

    def __init__(self, channels=128, hidden=256, layers=8):
        super().__init__()
        if min(channels, hidden, layers) < 1:
            raise ValueError('Decoder dimensions must be positive')
        self.config = dict(channels=channels, hidden=hidden, layers=layers)
        self.input = nn.Conv1d(self.bands, channels, 7, padding=3)
        self.norm = nn.LayerNorm(channels, eps=1e-6)
        self.blocks = nn.Sequential(*(TemporalBlock(channels, hidden, 1 / layers) for _ in range(layers)))
        self.final_norm = nn.LayerNorm(channels, eps=1e-6)
        self.output = nn.Linear(channels, self.fft + 2)
        self.register_buffer('window', torch.hann_window(self.fft), persistent=False)
        for module in self.modules():
            if isinstance(module, (nn.Conv1d, nn.Linear)):
                nn.init.trunc_normal_(module.weight, std=.02)
                nn.init.zeros_(module.bias)
        with torch.no_grad():
            self.output.bias[:self.fft // 2 + 1].fill_(-3.)

    def spectra(self, log_power):
        if log_power.ndim != 3 or log_power.shape[1] < 1 or log_power.shape[2] != self.bands:
            raise ValueError('Expected natural-log mel power [batch,frames,80]')
        x = ((log_power - self.feature_mean) / self.feature_scale).transpose(1, 2)
        x = F.pad(x, (0, 1), mode='replicate')
        x = self.norm(self.input(x).transpose(1, 2)).transpose(1, 2)
        x = self.final_norm(self.blocks(x).transpose(1, 2))
        log_magnitude, phase = self.output(x).transpose(1, 2).chunk(2, dim=1)
        return log_magnitude.clamp(-12, math.log(100)), phase

    def render(self, log_magnitude, phase):
        if log_magnitude.device.type == 'mps':
            log_magnitude, phase = log_magnitude.cpu(), phase.cpu()
        z = torch.polar(log_magnitude.float().exp(), phase.float())
        return torch.istft(z, self.fft, self.hop, window=self.window.to(z.device),
                           center=True, length=(z.shape[-1] - 1) * self.hop)

    def forward(self, log_power):
        return self.render(*self.spectra(log_power))
