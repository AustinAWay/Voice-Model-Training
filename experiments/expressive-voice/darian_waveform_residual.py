"""Condition a small waveform correction on the speech decoder features."""
import torch
from torch import nn
from torch.nn import functional as F


class WaveformResidual(nn.Module):
    def __init__(self, channels, hop, width=24, group=16):
        super().__init__()
        if hop % group:
            raise ValueError("The waveform group must divide the acoustic hop.")
        self.hop = hop
        self.group = group
        self.condition = nn.Conv1d(channels + 1, width, 1)
        self.input = nn.Conv1d(group, width, 1)
        self.layers = nn.ModuleList(
            nn.Conv1d(width, 2 * width, 3, padding=d, dilation=d) for d in (1, 3, 9, 27))
        self.output = nn.Conv1d(width, group, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, wave, hidden, frequency, lengths):
        b, frames = frequency.shape
        valid = torch.arange(frames, device=wave.device)[None] < lengths[:, None]
        # Each group retains all consecutive sample phases; no decimation is performed.
        level = (wave.reshape(b, frames, self.hop).square().mean(-1) + 1e-5).sqrt()
        # For short rows, extend the last real level through padding before smoothing.
        frame = torch.arange(frames, device=wave.device)[None]
        level = level.gather(1, torch.minimum(frame, lengths[:, None] - 1))
        level = F.avg_pool1d(F.pad(level[:, None], (1, 1), mode="replicate"), 3, stride=1)
        level = level.repeat_interleave(self.hop // self.group, dim=2).clamp_min(0.008)
        folded = wave.reshape(b, -1, self.group).transpose(1, 2)
        pitch = (frequency.clamp_min(1).log() - 5.3)[..., None]
        condition = self.condition(torch.cat((hidden, pitch), -1).transpose(1, 2))
        x = self.input(folded / level) + condition.repeat_interleave(self.hop // self.group, dim=2)
        mask = valid[:, None].repeat_interleave(self.hop // self.group, dim=2)
        x = x * mask
        for layer in self.layers:
            signal, gate = layer(x).chunk(2, dim=1)
            x = (x + signal.tanh() * gate.sigmoid()) * mask
        delta = self.output(x).tanh() * level * mask
        return wave + delta.transpose(1, 2).reshape_as(wave)


class ResidualVocoder(nn.Module):
    def __init__(self, source, residual):
        super().__init__()
        self.source = source
        self.residual = residual

    def forward(self, hidden, frequency, lengths, noise=None, phase=None):
        wave = self.source(hidden, frequency, lengths, noise=noise, phase=phase)
        return self.residual(wave, hidden, frequency, lengths)
