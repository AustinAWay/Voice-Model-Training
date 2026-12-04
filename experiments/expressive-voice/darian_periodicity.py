"""Training-only periodicity loss for the harmonic and noise sources."""
import torch
from scipy.signal import firwin
from torch import nn
from torch.nn import functional as F

from tiny_voca.losses import masked_mean


class PeriodicityLoss(nn.Module):
    def __init__(self, sample_rate, hop):
        super().__init__()
        self.sample_rate = sample_rate
        self.hop = hop
        # The bands separate low formants, upper formants, and high-frequency noise.
        taps = [firwin(65, [low, high], fs=sample_rate, pass_zero=False)
                for low, high in [(300, 1500), (1500, 3200), (3200, 6500)]]
        self.register_buffer("filters", torch.stack([torch.tensor(t, dtype=torch.float32) for t in taps])[:, None])

    def statistics(self, wave, start, lag):
        filtered = F.conv1d(wave[:, None], self.filters, padding=self.filters.shape[-1] // 2)
        # Two hop lengths give a local estimate and keep independent glottal phases comparable.
        offsets = torch.arange(2 * self.hop, device=wave.device)
        indices = start[..., None] + offsets
        delayed = indices - lag[..., None]
        def take(index):
            flat = index.clamp(0, wave.shape[-1] - 1).flatten(1)
            values = filtered.gather(2, flat[:, None].expand(-1, filtered.shape[1], -1))
            return values.reshape(len(wave), filtered.shape[1], start.shape[1], -1)
        x, y = take(indices), take(delayed)
        power = (x.square() + y.square()).mean(-1)
        # Periodic bands approach zero. Independent noise approaches one.
        distance = (x - y).square().mean(-1) / power.clamp_min(1e-9)
        return (distance + 0.02).log(), power

    def forward(self, wave, target, frequency, trusted_voicing, frame_lengths):
        frames = torch.arange(frequency.shape[1], device=wave.device)[None].expand_as(frequency)
        start = frames * self.hop
        lag = (self.sample_rate / frequency).round().long().clamp_min(1)
        valid = (trusted_voicing > 0.5) & (start >= lag) & (frames + 2 <= frame_lengths[:, None])
        with torch.no_grad():
            reference, power = self.statistics(target, start, lag)
            mask = valid[:, None] & (power > power.amax(dim=2, keepdim=True) * 0.001) & (power > 1e-9)
        generated, _ = self.statistics(wave, start, lag)
        return masked_mean((generated - reference).abs(), mask)
