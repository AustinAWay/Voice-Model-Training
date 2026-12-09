"""Predict the spectral envelope and within-harmonic magnitude on separate grids."""

import torch
from torch import nn
from torch.nn import functional as F


class HarmonicMagnitude(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(hidden + 1, 128), nn.LayerNorm(128), nn.SiLU(), nn.Linear(128, 48)
        )
        self.env = nn.Sequential(nn.Linear(48 + 80, 192), nn.SiLU(), nn.Linear(192, 80))
        self.shape = nn.Sequential(
            nn.Conv1d(48 + 12 + 3, 80, 3, padding=1),
            nn.SiLU(),
            nn.Conv1d(80, 80, 3, padding=1),
            nn.SiLU(),
            nn.Conv1d(80, 12, 1),
        )
        self.register_buffer("window", torch.hann_window(1024))
        hz = torch.fft.rfftfreq(1024, 1 / 24000)
        centers = 700 * torch.expm1(
            torch.linspace(0, torch.log1p(torch.tensor(12000 / 700)), 80)
        )
        kernel = torch.exp(
            -0.5
            * ((hz[:, None] - centers) / (0.038 * (centers + 700)).clamp_min(100)) ** 2
        )
        self.register_buffer("pool", kernel / kernel.sum(0))
        j = torch.searchsorted(centers, hz).clamp(1, 79)
        frac = ((hz - centers[j - 1]) / (centers[j] - centers[j - 1])).clamp(0, 1)
        self.register_buffer(
            "interp",
            F.one_hot(j - 1, 80) * (1 - frac[:, None])
            + F.one_hot(j, 80) * frac[:, None],
        )
        self.register_buffer("grid", torch.arange(48 * 12) / 12)
        self.register_buffer("hz_bins", hz)
        for m in (self.env[-1], self.shape[-1]):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    @staticmethod
    def lookup(values, positions):
        pos = positions.clamp(0, values.shape[1] - 1)
        lo = pos.long()
        return torch.lerp(
            values.gather(1, lo),
            values.gather(1, (lo + 1).clamp_max(values.shape[1] - 1)),
            pos - lo,
        )

    def analyze(self, wave, hz):
        spec = torch.stft(
            wave,
            1024,
            256,
            window=self.window,
            pad_mode="constant",
            return_complex=True,
        ).T.contiguous()
        mag = spec[:-1].abs().clamp_min(0.003).log()
        env = 0.5 * ((2 * mag).exp() @ self.pool).clamp_min(1e-8).log()
        shape = mag - env @ self.interp.T
        hz = hz.clamp(50, 580)
        sampled = self.lookup(shape, self.grid[None, :] * hz[:, None] * 1024 / 24000)
        return env, sampled.reshape(-1, 48, 12), spec

    def predict(self, hidden, hz, env, shape):
        h = self.proj(torch.cat((hidden, (hz / 200).log()[:, None]), -1))
        pitch = hz[:, None].expand(-1, 48)
        k = self.grid[::12][None, :].expand_as(pitch)
        loc = torch.stack(
            (k / 48, (pitch * k / 700).log1p() * 0.3, (pitch / 200).log()), 1
        )
        cond = torch.cat(
            (h[:, :, None].expand(-1, -1, 48), shape.transpose(1, 2), loc), 1
        )
        return env + self.env(torch.cat((h, env * 0.25), -1)), shape + self.shape(
            cond
        ).transpose(1, 2)

    def render(self, wave, hidden, hz, tokens, durations, iterations=0):
        from darian_vowel_mask import vowel_mask

        env, shape, spec = self.analyze(wave, hz)
        level, detail = self.predict(hidden, hz, env, shape)
        pos = self.hz_bins[None, :] / hz[:, None] * 12
        new = self.lookup(detail.reshape(-1, 576), pos)
        original = self.lookup(shape.reshape(-1, 576), pos)
        logs = spec[:-1].abs().clamp_min(0.003).log()
        correction = ((level - env) @ self.interp.T).clamp(-2.4, 2.4) + (
            new - original
        ).clamp(-2, 2) * (pos < 575)
        desired = (logs + correction).exp()
        mag = torch.cat((desired, desired[-1:]), 0)
        phase = spec.angle()
        for step in range(iterations + 1):
            modified = torch.istft(
                torch.polar(mag, phase).T.contiguous(),
                1024,
                256,
                window=self.window,
                length=len(wave),
            )
            if step < iterations:
                phase = torch.stft(
                    modified,
                    1024,
                    256,
                    window=self.window,
                    pad_mode="constant",
                    return_complex=True,
                ).T.angle()
        mask = vowel_mask(dict(tokens=tokens.tolist(), durations=durations.tolist()))
        return torch.lerp(wave, modified, mask)
