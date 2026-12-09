"""Render vowel interiors from text-conditioned periodic and aperiodic spectra."""
import math

import torch
from torch import nn
from torch.nn import functional as F
from tiny_voca.model import TinyVoca

from darian_cycle_balance import CycleBalance
from darian_vowel_mask import vowel_mask


class VowelRenderer(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.context = None
        self.pulse = None
        self.analysis = CycleBalance(1, 1)
        # Bands follow the ear's greater low-frequency resolution. The bandwidth
        # floor also keeps pitch harmonics out of the smooth spectral envelope.
        hz = torch.linspace(0, 12000, 513)
        grid = 700 * torch.expm1(torch.linspace(0, math.log1p(12000 / 700), 80))
        widths = torch.maximum(torch.full_like(grid, 100.), (grid + 700) * .037)
        kernels = torch.exp(-.5 * ((hz[:, None] - grid) / widths).square())
        self.register_buffer('pool', kernels / kernels.sum(0))
        right = torch.searchsorted(grid, hz).clamp(1, len(grid) - 1)
        weight = ((hz - grid[right - 1]) / (grid[right] - grid[right - 1])).clamp(0, 1)
        self.register_buffer('interp', F.one_hot(right - 1, 80)*(1-weight[:, None]) + F.one_hot(right, 80)*weight[:, None])
        self.head = nn.Sequential(nn.Linear(hidden + 160 + 1, 256), nn.LayerNorm(256), nn.SiLU(),
                                  nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 160))
        nn.init.zeros_(self.head[-1].bias)
        nn.init.zeros_(self.head[-1].weight)

    def analyze(self, wave, hz):
        spectrum, residual = self.analysis.parts(wave, hz)
        total = spectrum.abs().square() @ self.pool
        diffuse = (residual.abs().square() @ self.pool) / .8
        ratio = (diffuse / total.clamp_min(1e-9)).clamp(.001, .999)
        bands = torch.cat((total.clamp_min(1e-8).log()*.5, ratio.logit()*.5), -1)
        return bands[:-1], spectrum, residual

    def predict(self, hidden, hz, base):
        return base + self.head(torch.cat((hidden, base*.25, (hz / 200).log()[:, None]), -1))

    def transport(self, wave, bands, base, spectrum, residual, carrier):
        level, mix = bands.chunk(2, -1)
        native_level, native_mix = base.chunk(2, -1)
        # Preserve the native level contour while changing the vowel's formants.
        color = level - native_level
        color = color - (color * (2*native_level).softmax(-1)).sum(-1, keepdim=True)
        tone = (.85 * color.clamp(-1.5, 1.5)) @ self.interp.T
        turbulence = (.35 * (mix-native_mix).clamp(-1, 1)) @ self.interp.T
        diffuse = (residual.abs().square()/(spectrum.abs().square()+1e-5)).clamp(0,1)
        gain = torch.cat((tone,tone[-1:])) + diffuse*torch.cat((turbulence,turbulence[-1:]))
        return torch.istft((carrier*gain.exp()).T.contiguous(), 1024, 256,
                           window=self.analysis.window, length=len(wave))

    def render(self, wave, hidden, hz, tokens, durations):
        base, spec, res = self.analyze(wave, hz)
        bands = self.predict(hidden, hz, base)
        if self.context is not None:
            ctx, phones, time = self.context.gather_frames(hidden,tokens,durations)
            level, mix = bands.chunk(2,-1)
            bands = torch.cat((level+self.context(ctx,phones,time,level),mix),-1)
        carrier = self.pulse.rotate(wave, hidden, hz, spec) if self.pulse is not None else spec
        result = self.transport(wave, bands, base, spec, res, carrier)
        mask = vowel_mask(dict(tokens=tokens.tolist(), durations=durations.tolist()))
        return torch.lerp(wave, result, mask)


class ResynthesisPerformer(TinyVoca):
    @torch.inference_mode()
    def synthesize(self, tokens, stress, lengths, speakers, *args, **kwargs):
        captured = []
        def capture(module, inputs):
            captured.append(inputs[:2])
        with self.vocoder.register_forward_pre_hook(capture):
            wave, sizes, details = super().synthesize(tokens, stress, lengths, speakers, *args, **kwargs)
        hidden, pitch = captured[0]
        for i, n in enumerate(sizes.tolist()):
            frames = n // 256
            wave[i, :n] = self.renderer.render(wave[i, :n], hidden[i, :frames], pitch[i, :frames],
                                               tokens[i], details['durations'][i])
        return wave, sizes, details
