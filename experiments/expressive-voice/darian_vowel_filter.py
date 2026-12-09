"""A learned, phone-conditioned vowel envelope and aspiration correction."""
import math

import torch
from torch import nn
from tiny_voca.data import VOWEL_IDS
from tiny_voca.model import TinyVoca

HOP = 256
FFT = 1024
BANDS = 24


class VowelFilter(nn.Module):
    def __init__(self, vocab, speakers):
        super().__init__()
        self.phone = nn.Embedding(vocab, 12)
        self.delivery = nn.Embedding(speakers, 4)
        self.controls = nn.Sequential(nn.Linear(BANDS + 16, 64), nn.SiLU(), nn.Linear(64, BANDS * 2))
        nn.init.zeros_(self.controls[-1].weight)
        nn.init.zeros_(self.controls[-1].bias)
        position = torch.log1p(torch.linspace(0, 12000, FFT//2+1)/700) / math.log1p(12000/700) * (BANDS-1)
        bins = (1-(position[:, None]-torch.arange(BANDS)).abs()).clamp_min(0)
        self.register_buffer('interpolation', bins.T.contiguous())
        self.register_buffer('pool', bins / bins.sum(0))
        self.register_buffer('window', torch.hann_window(FFT))
        self.register_buffer('vowels', torch.tensor([i in VOWEL_IDS for i in range(vocab)]))

    def spectrum(self, wave):
        return torch.stft(wave, FFT, HOP, window=self.window, pad_mode='constant', return_complex=True).T.contiguous()

    def describe(self, power):
        log_energy = (power @ self.pool).clamp_min(1e-7).log()
        log_flatness = power.clamp_min(1e-7).log() @ self.pool - log_energy
        return torch.cat((log_energy, log_flatness), -1)

    def coefficients(self, power, phone, speaker):
        envelope = (power @ self.pool).clamp_min(1e-7)
        h = torch.cat((envelope.log().clamp(-12, 6)/5, self.phone(phone), self.delivery(speaker)), -1)
        color, breath = self.controls(h).chunk(2, -1)
        gain = (1.25 * color.tanh() @ self.interpolation).exp()
        diffuse = (.35 * (breath - 3).sigmoid()) @ self.interpolation
        return gain * (1-diffuse).sqrt(), gain * (diffuse * (envelope @ self.interpolation)).sqrt()

    def render(self, wave, tokens, durations, speaker):
        durations = durations.flatten()
        owners = torch.arange(len(tokens)).repeat_interleave(durations)
        phone = tokens[owners]
        if not self.vowels[phone].any():
            return wave
        src = self.spectrum(wave)
        ids = torch.cat((phone, phone[-1:]))
        harmonic, diffuse = self.coefficients(src.abs().square(), ids, speaker.expand_as(ids))
        noise = torch.randn(wave.shape, generator=torch.Generator().manual_seed(318)).to(wave)
        spec = src * harmonic + self.spectrum(noise) / self.window.norm() * diffuse
        changed = torch.istft(spec.T.contiguous(), FFT, HOP, window=self.window, length=len(wave))
        ends = durations.cumsum(0) * HOP
        starts = ends - durations * HOP
        sample = torch.arange(wave.numel(), device=wave.device)
        owner = owners.repeat_interleave(HOP)
        distance = torch.minimum(sample-starts[owner], ends[owner]-1-sample)
        blend = .5 - .5 * (math.pi * distance.clamp(0,144) / 144).cos()
        return torch.lerp(wave, changed, blend * self.vowels[tokens[owner]])


class VowelPerformer(TinyVoca):
    use_vowel_filter = False

    @torch.inference_mode()
    def synthesize(self, tokens, stress, lengths, speakers, *args, **kwargs):
        wave, samples, details = super().synthesize(tokens, stress, lengths, speakers, *args, **kwargs)
        if self.use_vowel_filter:
            for i, n in enumerate(samples.tolist()):
                wave[i, :n] = self.vowel_filter.render(wave[i, :n], tokens[i], details['durations'][i], speakers[i])
        return wave, samples, details
