"""Restore bandwise harmonic and transient contrast to the scratch-trained waveform."""
import torch
from torch import nn
from torch.nn import functional as F


class DetailFilter(nn.Module):
    fft = 1024
    hop = 128
    bands = 20

    def __init__(self, source, sample_rate):
        super().__init__()
        self.source = source
        self.scales = nn.Parameter(torch.zeros(4, self.bands), requires_grad=False)
        frequency = torch.linspace(0, sample_rate / 2, self.fft // 2 + 1)
        position = torch.log1p(frequency / 350)
        position = position * ((self.bands - 1) / position[-1])
        self.register_buffer("weights", (1 - (position[:, None] - torch.arange(self.bands)).abs()).clamp_min(0), persistent=False)
        self.register_buffer("window", torch.hann_window(self.fft), persistent=False)

    def analyze(self, wave):
        spectrum = torch.stft(wave, self.fft, self.hop, window=self.window, pad_mode="constant", return_complex=True)
        magnitude = spectrum.abs().clamp_min(1e-5).log()
        # Express detail relative to the nearby frequency envelope. Preserve the phase.
        def smooth(x, width):
            return F.avg_pool1d(F.pad(x, (width // 2, width // 2), mode="replicate"), width, stride=1)

        smooth_frequency = smooth(magnitude.transpose(1, 2), 13).transpose(1, 2)
        fine = magnitude - smooth_frequency
        short_average = smooth(smooth_frequency, 7)
        transient = smooth_frequency - short_average
        movement = short_average - smooth(smooth_frequency, 29)
        return spectrum, (fine, transient, movement)

    def filter(self, wave):
        spectrum, components = self.analyze(wave)
        gains = self.scales @ self.weights.T
        correction = gains[3, :, None]
        for detail, gain in zip(components, gains):
            correction = correction + detail * gain[:, None]
        return torch.istft(spectrum * correction.clamp(-1.2, 1.2).exp(), self.fft, self.hop,
                           window=self.window, length=wave.shape[-1])

    def forward(self, hidden, f0, lengths, noise=None, phase=None):
        wave = self.source(hidden, f0, lengths, noise=noise, phase=phase)
        samples = lengths * (wave.shape[1] // hidden.shape[1])
        if (samples == wave.shape[1]).all():
            return self.filter(wave)
        # Trim before temporal smoothing so padding cannot alter the last syllable.
        rows = []
        for row, n in zip(wave, samples.tolist()):
            filtered = self.filter(row[None, :n])
            rows.append(F.pad(filtered, (0, wave.shape[1] - n)))
        return torch.cat(rows)
