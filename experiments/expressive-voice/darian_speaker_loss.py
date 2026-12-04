"""Match speaker embeddings of aligned generated and recorded windows during training."""
import torch
from torch import nn
from torchaudio.transforms import Resample
from tiny_voca.losses import mel_filterbank


class SpeakerFeatureLoss(nn.Module):
    def __init__(self):
        super().__init__()
        from resemblyzer import VoiceEncoder
        self.encoder = VoiceEncoder("cpu", verbose=False).requires_grad_(False).eval()
        self.resample = Resample(24000, 16000)
        self.register_buffer("window", torch.hann_window(400))
        self.register_buffer("filters", mel_filterbank(16000, 400, 40))

    def embed(self, wave, lengths):
        # Use the central 1.6 seconds of real audio, padding only shorter readings.
        audio = self.resample(wave)
        lengths = ((lengths * 2 + 2) // 3).clamp_max(audio.shape[1])
        count = 160 * 160
        start = ((lengths - count) // 2).clamp_min(0)
        index = start[:, None] + torch.arange(count, device=wave.device)
        valid = index < lengths[:, None]
        excerpt = audio.gather(1, index.clamp_max(audio.shape[1] - 1)) * valid
        rms = (excerpt.square().sum(1) / valid.sum(1).clamp_min(1) + 1e-8).sqrt()
        excerpt = excerpt * (10 ** (-30 / 20) / rms).clamp_min(1)[:, None]
        spectrogram = torch.stft(excerpt, 400, 160, window=self.window, center=True,
                                 pad_mode="constant", return_complex=True)
        power = torch.view_as_real(spectrogram).square().sum(-1)
        mel = (self.filters @ power).transpose(1, 2)[:, :160].contiguous()
        return self.encoder(mel)

    def forward(self, wave, target, lengths):
        with torch.no_grad():
            reference = self.embed(target, lengths)
        predicted = self.embed(wave, lengths)
        return (1 - (predicted * reference).sum(1)).mean()
