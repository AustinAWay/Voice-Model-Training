"""Predict the recorded spectral envelope while retaining Darian's harmonic timing."""
import torch
from torch import nn
from torch.nn import functional as F
from tiny_voca.losses import mel_filterbank
from tiny_voca.model import length_mask


class BandEnvelope(nn.Module):
    fft = 1024
    bands = 48

    def __init__(self, config):
        super().__init__()
        self.hop = config.hop
        self.register_buffer('window', torch.hann_window(self.fft), persistent=False)
        bank = mel_filterbank(config.sample_rate, self.fft, self.bands)
        self.register_buffer('bank', bank / bank.sum(1, keepdim=True).clamp_min(1e-9), persistent=False)
        blend = bank / bank.sum(0, keepdim=True).clamp_min(1e-12)
        blend[0, 0] = blend[-1, -1] = 1
        self.register_buffer('blend', blend, persistent=False)

    def analyze(self, wave):
        spectrum = torch.stft(F.pad(wave, (0, self.fft // 2)), self.fft, self.hop, window=self.window, return_complex=True,
                              center=True, pad_mode='constant')
        power = spectrum.abs().square().transpose(1, 2)
        bands = power @ self.bank.T
        # Describe color separately from vocal effort.
        return spectrum, 0.5 * (bands.clamp_min(1e-7).log() -
                                power.mean(-1, keepdim=True).clamp_min(1e-7).log())

    def render(self, spectrum, changes, lengths):
        # Extend through the centered STFT's final boundary column.
        frames = torch.arange(spectrum.shape[-1], device=spectrum.device)[None]
        idx = torch.minimum(frames, lengths[:, None] - 1)
        samples = changes.shape[1] * self.hop
        changes = changes.gather(1, idx[..., None].expand(-1, -1, self.bands))
        gain = (changes @ self.blend).exp().transpose(1, 2)
        power = spectrum.abs().square()
        # Conserve frame power to retain dynamics and emphasis.
        norm = ((power.sum(1) + 1e-8) / ((power * gain.square()).sum(1) + 1e-8)).sqrt()
        wave = torch.istft(spectrum * gain * norm[:, None], self.fft, self.hop,
                           window=self.window, length=(spectrum.shape[-1]-1)*self.hop)
        return wave[:, :samples] * length_mask(lengths * self.hop, samples)


class EnvelopeHead(BandEnvelope):
    def __init__(self, config):
        super().__init__(config)
        width = 80
        self.trunk = nn.Linear(config.channels + self.bands, width)
        self.temporal = nn.Conv1d(width, width, 5, padding=2, groups=width)
        self.output = nn.Linear(width, self.bands)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def gains(self, hidden, native, lengths):
        mask = length_mask(lengths, hidden.shape[1])[..., None]
        x = F.silu(self.trunk(torch.cat((hidden, native.clamp(-8, 6)), -1))) * mask
        x = x + self.temporal(x.transpose(1, 2)).transpose(1, 2)
        return 1.6 * self.output(F.silu(x)).tanh() * mask

class EnvelopeVocoder(nn.Module):
    def __init__(self, source, config, head_type=EnvelopeHead):
        super().__init__()
        self.source = source
        self.head = head_type(config)

    def forward(self, hidden, f0, lengths, noise=None, phase=None):
        native = self.source(hidden, f0, lengths, noise=noise, phase=phase)
        spectrum, color = self.head.analyze(native)
        changes = self.head.gains(hidden, color[:, :hidden.shape[1]], lengths)
        return self.head.render(spectrum, changes, lengths)


class ModulationHead(BandEnvelope):
    """Match trained time/frequency contrast, retaining the broad spectral shape."""
    def __init__(self, config):
        super().__init__(config)
        self.delta = nn.Parameter(torch.zeros(5, self.bands), requires_grad=False)

    @staticmethod
    def components(color):
        # Frequency detail at two scales, then local time modulation over 139 ms.
        def smooth(x, width):
            return F.avg_pool1d(F.pad(x, (width//2,width//2), mode='replicate'),width,stride=1)
        narrow, broad = smooth(color,7), smooth(color,19)
        bands = torch.stack((color - narrow, narrow - broad, broad), dim=1)
        b, k, t, f = bands.shape
        slow = smooth(bands.permute(0,1,3,2).reshape(b*k,f,t),13).reshape(b,k,f,t).transpose(2,3)
        return torch.cat((bands - slow, slow[:,:2]), dim=1)

    def gains(self, hidden, native, lengths):
        frames = torch.arange(native.shape[1], device=native.device)[None]
        idx = torch.minimum(frames, lengths[:,None]-1)
        color = native.gather(1, idx[...,None].expand_as(native)).clamp(-8,6)
        components = self.components(color)
        return (components * self.delta[None,:,None]).sum(1).clamp(-1.2,1.2)


class SpeakerColorHead(BandEnvelope):
    """Move and reshape broad resonances while keeping the source pitch and frame energy."""
    anchors = 12

    def __init__(self, config):
        super().__init__(config)
        self.control = nn.Sequential(nn.Linear(self.bands, 32), nn.Tanh(),
                                     nn.Linear(32, 2*self.anchors))
        nn.init.zeros_(self.control[-1].weight)
        nn.init.zeros_(self.control[-1].bias)

    def gains(self, hidden, native, lengths):
        color = native.clamp(-8, 6)
        # Average adjacent bands so a resonance move does not transpose individual harmonics.
        smooth = F.avg_pool1d(F.pad(color,(2,2),mode="replicate"),5,stride=1)
        controls = self.control(smooth).tanh()
        # Condition on nearby frames and hold the last real frame through padding.
        frames = torch.arange(native.shape[1],device=native.device)[None]
        idx = torch.minimum(frames, lengths[:,None]-1)
        controls = controls.gather(1,idx[...,None].expand_as(controls)).transpose(1,2)
        controls = F.avg_pool1d(F.pad(controls,(2,2),mode="replicate"),5,stride=1).transpose(1,2)
        warp, gain = controls.chunk(2,dim=-1)
        def expand(anchors):
            return F.interpolate(anchors,size=self.bands,mode="linear",align_corners=True)
        position = (torch.arange(self.bands,device=native.device) + 2.5*expand(warp)).clamp(0,self.bands-1)
        low = position.long()
        shifted = torch.lerp(smooth.gather(2,low),smooth.gather(2,(low+1).clamp_max(self.bands-1)),position-low)
        return (shifted-smooth + .95*expand(gain)).clamp(-1.2,1.2)


class PhoneToneHead(BandEnvelope):
    """Match phoneme-specific resonance means and spectral detail."""
    def __init__(self, config):
        super().__init__(config)
        self.phone = nn.Linear(config.channels, config.vocab_size)
        self.profile = nn.Parameter(torch.zeros(config.vocab_size, self.bands))
        self.contrast = nn.Parameter(torch.zeros(config.vocab_size, self.bands))

    def correction(self, probabilities, color):
        broad = F.avg_pool1d(F.pad(color,(4,4),mode="replicate"),9,stride=1)
        return (probabilities @ self.profile + (probabilities @ self.contrast) * (color-broad)).clamp(-1.25,1.25)

    def gains(self, hidden, native, lengths):
        probabilities = self.phone(hidden).softmax(-1)
        return self.correction(probabilities, native.clamp(-8,6))
