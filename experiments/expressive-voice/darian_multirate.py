"""Darian acoustic bottlenecks and pitch-conditioned 24 kHz synthesis."""

import torch
from tiny_voca import model as tv
from torch import nn
from torch.nn import functional as F

ARCHITECTURE = "darian-multirate-v1"
RANK = 64


class TemporalGate(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.local = nn.Conv1d(width, width, 5, padding=2 * dilation, dilation=dilation, groups=width)
        self.mix = nn.Linear(width, 2 * width)

    def forward(self, x, keep):
        y = self.local((self.norm(x) * keep).transpose(1, 2)).transpose(1, 2)
        return (x + F.glu(self.mix(y))) * keep


class SubframeFilter(tv.SourceFilter):
    """Predict complex harmonic detail twice per frame and noise four times.

    The same seeded excitation drives both the noise source and local changes
    in pulse shape. No reference signal or second synthesis pass is needed.
    """

    def __init__(self, c, width=96):
        super().__init__(c)
        if (self.harmonic_steps, self.noise_steps) != (2, 4):
            raise ValueError("Expected two pulse and four noise steps per frame.")
        self.condition = nn.Linear(c.channels + 1, 2 * width)
        self.innovation = nn.Linear(1, width, bias=False)
        self.blocks = nn.ModuleList(TemporalGate(width, d) for d in (1, 2, 4))
        # Real gain includes DC and Nyquist. Phase has no degrees of freedom there.
        self.detail = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, c.synth_fft + 2))
        nn.init.zeros_(self.detail[-1].weight)
        nn.init.zeros_(self.detail[-1].bias)

    def controls(self, hidden, f0, noise, lengths):
        b, t, _ = hidden.shape
        log_pitch = (f0 / self.config.pitch_reference_hz).log()
        x = self.condition(torch.cat((hidden, log_pitch[..., None]), -1)).reshape(b, 2 * t, -1)
        innovations = noise.reshape(b, 2 * t, -1).mean(-1, keepdim=True) * self.config.synth_hop**0.5
        keep = tv.length_mask(lengths * 2, 2 * t)[..., None]
        x = (x + self.innovation(innovations)) * keep
        for block in self.blocks:
            x = block(x, keep)
        bins = self.config.synth_fft // 2 + 1
        gain, angle, hiss = self.detail(x).tanh().split([bins, bins - 2, 2], -1)
        response = torch.polar(gain.exp(), F.pad(angle, (1, 1)) * torch.pi)
        return response, hiss.reshape(b, t, 4)

    def forward(self, hidden, f0, lengths, noise=None, phase=None):
        c, frames = self.config, hidden.shape[1]
        audible = tv.length_mask(lengths * c.hop, frames * c.hop)
        if noise is None:
            noise = torch.randn(audible.shape, device=hidden.device)
        last = lengths[:, None] - 1
        index = torch.arange(frames, device=f0.device)[None]
        f0 = f0.gather(1, torch.minimum(index, last)).clamp(c.f0_min, c.f0_max)
        pulses = tv.pulse_train(f0, c.sample_rate, c.hop, c.harmonic_limit, phase)
        correction, noise_gain = self.controls(hidden, f0, noise, lengths)

        # Keep the parent's interpolation and end padding on both time grids.
        h = self.harmonic(hidden)
        sub = self._subframes(frames, lengths, 2)
        split = c.cep_causal + c.cep_anti
        envelope = 0.5 * (
            self._take(h[..., :split], sub // 2)
            + self._take(h[..., :split], torch.minimum((sub + 1) // 2, last))
        )
        causal = envelope[..., : c.cep_causal] * self.causal_lifter
        anti = envelope[..., c.cep_causal :] * self.anti_lifter
        gain = h[..., split:].flatten(1).gather(1, sub)
        causal = torch.cat((causal[..., :1] + gain[..., None], causal[..., 1:]), -1)
        response = tv.cepstrum_response(causal, anti, c.synth_fft) * self._take(correction, sub)
        tone = self._shape(pulses * audible, response, c.synth_fft, c.synth_hop, self.synth_window)

        n = self.noise(hidden)
        sub = self._subframes(frames, lengths, 4)
        shape = self._take(n[..., : c.noise_cep], sub // 4) * self.noise_lifter
        gain = (n[..., c.noise_cep :] + noise_gain).flatten(1).gather(1, sub)
        shape = torch.cat((shape[..., :1] + gain[..., None], shape[..., 1:]), -1)
        hiss = self._shape(
            noise * audible,
            tv.cepstrum_response(shape, None, c.noise_fft),
            c.noise_fft,
            c.noise_hop,
            self.noise_window,
        )
        return (tone + hiss) * audible


def projections(model):
    for block in model.acoustic_stack.blocks:
        yield block.attention, "qkv"
        yield block, "expand"
        yield block, "project"


def convert(model, moments=None, rank=RANK):
    """Change only the frame decoder. With no calibration, load a strict state next."""
    model.acoustic_rank = rank
    for module, name in projections(model):
        layer = getattr(module, name)
        if min(layer.in_features, layer.out_features) < rank:
            raise ValueError("Acoustic width is smaller than the bottleneck.")
        pair = nn.Sequential(
            nn.Linear(layer.in_features, rank, bias=False), nn.Linear(rank, layer.out_features)
        )
        if moments is not None:
            moments[layer].factor(layer, pair)
        setattr(module, name, pair)
    source = model.vocoder
    model.vocoder = SubframeFilter(model.config)
    model.vocoder.harmonic = source.harmonic
    model.vocoder.noise = source.noise
    return model


def load_export(saved):
    from tiny_voca.config import Config
    from tiny_voca.text import frontend_fingerprint

    if saved["format_version"] != ARCHITECTURE or saved["rank"] != RANK:
        raise ValueError("Incompatible Darian architecture")
    if saved["frontend"]["fingerprint"] != frontend_fingerprint():
        raise ValueError("Incompatible phoneme inventory")
    model = convert(tv.TinyVoca(Config.from_dict(saved["config"])))
    model.load_state_dict(saved["model"], strict=True)
    return model.eval()
