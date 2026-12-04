"""Shape the glottal excitation upstream of Darian's learned vocal-tract filters."""
import torch
from torch import nn
from torch.nn import functional as F
from tiny_voca.model import SourceFilter, cepstrum_response, length_mask, pulse_train


class PulseShape(nn.Module):
    # Delayed copies span the early part of a pitch cycle, from closure to opening.
    offsets = (0.025, 0.06, 0.13, 0.25)

    def __init__(self, channels):
        super().__init__()
        self.controls = nn.Sequential(nn.Linear(channels, 16), nn.Tanh(), nn.Linear(16, 5))
        nn.init.zeros_(self.controls[-1].weight)
        nn.init.zeros_(self.controls[-1].bias)

    def forward(self, hidden, f0, lengths, noise, phase, c):
        frames = hidden.shape[1]
        index = torch.arange(frames, device=f0.device)[None]
        valid = torch.minimum(index, lengths[:, None] - 1)
        f0 = f0.gather(1, valid)
        native = pulse_train(f0, c.sample_rate, c.hop, c.harmonic_limit, phase)
        controls = self.controls(hidden).tanh()
        controls = controls.gather(1, valid[..., None].expand_as(controls))
        positions = torch.arange(native.shape[1], device=f0.device)
        frame = positions // c.hop
        after = (frame + 1).clamp_max(frames - 1)
        fraction = (positions % c.hop).float() / c.hop
        log_f0 = f0.clamp_min(1).log()
        period = c.sample_rate / torch.lerp(log_f0[:, frame], log_f0[:, after], fraction).exp()
        weights = torch.lerp(controls[:, frame], controls[:, after], fraction[:, None])
        shaped = native
        for k, offset in enumerate(self.offsets):
            # Interpolate between integer delays. Zero history before the onset.
            delay = period * offset
            earlier = positions - delay.floor().long()
            later_tap = native.gather(1, earlier.clamp_min(0)) * (earlier >= 0)
            older_tap = native.gather(1, (earlier - 1).clamp_min(0)) * (earlier > 0)
            delayed = torch.lerp(later_tap, older_tap, delay.frac())
            shaped = shaped + 0.5 * weights[..., k] * (delayed - native)
        # Aspiration travels through the harmonic tract filter; the separate
        # native consonant-noise branch keeps its original envelope.
        breath = noise - F.pad(noise[:, :-1], (1, 0))
        return shaped + 0.25 * weights[..., -1] * breath


def smooth_oscillator_pitch(f0, lengths, strength, config):
    """Damp short pitch deviations without averaging across register breaks."""
    index = torch.arange(f0.shape[1], device=f0.device)[None]
    log_pitch = f0.gather(1, torch.minimum(index, lengths[:, None] - 1)).log()
    nearby = F.pad(log_pitch[:, None], (2, 2), mode="replicate")[:, 0].unfold(1, 5, 1)
    deviations = nearby - log_pitch[:, :, None]
    weights = (1 - deviations.abs() / 0.14).clamp_min(0)
    correction = (deviations * weights).sum(-1) / weights.sum(-1)
    return (log_pitch + strength * correction).exp().clamp(config.f0_min, config.f0_max)


class PulseVocoder(nn.Module):
    def __init__(self, source):
        super().__init__()
        if not isinstance(source, SourceFilter):
            raise ValueError("Pulse shaping requires a native source-filter voice.")
        self.source = source
        self.pulse = PulseShape(source.config.channels)

    def forward(self, hidden, f0, lengths, noise=None, phase=None):
        s = self.source
        c = s.config
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            hidden = hidden.float()
            frames = hidden.shape[1]
            audible = length_mask(lengths * c.hop, frames * c.hop)
            if noise is None:
                noise = torch.randn(audible.shape, device=hidden.device)
            f0 = f0.float()
            if hasattr(self, "pitch_smoothing"):
                f0 = smooth_oscillator_pitch(f0, lengths, self.pitch_smoothing, c)
            pulses = self.pulse(hidden, f0, lengths, noise, phase, c)
            # Reuse the pinned native filter responses and sub-frame conventions.
            h = s.harmonic(hidden)
            sub = s._subframes(frames, lengths, s.harmonic_steps)
            here = sub // s.harmonic_steps
            following = torch.minimum((sub + 1) // s.harmonic_steps, lengths[:, None] - 1)
            split = c.cep_causal + c.cep_anti
            envelope = 0.5 * (s._take(h[..., :split], here) + s._take(h[..., :split], following))
            causal = envelope[..., :c.cep_causal] * s.causal_lifter
            anti = envelope[..., c.cep_causal:] * s.anti_lifter
            gain = h[..., split:].flatten(1).gather(1, sub)
            causal = torch.cat((causal[..., :1] + gain[..., None], causal[..., 1:]), -1)
            harmonic = s._shape(pulses * audible, cepstrum_response(causal, anti, c.synth_fft),
                                c.synth_fft, c.synth_hop, s.synth_window)
            n = s.noise(hidden)
            sub = s._subframes(frames, lengths, s.noise_steps)
            shape = s._take(n[..., :c.noise_cep], sub // s.noise_steps) * s.noise_lifter
            gain = n[..., c.noise_cep:].flatten(1).gather(1, sub)
            shape = torch.cat((shape[..., :1] + gain[..., None], shape[..., 1:]), -1)
            hiss = s._shape(noise * audible, cepstrum_response(shape, None, c.noise_fft),
                            c.noise_fft, c.noise_hop, s.noise_window)
            return (harmonic + hiss) * audible
