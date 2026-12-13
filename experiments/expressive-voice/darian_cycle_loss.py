"""Supervise voiced pulse shape without requiring a shared oscillator phase."""

import torch
from tiny_voca.losses import masked_mean


def cycle_loss(wave, reference, hz, voiced, lengths, config):
    # Four cycles around a trusted frame, sampled at 96 points per cycle.
    # No padding, unvoiced frames or partial boundary windows contribute.
    offset = torch.arange(-192, 192, device=hz.device) / 96
    center = torch.arange(hz.shape[1], device=hz.device) * config.hop
    pos = center[None, :, None] + (config.sample_rate / hz.clamp_min(1))[..., None] * offset
    valid = (voiced > 0.5) & (pos[..., 0] >= 0) & (pos[..., -1] < lengths[:, None] * config.hop - 1)
    pos = pos.clamp(0, wave.shape[1] - 2)
    lo = pos.long().flatten(1)
    window = torch.hann_window(384, device=hz.device)

    def harmonics(x):
        cycles = torch.lerp(x.gather(1, lo), x.gather(1, lo + 1), pos.frac().flatten(1))
        return torch.fft.rfft(cycles.reshape_as(pos) * window)[..., 4:65:4]

    def curvature(spectrum, floor):
        unit = spectrum / (spectrum.abs().square() + floor.square()).sqrt()
        return unit[..., 2:] * unit[..., :-2] * unit[..., 1:-1].conj().square()

    target = harmonics(reference)
    peak = target.abs().amax(-1, keepdim=True)
    floor = 0.02 * peak + 1e-4
    weight = target.abs().unfold(-1, 3, 1).amin(-1) / (peak + 1e-4)
    delta = curvature(harmonics(wave), floor) - curvature(target, floor)
    return masked_mean(delta.abs().square(), valid[..., None] * weight.sqrt())
