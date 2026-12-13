"""Supervise voiced pulse shape without requiring a shared oscillator phase."""

import torch
from tiny_voca.losses import masked_mean


def cycle_loss(wave, reference, hz, voiced, lengths, config, *, measure_motion=False):
    # Four cycles around a trusted frame, sampled at 96 points per cycle.
    # No padding, unvoiced frames or partial boundary windows contribute.
    offset = torch.arange(-192, 192, device=hz.device) / 96
    center = torch.arange(hz.shape[1], device=hz.device) * config.hop
    pos = center[None, :, None] + (config.sample_rate / hz.clamp_min(1))[..., None] * offset
    valid = (voiced > 0.5) & (pos[..., 0] >= 0) & (pos[..., -1] < lengths[:, None] * config.hop - 1)
    pos = pos.clamp(0, wave.shape[1] - 2)
    lo = pos.long().flatten(1)
    window = torch.hann_window(384, device=hz.device)

    def sample_cycles(x):
        cycles = torch.lerp(x.gather(1, lo), x.gather(1, lo + 1), pos.frac().flatten(1))
        return cycles.reshape_as(pos)

    def harmonics(cycles):
        return torch.fft.rfft(cycles * window)[..., 4:65:4]

    def motion(cycles):
        # Average shape change across three successive pairs, independent
        # of playback gain. Use the same reference pitch grid for both waves.
        blocks = cycles.unflatten(-1, (4, 96))
        blocks = blocks - blocks.mean(-1, keepdim=True)
        unit = torch.nn.functional.normalize(blocks, dim=-1, eps=1e-4)
        return unit.diff(dim=-2).norm(dim=-1).mean(-1)

    def curvature(spectrum, floor):
        unit = spectrum / (spectrum.abs().square() + floor.square()).sqrt()
        return unit[..., 2:] * unit[..., :-2] * unit[..., 1:-1].conj().square()

    ref, generated = sample_cycles(reference), sample_cycles(wave)
    target = harmonics(ref)
    peak = target.abs().amax(-1, keepdim=True)
    floor = 0.02 * peak + 1e-4
    weight = target.abs().unfold(-1, 3, 1).amin(-1) / (peak + 1e-4)
    delta = curvature(harmonics(generated), floor) - curvature(target, floor)
    phase = masked_mean(delta.abs().square(), valid[..., None] * weight.sqrt())
    if not measure_motion:
        return phase
    # Restrict motion supervision to complete, continuously voiced windows.
    bad = torch.nn.functional.pad((voiced <= 0.5).int().cumsum(1), (1, 0))
    start = (pos[..., 0] / config.hop).floor().long()
    end = (pos[..., -1] / config.hop).ceil().long().clamp_max(hz.shape[1] - 1)
    stable = bad.gather(1, end + 1) == bad.gather(1, start)
    audible = ref.square().mean(-1) > 1e-6
    motion_error = masked_mean((motion(generated) - motion(ref)).abs(), valid & stable & audible)
    return phase, motion_error
