"""Alternating waveform/STFT projections of fixed decoder magnitudes.

This is a standard iterative phase-reconstruction diagnostic, not a new
architecture or naturalness guarantee. Only predicted magnitude and an initial
phase are supplied. There is no waveform target or learned parameter; initial
phase provenance belongs to the caller.
"""
import torch


@torch.inference_mode()
def refine_phase(model, log_magnitude, initial_phase, iterations=128):
    if log_magnitude.shape != initial_phase.shape or log_magnitude.ndim != 3:
        raise ValueError('Require matching log magnitude and phase [batch,bins,frames]')
    if log_magnitude.shape[1] != model.fft//2+1 or log_magnitude.shape[2] < 3:
        raise ValueError('Invalid Fourier grid')
    if not isinstance(iterations, int) or not 0 <= iterations <= 512:
        raise ValueError('Iterations must be an integer from 0 to 512')
    if not torch.isfinite(log_magnitude).all() or not torch.isfinite(initial_phase).all():
        raise ValueError('Non-finite input spectrum')
    magnitude = log_magnitude.detach().cpu().float()
    phase = initial_phase.detach().cpu().float().clone()
    target = magnitude.exp()
    window = model.window.detach().cpu()
    errors = []
    for step in range(iterations+1):
        wave = model.render(magnitude, phase)
        reconstructed = torch.stft(wave, model.fft, model.hop, window=window,
                                   center=True, pad_mode='constant', return_complex=True)
        errors.append(float((reconstructed.abs()-target).norm()/target.norm().clamp_min(1e-12)))
        if step < iterations:
            phase = reconstructed.angle()
    if not torch.isfinite(wave).all():
        raise ValueError('Invalid refined waveform')
    return wave, phase, errors
