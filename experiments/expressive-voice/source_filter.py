"""Synthesize samples from the acoustic model's pitch, spectral power and noise estimates."""
import numpy as np


def synthesize(pitch, spectrum, aperiodicity, rate):
    hop = rate // 100
    fft = 2 * (spectrum.shape[1] - 1)
    samples = len(pitch) * hop
    centers = np.arange(len(pitch)) * hop
    sample_pitch = np.interp(np.arange(samples), centers, pitch)
    cycles = np.cumsum(sample_pitch / rate)
    onsets = np.flatnonzero(np.diff(np.floor(cycles), prepend=0))
    # Normalize the pulse train to unit mean-square power before applying the envelope.
    pulses = np.zeros(samples)
    pulses[onsets] = np.sqrt(rate / sample_pitch[onsets])
    noise = np.random.default_rng(37).standard_normal(samples)
    window = np.hanning(fft + 1)[:-1]

    def frames(source):
        padded = np.pad(source, fft // 2)
        view = np.lib.stride_tricks.sliding_window_view(padded, fft)[centers]
        return np.fft.rfft(view * window, axis=1)

    noise_level = np.where(pitch[:, None] > 0, np.clip(aperiodicity, 0, 1), 1.)
    excitation = frames(pulses) * np.sqrt(1. - noise_level**2) + frames(noise) * noise_level
    shaped = np.fft.irfft(excitation * np.sqrt(np.maximum(spectrum, 0)), axis=1)
    output = np.zeros(samples + fft)
    weights = np.zeros_like(output)
    for center, frame in zip(centers, shaped):
        output[center:center + fft] += frame * window
        weights[center:center + fft] += window**2
    region = slice(fft // 2, fft // 2 + samples)
    return output[region] / np.maximum(weights[region], 1e-12)
