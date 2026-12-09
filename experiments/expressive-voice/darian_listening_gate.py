"""Offline, reference-based vowel checks. A recording is required for scoring only."""

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import get_window
from scipy.spatial.distance import cdist

HOP = 240
RATE = 24000
FFT = 1024


def frames(x, width):
    return np.lib.stride_tricks.sliding_window_view(
        np.pad(x, (width // 2, width // 2)), width
    )[::HOP]


def describe(wave):
    """Separate vowel coloration, harmonic texture, pulse shape and their motion."""
    x = np.asarray(wave, dtype="float64")
    x = x / max(np.sqrt(np.mean(x * x)), 1e-8)
    win = frames(x, FFT) * get_window("hann", FFT)
    fft = np.fft.rfft(win)
    power = np.abs(fft) ** 2
    hz = np.fft.rfftfreq(FFT, 1 / RATE)
    centers = 700 * np.expm1(np.linspace(0, np.log1p(9000 / 700), 34))
    bands = np.maximum(
        0,
        np.minimum(
            (hz[:, None] - centers[:-2]) / (centers[1:-1] - centers[:-2]),
            (centers[2:] - hz[:, None]) / (centers[2:] - centers[1:-1]),
        ),
    )
    bands /= bands.sum(0)
    logpower = np.log(np.maximum(power, 1e-6))
    envelope = np.log(np.maximum(power @ bands, 1e-6))
    flat = logpower @ bands - envelope
    shape = envelope - envelope.mean(1, keepdims=True)
    # Find the first strong autocorrelation peak, preventing octave/subharmonic
    # choices from dominating pulse-shape comparisons on different readings.
    y = frames(x, 1024).copy()
    y -= y.mean(1, keepdims=True)
    ac = np.fft.irfft(abs(np.fft.rfft(y, 2048)) ** 2)
    energy = np.pad(np.cumsum(y * y, axis=1), ((0, 0), (1, 0)))
    lags = np.arange(48, 401)
    norm = np.sqrt(
        np.maximum(energy[:, 1024 - lags] * (energy[:, -1:] - energy[:, lags]), 1e-9)
    )
    corr = ac[:, lags] / norm
    peaks = (corr[:, 1:-1] > corr[:, :-2]) & (corr[:, 1:-1] >= corr[:, 2:])
    best = corr[:, 1:-1].max(1, keepdims=True)
    match = peaks & (corr[:, 1:-1] >= best * 0.90)
    lag = np.where(match.any(1), match.argmax(1) + 1, corr.argmax(1))
    period = median_filter(lags[lag], size=3)
    pitch = RATE / period
    # Harmonic phase curvature is invariant to the location of a pulse in a
    # period. Never compare the absolute complex phase of separate readings.
    phase_pos = np.arange(-192, 192) / 96
    positions = np.arange(len(period))[:, None] * HOP + period[:, None] * phase_pos
    cycles = np.interp(positions.ravel(), np.arange(len(x)), x).reshape(positions.shape)
    spec = np.fft.rfft(cycles * np.hanning(384))[:, np.arange(1, 17) * 4]
    amplitude = abs(spec)
    unit = spec / np.maximum(amplitude, 1e-7)
    curvature = unit[:, 2:] * unit[:, :-2] * unit[:, 1:-1].conj() ** 2
    reliability = np.sqrt(
        amplitude[:, 1:-1] / np.maximum(amplitude.max(1, keepdims=True), 1e-6)
    )
    glottal = curvature * reliability
    # Summarize several neighboring periods. This distinguishes locally regular
    # cycles from shimmer or aspiration even when their average spectra agree.
    blocks = cycles.reshape(-1, 4, 96)
    blocks -= blocks.mean(2, keepdims=True)
    blocks /= np.maximum(np.linalg.norm(blocks, axis=2, keepdims=True), 1e-6)
    motion = np.linalg.norm(np.diff(blocks, axis=1), axis=2).mean(1)
    return dict(
        shape=shape,
        flat=flat,
        phase=np.c_[glottal.real, glottal.imag],
        texture=np.c_[corr.max(1), motion],
        pitch=pitch,
    )


def alignment_cost(ref, pred):
    """Monotone alignment of broad vowel color, independent of glottal features."""
    a, b = ref["shape"], pred["shape"]

    def unit(x):
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)

    m, n = len(a), len(b)
    cost = cdist(unit(a), unit(b), "sqeuclidean") + 0.3 * abs(
        np.linspace(0, 1, m)[:, None] - np.linspace(0, 1, n)
    )
    return cost


def match(ref, pred, aligned):
    m, n = len(ref["shape"]), len(pred["shape"])
    if aligned and m == n:
        return np.arange(m)
    cost = alignment_cost(ref, pred)
    scores = np.full((m + 1, n + 1), np.inf)
    scores[0, 0] = 0
    direction = np.zeros((m, n), np.uint8)
    # Each row is a prefix minimum once horizontal insertions are unrolled.
    # Keep the traceback: advancing by one reference frame alone has a penalty.
    for i in range(m):
        mid = i * (n - 1) / max(m - 1, 1)
        lo = max(0, int(mid) - max(30, n // 6))
        hi = min(n, int(mid) + max(30, n // 6) + 2)
        local = cost[i, lo:hi]
        diagonal = scores[i, lo:hi]
        vertical = scores[i, lo + 1 : hi + 1] + 0.09
        initial = local + np.minimum(diagonal, vertical)
        walk = np.cumsum(local + 0.09)
        current = walk + np.minimum.accumulate(initial - walk)
        scores[i + 1, lo + 1 : hi + 1] = current
        direction[i, lo:hi] = np.where(
            initial <= current + 1e-9, vertical < diagonal, 2
        )
    if not np.isfinite(scores[m, n]):
        raise ValueError("No valid duration alignment")
    hits = [[] for _ in range(m)]
    i, j = m - 1, n - 1
    while i >= 0 and j >= 0:
        hits[i].append(j)
        k = direction[i, j]
        if k != 2:
            i -= 1
        if k != 1:
            j -= 1
    return np.array([int(np.median(h)) for h in hits])


def distances(ref, pred, active, aligned):
    ix = match(ref, pred, aligned)
    if not len(active):
        raise ValueError("No vowel interiors")
    return np.array(
        [
            np.abs(ref[k][active] - pred[k][ix[active]]).mean()
            for k in ("shape", "flat", "phase", "texture")
        ]
    )


def vowel_frames(row, n):
    from tiny_voca.data import VOWEL_IDS

    ends = np.cumsum(row["durations"]) * 256
    valid = np.zeros(n, dtype=bool)
    t = np.arange(n) * HOP
    for token, start, end in zip(row["tokens"], np.r_[0, ends[:-1]], ends):
        if token in VOWEL_IDS and end - start >= 720:
            margin = min(480, (end - start) // 3)
            valid |= (t >= start + margin) & (t < end - margin)
    return np.flatnonzero(valid)
