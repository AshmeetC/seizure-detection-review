"""Per-window feature extraction (NumPy only).

For each window we compute, per channel, a fixed-order vector of time-domain and
frequency-domain features, then flatten across channels (channel-major) so the
column order is deterministic and matches ``feature_names``.

Time-domain (11): mean, std, skewness, kurtosis, peak-to-peak, RMS, line length,
zero-crossings, Hjorth activity, Hjorth mobility, Hjorth complexity.

Frequency-domain: absolute band power and relative band power for each
configured band (delta/theta/alpha/beta/gamma), plus total power, spectral
entropy, and the 95% spectral edge frequency.

Band power uses a pure-NumPy Welch periodogram (Hann window, 50% overlap),
which closely matches ``scipy.signal.welch`` for these purposes.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np


def _trapz(y: np.ndarray, x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Trapezoidal integration of ``y`` over coordinate ``x`` along ``axis``.

    Implemented directly in NumPy for version robustness: ``np.trapz`` was
    renamed to ``np.trapezoid`` and removed as an attribute in NumPy 2.x, so we
    avoid depending on either name.
    """
    y = np.moveaxis(np.asarray(y, dtype=np.float64), axis, -1)
    x = np.asarray(x, dtype=np.float64)
    if y.shape[-1] < 2:
        return np.zeros(y.shape[:-1], dtype=np.float64)
    dx = np.diff(x)
    return np.sum((y[..., 1:] + y[..., :-1]) * 0.5 * dx, axis=-1)


# Fixed time-domain feature order (must match assembly in extract_features).
_TIME_FEATURES = [
    "mean", "std", "skew", "kurtosis", "ptp", "rms",
    "line_length", "zero_cross",
    "hjorth_activity", "hjorth_mobility", "hjorth_complexity",
]
_EXTRA_FREQ_FEATURES = ["total_power", "spec_entropy", "spec_edge_95"]


def _channel_pairs(channels: Sequence[str]) -> List[Tuple[int, int]]:
    """Fixed, deterministic list of (i, j) channel index pairs with i < j.

    This ordering is the single source of truth shared by ``feature_names`` and
    ``extract_features`` for the inter-channel block, so names and values always
    line up.
    """
    n = len(channels)
    return [(i, j) for i in range(n) for j in range(i + 1, n)]


def feature_names(channels: Sequence[str], bands: Dict[str, Sequence[float]],
                  inter_channel: bool = False) -> List[str]:
    """Deterministic feature names, channel-major, matching ``extract_features``.

    When ``inter_channel`` is True, pairwise cross-channel correlation features
    are appended after the per-channel block, in the fixed ``_channel_pairs``
    ordering (all i<j pairs in channel order).
    """
    band_names = list(bands.keys())
    per_channel = list(_TIME_FEATURES)
    per_channel += [f"{b}_abs" for b in band_names]
    per_channel += [f"{b}_rel" for b in band_names]
    per_channel += list(_EXTRA_FREQ_FEATURES)
    names: List[str] = []
    for ch in channels:
        for feat in per_channel:
            names.append(f"{ch}__{feat}")
    if inter_channel:
        for i, j in _channel_pairs(channels):
            names.append(f"corr__{channels[i]}__{channels[j]}")
    return names


def n_features_per_channel(bands: Dict[str, Sequence[float]]) -> int:
    return len(_TIME_FEATURES) + 2 * len(bands) + len(_EXTRA_FREQ_FEATURES)


def n_inter_channel_features(channels: Sequence[str]) -> int:
    """Number of pairwise correlation features for ``channels`` (n*(n-1)/2)."""
    n = len(channels)
    return n * (n - 1) // 2


def _skew(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    z = (x - mean[:, None]) / std[:, None]
    return np.mean(z ** 3, axis=1)


def _kurtosis(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    z = (x - mean[:, None]) / std[:, None]
    return np.mean(z ** 4, axis=1) - 3.0  # excess kurtosis (Fisher)


def _hjorth(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    dx = np.diff(x, axis=1)
    ddx = np.diff(dx, axis=1)
    var0 = np.var(x, axis=1) + 1e-12
    var1 = np.var(dx, axis=1) + 1e-12
    var2 = np.var(ddx, axis=1) + 1e-12
    activity = var0
    mobility = np.sqrt(var1 / var0)
    mobility_dx = np.sqrt(var2 / var1)
    complexity = mobility_dx / (mobility + 1e-12)
    return activity, mobility, complexity


def welch_psd(x: np.ndarray, fs: float, nperseg: int) -> Tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy Welch PSD. x: (n_ch, n_samp). Returns (freqs, psd (n_ch, n_freq))."""
    n_samp = x.shape[1]
    nperseg = int(min(nperseg, n_samp))
    if nperseg < 2:
        nperseg = n_samp
    noverlap = nperseg // 2
    step = max(1, nperseg - noverlap)
    win = np.hanning(nperseg)
    scale = 1.0 / (fs * np.sum(win ** 2))  # power spectral density scaling

    starts = list(range(0, n_samp - nperseg + 1, step))
    if not starts:
        starts = [0]
    acc = None
    for s in starts:
        seg = x[:, s:s + nperseg] * win
        spec = np.fft.rfft(seg, axis=1)
        psd = (np.abs(spec) ** 2) * scale
        if psd.shape[1] > 2:
            psd[:, 1:-1] *= 2.0  # one-sided (account for negative frequencies)
        acc = psd if acc is None else acc + psd
    psd_mean = acc / len(starts)
    freqs = np.fft.rfftfreq(nperseg, d=1.0 / fs)
    return freqs, psd_mean


def _inter_channel_corr(x: np.ndarray, pairs: List[Tuple[int, int]]) -> np.ndarray:
    """Pairwise Pearson correlation across channels for the given i<j pairs.

    Pure NumPy. Constant (zero-variance) channels yield correlation 0 for their
    pairs (rather than NaN), so the feature stays finite and the downstream
    ``nan_to_num`` in dataset.py is never relied upon for this block.
    """
    if not pairs:
        return np.empty(0, dtype=np.float64)
    # Row-standardize once; corr(i, j) = mean(z_i * z_j) over samples.
    mean = x.mean(axis=1, keepdims=True)
    std = x.std(axis=1, keepdims=True)
    z = (x - mean) / std  # constant rows -> inf/nan, masked out below
    good = (std[:, 0] > 1e-12)
    corr = np.empty(len(pairs), dtype=np.float64)
    for k, (i, j) in enumerate(pairs):
        if good[i] and good[j]:
            corr[k] = float(np.mean(z[i] * z[j]))
        else:
            corr[k] = 0.0
    # Numerical clamp to a valid correlation range.
    np.clip(corr, -1.0, 1.0, out=corr)
    return corr


def extract_features(window: np.ndarray, sfreq: float,
                     bands: Dict[str, Sequence[float]],
                     inter_channel: bool = False) -> np.ndarray:
    """Return a 1-D feature vector (channel-major) for one window.

    Parameters
    ----------
    window : (n_ch, n_samp) float array
    sfreq  : sampling frequency (Hz)
    bands  : ordered mapping band_name -> (low_hz, high_hz)
    inter_channel : if True, append pairwise cross-channel correlation features
        (all i<j channel pairs, fixed order matching ``feature_names``).
    """
    x = window.astype(np.float64, copy=False)

    mean = x.mean(axis=1)
    std = x.std(axis=1) + 1e-12
    skew = _skew(x, mean, std)
    kurt = _kurtosis(x, mean, std)
    ptp = x.max(axis=1) - x.min(axis=1)
    rms = np.sqrt(np.mean(x ** 2, axis=1))
    line_length = np.sum(np.abs(np.diff(x, axis=1)), axis=1)
    zero_cross = np.sum(np.diff(np.sign(x), axis=1) != 0, axis=1).astype(np.float64)
    activity, mobility, complexity = _hjorth(x)

    # Welch PSD; segment length ~2 s (capped at window length) for frequency resolution.
    nperseg = int(min(x.shape[1], round(sfreq * 2)))
    freqs, psd = welch_psd(x, sfreq, nperseg)
    df_total = _trapz(psd, freqs, axis=1) + 1e-12

    band_abs = []
    band_rel = []
    for _, (lo, hi) in bands.items():
        sel = (freqs >= lo) & (freqs < hi)
        if not np.any(sel):
            bp = np.zeros(psd.shape[0])
        else:
            bp = _trapz(psd[:, sel], freqs[sel], axis=1)
        band_abs.append(bp)
        band_rel.append(bp / df_total)

    # Spectral entropy (normalized PSD as a distribution).
    psd_norm = psd / (psd.sum(axis=1, keepdims=True) + 1e-12)
    spec_entropy = -np.sum(psd_norm * np.log(psd_norm + 1e-12), axis=1)

    # 95% spectral edge frequency.
    cumpow = np.cumsum(psd, axis=1) / (psd.sum(axis=1, keepdims=True) + 1e-12)
    edge_idx = np.argmax(cumpow >= 0.95, axis=1)
    spec_edge = freqs[edge_idx]

    # Assemble per channel in the exact order declared by feature_names().
    cols = [mean, std, skew, kurt, ptp, rms, line_length, zero_cross,
            activity, mobility, complexity]
    cols += band_abs
    cols += band_rel
    cols += [df_total, spec_entropy, spec_edge]

    mat = np.vstack(cols).T  # (n_ch, n_feat_per_ch)
    per_channel = mat.reshape(-1)

    if inter_channel:
        pairs = _channel_pairs(range(x.shape[0]))
        corr = _inter_channel_corr(x, pairs)
        out = np.concatenate([per_channel, corr])
    else:
        out = per_channel
    return out.astype(np.float32)
