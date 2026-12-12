"""Causal, per-recording building blocks for the second-stage candidate.

Everything here works one recording at a time, in time order, and uses only the
current window and earlier windows of the same recording, so a score never depends
on later samples or on another recording.
"""
import numpy as np


def recordings(groups, window_times):
    """Row numbers of each recording, time-ordered (in order of first appearance)."""
    groups = np.asarray(groups).astype(str)
    _, first, code = np.unique(groups, return_index=True, return_inverse=True)
    rank = np.argsort(np.argsort(first))[code]          # recording order = first appearance
    order = np.lexsort((np.asarray(window_times)[:, 0], rank))
    cut = np.flatnonzero(np.diff(rank[order])) + 1
    return np.split(order, cut)


def causal_z(X, groups, window_times, mu, sd, n0):
    """Per-recording expanding z-score of features, shrunk toward the training pool.

    The first windows of a recording are scaled with the training pool's statistics
    (``n0`` pseudo-windows); the recording's own running mean and variance take over
    as it goes. Window t uses windows 0..t of its recording only.
    """
    out = np.empty(X.shape, dtype=np.float32)
    for rows in recordings(groups, window_times):
        G = (X[rows].astype(np.float64) - mu) / sd
        G = np.nan_to_num(G, nan=0.0, posinf=0.0, neginf=0.0)
        n = (n0 + np.arange(1, rows.size + 1, dtype=np.float64))[:, None]
        m = np.cumsum(G, axis=0) / n
        v = (n0 + np.cumsum(G * G, axis=0)) / n - m * m
        out[rows] = (G - m) / np.sqrt(np.maximum(v, 1e-6))
    return out


def _tmean(x, w):
    """Trailing mean over the last ``w`` values (fewer at the recording start)."""
    c = np.concatenate(([0.0], np.cumsum(x)))
    i = np.arange(1, x.size + 1)
    lo = np.maximum(i - w, 0)
    return (c[i] - c[lo]) / (i - lo)


def _text(x, w, fn, pad):
    p = np.concatenate((np.full(w - 1, pad), x))
    return fn(np.lib.stride_tricks.sliding_window_view(p, w), axis=1)


TEMPORAL = ["u", "m3", "m8", "m15", "m30", "m60", "max8", "max30", "min8", "sd15",
            "slope8", "frac15", "frac60", "hist"]
BASELINE = ["bmean", "bstd", "u_minus_b", "z15", "lagbg", "m15_minus_lag", "efrac"]


def _one(u, prior):
    """Stage-2 inputs of one recording from its first-stage logit stream ``u``."""
    mu, sdv, pfrac = prior
    i = np.arange(1, u.size + 1, dtype=np.float64)
    hi = (u >= 0.0).astype(np.float64)
    m8, m15 = _tmean(u, 8), _tmean(u, 15)
    m24 = _tmean(u, 24)
    n8, n24 = np.minimum(i, 8), np.minimum(i, 24)
    prev = np.where(n24 > n8, (m24 * n24 - m8 * n8) / np.maximum(n24 - n8, 1), m8)
    sd15 = np.sqrt(np.maximum(_tmean(u * u, 15) - m15 * m15, 0.0))
    temporal = [u, _tmean(u, 3), m8, m15, _tmean(u, 30), _tmean(u, 60),
                _text(u, 8, np.max, -np.inf), _text(u, 30, np.max, -np.inf),
                _text(u, 8, np.min, np.inf), sd15, m8 - prev,
                _tmean(hi, 15), _tmean(hi, 60), np.minimum(i, 60) / 60.0]
    # recording-relative context: where does the stream sit against this recording's past?
    n0 = 150.0                                           # 5 min of prior pseudo-windows
    bmean = (n0 * mu + np.cumsum(u)) / (n0 + i)
    bvar = (n0 * (sdv ** 2 + mu ** 2) + np.cumsum(u * u)) / (n0 + i) - bmean ** 2
    bstd = np.sqrt(np.maximum(bvar, 1e-3))
    c = np.concatenate(([0.0], np.cumsum(u)))
    lo, up = np.maximum(i - 450, 0).astype(int), np.maximum(i - 150, 0).astype(int)
    lag = (30.0 * mu + c[up] - c[lo]) / (30.0 + up - lo)  # mean 15..5 min ago
    efrac = (n0 * pfrac + np.cumsum(hi)) / (n0 + i)
    baseline = [bmean, bstd, u - bmean, (m15 - bmean) / bstd, lag, m15 - lag, efrac]
    return np.column_stack(temporal), np.column_stack(baseline)


def logit(s):
    s = np.clip(np.asarray(s, dtype=np.float64), 1e-6, 1 - 1e-6)
    return np.log(s) - np.log1p(-s)


def stage2_inputs(scores, groups, window_times, prior, context=None):
    """(temporal, baseline, context) blocks, rows in the case's grid order.

    ``context`` (optional, n x k) is a label-free per-window summary of the EEG; its
    trailing 15-window mean is appended per recording.
    """
    u = logit(scores)
    n = u.size
    T = np.empty((n, len(TEMPORAL)), dtype=np.float32)
    B = np.empty((n, len(BASELINE)), dtype=np.float32)
    C = None if context is None else np.empty((n, 2 * context.shape[1]), dtype=np.float32)
    for rows in recordings(groups, window_times):
        T[rows], B[rows] = _one(u[rows], prior)
        if C is not None:
            ctx = context[rows].astype(np.float64)
            C[rows] = np.column_stack([ctx] + [_tmean(ctx[:, j], 15) for j in range(ctx.shape[1])])
    return T, B, C
