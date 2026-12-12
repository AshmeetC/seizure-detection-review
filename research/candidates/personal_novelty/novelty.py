"""Causal per-recording novelty: how far each window sits from the same recording's
own recent past (constants fixed in NOTES.md before any result).

Window i of a recording is compared with a baseline drawn from windows
[i - G - H, i - G) of that recording only (every K-th window, counted from the
recording's first window), so its value depends on window i and earlier windows
alone.
"""
import numpy as np

H = 900          # history: 30 min of 2-s steps
G = 30           # guard: 1 min, keeps an ongoing seizure's first minute out of its own baseline
K = 5            # baseline sampled every 5th window (10 s), anchored at the recording start
NMIN = 30        # at least 30 baseline samples (5 min of history), else undefined
CLIP_BASE = 5.0  # robust pass: baseline values clipped to pass-1 mean +- 5 sd
Z2_CAP = 25.0
ZCLIP = 10.0
SD_FLOOR = 0.05  # x pool sd of the transformed feature
N_COLS = 49


def _clean(X):
    return np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)


def transform_params(raw_rows):
    """Scale and sd floor from training rows (no labels)."""
    raw_rows = _clean(raw_rows)
    scale = np.maximum(np.median(np.abs(raw_rows), axis=0), 1e-6)
    pool_sd = np.arcsinh(raw_rows / scale).std(axis=0)
    return {"scale": scale, "floor": np.maximum(SD_FLOOR * pool_sd, 1e-6)}


def type_index(feature_names):
    """Columns of each feature type (name format 'CHANNEL__type'), types sorted."""
    types = [f.split("__", 1)[1] for f in feature_names]
    return [np.array([j for j, t in enumerate(types) if t == u]) for u in sorted(set(types))]


def _stats_at(TB, bpos, pos):
    """Mean and sd of baseline samples TB (at positions bpos) in [pos-G-H, pos-G)."""
    cs = np.zeros((TB.shape[0] + 1, TB.shape[1]))
    np.cumsum(TB, axis=0, out=cs[1:])
    cs2 = np.zeros_like(cs)
    np.cumsum(TB * TB, axis=0, out=cs2[1:])
    hi = np.searchsorted(bpos, pos - G, side="left")
    lo = np.searchsorted(bpos, pos - G - H, side="left")
    cnt = hi - lo
    safe = np.maximum(cnt, 1).astype(np.float64)[:, None]
    m = (cs[hi] - cs[lo]) / safe
    v = (cs2[hi] - cs2[lo]) / safe - m * m
    return m, np.sqrt(np.maximum(v, 0.0)), cnt >= NMIN


def _recording(Xr, tgt, params, tix):
    """Novelty columns at positions tgt (sorted) of one recording, rows in time order."""
    n = Xr.shape[0]
    bpos = np.arange(0, n, K)
    need = np.union1d(bpos, tgt)
    T = np.arcsinh(_clean(Xr[need]) / params["scale"])
    TB = T[np.searchsorted(need, bpos)]
    TT = T[np.searchsorted(need, tgt)]
    floor = params["floor"]
    m1, s1, v1 = _stats_at(TB, bpos, bpos)
    s1 = np.maximum(s1, floor)
    TB = np.where(v1[:, None], np.clip(TB, m1 - CLIP_BASE * s1, m1 + CLIP_BASE * s1), TB)
    m2, s2, valid = _stats_at(TB, bpos, tgt)
    out = np.full((tgt.size, N_COLS), np.nan, dtype=np.float32)
    if valid.any():
        z = np.clip((TT[valid] - m2[valid]) / np.maximum(s2[valid], floor), -ZCLIP, ZCLIP)
        cols = [np.minimum(z * z, Z2_CAP).mean(axis=1)]
        cols += [z[:, ix].mean(axis=1) for ix in tix]
        cols += [z[:, ix].max(axis=1) for ix in tix]
        out[valid] = np.stack(cols, axis=1).astype(np.float32)
    return out


def novelty(X, groups, window_times, params, tix, rows=None):
    """Novelty columns (len(rows) x 49, or n_windows x 49 when rows is None) for a case;
    NaN during each recording's warm-up. ``rows`` are row numbers on the case's grid."""
    groups = np.asarray(groups).astype(str)
    n = X.shape[0]
    want = np.arange(n) if rows is None else np.asarray(rows)
    slot = np.full(n, -1, dtype=np.int64)
    slot[want] = np.arange(want.size)
    out = np.full((want.size, N_COLS), np.nan, dtype=np.float32)
    for rec in dict.fromkeys(groups.tolist()):
        rr = np.where(groups == rec)[0]
        rr = rr[np.argsort(window_times[rr, 0], kind="stable")]
        tgt = np.where(slot[rr] >= 0)[0]
        if tgt.size:
            out[slot[rr[tgt]]] = _recording(X[rr], tgt, params, tix)
    return out
