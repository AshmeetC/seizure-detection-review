"""Causal, location-invariant, background-contrast features from the cached 432.

Shared by the three arms (candidate.py = union; the tracked and derived arms are kept
as dev/arm_*.py.txt and run from a restored copy).
Design and rationale: NOTES.md section 2 (fixed before any result).

Everything is computed per recording on its windows sorted by start time. A window's
derived features depend only on that window and EARLIER windows of the same
recording, so later samples cannot change earlier scores.
"""
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

BLOCK = 15          # windows per background block (30 s at a 2 s step)
H_BLOCKS = 120      # background horizon in blocks (60 min)
MIN_BG = 10         # background blocks required before the contrast is defined (5 min)
SKIP_BLOCKS = 1     # blocks skipped between background and the window's own block
REFRESH = 2         # background re-estimated every REFRESH blocks (60 s); cost only
SCALE_FLOOR = 1e-3
CLIP = 30.0
PERSIST = (15,)     # causal persistence span in windows (32 s)
STATS = ("max", "median", "min", "std", "lr_absmax")
_MIRROR = {"FP1": "FP2", "F7": "F8", "T7": "T8", "P7": "P8", "O1": "O2",
           "F3": "F4", "C3": "C4", "P3": "P4"}
_MIRROR.update({v: k for k, v in list(_MIRROR.items())})


# --------------------------------------------------------------------------- #
# Layout
# --------------------------------------------------------------------------- #
def layout(feature_names):
    """(channels, feature types, left idx, right idx) from channel-major names."""
    chans, ftypes = [], []
    for nm in feature_names:
        ch, ft = nm.split("__", 1)
        if ch not in chans:
            chans.append(ch)
        if ft not in ftypes:
            ftypes.append(ft)
    expect = [f"{c}__{f}" for c in chans for f in ftypes]
    if list(feature_names) != expect:
        raise ValueError("feature names are not channel-major per-channel features")
    left, right = [], []
    for i, ch in enumerate(chans):
        a, b = ch.split("-")
        if a in _MIRROR and b in _MIRROR and a[-1] in "13579":   # left hemisphere chain
            m = f"{_MIRROR[a]}-{_MIRROR[b]}"
            if m in chans:
                left.append(i)
                right.append(chans.index(m))
    return chans, ftypes, np.array(left, int), np.array(right, int)


def derived_names(ftypes):
    blocks = ("abs", "con") + tuple(f"con_p{p}" for p in PERSIST)
    return [f"{blk}__{s}__{ft}" for blk in blocks for s in STATS for ft in ftypes]


# --------------------------------------------------------------------------- #
# Pieces
# --------------------------------------------------------------------------- #
def slog(x):
    x = np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    return (np.sign(x) * np.log1p(np.abs(x))).astype(np.float32)


def spatial(x3, left, right):
    """x3: (m, n_ch, n_ft) -> (m, 5 * n_ft): stats across channels per feature type.
    Rows are either fully finite or fully NaN (the contrast is NaN row-wise)."""
    m, n_ch, n_ft = x3.shape
    xt = np.ascontiguousarray(np.swapaxes(x3, 1, 2), dtype=np.float32)   # (m, n_ft, n_ch)
    s = np.sort(xt, axis=2)
    mid = n_ch // 2
    med = s[:, :, mid] if n_ch % 2 else 0.5 * (s[:, :, mid - 1] + s[:, :, mid])
    out = [s[:, :, -1], med, s[:, :, 0], xt.std(axis=2)]
    if left.size:
        out.append(np.abs(xt[:, :, left] - xt[:, :, right]).max(axis=2))
    else:
        out.append(np.zeros((m, n_ft), dtype=np.float32))
    return np.concatenate(out, axis=1)


def background(L):
    """Per-window (centre, scale) from earlier complete blocks only; NaN when fewer
    than MIN_BG background blocks exist. L: (m, d) time-ordered.

    centre = median of the background blocks' medians; scale = sqrt(w^2 + b^2) with
    w = median within-block IQR / 1.349 and b = 1.4826 * MAD of the block medians
    (both 50 %-breakdown estimators, so a seizure filling a minority of the
    background blocks cannot inflate the scale or drag the centre onto itself)."""
    m, d = L.shape
    centre = np.full((m, d), np.nan, dtype=np.float32)
    scale = np.full((m, d), np.nan, dtype=np.float32)
    nb = m // BLOCK
    if nb == 0:
        return centre, scale
    blk = L[: nb * BLOCK].reshape(nb, BLOCK, d)
    q25, q50, q75 = np.quantile(blk, [0.25, 0.5, 0.75], axis=1)
    medT = np.ascontiguousarray(q50.T)          # (d, nb): contiguous along blocks
    iqrT = np.ascontiguousarray((q75 - q25).T)
    n_pos = -(-m // BLOCK)                      # block positions incl. a partial last one
    for k0 in range(0, n_pos, REFRESH):
        hi = k0 - SKIP_BLOCKS                   # exclusive: blocks < k0-1, i.e. up to k0-2
        lo = max(0, hi - H_BLOCKS)
        if hi - lo < MIN_BG:
            continue
        mb = medT[:, lo:hi]
        c = np.median(mb, axis=1)
        b = 1.4826 * np.median(np.abs(mb - c[:, None]), axis=1)
        w = np.median(iqrT[:, lo:hi], axis=1) / 1.349
        a, e = k0 * BLOCK, min(m, (k0 + REFRESH) * BLOCK)   # used by blocks k0..k0+REFRESH-1
        centre[a:e] = c
        scale[a:e] = np.maximum(np.sqrt(w * w + b * b), SCALE_FLOOR)
    return centre, scale


def causal_mean(A, span):
    """Mean of the last ``span`` rows (inclusive) ignoring NaN; NaN if none valid."""
    m = A.shape[0]
    valid = np.isfinite(A)
    v = np.where(valid, A, 0.0)
    cs = np.vstack([np.zeros((1, A.shape[1])), np.cumsum(v, axis=0)])
    cn = np.vstack([np.zeros((1, A.shape[1])), np.cumsum(valid, axis=0)])
    i = np.arange(m)
    lo = np.maximum(0, i - span + 1)
    cnt = cn[i + 1] - cn[lo]
    out = (cs[i + 1] - cs[lo]) / np.maximum(cnt, 1.0)
    out[cnt == 0] = np.nan
    return out


def derive_recording(Xr, n_ch, n_ft, left, right):
    """Xr: (m, n_ch*n_ft) one recording, time-ordered -> (m, 3 * 5 * n_ft) float32."""
    L = slog(Xr)
    m = L.shape[0]
    centre, scale = background(L)
    con = np.clip((L - centre) / scale, -CLIP, CLIP)      # NaN where no background
    s_abs = spatial(L.reshape(m, n_ch, n_ft), left, right)
    s_con = spatial(con.reshape(m, n_ch, n_ft), left, right)
    parts = [s_abs, s_con] + [causal_mean(s_con, p) for p in PERSIST]
    return np.concatenate(parts, axis=1).astype(np.float32)


def _threads():
    try:
        return max(1, min(8, int(os.environ.get("OMP_NUM_THREADS", "4"))))
    except ValueError:
        return 4


def derive(X, groups, window_times, feature_names):
    """Derived features for a whole case, returned in X's row order. Recordings are
    independent, so they are processed in a thread pool (each writes its own rows;
    the result does not depend on the scheduling)."""
    chans, ftypes, left, right = layout(feature_names)
    n_ch, n_ft = len(chans), len(ftypes)
    out = np.empty((X.shape[0], (2 + len(PERSIST)) * len(STATS) * n_ft), dtype=np.float32)
    groups = np.asarray(groups)
    starts = np.asarray(window_times)[:, 0]
    jobs = []
    for rec in dict.fromkeys(groups.tolist()):
        idx = np.flatnonzero(groups == rec)
        jobs.append(idx[np.argsort(starts[idx], kind="stable")])

    def one(idx):
        out[idx] = derive_recording(np.asarray(X[idx]), n_ch, n_ft, left, right)

    with ThreadPoolExecutor(max_workers=_threads()) as ex:
        for f in [ex.submit(one, idx) for idx in jobs]:
            f.result()
    return out


# --------------------------------------------------------------------------- #
# Model (shared by the arms)
# --------------------------------------------------------------------------- #
MAX_TRAIN_BYTES = 5e9


def _config():
    import sdlib
    from sdlib.config import load_config
    return load_config(str(Path(sdlib.__file__).resolve().parents[1] / "config.yaml"))


def arm_matrix(arm, X, D):
    if arm == "tracked":
        return X
    if arm == "derived":
        return D
    if arm == "union":
        return np.concatenate([np.asarray(X, dtype=np.float32), D], axis=1)
    raise ValueError(arm)


def n_columns(arm, n_tracked, n_derived):
    return {"tracked": n_tracked, "derived": n_derived, "union": n_tracked + n_derived}[arm]


def fit_arm(arm, train, ctx):
    from sklearn.utils.class_weight import compute_sample_weight
    from sdlib.model import build_model

    cfg = _config()
    names = ctx.feature_names
    _, ftypes, _, _ = layout(names)
    n_der = len(derived_names(ftypes))
    d = n_columns(arm, len(names), n_der)
    train = sorted(train, key=lambda c: c.name)

    # deterministic memory cap (F2): drop negatives if the float64 pool is too big
    n_all = sum(c.index.size for c in train)
    keep_frac = min(1.0, MAX_TRAIN_BYTES / (8.0 * d * max(n_all, 1)))
    rng = np.random.default_rng(int(ctx.seed) + 9173)
    picks = []
    for c in train:
        sel = np.arange(c.index.size)
        if keep_frac < 1.0:
            neg = np.flatnonzero(c.y == 0)
            drop = rng.choice(neg, size=int(round((1 - keep_frac) * neg.size)), replace=False)
            sel = np.setdiff1d(sel, drop)
        picks.append(sel)
    n = sum(p.size for p in picks)
    if keep_frac < 1.0:
        ctx.log(f"memory cap: keeping {n} of {n_all} training rows")

    Xp = np.empty((n, d), dtype=np.float64)
    y = np.empty(n, dtype=np.int8)
    pos = 0
    for c, sel in zip(train, picks):
        full = ctx.features(c.name)
        if arm == "tracked":
            rows = np.asarray(full[c.index[sel]])
        else:
            groups, wt = ctx.window_grid(c.name)
            D = derive(full, groups, wt, names)
            rows = arm_matrix(arm, full[c.index[sel]], D[c.index[sel]])
            del D
        Xp[pos:pos + sel.size] = rows
        y[pos:pos + sel.size] = c.y[sel]
        pos += sel.size
        del full, rows
        c.release()
    clf, needs_sw = build_model(cfg)
    if "early_stopping" in clf.get_params(deep=False):
        clf.set_params(early_stopping=False)
    sw = compute_sample_weight(class_weight="balanced", y=y) if needs_sw else None
    clf.fit(Xp, y, sample_weight=sw)
    return clf


def predict_arm(arm, model, test, ctx):
    X = np.asarray(test.X)
    D = None if arm == "tracked" else derive(X, test.groups, test.window_times, ctx.feature_names)
    M = arm_matrix(arm, X, D)
    pos = list(model.classes_).index(1)
    out = np.empty(M.shape[0], dtype=np.float64)
    for a in range(0, M.shape[0], 50_000):
        out[a:a + 50_000] = model.predict_proba(np.asarray(M[a:a + 50_000], dtype=np.float64))[:, pos]
    return out
