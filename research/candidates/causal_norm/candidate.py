"""causal_norm: the reference pipeline with CAUSAL per-recording standardisation.

Identical to reference_tracked (same cached features, HistGradientBoosting with
config.yaml's model block, balanced weights, early stopping off, training cases
pooled in sorted order) except for how features are standardised. The reference
z-scores every case with its whole-record mean/std (transductive: it uses the
future). Here window i of a recording is standardised with an exponentially
weighted mean/variance of that recording's windows 1..i (half-life HALF_LIFE
windows), pooled with a population prior of initial weight N0 windows that decays
with the same factor; training cases get exactly the same rule as the held-out case.

Prior: from training cases only (no labels) - the average over training
recordings of each recording's feature mean and variance. Window 1 of a
recording is therefore a population z-score. Scale floor: FLOOR x prior sd.
Statistics never cross a recording boundary. See NOTES.md for the variants tried
(this is scheme W there).
"""
import time
from pathlib import Path

import numpy as np

SPEC = {"name": "causal_norm", "causal": True, "adaptation": "causal",
        "needs": ["features"]}

N0 = 150.0          # prior weight, windows (5 min at a 2 s step)
HALF_LIFE = 450.0   # windows (15 min)
FLOOR = 0.1         # scale >= FLOOR * prior sd
_EPS = 1e-8
_CHUNK = 2048


def _config():
    import sdlib
    from sdlib.config import load_config
    return load_config(str(Path(sdlib.__file__).resolve().parents[1] / "config.yaml"))


def _blocks(groups, wt):
    """Row indices of each recording, in time order; recordings in name order."""
    groups = np.asarray(groups).astype(str)
    out = []
    for rec in sorted(set(groups.tolist())):
        idx = np.flatnonzero(groups == rec)
        out.append(idx[np.argsort(wt[idx, 0], kind="stable")])
    return out


def _ew_sums(Xb, pos, ref):
    """Exponentially weighted sums over block rows 0..p of 1, (x - ref), (x - ref)^2
    for every p in pos (sorted), plus the block's plain totals. Only rows at or
    before p enter row p."""
    F, m = Xb.shape[1], Xb.shape[0]
    d = 0.5 ** (1.0 / HALF_LIFE)
    A0, A1, A2 = np.empty(pos.size), np.empty((pos.size, F)), np.empty((pos.size, F))
    s0, s1, s2 = 0.0, np.zeros(F), np.zeros(F)
    t1, t2 = np.zeros(F), np.zeros(F)
    for a in range(0, m, _CHUNK):
        x = Xb[a:a + _CHUNK].astype(np.float64) - ref
        k = x.shape[0]
        # sum_j d^(i-j) x_j = d^(i-a) * cumsum(d^-(j-a) x_j), plus the carried sum
        p = d ** np.arange(k, dtype=np.float64)
        inv = (1.0 / p)[:, None]
        c0 = d * p * s0 + p * np.cumsum(1.0 / p)
        c1 = (d * p)[:, None] * s1 + p[:, None] * np.cumsum(x * inv, axis=0)
        x2 = x * x
        c2 = (d * p)[:, None] * s2 + p[:, None] * np.cumsum(x2 * inv, axis=0)
        t1 += x.sum(axis=0)
        t2 += x2.sum(axis=0)
        sel = (pos >= a) & (pos < a + k)
        j = pos[sel] - a
        A0[sel], A1[sel], A2[sel] = c0[j], c1[j], c2[j]
        s0, s1, s2 = c0[-1], c1[-1], c2[-1]
    parts = {"x": Xb[pos], "A0": A0, "A1": A1, "A2": A2, "pw": d ** (pos + 1.0)}
    return parts, (float(m), t1, t2)


def _standardise(parts, prior, ref):
    """Weighted running mean/var of the recording so far, pooled with the prior."""
    w = (N0 * parts["pw"])[:, None]                  # prior's remaining weight
    dm = prior["mean"] - ref                         # prior mean about ref
    c0 = w + parts["A0"][:, None]
    mean = (w * dm + parts["A1"]) / c0
    var = (w * (prior["sd"] ** 2 + dm * dm) + parts["A2"]) / c0 - mean * mean
    sd = np.sqrt(np.maximum(var, 0.0))
    sd = np.where(prior["const"], 1.0, np.maximum(sd, FLOOR * prior["sd"]))
    z = (parts["x"].astype(np.float64) - ref - mean) / sd
    return np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _concat(parts_list, order):
    return {k: np.concatenate([p[k] for p in parts_list])[order] for k in parts_list[0]}


def fit(train, ctx):
    from sklearn.utils.class_weight import compute_sample_weight
    from sdlib.model import build_model

    cpu0 = time.process_time()
    cfg = _config()
    train = sorted(train, key=lambda c: c.name)
    n = sum(c.index.size for c in train)
    X = np.empty((n, len(ctx.feature_names)), dtype=np.float64)
    y = np.empty(n, dtype=np.int8)
    ref, stash, loc_sum, var_sum, n_rec, pos = None, [], 0.0, 0.0, 0, 0
    for c in train:
        full = ctx.features(c.name)
        groups, wt = ctx.window_grid(c.name)
        if ref is None:          # any fixed centring constant; numerics only
            ref = full.mean(axis=0, dtype=np.float64)
        keep = np.zeros(full.shape[0], dtype=bool)
        keep[c.index] = True
        plist, rows = [], []
        for idx in _blocks(groups, wt):
            p = np.flatnonzero(keep[idx])
            parts, (m, t1, t2) = _ew_sums(full[idx], p, ref)
            m1 = t1 / m
            loc_sum, var_sum, n_rec = loc_sum + ref + m1, var_sum + t2 / m - m1 * m1, n_rec + 1
            plist.append(parts)
            rows.append(idx[p])
        stash.append((pos, _concat(plist, np.argsort(np.concatenate(rows), kind="stable"))))
        y[pos:pos + c.index.size] = c.y
        pos += c.index.size
        del full
    sd0 = np.sqrt(var_sum / n_rec)
    prior = {"mean": loc_sum / n_rec, "sd": sd0, "const": sd0 < _EPS}
    for start, parts in stash:
        X[start:start + parts["A0"].size] = _standardise(parts, prior, ref)
    del stash
    clf, needs_sw = build_model(cfg)
    if "early_stopping" in clf.get_params(deep=False):
        clf.set_params(early_stopping=False)
    sw = compute_sample_weight(class_weight="balanced", y=y) if needs_sw else None
    clf.fit(X, y, sample_weight=sw)
    ctx.log(f"fit cpu_s {time.process_time() - cpu0:.1f}")
    return {"clf": clf, "prior": prior}


def predict(model, test, ctx):
    cpu0 = time.process_time()
    clf, prior = model["clf"], model["prior"]
    Z = np.empty(test.X.shape, dtype=np.float32)
    for idx in _blocks(test.groups, test.window_times):
        parts, _ = _ew_sums(test.X[idx], np.arange(idx.size), prior["mean"])
        Z[idx] = _standardise(parts, prior, prior["mean"])
    out = clf.predict_proba(Z)[:, list(clf.classes_).index(1)]
    ctx.log(f"predict cpu_s {time.process_time() - cpu0:.1f}")
    return out
