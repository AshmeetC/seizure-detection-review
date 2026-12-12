"""personal_novelty (r1-novelty): the population classifier plus a causal novelty
score against the person's own recent baseline.

Features per window: the 432 cached features z-scored with each case's own
whole-record statistics, exactly as the reference does (this uses the held-out
case's whole record, hence adaptation = transductive), plus 49 novelty columns from novelty.py: how far the window sits
from the same recording's previous 30 minutes (1-minute guard), summarised as a
clipped diagonal Mahalanobis distance and per-feature-type channel mean/max of the
robust z. HistGradientBoosting with config.yaml's model block, balanced sample
weights, early stopping off, training cases pooled in sorted order, as in the
reference. The fused score is learned from training labels; there is no
hand-set weight. The novelty part is causal; the normalisation is not.
"""
from pathlib import Path

import numpy as np

from novelty import novelty, transform_params, type_index

SPEC = {"name": "personal_novelty", "causal": False, "adaptation": "transductive",
        "needs": ["features"]}


_EPS = 1e-8


def _stats(X):
    mean = X.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = X.std(axis=0, dtype=np.float64).astype(np.float32)
    return mean, np.where(std < _EPS, np.float32(1.0), std).astype(np.float32)


def _z(X, mean, std):
    return np.nan_to_num((X - mean) / std, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _raw(X):
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _config():
    import sdlib
    from sdlib.config import load_config
    return load_config(str(Path(sdlib.__file__).resolve().parents[1] / "config.yaml"))


def fit(train, ctx):
    from sklearn.utils.class_weight import compute_sample_weight
    from sdlib.model import build_model

    train = sorted(train, key=lambda c: c.name)
    n = sum(c.index.size for c in train)
    d = len(ctx.feature_names)
    Xr = np.empty((n, d), dtype=np.float32)
    X = np.empty((n, d + 49), dtype=np.float64)
    y = np.empty(n, dtype=np.int8)
    pos = 0
    for c in train:
        full = ctx.features(c.name)          # stats over the case's full window grid
        mean, std = _stats(full)
        rows = full if c.index.size == full.shape[0] else full[c.index]
        X[pos:pos + rows.shape[0], :d] = _z(rows, mean, std)
        Xr[pos:pos + rows.shape[0]] = _raw(rows)
        y[pos:pos + rows.shape[0]] = c.y
        pos += rows.shape[0]
        del full, rows
    params = transform_params(Xr)
    del Xr
    tix = type_index(ctx.feature_names)
    pos = 0
    for c in train:
        g, wt = ctx.window_grid(c.name)
        X[pos:pos + c.index.size, d:] = novelty(ctx.features(c.name), g, wt, params, tix, rows=c.index)
        pos += c.index.size
    clf, needs_sw = build_model(_config())
    if "early_stopping" in clf.get_params(deep=False):
        clf.set_params(early_stopping=False)
    sw = compute_sample_weight(class_weight="balanced", y=y) if needs_sw else None
    clf.fit(X, y, sample_weight=sw)
    return {"clf": clf, "params": params, "tix": tix}


def predict(model, test, ctx):
    nov = novelty(test.X, test.groups, test.window_times, model["params"], model["tix"])
    mean, std = _stats(test.X)
    X = np.hstack([_z(test.X, mean, std).astype(np.float64), nov.astype(np.float64)])
    clf = model["clf"]
    return clf.predict_proba(X)[:, list(clf.classes_).index(1)]
