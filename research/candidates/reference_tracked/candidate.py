"""Reference: the tracked cross-patient pipeline (sdlib/crosspatient.py defaults).

Same cached features; per-subject z-scoring with each case's OWN full-recording
statistics (crosspatient.normalize_scope = per_patient, the tracked default; this
uses the held-out case's unlabeled features, hence adaptation = transductive);
HistGradientBoosting with config.yaml's model block, balanced sample weights and
internal early stopping off (crosspatient.disable_early_stopping). Training cases
are pooled in sorted order, as the tracked pool is. Only the scores are produced:
the operating point is the evaluator's job.

Memory: the pooled matrix is built directly in float64 (HistGB would otherwise copy
the float32 pool to float64), so a full-data fold peaks near 8 GB, not 12.
"""
from pathlib import Path

import numpy as np

SPEC = {"name": "reference_tracked", "causal": False, "adaptation": "transductive",
        "needs": ["features"]}

_EPS = 1e-8


def _stats(X):
    mean = X.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = X.std(axis=0, dtype=np.float64).astype(np.float32)
    return mean, np.where(std < _EPS, np.float32(1.0), std).astype(np.float32)


def _z(X, mean, std):
    return np.nan_to_num((X - mean) / std, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _config():
    import sdlib
    from sdlib.config import load_config
    return load_config(str(Path(sdlib.__file__).resolve().parents[1] / "config.yaml"))


def fit(train, ctx):
    from sklearn.utils.class_weight import compute_sample_weight
    from sdlib.model import build_model

    cfg = _config()
    train = sorted(train, key=lambda c: c.name)
    n = sum(c.index.size for c in train)
    X = np.empty((n, len(ctx.feature_names)), dtype=np.float64)
    y = np.empty(n, dtype=np.int8)
    pos = 0
    for c in train:
        full = ctx.features(c.name)          # stats over the case's full window grid
        mean, std = _stats(full)
        rows = full if c.index.size == full.shape[0] else full[c.index]
        X[pos:pos + rows.shape[0]] = _z(rows, mean, std)
        y[pos:pos + rows.shape[0]] = c.y
        pos += rows.shape[0]
        del full, rows
    clf, needs_sw = build_model(cfg)
    if "early_stopping" in clf.get_params(deep=False):
        clf.set_params(early_stopping=False)
    sw = compute_sample_weight(class_weight="balanced", y=y) if needs_sw else None
    clf.fit(X, y, sample_weight=sw)
    return clf


def predict(model, test, ctx):
    mean, std = _stats(test.X)
    pos = list(model.classes_).index(1)
    return model.predict_proba(_z(test.X, mean, std))[:, pos]
