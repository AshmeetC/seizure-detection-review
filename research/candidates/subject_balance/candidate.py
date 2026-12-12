"""Subject-balanced / worst-subject sample weighting (task r1-balance, hypothesis H11).

Identical to reference_tracked (per-case z-scoring with each case's own full-record
statistics, hence adaptation = transductive; config.yaml's HistGradientBoosting
with internal early stopping off; training cases pooled in sorted order) except
for the per-window sample weights passed to ``fit``. ``WEIGHTING`` picks them:

- ``class``   : sklearn's balanced class weights, n / (2 n_c). The reference; the
                control variant, expected to reproduce it bit for bit.
- ``subject`` : each (subject, class) cell carries the same total weight, so every
                training subject's seizure windows weigh as much as any other
                subject's, and likewise its background. Class totals stay n / 2.
- ``sqrt``    : tempered: weight proportional to n_{subject,class}^(-1/2), then
                each class rescaled to total n / 2.
- ``dro``     : worst-subject (GroupDRO-style, for boosting): start from
                ``subject`` weights and grow the trees in DRO_STAGES equal stages
                (warm start). After each stage every subject's class-balanced mean
                training log-loss L_s raises its group log-weight by DRO_ETA * L_s;
                group weights are the softmax of those log-weights; each class is
                rescaled to total n / 2.

A subject is a person: chb21 is the same child as chb01 and shares its weight.
"""
from pathlib import Path

import numpy as np

WEIGHTING = "subject"
DRO_STAGES = 6
DRO_ETA = 2.0

SPEC = {"name": "subject_balance", "causal": False, "adaptation": "transductive",
        "needs": ["features"]}

_EPS = 1e-8
_SAME_PERSON = {"chb21": "chb01"}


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


def _class_rescale(w, y):
    """Rescale so each class's weights total n / 2 (as balanced class weights do)."""
    w = w.astype(np.float64)
    for c in (0, 1):
        m = y == c
        if m.any():
            w[m] *= (y.size / 2.0) / w[m].sum()
    return w


def _cell_weights(y, subj, power):
    """Weight proportional to n_{subject,class}^(-power), class totals n / 2."""
    w = np.empty(y.size, dtype=np.float64)
    for s in np.unique(subj):
        for c in (0, 1):
            m = (subj == s) & (y == c)
            if m.any():
                w[m] = float(m.sum()) ** (-power)
    return _class_rescale(w, y)


def _subject_losses(p, y, subj, names):
    """Class-balanced mean log-loss per subject on its training rows."""
    p = np.clip(p, 1e-7, 1 - 1e-7)
    ll = np.where(y == 1, -np.log(p), -np.log(1 - p))
    out = np.zeros(len(names))
    for k, s in enumerate(names):
        parts = [ll[(subj == s) & (y == c)].mean() for c in (0, 1) if ((subj == s) & (y == c)).any()]
        out[k] = float(np.mean(parts))
    return out


def fit(train, ctx):
    from sklearn.utils.class_weight import compute_sample_weight
    from sdlib.model import build_model

    cfg = _config()
    train = sorted(train, key=lambda c: c.name)
    n = sum(c.index.size for c in train)
    X = np.empty((n, len(ctx.feature_names)), dtype=np.float64)
    y = np.empty(n, dtype=np.int8)
    subj = np.empty(n, dtype=object)
    pos = 0
    for c in train:
        full = ctx.features(c.name)          # stats over the case's full window grid
        mean, std = _stats(full)
        rows = full if c.index.size == full.shape[0] else full[c.index]
        X[pos:pos + rows.shape[0]] = _z(rows, mean, std)
        y[pos:pos + rows.shape[0]] = c.y
        subj[pos:pos + rows.shape[0]] = _SAME_PERSON.get(c.name, c.name)
        pos += rows.shape[0]
        del full, rows
    subj = subj.astype(str)
    clf, needs_sw = build_model(cfg)
    if "early_stopping" in clf.get_params(deep=False):
        clf.set_params(early_stopping=False)
    if not needs_sw:
        raise RuntimeError("subject_balance expects the hist_gb model (sample-weighted)")

    if WEIGHTING == "class":
        clf.fit(X, y, sample_weight=compute_sample_weight(class_weight="balanced", y=y))
        return clf
    if WEIGHTING in ("subject", "sqrt"):
        clf.fit(X, y, sample_weight=_cell_weights(y, subj, 1.0 if WEIGHTING == "subject" else 0.5))
        return clf
    if WEIGHTING != "dro":
        raise ValueError(WEIGHTING)

    base = _cell_weights(y, subj, 1.0)
    names = np.unique(subj)
    idx = np.searchsorted(names, subj)
    logq = np.zeros(names.size)
    total = int(clf.get_params()["max_iter"])
    stops = [round(total * (k + 1) / DRO_STAGES) for k in range(DRO_STAGES)]
    clf.set_params(warm_start=True)
    w = base
    for k, stop in enumerate(stops):
        clf.set_params(max_iter=stop)
        clf.fit(X, y, sample_weight=w)
        if k == len(stops) - 1:
            break
        p = clf.predict_proba(X)[:, list(clf.classes_).index(1)]
        logq += DRO_ETA * _subject_losses(p, y, subj, names)
        q = np.exp(logq - logq.max())
        q /= q.sum()
        w = _class_rescale(base * (names.size * q[idx]), y)
        ctx.log(f"dro stage {k + 1}: max/min group weight {q.max() / q.min():.2f}, "
                f"top {names[np.argmax(q)]}")
    return clf


def predict(model, test, ctx):
    mean, std = _stats(test.X)
    pos = list(model.classes_).index(1)
    return model.predict_proba(_z(test.X, mean, std))[:, pos]
