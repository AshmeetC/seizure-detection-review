"""Minimal model: 48 channel-pooled features + a small boosted-tree model.

Each of the 24 cached per-channel feature types is log-transformed where it
measures scale, z-scored per case with that case's own whole-record statistics
(estimated on every 8th window; the held-out case's own unlabeled record is used,
hence adaptation = transductive, as in the reference), then summarised over the 18
channels by its median and its maximum. A 100-iteration, 15-leaf
HistGradientBoosting model with balanced class weights scores each window. No
thresholds: the evaluator chooses operating points. Variants and results: NOTES.md.
"""
import numpy as np

SPEC = {"name": "minimal_model", "causal": False, "adaptation": "transductive", "needs": ["features"]}

_LOG = {"std", "ptp", "rms", "line_length", "hjorth_activity", "delta_abs", "theta_abs",
        "alpha_abs", "beta_abs", "gamma_abs", "total_power"}
_STRIDE = 8  # record statistics from every 8th window


def _transform(X, kind):
    """log(x + 1e-6) for scale features, log(kurtosis + 3 + 1e-6); others unchanged."""
    logged = np.array([k in _LOG or k == "kurtosis" for k in kind])
    X = np.asarray(X, dtype=np.float32)
    L = X + np.array([3.0 if k == "kurtosis" else 0.0 for k in kind], dtype=np.float32)
    np.maximum(L, 0, out=L)
    L += np.float32(1e-6)
    np.log(L, out=L)
    np.copyto(L, X, where=~logged)
    return np.nan_to_num(L, copy=False, nan=0.0, posinf=0.0, neginf=0.0)


def _features(X, record, names):
    """Rows X of a case -> 48 pooled features, z-scored with the case's `record`."""
    kind = [n.split("__")[-1] for n in names]
    S = _transform(record[::_STRIDE], kind)
    mean, std = S.mean(axis=0, dtype=np.float64), S.std(axis=0, dtype=np.float64)
    T = ((_transform(X, kind) - mean) / np.where(std < 1e-8, 1.0, std)).astype(np.float32)
    nk = len(dict.fromkeys(kind))
    # cached columns are channel-major (n, channel, kind) -> (n, kind, channel), sorted
    B = np.ascontiguousarray(T.reshape(T.shape[0], -1, nk).transpose(0, 2, 1))
    B.sort(axis=2)
    nc = B.shape[2]
    return np.concatenate([0.5 * (B[..., (nc - 1) // 2] + B[..., nc // 2]), B[..., -1]], axis=1)


def fit(train, ctx):
    from sklearn.ensemble import HistGradientBoostingClassifier
    Xs, ys = [], []
    for c in sorted(train, key=lambda c: c.name):
        full = ctx.features(c.name)
        Xs.append(_features(full[c.index], full, ctx.feature_names))
        ys.append(c.y)
        del full
    clf = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, learning_rate=0.1,
                                         l2_regularization=1.0, early_stopping=False,
                                         class_weight="balanced", random_state=ctx.seed)
    return clf.fit(np.concatenate(Xs), np.concatenate(ys))


def predict(model, test, ctx):
    X = _features(test.X, test.X, ctx.feature_names)
    return model.predict_proba(X)[:, list(model.classes_).index(1)]
