"""Hard-negative mining aimed at the false-alarm budget (task r1-hardneg).

Hypothesis: at 5 SzCORE false alarms per 24 h the operating threshold sits far in
the tail of the non-seizure score distribution, so the ranking of a few hard
non-seizure windows decides sensitivity. Emphasising those windows in training
should raise sensitivity at that budget on unseen subjects.

Everything except the mining step is the reference pipeline (reference_tracked):
same cached features, per-case z-scoring with each case's own full-recording
statistics (the held-out case's included -> adaptation = transductive, exactly
as the reference), HistGradientBoosting with config.yaml's model block, balanced
sample weights, early stopping off. VARIANT = "control" reproduces the reference.

Mining (training subjects only, out-of-sample):
  1. Training cases are grouped by SUBJECT (chb21 is chb01) and split into
     K inner folds. A cheaper HistGB is fitted on K-1 folds and scores the rows of
     the remaining fold, so every training window gets a score from a model that
     never saw its subject. The held-out subject is never touched during fit.
  2. Label-noise guard: negatives within GUARD_PRE s before / GUARD_POST s after a
     labelled seizure of the same recording are never mined (they cannot be false
     alarms under SzCORE tolerances, and boundary labels are unreliable).
  3. Only LABELLED rows are used. At F0/F1 the harness hands over 5 % of each
     case's negatives; the unlabelled remainder of the grid is used for the
     normalisation statistics only (as the reference does), never as negatives.
  4. Emphasis, by variant:
     - "reweight_pooled": eligible negatives in the top q of the pooled
       out-of-sample negative scores get weight x k; negative weights are then
       rescaled to their original total (weight moves from easy to hard).
     - "reweight_subject": as above, but the top q is taken within each training
       subject (every subject contributes its own hardest negatives).
     - "cascade": the reference model is stage 1; a stage-2 specialist is
       trained on all positives vs. the eligible negatives in the top q of the
       pooled out-of-sample scores; score = stage1 * stage2.
"""
from pathlib import Path

import numpy as np

SPEC = {"name": "hard_negative", "causal": False, "adaptation": "transductive",
        "needs": ["features"]}

VARIANT = "cascade"

VARIANTS = {
    "control": {"mode": "none"},
    "reweight_pooled": {"mode": "reweight", "scope": "pooled", "q": 0.02, "k": 5.0},
    "reweight_subject": {"mode": "reweight", "scope": "subject", "q": 0.02, "k": 5.0},
    "cascade": {"mode": "cascade", "scope": "pooled", "q": 0.05},
}

INNER_FOLDS = 3
MINER_NEG_FRACTION = 0.5                     # miners train on half the labelled negatives
MINER_MAX_NEG = 400_000                      # and at most this many (binds only at F2+)
MINER = {"max_iter": 80, "learning_rate": 0.15, "max_leaf_nodes": 31, "l2_regularization": 1.0}
GUARD_PRE, GUARD_POST = 60.0, 120.0          # seconds around labelled seizures
ALIASES = {"chb21": "chb01"}                 # same child: one subject for inner folds
_EPS = 1e-8


# --------------------------------------------------------------------------- #
# Reference pieces (identical to reference_tracked)
# --------------------------------------------------------------------------- #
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


def _reference_model():
    from sdlib.model import build_model
    clf, needs_sw = build_model(_config())
    if "early_stopping" in clf.get_params(deep=False):
        clf.set_params(early_stopping=False)
    return clf, needs_sw


def _pool(train, ctx):
    """Pooled z-scored matrix (float64, as the reference) plus row metadata."""
    train = sorted(train, key=lambda c: c.name)
    n = sum(c.index.size for c in train)
    X = np.empty((n, len(ctx.feature_names)), dtype=np.float64)
    y = np.empty(n, dtype=np.int8)
    subj, rec, t0, t1 = [], [], np.empty(n), np.empty(n)
    pos = 0
    for c in train:
        full = ctx.features(c.name)
        mean, std = _stats(full)
        rows = full if c.index.size == full.shape[0] else full[c.index]
        m = rows.shape[0]
        X[pos:pos + m] = _z(rows, mean, std)
        y[pos:pos + m] = c.y
        subj += [ALIASES.get(c.name, c.name)] * m
        rec += [f"{c.name}/{g}" for g in c.groups]
        t0[pos:pos + m], t1[pos:pos + m] = c.window_times[:, 0], c.window_times[:, 1]
        pos += m
        del full, rows
    return X, y, np.asarray(subj), np.asarray(rec), t0, t1


def _balanced(y):
    from sklearn.utils.class_weight import compute_sample_weight
    return compute_sample_weight(class_weight="balanced", y=y)


# --------------------------------------------------------------------------- #
# Mining
# --------------------------------------------------------------------------- #
def _guard(y, rec, t0, t1):
    """True for negatives near a labelled seizure of the same recording."""
    near = np.zeros(y.size, dtype=bool)
    for r in np.unique(rec[y == 1]):
        idx = np.where(rec == r)[0]
        p = idx[y[idx] == 1]
        order = np.argsort(t0[p])
        s, e = t0[p][order], t1[p][order]
        # merge positive windows into events
        ev_s, ev_e = [s[0]], [e[0]]
        for a, b in zip(s[1:], e[1:]):
            if a <= ev_e[-1]:
                ev_e[-1] = max(ev_e[-1], b)
            else:
                ev_s.append(a)
                ev_e.append(b)
        for a, b in zip(ev_s, ev_e):
            near[idx] |= (t1[idx] > a - GUARD_PRE) & (t0[idx] < b + GUARD_POST)
    return near & (y == 0)


def _oof_scores(X, y, subj, seed, log):
    from sklearn.ensemble import HistGradientBoostingClassifier
    rng = np.random.default_rng(seed + 101)
    subjects = np.unique(subj)
    perm = rng.permutation(subjects.size)
    fold_of = {subjects[j]: i % INNER_FOLDS for i, j in enumerate(perm)}
    f = np.array([fold_of[s] for s in subj])
    oof = np.full(y.size, np.nan)
    for k in range(INNER_FOLDS):
        tr = np.where(f != k)[0]
        neg = tr[y[tr] == 0]
        n_keep = min(int(round(MINER_NEG_FRACTION * neg.size)), MINER_MAX_NEG)
        keep = np.sort(rng.choice(neg, n_keep, replace=False))   # cost and memory
        tr = np.sort(np.concatenate([tr[y[tr] == 1], keep]))
        m = HistGradientBoostingClassifier(**MINER, early_stopping=False, random_state=42)
        m.fit(X[tr], y[tr], sample_weight=_balanced(y[tr]))
        te = np.where(f == k)[0]
        for a in range(0, te.size, 200_000):       # chunked scoring (memory)
            rows = te[a:a + 200_000]
            oof[rows] = _proba(m, X[rows])
        log(f"inner fold {k}: {sorted(set(subj[te]))} scored ({tr.size} training rows)")
    return oof


def _hard_mask(oof, y, subj, eligible, scope, q):
    hard = np.zeros(y.size, dtype=bool)
    if scope == "pooled":
        tau = np.quantile(oof[eligible], 1.0 - q)
        hard = eligible & (oof >= tau)
    else:
        for s in np.unique(subj):
            e = eligible & (subj == s)
            if e.any():
                hard |= e & (oof >= np.quantile(oof[e], 1.0 - q))
    return hard


# --------------------------------------------------------------------------- #
# Candidate interface
# --------------------------------------------------------------------------- #
def fit(train, ctx):
    v = VARIANTS[VARIANT]
    X, y, subj, rec, t0, t1 = _pool(train, ctx)
    clf, needs_sw = _reference_model()
    sw = _balanced(y) if needs_sw else None
    if v["mode"] == "none":
        clf.fit(X, y, sample_weight=sw)
        return {"stage1": clf}

    oof = _oof_scores(X, y, subj, ctx.seed, ctx.log)
    guard = _guard(y, rec, t0, t1)
    eligible = (y == 0) & ~guard
    hard = _hard_mask(oof, y, subj, eligible, v["scope"], v["q"])
    per = {s: int((hard & (subj == s)).sum()) for s in np.unique(subj)}
    ctx.log(f"{VARIANT}: {int(hard.sum())} hard of {int((y == 0).sum())} negatives "
            f"({int(guard.sum())} guarded); per subject {per}")

    if v["mode"] == "reweight":
        neg = y == 0
        total = sw[neg].sum()
        sw = sw.copy()
        sw[hard] *= v["k"]
        sw[neg] *= total / sw[neg].sum()
        clf.fit(X, y, sample_weight=sw)
        return {"stage1": clf}

    # cascade
    clf.fit(X, y, sample_weight=sw)
    sel = (y == 1) | hard
    clf2, _ = _reference_model()
    clf2.fit(X[sel], y[sel], sample_weight=_balanced(y[sel]))
    return {"stage1": clf, "stage2": clf2}


def _proba(m, X):
    return m.predict_proba(X)[:, list(m.classes_).index(1)]


def predict(model, test, ctx):
    mean, std = _stats(test.X)
    Z = _z(test.X, mean, std)
    s = _proba(model["stage1"], Z)
    if "stage2" in model:
        s = s * _proba(model["stage2"], Z)
    return s
