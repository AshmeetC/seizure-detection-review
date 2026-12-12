"""Learned second stage over the first-stage score stream (task r1-secondstage).

Stage 1 is the reference model (tracked 432 features, config.yaml HistGB, balanced
weights, early stopping off) on CAUSAL per-recording expanding z-scored features.
Stage 2 reads the recent history of the stage-1 score stream (and, for some arms,
the recording's own running score baseline or a small EEG summary) and outputs one
score per window.

Leakage inside the training pool: stage 2 is trained on stage-1 scores that are
OUT-OF-SAMPLE for the subject they come from. The training subjects are split into
K_INNER groups (chb21 travels with chb01); each group is scored by a stage-1 model
fitted on the other groups. The stage-1 model used at test time is fitted on the
whole pool. Every stage-2 input is causal within a recording (stream.py).
"""
import os
import time
from pathlib import Path

import numpy as np

from stream import causal_z, logit, recordings, stage2_inputs

SPEC = {"name": "second_stage", "causal": True, "adaptation": "causal", "needs": ["features"]}

ARM = "A_gb"            # arm returned by predict (selected 2026-12-05, see NOTES.md)
EXPLORE = False         # True wrote every arm's held-out scores to ctx.scratch_dir (selection run)
ARMS = ("control", "A_gb", "B_gb", "B_lr", "D_gb")
K_INNER = 2             # subject-grouped inner folds for out-of-sample stage-1 scores
N0 = 60.0               # prior pseudo-windows of the causal feature z-score (2 min)
ALIASES = {"chb21": "chb01"}
CHUNK = 50_000


def _config():
    import sdlib
    from sdlib.config import load_config
    return load_config(str(Path(sdlib.__file__).resolve().parents[1] / "config.yaml"))


def _stage1(cfg):
    from sdlib.model import build_model
    clf, _ = build_model(cfg)
    if "early_stopping" in clf.get_params(deep=False):
        clf.set_params(early_stopping=False)
    return clf


def _fit_w(clf, X, y):
    from sklearn.utils.class_weight import compute_sample_weight
    w = compute_sample_weight(class_weight="balanced", y=y)
    if hasattr(clf, "steps"):                     # pipeline: weight the final estimator
        clf.fit(X, y, **{f"{clf.steps[-1][0]}__sample_weight": w})
    else:
        clf.fit(X, y, sample_weight=w)
    return clf


def _proba(clf, Z):
    pos = list(clf.classes_).index(1)
    return np.concatenate([clf.predict_proba(Z[a:a + CHUNK].astype(np.float64))[:, pos]
                           for a in range(0, Z.shape[0], CHUNK)])


def _context_index(names):
    """Columns of each of the 24 per-channel feature types (for the channel mean)."""
    kinds = sorted({n.split("__", 1)[1] for n in names})
    return [np.array([i for i, n in enumerate(names) if n.split("__", 1)[1] == k]) for k in kinds]


def _context(Z, cols):
    return np.column_stack([Z[:, c].mean(axis=1) for c in cols]).astype(np.float32)


def _design(arm, T, B, C):
    return {"A_gb": [T], "B_gb": [T, B], "B_lr": [T, B], "D_gb": [T, B, C]}[arm]


def _stage2_model(arm):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if arm.endswith("_lr"):
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                          min_samples_leaf=100, l2_regularization=1.0,
                                          early_stopping=False, random_state=42)


def _arms():
    return ARMS if EXPLORE else ("control", ARM) if ARM != "control" else ("control",)


def fit(train, ctx):
    cfg = _config()
    train = sorted(train, key=lambda c: c.name)
    d = len(ctx.feature_names)
    cols = _context_index(ctx.feature_names)

    # pass 1: full unlabeled grids, pooled statistics for the z-score prior
    raw, s1, s2, cnt = {}, np.zeros(d), np.zeros(d), 0
    for c in train:
        F = np.nan_to_num(ctx.features(c.name), copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        s1 += F.sum(axis=0, dtype=np.float64)
        s2 += np.einsum("ij,ij->j", F, F, dtype=np.float64)
        cnt += F.shape[0]
        raw[c.name] = F
    mu = s1 / cnt
    sd = np.sqrt(np.maximum(s2 / cnt - mu * mu, 1e-12))

    # pass 2: causal z per recording; training rows; stage-1 design matrix
    n = sum(c.index.size for c in train)
    X = np.empty((n, d), dtype=np.float64)
    y = np.empty(n, dtype=np.int8)
    owner = np.empty(n, dtype=np.int32)
    Z, ctxf, pos = {}, {}, 0
    for k, c in enumerate(train):
        g, wt = ctx.window_grid(c.name)
        Z[c.name] = causal_z(raw.pop(c.name), g, wt, mu, sd, N0)
        ctxf[c.name] = _context(Z[c.name], cols)
        r = c.index.size
        X[pos:pos + r] = Z[c.name][c.index]
        y[pos:pos + r] = c.y
        owner[pos:pos + r] = k
        pos += r

    # inner folds by SUBJECT: out-of-sample stage-1 score streams for every training case
    subj = sorted({ALIASES.get(c.name, c.name) for c in train})
    perm = np.random.default_rng(ctx.seed).permutation(len(subj))
    group_of = {subj[j]: i % K_INNER for i, j in enumerate(perm)}
    case_group = np.array([group_of[ALIASES.get(c.name, c.name)] for c in train])
    oof = {}
    for kf in range(K_INNER):
        rows = case_group[owner] != kf
        clf = _fit_w(_stage1(cfg), X[rows], y[rows])
        for k, c in enumerate(train):
            if case_group[k] == kf:
                oof[c.name] = _proba(clf, Z[c.name])
        ctx.log(f"inner fold {kf}: {int(rows.sum())} rows")
    del Z

    outer = _fit_w(_stage1(cfg), X, y)
    del X

    # stage 2 on out-of-sample streams, at the labelled (kept) rows
    U = np.concatenate([logit(oof[c.name]) for c in train])
    prior = (float(U.mean()), float(U.std()), float((U >= 0).mean()))
    del U
    blocks = {"T": [], "B": [], "C": []}
    for c in train:
        g, wt = ctx.window_grid(c.name)
        T, B, C = stage2_inputs(oof[c.name], g, wt, prior, ctxf.pop(c.name))
        blocks["T"].append(T[c.index]), blocks["B"].append(B[c.index]), blocks["C"].append(C[c.index])
    T, B, C = (np.concatenate(blocks[k]) for k in "TBC")
    stage2 = {}
    for arm in _arms():
        if arm == "control":
            continue
        stage2[arm] = _fit_w(_stage2_model(arm), np.hstack(_design(arm, T, B, C)), y)
    ctx.log(f"fit cpu_s {time.process_time():.1f}")
    return {"mu": mu, "sd": sd, "cols": cols, "outer": outer, "prior": prior, "stage2": stage2}


def predict(model, test, ctx):
    Zt = causal_z(test.X, test.groups, test.window_times, model["mu"], model["sd"], N0)
    s = _proba(model["outer"], Zt)
    T, B, C = stage2_inputs(s, test.groups, test.window_times, model["prior"],
                            _context(Zt, model["cols"]))
    out = {"control": s}
    for arm, clf in model["stage2"].items():
        out[arm] = _proba(clf, np.hstack(_design(arm, T, B, C)))
    if EXPLORE:
        for arm, v in out.items():
            np.save(os.path.join(ctx.scratch_dir, f"{test.name}__{arm}.npy"), v)
    ctx.log(f"cumulative cpu_s after predict {test.name} {time.process_time():.1f}")
    return out[ARM]
