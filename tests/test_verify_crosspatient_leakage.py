"""Independent (verifier-authored) leakage tests for the cross-patient LOPO path.

Written to FAIL if the held-out patient ever contributes data to a training fit,
or if the "leakage-free" operating threshold is influenced by held-out labels.

Three independent angles:

1. FIT SPY -- patch sdlib.crosspatient.build_model with a recording estimator and
   inspect the EXACT matrices handed to every fit call (the main pooled fit and
   the inner threshold-selection fit). The held-out patient carries a sentinel
   feature value that must never appear in any training matrix.
2. LABEL INVARIANCE -- permuting the held-out patient's LABELS must leave the
   threshold_source="train" operating point bit-identical. A threshold that moved
   would prove it had seen held-out labels. The oracle source is checked to be
   sensitive to the same permutation, proving the probe itself works.
3. BEHAVIORAL -- a held-out patient whose label rule is INVERTED relative to the
   training patients must score anti-correlated (ROC-AUC well below 0.5).
"""
import os

import numpy as np
import pytest

from sdlib.config import load_config
from sdlib.crosspatient import evaluate_holdout
from sdlib.dataset import _cache_path, pool_patient_datasets


def _write_cache(cfg, patient, X, y, groups, window_times, step_seconds=2.0):
    path = _cache_path(cfg, patient)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    names = ["f%d" % i for i in range(X.shape[1])]
    np.savez_compressed(
        path,
        X=np.asarray(X, dtype=np.float32), y=np.asarray(y, dtype=np.int8),
        groups=np.asarray(groups),
        feature_names=np.array(names, dtype=object),
        window_times=np.asarray(window_times, dtype=np.float32),
        step_seconds=float(step_seconds),
        n_files_used=len(set(groups)), n_files_skipped=0,
    )
    return path


def _windows(n, n_feat=4, pos_frac=0.25, seed=0, prefix="rec", sentinel=None):
    rng = np.random.RandomState(seed)
    y = np.zeros(n, dtype=np.int8)
    n_pos = max(2, int(n * pos_frac))
    y[:n_pos] = 1
    X = rng.randn(n, n_feat)
    X[y == 1, 0] += 4.0
    if sentinel is not None:
        X[:, n_feat - 1] = sentinel
    starts = np.arange(n) * 2.0
    wt = np.column_stack([starts, starts + 4.0])
    groups = np.array(["%s_0.edf" % prefix] * n)
    return X, y, groups, wt


SENTINEL = 12345.0
N_TRAIN_EACH = 60
N_HOLDOUT = 40
TRAIN_IDS = ["chb81", "chb82", "chb83"]
HOLDOUT_ID = "chb80"


def _base_cfg(tmp_path, normalize, threshold_source="train"):
    cfg = load_config()
    cfg["output_dir"] = str(tmp_path / "out")
    cfg["crosspatient"]["cache_dir"] = str(tmp_path / "cache")
    cfg["crosspatient"]["normalize"] = normalize
    cfg["crosspatient"]["normalize_scope"] = "per_patient"
    cfg["crosspatient"]["threshold_source"] = threshold_source
    cfg["crosspatient"]["record_oracle"] = True
    return cfg


def _build_caches(cfg, holdout_sentinel=SENTINEL, holdout_y=None, inverted=False):
    for i, pid in enumerate(TRAIN_IDS):
        X, y, g, wt = _windows(N_TRAIN_EACH, seed=i, prefix=pid, sentinel=float(i))
        _write_cache(cfg, pid, X, y, g, wt)
    Xh, yh, gh, wth = _windows(N_HOLDOUT, seed=99, prefix=HOLDOUT_ID,
                               sentinel=holdout_sentinel)
    if inverted:
        # Swap the label rule WITHIN the training value range (do not push the
        # holdout outside it -- tree models extrapolate flat and would tie).
        Xh[yh == 1, 0] -= 4.0   # positives back down to the negative cluster
        Xh[yh == 0, 0] += 4.0   # negatives up into the positive cluster
    if holdout_y is not None:
        yh = np.asarray(holdout_y, dtype=np.int8)
    _write_cache(cfg, HOLDOUT_ID, Xh, yh, gh, wth)


class _SpyEstimator:
    """Minimal sklearn-like estimator that records every matrix it is fit on."""

    def __init__(self, log):
        self._log = log
        self.classes_ = np.array([0, 1])

    def get_params(self, deep=False):
        return {}

    def set_params(self, **kw):
        return self

    def fit(self, X, y, sample_weight=None):
        self._log.append({"X": np.array(X, dtype=float, copy=True),
                          "y": np.array(y, dtype=int, copy=True)})
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        p = 1.0 / (1.0 + np.exp(-X[:, 0]))
        return np.column_stack([1.0 - p, p])


# --- 1. FIT SPY: no held-out row ever reaches any fit ---------------------- #
def test_no_holdout_row_reaches_any_training_fit(tmp_path, monkeypatch):
    cfg = _base_cfg(tmp_path, normalize=False, threshold_source="train")
    _build_caches(cfg)

    log = []
    monkeypatch.setattr("sdlib.crosspatient.build_model",
                        lambda c: (_SpyEstimator(log), False))

    # Deliberately hand evaluate_holdout a list that INCLUDES the holdout; the
    # driver is responsible for stripping it out.
    summary = evaluate_holdout(cfg, HOLDOUT_ID, TRAIN_IDS + [HOLDOUT_ID])
    assert summary["status"] == "ok"
    assert len(log) >= 2, "expected a main fit and an inner threshold fit, got %d" % len(log)

    n_pool = N_TRAIN_EACH * len(TRAIN_IDS)
    for i, rec in enumerate(log):
        assert not np.any(np.isclose(rec["X"], SENTINEL)), (
            "LEAKAGE: held-out sentinel value found in training matrix of fit #%d" % i)
        assert rec["X"].shape[0] <= n_pool, (
            "LEAKAGE: fit #%d saw %d rows > pooled training windows %d"
            % (i, rec["X"].shape[0], n_pool))
        assert rec["X"].shape[0] != n_pool + N_HOLDOUT

    assert log[0]["X"].shape[0] == n_pool
    assert log[1]["X"].shape[0] == n_pool - N_TRAIN_EACH


def test_no_holdout_row_reaches_any_fit_with_normalization(tmp_path, monkeypatch):
    cfg = _base_cfg(tmp_path, normalize=True, threshold_source="train")
    _build_caches(cfg)

    log = []
    monkeypatch.setattr("sdlib.crosspatient.build_model",
                        lambda c: (_SpyEstimator(log), False))
    summary = evaluate_holdout(cfg, HOLDOUT_ID, TRAIN_IDS + [HOLDOUT_ID])
    assert summary["status"] == "ok"

    n_pool = N_TRAIN_EACH * len(TRAIN_IDS)
    assert len(log) >= 2
    for i, rec in enumerate(log):
        assert rec["X"].shape[0] <= n_pool, (
            "LEAKAGE: fit #%d saw %d rows > pooled training windows %d"
            % (i, rec["X"].shape[0], n_pool))
    assert log[0]["X"].shape[0] == n_pool

    pool = pool_patient_datasets(cfg, TRAIN_IDS)
    np.testing.assert_array_equal(log[0]["y"], np.asarray(pool.y, dtype=int))


# --- 2. LABEL INVARIANCE --------------------------------------------------- #
def _run_with_holdout_labels(tmp_path, threshold_source, holdout_y):
    cfg = _base_cfg(tmp_path, normalize=True, threshold_source=threshold_source)
    _build_caches(cfg, holdout_y=holdout_y)
    return evaluate_holdout(cfg, HOLDOUT_ID, list(TRAIN_IDS))


def test_train_sourced_threshold_is_invariant_to_holdout_labels(tmp_path):
    y_a = np.zeros(N_HOLDOUT, dtype=np.int8)
    y_a[:10] = 1
    y_b = np.zeros(N_HOLDOUT, dtype=np.int8)
    y_b[-10:] = 1

    s_a = _run_with_holdout_labels(tmp_path / "a", "train", y_a)
    s_b = _run_with_holdout_labels(tmp_path / "b", "train", y_b)
    assert s_a["status"] == "ok" and s_b["status"] == "ok"

    assert s_a["threshold"] == s_b["threshold"], (
        "LEAKAGE: the threshold_source='train' operating point changed when only "
        "the held-out patient's LABELS changed (%r vs %r)"
        % (s_a["threshold"], s_b["threshold"]))
    assert s_a["threshold_source"] == "train"
    assert HOLDOUT_ID not in s_a["inner_val_patients_used"].split(",")


def test_oracle_threshold_does_depend_on_holdout_labels(tmp_path):
    """Sensitivity control: proves the invariance probe above is not vacuous."""
    y_a = np.zeros(N_HOLDOUT, dtype=np.int8)
    y_a[:10] = 1
    y_b = np.zeros(N_HOLDOUT, dtype=np.int8)
    y_b[-10:] = 1

    s_a = _run_with_holdout_labels(tmp_path / "oa", "holdout", y_a)
    s_b = _run_with_holdout_labels(tmp_path / "ob", "holdout", y_b)
    assert s_a["threshold_source"] == "holdout_oracle"
    assert "ORACLE" in s_a["threshold_source_note"]
    assert s_a["threshold"] != s_b["threshold"], (
        "the oracle threshold did not react to held-out labels; the invariance "
        "probe would then be vacuous")


# --- 3. BEHAVIORAL --------------------------------------------------------- #
def test_inverted_holdout_scores_anticorrelated_when_excluded(tmp_path):
    cfg = _base_cfg(tmp_path, normalize=False, threshold_source="fixed")
    _build_caches(cfg, inverted=True)
    summary = evaluate_holdout(cfg, HOLDOUT_ID, list(TRAIN_IDS))
    assert summary["status"] == "ok"
    assert summary["roc_auc"] < 0.10, (
        "held-out ROC-AUC %.3f is too high for a patient whose label rule is "
        "inverted relative to every training patient -- suggests its windows "
        "influenced the model" % summary["roc_auc"])
