"""Verifier-authored regression tests for the inner-threshold feature-space fix.

Context: crosspatient.evaluate_holdout fits the DEPLOYED model on the NORMALIZED
pool matrix but used to fit/score the inner threshold-selection model on the RAW
pool.X. The operating point was therefore selected from a different score
distribution than the one it gets applied to. The fix threads the normalized
matrix into _train_threshold as a new X argument.

A new argument is a new channel into a leakage-sensitive function, so these tests
pin the invariant that actually matters and that the shipped assert (a row COUNT
check only) cannot enforce on its own:

    the matrix the inner model is fit on must be, BITWISE, the corresponding
    rows of the matrix the main model was fit on

That invariant simultaneously rules out (a) foreign / held-out rows, (b) row
reordering, and (c) a feature-space mismatch.
test_row_count_assert_alone_is_insufficient is the negative control proving the
invariant is not vacuous.
"""
import os

import numpy as np
import pytest

from sdlib.config import load_config
import sdlib.crosspatient as cp_mod
from sdlib.crosspatient import _train_threshold, evaluate_holdout
from sdlib.dataset import (_cache_path, normalize_train_holdout,
                           pool_patient_datasets, zscore_per_patient,
                           fit_normalizer, apply_normalizer)

TRAIN_IDS = ["chb61", "chb62", "chb63", "chb64"]
HOLDOUT_ID = "chb60"
N_FEAT = 8
N_PER = 60


def _write_cache(cfg, patient, X, y, groups, wt):
    path = _cache_path(cfg, patient)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(
        path, X=np.asarray(X, dtype=np.float32), y=np.asarray(y, dtype=np.int8),
        groups=np.asarray(groups),
        feature_names=np.array(["f%d" % i for i in range(X.shape[1])], dtype=object),
        window_times=np.asarray(wt, dtype=np.float32), step_seconds=2.0,
        n_files_used=len(set(np.asarray(groups).tolist())), n_files_skipped=0)


def _subject(seed, prefix, offset, scale, n=N_PER):
    """Subject with its OWN feature offset/scale so normalization is NOT a no-op."""
    rng = np.random.RandomState(seed)
    y = np.zeros(n, dtype=np.int8)
    y[10:22] = 1
    X = rng.randn(n, N_FEAT)
    X[y == 1, 0] += 3.0
    X = X * scale + offset
    starts = np.arange(n) * 2.0
    return (X, y, np.array(["%s_0.edf" % prefix] * n),
            np.column_stack([starts, starts + 4.0]))


def _cfg(tmp_path, normalize=True, scope="per_patient", ts="train"):
    cfg = load_config()
    cfg["output_dir"] = str(tmp_path / "out")
    cfg["crosspatient"]["cache_dir"] = str(tmp_path / "cache")
    cfg["crosspatient"]["normalize"] = normalize
    cfg["crosspatient"]["normalize_scope"] = scope
    cfg["crosspatient"]["threshold_source"] = ts
    cfg["crosspatient"]["record_oracle"] = False
    return cfg


def _build(cfg):
    specs = [(0.0, 1.0), (12.0, 5.0), (-7.0, 0.4), (30.0, 9.0)]
    for i, pid in enumerate(TRAIN_IDS):
        _write_cache(cfg, pid, *_subject(i, pid, *specs[i]))
    _write_cache(cfg, HOLDOUT_ID, *_subject(99, HOLDOUT_ID, 5.0, 2.0))


def _inner_masks(pool):
    """Mirror the inner split of _train_threshold so tests can index alone."""
    pid = np.asarray(pool.patient_id).astype(str)
    ranked = sorted([(int(pool.y[pid == p].sum()), p) for p in pool.patients
                     if int(pool.y[pid == p].sum()) > 0], reverse=True)
    val = [p for _, p in ranked[:1]]
    val_mask = np.isin(pid, val)
    return ~val_mask, val_mask


class _Spy:
    """sklearn-shaped estimator recording every matrix handed to fit."""

    def __init__(self, log):
        self._log = log
        self.classes_ = np.array([0, 1])

    def get_params(self, deep=False):
        return {}

    def set_params(self, **kw):
        return self

    def fit(self, X, y, sample_weight=None):
        self._log.append({"X": np.array(X, copy=True), "y": np.array(y, copy=True)})
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        p = 1.0 / (1.0 + np.exp(-X[:, 0]))
        return np.column_stack([1.0 - p, p])


def _run_spied(cfg, monkeypatch):
    log = []
    monkeypatch.setattr("sdlib.crosspatient.build_model",
                        lambda c: (_Spy(log), False))
    summary = evaluate_holdout(cfg, HOLDOUT_ID, list(TRAIN_IDS))
    return summary, log


# --- THE CORE INVARIANT ---------------------------------------------------- #
@pytest.mark.parametrize("normalize,scope", [
    (True, "per_patient"), (True, "global"), (False, "per_patient")])
def test_inner_fit_matrix_is_bitwise_a_slice_of_the_main_fit_matrix(
        tmp_path, monkeypatch, normalize, scope):
    cfg = _cfg(tmp_path, normalize=normalize, scope=scope)
    _build(cfg)
    summary, log = _run_spied(cfg, monkeypatch)
    assert summary["status"] == "ok"
    assert len(log) == 2, "expected exactly a MAIN fit and an INNER fit"

    pool = pool_patient_datasets(cfg, TRAIN_IDS)
    inner_mask, val_mask = _inner_masks(pool)

    main_X, inner_X = log[0]["X"], log[1]["X"]
    assert main_X.shape[0] == pool.y.shape[0]
    np.testing.assert_array_equal(
        inner_X, main_X[inner_mask],
        err_msg="inner threshold fit did not see EXACTLY the main fit matrix "
                "rows for the inner-train patients (foreign rows, reordering, "
                "or a feature-space mismatch)")
    np.testing.assert_array_equal(log[1]["y"], pool.y[inner_mask])


def test_inner_fit_is_normalized_not_raw(tmp_path, monkeypatch):
    """Direct regression guard for the bug being fixed."""
    cfg = _cfg(tmp_path, normalize=True, scope="per_patient")
    _build(cfg)
    summary, log = _run_spied(cfg, monkeypatch)
    assert summary["status"] == "ok"

    pool = pool_patient_datasets(cfg, TRAIN_IDS)
    inner_mask, _ = _inner_masks(pool)
    inner_X = log[1]["X"]
    raw_rows = np.asarray(pool.X)[inner_mask]

    assert not np.allclose(inner_X, raw_rows), (
        "REGRESSION: the inner threshold model was fit on the RAW pool matrix "
        "while the deployed model is fit on the normalized one")
    assert abs(float(inner_X.mean())) < 1e-3
    assert abs(float(inner_X.std()) - 1.0) < 1e-2
    assert abs(float(raw_rows.mean())) > 1.0, "cohort must make normalization real"


# --- THE SHIPPED ASSERT AND ITS LIMITS ------------------------------------- #
def test_train_threshold_rejects_row_count_mismatch(tmp_path):
    cfg = _cfg(tmp_path)
    _build(cfg)
    pool = pool_patient_datasets(cfg, TRAIN_IDS)
    bad = np.asarray(pool.X)[:-5]
    with pytest.raises(AssertionError, match="row-aligned"):
        _train_threshold(cfg, pool, HOLDOUT_ID, bad)


def test_row_count_assert_alone_is_insufficient(tmp_path):
    """NEGATIVE CONTROL: a same-shape but row-PERMUTED X sails past the shipped
    row-count assert, silently pairing features with the wrong labels. The
    bitwise-slice invariant above is what actually protects the caller."""
    cfg = _cfg(tmp_path)
    _build(cfg)
    pool = pool_patient_datasets(cfg, TRAIN_IDS)
    permuted = np.asarray(pool.X)[::-1].copy()
    thr, info = _train_threshold(cfg, pool, HOLDOUT_ID, permuted)
    assert np.isfinite(thr)
    assert not np.array_equal(permuted, np.asarray(pool.X))


# --- WHY THE ONLY REAL CALLER IS SAFE: normalizers preserve row order ------- #
def test_global_normalizer_is_row_order_preserving_and_pure(tmp_path):
    cfg = _cfg(tmp_path)
    _build(cfg)
    pool = pool_patient_datasets(cfg, TRAIN_IDS)
    X = np.asarray(pool.X)
    pristine = X.copy()
    ho = np.asarray(_subject(7, HOLDOUT_ID, 5.0, 2.0)[0], dtype=np.float32)
    Xn, _, _ = normalize_train_holdout(
        X, pool.patient_id, ho,
        np.full(ho.shape[0], HOLDOUT_ID, dtype=object), scope="global")
    stats = fit_normalizer(pristine)
    np.testing.assert_array_equal(Xn, apply_normalizer(pristine, stats))
    np.testing.assert_array_equal(X, pristine)
    assert Xn.shape == X.shape


def test_per_patient_normalizer_is_row_order_preserving_and_pure(tmp_path):
    cfg = _cfg(tmp_path)
    _build(cfg)
    pool = pool_patient_datasets(cfg, TRAIN_IDS)
    X = np.asarray(pool.X)
    pristine = X.copy()
    pid = np.asarray(pool.patient_id).astype(str)
    Xn = zscore_per_patient(X, pid)
    np.testing.assert_array_equal(X, pristine)
    for p in np.unique(pid):
        m = pid == p
        blk = pristine[m]
        mu = blk.mean(axis=0, dtype=np.float64).astype(np.float32)
        sd = blk.std(axis=0, dtype=np.float64).astype(np.float32)
        sd = np.where(sd < 1e-8, np.float32(1.0), sd).astype(np.float32)
        np.testing.assert_array_equal(
            Xn[m], np.nan_to_num((blk - mu) / sd, nan=0.0, posinf=0.0,
                                 neginf=0.0).astype(np.float32))


# --- ALIASING / EARLY-FREE ------------------------------------------------- #
def _capture_pool(monkeypatch, seen):
    real_pool = cp_mod.pool_patient_datasets

    def cap(c, patients):
        pool = real_pool(c, patients)
        seen["pool"] = pool
        seen["X_obj"] = pool.X
        seen["pristine"] = np.array(pool.X, copy=True)
        return pool

    monkeypatch.setattr("sdlib.crosspatient.pool_patient_datasets", cap)


def _spy_watching_pool(monkeypatch, seen, log):
    class _S(_Spy):
        def fit(self, X, y, sample_weight=None):
            log.append({"pool_X_freed": seen["pool"].X is None,
                        "is_pool_obj": X is seen["X_obj"]})
            return _Spy.fit(self, X, y, sample_weight)

    monkeypatch.setattr("sdlib.crosspatient.build_model", lambda c: (_S([]), False))


def test_normalize_off_aliases_pool_X_and_does_not_free_it_early(
        tmp_path, monkeypatch):
    """normalize=False -> X_train IS pool.X; freeing it early breaks the fit."""
    cfg = _cfg(tmp_path, normalize=False)
    _build(cfg)
    seen, log = {}, []
    _capture_pool(monkeypatch, seen)
    _spy_watching_pool(monkeypatch, seen, log)
    summary = evaluate_holdout(cfg, HOLDOUT_ID, list(TRAIN_IDS))
    assert summary["status"] == "ok"
    assert log[0]["is_pool_obj"] is True, "expected X_train to alias pool.X"
    assert log[0]["pool_X_freed"] is False, (
        "pool.X was freed before the main fit even though X_train aliases it")
    np.testing.assert_array_equal(seen["X_obj"], seen["pristine"])


def test_normalize_on_frees_pool_X_before_the_main_fit(tmp_path, monkeypatch):
    """MEMORY: the un-normalized pool matrix must be dead during the heavy fit."""
    cfg = _cfg(tmp_path, normalize=True, scope="per_patient")
    _build(cfg)
    seen, log = {}, []
    _capture_pool(monkeypatch, seen)
    _spy_watching_pool(monkeypatch, seen, log)
    summary = evaluate_holdout(cfg, HOLDOUT_ID, list(TRAIN_IDS))
    assert summary["status"] == "ok"
    assert len(log) == 2
    for i, rec in enumerate(log):
        assert rec["pool_X_freed"] is True, (
            "fit #%d ran with the un-normalized pool matrix still resident" % i)
        assert rec["is_pool_obj"] is False
    np.testing.assert_array_equal(seen["X_obj"], seen["pristine"])


@pytest.mark.parametrize("ts", ["train", "fixed", "holdout"])
@pytest.mark.parametrize("normalize", [True, False])
def test_every_threshold_source_completes_after_the_early_free(
        tmp_path, ts, normalize):
    """No path may free a matrix it still needs (real estimator, real fits)."""
    cfg = _cfg(tmp_path, normalize=normalize, ts=ts)
    _build(cfg)
    summary = evaluate_holdout(cfg, HOLDOUT_ID, list(TRAIN_IDS))
    assert summary["status"] == "ok"
    assert np.isfinite(summary["threshold"])
    assert summary["n_train_windows"] == N_PER * len(TRAIN_IDS)


# --- NO HELD-OUT DATA CAN RIDE IN ON THE NEW X CHANNEL --------------------- #
def test_inner_fit_matrix_invariant_to_holdout_feature_values(tmp_path):
    """Scramble the held-out patient FEATURES; every training matrix handed to
    every fit must stay bit-identical. Covers the new X argument under the
    train-fit global normalizer, where a leak would be numerically subtle."""
    def matrices(scale, scope):
        d = tmp_path / ("s%s_%s" % (scale, scope))
        cfg = _cfg(d, normalize=True, scope=scope)
        _build(cfg)
        Xh, yh, gh, wth = _subject(99, HOLDOUT_ID, 5.0, 2.0)
        _write_cache(cfg, HOLDOUT_ID, Xh * scale + 1000.0 * scale, yh, gh, wth)
        log = []
        mp = pytest.MonkeyPatch()
        mp.setattr("sdlib.crosspatient.build_model", lambda c: (_Spy(log), False))
        try:
            s = evaluate_holdout(cfg, HOLDOUT_ID, list(TRAIN_IDS))
        finally:
            mp.undo()
        assert s["status"] == "ok"
        return [r["X"] for r in log]

    for scope in ("global", "per_patient"):
        a = matrices(1, scope)
        b = matrices(37, scope)
        assert len(a) == len(b) == 2
        for i, (ma, mb) in enumerate(zip(a, b)):
            np.testing.assert_array_equal(
                ma, mb, err_msg="LEAKAGE (%s scope): training matrix for fit #%d "
                                "changed when only the HELD-OUT patient feature "
                                "values changed" % (scope, i))
