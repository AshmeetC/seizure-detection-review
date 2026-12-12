# Synthetic-data leakage tests for the cross-patient LOPO path (Phase 4 / WS B).
# Deterministic. Builds tiny synthetic per-patient feature caches and exercises
# the real code paths in sdlib.dataset and sdlib.crosspatient. Proves: holdout
# exclusion from the training pool, leakage-free train threshold selection, and
# train-only normalization.
import os

import numpy as np
import pytest

from sdlib.config import load_config
from sdlib.dataset import (
    PooledDataset,
    apply_normalizer,
    fit_normalizer,
    normalize_train_holdout,
    pool_patient_datasets,
    zscore_per_patient,
    _cache_path,
)
from sdlib.crosspatient import _train_threshold, evaluate_holdout


def _write_cache(cfg, patient, X, y, groups, window_times, step_seconds=2.0):
    path = _cache_path(cfg, patient)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    names = ["f%d" % i for i in range(X.shape[1])]
    np.savez_compressed(
        path,
        X=X.astype(np.float32), y=y.astype(np.int8), groups=np.asarray(groups),
        feature_names=np.array(names, dtype=object),
        window_times=window_times.astype(np.float32),
        step_seconds=float(step_seconds),
        n_files_used=len(set(groups)), n_files_skipped=0,
    )
    return path


def _patient_windows(n, n_feat=3, pos_frac=0.2, base=0.0, seed=0, prefix="rec"):
    rng = np.random.RandomState(seed)
    y = np.zeros(n, dtype=np.int8)
    n_pos = max(1, int(n * pos_frac))
    y[:n_pos] = 1
    X = rng.randn(n, n_feat).astype(np.float64) + base
    X[y == 1] += 5.0
    starts = np.arange(n) * 2.0
    wt = np.column_stack([starts, starts + 4.0]).astype(np.float32)
    groups = np.array(["%s_0.edf" % prefix] * n)
    return X, y, groups, wt


@pytest.fixture()
def cfg_and_cache(tmp_path):
    cfg = load_config()
    cfg["output_dir"] = str(tmp_path / "out")
    cfg.setdefault("crosspatient", {})["cache_dir"] = str(tmp_path / "cache")
    cfg["crosspatient"]["normalize"] = True
    cfg["crosspatient"]["normalize_scope"] = "per_patient"
    cfg["crosspatient"]["threshold_source"] = "train"

    for i, pid in enumerate(["chb91", "chb92", "chb93"]):
        X, y, g, wt = _patient_windows(60, pos_frac=0.25, base=float(i),
                                       seed=i, prefix=pid)
        _write_cache(cfg, pid, X, y, g, wt)
    Xh, yh, gh, wth = _patient_windows(40, pos_frac=0.25, base=1000.0,
                                       seed=99, prefix="chb90")
    Xh = Xh * 1000.0
    _write_cache(cfg, "chb90", Xh, yh, gh, wth)
    return cfg, "chb90", ["chb91", "chb92", "chb93"]


def test_pool_excludes_holdout_patient(cfg_and_cache):
    cfg, holdout, train_ids = cfg_and_cache
    pool = pool_patient_datasets(cfg, train_ids)
    assert pool is not None
    uniq = set(np.asarray(pool.patient_id).astype(str).tolist())
    assert uniq == set(train_ids)
    assert holdout not in uniq
    assert pool.patient_id.shape[0] == pool.n_windows
    for p in train_ids:
        assert int((pool.patient_id == p).sum()) == 60


def test_pool_loads_only_requested_patients(cfg_and_cache):
    cfg, holdout, train_ids = cfg_and_cache
    pool = pool_patient_datasets(cfg, ["chb91", "chb92"])
    uniq = set(np.asarray(pool.patient_id).astype(str).tolist())
    assert uniq == {"chb91", "chb92"}
    assert holdout not in uniq
    assert "chb93" not in uniq


def test_evaluate_holdout_excludes_and_reports_pool(cfg_and_cache):
    cfg, holdout, train_ids = cfg_and_cache
    summary = evaluate_holdout(cfg, holdout, train_ids + [holdout])
    assert summary["status"] == "ok"
    assert holdout not in summary["train_patients"].split(",")
    assert set(summary["train_patients"].split(",")) == set(train_ids)
    assert summary["n_train_patients"] == len(train_ids)
    assert np.isfinite(summary["roc_auc"])
    assert np.isfinite(summary["pr_auc"])


def test_train_threshold_never_sees_holdout(cfg_and_cache):
    cfg, holdout, train_ids = cfg_and_cache
    pool = pool_patient_datasets(cfg, train_ids)
    thr, info = _train_threshold(cfg, pool, holdout)
    assert np.isfinite(thr)
    assert info.get("threshold_source") == "train"
    used = [p for p in info["inner_val_patients_used"].split(",") if p]
    assert used
    for p in used:
        assert p in train_ids
        assert p != holdout
    assert info["n_inner_val_windows"] == 60 * len(used)
    assert (info["n_inner_val_windows"] + info["n_inner_train_windows"]
            == pool.n_windows)


def test_train_threshold_assert_fires_if_holdout_in_pool():
    cfg = load_config()
    n = 20
    rng = np.random.RandomState(1)
    X = rng.randn(n, 3).astype(np.float32)
    y = np.zeros(n, dtype=np.int8)
    y[:5] = 1
    pid = np.array(["chbLEAK"] * 10 + ["chbOK"] * 10)
    groups = np.array(["r.edf"] * n)
    wt = np.column_stack([np.arange(n) * 2.0,
                          np.arange(n) * 2.0 + 4.0]).astype(np.float32)
    pool = PooledDataset(X=X, y=y, groups=groups, patient_id=pid,
                         feature_names=["f0", "f1", "f2"], window_times=wt,
                         step_seconds=2.0, patients=["chbLEAK", "chbOK"])
    with pytest.raises(AssertionError):
        _train_threshold(cfg, pool, "chbLEAK")


def test_global_normalizer_unaffected_by_holdout_extremes():
    rng = np.random.RandomState(0)
    X_train = rng.randn(100, 4).astype(np.float32)
    pid_train = np.array(["a"] * 50 + ["b"] * 50)
    X_ho_normal = rng.randn(30, 4).astype(np.float32)
    X_ho_extreme = X_ho_normal.copy()
    X_ho_extreme[:] = 1e6
    pid_ho = np.array(["h"] * 30)

    _, _, info1 = normalize_train_holdout(
        X_train, pid_train, X_ho_normal, pid_ho, scope="global")
    _, _, info2 = normalize_train_holdout(
        X_train, pid_train, X_ho_extreme, pid_ho, scope="global")

    stats = fit_normalizer(X_train)
    np.testing.assert_allclose(stats["mean"], X_train.mean(axis=0), rtol=1e-5)
    assert info1["fit_on"] == "train_only"
    assert info2["fit_on"] == "train_only"
    Xtr1, _, _ = normalize_train_holdout(X_train, pid_train, X_ho_normal,
                                         pid_ho, scope="global")
    Xtr2, _, _ = normalize_train_holdout(X_train, pid_train, X_ho_extreme,
                                         pid_ho, scope="global")
    np.testing.assert_array_equal(Xtr1, Xtr2)


def test_per_patient_zscore_is_independent_per_subject():
    rng = np.random.RandomState(2)
    Xa = rng.randn(40, 3).astype(np.float32)
    Xb = (rng.randn(40, 3).astype(np.float32)) * 1e5 + 1e5
    X = np.vstack([Xa, Xb])
    pid = np.array(["a"] * 40 + ["b"] * 40)
    Z = zscore_per_patient(X, pid)
    za, zb = Z[:40], Z[40:]
    np.testing.assert_allclose(za.mean(axis=0), 0.0, atol=1e-4)
    np.testing.assert_allclose(za.std(axis=0), 1.0, atol=1e-3)
    np.testing.assert_allclose(zb.mean(axis=0), 0.0, atol=1e-4)
    np.testing.assert_allclose(zb.std(axis=0), 1.0, atol=1e-3)
    Za_alone = zscore_per_patient(Xa, np.array(["a"] * 40))
    np.testing.assert_allclose(za, Za_alone, rtol=1e-5, atol=1e-5)


def test_normalize_train_holdout_only_transforms_holdout():
    rng = np.random.RandomState(3)
    X_train = rng.randn(80, 5).astype(np.float32)
    pid_train = np.array(["a"] * 40 + ["b"] * 40)
    X_ho = (rng.randn(25, 5).astype(np.float32)) * 7.0 + 3.0
    pid_ho = np.array(["h"] * 25)
    _, Xho_out, _ = normalize_train_holdout(
        X_train, pid_train, X_ho, pid_ho, scope="global")
    expected = apply_normalizer(X_ho, fit_normalizer(X_train))
    np.testing.assert_allclose(Xho_out, expected, rtol=1e-5, atol=1e-5)
