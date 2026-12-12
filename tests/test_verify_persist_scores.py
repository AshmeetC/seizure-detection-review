"""Independent (verifier-authored) tests for crosspatient.persist_scores
(sdlib/crosspatient.py:456-471): the new scores.npz side-channel used by
tools/analyze_prediction_chance.py.

Checks, independently derived (not trusting the developer's self-report):
  * default (persist_scores unset / True) writes <out_dir>/<patient>/scores.npz
    with exactly the claimed arrays/dtypes/scalars.
  * persist_scores: false fully suppresses the write -- no scores.npz file at
    all, not an empty one.
  * the write is purely additive: metrics.json is identical whether or not
    persist_scores is enabled (spot-checked here on synthetic data; the real
    dataset comparison lives in the verifier's report, not in this file).
"""
import os

import numpy as np
import pytest

from sdlib.config import load_config
from sdlib.crosspatient import evaluate_holdout
from sdlib.dataset import _cache_path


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


def _windows(n, n_feat=4, pos_frac=0.25, seed=0, prefix="rec"):
    rng = np.random.RandomState(seed)
    y = np.zeros(n, dtype=np.int8)
    n_pos = max(2, int(n * pos_frac))
    y[:n_pos] = 1
    X = rng.randn(n, n_feat)
    X[y == 1, 0] += 4.0
    starts = np.arange(n) * 2.0
    wt = np.column_stack([starts, starts + 4.0])
    groups = np.array(["%s_0.edf" % prefix] * n)
    return X, y, groups, wt


TRAIN_IDS = ["chb91", "chb92", "chb93"]
HOLDOUT_ID = "chb90"
N_EACH = 50


def _build(cfg):
    for i, pid in enumerate(TRAIN_IDS):
        X, y, g, wt = _windows(N_EACH, seed=i, prefix=pid)
        _write_cache(cfg, pid, X, y, g, wt)
    Xh, yh, gh, wth = _windows(N_EACH, seed=99, prefix=HOLDOUT_ID)
    _write_cache(cfg, HOLDOUT_ID, Xh, yh, gh, wth)


def _base_cfg(tmp_path, persist_scores):
    cfg = load_config()
    cfg["output_dir"] = str(tmp_path / "out")
    cfg["crosspatient"]["cache_dir"] = str(tmp_path / "cache")
    cfg["crosspatient"]["normalize"] = True
    cfg["crosspatient"]["threshold_source"] = "train"
    cfg["crosspatient"]["persist_scores"] = persist_scores
    return cfg


def test_persist_scores_default_true_writes_expected_arrays(tmp_path):
    cfg = _base_cfg(tmp_path, persist_scores=True)
    _build(cfg)
    summary = evaluate_holdout(cfg, HOLDOUT_ID, list(TRAIN_IDS))
    assert summary["status"] == "ok"

    npz_path = os.path.join(cfg["output_dir"], HOLDOUT_ID, "scores.npz")
    assert os.path.exists(npz_path), "persist_scores=True must write scores.npz"

    d = np.load(npz_path, allow_pickle=True)
    for key in ("scores", "y", "window_times", "groups", "threshold", "step_seconds"):
        assert key in d.files, f"missing expected key {key!r} in scores.npz"

    assert d["scores"].dtype == np.float32
    assert d["y"].dtype == np.int8
    assert d["window_times"].dtype == np.float64
    assert d["scores"].shape[0] == N_EACH
    assert d["y"].shape[0] == N_EACH
    assert d["window_times"].shape == (N_EACH, 2)
    assert d["groups"].shape[0] == N_EACH
    assert float(d["threshold"]) == pytest.approx(summary["threshold"])
    assert float(d["step_seconds"]) == pytest.approx(2.0)
    # y values in scores.npz must be the HELD-OUT patient's own labels.
    np.testing.assert_array_equal(sorted(d["y"].tolist()), sorted(
        [1] * max(2, int(N_EACH * 0.25)) + [0] * (N_EACH - max(2, int(N_EACH * 0.25)))))


def test_persist_scores_false_fully_disables_the_write(tmp_path):
    cfg = _base_cfg(tmp_path, persist_scores=False)
    _build(cfg)
    summary = evaluate_holdout(cfg, HOLDOUT_ID, list(TRAIN_IDS))
    assert summary["status"] == "ok"

    npz_path = os.path.join(cfg["output_dir"], HOLDOUT_ID, "scores.npz")
    assert not os.path.exists(npz_path), (
        "persist_scores=False must fully suppress the scores.npz write, but "
        "the file exists")
    # The rest of the output directory (metrics.json, curves.png) must be
    # completely unaffected by the flag.
    assert os.path.exists(os.path.join(cfg["output_dir"], HOLDOUT_ID, "metrics.json"))


def test_persist_scores_is_purely_additive_metrics_json_is_identical(tmp_path):
    """Toggling persist_scores must not change a single metrics.json key or
    value -- it is documented as writing a SEPARATE file only."""
    cfg_on = _base_cfg(tmp_path / "on", persist_scores=True)
    _build(cfg_on)
    s_on = evaluate_holdout(cfg_on, HOLDOUT_ID, list(TRAIN_IDS))

    cfg_off = _base_cfg(tmp_path / "off", persist_scores=False)
    _build(cfg_off)
    s_off = evaluate_holdout(cfg_off, HOLDOUT_ID, list(TRAIN_IDS))

    assert s_on["status"] == "ok" and s_off["status"] == "ok"
    keys_on, keys_off = set(s_on.keys()), set(s_off.keys())
    assert keys_on == keys_off, (
        f"summary keys differ: only-on={keys_on - keys_off}, "
        f"only-off={keys_off - keys_on}")
    for k in sorted(keys_on):
        assert s_on[k] == s_off[k] or (
            isinstance(s_on[k], float) and isinstance(s_off[k], float)
            and s_on[k] != s_on[k] and s_off[k] != s_off[k]  # both NaN
        ), f"key {k!r} differs: on={s_on[k]!r} off={s_off[k]!r}"
