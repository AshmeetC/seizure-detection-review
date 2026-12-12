"""Unit tests for the non-refitting OOF calibration path (Workstream A).

Covers sdlib.model.fit_oof_calibrator and the method-dispatch in build_model /
_maybe_calibrate. All tests are deterministic (fixed RNG seeds / fixed arrays).

Acceptance items exercised:
  (i)   oof_isotonic output is monotone non-decreasing in the input score and
        lies in [0, 1];
  (ii)  oof_sigmoid output lies in [0, 1];
  (iii) single-class input returns None (documented no-op);
  (iv)  the train.py wiring leaves NaN OOF entries as NaN and only transforms
        the finite ones;
  (v)   method dispatch: oof_* leaves the estimator RAW while
        sklearn_cv / isotonic / sigmoid wrap it in CalibratedClassifierCV.
"""
import copy

import numpy as np
import pytest
from sklearn.calibration import CalibratedClassifierCV

from sdlib.config import DEFAULT_CONFIG
from sdlib.model import build_model, fit_oof_calibrator


def _toy_scores_labels(seed=0, n=400):
    rng = np.random.RandomState(seed)
    # Positives have higher raw scores than negatives, with overlap.
    y = (rng.rand(n) < 0.2).astype(int)
    scores = 0.3 * rng.rand(n) + 0.5 * y + 0.1 * rng.randn(n)
    scores = np.clip(scores, 0.0, 1.0)
    return scores, y


# ---------------------------------------------------------------------------
# (i) isotonic: monotone non-decreasing + bounded to [0, 1]
# ---------------------------------------------------------------------------
def test_oof_isotonic_monotone_and_bounded():
    scores, y = _toy_scores_labels(seed=1)
    fn = fit_oof_calibrator(scores, y, "oof_isotonic")
    assert fn is not None
    grid = np.linspace(0.0, 1.0, 200)
    out = fn(grid)
    # Bounded to [0, 1].
    assert np.all(out >= -1e-9) and np.all(out <= 1.0 + 1e-9)
    # Monotone non-decreasing in the input score.
    assert np.all(np.diff(out) >= -1e-9)


def test_oof_isotonic_applied_to_training_scores_bounded():
    scores, y = _toy_scores_labels(seed=2)
    fn = fit_oof_calibrator(scores, y, "oof_isotonic")
    out = fn(scores)
    assert np.all(out >= -1e-9) and np.all(out <= 1.0 + 1e-9)
    assert out.shape == scores.shape


# ---------------------------------------------------------------------------
# (ii) sigmoid: bounded to [0, 1] and monotone (Platt is monotone in score)
# ---------------------------------------------------------------------------
def test_oof_sigmoid_bounded():
    scores, y = _toy_scores_labels(seed=3)
    fn = fit_oof_calibrator(scores, y, "oof_sigmoid")
    assert fn is not None
    grid = np.linspace(0.0, 1.0, 200)
    out = fn(grid)
    assert np.all(out >= 0.0) and np.all(out <= 1.0)
    # Platt mapping is monotone non-decreasing for positive-correlated scores.
    assert np.all(np.diff(out) >= -1e-9)


# ---------------------------------------------------------------------------
# (iii) single-class input -> None (no-op)
# ---------------------------------------------------------------------------
def test_single_class_returns_none():
    scores = np.linspace(0, 1, 50)
    y_all_neg = np.zeros(50, dtype=int)
    y_all_pos = np.ones(50, dtype=int)
    assert fit_oof_calibrator(scores, y_all_neg, "oof_isotonic") is None
    assert fit_oof_calibrator(scores, y_all_pos, "oof_isotonic") is None
    assert fit_oof_calibrator(scores, y_all_neg, "oof_sigmoid") is None


def test_no_finite_scores_returns_none():
    scores = np.full(20, np.nan)
    y = np.array([0, 1] * 10)
    assert fit_oof_calibrator(scores, y, "oof_isotonic") is None


def test_unknown_method_returns_none():
    scores, y = _toy_scores_labels(seed=4)
    assert fit_oof_calibrator(scores, y, "not_a_method") is None


# ---------------------------------------------------------------------------
# (iv) train.py wiring contract: NaNs stay NaN, finite values transformed
# ---------------------------------------------------------------------------
def test_oof_wiring_preserves_nan_and_transforms_finite():
    # Reproduce the exact in-place replacement train_patient performs.
    rng = np.random.RandomState(5)
    n = 300
    oof = rng.rand(n)
    y = (rng.rand(n) < 0.25).astype(int)
    # Inject NaN at known positions (degenerate-fold windows).
    nan_idx = np.array([0, 7, 50, 123, 299])
    oof[nan_idx] = np.nan

    cal_finite = np.isfinite(oof)
    pre_nan_mask = ~cal_finite
    cal_fn = fit_oof_calibrator(oof[cal_finite], y[cal_finite], "oof_isotonic")
    assert cal_fn is not None
    before_finite_vals = oof[cal_finite].copy()
    oof[cal_finite] = cal_fn(oof[cal_finite])

    # NaNs remain NaN at exactly the same positions.
    assert np.array_equal(np.isnan(oof), pre_nan_mask)
    for i in nan_idx:
        assert np.isnan(oof[i])
    # Finite entries were actually transformed (calibrated != raw in general).
    assert not np.allclose(oof[cal_finite], before_finite_vals)
    # And remain bounded.
    assert np.all(oof[cal_finite] >= -1e-9) and np.all(oof[cal_finite] <= 1 + 1e-9)


# ---------------------------------------------------------------------------
# (v) method dispatch: oof_* RAW; sklearn_cv / isotonic / sigmoid wrapped
# ---------------------------------------------------------------------------
def _cfg_with(calibrate, method):
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    cfg["model"]["type"] = "hist_gb"
    cfg["model"]["calibrate"] = calibrate
    cfg["model"]["calibration"]["method"] = method
    return cfg


def test_dispatch_oof_methods_stay_raw():
    for method in ("oof_isotonic", "oof_sigmoid"):
        cfg = _cfg_with(calibrate=True, method=method)
        est, needs_sw = build_model(cfg)
        assert not isinstance(est, CalibratedClassifierCV), method
        assert needs_sw is True  # hist_gb still gets balanced sample weight


def test_dispatch_sklearn_cv_and_aliases_wrap():
    for method in ("sklearn_cv", "isotonic", "sigmoid"):
        cfg = _cfg_with(calibrate=True, method=method)
        est, needs_sw = build_model(cfg)
        assert isinstance(est, CalibratedClassifierCV), method


def test_dispatch_calibrate_false_never_wraps():
    # Even with an sklearn_cv method, calibrate=False leaves the estimator raw.
    cfg = _cfg_with(calibrate=False, method="sklearn_cv")
    est, _ = build_model(cfg)
    assert not isinstance(est, CalibratedClassifierCV)
