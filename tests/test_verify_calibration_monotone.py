"""Independent (verifier-authored) checks on the non-refitting OOF calibrator.

The Phase-3 report's central claim is that calibration is PR-AUC-neutral because
"a monotone rescaling can't change ranking". These tests pin down exactly how far
that claim holds:

  * oof_sigmoid (Platt) is STRICTLY monotone -> ranking is preserved exactly, and
    ROC-AUC / PR-AUC are bit-identical before and after. The claim holds.
  * oof_isotonic is only WEAKLY monotone: it is a step function that collapses
    many distinct scores onto a handful of levels. Those ties are NOT rank
    preserving in the metric sense, so ROC-AUC / PR-AUC do move. The claim holds
    only approximately. These tests encode the measured behavior so a future
    change to the calibrator cannot silently alter it.

They also pin the "non-refitting" property: fit_oof_calibrator is a pure
1-D score -> score map that never receives a feature matrix or an estimator.
"""
import inspect

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from sdlib.config import DEFAULT_CONFIG, load_config
from sdlib.model import build_model, fit_oof_calibrator


def _imbalanced_scores(seed=11, n=8000, pos_rate=0.02):
    """Scores/labels shaped like the real problem: <1-3% positives, heavy overlap."""
    rng = np.random.RandomState(seed)
    y = (rng.rand(n) < pos_rate).astype(int)
    s = np.clip(0.5 * rng.rand(n) + 0.30 * y + 0.20 * rng.randn(n), 0.0, 1.0)
    return s, y


# --- non-refitting property ------------------------------------------------ #
def test_fit_oof_calibrator_is_a_pure_1d_map_no_estimator_no_features():
    params = list(inspect.signature(fit_oof_calibrator).parameters)
    assert params == ["scores", "y", "method"], params
    for bad in ("X", "estimator", "clf", "cv", "model"):
        assert bad not in params, "calibrator takes %r -> it could refit a model" % bad

    s, y = _imbalanced_scores()
    fn = fit_oof_calibrator(s, y, "oof_isotonic")
    # Output depends ONLY on the score value, not on position/order/context.
    a = fn(s)
    b = fn(s[::-1])[::-1]
    np.testing.assert_array_equal(a, b)
    # A single score maps the same way in isolation as inside the full vector.
    for i in (0, 17, 999, len(s) - 1):
        np.testing.assert_allclose(fn(np.array([s[i]]))[0], a[i], rtol=0, atol=0)


def test_oof_method_leaves_estimator_unwrapped_and_unrefit():
    cfg = load_config()
    cfg["model"]["calibrate"] = True
    cfg["model"]["calibration"]["method"] = "oof_isotonic"
    est, needs_sw = build_model(cfg)
    assert type(est) is HistGradientBoostingClassifier, type(est)
    assert needs_sw is True


def test_config_default_calibration_method_is_oof_isotonic_and_calibrate_off():
    """Pins the defaults the Phase-3 report claims are shipped."""
    for cfg in (DEFAULT_CONFIG, load_config("config.yaml")):
        assert cfg["model"]["calibration"]["method"] == "oof_isotonic"
        assert cfg["model"]["calibrate"] is False
    # The legacy refitting path is still reachable for comparison.
    assert DEFAULT_CONFIG["model"]["calibration"]["sklearn_cv_method"] == "isotonic"


# --- monotonicity ---------------------------------------------------------- #
def test_both_oof_maps_are_monotone_non_decreasing():
    s, y = _imbalanced_scores()
    grid = np.linspace(0.0, 1.0, 5000)
    for method in ("oof_isotonic", "oof_sigmoid"):
        fn = fit_oof_calibrator(s, y, method)
        assert fn is not None, method
        out = fn(grid)
        assert np.all(np.diff(out) >= -1e-12), "%s is not monotone" % method
        assert np.all(out >= -1e-9) and np.all(out <= 1.0 + 1e-9), method
        # Monotone on the fitted support too, not just a synthetic grid.
        order = np.argsort(s, kind="mergesort")
        assert np.all(np.diff(fn(s[order])) >= -1e-12), method


def test_oof_sigmoid_is_strictly_monotone_and_exactly_auc_preserving():
    for seed in (11, 12, 13):
        s, y = _imbalanced_scores(seed=seed)
        fn = fit_oof_calibrator(s, y, "oof_sigmoid")
        c = fn(s)
        # Strictly monotone -> no new ties -> identical rank structure.
        assert len(np.unique(c)) == len(np.unique(s))
        assert roc_auc_score(y, c) == roc_auc_score(y, s)
        assert average_precision_score(y, c) == average_precision_score(y, s)


def test_oof_isotonic_is_only_weakly_monotone_and_creates_ties():
    """oof_isotonic collapses the score scale; AUCs move slightly (NOT exactly
    neutral). This documents the limit of the report's 'ranking cannot change'."""
    moved_roc = moved_pr = False
    for seed in (11, 12, 13):
        s, y = _imbalanced_scores(seed=seed)
        fn = fit_oof_calibrator(s, y, "oof_isotonic")
        c = fn(s)
        # Massive tie creation is the defining behavior of the isotonic step map.
        assert len(np.unique(c)) < len(np.unique(s)) / 10, (
            "expected isotonic to collapse the score scale (%d -> %d)"
            % (len(np.unique(s)), len(np.unique(c))))
        d_roc = roc_auc_score(y, c) - roc_auc_score(y, s)
        d_pr = average_precision_score(y, c) - average_precision_score(y, s)
        moved_roc |= abs(d_roc) > 0
        moved_pr |= abs(d_pr) > 0
        # The drift is small (the report's "tiny wiggle"), but it is real.
        assert abs(d_roc) < 0.05 and abs(d_pr) < 0.05
    assert moved_roc and moved_pr, (
        "isotonic left both AUCs bit-identical; if that ever becomes true the "
        "tie-collapse behavior above has changed and the report claim can be "
        "tightened")
