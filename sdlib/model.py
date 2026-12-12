"""Build the scikit-learn classifier described by the config.

Three options are supported:

* ``hist_gb``        - HistGradientBoostingClassifier (default; fast, strong,
                       handles many features, no scaling needed). Class imbalance
                       is handled via balanced ``sample_weight`` at fit time.
* ``random_forest``  - RandomForestClassifier with ``class_weight='balanced'``.
* ``svm``            - RBF SVM wrapped in a StandardScaler pipeline (probability
                       estimates enabled), ``class_weight='balanced'``.

``build_model`` returns ``(estimator, needs_sample_weight)``.  When
``needs_sample_weight`` is True the caller passes balanced sample weights to
``fit`` (only ``hist_gb`` needs this; the others encode imbalance internally).
"""
from __future__ import annotations

from typing import Callable, Dict, Optional, Tuple

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Calibration methods that wrap the per-fold estimator in CalibratedClassifierCV
# (the legacy, refitting path). Backward-compat aliases "isotonic"/"sigmoid" map
# here too (see ``calibration_method``).
_SKLEARN_CV_METHODS = {"sklearn_cv", "isotonic", "sigmoid"}
# Non-refitting OOF-map methods: the per-fold model stays raw, and a single
# calibration map is fit on the pooled out-of-fold scores in train_patient.
_OOF_METHODS = {"oof_isotonic", "oof_sigmoid"}


def calibration_method(cfg: Dict) -> str:
    """Normalized calibration method string from ``model.calibration.method``.

    Recognized values:
      * ``oof_isotonic`` / ``oof_sigmoid`` - non-refitting OOF-map calibration
        (fit once on pooled out-of-fold scores in train_patient).
      * ``sklearn_cv`` - legacy CalibratedClassifierCV wrapper around the
        per-fold estimator. The inner CV method is taken from
        ``calibration.sklearn_cv_method`` (default "isotonic").
      * Backward-compat: ``isotonic`` / ``sigmoid`` are treated as the
        ``sklearn_cv`` path with that inner method (preserves old behavior).
    """
    cal = cfg["model"].get("calibration", {})
    cal = cal if isinstance(cal, dict) else {}
    return str(cal.get("method", "isotonic"))


def _sklearn_cv_inner_method(cfg: Dict) -> str:
    """Inner CalibratedClassifierCV method for the sklearn_cv path."""
    cal = cfg["model"].get("calibration", {})
    cal = cal if isinstance(cal, dict) else {}
    method = str(cal.get("method", "isotonic"))
    if method in ("isotonic", "sigmoid"):  # backward-compat aliases carry the method
        return method
    return str(cal.get("sklearn_cv_method", "isotonic"))


def _maybe_calibrate(clf: object, needs_sw: bool, cfg: Dict) -> Tuple[object, bool]:
    """Optionally wrap ``clf`` in CV-internal probability calibration.

    Controlled by ``model.calibrate`` (default False) AND the calibration method.
    Only ``sklearn_cv`` (and its backward-compat aliases ``isotonic``/``sigmoid``)
    wrap the estimator in ``CalibratedClassifierCV`` here. The OOF-map methods
    (``oof_isotonic``/``oof_sigmoid``) leave the estimator RAW -- they are applied
    once to the pooled out-of-fold scores in ``train_patient`` instead, so this
    function is a no-op for them.

    For the sklearn_cv path the base estimator is wrapped in
    ``CalibratedClassifierCV`` with ``cv=`` an internal StratifiedKFold. That
    internal CV operates *only* on whatever (X, y) the caller passes to ``.fit``
    -- in train.py that is ``ds.X[tr], ds.y[tr]`` for each outer fold, so
    calibration is fit strictly inside the training fold and never sees the
    held-out evaluation windows. (The final full-data refit is likewise
    calibrated on all data, which is correct for deployment.)

    Returns ``(estimator, needs_sample_weight)``. Calibration is disabled when
    off, leaving the original ``(clf, needs_sw)`` untouched.
    """
    m = cfg["model"]
    if not m.get("calibrate", False):
        return clf, needs_sw

    method = calibration_method(cfg)
    if method not in _SKLEARN_CV_METHODS:
        # OOF-map (or unknown) method: leave the estimator raw; the OOF map is
        # applied in train_patient after the CV loop.
        return clf, needs_sw

    cal = m.get("calibration", {}) if isinstance(m.get("calibration"), dict) else {}
    inner_method = _sklearn_cv_inner_method(cfg)
    n_folds = int(cal.get("cv", 3))
    rs = m.get("random_state", 42)

    # Inner CV that respects class imbalance; shuffled for stable small-fold splits.
    from sklearn.model_selection import StratifiedKFold
    inner_cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=rs)

    calibrated = CalibratedClassifierCV(estimator=clf, method=inner_method, cv=inner_cv)
    # CalibratedClassifierCV.fit forwards sample_weight to the base estimator, so
    # balanced weights still apply for hist_gb (needs_sw stays True).
    return calibrated, needs_sw


def fit_oof_calibrator(scores: np.ndarray, y: np.ndarray,
                       method: str) -> Optional[Callable[[np.ndarray], np.ndarray]]:
    """Fit ONE non-refitting calibration map on out-of-fold (OOF) scores.

    Leakage basis: the map is fit on the pooled OOF scores (each produced by a
    model that never saw its own evaluation window) and is then applied to those
    same OOF scores for reporting, so the map is fitted and scored on the same
    labelled data. That is not a mild caveat: isotonic tie-pooling raises ROC-AUC
    even on pure-noise scores, and the calibrator is not saved with the exported
    model (audit K-11 / Gemini F-11; corrected 2026-12-04, see
    reports/ERRATA_2026-12-04.md, E09). It does NOT refit per fold, so it never
    starves positive-poor folds the way CalibratedClassifierCV does.

    ``method`` is one of:
      * ``oof_isotonic`` - IsotonicRegression(out_of_bounds="clip").
      * ``oof_sigmoid``  - Platt scaling (LogisticRegression on the single score
                           column).

    Returns a callable mapping raw scores -> calibrated scores, or ``None`` if the
    map cannot be fit (no finite scores, or only one class present).
    """
    scores = np.asarray(scores, dtype=float)
    y = np.asarray(y).astype(int)
    finite = np.isfinite(scores)
    s = scores[finite]
    yy = y[finite]
    if s.size == 0 or len(np.unique(yy)) < 2:
        return None

    if method == "oof_isotonic":
        from sklearn.isotonic import IsotonicRegression
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(s, yy)
        return lambda x: iso.predict(np.asarray(x, dtype=float))

    if method == "oof_sigmoid":
        from sklearn.linear_model import LogisticRegression
        lr = LogisticRegression(C=1e10, solver="lbfgs")
        lr.fit(s.reshape(-1, 1), yy)
        pos = list(lr.classes_).index(1) if 1 in lr.classes_ else len(lr.classes_) - 1
        return lambda x: lr.predict_proba(
            np.asarray(x, dtype=float).reshape(-1, 1))[:, pos]

    return None


def build_model(cfg: Dict) -> Tuple[object, bool]:
    m = cfg["model"]
    mtype = m["type"]
    rs = m.get("random_state", 42)

    if mtype == "hist_gb":
        p = m["hist_gb"]
        clf = HistGradientBoostingClassifier(
            max_iter=p.get("max_iter", 300),
            learning_rate=p.get("learning_rate", 0.08),
            max_leaf_nodes=p.get("max_leaf_nodes", 31),
            l2_regularization=p.get("l2_regularization", 1.0),
            random_state=rs,
        )
        return _maybe_calibrate(clf, True, cfg)

    if mtype == "random_forest":
        p = m["random_forest"]
        clf = RandomForestClassifier(
            n_estimators=p.get("n_estimators", 400),
            max_depth=p.get("max_depth", None),
            class_weight="balanced",
            n_jobs=cfg["runtime"].get("n_jobs", -1),
            random_state=rs,
        )
        return _maybe_calibrate(clf, False, cfg)

    if mtype == "svm":
        p = m["svm"]
        clf = SVC(
            C=p.get("C", 1.0),
            gamma=p.get("gamma", "scale"),
            class_weight="balanced",
            probability=True,
            random_state=rs,
        )
        pipe = Pipeline([("scaler", StandardScaler()), ("svm", clf)])
        return _maybe_calibrate(pipe, False, cfg)

    raise ValueError(f"Unknown model.type: {mtype!r} (expected hist_gb | random_forest | svm)")


def get_feature_importances(estimator) -> "object":
    """Return native feature_importances_ if available, else None.

    Unwraps a calibration wrapper / pipeline to reach the underlying estimator.
    Calibrated estimators average several refit base models and expose no single
    ``feature_importances_``, so this returns None in that case.
    """
    est = estimator
    if isinstance(est, CalibratedClassifierCV):
        return None
    if isinstance(est, Pipeline):
        est = est.steps[-1][1]
    return getattr(est, "feature_importances_", None)
