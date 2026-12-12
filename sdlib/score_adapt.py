"""Test-time per-subject score adaptation for the cross-patient LOPO path.

(Milestone 4 / Workstream A.) Motivation: the historical cross-patient result
(reports/phase3_lopo_rederivation.md) ranked a held-out patient's windows well
but reported a much worse operating point than the patient-specific baseline.
The size of that gap was produced largely by the 100 %-sensitivity threshold
rule (audit K-02; corrected 2026-12-04, see reports/ERRATA_2026-12-04.md, E02);
part of it is real, because raw predicted-probability scale is not fully
comparable across subjects. This module rescales a subject's score vector to a
comparable space using only that subject's OWN scores, so a training-derived
threshold (picked in the same rescaled space) transfers.

Two arms, both implemented by adapt_scores_per_patient():

  * UNSUPERVISED (onboarding_minutes <= 0, the default): each patient's
    transform is fit on that patient's OWN FULL score vector and applied to
    the same vector. This is a pure function of scores -- y (labels) is not
    even a parameter on this call path, so it is label-free by construction
    (there is no argument through which a label could reach it). It is not
    causal: the full score vector includes the patient's future (audit K-09).
  * SEMI-SUPERVISED ONBOARDING (onboarding_minutes > 0): each patient's
    transform is fit on only the DECLARED LEADING window of that patient's
    chronological score sequence (the first onboarding_minutes of
    recording), restricted to windows the patient's own labels mark
    interictal (y == 0) -- and then applied to that patient's full score
    vector. This uses labels, but only within that bounded, declared leading
    window (see leading_window_mask()); it never samples interictal
    windows from elsewhere in the recording, which would leak whole-session
    information. Callers MUST pass y explicitly for this branch (see
    sdlib/crosspatient.py call sites, which use two textually distinct
    calls for the two arms so the leakage boundary is visible by inspection).

Transform methods (score_adapt config value):

  * "none"    - identity; score_adapt: none must reproduce the
                pre-Workstream-A baseline exactly.
  * "zscore"  - (s - mean) / std using the fit population's own mean/std.
  * "quantile"- empirical-CDF rank transform (average-rank tie handling)
                against the fit population's own sorted scores, landing in
                [0, 1]. A pure rank transform: cannot move ROC-AUC or
                PR-AUC (both threshold-free, rank-based metrics) -- verify
                this any time this file changes.

TRAIN/HOLDOUT TRANSFORM PARITY (why this module exists at all): a threshold
selected from one score distribution is meaningless applied to scores in a
DIFFERENT distribution/scale. sdlib/crosspatient.py is responsible for
calling adapt_scores_per_patient() on BOTH sides of any threshold
decision -- the inner-validation ("training-fold") scores the threshold is
SELECTED from, and the held-out scores it is APPLIED to -- with the same
method and the same onboarding_minutes setting, so both live in the
same transformed space before a threshold ever compares them. See
sdlib/crosspatient.py (_train_threshold and evaluate_holdout) for
the exact call sites; this module only provides the (label-free) mechanism,
never decides which score populations it is allowed to see. Label-free is not
causal: the unsupervised arm fits each patient's transform on that patient's
whole score vector, future included (transductive; audit K-09 / Gemini F-06).
"""

from __future__ import annotations

import logging
from typing import Dict, Optional, Tuple

import numpy as np

logger = logging.getLogger("sdlib.score_adapt")

VALID_METHODS = ("none", "zscore", "quantile")

_EPS = 1e-12


def _fit_zscore(scores: np.ndarray) -> Dict[str, float]:
    scores = np.asarray(scores, dtype=np.float64)
    if scores.size == 0:
        return {"mean": 0.0, "std": 1.0}
    mu = float(np.mean(scores))
    sigma = float(np.std(scores))
    if not np.isfinite(sigma) or sigma < _EPS:
        sigma = 1.0
    return {"mean": mu, "std": sigma}


def _apply_zscore(scores: np.ndarray, params: Dict[str, float]) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float64)
    out = (scores - params["mean"]) / params["std"]
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def _fit_quantile(scores: np.ndarray) -> Dict[str, np.ndarray]:
    ref = np.sort(np.asarray(scores, dtype=np.float64))
    return {"ref_sorted": ref}


def _apply_quantile(scores: np.ndarray, params: Dict[str, np.ndarray]) -> np.ndarray:
    ref = params["ref_sorted"]
    scores = np.asarray(scores, dtype=np.float64)
    n = ref.size
    if n == 0:
        return np.zeros_like(scores)
    lo = np.searchsorted(ref, scores, side="left")
    hi = np.searchsorted(ref, scores, side="right")
    rank = (lo.astype(np.float64) + hi.astype(np.float64)) / 2.0
    return rank / float(n)


def fit_transform_params(scores: np.ndarray, method: str):
    if method == "none":
        return None
    if method == "zscore":
        return _fit_zscore(scores)
    if method == "quantile":
        return _fit_quantile(scores)
    raise ValueError("unknown crosspatient.score_adapt method: %r" % (method,))


def apply_transform(scores: np.ndarray, params, method: str) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float64)
    if method == "none":
        return scores
    if method == "zscore":
        return _apply_zscore(scores, params)
    if method == "quantile":
        return _apply_quantile(scores, params)
    raise ValueError("unknown crosspatient.score_adapt method: %r" % (method,))


def self_normalize(scores: np.ndarray, method: str) -> np.ndarray:
    if method == "none" or np.asarray(scores).size == 0:
        return np.asarray(scores, dtype=np.float64)
    params = fit_transform_params(scores, method)
    return apply_transform(scores, params, method)


def leading_window_mask(patient_id: np.ndarray, step_seconds: float,
                        minutes: float) -> np.ndarray:
    pid = np.asarray(patient_id).astype(str)
    n = pid.shape[0]
    mask = np.zeros(n, dtype=bool)
    if minutes is None or minutes <= 0 or n == 0:
        return mask
    step_seconds = float(step_seconds) if step_seconds else 1.0
    win_needed = max(1, int(np.ceil((float(minutes) * 60.0) / max(step_seconds, 1e-9))))
    for p in np.unique(pid):
        idx = np.where(pid == p)[0]
        mask[idx[:win_needed]] = True
    return mask


def adapt_scores_per_patient(
    scores: np.ndarray, patient_id: np.ndarray, method: str, *,
    onboarding_minutes: float = 0.0,
    step_seconds: Optional[float] = None,
    y: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Dict]:
    scores = np.asarray(scores, dtype=np.float64)
    pid = np.asarray(patient_id).astype(str)
    assert scores.shape[0] == pid.shape[0], (
        "scores (%d) and patient_id (%d) must be row-aligned"
        % (scores.shape[0], pid.shape[0]))

    if method == "none":
        return scores, {"arm": "none", "score_adapt": "none"}

    out = np.empty_like(scores)

    if onboarding_minutes and onboarding_minutes > 0:
        if y is None:
            raise ValueError(
                "adapt_scores_per_patient: onboarding_minutes > 0 requires y "
                "(the declared leading window must be restricted to interictal "
                "rows); this is the semi-supervised arm and must be called "
                "explicitly with labels, never implicitly.")
        y = np.asarray(y).astype(int)
        assert y.shape[0] == scores.shape[0], "y must be row-aligned with scores"
        onboard_mask = leading_window_mask(pid, step_seconds, onboarding_minutes) & (y == 0)
        fallback_patients = []
        for p in np.unique(pid):
            pm = pid == p
            sub_mask = pm & onboard_mask
            if sub_mask.sum() == 0:
                fallback_patients.append(str(p))
                out[pm] = self_normalize(scores[pm], method)
                continue
            params = fit_transform_params(scores[sub_mask], method)
            out[pm] = apply_transform(scores[pm], params, method)
        info = {
            "arm": "onboarding",
            "score_adapt": method,
            "onboarding_minutes": float(onboarding_minutes),
            "onboarding_n_windows_total": int(onboard_mask.sum()),
            "fallback_patients": ",".join(fallback_patients),
        }
        return out, info

    for p in np.unique(pid):
        pm = pid == p
        out[pm] = self_normalize(scores[pm], method)
    info = {"arm": "unsupervised", "score_adapt": method}
    return out, info
