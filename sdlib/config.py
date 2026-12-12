"""Configuration loading and merging.

The shipped defaults below mirror ``config.yaml``.  ``load_config`` returns a
plain nested ``dict``; a user-supplied YAML file is deep-merged on top of the
defaults so partial configs are fine.
"""
from __future__ import annotations

import copy
import os
from typing import Any, Dict, Optional

try:
    import yaml
except ImportError as exc:  # pragma: no cover
    raise ImportError("PyYAML is required. Install with `pip install pyyaml`.") from exc


DEFAULT_CONFIG: Dict[str, Any] = {
    "data_root": "..",
    "output_dir": "./outputs",
    "preprocessing": {
        "l_freq": 1.0,
        "h_freq": 50.0,
        "notch_freq": 60.0,
        "to_microvolts": True,
    },
    "channels": {
        "use_canonical": True,
        "min_required": 18,
    },
    "windowing": {
        "window_seconds": 4.0,
        "overlap": 0.5,
        "label_overlap_threshold": 0.5,
    },
    "features": {
        "bands": {
            "delta": [0.5, 4.0],
            "theta": [4.0, 8.0],
            "alpha": [8.0, 13.0],
            "beta": [13.0, 30.0],
            "gamma": [30.0, 50.0],
        },
        # Append pairwise cross-channel correlation features (spatial spread).
        # Lives in the features block so config_signature changes when toggled.
        "inter_channel": False,
    },
    "model": {
        "type": "hist_gb",
        "random_state": 42,
        "compute_permutation_importance": False,
        # Probability calibration so scores are comparable across patients.
        "calibrate": False,
        "calibration": {
            # method: oof_isotonic | oof_sigmoid | sklearn_cv
            #   oof_*    : fit ONE non-refitting map on the pooled out-of-fold
            #              scores in train_patient (does NOT starve positive-poor
            #              folds; preferred for the hard tail).
            #   sklearn_cv: legacy CalibratedClassifierCV wrapper (refits per fold);
            #              inner method = sklearn_cv_method below.
            # Backward-compat: "isotonic"/"sigmoid" are treated as sklearn_cv with
            # that inner method (preserves the old Phase-2 behavior exactly).
            "method": "oof_isotonic",
            "sklearn_cv_method": "isotonic",  # inner method when method == sklearn_cv
            "cv": 3,               # inner StratifiedKFold folds (sklearn_cv path only)
        },
        "hist_gb": {
            "max_iter": 300,
            "learning_rate": 0.08,
            "max_leaf_nodes": 31,
            "l2_regularization": 1.0,
        },
        "random_forest": {
            "n_estimators": 400,
            "max_depth": None,
        },
        "svm": {
            "C": 1.0,
            "gamma": "scale",
        },
    },
    "evaluation": {
        "n_splits": 5,
        "decision_threshold": 0.5,
        "threshold_strategy": "event_sensitivity",
        "target_sensitivity": 0.90,
        "target_event_sensitivity": 1.0,
        # SzCORE-convention event scoring (Dan et al., Epilepsia 2024, PMID
        # 39292446). Purely additive: these knobs move ONLY the szcore_* metric
        # keys, never the raw any-overlap/TAES ones. See sdlib/evaluate.py's
        # SzCORE section for the semantics and documented deviations.
        "szcore": {
            "preictal_tolerance_sec": 30,   # alarm may precede annotated onset
            "postictal_tolerance_sec": 60,  # alarm may trail annotated offset
            "merge_gap_sec": 90,            # predicted events < this apart = one alarm
            "split_max_sec": 300,           # longer predictions are cut into units
        },
    },
    "postprocess": {
        "smoothing_window": 3,
        "k_of_n": [3, 5],
        "min_event_seconds": 6.0,
        "merge_gap_seconds": 4.0,
    },
    # Seizure PREDICTION label layer (sdlib/prediction.py). Relabels the cached
    # windows as preictal/interictal instead of ictal/non-ictal. Does NOT affect
    # config_signature, so existing feature caches stay valid.
    "prediction": {
        # Seizure prediction horizon: gap between alarm and the occurrence period.
        # A seizure inside the SPH does not count as predicted (intervention time).
        "sph_minutes": 5.0,
        # Seizure occurrence period: preictal windows are [onset-SPH-SOP, onset-SPH).
        "sop_minutes": 30.0,
        # Time after a seizure ends that is never interictal (slowed/suppressed EEG
        # is trivially separable and would teach the model "a seizure just happened").
        "postictal_exclusion_minutes": 30.0,
        # A seizure is a prediction target only if this much seizure-free time
        # precedes it; otherwise "prediction" is detection of the previous seizure.
        "lead_gap_hours": 4.0,
        # Inter-file gap treated as continuous recording rather than a monitoring
        # break. CHB-MIT segments continuous monitoring into ~1 h files whose clocks
        # restart a few seconds later (median 7 s; 507/641 cohort gaps < 60 s), so 0
        # here would cap every contiguous run at one hour. Counts are stable across
        # 60-600 s; below ~30 s they fall off a cliff. See reports/ for sensitivity.
        "max_contiguity_gap_seconds": 60.0,
    },
    "runtime": {
        "n_jobs": -1,
        "limit_files": None,
        "cache_features": True,
    },
    # Cross-patient leave-one-patient-out (LOPO) generalization (Phase 4).
    # For each held-out patient, pool the cached windows of ALL OTHER patients,
    # train one model, and test on the held-out patient. The held-out patient
    # never contributes a single training window (case level: chb21 is chb01's
    # patient, so the folds are not subject-disjoint; audit K-08). Subject
    # normalization (z-score): with the default normalize_scope "per_patient" the
    # held-out patient is standardised with statistics of its OWN whole recording
    # (transductive, not causal; audit K-09, corrected 2026-12-04, see
    # reports/ERRATA_2026-12-04.md, E10). Only "global" fits on training data.
    "crosspatient": {
        # Per-feature z-score to reduce inter-patient distribution shift.
        # See normalize_scope below for which data each statistic comes from.
        "normalize": True,
        # Granularity at which normalization stats are computed/applied:
        #   "global"        - one mean/std over all training windows; applied
        #                     to the held-out patient as a whole.
        #   "per_patient"   - z-score each patient with its OWN mean/std (fit on
        #                     train patients individually; the held-out patient is
        #                     standardized by its own stats). Removes per-subject
        #                     offset/scale without ever using held-out labels,
        #                     but uses the held-out patient's whole recording,
        #                     future included (transductive; audit K-09).
        "normalize_scope": "per_patient",
        # Threshold strategy for the held-out fold. Defaults to reusing the
        # evaluation block's strategy so cross-patient lines up with the
        # patient-specific tables; override here if desired.
        "threshold_strategy": None,
        # WHERE the operating-point (decision) threshold is selected from. This
        # is the cross-patient leakage boundary for OPERATING-POINT metrics
        # (event sensitivity, event-FA/h, latency, window sensitivity/specificity
        # at threshold). PR-AUC / ROC-AUC are threshold-free and unaffected.
        #   "train"   - (DEFAULT, leakage-free) tune the threshold using ONLY the
        #               training patients. An inner validation patient is split
        #               OUT of the training pool, an inner model is trained on the
        #               remaining training patients, and the threshold is selected
        #               on the inner validation patient's OUT-OF-SAMPLE scores.
        #               The held-out patient's labels/scores never influence it.
        #   "holdout" - ORACLE UPPER BOUND: tune the threshold on the held-out
        #               patient's own scores/labels. This LEAKS the test labels and
        #               is dishonestly optimistic (event-sensitivity ~ 1.0); kept
        #               only for the honest-vs-oracle comparison, never the headline.
        #   "fixed"   - use ``fixed_threshold`` (crosspatient.fixed_threshold, or
        #               evaluation.decision_threshold when null). Leakage-free.
        "threshold_source": "train",
        # Fixed operating threshold for threshold_source == "fixed". null = reuse
        # evaluation.decision_threshold.
        "fixed_threshold": None,
        # Number of inner validation patients used for threshold_source == "train".
        # Each is split out of the training pool in turn, scored out-of-sample by a
        # model trained on the OTHER training patients, and their scores pooled to
        # select one threshold. 1 keeps compute bounded (one extra fit per fold);
        # raise for a more stable estimate at proportional extra cost.
        "inner_val_patients": 1,
        # Always also record the holdout-oracle operating point alongside the
        # leakage-free one (fields prefixed ``oracle_``) so a single run shows the
        # honest-vs-oracle gap. Set false to skip the extra oracle bookkeeping.
        "record_oracle": True,
        # Sort pooled training patients for deterministic pooling order.
        "sort_patients": True,
        # Directory of per-patient feature caches to pool from. null = use
        # <output_dir>/cache. Set this to pool a shared cache (e.g. outputs/cache)
        # while writing LOPO results into a separate --output-dir.
        "cache_dir": None,
        # MEMORY/PERF: disable HistGradientBoostingClassifier's internal
        # early-stopping validation split for the (large) cross-patient pool fit.
        # When True (default) we set early_stopping=False before fitting on the
        # pool, removing fit()'s internal train_test_split + float64 validation
        # copy (multi-GiB on ~1.5M x 432 windows; OOMs with concurrent workers).
        # max_iter is fixed with l2 regularization, so the full schedule is fine
        # without an internal early-stop split. Applies to the cross-patient path
        # ONLY and never to other estimator types (guarded by set_params support).
        "disable_early_stopping": True,
        # Persist per-window scores/labels/times/groups/threshold for the held-out
        # fold as ``scores.npz`` next to ``metrics.json``. Purely additive (never
        # changes an existing metrics.json key) and needed so offline analyses
        # (e.g. tools/analyze_prediction_chance.py, the alarm-time surrogate test)
        # can reconstruct alarms under ANY postprocess setting without a re-run.
        "persist_scores": True,
        # --- Test-time per-subject score adaptation (Milestone 4 / WS A) -------
        # Rescales the held-out patient's predicted scores to a comparable range
        # using ONLY that patient's own scores, so the training-derived operating
        # threshold (selected in the SAME rescaled space -- see
        # sdlib/score_adapt.py and sdlib/crosspatient.py's _train_threshold /
        # evaluate_holdout) transfers instead of firing on the raw-probability
        # mismatch that drives the honest-vs-oracle FA/h gap.
        #   "none"     - (DEFAULT) identity; must reproduce the pre-WS-A baseline
        #                exactly.
        #   "zscore"   - each subject's own (score - mean) / std.
        #   "quantile" - each subject's own empirical-CDF rank transform (a pure
        #                monotone rank transform -- cannot move ROC-AUC/PR-AUC).
        "score_adapt": "none",
        # Semi-supervised onboarding arm (separate from the unsupervised
        # score_adapt arm above -- see sdlib/score_adapt.py module docstring).
        # 0 (default) = off / unsupervised only. When > 0, the per-subject
        # score_adapt transform is fit on only the DECLARED LEADING
        # `onboarding_minutes` of the held-out patient's chronological windows,
        # restricted to that patient's own interictal (non-seizure) windows --
        # never sampled from elsewhere in the recording. This is NOT zero-data
        # and is reported as a distinct arm (metrics record which arm produced
        # the operating point); never conflate with the unsupervised numbers.
        "onboarding_minutes": 0,
    },
    # [code-review archive] A configuration block for a data set that is not
    # part of this archive was removed here by the archive builder. No other
    # line of this file differs from the source commit.
    # Prediction chance statistics -- tools/analyze_prediction_chance.py +
    # sdlib/chance_exact.py. Read ONLY by that tool; not part of
    # config_signature(), so adding this block invalidates no feature cache.
    # Kept OUT of the "prediction" block on purpose: that block is copied
    # verbatim into cache manifests.
    "prediction_chance": {
        # Significance level for the per-fold / pooled "above chance" flags.
        "alpha": 0.05,
        # Records that are the SAME SUBJECT under another name: {record: subject}.
        # chb21 is a later admission of the chb01 child. A fold's circadian
        # benchmark never trains on another record of its own subject, and the
        # pooled test is also reported with such folds removed. Must agree
        # with research/protocol.json split.subject_aliases (a test checks).
        # Deep-merged with user YAML: to switch an alias off, map the record
        # to null rather than deleting the key.
        "subject_aliases": {"chb21": "chb01"},
        # Candidate periods (hours) for the periodic-clock benchmark. The
        # reported p is the LARGEST over these (strongest clock), not the least.
        "periodic_hours": [1, 2, 4, 6, 8, 12, 24],
        # Hour-of-day bins for the circadian benchmark and the number of
        # random-hour schedules it is compared with.
        "circadian_bins": 24,
        "circadian_surrogates": 1000,
        # Monte-Carlo scored-time surrogate. A CROSS-CHECK of the exact shift
        # distribution only (never the reported p): the tool exits non-zero if
        # the two differ by more than z_tolerance binomial standard errors.
        "mc_crosscheck": {
            "n_surrogates": 2000,
            "z_tolerance": 5.0,
        },
        # Base RNG seed (Monte-Carlo cross-check uses the independent stream
        # [seed, fold_index]; the circadian random-hour draws use seed).
        "seed": 42,
    },
    # P0 positive-control chance analysis (Kaggle AES 2014) --
    # tools/analyze_positive_control_chance.py +
    # sdlib.chance.hour_label_permutation_test. Pre-segmented corpora ship no
    # wall clock/continuity, so the alarm-time surrogate battery
    # (tools/analyze_prediction_chance.py) is structurally inapplicable there;
    # the replacement null permutes preictal/interictal labels across SOURCE
    # HOURS within subject with the alarm burden fixed. Read ONLY by that
    # tool; not part of config_signature(), so adding this block invalidates
    # no feature cache.
    "positive_control": {
        "chance": {
            # Number of hour-label permutations per subject.
            "n_perm": 10000,
            # Base RNG seed; each subject gets the independent stream
            # [seed, subject_index] (see pool_hour_label_permutation's
            # independence requirement).
            "seed": 42,
        },
    },
}


def _deep_update(base: Dict[str, Any], upd: Dict[str, Any]) -> Dict[str, Any]:
    for key, val in upd.items():
        if isinstance(val, dict) and isinstance(base.get(key), dict):
            base[key] = _deep_update(base[key], val)
        else:
            base[key] = val
    return base


def load_config(path: Optional[str] = None) -> Dict[str, Any]:
    """Return the default config, deep-merged with the YAML file at ``path`` (if any)."""
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if path:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Config file not found: {path}")
        with open(path, "r", encoding="utf-8") as fh:
            user = yaml.safe_load(fh) or {}
        cfg = _deep_update(cfg, user)
    return cfg


def config_signature(cfg: Dict[str, Any]) -> str:
    """A short hash of the parts of the config that affect feature values.

    Used to invalidate the feature cache when preprocessing/windowing/features change.
    """
    import hashlib
    import json

    relevant = {
        "preprocessing": cfg["preprocessing"],
        "channels": cfg["channels"],
        "windowing": cfg["windowing"],
        "features": cfg["features"],
    }
    blob = json.dumps(relevant, sort_keys=True).encode("utf-8")
    return hashlib.sha1(blob).hexdigest()[:12]
