"""Per-patient training, leakage-safe cross-validation, and final model export.

Pipeline for one patient:

1. Build the windowed feature dataset (``dataset.build_patient_dataset``).
2. Run ``StratifiedGroupKFold`` CV with **groups = source EDF file**, so windows
   from a given recording never appear in both train and test (this is the key
   to an honest estimate - adjacent windows are highly correlated).  The number
   of folds is automatically reduced for patients with few seizure recordings.
3. Pool the out-of-fold predictions and compute metrics once over the pool
   (more stable AUC/AP than averaging tiny per-fold values).
4. Refit a final model on *all* of the patient's data and serialize it together
   with the feature names and config, ready for deployment / inference.

Outputs per patient (under ``output_dir/<patient>/``):
    metrics.json, oof_predictions.csv, curves.png, feature_importance.csv (+png),
    model.joblib (or model.pkl).
"""
from __future__ import annotations

import json
import logging
import os
from typing import Dict, Optional

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_sample_weight

from .dataset import build_patient_dataset
from .evaluate import (
    compute_metrics,
    match_events,
    plot_curves,
    select_threshold,
    select_threshold_event,
    summarize_event_counts,
    szcore_add,
    szcore_counts,
    taes_counts,
    warning_seconds,
)
from .model import build_model, calibration_method, fit_oof_calibrator, get_feature_importances
from .postprocess import merge_events, scores_to_events

logger = logging.getLogger("sdlib.train")


def _save_model(obj: Dict, out_dir: str) -> str:
    try:
        import joblib
        path = os.path.join(out_dir, "model.joblib")
        joblib.dump(obj, path)
        return path
    except Exception:
        import pickle
        path = os.path.join(out_dir, "model.pkl")
        with open(path, "wb") as fh:
            pickle.dump(obj, fh)
        return path


def _positive_index(estimator) -> int:
    classes = list(estimator.classes_)
    return classes.index(1) if 1 in classes else len(classes) - 1


def _fit(estimator, needs_sw: bool, X, y):
    if needs_sw:
        sw = compute_sample_weight(class_weight="balanced", y=y)
        estimator.fit(X, y, sample_weight=sw)
    else:
        estimator.fit(X, y)
    return estimator


def _event_level_metrics(ds, oof: np.ndarray, threshold: float, cfg: Dict) -> Dict:
    """Post-process out-of-fold scores into events and score them per patient.

    For each recording (group) the finite-score windows are post-processed
    (smoothing -> threshold -> k-of-n gate -> merge) into predicted events; the
    annotated seizures are taken as the runs of consecutive positive-label
    windows in that recording.  Per-recording matches are accumulated and
    summarized once over the patient.  Matching is always within a recording -
    predictions in one EDF are never matched to seizures in another.
    """
    pp = cfg.get("postprocess", {})
    smoothing = int(pp.get("smoothing_window", 1))
    kn = pp.get("k_of_n")
    k, n = (int(kn[0]), int(kn[1])) if kn else (1, 1)
    min_event = float(pp.get("min_event_seconds", 0.0))
    merge_gap = float(pp.get("merge_gap_seconds", 0.0))

    finite = np.isfinite(oof)
    tot_true = tot_det = tot_pred = tot_fa = 0
    latencies: list = []
    tot_seconds = 0.0
    tot_taes_tp = tot_taes_fp = tot_warn_s = 0.0
    sz_counts = None  # SzCORE counts, accumulated per recording (additive block)
    for g in dict.fromkeys(ds.groups.tolist()):  # recordings, first-appearance order
        idx = np.where((ds.groups == g) & finite)[0]
        if idx.size == 0:
            continue
        order = idx[np.argsort(ds.window_times[idx, 0])]
        sc = oof[order].astype(float)
        wt = np.asarray(ds.window_times[order], dtype=float)
        yt = np.asarray(ds.y[order]).astype(int)

        pred_ev = scores_to_events(sc, wt, threshold, smoothing, k, n, min_event, merge_gap)
        true_ev = merge_events(yt == 1, wt)  # annotated seizures at window resolution
        n_det, n_fa, lat = match_events(pred_ev, true_ev)
        tp_g, fp_g = taes_counts(pred_ev, true_ev)

        tot_true += len(true_ev)
        tot_det += n_det
        tot_pred += len(pred_ev)
        tot_fa += n_fa
        latencies += lat
        tot_seconds += float(wt[:, 1].max())
        tot_taes_tp += tp_g
        tot_taes_fp += fp_g
        tot_warn_s += warning_seconds(pred_ev)
        sz_counts = szcore_add(sz_counts, szcore_counts(pred_ev, true_ev, cfg))

    return summarize_event_counts(tot_true, tot_det, tot_pred, tot_fa,
                                  latencies, tot_seconds / 3600.0,
                                  taes_tp=tot_taes_tp, taes_fp=tot_taes_fp,
                                  warning_s=tot_warn_s, szcore=sz_counts)


def train_patient(data_root: str, patient: str, cfg: Dict) -> Optional[Dict]:
    """Train + evaluate one patient. Returns a summary dict (or None if unusable)."""
    out_dir = os.path.join(cfg["output_dir"], patient)
    os.makedirs(out_dir, exist_ok=True)

    ds = build_patient_dataset(data_root, patient, cfg)
    if ds is None:
        return None

    n_pos = int(ds.y.sum())
    n_seizure_files = ds.n_seizure_files
    logger.info("%s: %d windows (%d seizure, %d files, %d seizure files)",
                patient, len(ds.y), n_pos, ds.n_files_used, n_seizure_files)

    if n_pos == 0:
        logger.warning("%s has no seizure windows; skipping.", patient)
        return {"patient": patient, "status": "no_seizures",
                "n_windows": int(len(ds.y)), "n_seizure": 0}

    # ---- Cross-validation (leakage-safe, grouped by recording) ----------------
    requested = int(cfg["evaluation"]["n_splits"])
    n_groups = len(set(ds.groups))
    n_splits = max(2, min(requested, n_seizure_files, n_groups))

    oof = np.full(len(ds.y), np.nan, dtype=float)
    fold_used = 0
    if n_seizure_files < 2:
        logger.warning("%s: only %d seizure recording(s); grouped CV is degenerate, "
                       "skipping CV and reporting training-only model.",
                       patient, n_seizure_files)
    else:
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True,
                                    random_state=cfg["model"]["random_state"])
        for tr, te in sgkf.split(ds.X, ds.y, ds.groups):
            if len(np.unique(ds.y[tr])) < 2:
                # Degenerate train fold (no positives to learn from) -> leave OOF NaN.
                continue
            clf, needs_sw = build_model(cfg)
            _fit(clf, needs_sw, ds.X[tr], ds.y[tr])
            pos = _positive_index(clf)
            oof[te] = clf.predict_proba(ds.X[te])[:, pos]
            fold_used += 1

    # ---- Non-refitting OOF calibration (applied before threshold selection) ---
    # When model.calibrate is on and the method is an OOF map (oof_isotonic /
    # oof_sigmoid), the per-fold models stayed RAW (see model._maybe_calibrate);
    # here we fit ONE calibration map on the pooled finite OOF scores vs labels
    # and replace those finite OOF values with their calibrated versions. NaNs
    # stay NaN. Thresholds + window/event metrics below are therefore computed on
    # calibrated OOF scores. Leakage basis documented in fit_oof_calibrator.
    if cfg["model"].get("calibrate", False) and calibration_method(cfg) in (
            "oof_isotonic", "oof_sigmoid"):
        cal_finite = np.isfinite(oof)
        if cal_finite.any():
            cal_fn = fit_oof_calibrator(oof[cal_finite], ds.y[cal_finite],
                                        calibration_method(cfg))
            if cal_fn is not None:
                oof[cal_finite] = cal_fn(oof[cal_finite])
                logger.info("%s: applied %s OOF calibration to %d finite scores",
                            patient, calibration_method(cfg), int(cal_finite.sum()))

    step_seconds = ds.step_seconds
    if np.isfinite(oof).any():
        ev = cfg["evaluation"]
        strategy = ev.get("threshold_strategy", "fixed")
        if strategy == "event_sensitivity":
            # Event-aware selector needs per-recording context; tunes to event
            # (not window) sensitivity on the OOF pool - the same scores the
            # metrics below are reported on, so the reported operating point is
            # in-sample (audit K-01; see reports/ERRATA_2026-12-04.md, E01).
            threshold, thr_info = select_threshold_event(
                ds.y, oof, ds.window_times, ds.groups, cfg.get("postprocess", {}),
                target_event_sensitivity=ev.get("target_event_sensitivity", 1.0),
                fixed_threshold=ev["decision_threshold"],
            )
        else:
            threshold, thr_info = select_threshold(
                ds.y, oof,
                strategy=strategy,
                target_sensitivity=ev.get("target_sensitivity", 0.90),
                fixed_threshold=ev["decision_threshold"],
            )
        metrics = compute_metrics(ds.y, oof, threshold, step_seconds)
        metrics.update(thr_info)
        metrics.update(_event_level_metrics(ds, oof, threshold, cfg))
        plot_curves(ds.y, oof, f"{patient} (out-of-fold)", os.path.join(out_dir, "curves.png"))
        # Persist out-of-fold predictions for downstream analysis.
        import csv
        with open(os.path.join(out_dir, "oof_predictions.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["file", "start_s", "end_s", "y_true", "score"])
            for i in range(len(ds.y)):
                if np.isnan(oof[i]):
                    continue
                w.writerow([ds.groups[i], f"{ds.window_times[i,0]:.2f}",
                            f"{ds.window_times[i,1]:.2f}", int(ds.y[i]), f"{oof[i]:.6f}"])
    else:
        metrics = {"note": "no out-of-fold predictions (insufficient seizure recordings)"}

    # ---- Final model on all data ---------------------------------------------
    final, needs_sw = build_model(cfg)
    _fit(final, needs_sw, ds.X, ds.y)
    model_blob = {
        "model": final,
        "feature_names": ds.feature_names,
        "config": cfg,
        "patient": patient,
        "n_seizure_windows": n_pos,
        "n_windows": int(len(ds.y)),
    }
    model_path = _save_model(model_blob, out_dir)

    # ---- Feature importance (if available) -----------------------------------
    _save_feature_importance(final, ds, cfg, out_dir)

    summary = {
        "patient": patient,
        "status": "ok",
        "n_windows": int(len(ds.y)),
        "n_seizure": n_pos,
        "n_files_used": ds.n_files_used,
        "n_files_skipped": ds.n_files_skipped,
        "n_seizure_files": n_seizure_files,
        "n_splits_used": fold_used,
        "model_path": model_path,
        **{k: v for k, v in metrics.items()},
    }
    with open(os.path.join(out_dir, "metrics.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    return summary


def _save_feature_importance(estimator, ds, cfg: Dict, out_dir: str) -> None:
    importances = get_feature_importances(estimator)
    if importances is None and cfg["model"].get("compute_permutation_importance", False):
        try:
            from sklearn.inspection import permutation_importance
            # Use a capped subsample for speed.
            n = min(4000, len(ds.y))
            idx = np.random.RandomState(0).choice(len(ds.y), n, replace=False)
            r = permutation_importance(estimator, ds.X[idx], ds.y[idx],
                                       n_repeats=5, random_state=0,
                                       n_jobs=cfg["runtime"].get("n_jobs", -1))
            importances = r.importances_mean
        except Exception as exc:  # pragma: no cover
            logger.info("Permutation importance failed: %s", exc)
            importances = None
    if importances is None:
        return

    order = np.argsort(importances)[::-1]
    names = ds.feature_names
    import csv
    with open(os.path.join(out_dir, "feature_importance.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["feature", "importance"])
        for i in order:
            w.writerow([names[i], f"{importances[i]:.6f}"])

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        top = order[:25][::-1]
        fig, ax = plt.subplots(figsize=(8, 7))
        ax.barh([names[i] for i in top], [importances[i] for i in top])
        ax.set_title(f"{ds.patient}: top feature importances")
        ax.set_xlabel("importance")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "feature_importance.png"), dpi=120)
        plt.close(fig)
    except Exception:  # pragma: no cover
        pass
