"""Cross-patient leave-one-patient-out (LOPO) generalization  (Phase 4 / Workstream B).

The patient-specific CHB-MIT baseline is saturated. The honest, unsaturated and
publishable setting is *cross-patient* generalization: evaluate a model on a
patient whose data it never trained on.

For each held-out patient this module:

1. Pools the CACHED feature matrices of ALL OTHER patients
   (outputs/cache/<patient>__<sig>.npz via dataset.pool_patient_datasets).
   Features are never recomputed and no raw EDF is ever loaded here. The held-out
   patient contributes ZERO training windows (see the holdout-exclusion line
   flagged below). This holds per case, not per subject: chb21 is a later
   recording of chb01's patient, so the folds are not subject-disjoint (audit
   K-08).
2. Optionally subject-normalizes (z-scores) the features. With scope "global"
   the statistics come from the training pool; with the default scope
   "per_patient" every subject, the held-out one included, is standardised with
   its own whole-recording statistics, so the held-out patient's normalisation
   uses its entire recording, future included (transductive, not causal; audit
   K-09, corrected 2026-12-04, see reports/ERRATA_2026-12-04.md, E10). The
   held-out patient never contributes to a statistic applied to the training
   pool.
3. Trains ONE model (model.build_model, reused) on the pooled training patients.
4. Scores the held-out patient and runs the SAME event pipeline as the
   patient-specific path. The decision threshold (operating point) is selected
   LEAKAGE-FREE: by default (crosspatient.threshold_source == "train") it is tuned
   on an inner validation patient split out of the TRAINING pool only - the
   held-out patient's labels never influence it. That inner model is fit and
   scored in the SAME (normalized) feature space as the deployed model, so the
   selected operating point transfers to the scores it is applied to. PR-AUC /
   ROC-AUC are
   threshold-free and so are honest regardless. Returns the SAME metrics-dict
   shape as train.train_patient so the cohort table lines up; the held-out-tuned
   ORACLE operating point is recorded alongside (oracle_* fields) for the
   honest-vs-oracle comparison.

Outputs per held-out patient under <output_dir>/<patient>/metrics.json plus a
cohort <output_dir>/summary.csv / summary.md (and a cohort-mean row).
"""
from __future__ import annotations

import json
import logging
import os
from typing import Dict, List, Optional

import numpy as np

from .dataset import (
    cached_patients,
    load_cached_patient,
    normalize_train_holdout,
    pool_patient_datasets,
)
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
from .model import build_model
from .postprocess import merge_events, scores_to_events
from .score_adapt import adapt_scores_per_patient

logger = logging.getLogger("sdlib.crosspatient")


def _maybe_disable_early_stopping(estimator, cfg):
    """Turn OFF HistGB's internal early-stopping validation split for big pools.

    MEMORY: HistGradientBoostingClassifier defaults ``early_stopping="auto"``,
    which is ON for >10k samples. When ON, ``fit`` internally does a
    ``train_test_split`` on the FULL pooled X and materializes a float64 copy of
    the held-out validation chunk -- on the ~1.5M x 432 cross-patient pool that is
    a multi-GiB allocation that doubles peak memory (and OOMs with several
    concurrent fold workers). The cross-patient pool is large and ``max_iter`` is
    fixed (300) with l2 regularization, so iterating the full schedule without an
    internal early-stop split is fine. We therefore disable it for the
    cross-patient fit ONLY (this never touches model.py or the patient-specific
    path). Guarded so it is a no-op for estimators that don't support the param
    (RandomForest / SVM / Pipeline / CalibratedClassifierCV).

    Config-driven via ``crosspatient.disable_early_stopping`` (default True).
    """
    cp = cfg.get("crosspatient", {}) or {}
    if not cp.get("disable_early_stopping", True):
        return
    # Only HistGradientBoostingClassifier exposes ``early_stopping``; check the
    # tunable param set so we never crash on other estimators.
    try:
        if "early_stopping" in estimator.get_params(deep=False):
            estimator.set_params(early_stopping=False)
    except (ValueError, AttributeError, TypeError):
        # Estimator doesn't support it (pipeline / calibrated wrapper / RF / SVM).
        pass


def _fit(estimator, needs_sw, X, y, cfg=None):
    from sklearn.utils.class_weight import compute_sample_weight
    if cfg is not None:
        _maybe_disable_early_stopping(estimator, cfg)
    if needs_sw:
        sw = compute_sample_weight(class_weight="balanced", y=y)
        estimator.fit(X, y, sample_weight=sw)
    else:
        estimator.fit(X, y)
    return estimator


def _positive_index(estimator):
    classes = list(estimator.classes_)
    return classes.index(1) if 1 in classes else len(classes) - 1


def _event_level_metrics(groups, y, window_times, scores, threshold, cfg):
    """Event-level metrics for one patient at a fixed threshold.

    Same per-recording event pipeline as train._event_level_metrics: for each
    recording the time-ordered scores are post-processed into predicted events and
    matched against the annotated seizures (runs of positive-label windows).
    Matching is strictly within a recording. Reuses scores_to_events /
    merge_events / match_events.
    """
    pp = cfg.get("postprocess", {})
    smoothing = int(pp.get("smoothing_window", 1))
    kn = pp.get("k_of_n")
    k, n = (int(kn[0]), int(kn[1])) if kn else (1, 1)
    min_event = float(pp.get("min_event_seconds", 0.0))
    merge_gap = float(pp.get("merge_gap_seconds", 0.0))

    groups = np.asarray(groups)
    y = np.asarray(y).astype(int)
    window_times = np.asarray(window_times, dtype=float)
    scores = np.asarray(scores, dtype=float)

    finite = np.isfinite(scores)
    tot_true = tot_det = tot_pred = tot_fa = 0
    latencies = []
    tot_seconds = 0.0
    tot_taes_tp = tot_taes_fp = tot_warn_s = 0.0
    sz_counts = None  # SzCORE counts, accumulated per recording (additive block)
    for g in dict.fromkeys(groups.tolist()):
        idx = np.where((groups == g) & finite)[0]
        if idx.size == 0:
            continue
        order = idx[np.argsort(window_times[idx, 0])]
        sc = scores[order].astype(float)
        wt = np.asarray(window_times[order], dtype=float)
        yt = np.asarray(y[order]).astype(int)

        pred_ev = scores_to_events(sc, wt, threshold, smoothing, k, n, min_event, merge_gap)
        true_ev = merge_events(yt == 1, wt)
        n_det, n_fa, lat = match_events(pred_ev, true_ev)
        tp_g, fp_g = taes_counts(pred_ev, true_ev)

        tot_true += len(true_ev)
        tot_det += n_det
        tot_pred += len(pred_ev)
        tot_fa += n_fa
        latencies += lat
        # duration = span, not max(end): prediction caches hold ABSOLUTE window
        # times (detection caches are within-file, min start == 0, same value).
        tot_seconds += float(wt[:, 1].max() - wt[:, 0].min())
        tot_taes_tp += tp_g
        tot_taes_fp += fp_g
        tot_warn_s += warning_seconds(pred_ev)
        sz_counts = szcore_add(sz_counts, szcore_counts(pred_ev, true_ev, cfg))

    return summarize_event_counts(tot_true, tot_det, tot_pred, tot_fa,
                                  latencies, tot_seconds / 3600.0,
                                  taes_tp=tot_taes_tp, taes_fp=tot_taes_fp,
                                  warning_s=tot_warn_s, szcore=sz_counts)


def _select_threshold_from_scores(y, scores, window_times, groups, cfg):
    """Run the configured threshold selector on one (scores, labels) pool.

    Pure mechanism: it picks an operating point from WHATEVER scored windows it is
    handed. The CALLER is responsible for the leakage boundary - i.e. for never
    handing it the held-out patient's scores when threshold_source != "holdout".
    Reuses the same event-targeted / window selectors as the patient-specific path
    for comparability.
    """
    cp = cfg.get("crosspatient", {})
    ev = cfg["evaluation"]
    strategy = cp.get("threshold_strategy") or ev.get("threshold_strategy", "fixed")

    if strategy == "event_sensitivity":
        return select_threshold_event(
            y, scores, window_times, groups, cfg.get("postprocess", {}),
            target_event_sensitivity=ev.get("target_event_sensitivity", 1.0),
            fixed_threshold=ev["decision_threshold"],
        )
    return select_threshold(
        y, scores,
        strategy=strategy,
        target_sensitivity=ev.get("target_sensitivity", 0.90),
        fixed_threshold=ev["decision_threshold"],
    )


def _fixed_threshold(cfg):
    """Operating point for threshold_source == "fixed" (leakage-free)."""
    cp = cfg.get("crosspatient", {})
    ev = cfg["evaluation"]
    override = cp.get("fixed_threshold")
    thr = float(override) if override is not None else float(ev["decision_threshold"])
    return thr, {"threshold_strategy": "fixed",
                 "threshold": thr,
                 "threshold_tuned_for": "fixed"}


def _train_threshold(cfg, pool, holdout, X=None):
    """Select the operating threshold using ONLY the training patients (no leakage).

    ``X`` is the training-pool feature matrix in the SAME FEATURE SPACE as the
    deployed model - i.e. the NORMALIZED matrix when ``crosspatient.normalize``
    is on. It must be row-aligned with ``pool.y`` / ``pool.patient_id`` /
    ``pool.groups`` / ``pool.window_times`` (the normalizers are shape- and
    order-preserving, so it is). ``None`` means "use ``pool.X``", which is correct
    only when no normalization was applied.

    FEATURE-SPACE PARITY (correctness, not leakage): the threshold is an operating
    point on a *score distribution*, so the model that produces the scores it is
    selected from must live in the same feature space as the model it is applied
    to. Fitting the inner model on raw features while the deployed model is fit on
    normalized ones selects the threshold from a different score distribution and
    silently changes the realized false-alarm rate. Under
    ``normalize_scope="per_patient"`` (the default) the two spaces differ by a
    per-subject affine map that trees are NOT invariant to, so the mismatch is
    material; under ``"global"`` it is a single per-feature affine map that
    tree splits are invariant to, so it was benign there.

    Mechanism (documented for the report): the held-out patient gives ZERO data,
    including for threshold selection, so we cannot peek at its labels. We instead
    build an INNER validation split WITHIN the training pool, grouped by PATIENT:

      * pick ``inner_val_patients`` validation patient(s) from the training pool,
      * train an INNER model on the OTHER training patients (the validation
        patient(s) are excluded from this inner fit),
      * score the validation patient(s) OUT-OF-SAMPLE with that inner model,
      * select the threshold on those pooled out-of-sample validation scores.

    Out-of-sample (not in-sample) scores are used on purpose: HistGB overfits its
    training set, so in-sample positive scores bunch near 1.0 and would make
    event-targeted threshold selection degenerate (the same compression pathology
    seen with isotonic calibration). The inner validation patient is a true
    out-of-distribution subject, mirroring the outer LOPO setting, which makes the
    chosen threshold transfer honestly to the (unseen) held-out patient.

    Validation patients are chosen by descending positive-window count so the
    event-sensitivity selector has positives to tune on; patients with no
    seizures are skipped. Returns ``(threshold, info)``. ``info`` records exactly
    which training patients were used as the inner validation set, so the leakage
    boundary is inspectable. The held-out patient is NEVER in ``pool`` (asserted by
    the caller) and therefore can never be selected here.
    """
    cp = cfg.get("crosspatient", {})
    n_val = max(1, int(cp.get("inner_val_patients", 1)))

    if X is None:
        X = pool.X
    assert X.shape[0] == pool.y.shape[0], (
        "inner-threshold feature matrix (%d rows) is not row-aligned with the "
        "training pool labels (%d rows)" % (X.shape[0], pool.y.shape[0]))

    pid = np.asarray(pool.patient_id).astype(str)
    train_patients = list(pool.patients)

    # Defensive: the held-out patient must not be in the training pool at all.
    assert holdout not in set(pid.tolist()), \
        "LEAKAGE: held-out patient %s present when selecting train threshold" % holdout

    # Rank candidate validation patients by positive-window count (need positives
    # for event-targeted tuning); drop seizure-free patients.
    pos_by_patient = []
    for p in train_patients:
        npos = int(pool.y[pid == p].sum())
        if npos > 0:
            pos_by_patient.append((npos, p))
    pos_by_patient.sort(reverse=True)
    val_patients = [p for _, p in pos_by_patient[:n_val]]

    if not val_patients or len(train_patients) - len(val_patients) < 1:
        # Not enough structure for an inner split -> fall back to a fixed point.
        thr, info = _fixed_threshold(cfg)
        info["threshold_source_note"] = (
            "train requested but no usable inner validation patient; "
            "fell back to fixed threshold")
        info["inner_val_patients_used"] = ",".join(val_patients)
        return thr, info

    val_mask = np.isin(pid, val_patients)
    inner_train_mask = ~val_mask
    # The inner model never sees the inner validation patient(s).
    if len(np.unique(pool.y[inner_train_mask])) < 2:
        thr, info = _fixed_threshold(cfg)
        info["threshold_source_note"] = (
            "train requested but inner-train labels degenerate; fixed fallback")
        info["inner_val_patients_used"] = ",".join(val_patients)
        return thr, info

    inner_clf, needs_sw = build_model(cfg)
    # Fit/score in the DEPLOYED model's feature space (see FEATURE-SPACE PARITY).
    _fit(inner_clf, needs_sw, X[inner_train_mask], pool.y[inner_train_mask], cfg)
    pos = _positive_index(inner_clf)
    val_scores = inner_clf.predict_proba(X[val_mask])[:, pos]

    # SCORE-ADAPT TRAIN/HOLDOUT PARITY (Milestone 4 / WS A): the deployed model's
    # held-out scores are rescaled per-subject before the threshold is applied
    # to them (see evaluate_holdout's "Score adaptation" block). For the
    # threshold to mean the same thing there, THESE inner-validation-patient
    # scores -- the scores the threshold is SELECTED from -- must be rescaled
    # by the identical mechanism (same score_adapt method, same
    # onboarding_minutes) before selection, landing both sides in the same
    # transformed space. threshold_source == "fixed" never reaches this
    # function (it returns a raw constant via _fixed_threshold), so the guard
    # in evaluate_holdout that skips adaptation for "fixed" has no counterpart
    # to keep parity with here.
    cp_sa_method = cp.get("score_adapt", "none")
    cp_onboarding_minutes = float(cp.get("onboarding_minutes", 0) or 0.0)
    if cp_sa_method != "none":
        val_pid = pid[val_mask]
        if cp_onboarding_minutes > 0:
            val_scores, _ = adapt_scores_per_patient(
                val_scores, val_pid, cp_sa_method,
                onboarding_minutes=cp_onboarding_minutes,
                step_seconds=pool.step_seconds, y=pool.y[val_mask])
        else:
            val_scores, _ = adapt_scores_per_patient(val_scores, val_pid, cp_sa_method)

    thr, info = _select_threshold_from_scores(
        pool.y[val_mask], val_scores,
        pool.window_times[val_mask], pool.groups[val_mask], cfg)
    info["threshold_source"] = "train"
    info["inner_val_patients_used"] = ",".join(val_patients)
    info["n_inner_val_windows"] = int(val_mask.sum())
    info["n_inner_train_windows"] = int(inner_train_mask.sum())
    return thr, info


def evaluate_holdout(cfg, holdout, train_patients):
    """Run one LOPO fold: train on train_patients, test on holdout.

    Returns a summary dict with the SAME schema as train.train_patient (so the
    cohort table columns line up) plus a few cross-patient bookkeeping keys.
    """
    out_dir = os.path.join(cfg["output_dir"], holdout)
    os.makedirs(out_dir, exist_ok=True)

    ho = load_cached_patient(cfg, holdout)
    if ho is None:
        logger.warning("No cache for held-out patient %s; skipping fold.", holdout)
        return {"patient": holdout, "status": "no_cache"}

    # ---- LEAKAGE BOUNDARY (a): held-out patient excluded from the training pool.
    train_patients = [p for p in train_patients if p != holdout]
    if not train_patients:
        return {"patient": holdout, "status": "no_train_patients"}

    pool = pool_patient_datasets(cfg, train_patients)
    if pool is None:
        return {"patient": holdout, "status": "no_train_data"}
    # Defensive: prove the held-out patient is absent from the training pool.
    assert holdout not in set(pool.patient_id.tolist()), \
        "LEAKAGE: held-out patient %s found in training pool" % holdout
    # MEMORY: guarantee the big pooled matrix is float32 (it already is from the
    # cache, but assert/cast cheaply so a stray float64 cache can't OOM the fit).
    if pool.X.dtype != np.float32:
        pool.X = np.ascontiguousarray(pool.X, dtype=np.float32)
    ho.X = np.asarray(ho.X, dtype=np.float32)
    # Capture pool bookkeeping now: we free pool.X below for memory, after which
    # the ``n_windows`` property (reads pool.X.shape) would be unavailable.
    n_train_windows = int(pool.n_windows)
    pool_patients = list(pool.patients)

    n_pos_holdout = int(ho.y.sum())
    if n_pos_holdout == 0:
        logger.warning("%s held-out has no seizure windows; skipping.", holdout)
        return {"patient": holdout, "status": "no_seizures",
                "n_windows": int(len(ho.y)), "n_seizure": 0}
    if len(np.unique(pool.y)) < 2:
        return {"patient": holdout, "status": "degenerate_train_labels"}

    import gc

    # ---- Subject normalization (LEAKAGE BOUNDARY (b)) --------------------------
    # Only scope "global" fits on the training pool; the default "per_patient"
    # standardises the held-out patient with its own whole recording
    # (transductive; audit K-09, see reports/ERRATA_2026-12-04.md, E10).
    #
    # ORDERING: normalization -> main fit -> threshold selection. The inner
    # threshold model is fit on the SAME normalized matrix the deployed model was
    # fit on (X_train), never on the raw pool.X. An earlier revision fitted it on
    # pool.X to stay bit-compatible with pre-memory-fix results; that rationale is
    # superseded -- selecting an operating point from a raw-feature model's score
    # distribution and applying it to a normalized-feature model's scores is a
    # correctness bug (materially different FA rate under the default
    # normalize_scope="per_patient"). Correctness wins over bit-compatibility.
    cp = cfg.get("crosspatient", {})
    threshold_source = cp.get("threshold_source", "train")

    X_train, y_train = pool.X, pool.y
    X_ho = ho.X
    norm_info = {"normalize": False}
    if cp.get("normalize", True):
        scope = cp.get("normalize_scope", "per_patient")
        ho_pid = np.full(X_ho.shape[0], holdout, dtype=object)
        X_train, X_ho, norm_info = normalize_train_holdout(
            X_train, pool.patient_id, X_ho, ho_pid, scope=scope)
        norm_info = {"normalize": True, **norm_info}

    # MEMORY: nothing downstream needs the UN-normalized pool matrix any more --
    # the inner threshold model is now fit on X_train (the normalized matrix), so
    # pool.X is dead as soon as normalization produced its own copy. Dropping it
    # here leaves only ONE ~2.7 GB float32 training matrix (X_train) plus HistGB's
    # uint8 bins resident during the heavy main fit, for EVERY threshold_source
    # (strictly lower peak than the previous code, which held both matrices on the
    # "train" path). When normalize is off, X_train IS pool.X and is kept.
    if X_train is not pool.X:
        pool.X = None
        gc.collect()

    # ---- Train ONE model on the pooled training patients ---------------------
    clf, needs_sw = build_model(cfg)
    _fit(clf, needs_sw, X_train, y_train, cfg)
    pos = _positive_index(clf)
    scores = clf.predict_proba(X_ho)[:, pos]

    # ---- Test-time per-subject score adaptation (Milestone 4 / WS A) ----------
    # LEAKAGE BOUNDARY (c): rescale the held-out patient's scores to a
    # comparable range using ONLY that patient's own scores (unsupervised arm)
    # or the declared bounded leading interictal window (onboarding arm) -- see
    # sdlib/score_adapt.py's module docstring for the full mechanism. The two
    # arms below are TEXTUALLY SEPARATE calls: only the onboarding branch passes
    # `ho.y`, so the leakage boundary is visible by inspection, not by a runtime
    # flag threaded through a shared code path.
    sa_method = cp.get("score_adapt", "none")
    onboarding_minutes = float(cp.get("onboarding_minutes", 0) or 0.0)
    sa_meta = {"score_adapt": sa_method, "score_adapt_arm": "none",
               "onboarding_minutes_cfg": onboarding_minutes,
               "onboarding_minutes_used": 0.0}
    if sa_method != "none" and threshold_source == "fixed":
        # No training-fold score distribution exists to keep in parity with a
        # raw absolute constant (see score_adapt.py's parity note) -- skip
        # rather than silently produce a meaningless rescaled-vs-raw comparison.
        logger.warning(
            "%s: crosspatient.score_adapt=%r has no effect under "
            "threshold_source='fixed' (no score-distribution threshold to keep "
            "parity with); leaving scores unadapted.", holdout, sa_method)
    elif sa_method != "none":
        if onboarding_minutes > 0:
            # SEMI-SUPERVISED ONBOARDING ARM: uses ho.y, but ONLY to restrict the
            # fit to the declared leading interictal window (never past it).
            ho_pid = np.full(scores.shape[0], holdout, dtype=object)
            scores, sa_info = adapt_scores_per_patient(
                scores, ho_pid, sa_method,
                onboarding_minutes=onboarding_minutes,
                step_seconds=ho.step_seconds, y=ho.y)
            sa_meta.update({
                "score_adapt_arm": sa_info.get("arm"),
                "onboarding_minutes_used": onboarding_minutes,
                "onboarding_n_windows_total": sa_info.get("onboarding_n_windows_total"),
                "score_adapt_fallback_patients": sa_info.get("fallback_patients", ""),
            })
        else:
            # UNSUPERVISED ARM: no `y` argument at all -- see score_adapt.py.
            ho_pid = np.full(scores.shape[0], holdout, dtype=object)
            scores, sa_info = adapt_scores_per_patient(scores, ho_pid, sa_method)
            sa_meta["score_adapt_arm"] = sa_info.get("arm")

    # MEMORY: free the training matrix as soon as it is no longer needed; later
    # folds (same process) reuse the RAM. The "train" threshold source fits its
    # inner model on this SAME matrix (feature-space parity), so on that path the
    # free is deferred until just after the threshold step below.
    if threshold_source != "train":
        X_train = None
        y_train = None
        gc.collect()

    if threshold_source == "holdout":
        threshold, thr_info = _select_threshold_from_scores(
            ho.y, scores, ho.window_times, ho.groups, cfg)
        thr_info["threshold_source"] = "holdout_oracle"
        thr_info["threshold_source_note"] = (
            "ORACLE: operating point tuned on the held-out patient's own labels "
            "(test-set leakage); for honest-vs-oracle comparison only")
    elif threshold_source == "fixed":
        threshold, thr_info = _fixed_threshold(cfg)
        thr_info["threshold_source"] = "fixed"
    else:  # "train" (default)
        # Pass the NORMALIZED training matrix so the inner model that the
        # threshold is selected from lives in the deployed model's feature space.
        threshold, thr_info = _train_threshold(cfg, pool, holdout, X_train)

    # MEMORY: no training matrix is needed past this point.
    X_train = None
    y_train = None
    pool.X = None
    gc.collect()

    metrics = compute_metrics(ho.y, scores, threshold, ho.step_seconds)
    metrics.update(thr_info)
    metrics.update(_event_level_metrics(
        ho.groups, ho.y, ho.window_times, scores, threshold, cfg))
    # Record which score-adaptation arm (if any) produced this operating point
    # so a downstream table can never mix the unsupervised and onboarding
    # numbers by accident (see the "Score adaptation" block above).
    metrics.update(sa_meta)

    # ---- Oracle reference point (held-out-tuned), recorded ALONGSIDE ----------
    # Always also report the oracle operating point (unless threshold_source is
    # already "holdout", in which case the primary metrics ARE the oracle) so a
    # single run shows the honest-vs-oracle gap. oracle_* fields are bookkeeping
    # only and never the headline event metrics.
    if cp.get("record_oracle", True) and threshold_source != "holdout":
        o_thr, o_info = _select_threshold_from_scores(
            ho.y, scores, ho.window_times, ho.groups, cfg)
        o_metrics = compute_metrics(ho.y, scores, o_thr, ho.step_seconds)
        o_metrics.update(_event_level_metrics(
            ho.groups, ho.y, ho.window_times, scores, o_thr, cfg))
        metrics["oracle_threshold"] = float(o_thr)
        for key in ("sensitivity", "specificity", "false_alarms_per_hour",
                    "event_sensitivity", "event_false_alarms_per_hour",
                    "mean_detection_latency_s", "n_detected_events",
                    "n_false_alarms"):
            metrics["oracle_" + key] = o_metrics.get(key)

    # ---- Per-window score persistence (offline surrogate/chance analysis) -----
    # Purely additive: writes a SEPARATE file, never touches metrics.json. Raw
    # scores (not pre-computed alarm intervals) are persisted so a later question
    # about smoothing/k_of_n/threshold never forces another full re-run -- alarms
    # can be reconstructed offline via postprocess.scores_to_events exactly as
    # _event_level_metrics does above. window_times here holds whatever the
    # dataset cache holds (absolute wall-clock for the prediction cache,
    # within-file for the detection cache) -- deliberately not converted.
    if cp.get("persist_scores", True):
        try:
            np.savez_compressed(
                os.path.join(out_dir, "scores.npz"),
                scores=np.asarray(scores, dtype=np.float32),
                y=np.asarray(ho.y, dtype=np.int8),
                window_times=np.asarray(ho.window_times, dtype=np.float64),
                groups=np.asarray(ho.groups),
                threshold=np.float64(threshold),
                step_seconds=np.float64(ho.step_seconds),
            )
        except Exception:  # pragma: no cover
            logger.exception("Failed to persist scores.npz for %s", holdout)

    try:
        plot_curves(ho.y, scores, "%s (cross-patient LOPO)" % holdout,
                    os.path.join(out_dir, "curves.png"))
    except Exception:  # pragma: no cover
        pass

    summary = {
        "patient": holdout,
        "status": "ok",
        "mode": "cross_patient",
        "n_windows": int(len(ho.y)),
        "n_seizure": n_pos_holdout,
        "n_files_used": ho.n_files_used,
        "n_files_skipped": ho.n_files_skipped,
        "n_seizure_files": ho.n_seizure_files,
        "n_splits_used": 0,
        "n_train_patients": len(pool_patients),
        "n_train_windows": n_train_windows,
        "train_patients": ",".join(pool_patients),
        "threshold_source_cfg": threshold_source,
    }
    summary.update(norm_info)
    summary.update(metrics)
    with open(os.path.join(out_dir, "metrics.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    return summary


def run_cross_patient(cfg, holdout_patients=None):
    """Run LOPO for the requested held-out folds.

    holdout_patients restricts WHICH held-out folds this process computes (used
    for parallel fan-out: each worker handles a subset of folds; every fold still
    pools all OTHER cached patients). None -> every cached patient is a held-out
    fold. The training pool for each fold is always "all cached patients except
    the held-out one", so a fold can be computed even when only a subset of folds
    is requested for this process.
    """
    pool_universe = cached_patients(cfg)
    if cfg.get("crosspatient", {}).get("sort_patients", True):
        pool_universe = sorted(pool_universe)

    if holdout_patients is None:
        folds = list(pool_universe)
    else:
        folds = [p for p in holdout_patients if p in pool_universe]
        missing = [p for p in holdout_patients if p not in pool_universe]
        if missing:
            logger.warning("Requested held-out folds without a cache at the "
                           "current signature (skipped): %s", missing)

    results = []
    for holdout in folds:
        train_patients = [p for p in pool_universe if p != holdout]
        try:
            summary = evaluate_holdout(cfg, holdout, train_patients)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Cross-patient fold failed on %s", holdout)
            summary = {"patient": holdout, "status": "error: %s" % exc}
        if summary is None:
            summary = {"patient": holdout, "status": "no_data"}
        results.append(summary)
    return results
