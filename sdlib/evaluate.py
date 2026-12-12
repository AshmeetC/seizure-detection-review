"""Imbalance-aware evaluation metrics and plots.

Seizure windows are a tiny minority of all windows, so accuracy is meaningless.
We report threshold-free ranking metrics (ROC-AUC, PR-AUC / average precision)
plus operating-point metrics at the configured decision threshold (sensitivity,
specificity, precision, F1, balanced accuracy) and an approximate clinical
false-alarm rate in false positives per hour.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

Interval = Tuple[float, float]
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)

from .postprocess import merge_events, scores_to_events


def compute_metrics(y_true: np.ndarray, y_score: np.ndarray,
                    threshold: float, step_seconds: float) -> Dict[str, float]:
    """Compute a dictionary of metrics from labels and predicted scores.

    Parameters
    ----------
    y_true : binary ground-truth labels
    y_score : predicted probability of the seizure class
    threshold : probability threshold for the confusion-matrix metrics
    step_seconds : seconds between consecutive window starts (for FA/hour)
    """
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    valid = ~np.isnan(y_score)
    y_true = y_true[valid]
    y_score = y_score[valid]

    y_pred = (y_score >= threshold).astype(int)
    out: Dict[str, float] = {}
    out["n_windows"] = int(len(y_true))
    out["n_seizure"] = int(y_true.sum())
    out["n_nonseizure"] = int((y_true == 0).sum())

    # Threshold-free ranking metrics (need both classes present).
    if y_true.min() != y_true.max():
        out["roc_auc"] = float(roc_auc_score(y_true, y_score))
        out["pr_auc"] = float(average_precision_score(y_true, y_score))
    else:
        out["roc_auc"] = float("nan")
        out["pr_auc"] = float("nan")

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    out["tp"], out["fp"], out["tn"], out["fn"] = int(tp), int(fp), int(tn), int(fn)
    out["sensitivity"] = float(tp / (tp + fn)) if (tp + fn) else float("nan")
    out["specificity"] = float(tn / (tn + fp)) if (tn + fp) else float("nan")
    out["precision"] = float(tp / (tp + fp)) if (tp + fp) else float("nan")
    out["f1"] = float(f1_score(y_true, y_pred, zero_division=0))
    out["balanced_acc"] = float(balanced_accuracy_score(y_true, y_pred))

    neg_hours = (out["n_nonseizure"] * step_seconds) / 3600.0
    out["false_alarms_per_hour"] = float(fp / neg_hours) if neg_hours > 0 else float("nan")
    return out


def select_threshold(y_true: np.ndarray, y_score: np.ndarray,
                     strategy: str = "target_sensitivity",
                     target_sensitivity: float = 0.90,
                     fixed_threshold: float = 0.5) -> Tuple[float, Dict[str, float]]:
    """Pick a per-patient probability threshold from out-of-fold scores.

    Each out-of-fold score comes from a model that did not train on that window,
    but choosing the operating point on the OOF pool does not make it
    out-of-sample: the caller (``train.train_patient``) selects the threshold on
    the pooled OOF scores and then reports metrics on those same scores, so the
    reported operating point is in-sample (audit K-01; corrected 2026-12-04, see
    reports/ERRATA_2026-12-04.md, E01 and E11). ``sdlib.evalcore`` selects and
    reports on disjoint sets.

    Strategies
    ----------
    ``"target_sensitivity"``
        Most conservative threshold (fewest alarms) that still catches at least
        ``target_sensitivity`` of the positive windows.  Concretely, the
        ``m``-th largest positive-class score with ``m = ceil(target * n_pos)``.
    ``"f1"``
        Threshold maximizing window-level F1 over the precision-recall sweep.
    ``"fixed"``
        Return ``fixed_threshold`` unchanged.

    Returns
    -------
    (threshold, info) where ``info`` records the strategy, the chosen threshold,
    and the metric it was tuned for (suitable for dumping into ``metrics.json``).
    """
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    valid = ~np.isnan(y_score)
    y_true, y_score = y_true[valid], y_score[valid]

    info: Dict[str, float] = {"threshold_strategy": strategy}

    # Degenerate cases -> fall back to the fixed threshold.
    if strategy == "fixed" or y_true.size == 0 or y_true.min() == y_true.max():
        thr = float(fixed_threshold)
        info.update({"threshold": thr, "threshold_tuned_for": "fixed"})
        return thr, info

    if strategy == "target_sensitivity":
        pos = np.sort(y_score[y_true == 1])[::-1]  # positive scores, descending
        m = min(pos.size, max(1, math.ceil(target_sensitivity * pos.size)))
        thr = float(pos[m - 1])
        achieved = float((pos >= thr).mean())
        info.update({
            "threshold": thr,
            "threshold_tuned_for": "target_sensitivity",
            "threshold_target_sensitivity": float(target_sensitivity),
            "threshold_oof_sensitivity": achieved,
        })
        return thr, info

    if strategy == "f1":
        prec, rec, thr_grid = precision_recall_curve(y_true, y_score)
        if thr_grid.size == 0:
            thr = float(fixed_threshold)
            info.update({"threshold": thr, "threshold_tuned_for": "fixed"})
            return thr, info
        denom = prec[:-1] + rec[:-1]
        f1 = np.where(denom > 0, 2 * prec[:-1] * rec[:-1] / denom, 0.0)
        best = int(np.argmax(f1))
        thr = float(thr_grid[best])
        info.update({
            "threshold": thr,
            "threshold_tuned_for": "f1",
            "threshold_oof_f1": float(f1[best]),
        })
        return thr, info

    if strategy == "event_sensitivity":
        raise ValueError(
            "strategy 'event_sensitivity' requires per-recording context; call "
            "select_threshold_event(...) with window_times, groups, and the "
            "postprocess config instead of select_threshold(...)."
        )

    raise ValueError(f"unknown threshold strategy: {strategy!r}")


def _event_counts_at_threshold(
    y_true: np.ndarray, y_score: np.ndarray, window_times: np.ndarray,
    groups: np.ndarray, threshold: float, smoothing: int, k: int, n: int,
    min_event: float, merge_gap: float,
) -> Tuple[int, int, int, float]:
    """Run the event pipeline per recording at one threshold; accumulate totals.

    Mirrors ``train._event_level_metrics``: for each recording (group) the
    finite-score windows are time-ordered, post-processed into predicted events
    (smoothing -> threshold -> k-of-n gate -> merge), and matched against the
    annotated seizures (runs of positive-label windows).  Matching is strictly
    within a recording.

    Returns ``(n_true, n_detected, n_false_alarms, total_hours)`` summed over the
    patient's recordings.
    """
    finite = np.isfinite(y_score)
    tot_true = tot_det = tot_fa = 0
    tot_seconds = 0.0
    for g in dict.fromkeys(groups.tolist()):  # recordings, first-appearance order
        idx = np.where((groups == g) & finite)[0]
        if idx.size == 0:
            continue
        order = idx[np.argsort(window_times[idx, 0])]
        sc = y_score[order].astype(float)
        wt = np.asarray(window_times[order], dtype=float)
        yt = np.asarray(y_true[order]).astype(int)

        pred_ev = scores_to_events(sc, wt, threshold, smoothing, k, n,
                                   min_event, merge_gap)
        true_ev = merge_events(yt == 1, wt)
        n_det, n_fa, _ = match_events(pred_ev, true_ev)

        tot_true += len(true_ev)
        tot_det += n_det
        tot_fa += n_fa
        tot_seconds += float(wt[:, 1].max())

    return tot_true, tot_det, tot_fa, tot_seconds / 3600.0


def select_threshold_event(
    y_true: np.ndarray, y_score: np.ndarray, window_times: np.ndarray,
    groups: np.ndarray, postprocess_cfg: Dict,
    target_event_sensitivity: float = 1.0,
    fixed_threshold: float = 0.5,
) -> Tuple[float, Dict[str, float]]:
    """Pick a threshold targeting *event* (not window) sensitivity on OOF scores.

    Catching a seizure *event* only needs one good window during it, so tuning to
    the event-detection rate lets the threshold rise far above the window-level
    operating point - sharply cutting false alarms with no loss of detection.

    The threshold is chosen on the out-of-fold scores (exactly the OOF pool the
    window-level selector uses). The caller reports event metrics on those same
    scores, so the selection is in-sample with respect to what is reported
    (audit K-01; corrected 2026-12-04, see reports/ERRATA_2026-12-04.md, E01 and
    E11).  Candidate thresholds are the **sorted unique positive-class OOF scores**
    (descending). Events are formed from *smoothed* scores, so these are not the
    only values where the predicted-event set can change and the sweep is not
    exact: the audits found it misses higher feasible thresholds in most patients
    (K-05); it is kept to reproduce the historical numbers.  It is also one pass
    over all windows per candidate (K-06).  Each candidate is run through the *same* event
    pipeline as ``train._event_level_metrics`` (smoothing / k-of-n / min_event /
    merge_gap from ``postprocess_cfg``), per recording.

    Selection: keep the **highest** threshold (fewest alarms) whose event
    sensitivity is at least ``target_event_sensitivity``.  If the target is
    unreachable at every candidate, fall back to the candidate with the lowest
    event-FA/hour (ties broken toward the higher sensitivity, then higher
    threshold) and flag ``threshold_event_target_reached = False``.

    Returns ``(threshold, info)`` with the strategy, chosen threshold, the
    event-sensitivity it was tuned for, and the achieved event-FA/hour - suitable
    for ``metrics.json``.
    """
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    window_times = np.asarray(window_times, dtype=float)
    groups = np.asarray(groups)

    pp = postprocess_cfg or {}
    smoothing = int(pp.get("smoothing_window", 1))
    kn = pp.get("k_of_n")
    k, n = (int(kn[0]), int(kn[1])) if kn else (1, 1)
    min_event = float(pp.get("min_event_seconds", 0.0))
    merge_gap = float(pp.get("merge_gap_seconds", 0.0))

    info: Dict[str, float] = {"threshold_strategy": "event_sensitivity"}

    finite = np.isfinite(y_score)
    pos_scores = y_score[finite & (y_true == 1)]
    # Degenerate: no positive OOF scores -> nothing to tune on.
    if pos_scores.size == 0:
        thr = float(fixed_threshold)
        info.update({"threshold": thr, "threshold_tuned_for": "fixed"})
        return thr, info

    # Candidate thresholds: distinct positive scores, highest first (fewest alarms).
    candidates = np.unique(pos_scores)[::-1]

    best_meeting = None          # (threshold, sens, fa_per_hr) at/above target
    best_fallback = None         # (fa_per_hr, -sens, -threshold, threshold, sens)
    for thr in candidates:
        thr = float(thr)
        n_true, n_det, n_fa, hours = _event_counts_at_threshold(
            y_true, y_score, window_times, groups, thr,
            smoothing, k, n, min_event, merge_gap)
        sens = (n_det / n_true) if n_true else float("nan")
        fa_hr = (n_fa / hours) if hours > 0 else float("nan")

        if n_true and sens >= target_event_sensitivity:
            # First (= highest) threshold meeting the target wins; keep it.
            best_meeting = (thr, float(sens), float(fa_hr))
            break

        # Track best fallback by lowest event-FA/hour.
        fa_key = fa_hr if math.isfinite(fa_hr) else float("inf")
        sens_key = sens if math.isfinite(sens) else -1.0
        cand_key = (fa_key, -sens_key, -thr)
        if best_fallback is None or cand_key < best_fallback[0]:
            best_fallback = (cand_key, thr, float(sens_key), float(fa_key))

    if best_meeting is not None:
        thr, sens, fa_hr = best_meeting
        info.update({
            "threshold": thr,
            "threshold_tuned_for": "event_sensitivity",
            "threshold_target_event_sensitivity": float(target_event_sensitivity),
            "threshold_oof_event_sensitivity": sens,
            "threshold_oof_event_fa_per_hour": fa_hr,
            "threshold_event_target_reached": True,
        })
        return thr, info

    # Target unreachable -> lowest event-FA operating point.
    if best_fallback is not None:
        _, thr, sens, fa_hr = best_fallback
        info.update({
            "threshold": float(thr),
            "threshold_tuned_for": "event_sensitivity",
            "threshold_target_event_sensitivity": float(target_event_sensitivity),
            "threshold_oof_event_sensitivity": float(sens),
            "threshold_oof_event_fa_per_hour": float(fa_hr),
            "threshold_event_target_reached": False,
        })
        return float(thr), info

    thr = float(fixed_threshold)
    info.update({"threshold": thr, "threshold_tuned_for": "fixed"})
    return thr, info


# =============================================================================
# Event-level scoring (predicted events vs. annotated seizure intervals)
# =============================================================================

def _overlap(a: Interval, b: Interval) -> float:
    """Overlap length (seconds) between two ``(start, end)`` intervals; 0 if none."""
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


def match_events(pred_events: Sequence[Interval], true_events: Sequence[Interval],
                 min_overlap_s: float = 0.0) -> Tuple[int, int, List[float]]:
    """Match predicted seizure events to annotated ones on a single timeline.

    A true event is *detected* if at least one predicted event overlaps it by
    more than ``min_overlap_s`` seconds.  A predicted event is a *false alarm* if
    it overlaps no true event.  Detection latency for a detected true event is
    ``first_overlapping_prediction.start - true.start``, clamped at 0 (an alarm
    that starts before the annotated onset counts as 0 s latency, not negative).

    Both inputs are ``(start_s, end_s)`` lists for the *same* recording - never
    match predictions in one recording against seizures in another.

    Returns
    -------
    (n_detected, n_false_alarms, latencies) where ``latencies`` has one entry per
    detected true event, in true-event order.
    """
    true_events = list(true_events)
    pred_events = list(pred_events)
    n_detected = 0
    latencies: List[float] = []
    pred_hit = [False] * len(pred_events)

    for t in true_events:
        overlappers = [(p[0], j) for j, p in enumerate(pred_events)
                       if _overlap(p, t) > min_overlap_s]
        for _, j in overlappers:
            pred_hit[j] = True
        if overlappers:
            n_detected += 1
            first_start = min(start for start, _ in overlappers)
            latencies.append(max(0.0, first_start - t[0]))

    n_false_alarms = sum(1 for hit in pred_hit if not hit)
    return n_detected, n_false_alarms, latencies


def _merge_intervals(intervals: Sequence[Interval]) -> List[Interval]:
    """Sort and union a list of ``(start, end)`` intervals; drops empty ones."""
    ivs = sorted((float(a), float(b)) for a, b in intervals if float(b) > float(a))
    out: List[Interval] = []
    for s, e in ivs:
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def _union_overlap(iv: Interval, others: Sequence[Interval]) -> float:
    """Seconds of ``iv`` covered by the union of ``others`` (assumed merged)."""
    return float(sum(_overlap(iv, o) for o in others))


def taes_counts(pred_events: Sequence[Interval],
                true_events: Sequence[Interval]) -> Tuple[float, float]:
    """Time-Aligned Event Scoring (TAES) partial counts for one timeline.

    Unlike any-overlap (OVLP) scoring, which gives a reference event full credit
    for a single overlapping window, TAES awards **fractional** credit in
    proportion to how much of the event is actually covered. This implementation
    follows the NEDC reference definition verified against the primary source -
    Shah, Ziyabari, Golmohammadi, Obeid & Picone, "Objective evaluation metrics
    for automatic classification of EEG events," J. Neural Eng. (2019),
    arxiv.org/abs/1712.10107, eqs. 5-7 and the surrounding text - including its
    **1:1 event-pairing constraint**, which the previous version of this function
    did not implement (see "Pairing rule" below; this was a real defect, not a
    style choice, and is what this docstring update fixes).

    Scoring
    -------
    * ``tp`` accumulates, per true event, the fraction of its duration covered by
      the predicted event(s) *paired* to it (see the pairing rule - not
      necessarily every overlapping predicted event; a prediction grazing 5% of
      a seizure it is paired to scores 0.05, not 1).
    * ``fp`` accumulates, per predicted event, the fraction of *its* duration
      that covers no true event at all. This is **unchanged** from the previous
      version - see "FP is not re-paired" below for why.

    Pairing rule (the defect this fixes) - one alarm, many reference events
    -------------------------------------------------------------------------
    NEDC's TAES is explicit that pairing is 1:1 on the hypothesis side. Quoting
    the source directly: "if multiple reference events are detected by a single
    long hypothesis event, **all but the first detections are considered as
    FNs**." Concretely, implemented here as: each *predicted* event may credit
    at most **one** true event - the temporally first true event it overlaps.
    If one long alarm spans three true seizures, only the first seizure gets
    (fractional) TP credit; the other two score 0 from that alarm and are
    misses (FN) unless some *other*, separate predicted event also overlaps
    them and picks them first. The previous version credited every true event
    under a long alarm independently (up to N x full credit for N clustered
    true events) - exactly the over-generosity flagged against NEDC's
    definition, and the reason cross-patient runs with long alarms / clustered
    seizures (e.g. chb12's 40 clustered seizures) diverged most from NEDC.

    Reverse case - one reference event, many alarms
    --------------------------------------------------
    NOT exclusivity-constrained on the reference side: each predicted event
    still independently picks its own first-overlapping true event, so two
    *separate* alarms that each graze different parts of the same long seizure
    both contribute their own overlap fraction to that seizure's tp. This is
    safe from double-counting because predicted events are pre-merged
    (``_merge_intervals``) and therefore pairwise disjoint, so two different
    predicted events crediting the same true event cannot cover the same
    instant twice. This direction was resolved from the source's general TAES
    design intent ("a partial score for each event based on the amount of
    overlap") and from OVLP's explicit statement that "multiple events in the
    hypothesis annotation corresponding to the same event in the reference
    annotation are not typically counted as FAs" - i.e. the "collapse
    redundant detections" penalty in NEDC's design is stated for the hypothesis
    side only. The primary source gives no worked example or explicit rule for
    this direction; this is therefore a documented, defensible reading, not a
    verified one.

    Known ambiguity/contradiction in the primary source (flagged, not resolved)
    -------------------------------------------------------------------------------
    The source is internally inconsistent about the very rule this fix
    implements. Its Figure 8 worked example ("Example 2 is scored as 1 TP, 1
    FN, and 1 FP") matches the prose 1:1 rule exactly: one paired reference
    event scores up to 1 TP, the second (unpaired) reference event scores a
    full 1 FN. But its Figure 9 discussion - one long hypothesis against three
    separate reference events - reports "0.5 FN and 2.5 TP," i.e. every one of
    the three reference events received substantial fractional credit, which
    strict 1:1 pairing would NOT produce (strict pairing would give roughly the
    mirror image, ~0.5 TP / 2.5 FN, there). We follow the explicit prose rule +
    eqs. 5-7 (which matches Figure 8) over the Figure 9 narrative, since the
    prose immediately follows the equations and is stated as the definition,
    while Figure 9 is an informal, later "brief comparison of metrics" aside
    that mixes multiple scoring methods. This is a genuine contradiction within
    Shah et al. (2019), not a subtlety introduced by this implementation.

    FP is not re-paired
    -----------------------
    ``fp`` keeps the pre-existing per-predicted-event formula: the fraction of
    a predicted event's OWN duration that overlaps no true event at all (union
    of ALL true events, independent of which one it was TP-paired to). NEDC's
    eq. 7 instead normalizes FP by the *paired reference event's* duration
    (``Duration_Spurious / Duration_Ref``, capped at 1) - a different
    normalization, and one that is underspecified for a pure false alarm with
    no candidate reference event at all (there is no "Duration_Ref" to divide
    by). Re-deriving FP from eq. 7 was judged out of scope: the defect flagged
    for this fix was specifically the TP-side pairing (one alarm getting full
    credit for N reference events), the file-ownership/review scope for this
    change is the pairing rule, and eq. 7's FP normalization was already a
    known, separately-flagged deviation before this fix (see
    ``reports/phase4_tusz_scoping.md``). Keeping ``fp`` numerically identical
    to the pre-fix formula means ``false_alarms_per_24h``, OVLP, and every
    other consumer of predicted-event duration are completely unaffected by
    this change - only ``tp`` (and therefore ``taes_sensitivity``,
    ``taes_precision``, ``taes_f1``) can move.

    Returns ``(tp, fp)`` as floats, to be accumulated across recordings and passed
    to :func:`summarize_event_counts`.  Misses are ``n_true - tp``.

    Examples
    --------
    >>> taes_counts([(100.0, 140.0)], [(100.0, 140.0)])       # exact match
    (1.0, 0.0)
    >>> tp, fp = taes_counts([(100.0, 120.0)], [(100.0, 140.0)])  # half covered
    >>> round(tp, 3), round(fp, 3)
    (0.5, 0.0)
    >>> tp, fp = taes_counts([(0.0, 100.0)], [(0.0, 50.0)])   # half the alarm is FA
    >>> round(tp, 3), round(fp, 3)
    (1.0, 0.5)

    One alarm spanning multiple true events - only the temporally FIRST gets
    credit, the rest are complete misses (this is the pairing fix in action;
    the pre-fix implementation would have scored ``tp == 3.0`` here):

    >>> pred = [(0.0, 300.0)]                                    # one long alarm
    >>> true = [(0.0, 20.0), (100.0, 120.0), (200.0, 220.0)]      # 3 clustered seizures
    >>> tp, fp = taes_counts(pred, true)
    >>> round(tp, 3), round(fp, 3)  # only seizure #1 counts; #2, #3 are FN misses
    (1.0, 0.8)

    Reverse case - two separate alarms, each covering a different part of one
    long seizure - both contribute (no exclusivity on the reference side):

    >>> pred = [(0.0, 40.0), (60.0, 100.0)]      # two separate alarms
    >>> true = [(0.0, 100.0)]                     # one long seizure
    >>> tp, fp = taes_counts(pred, true)
    >>> round(tp, 3), round(fp, 3)
    (0.8, 0.0)
    """
    true_m = _merge_intervals(true_events)
    pred_m = _merge_intervals(pred_events)

    tp = 0.0
    for p in pred_m:
        # 1:1 pairing: this predicted event may credit only the temporally
        # first true event it overlaps (NEDC TAES - see docstring). Later
        # true events it also overlaps are left for some OTHER predicted
        # event to (possibly) pair with; if none does, they are full misses.
        for t in true_m:
            ov = _overlap(p, t)
            if ov > 0:
                dur = t[1] - t[0]
                if dur > 0:
                    tp += ov / dur
                break

    fp = 0.0
    for p in pred_m:
        dur = p[1] - p[0]
        if dur > 0:
            fp += 1.0 - (_union_overlap(p, true_m) / dur)

    return float(tp), float(fp)


def warning_seconds(pred_events: Sequence[Interval]) -> float:
    """Total time spent in an alarm state (seconds), de-overlapped.

    Time-in-warning is a first-class prediction metric: an algorithm that is in
    warning 90 % of the time will "predict" nearly every seizure while being
    clinically useless, and sensitivity alone does not reveal that.
    """
    return float(sum(e - s for s, e in _merge_intervals(pred_events)))


# =============================================================================
# SzCORE-convention event scoring  (ADDITIVE - emits only ``szcore_*`` keys)
# =============================================================================
# Everything between this banner and the "END SzCORE" banner is new and
# self-contained.  It NEVER touches, reorders, or recomputes a pre-existing
# metric: :func:`summarize_event_counts` appends the ``szcore_*`` block last and
# only when a caller explicitly hands it accumulated SzCORE counts.
#
# Why it exists
# -------------
# Our native event metrics (OVLP / TAES above) score raw predicted events under
# *our* postprocess parameters.  That is honest but not comparable to the
# literature, which increasingly reports the SzCORE convention - Dan, Pale,
# Amirshahi, Beniczky, ... Atienza, "SzCORE: a seizure community open-source
# research evaluation framework for the validation of EEG-based automated
# seizure detection algorithms," Epilepsia 65(9):e138-e145 (2024), PMID
# 39292446.  SzCORE deliberately loosens event matching in four ways, all of
# which we reproduce here and expose as config (``evaluation.szcore.*``):
#
#   1. pre-ictal tolerance  (30 s): an alarm may precede the annotated onset.
#   2. post-ictal tolerance (60 s): an alarm may trail the annotated offset.
#   3. merge  (90 s): predicted events less than 90 s apart are one alarm - a
#      flickering detector is not punished for the flicker.
#   4. split (300 s): a predicted event longer than 5 min is cut into 5-min
#      units, so a detector that alarms for an hour is charged 12 false alarms
#      rather than 1.
#
# Deviations from the reference `timescoring` implementation (documented, not
# accidental):
#   * Reference events are used as annotated - only *predicted* events are
#     merged and split (per this project's dispatch).  `timescoring` merges and
#     splits both sides.  On CHB-MIT, where annotated seizures are minutes long
#     and well separated, the two agree except for clustered seizures.
#   * False alarms are counted on the split predicted units that overlap no
#     tolerance-extended reference (see :func:`szcore_counts`).  `timescoring`
#     instead counts connected components left in the hypothesis mask after
#     erasing the extended-reference spans, which can fragment one partially
#     overlapping alarm into extra FPs.  Ours is the more conservative count.
#   * `timescoring` rasterizes to 10 Hz; we work in continuous seconds, so we
#     have no resampling quantization.

SZCORE_DEFAULTS: Dict[str, float] = {
    "preictal_tolerance_sec": 30.0,
    "postictal_tolerance_sec": 60.0,
    "merge_gap_sec": 90.0,
    "split_max_sec": 300.0,
}

#: Zero element for accumulating :func:`szcore_counts` across recordings.
SZCORE_COUNT_KEYS: Tuple[str, ...] = (
    "szcore_n_true_events",
    "szcore_n_detected_events",
    "szcore_n_pred_events",
    "szcore_n_true_alarms",
    "szcore_n_false_alarms",
)


def szcore_params(cfg: Optional[Dict] = None) -> Dict[str, float]:
    """Resolve the four SzCORE parameters from config, falling back to defaults.

    Accepts (in order of preference) a full config dict with an
    ``evaluation.szcore`` block, a dict with a top-level ``szcore`` block, or the
    ``szcore`` sub-block itself.  ``None`` / missing / ``null`` values fall back
    to :data:`SZCORE_DEFAULTS`, so nothing here is hardcoded at a call site.

    Examples
    --------
    >>> szcore_params()["merge_gap_sec"]
    90.0
    >>> szcore_params({"evaluation": {"szcore": {"merge_gap_sec": 45}}})["merge_gap_sec"]
    45.0
    >>> szcore_params({"split_max_sec": 120})["split_max_sec"]
    120.0
    """
    out = dict(SZCORE_DEFAULTS)
    block: Dict = {}
    if cfg:
        if isinstance(cfg.get("evaluation"), dict):
            block = cfg["evaluation"].get("szcore") or {}
        elif isinstance(cfg.get("szcore"), dict):
            block = cfg.get("szcore") or {}
        else:
            block = cfg
    for key in SZCORE_DEFAULTS:
        val = block.get(key)
        if val is not None:
            out[key] = float(val)
    return out


def szcore_merge_predictions(pred_events: Sequence[Interval],
                             merge_gap_s: float) -> List[Interval]:
    """Merge predicted events separated by **less than** ``merge_gap_s`` seconds.

    Sorts first, so the input need not be ordered.  The gap test is strict
    (``gap < merge_gap_s``): two events exactly ``merge_gap_s`` apart stay
    separate, matching the reference implementation's ``<``.  Overlapping events
    have a negative gap and therefore always merge.

    Examples
    --------
    >>> szcore_merge_predictions([(0.0, 10.0), (80.0, 90.0)], 90.0)   # 70 s gap
    [(0.0, 90.0)]
    >>> szcore_merge_predictions([(0.0, 10.0), (100.0, 110.0)], 90.0)  # 90 s gap
    [(0.0, 10.0), (100.0, 110.0)]
    """
    ivs = sorted((float(a), float(b)) for a, b in pred_events if float(b) > float(a))
    out: List[Interval] = []
    for s, e in ivs:
        if out and (s - out[-1][1]) < merge_gap_s:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def szcore_split_predictions(pred_events: Sequence[Interval],
                             split_max_s: float) -> List[Interval]:
    """Cut predicted events longer than ``split_max_s`` into ``split_max_s`` units.

    The cut test is strict (``duration > split_max_s``), so an event of exactly
    ``split_max_s`` seconds stays a **single** unit - the boundary case pinned in
    the examples below.  A non-positive ``split_max_s`` disables splitting.

    Examples
    --------
    An event exactly ``split_max_s`` long is NOT split (strict ``>``):

    >>> szcore_split_predictions([(0.0, 300.0)], 300.0)
    [(0.0, 300.0)]

    One second longer and it becomes two units, the second a 1 s remainder:

    >>> szcore_split_predictions([(0.0, 301.0)], 300.0)
    [(0.0, 300.0), (300.0, 301.0)]
    >>> szcore_split_predictions([(0.0, 750.0)], 300.0)
    [(0.0, 300.0), (300.0, 600.0), (600.0, 750.0)]
    """
    out: List[Interval] = []
    if split_max_s <= 0:
        return [(float(s), float(e)) for s, e in pred_events]
    for s, e in pred_events:
        cur, end = float(s), float(e)
        while end - cur > split_max_s:
            out.append((cur, cur + split_max_s))
            cur += split_max_s
        out.append((cur, end))
    return out


def szcore_extend_references(true_events: Sequence[Interval],
                             preictal_s: float, postictal_s: float) -> List[Interval]:
    """Widen annotated seizures by the pre-/post-ictal matching tolerances.

    Starts are clamped at 0 s (no negative recording time).  Extended references
    are deliberately **not** merged with one another - see :func:`szcore_counts`
    for what overlapping tolerance windows mean for the counts.

    Examples
    --------
    >>> szcore_extend_references([(100.0, 120.0)], 30.0, 60.0)
    [(70.0, 180.0)]
    >>> szcore_extend_references([(10.0, 20.0)], 30.0, 60.0)   # clamped at 0
    [(0.0, 80.0)]
    """
    out: List[Interval] = []
    for s, e in true_events:
        out.append((max(0.0, float(s) - preictal_s), float(e) + postictal_s))
    return out


def szcore_counts(pred_events: Sequence[Interval], true_events: Sequence[Interval],
                  params: Optional[Dict] = None) -> Dict[str, int]:
    """SzCORE per-recording counts, ready to be summed across recordings.

    Pipeline (order matters, and is the order named in the SzCORE paper):
    predicted events are **merged** (gap < ``merge_gap_sec``) and only then
    **split** (> ``split_max_sec``); annotated events are **extended** by the
    pre-/post-ictal tolerances.  A reference is *detected* if any split unit
    overlaps its extended interval by more than 0 s; a split unit is a *true
    alarm* if it overlaps any extended reference, and a *false alarm* otherwise.

    Returns the five ``szcore_n_*`` keys.  They are plain counts, so a caller can
    accumulate them over a patient's recordings with :func:`szcore_add` and pass
    the total to :func:`szcore_summarize` (or to ``summarize_event_counts(...,
    szcore=totals)``).  Matching is per recording, exactly like OVLP/TAES above -
    never match predictions in one EDF against seizures in another.

    Examples
    --------
    Baseline - one alarm inside one seizure:

    >>> szcore_counts([(105.0, 115.0)], [(100.0, 140.0)])["szcore_n_detected_events"]
    1

    **Edge case 1 - overlapping tolerances from adjacent true events.**  Two
    seizures 30 s apart extend to (70, 180) and (120, 230), which OVERLAP.  A
    single 10 s alarm at 115-125 s lands in both extended windows, so SzCORE
    scores BOTH seizures detected off one alarm, with no false alarm and perfect
    precision.  This is a real property of the convention (tolerances are applied
    per reference event and are not de-overlapped), not an artifact here:

    >>> c = szcore_counts([(115.0, 125.0)], [(100.0, 120.0), (150.0, 170.0)])
    >>> c["szcore_n_true_events"], c["szcore_n_detected_events"]
    (2, 2)
    >>> c["szcore_n_pred_events"], c["szcore_n_true_alarms"], c["szcore_n_false_alarms"]
    (1, 1, 0)

    **Edge case 2 - a merge that bridges into a split.**  Two predicted events
    80 s apart (< 90 s) merge into one 900 s event, which is then > 300 s and is
    cut into three units.  Merging then splitting therefore *increases* the alarm
    count from 2 to 3 - the two steps are not inverses and the order is
    load-bearing:

    >>> c = szcore_counts([(0.0, 200.0), (280.0, 900.0)], [])
    >>> c["szcore_n_pred_events"], c["szcore_n_false_alarms"]
    (3, 3)

    **Edge case 3 - a predicted event exactly ``split_max_sec`` long** stays one
    unit, so it is charged exactly one false alarm (301 s would be charged two):

    >>> szcore_counts([(0.0, 300.0)], [])["szcore_n_false_alarms"]
    1
    >>> szcore_counts([(0.0, 301.0)], [])["szcore_n_false_alarms"]
    2
    """
    p = szcore_params(params)
    units = szcore_split_predictions(
        szcore_merge_predictions(pred_events, p["merge_gap_sec"]),
        p["split_max_sec"],
    )
    refs = szcore_extend_references(true_events, p["preictal_tolerance_sec"],
                                    p["postictal_tolerance_sec"])

    unit_hit = [False] * len(units)
    n_detected = 0
    for r in refs:
        detected = False
        for j, u in enumerate(units):
            if _overlap(u, r) > 0.0:
                unit_hit[j] = True
                detected = True
        if detected:
            n_detected += 1

    n_true_alarms = int(sum(unit_hit))
    return {
        "szcore_n_true_events": int(len(refs)),
        "szcore_n_detected_events": int(n_detected),
        "szcore_n_pred_events": int(len(units)),
        "szcore_n_true_alarms": n_true_alarms,
        "szcore_n_false_alarms": int(len(units) - n_true_alarms),
    }


def szcore_add(total: Optional[Dict[str, int]],
               part: Dict[str, int]) -> Dict[str, int]:
    """Accumulate :func:`szcore_counts` dicts across recordings (``None`` = zero).

    Examples
    --------
    >>> t = szcore_add(None, {k: 1 for k in SZCORE_COUNT_KEYS})
    >>> szcore_add(t, {k: 2 for k in SZCORE_COUNT_KEYS})["szcore_n_pred_events"]
    3
    """
    out = {k: 0 for k in SZCORE_COUNT_KEYS} if total is None else dict(total)
    for k in SZCORE_COUNT_KEYS:
        out[k] = int(out.get(k, 0)) + int(part.get(k, 0))
    return out


def szcore_summarize(counts: Dict[str, int], total_hours: float) -> Dict[str, float]:
    """Turn accumulated :func:`szcore_counts` into the reported ``szcore_*`` metrics.

    Sensitivity is over reference events, precision over split predicted units,
    F1 their harmonic mean, and the false-alarm rate is reported per 24 h (the
    SzCORE reporting unit).  Degenerate denominators give ``nan``, never 0.

    Examples
    --------
    >>> c = {"szcore_n_true_events": 4, "szcore_n_detected_events": 3,
    ...      "szcore_n_pred_events": 5, "szcore_n_true_alarms": 3,
    ...      "szcore_n_false_alarms": 2}
    >>> m = szcore_summarize(c, total_hours=2.0)
    >>> m["szcore_event_sensitivity"], m["szcore_event_precision"]
    (0.75, 0.6)
    >>> round(m["szcore_fa_per_24h"], 3)
    24.0
    >>> m = szcore_summarize({k: 0 for k in SZCORE_COUNT_KEYS}, 0.0)
    >>> bool(np.isnan(m["szcore_event_sensitivity"])), bool(np.isnan(m["szcore_fa_per_24h"]))
    (True, True)
    """
    n_true = int(counts.get("szcore_n_true_events", 0))
    n_det = int(counts.get("szcore_n_detected_events", 0))
    n_pred = int(counts.get("szcore_n_pred_events", 0))
    n_ta = int(counts.get("szcore_n_true_alarms", 0))
    n_fa = int(counts.get("szcore_n_false_alarms", 0))

    out: Dict[str, float] = {
        "szcore_n_true_events": n_true,
        "szcore_n_detected_events": n_det,
        "szcore_n_pred_events": n_pred,
        "szcore_n_true_alarms": n_ta,
        "szcore_n_false_alarms": n_fa,
    }
    sens = float(n_det / n_true) if n_true else float("nan")
    prec = float(n_ta / n_pred) if n_pred else float("nan")
    out["szcore_event_sensitivity"] = sens
    out["szcore_event_precision"] = prec
    out["szcore_event_f1"] = (
        float(2 * prec * sens / (prec + sens))
        if (np.isfinite(prec) and np.isfinite(sens) and (prec + sens) > 0)
        else float("nan")
    )
    out["szcore_fa_per_24h"] = (
        float(n_fa / total_hours * 24.0) if total_hours > 0 else float("nan")
    )
    return out


def szcore_event_metrics(pred_events: Sequence[Interval],
                         true_events: Sequence[Interval],
                         total_hours: float,
                         params: Optional[Dict] = None) -> Dict[str, float]:
    """Single-timeline convenience wrapper: :func:`szcore_counts` then summarize.

    Examples
    --------
    >>> m = szcore_event_metrics([(115.0, 125.0)],
    ...                          [(100.0, 120.0), (150.0, 170.0)], total_hours=1.0)
    >>> m["szcore_event_sensitivity"], m["szcore_event_precision"], m["szcore_fa_per_24h"]
    (1.0, 1.0, 0.0)
    """
    return szcore_summarize(szcore_counts(pred_events, true_events, params), total_hours)

# ----------------------------- END SzCORE -----------------------------------


def summarize_event_counts(n_true: int, n_detected: int, n_pred: int,
                           n_false_alarms: int, latencies: Sequence[float],
                           total_hours: float,
                           taes_tp: float = None, taes_fp: float = None,
                           warning_s: float = None,
                           szcore: Optional[Dict[str, int]] = None) -> Dict[str, float]:
    """Build the event-metric dict from (possibly multi-recording) totals.

    Kept separate from :func:`match_events` so a patient's per-recording matches
    can be accumulated and summarized once over the whole patient.

    The base counts are **any-overlap (OVLP)** scoring — a true event counts as
    detected if any predicted event overlaps it.  ``false_alarms_per_24h`` is the
    field's standard reporting unit (SzCORE/NEDC) and is always emitted.  Passing
    the optional ``taes_tp``/``taes_fp`` accumulators (from :func:`taes_counts`)
    and ``warning_s`` (from :func:`warning_seconds`) adds time-aligned scoring and
    the time-in-warning fraction.

    Passing ``szcore`` (accumulated :func:`szcore_counts`, summed with
    :func:`szcore_add`) appends the literature-comparable SzCORE block last.  It
    is strictly additive: the ``szcore_*`` keys are computed from the caller's own
    event intervals, appended after every pre-existing key, and no existing value
    is recomputed or reordered.  Omitting it leaves the output byte-for-byte
    identical to before SzCORE existed.
    """
    lat = list(latencies)
    out: Dict[str, float] = {
        "n_true_events": int(n_true),
        "n_detected_events": int(n_detected),
        "event_sensitivity": float(n_detected / n_true) if n_true else float("nan"),
        "n_pred_events": int(n_pred),
        "n_false_alarms": int(n_false_alarms),
        "event_false_alarms_per_hour": float(n_false_alarms / total_hours)
        if total_hours > 0 else float("nan"),
        "mean_detection_latency_s": float(np.mean(lat)) if lat else float("nan"),
    }

    # --- SzCORE/NEDC-comparable reporting units -------------------------------
    out["false_alarms_per_24h"] = (
        float(n_false_alarms / total_hours * 24.0) if total_hours > 0 else float("nan")
    )
    # OVLP precision/F1 (sensitivity is `event_sensitivity` above).
    out["ovlp_sensitivity"] = out["event_sensitivity"]
    n_matched = int(n_pred) - int(n_false_alarms)
    out["ovlp_precision"] = float(n_matched / n_pred) if n_pred else float("nan")
    p, r = out["ovlp_precision"], out["ovlp_sensitivity"]
    out["ovlp_f1"] = (
        float(2 * p * r / (p + r)) if (np.isfinite(p) and np.isfinite(r) and (p + r) > 0)
        else float("nan")
    )

    if taes_tp is not None and taes_fp is not None:
        tp, fp = float(taes_tp), float(taes_fp)
        out["taes_tp"] = tp
        out["taes_fp"] = fp
        out["taes_sensitivity"] = float(tp / n_true) if n_true else float("nan")
        out["taes_precision"] = float(tp / (tp + fp)) if (tp + fp) > 0 else float("nan")
        tprec, tsens = out["taes_precision"], out["taes_sensitivity"]
        out["taes_f1"] = (
            float(2 * tprec * tsens / (tprec + tsens))
            if (np.isfinite(tprec) and np.isfinite(tsens) and (tprec + tsens) > 0)
            else float("nan")
        )
        out["taes_false_alarms_per_24h"] = (
            float(fp / total_hours * 24.0) if total_hours > 0 else float("nan")
        )

    if warning_s is not None:
        total_s = total_hours * 3600.0
        out["warning_seconds"] = float(warning_s)
        out["time_in_warning"] = (
            float(warning_s / total_s) if total_s > 0 else float("nan")
        )

    # --- SzCORE block: appended LAST, never perturbs anything above -----------
    if szcore is not None:
        out.update(szcore_summarize(szcore, total_hours))

    return out


def event_metrics(pred_events: Sequence[Interval], true_events: Sequence[Interval],
                  total_hours: float, min_overlap_s: float = 0.0) -> Dict[str, float]:
    """Single-timeline convenience wrapper: match then summarize.

    Examples
    --------
    >>> true = [(100.0, 140.0), (500.0, 520.0)]
    >>> pred = [(98.0, 145.0), (300.0, 305.0)]   # detect #1, miss #2, 1 false alarm
    >>> m = event_metrics(pred, true, total_hours=1.0)
    >>> m["n_detected_events"], m["n_false_alarms"], m["event_sensitivity"]
    (1, 1, 0.5)
    >>> m["mean_detection_latency_s"]
    0.0
    """
    n_det, n_fa, lat = match_events(pred_events, true_events, min_overlap_s)
    return summarize_event_counts(len(true_events), n_det, len(pred_events),
                                  n_fa, lat, total_hours)


def plot_curves(y_true: np.ndarray, y_score: np.ndarray, title: str, out_path: str) -> None:
    """Save a 2-panel ROC + Precision-Recall figure. No-op if only one class present."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve, roc_curve

    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    valid = ~np.isnan(y_score)
    y_true, y_score = y_true[valid], y_score[valid]
    if y_true.min() == y_true.max():
        return

    fpr, tpr, _ = roc_curve(y_true, y_score)
    prec, rec, _ = precision_recall_curve(y_true, y_score)
    roc_auc = roc_auc_score(y_true, y_score)
    pr_auc = average_precision_score(y_true, y_score)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4)
    axes[0].set_xlabel("False positive rate")
    axes[0].set_ylabel("True positive rate (sensitivity)")
    axes[0].set_title("ROC")
    axes[0].legend(loc="lower right")

    axes[1].plot(rec, prec, label=f"AP = {pr_auc:.3f}")
    baseline = y_true.mean()
    axes[1].axhline(baseline, color="k", ls="--", alpha=0.4, label=f"chance = {baseline:.4f}")
    axes[1].set_xlabel("Recall (sensitivity)")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-Recall")
    axes[1].legend(loc="upper right")

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
