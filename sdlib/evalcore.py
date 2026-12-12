"""Frozen evaluation core: scores -> events -> counts -> operating points -> intervals.

This module is the ONLY place where per-window seizure scores are turned into
reported numbers.  It exists because three independent audits (2026-12-04,
``audits/2026-12-04/``) traced the project's wrong headline numbers to the old
evaluation code, which was spread over four copies.  The design makes each
audited defect impossible or loudly refused rather than merely fixed:

=====  ==============================================================  ===========
Audit  Defect in the old code                                          Here
=====  ==============================================================  ===========
K-01   threshold tuned on the windows it is reported on ("185/185")    :func:`evaluate` takes disjoint ``select`` /
                                                                       ``report`` sets and raises
                                                                       :class:`SelectionLeakError`; thresholds carry
                                                                       their provenance (:class:`SelectedThreshold`)
K-08   leave-one-patient-out not subject-disjoint (chb21 = chb01)      subject registry, alias map applied to
                                                                       selection, reporting and bootstrapping
K-05   selector swept RAW positive scores; alarms use SMOOTHED scores  candidates are exact detection levels, which
                                                                       are smoothed (gated) score values
K-06   O(candidates x windows) sweep re-running the whole pipeline    recordings split once, smoothing once, gate
                                                                       activation once; detection levels by
                                                                       bisection; sensitivity targets in O(n log n)
K-03   any-overlap false alarms hide alarm duration                    SzCORE counts (merge 90 s, split 300 s,
                                                                       tolerances 30/60 s) are primary; any-overlap
                                                                       kept as secondary; time-in-warning always
K-12   duration = max(end) (not frame invariant)                       duration = scored span of each gap-free
                                                                       segment; times re-based per segment
K-04   F1 = NaN when seizures exist but none detected; dropped         F1 = 0; macro zero-filled and pooled micro
K-07   latency measured from the event start (not causal)              latency to the earliest moment the alarm
                                                                       could be raised; legacy kept for continuity
K-02   operating point at a 100 % sensitivity target                   pre-specified false-alarm budgets, threshold
                                                                       selected on the OTHER subjects (or on a
                                                                       disjoint selection cohort), subject-level
                                                                       bootstrap intervals
=====  ==============================================================  ===========

Version 1.1.0 implements ``research/PROTOCOL.md`` Amendment 3 and the required
findings of ``research/reviews/evalcore_v1/REVIEW.md`` (F01-F09, F11-F16).

Definitions (nothing ever crosses a segment boundary)
-----------------------------------------------------
* **Scores must be finite** (Amendment 3.3).  A non-finite score anywhere is
  refused with :class:`NonFiniteScoreError`; no window is ever dropped.
* Windows of a recording are ordered by start time; window starts must be
  distinct and window ends non-decreasing (fixed-length windows); every window
  must have end > start.
* **Segments** (Amendment 3.6).  A recording is split wherever the gap between
  consecutive window starts is larger than the recording's window step (its
  smallest start-to-start difference).  Each segment is processed as an
  independent recording: smoothing, gating, events, the causal look-ahead and
  scored time never cross a gap.  Unscored time is not counted.
* **Time arithmetic.**  Each segment's times are re-based to its first window
  and held as integer microseconds.  Every duration and overlap comparison is
  then exact on that grid, which acts as a +/-0.5 us tolerance: a constant time
  shift of the input (even one that is not exactly representable) cannot change
  any count, provided its rounding error is below 0.5 us (true for |t| < ~1e8 s
  and times on a >= 1 us grid).
* ``smoothed`` = centred moving average of ``smoothing_window`` windows,
  shrinking at the segment edges (bit-identical to
  ``sdlib.postprocess.moving_average``).
* gate: window ``i`` is in alarm at threshold ``t`` when at least ``k`` of the
  trailing ``n`` smoothed values are ``>= t``.  Its **activation level**
  ``a_i`` is the k-th largest of those trailing smoothed values (``-inf`` when
  fewer than ``k`` exist), so window ``i`` alarms at ``t`` iff ``a_i >= t``.
* level-1 events: runs of alarmed windows, bridged across gaps of at most
  ``merge_gap_seconds``, kept when ``end - start >= min_event_seconds``
  (identical to ``sdlib.postprocess.scores_to_events`` on gap-free input).
* annotated events: runs of positive-label windows bridged across gaps <= 0 s.
* any-overlap (secondary): an annotated event is detected when a level-1 event
  overlaps it by more than 0 s; a level-1 event overlapping none is a false
  alarm (identical to ``sdlib.evaluate.match_events``).
* SzCORE (primary): level-1 events closer than 90 s are merged, then cut into
  units of at most 300 s; annotated events are widened by 30 s before / 60 s
  after (clamped at the segment start); a reference is detected when a unit
  overlaps it; a unit overlapping no widened reference is a false alarm.  The
  counts (references, detected references, false positives) are identical to
  ``sdlib.evaluate.szcore_counts`` and, with references used as annotated, to
  the reference scorer ``timescoring`` 0.0.7 (review parity run).
* precision and F1.  The subject-averaged aggregate (Amendment 3.4) uses the
  reference scorer's definitions: precision = TP / (TP + FP) with TP = detected
  references and FP = false-alarm units; F1 = 2 TP / (2 TP + FP + FN).  The
  pooled ``micro_f1`` / ``macro_f1_zero_filled`` endpoints keep v1.0's
  definition, precision = true-alarm units / units (review finding F08): they
  differ from the reference definition when a reference is covered by several
  units or one unit covers several references (<= 0.007 on the stored scores).
  Remaining documented deviations from ``timescoring``: references are not
  merged/split (it splits a 752 s chb11 seizure into 3 references), and times
  are continuous rather than rasterised at 10 Hz.  The note in
  ``sdlib/evaluate.py`` claiming a different false-positive definition is not
  a real deviation for ``timescoring`` >= 0.0.6 (review F08).
* duration of a segment = ``max(end) - min(start)``.  Rates are per 24 h of
  scored time.  time-in-warning = total duration of level-1 events / scored
  time, reported beside every operating point.
* causal alarm time of a level-1 event = availability time of its first
  alarmed window ``m`` whose extent from the event start reaches
  ``min_event_seconds``; window ``m``'s gate is known once the raw score of
  window ``m + right`` (``right`` = centred-smoothing look-ahead) is complete,
  i.e. at that window's end (clipped at the segment's last window).
* **latency** (Amendment 3.5) is averaged over the detections the reported
  sensitivity counts (SzCORE detections): for a detected reference, the causal
  alarm time of the first level-1 event that ends after the widened
  reference's start (the first event touching it, or, when the detection comes
  only through a 90 s merge across the reference, the event that closes that
  merge), minus onset, floored at 0.  The legacy latency (event start minus
  onset, over any-overlap detections) is reported alongside for continuity.
* detection level of an annotated event = the highest threshold at which it is
  detected.  Detection is monotone in the threshold (lowering it only grows and
  merges alarms), so the level is found exactly by bisection over the distinct
  activation levels of its segment.

Threshold rules
---------------
``{"kind": "budget", "fa_per_24h": B}`` (the protocol's rule, Amendment 3.2)
    Candidates are the detection levels of the annotated events in the SELECT
    rows.  Among the candidates whose pooled SzCORE false-alarm rate on the
    select rows is ``<= B``, those reaching the highest select-row sensitivity
    are kept and the highest of them is used (fewest alarms for the same
    selection-set result).  If no candidate is within budget the threshold is
    ``+inf`` (no alarm) and the selection is flagged infeasible.  This is the
    best select-row sensitivity among the candidates, which is not always the
    best over every possible threshold: false alarms are not monotone in the
    threshold, so the top of a sensitivity step can be over budget while a
    threshold inside the step is not (review F02: 1 of 460 selections on the
    stored scores).
``{"kind": "sensitivity", "target": s, "candidates": "smoothed"}``
    Highest threshold whose select-row sensitivity is ``>= s``: exactly the
    m-th largest detection level, ``m = min{m : m / n >= s}``.  With
    ``candidates="legacy_raw"`` (unique raw positive-window scores, the old
    grid) or an explicit array, the highest candidate ``<=`` that level, with
    the old selector's fallback (lowest false-alarm count, then higher
    sensitivity, then higher threshold) when no candidate reaches the target;
    this reproduces ``sdlib.evaluate.select_threshold_event`` and is kept only
    to re-derive historical numbers.
``{"kind": "fixed", "threshold": t}``
    A pre-specified threshold (no selection).  A :class:`SelectedThreshold`
    passed here is checked against the report rows under the report's alias map.

Known limit (Amendment 3, stated limit; review F10): under SzCORE counting a
longer alarm can merge two false alarms into one or turn a false alarm into a
detection, so the count does not strictly satisfy "cannot improve when an alarm
gets longer".  Time-in-warning is reported beside every operating point.

Pure NumPy + stdlib; scikit-learn is used only for ROC-AUC / PR-AUC.
"""
from __future__ import annotations

import hashlib
import math
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

EVALUATOR_VERSION = "1.2.0"

#: Mirrors ``config.yaml: postprocess`` at the time the evaluator was frozen.
POSTPROCESS_DEFAULTS: Dict[str, object] = {
    "smoothing_window": 3,
    "k_of_n": (3, 5),
    "min_event_seconds": 6.0,
    "merge_gap_seconds": 4.0,
}

#: Mirrors ``config.yaml: evaluation.szcore`` (SzCORE, Dan et al. 2024).
SZCORE_DEFAULTS: Dict[str, float] = {
    "preictal_tolerance_sec": 30.0,
    "postictal_tolerance_sec": 60.0,
    "merge_gap_sec": 90.0,
    "split_max_sec": 300.0,
}

#: Pre-registered false-alarm budgets (SzCORE false alarms per 24 h).
DEFAULT_BUDGETS: Tuple[float, ...] = (1, 2, 5, 24)

#: CHB-MIT documents chb21 as a later recording of the chb01 child.
DEFAULT_SUBJECT_ALIASES: Dict[str, str] = {"chb21": "chb01"}

CI_LEVEL = 0.95
#: An interval needs at least this many report subjects ...
CI_MIN_SUBJECTS = 3
#: ... and at most this fraction of undefined bootstrap replicates.
CI_MAX_UNDEFINED_FRACTION = 0.05

_US = 1_000_000                       # integer time ticks per second
#: Amendment 5.1: a start difference above GAP_FACTOR x the median step can be a gap.
GAP_FACTOR = 1.5
#: Windows whose start/end differ by at most this many us (one quantum of the
#: integer time base) touch; touching or overlapping windows are never separated.
_TOUCH_TOL_US = 1
#: Smoothing: the legacy cumulative-sum value is kept only within this relative distance
#: of the exact windowed mean (review N18).
SMOOTHING_REL_TOL = 1e-9
_DAY_US = 86_400 * _US


class SelectionLeakError(ValueError):
    """Raised when selection rows and report rows share a subject or recording."""


class NonFiniteScoreError(ValueError):
    """Raised when any score is NaN or infinite (Amendment 3.3: the candidate is invalid)."""


# =============================================================================
# Inputs
# =============================================================================

def _check_finite(case, scores, groups=None):
    bad = ~np.isfinite(scores)
    if bad.any():
        where = f" (first in recording {groups[np.flatnonzero(bad)[0]]!r})" if groups is not None else ""
        raise NonFiniteScoreError(
            f"{case}: {int(bad.sum())} non-finite score(s){where}; non-finite scores are invalid "
            "(PROTOCOL Amendment 3.3) and are never dropped")


@dataclass
class FoldScores:
    """Held-out (or out-of-fold) per-window scores of one case.

    ``case`` is the case name (e.g. ``"chb21"``); its subject comes from the
    alias map.  ``groups`` names the recording of each window.  Scores must be
    finite.
    """

    case: str
    scores: np.ndarray
    y: np.ndarray
    window_times: np.ndarray
    groups: np.ndarray
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.case = str(self.case)
        self.scores = np.asarray(self.scores, dtype=float).reshape(-1)
        y = np.asarray(self.y)
        if y.ndim != 1 or y.shape[0] != self.scores.shape[0]:
            raise ValueError(f"{self.case}: y must be 1-D with one label per score")
        if y.size and not np.isin(y, (0, 1)).all():
            raise ValueError(f"{self.case}: y must be binary 0/1")
        self.y = y.astype(np.int8)
        wt = np.asarray(self.window_times, dtype=float)
        if wt.ndim != 2 or wt.shape != (self.scores.shape[0], 2):
            raise ValueError(f"{self.case}: window_times must have shape (n_windows, 2)")
        if not np.isfinite(wt).all():
            raise ValueError(f"{self.case}: window_times must be finite")
        if (wt[:, 1] <= wt[:, 0]).any():
            raise ValueError(f"{self.case}: every window must have end > start")
        self.window_times = wt
        g = np.asarray(self.groups)
        if g.ndim != 1 or g.shape[0] != self.scores.shape[0]:
            raise ValueError(f"{self.case}: groups must be 1-D with one recording id per score")
        self.groups = g.astype(str)
        _check_finite(self.case, self.scores, self.groups)


def load_fold_scores(path, case=None) -> FoldScores:
    """Read one ``scores.npz`` (keys ``scores, y, window_times, groups``).

    ``case`` defaults to the name of the directory holding the file
    (``.../lopo_m5_none/chb07/scores.npz`` -> ``"chb07"``).  Stored
    ``threshold`` / ``step_seconds`` go to ``meta``.
    """
    path = os.fspath(path)
    with np.load(path, allow_pickle=False) as z:
        meta = {}
        for key in ("threshold", "step_seconds"):
            if key in z.files:
                meta[key] = float(z[key])
        fold = FoldScores(
            case=case if case is not None else os.path.basename(os.path.dirname(os.path.abspath(path))),
            scores=z["scores"], y=z["y"], window_times=z["window_times"], groups=z["groups"],
            meta=meta)
    return fold


def load_oof_csv(path, case=None) -> FoldScores:
    """Read a patient-specific ``oof_predictions.csv`` (file,start_s,end_s,y_true,score)."""
    import csv

    path = os.fspath(path)
    files, wt, y, sc = [], [], [], []
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            files.append(row["file"])
            wt.append((float(row["start_s"]), float(row["end_s"])))
            y.append(int(row["y_true"]))
            sc.append(float(row["score"]) if row["score"] not in ("", "nan", "NaN") else float("nan"))
    return FoldScores(
        case=case if case is not None else os.path.basename(os.path.dirname(os.path.abspath(path))),
        scores=np.asarray(sc, float), y=np.asarray(y, int),
        window_times=np.asarray(wt, float).reshape(-1, 2), groups=np.asarray(files))


# =============================================================================
# Parameters, budgets and the subject registry
# =============================================================================

def _us(seconds: float) -> int:
    return int(round(float(seconds) * _US))


def _resolve_postprocess(postprocess) -> Dict[str, object]:
    out = dict(POSTPROCESS_DEFAULTS)
    if postprocess:
        unknown = set(postprocess) - set(POSTPROCESS_DEFAULTS)
        if unknown:
            raise ValueError(f"unknown postprocess keys: {sorted(unknown)}")
        out.update({k: v for k, v in postprocess.items()})
    w = int(out["smoothing_window"])
    kn = out["k_of_n"]
    k, n = (int(kn[0]), int(kn[1])) if kn else (1, 1)
    if w < 1 or k < 1 or n < 1 or k > n:
        raise ValueError(f"invalid postprocess parameters: {out}")
    mine, mgap = float(out["min_event_seconds"]), float(out["merge_gap_seconds"])
    if not (math.isfinite(mine) and math.isfinite(mgap)):
        raise ValueError("min_event_seconds and merge_gap_seconds must be finite")
    return {"smoothing_window": w, "k_of_n": (k, n), "min_event_seconds": mine,
            "merge_gap_seconds": mgap}


def _resolve_szcore(szcore) -> Dict[str, float]:
    out = dict(SZCORE_DEFAULTS)
    if szcore:
        unknown = set(szcore) - set(SZCORE_DEFAULTS)
        if unknown:
            raise ValueError(f"unknown szcore keys: {sorted(unknown)}")
        out.update({k: float(v) for k, v in szcore.items() if v is not None})
    for k, v in out.items():
        if not math.isfinite(v):
            raise ValueError(f"szcore parameter {k} must be finite")
    return out


def _resolve_aliases(subject_aliases) -> Dict[str, str]:
    """``None`` -> the CHB-MIT default map; ``{}`` explicitly disables aliasing."""
    aliases = dict(DEFAULT_SUBJECT_ALIASES) if subject_aliases is None else {
        str(k): str(v) for k, v in dict(subject_aliases).items()}
    for src, dst in aliases.items():
        if dst in aliases and aliases[dst] != dst:
            raise ValueError(f"alias chain {src} -> {dst} -> {aliases[dst]} is not allowed")
    return aliases


def subject_of(case: str, subject_aliases=None) -> str:
    """Subject id of a case under the alias map (default: chb21 -> chb01)."""
    return _resolve_aliases(subject_aliases).get(str(case), str(case))


def budget_key(b) -> str:
    """Canonical endpoint key of a budget: ``5``, ``5.0`` and ``np.int64(5)`` -> ``"5"``."""
    b = float(b)
    return str(int(b)) if b.is_integer() else repr(b)


def _check_budgets(budgets) -> Tuple[float, ...]:
    budgets = tuple(budgets)
    if not budgets:
        raise ValueError("at least one budget is required")
    out = []
    for b in budgets:
        if isinstance(b, bool) or not isinstance(b, (int, float, np.integer, np.floating)):
            raise ValueError(f"invalid budget {b!r}")
        b = float(b)
        if not (math.isfinite(b) and b >= 0):
            raise ValueError(f"invalid budget {b!r}")
        out.append(b)
    keys = [budget_key(b) for b in out]
    if len(set(keys)) != len(keys):
        raise ValueError(f"duplicate budgets: {budgets!r}")
    return tuple(out)


# =============================================================================
# Per-segment preparation (done ONCE): order, split at gaps, re-base, smooth, gate
# =============================================================================

def _moving_average(x: np.ndarray, window: int) -> np.ndarray:
    """Centred moving average, shrinking at the edges, guarded against cancellation (N18).

    Same definition as ``sdlib.postprocess.moving_average``.  The legacy form is a
    difference of a GLOBAL cumulative sum, so one huge finite score (1e16) destroys
    every later window.  v1.2 also forms each window's sum from its own values
    (no cancellation across the recording) and keeps the legacy value only where
    the two agree to ``SMOOTHING_REL_TOL`` (relative, floor 1):

    * on ordinary scores the legacy value always agrees, so the result is
      bit-identical to ``sdlib.postprocess.moving_average`` (property-tested), and
      the historical gates, which depend on its rounding at exact ties, reproduce;
    * nowhere can the result differ from the exact windowed mean by more than
      ``SMOOTHING_REL_TOL * max(1, |mean|)`` (property-tested), whatever the scores.
    """
    x = np.asarray(x, dtype=float)
    if window == 1 or x.size == 0:
        return x.copy()
    left = window // 2
    right = window - 1 - left
    n = x.size
    idx = np.arange(n)
    lo = np.maximum(0, idx - left)
    hi = np.minimum(n - 1, idx + right)
    counts = (hi - lo + 1).astype(float)
    padded = np.concatenate((np.zeros(left), x, np.zeros(right)))
    local = np.lib.stride_tricks.sliding_window_view(padded, window).sum(axis=1) / counts
    with np.errstate(invalid="ignore", over="ignore"):
        cs = np.concatenate(([0.0], np.cumsum(x)))
        legacy = (cs[hi + 1] - cs[lo]) / counts
        agree = np.abs(legacy - local) <= SMOOTHING_REL_TOL * np.maximum(1.0, np.abs(local))
    return np.where(agree, legacy, local)


def _activation(smoothed: np.ndarray, k: int, n: int) -> np.ndarray:
    """Per-window gate activation level: k-th largest of the trailing n smoothed values.

    ``count(trailing >= t) >= k``  <=>  ``kth_largest(trailing) >= t``, exactly.
    Fewer than ``k`` available values gives ``-inf`` (never alarms).
    """
    if k == 1 and n == 1:
        return smoothed.copy()
    padded = np.concatenate((np.full(n - 1, -np.inf), smoothed))
    view = np.lib.stride_tricks.sliding_window_view(padded, n)
    return np.sort(view, axis=1)[:, n - k].copy()


class _Rec:
    """One gap-free segment of a recording, prepared once (times in integer us)."""

    __slots__ = ("case", "group", "seg", "subject", "start", "end", "raw", "y", "act")

    def __init__(self, case, group, seg, subject, scores, y, start_us, end_us, pp):
        self.case, self.group, self.seg, self.subject = case, group, seg, subject
        self.start = np.ascontiguousarray(start_us - start_us[0])
        self.end = np.ascontiguousarray(end_us - start_us[0])
        self.raw = np.asarray(scores, dtype=float)
        self.y = np.asarray(y).astype(np.int8)
        k, n = pp["k_of_n"]
        self.act = _activation(_moving_average(self.raw, pp["smoothing_window"]), k, n)

    @property
    def key(self):
        return (self.case, self.group)


def _segments(case, group, subject, scores, y, wt, pp) -> List[_Rec]:
    """Order one recording, refuse malformed windows, split it at time gaps."""
    _check_finite(case, scores)
    order = np.argsort(wt[:, 0], kind="stable")
    wt, scores, y = wt[order], scores[order], y[order]
    r0 = wt[0, 0]
    s_us = np.rint((wt[:, 0] - r0) * _US).astype(np.int64)
    e_us = np.rint((wt[:, 1] - r0) * _US).astype(np.int64)
    if (e_us <= s_us).any():
        raise ValueError(f"{case}/{group}: every window must have end > start")
    if s_us.size > 1:
        d = np.diff(s_us)
        if not (d > 0).all():
            raise ValueError(f"{case}/{group}: window start times must be distinct")
        if not (np.diff(e_us) >= 0).all():
            raise ValueError(f"{case}/{group}: window end times must be non-decreasing "
                             "when windows are ordered by start")
        # Amendment 5.1: step = median start difference; a gap needs a start difference
        # above 1.5 steps AND the later window starting after the earlier one ends.
        step = float(np.median(d))
        gap = (d > GAP_FACTOR * step) & ((s_us[1:] - e_us[:-1]) > _TOUCH_TOL_US)
        cuts = np.flatnonzero(gap) + 1
    else:
        cuts = np.zeros(0, dtype=np.int64)
    bounds = np.r_[0, cuts, s_us.size]
    return [_Rec(case, group, i, subject, scores[a:b], y[a:b], s_us[a:b], e_us[a:b], pp)
            for i, (a, b) in enumerate(zip(bounds[:-1], bounds[1:]))]


# =============================================================================
# Blocks: concatenated segments evaluated in one vectorised pass
# =============================================================================

class _Counts:
    """Counts of one block at one threshold (sums over its segments)."""

    __slots__ = ("n_true", "ov_det", "ov_fa", "ov_pred", "warn_us", "sz_det", "sz_units",
                 "sz_true_alarms", "sz_fa", "lat_legacy", "lat_causal_ov", "lat_causal",
                 "ov_detected", "sz_detected")

    @property
    def warn_s(self):
        return self.warn_us / _US


class _Block:
    """Segments concatenated with index offsets; every quantity that does not
    depend on the threshold is computed here once."""

    def __init__(self, recs: List[_Rec], pp, sz):
        self.recs = recs
        self.pp, self.sz = pp, sz
        self.gap_us = _us(pp["merge_gap_seconds"])
        self.min_us = _us(pp["min_event_seconds"])
        self.szgap_us = _us(sz["merge_gap_sec"])
        self.split_us = _us(sz["split_max_sec"])
        lens = np.array([r.start.size for r in recs], dtype=np.int64)
        off = np.concatenate(([0], np.cumsum(lens)))
        self.n = int(off[-1])

        def cat(name, dt):
            return (np.concatenate([getattr(r, name) for r in recs]).astype(dt) if recs
                    else np.zeros(0, dt))

        self.start, self.end = cat("start", np.int64), cat("end", np.int64)
        self.raw, self.act = cat("raw", float), cat("act", float)
        self.y = cat("y", np.int8)
        R = len(recs)
        self.rec = np.repeat(np.arange(R), lens)
        self.rec_first = off[:-1]
        self.rec_last = off[1:] - 1
        w = pp["smoothing_window"]
        right = w - 1 - w // 2
        self.right = right
        if self.n:
            look = np.minimum(np.arange(self.n) + right, self.rec_last[self.rec])
            self.avail = self.end[look]
        else:
            self.avail = np.zeros(0, dtype=np.int64)
        A = np.empty(self.n, dtype=np.int64)   # first j (same segment) with end[j] > start[x]
        B = np.empty(self.n, dtype=np.int64)   # last  j (same segment) with start[j] < end[x]
        tf, tl, rs, re, RS, RE = [], [], [], [], [], []
        span_us = 0
        pre, post = _us(sz["preictal_tolerance_sec"]), _us(sz["postictal_tolerance_sec"])
        for r_i, r in enumerate(recs):
            o = int(off[r_i])
            A[o:o + r.start.size] = np.searchsorted(r.end, r.start, side="right") + o
            B[o:o + r.start.size] = np.searchsorted(r.start, r.end, side="left") - 1 + o
            span_us += int(r.end.max() - r.start.min())
            pos = np.flatnonzero(r.y == 1)
            if pos.size:
                f_loc, l_loc = _runs(pos, r.start, r.end, 0, None)
                for a, b in zip(f_loc.tolist(), l_loc.tolist()):
                    ts, te = int(r.start[a]), int(r.end[b])
                    tf.append(a + o)
                    tl.append(b + o)
                    lo_t = max(int(r.start[0]), ts - pre)
                    hi_t = te + post
                    rs.append(lo_t)
                    re.append(hi_t)
                    RS.append(int(np.searchsorted(r.start, hi_t, side="left")) - 1 + o)
                    RE.append(int(np.searchsorted(r.end, lo_t, side="right")) + o)
        self.A, self.B = A, B
        self.tf = np.asarray(tf, dtype=np.int64)
        self.tl = np.asarray(tl, dtype=np.int64)
        self.ts = self.start[self.tf] if self.tf.size else np.zeros(0, dtype=np.int64)
        self.te = self.end[self.tl] if self.tl.size else np.zeros(0, dtype=np.int64)
        self.rs = np.asarray(rs, dtype=np.int64)
        self.re = np.asarray(re, dtype=np.int64)
        self.RS = np.asarray(RS, dtype=np.int64)
        self.RE = np.asarray(RE, dtype=np.int64)
        self.n_true = int(self.tf.size)
        self.span_us = span_us
        self.seconds = span_us / _US
        self.act_max = float(self.act.max()) if self.n else -np.inf
        self._levels: Dict[str, np.ndarray] = {}

    # ------------------------------------------------------------------ events
    def _level1(self, t: float):
        """Valid level-1 events at threshold ``t``: (first, last, start, end, alarm_time), us."""
        act_idx = np.flatnonzero(self.act >= t)
        if act_idx.size == 0:
            e = np.zeros(0, dtype=np.int64)
            return e, e, e, e, e
        f, l, k_first, new = _runs(act_idx, self.start, self.end, self.gap_us, self.rec,
                                   return_positions=True)
        es, ee = self.start[f], self.end[l]
        valid = (ee - es) >= self.min_us
        ev_of_k = np.cumsum(new) - 1
        ok_pos = np.flatnonzero((self.end[act_idx] - es[ev_of_k]) >= self.min_us)
        fv, lv, esv, eev, kfv = f[valid], l[valid], es[valid], ee[valid], k_first[valid]
        if fv.size:
            m = act_idx[ok_pos[np.searchsorted(ok_pos, kfv)]]
            alarm = self.avail[m]
        else:
            alarm = np.zeros(0, dtype=np.int64)
        return fv, lv, esv, eev, alarm

    def score(self, t: float) -> _Counts:
        t = float(t)
        if math.isnan(t) or t == -math.inf:
            raise ValueError("threshold must be finite or +inf")
        c = _Counts()
        c.n_true = self.n_true
        fv, lv, es, ee, alarm = self._level1(t)
        nT = self.n_true
        npred = fv.size
        c.ov_pred = int(npred)
        c.warn_us = int(np.sum(ee - es)) if npred else 0
        empty = np.zeros(0)
        # ---------------- any-overlap matching (index arithmetic, exact) ----
        if npred and nT:
            lo = np.searchsorted(self.tl, self.A[fv], side="left")
            hi = np.searchsorted(self.tf, self.B[lv], side="right")
            hit = lo < hi
            cover = np.zeros(nT + 1, dtype=np.int64)
            np.add.at(cover, lo[hit], 1)
            np.add.at(cover, hi[hit], -1)
            ov_detected = np.cumsum(cover)[:nT] > 0
            c.ov_fa = int((~hit).sum())
            det_idx = np.flatnonzero(ov_detected)
            if det_idx.size:
                p = np.searchsorted(hi, det_idx, side="right")
                c.lat_legacy = np.maximum(0, es[p] - self.ts[det_idx]) / _US
                c.lat_causal_ov = np.maximum(0, alarm[p] - self.ts[det_idx]) / _US
            else:
                c.lat_legacy = c.lat_causal_ov = empty
        else:
            ov_detected = np.zeros(nT, dtype=bool)
            c.ov_fa = int(npred)
            c.lat_legacy = c.lat_causal_ov = empty
        c.ov_det = int(ov_detected.sum())
        c.ov_detected = ov_detected
        # ---------------- SzCORE: merge (< 90 s), split (> 300 s), tolerances -
        if npred:
            rv = self.rec[fv]
            link = (rv[1:] == rv[:-1]) & ((es[1:] - ee[:-1]) < self.szgap_us)
            gnew = np.ones(npred, dtype=bool)
            gnew[1:] = ~link
            g0 = np.flatnonzero(gnew)
            g1 = np.r_[g0[1:] - 1, npred - 1]
            gf, gl = fv[g0], lv[g1]
            gs, ge = es[g0], ee[g1]
            if nT:
                lo2 = np.searchsorted(self.RS, gf, side="left")
                hi2 = np.searchsorted(self.RE, gl, side="right")
                ghit = lo2 < hi2
                cover = np.zeros(nT + 1, dtype=np.int64)
                np.add.at(cover, lo2[ghit], 1)
                np.add.at(cover, hi2[ghit], -1)
                sz_detected = np.cumsum(cover)[:nT] > 0
            else:
                lo2 = hi2 = np.zeros(g0.size, dtype=np.int64)
                ghit = np.zeros(g0.size, dtype=bool)
                sz_detected = np.zeros(0, dtype=bool)
            split = self.split_us
            if split > 0:
                long_g = np.flatnonzero((ge - gs) > split)
            else:
                long_g = np.zeros(0, dtype=np.int64)
            n_units = int(g0.size)
            n_ta = int(ghit.sum())
            for gi in long_g.tolist():
                cur, end = int(gs[gi]), int(ge[gi])
                units = []
                while end - cur > split:
                    units.append((cur, cur + split))
                    cur += split
                units.append((cur, end))
                n_units += len(units) - 1
                n_ta -= int(ghit[gi])
                r_lo, r_hi = int(lo2[gi]), int(hi2[gi])
                if r_lo >= r_hi:
                    continue
                rs_g, re_g = self.rs[r_lo:r_hi], self.re[r_lo:r_hi]
                for us, ue in units:
                    if np.any((us < re_g) & (rs_g < ue)):
                        n_ta += 1
            c.sz_units = n_units
            c.sz_true_alarms = n_ta
            c.sz_fa = n_units - n_ta
            sd = np.flatnonzero(sz_detected)
            if sd.size:
                # first valid event that ends after the widened reference's start
                p2 = np.searchsorted(lv, self.RE[sd], side="left")
                c.lat_causal = np.maximum(0, alarm[p2] - self.ts[sd]) / _US
            else:
                c.lat_causal = empty
        else:
            sz_detected = np.zeros(nT, dtype=bool)
            c.sz_units = c.sz_true_alarms = c.sz_fa = 0
            c.lat_causal = empty
        c.sz_det = int(sz_detected.sum())
        c.sz_detected = sz_detected
        return c

    # ----------------------------------------------------------- levels
    def levels(self, metric: str = "szcore") -> np.ndarray:
        """Detection level of every annotated event (``-inf`` = never detected)."""
        if metric not in ("szcore", "any_overlap"):
            raise ValueError(f"unknown metric {metric!r}")
        if metric in self._levels:
            return self._levels[metric]
        out = np.full(self.n_true, -np.inf)
        attr = "sz_detected" if metric == "szcore" else "ov_detected"
        if self.n_true:
            t_rec = self.rec[self.tf]
            for r_i in np.unique(t_rec).tolist():
                sub = _Block([self.recs[r_i]], self.pp, self.sz)
                vals = np.unique(sub.act[np.isfinite(sub.act)])
                ev_global = np.flatnonzero(t_rec == r_i)
                cache = {}

                def det(i):
                    if i not in cache:
                        cache[i] = getattr(sub.score(vals[i]), attr)
                    return cache[i]

                for j_loc, j_glob in enumerate(ev_global.tolist()):
                    if vals.size == 0 or not det(0)[j_loc]:
                        continue
                    lo, hi = 0, vals.size - 1          # det(lo) is True
                    while lo < hi:
                        mid = (lo + hi + 1) // 2
                        if det(mid)[j_loc]:
                            lo = mid
                        else:
                            hi = mid - 1
                    out[j_glob] = vals[lo]
        self._levels[metric] = out
        return out

    def positive_raw_scores(self) -> np.ndarray:
        return self.raw[self.y == 1]


def _runs(idx, start, end, gap, rec, return_positions=False):
    """Group sorted window indices into bridged runs.

    Consecutive indices always join (segments are gap-free); otherwise
    ``start[j] - end[i] <= gap`` bridges (the reference ``merge_events`` rule,
    ends being monotone).  When ``rec`` is given, runs never cross segments.
    """
    if idx.size == 0:
        e = np.zeros(0, dtype=np.int64)
        return (e, e, e, np.zeros(0, dtype=bool)) if return_positions else (e, e)
    nxt, prv = idx[1:], idx[:-1]
    link = (nxt == prv + 1) | ((start[nxt] - end[prv]) <= gap)
    if rec is not None:
        link &= rec[nxt] == rec[prv]
    new = np.ones(idx.size, dtype=bool)
    new[1:] = ~link
    k_first = np.flatnonzero(new)
    k_last = np.r_[k_first[1:] - 1, idx.size - 1]
    if return_positions:
        return idx[k_first], idx[k_last], k_first, new
    return idx[k_first], idx[k_last]


# =============================================================================
# Collections of folds
# =============================================================================

class _Data:
    """Folds -> recordings -> segments -> subjects, prepared once."""

    def __init__(self, folds: Sequence[FoldScores], pp, sz, aliases):
        folds = list(folds)
        if not folds:
            raise ValueError("no folds given")
        cases = [f.case for f in folds]
        if len(set(cases)) != len(cases):
            raise ValueError("duplicate case names in folds")
        self.pp, self.sz, self.aliases = pp, sz, aliases
        self.recs: Dict[Tuple[str, str], List[_Rec]] = {}
        self.case_subject: Dict[str, str] = {}
        self.folds = {f.case: f for f in folds}
        for f in folds:
            _check_finite(f.case, f.scores, f.groups)     # also catches scores changed after construction
            subj = aliases.get(f.case, f.case)
            self.case_subject[f.case] = subj
            for g in sorted(set(f.groups.tolist())):
                m = f.groups == g
                self.recs[(f.case, g)] = _segments(f.case, g, subj, f.scores[m], f.y[m],
                                                   f.window_times[m], pp)
        self.subjects = sorted(set(self.case_subject.values()))

    def cases_of(self, subject):
        return sorted(c for c, s in self.case_subject.items() if s == subject)

    def segments(self, keys) -> List[_Rec]:
        return [seg for k in sorted(set(keys)) for seg in self.recs[k]]

    def recs_of_subjects(self, subjects) -> List[_Rec]:
        subjects = set(subjects)
        return self.segments(k for k in self.recs if self.case_subject[k[0]] in subjects)

    def block(self, recs: List[_Rec]) -> _Block:
        return _Block(recs, self.pp, self.sz)


def prepare(folds, *, postprocess=None, szcore=None, subject_aliases=None) -> "_Data":
    """Split, order, smooth and gate every recording once, for repeated
    :func:`select_threshold` / :func:`evaluate` calls on the same folds."""
    return _Data(folds, _resolve_postprocess(postprocess), _resolve_szcore(szcore),
                 _resolve_aliases(subject_aliases))


def _as_data(folds, pp, sz, aliases) -> "_Data":
    if isinstance(folds, _Data):
        if folds.pp != pp or folds.sz != sz or folds.aliases != aliases:
            raise ValueError("prepared folds were built with different parameters")
        for f in folds.folds.values():
            _check_finite(f.case, f.scores, f.groups)
        return folds
    return _Data(folds, pp, sz, aliases)


# =============================================================================
# Selection / report row sets and provenance
# =============================================================================

@dataclass(frozen=True)
class SelectedThreshold:
    """A threshold together with the rows it was selected on.

    ``recordings`` holds ``(case, group)`` keys, so the provenance can be
    re-resolved under whatever alias map is in force when it is reported.
    """

    value: float
    unit: str
    subjects: frozenset
    recordings: frozenset
    info: dict = field(default_factory=dict, compare=False, hash=False)

    def __float__(self):
        return float(self.value)


def _rows(data: _Data, units, unit: str) -> Tuple[List[_Rec], frozenset, frozenset]:
    """Resolve a row set to segments, subject ids and recording keys."""
    if unit not in ("subject", "recording"):
        raise ValueError("unit must be 'subject' or 'recording'")
    units = list(units or [])
    if unit == "subject":
        subj = set()
        for u in units:
            s = data.aliases.get(str(u), str(u))
            if s not in data.subjects:
                raise ValueError(f"unknown subject {u!r}")
            subj.add(s)
        keys = {k for k in data.recs if data.case_subject[k[0]] in subj}
    else:
        keys = set()
        for u in units:
            key = (str(u[0]), str(u[1]))
            if key not in data.recs:
                raise ValueError(f"unknown recording {u!r}")
            keys.add(key)
        subj = {data.case_subject[k[0]] for k in keys}
    return data.segments(keys), frozenset(subj), frozenset(keys)


def _assert_disjoint(unit, sel_subjects, sel_recs, rep_subjects, rep_recs):
    """Refuse any selection/report overlap.

    ``unit="subject"``: no shared subject (alias map already applied), which
    implies no shared recording.  ``unit="recording"`` (within-subject
    cross-fitting): no shared recording.
    """
    if unit == "subject":
        shared = sel_subjects & rep_subjects
        if shared:
            raise SelectionLeakError(f"select and report share subject(s) {sorted(shared)}")
    else:
        shared_recs = sel_recs & rep_recs
        if shared_recs:
            raise SelectionLeakError(
                f"select and report share {len(shared_recs)} recording(s), e.g. {sorted(shared_recs)[0]}")


# =============================================================================
# Threshold rules
# =============================================================================

def _min_count_for_target(n: int, target: float) -> Optional[int]:
    for m in range(n + 1):
        if m / n >= target:
            return m
    return None


def _select_on_block(blk: _Block, rule: dict) -> Tuple[float, dict]:
    kind = rule.get("kind")
    if kind == "budget":
        return _select_budget(blk, float(rule["fa_per_24h"]), rule.get("metric", "szcore"))
    if kind == "sensitivity":
        return _select_sensitivity(blk, float(rule["target"]), rule.get("candidates", "smoothed"),
                                   rule.get("metric", "any_overlap"),
                                   float(rule.get("fallback_threshold", 0.5)))
    raise ValueError(f"unknown rule kind {kind!r}")


def _within_budget(n_fa, span_us, budget) -> bool:
    """``n_fa / seconds * 86400 <= budget`` without a division (inclusive)."""
    return n_fa * _DAY_US <= budget * span_us


def _select_budget(blk: _Block, budget: float, metric: str) -> Tuple[float, dict]:
    levels = blk.levels(metric)
    cands = np.unique(levels[np.isfinite(levels)])          # ascending
    info = {"rule": "budget", "fa_per_24h": budget, "metric": metric,
            "n_candidates": int(cands.size)}
    best = None                                               # (det, threshold, fa)
    for t in cands.tolist():
        c = blk.score(t)
        fa = c.sz_fa if metric == "szcore" else c.ov_fa
        det = c.sz_det if metric == "szcore" else c.ov_det
        if _within_budget(fa, blk.span_us, budget):
            # highest selection sensitivity; among equals, the highest threshold
            if best is None or det > best[0] or (det == best[0] and t > best[1]):
                best = (det, t, fa)
    if best is None:
        info.update(feasible=False, selection_sensitivity=0.0)
        return math.inf, info
    info.update(feasible=True, selection_sensitivity=best[0] / blk.n_true,
                selection_fa_per_24h=best[2] / blk.seconds * 86400.0)
    return float(best[1]), info


def _select_sensitivity(blk: _Block, target: float, candidates, metric: str,
                        fallback: float) -> Tuple[float, dict]:
    info = {"rule": "sensitivity", "target": target, "metric": metric}
    if isinstance(candidates, str):
        if candidates not in ("smoothed", "legacy_raw"):
            raise ValueError(f"unknown candidate set {candidates!r}")
        info["candidates"] = candidates
    else:
        info["candidates"] = "explicit"
    if isinstance(candidates, str) and candidates == "legacy_raw":
        pos = blk.positive_raw_scores()
        if pos.size == 0:
            info.update(target_reached=False, tuned_for="fixed")
            return float(fallback), info
        cand = np.unique(pos)
    elif isinstance(candidates, str):
        cand = None
    else:
        cand = np.unique(np.asarray(candidates, dtype=float))
        if not np.isfinite(cand).all():
            raise ValueError("explicit candidates must be finite")
    n = blk.n_true
    if n == 0:
        info.update(target_reached=False, tuned_for="fixed")
        return float(fallback), info
    levels = np.sort(blk.levels(metric))[::-1]               # descending
    m = _min_count_for_target(n, target)
    level_m = None
    if m is not None:
        level_m = math.inf if m == 0 else float(levels[m - 1])
    reachable = level_m is not None and level_m > -math.inf
    if cand is None:                                         # exact: detection levels
        if reachable:
            thr = level_m if m > 0 else blk.act_max
            info.update(target_reached=True, n_detected=int(m if m else 0))
            return float(thr), info
        finite = levels[np.isfinite(levels)]
        info.update(target_reached=False)
        return (float(finite.min()) if finite.size else math.inf), info
    info["n_candidates"] = int(cand.size)
    if reachable:
        ok = cand[cand <= level_m]
        if ok.size:
            info.update(target_reached=True)
            return float(ok.max()), info
    # legacy fallback: lowest false alarms, then higher sensitivity, then higher threshold
    best = None
    for t in cand[::-1].tolist():
        c = blk.score(t)
        fa = c.sz_fa if metric == "szcore" else c.ov_fa
        det = c.sz_det if metric == "szcore" else c.ov_det
        key = (fa, -(det / n), -t)
        if best is None or key < best[0]:
            best = (key, t)
    info.update(target_reached=False)
    return float(best[1]), info


# =============================================================================
# Reporting helpers
# =============================================================================

def _f1(n_true, det, units, ta) -> float:
    """Pooled-endpoint F1 (v1.0 definition: precision = true-alarm units / units).

    0 (not NaN) when seizures exist and none is detected."""
    if n_true <= 0:
        return float("nan")
    if det == 0 or units == 0:
        return 0.0
    p, r = ta / units, det / n_true
    return float(2 * p * r / (p + r)) if (p + r) > 0 else 0.0


def _szcore_subject(n_true, tp, fp, seconds):
    """Reference-scorer (timescoring) definitions for one subject (Amendment 3.4)."""
    if n_true > 0:
        sens = tp / n_true
        prec = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
        f1 = 2 * tp / (2 * tp + fp + (n_true - tp))
    else:                                     # seizure-free: false positives per 24 h only
        sens = prec = f1 = float("nan")
    fp24 = fp / seconds * 86400.0 if seconds > 0 else float("nan")
    return sens, prec, f1, fp24


def _count_dict(c: _Counts, seconds: float) -> dict:
    hours = seconds / 3600.0
    sens, prec, f1_ref, _ = _szcore_subject(c.n_true, c.sz_det, c.sz_fa, seconds)
    return {
        "n_true_events": c.n_true,
        "sz_detected": c.sz_det, "sz_units": c.sz_units, "sz_true_alarms": c.sz_true_alarms,
        "sz_false_alarms": c.sz_fa,
        "sz_sensitivity": c.sz_det / c.n_true if c.n_true else None,
        "sz_fa_per_24h": c.sz_fa / seconds * 86400.0 if seconds > 0 else None,
        "sz_f1": _f1(c.n_true, c.sz_det, c.sz_units, c.sz_true_alarms),
        "sz_precision_reference": prec, "sz_f1_reference": f1_ref,
        "ov_detected": c.ov_det, "ov_false_alarms": c.ov_fa, "ov_pred_events": c.ov_pred,
        "ov_sensitivity": c.ov_det / c.n_true if c.n_true else None,
        "ov_fa_per_hour": c.ov_fa / hours if hours > 0 else None,
        "warning_seconds": c.warn_s,
        "time_in_warning": c.warn_s / seconds if seconds > 0 else None,
        "hours": hours,
        "latency_causal_mean_s": float(np.mean(c.lat_causal)) if c.lat_causal.size else None,
        "latency_legacy_mean_s": float(np.mean(c.lat_legacy)) if c.lat_legacy.size else None,
        "n_latency_events": int(c.lat_causal.size),
        "latencies_causal_s": c.lat_causal.tolist(),
        "latencies_causal_anyoverlap_s": c.lat_causal_ov.tolist(),
        "latencies_legacy_s": c.lat_legacy.tolist(),
    }


def _clean(obj):
    """JSON-safe copy: numpy scalars -> Python, NaN/inf -> None."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_clean(v) for v in obj.tolist()]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    return obj


def evaluator_info() -> dict:
    """``sha256`` is over the source with CRLF normalised to LF (Amendment 3.7), so
    every checkout of the same commit agrees; ``sha256_raw`` is over the file bytes."""
    with open(os.path.abspath(__file__), "rb") as fh:
        raw = fh.read()
    return {"version": EVALUATOR_VERSION,
            "sha256": hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest(),
            "sha256_raw": hashlib.sha256(raw).hexdigest(),
            "module": "sdlib.evalcore"}


def _params(pp, sz, aliases) -> dict:
    return {"postprocess": {**pp, "k_of_n": list(pp["k_of_n"])}, "szcore": dict(sz),
            "subject_aliases": dict(aliases)}


# =============================================================================
# The single selection / evaluation entry point
# =============================================================================

def select_threshold(folds, *, select, rule, unit="subject", postprocess=None, szcore=None,
                     subject_aliases=None) -> SelectedThreshold:
    """Choose a threshold on the ``select`` rows only; the result remembers them."""
    pp, sz, aliases = _resolve_postprocess(postprocess), _resolve_szcore(szcore), \
        _resolve_aliases(subject_aliases)
    data = _as_data(folds, pp, sz, aliases)
    recs, subj, rkeys = _rows(data, select, unit)
    if not recs:
        raise ValueError("select row set is empty")
    thr, info = _select_on_block(data.block(recs), rule)
    return SelectedThreshold(float(thr), unit, subj, rkeys, info)


def evaluate(folds, *, select, report, rule, unit="subject", postprocess=None, szcore=None,
             subject_aliases=None) -> dict:
    """Select a threshold on ``select`` rows, report counts on ``report`` rows.

    ``unit="subject"``: rows are subject ids (alias map applied); select and
    report must not share a subject.  ``unit="recording"``: rows are
    ``(case, group)`` pairs (within-subject cross-fitting); they must not share
    a recording.  Overlap raises :class:`SelectionLeakError`.  With
    ``rule={"kind": "fixed", "threshold": t}`` ``select`` must be empty; a
    :class:`SelectedThreshold` passed as ``t`` is checked against ``report``,
    with its provenance re-resolved under THIS call's alias map.
    """
    pp, sz, aliases = _resolve_postprocess(postprocess), _resolve_szcore(szcore), \
        _resolve_aliases(subject_aliases)
    data = _as_data(folds, pp, sz, aliases)
    rep_recs, rep_subj, rep_keys = _rows(data, report, unit)
    if not rep_recs:
        raise ValueError("report row set is empty")
    if rule.get("kind") == "fixed":
        if select:
            raise ValueError("a fixed threshold takes no select rows")
        t = rule["threshold"]
        if isinstance(t, SelectedThreshold):
            prov_subj = frozenset(t.subjects) | frozenset(
                aliases.get(case, case) for case, _ in t.recordings)
            _assert_disjoint("subject" if "subject" in (unit, t.unit) else "recording",
                             prov_subj, t.recordings, rep_subj, rep_keys)
            sel_info = {"rule": "fixed", "provenance_checked": True, **t.info}
        else:
            sel_info = {"rule": "fixed", "prespecified": True}
        thr = float(t)
        sel_subj, sel_keys = frozenset(), frozenset()
    else:
        sel_recs, sel_subj, sel_keys = _rows(data, select, unit)
        if not sel_recs:
            raise ValueError("select row set is empty")
        _assert_disjoint(unit, sel_subj, sel_keys, rep_subj, rep_keys)
        thr, sel_info = _select_on_block(data.block(sel_recs), rule)
    blk = data.block(rep_recs)
    c = blk.score(thr)
    return _clean({
        "threshold": thr,
        "selection": {**sel_info, "unit": unit, "subjects": sorted(sel_subj),
                      "n_recordings": len(sel_keys)},
        "report": {"unit": unit, "subjects": sorted(rep_subj), "n_recordings": len(rep_keys),
                   "n_segments": len(rep_recs), **_count_dict(c, blk.seconds)},
        "params": _params(pp, sz, aliases),
        "evaluator": evaluator_info(),
    })


def subject_curves(folds, thresholds, *, postprocess=None, szcore=None, subject_aliases=None) -> dict:
    """Descriptive per-subject counts at the given thresholds (no selection)."""
    pp, sz, aliases = _resolve_postprocess(postprocess), _resolve_szcore(szcore), \
        _resolve_aliases(subject_aliases)
    data = _Data(folds, pp, sz, aliases)
    thresholds = np.asarray(thresholds, dtype=float)
    out = {}
    for s in data.subjects:
        blk = data.block(data.recs_of_subjects([s]))
        rows = [blk.score(t) for t in thresholds.tolist()]
        out[s] = {
            "n_true_events": blk.n_true, "seconds": blk.seconds,
            "sz_det": np.array([r.sz_det for r in rows]), "sz_fa": np.array([r.sz_fa for r in rows]),
            "sz_units": np.array([r.sz_units for r in rows]),
            "ov_det": np.array([r.ov_det for r in rows]), "ov_fa": np.array([r.ov_fa for r in rows]),
            "ov_pred": np.array([r.ov_pred for r in rows]),
            "warn_s": np.array([r.warn_s for r in rows]),
        }
    return out


# =============================================================================
# Cohort: operating points selected on other subjects + subject bootstrap
# =============================================================================

_MATRIX_KEYS = ("sz_det", "sz_fa", "sz_units", "sz_ta", "ov_det", "ov_fa", "ov_pred", "warn_s",
                "latc_sum", "latc_n", "latl_sum", "latl_n")


class _Cohort:
    """Per-subject count matrices at every candidate threshold (prepared once).

    Two designs:

    * leave-one-subject-out (``select_folds=None``): every subject is both a
      report subject and, for the OTHER subjects, a selection subject;
    * selection cohort (``select_folds`` given, Amendment 3.1): thresholds are
      selected on the select subjects only and reported on the report
      subjects; the two sets are subject-disjoint.
    """

    def __init__(self, folds, pp, sz, aliases, select_folds=None):
        from sklearn.metrics import average_precision_score, roc_auc_score

        folds = list(folds)
        self.loso = select_folds is None
        sel_folds = [] if self.loso else list(select_folds)
        if not self.loso and not sel_folds:
            raise ValueError("select_folds is empty")
        self.data = _Data(folds + sel_folds, pp, sz, aliases)
        self.report_cases = sorted(f.case for f in folds)
        rep_subj = {self.data.case_subject[f.case] for f in folds}
        sel_subj = {self.data.case_subject[f.case] for f in sel_folds}
        if sel_subj & rep_subj:
            raise SelectionLeakError(
                f"select_folds and report folds share subject(s) {sorted(sel_subj & rep_subj)}")
        if sel_folds:
            shared = _shared_recordings(folds, sel_folds)
            if shared:
                raise SelectionLeakError(
                    f"select_folds contain {len(shared)} recording(s) whose window times and labels "
                    f"match a report recording (same recording name or same scores), e.g. {shared[0]} "
                    "(Amendment 5.2)")
        self.subjects = self.data.subjects
        S = len(self.subjects)
        self.is_rep = np.array([s in rep_subj for s in self.subjects])
        self.is_sel = self.is_rep.copy() if self.loso else np.array([s in sel_subj for s in self.subjects])
        if self.loso and self.is_rep.sum() < 2:
            raise ValueError("leave-one-subject-out needs at least 2 subjects (no other subject to select on)")
        self.blocks = [self.data.block(self.data.recs_of_subjects([s])) for s in self.subjects]
        self.n_true = np.array([b.n_true for b in self.blocks], dtype=float)
        self.seconds = np.array([b.seconds for b in self.blocks], dtype=float)
        self.span_us = np.array([b.span_us for b in self.blocks], dtype=float)
        self.levels = [b.levels("szcore") if self.is_sel[i] else np.zeros(0)
                       for i, b in enumerate(self.blocks)]
        allv = [lv[np.isfinite(lv)] for lv in self.levels]
        self.U = np.unique(np.concatenate(allv)) if allv else np.zeros(0)  # ascending candidates
        J = self.U.size
        self.owner = np.zeros((S, J + 1))                          # last column = +inf
        for i, lv in enumerate(self.levels):
            fin = lv[np.isfinite(lv)]
            if fin.size:
                self.owner[i, np.searchsorted(self.U, fin)] = 1.0
        self.M = {k: np.zeros((S, J + 1)) for k in _MATRIX_KEYS}
        for i, b in enumerate(self.blocks):
            for j, t in enumerate(self.U.tolist()):
                if t > b.act_max:
                    break                                          # no alarms at or above
                c = b.score(t)
                for k, v in (("sz_det", c.sz_det), ("sz_fa", c.sz_fa), ("sz_units", c.sz_units),
                             ("sz_ta", c.sz_true_alarms), ("ov_det", c.ov_det), ("ov_fa", c.ov_fa),
                             ("ov_pred", c.ov_pred), ("warn_s", c.warn_s),
                             ("latc_sum", float(np.sum(c.lat_causal))), ("latc_n", c.lat_causal.size),
                             ("latl_sum", float(np.sum(c.lat_legacy))), ("latl_n", c.lat_legacy.size)):
                    self.M[k][i, j] = v
        self.pr_auc = np.full(S, np.nan)
        self.roc_auc = np.full(S, np.nan)
        for i, b in enumerate(self.blocks):
            if self.is_rep[i] and b.n and 0 < b.y.sum() < b.n:
                self.pr_auc[i] = average_precision_score(b.y, b.raw)
                self.roc_auc[i] = roc_auc_score(b.y, b.raw)

    # -- selection (weights = bootstrap multiplicities) ------------------------
    def selection_weights(self, w: np.ndarray) -> np.ndarray:
        """Row s = weights of the subjects whose rows choose subject s's threshold."""
        S = len(self.subjects)
        if self.loso:
            W = np.tile(w, (S, 1))
            np.fill_diagonal(W, 0.0)                               # every copy of s is excluded
        else:
            W = np.tile(w * self.is_sel, (S, 1))                   # the select cohort only
        return W

    def choose(self, w: np.ndarray, budget: float) -> np.ndarray:
        """Column index of each subject's threshold (Amendment 3.2 rule)."""
        W = self.selection_weights(w)
        sel_fa = W @ self.M["sz_fa"]
        sel_det = W @ self.M["sz_det"]
        sel_span = W @ self.span_us
        cand = (W @ self.owner) > 0
        cand[:, -1] = False
        feas = cand & (sel_fa * _DAY_US <= budget * sel_span[:, None])
        has = feas.any(axis=1)
        best = np.where(feas, sel_det, -1.0).max(axis=1)
        top = feas & (sel_det == best[:, None])
        J1 = top.shape[1]
        j = np.where(has, J1 - 1 - np.argmax(top[:, ::-1], axis=1), self.U.size)
        return j

    def endpoints(self, w: np.ndarray, budgets) -> dict:
        rows = np.arange(len(self.subjects))
        wr = w * self.is_rep                                       # report weights
        out = {}
        tot_true = float(wr @ self.n_true)
        tot_sec = float(wr @ self.seconds)
        has_sz = self.n_true > 0
        for b in budgets:
            j = self.choose(w, float(b))
            g = {k: self.M[k][rows, j] for k in _MATRIX_KEYS}
            det, fa = float(wr @ g["sz_det"]), float(wr @ g["sz_fa"])
            units, ta = float(wr @ g["sz_units"]), float(wr @ g["sz_ta"])
            f1 = np.array([_f1(self.n_true[i], g["sz_det"][i], g["sz_units"][i], g["sz_ta"][i])
                           for i in rows])
            wf = wr * has_sz
            latn, lln = float(wr @ g["latc_n"]), float(wr @ g["latl_n"])
            micro_p = ta / units if units > 0 else 0.0
            micro_r = det / tot_true if tot_true > 0 else float("nan")
            ref = np.array([_szcore_subject(self.n_true[i], g["sz_det"][i], g["sz_fa"][i],
                                            self.seconds[i]) for i in rows])
            sa = {}
            for col, name, mask in ((0, "sensitivity", has_sz), (1, "precision", has_sz),
                                    (2, "f1", has_sz), (3, "fp_per_24h", np.ones_like(has_sz))):
                v = ref[:, col]
                ok = mask & np.isfinite(v) & (wr > 0)
                sa[name] = float(wr[ok] @ v[ok] / wr[ok].sum()) if ok.any() else float("nan")
            out[budget_key(b)] = {
                "sens": det / tot_true if tot_true > 0 else float("nan"),
                "fa24h": fa / tot_sec * 86400.0 if tot_sec > 0 else float("nan"),
                "tiw": float(wr @ g["warn_s"]) / tot_sec if tot_sec > 0 else float("nan"),
                "macro_f1": float(np.nansum(wf * f1) / wf.sum()) if wf.sum() > 0 else float("nan"),
                "micro_f1": (2 * micro_p * micro_r / (micro_p + micro_r)
                             if (micro_p + micro_r) > 0 else (0.0 if tot_true > 0 else float("nan"))),
                "lat_causal": float(wr @ g["latc_sum"]) / latn if latn > 0 else float("nan"),
                "lat_legacy": float(wr @ g["latl_sum"]) / lln if lln > 0 else float("nan"),
                "ov_sens": float(wr @ g["ov_det"]) / tot_true if tot_true > 0 else float("nan"),
                "ov_fa_per_hour": float(wr @ g["ov_fa"]) / (tot_sec / 3600.0) if tot_sec > 0 else float("nan"),
                "sa_sensitivity": sa["sensitivity"], "sa_precision": sa["precision"],
                "sa_f1": sa["f1"], "sa_fp_per_24h": sa["fp_per_24h"],
                "_j": j, "_f1": f1, "_ref": ref,
            }
        okp = np.isfinite(self.pr_auc) & (wr > 0)
        out["pr_auc_mean"] = float(wr[okp] @ self.pr_auc[okp] / wr[okp].sum()) if okp.any() else float("nan")
        okr = np.isfinite(self.roc_auc) & (wr > 0)
        out["roc_auc_mean"] = float(wr[okr] @ self.roc_auc[okr] / wr[okr].sum()) if okr.any() else float("nan")
        return out

    def threshold_value(self, j: int) -> float:
        return float(self.U[j]) if j < self.U.size else math.inf

    def bootstrap_weights(self, n_boot: int, seed: int) -> np.ndarray:
        """LOSO: resample all subjects.  Selection cohort: resample select subjects
        (re-selecting) and report subjects (re-reporting) together (Amendment 3.1)."""
        S = len(self.subjects)
        if self.loso:
            return _bootstrap_weights(S, n_boot, seed)
        si, ri = np.flatnonzero(self.is_sel), np.flatnonzero(self.is_rep)
        rng = np.random.default_rng(seed)
        out = np.zeros((max(n_boot, 0), S))
        for b in range(max(n_boot, 0)):
            out[b, si] = np.bincount(rng.integers(0, si.size, si.size), minlength=si.size)
            out[b, ri] = np.bincount(rng.integers(0, ri.size, ri.size), minlength=ri.size)
        return out


_SCALARS = ("sens", "fa24h", "tiw", "macro_f1", "micro_f1", "lat_causal", "lat_legacy",
            "ov_sens", "ov_fa_per_hour", "sa_sensitivity", "sa_precision", "sa_f1", "sa_fp_per_24h")


def _bootstrap_weights(n_subjects: int, n_boot: int, seed: int) -> np.ndarray:
    """Subject-level resamples as multiplicity vectors, shape (n_boot, n_subjects)."""
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, n_subjects, size=(n_boot, n_subjects))
    return np.stack([np.bincount(p, minlength=n_subjects) for p in picks]).astype(float) \
        if n_boot > 0 else np.zeros((0, n_subjects))


def _ci(values, n_subjects: Optional[int] = None) -> dict:
    """Percentile interval with its accounting (review F11).

    ``ci95`` is ``None`` (with ``reason``) when there are fewer than
    ``CI_MIN_SUBJECTS`` report subjects, no replicates, or more than
    ``CI_MAX_UNDEFINED_FRACTION`` of the replicates are undefined."""
    v = np.asarray(values, dtype=float)
    n = int(v.size)
    v = v[np.isfinite(v)]
    out = {"ci95": None, "n_valid": int(v.size), "n_boot": n}
    if n == 0:
        out["reason"] = "no bootstrap replicates"
    elif n_subjects is not None and n_subjects < CI_MIN_SUBJECTS:
        out["reason"] = f"fewer than {CI_MIN_SUBJECTS} report subjects"
    elif n - v.size > CI_MAX_UNDEFINED_FRACTION * n:
        out["reason"] = f"{n - v.size} of {n} replicates undefined"
    else:
        a = round(50.0 * (1.0 - CI_LEVEL), 9)                   # 2.5 for a 95 % interval
        out["ci95"] = [float(np.percentile(v, a)), float(np.percentile(v, 100.0 - a))]
    return out


def _flatten(ep: dict, budgets) -> Dict[str, float]:
    flat = {"pr_auc_mean": ep["pr_auc_mean"], "roc_auc_mean": ep["roc_auc_mean"]}
    for b in budgets:
        for k in _SCALARS:
            flat[f"{k}@{budget_key(b)}"] = ep[budget_key(b)][k]
    return flat


def _entry(value, ci: dict) -> dict:
    d = {"value": value, "ci95": ci["ci95"], "ci95_n_valid": ci["n_valid"]}
    if "reason" in ci:
        d["ci95_reason"] = ci["reason"]
    return d


def cohort_report(folds, *, budgets=DEFAULT_BUDGETS, postprocess=None, szcore=None,
                  subject_aliases=None, n_boot=2000, seed=0, select_folds=None) -> dict:
    """Protocol endpoints for a set of held-out folds.

    Without ``select_folds``, each subject's threshold at each false-alarm
    budget is selected on the OTHER subjects only.  With ``select_folds``
    (Amendment 3.1, the F3 read-out), every threshold is selected on the
    subjects of ``select_folds`` only and reported on the subjects of
    ``folds``; a subject in both raises :class:`SelectionLeakError`.
    Intervals are percentile intervals over ``n_boot`` subject-level resamples
    that re-select every threshold (jointly resampling select and report
    subjects in the selection-cohort design).
    """
    budgets = _check_budgets(budgets)
    pp, sz, aliases = _resolve_postprocess(postprocess), _resolve_szcore(szcore), \
        _resolve_aliases(subject_aliases)
    co = _Cohort(folds, pp, sz, aliases, select_folds)
    S = len(co.subjects)
    rep_idx = np.flatnonzero(co.is_rep)
    n_rep = int(rep_idx.size)
    point = co.endpoints(np.ones(S), budgets)
    W = co.bootstrap_weights(int(n_boot), int(seed))
    boots = [_flatten(co.endpoints(w, budgets), budgets) for w in W]

    def ci(key):
        return _ci([b[key] for b in boots], n_rep)

    endpoints = {"sens_at_fa24h": {}, "macro_f1_zero_filled": {}, "micro_f1": {},
                 "latency_causal_s": {}, "latency_legacy_s": {}, "any_overlap": {},
                 "szcore_subject_averaged": {}}
    for b in budgets:
        kb = budget_key(b)
        e = point[kb]
        sens = _entry(e["sens"], ci(f"sens@{kb}"))
        fa, tw = ci(f"fa24h@{kb}"), ci(f"tiw@{kb}")
        endpoints["sens_at_fa24h"][kb] = {
            **sens, "achieved_fa24h": e["fa24h"], "achieved_fa24h_ci95": fa["ci95"],
            "time_in_warning": e["tiw"], "time_in_warning_ci95": tw["ci95"],
        }
        endpoints["macro_f1_zero_filled"][kb] = _entry(e["macro_f1"], ci(f"macro_f1@{kb}"))
        endpoints["micro_f1"][kb] = _entry(e["micro_f1"], ci(f"micro_f1@{kb}"))
        endpoints["latency_causal_s"][kb] = {
            **_entry(e["lat_causal"], ci(f"lat_causal@{kb}")),
            "population": "SzCORE detections (the reported sensitivity's numerator)"}
        endpoints["latency_legacy_s"][kb] = {
            **_entry(e["lat_legacy"], ci(f"lat_legacy@{kb}")),
            "note": "event-start definition over any-overlap detections; continuity only"}
        endpoints["any_overlap"][kb] = {"sensitivity": e["ov_sens"], "fa_per_hour": e["ov_fa_per_hour"]}
        endpoints["szcore_subject_averaged"][kb] = {
            name: _entry(e[f"sa_{name}"], ci(f"sa_{name}@{kb}"))
            for name in ("sensitivity", "precision", "f1", "fp_per_24h")}
        endpoints["szcore_subject_averaged"][kb]["time_in_warning"] = e["tiw"]
    endpoints["pr_auc_mean"] = _entry(point["pr_auc_mean"], ci("pr_auc_mean"))
    endpoints["roc_auc_mean"] = _entry(point["roc_auc_mean"], ci("roc_auc_mean"))
    if budget_key(5) in [budget_key(b) for b in budgets]:
        endpoints["primary"] = {"name": "sens_at_fa24h", "budget": 5,
                                **endpoints["sens_at_fa24h"][budget_key(5)]}

    per_subject = {}
    for i in rep_idx.tolist():
        s = co.subjects[i]
        row = {"cases": co.data.cases_of(s), "n_true_events": int(co.n_true[i]),
               "hours": co.seconds[i] / 3600.0, "pr_auc": co.pr_auc[i], "roc_auc": co.roc_auc[i],
               "budgets": {}}
        for b in budgets:
            kb = budget_key(b)
            e = point[kb]
            j = int(e["_j"][i])
            g = {k: co.M[k][i, j] for k in _MATRIX_KEYS}
            ref = e["_ref"][i]
            row["budgets"][kb] = {
                "threshold": co.threshold_value(j), "selection_feasible": j < co.U.size,
                "sz_detected": int(g["sz_det"]), "sz_false_alarms": int(g["sz_fa"]),
                "sz_units": int(g["sz_units"]), "sz_true_alarms": int(g["sz_ta"]),
                "ov_detected": int(g["ov_det"]), "ov_false_alarms": int(g["ov_fa"]),
                "ov_pred_events": int(g["ov_pred"]), "warning_seconds": float(g["warn_s"]),
                "time_in_warning": float(g["warn_s"]) / co.seconds[i] if co.seconds[i] > 0 else None,
                "sz_f1": float(e["_f1"][i]),
                "sz_precision_reference": ref[1], "sz_f1_reference": ref[2], "sz_fp_per_24h": ref[3],
                "latency_causal_mean_s": g["latc_sum"] / g["latc_n"] if g["latc_n"] else None,
                "latency_legacy_mean_s": g["latl_sum"] / g["latl_n"] if g["latl_n"] else None,
            }
        per_subject[s] = row

    tot_true = co.n_true[rep_idx].sum()
    tot_sec = co.seconds[rep_idx].sum()
    J = co.U.size
    Mr = {k: co.M[k][rep_idx, :J] for k in ("sz_det", "sz_fa", "warn_s", "ov_det", "ov_fa")}
    curve = {
        "note": "descriptive pooled curve over the report subjects (no selection); thresholds are "
                "the detection levels of the selection subjects' events, descending",
        "thresholds": co.U[::-1],
        "sensitivity": (Mr["sz_det"].sum(0) / tot_true)[::-1] if tot_true else [],
        "fa_per_24h": (Mr["sz_fa"].sum(0) / tot_sec * 86400.0)[::-1],
        "time_in_warning": (Mr["warn_s"].sum(0) / tot_sec)[::-1],
        "any_overlap_sensitivity": (Mr["ov_det"].sum(0) / tot_true)[::-1] if tot_true else [],
        "any_overlap_fa_per_hour": (Mr["ov_fa"].sum(0) / (tot_sec / 3600.0))[::-1],
    }
    design = ("leave_one_subject_out" if co.loso else "selection_cohort")
    report = {
        "n_subjects": n_rep,
        "n_cases": len(co.report_cases),
        "n_true_events": int(tot_true),
        "hours": tot_sec / 3600.0,
        "budgets": [budget_key(b) for b in budgets],
        "design": design,
        "selection_subjects": sorted(co.subjects[i] for i in np.flatnonzero(co.is_sel)),
        "selection_rule": "per budget: among the selection subjects' seizure detection levels whose "
                          "pooled SzCORE false-alarm rate on the selection subjects is <= budget, the "
                          "highest threshold reaching the highest selection sensitivity (+inf when "
                          "none); selection subjects = the OTHER subjects (leave-one-subject-out) or "
                          "the subjects of select_folds",
        "bootstrap": {"n": int(n_boot), "seed": int(seed), "unit": "subject", "level": CI_LEVEL,
                      "thresholds_reselected": True,
                      "resampled": ("subjects" if co.loso else
                                    "selection and report subjects jointly (independent draws)"),
                      "ci_min_subjects": CI_MIN_SUBJECTS,
                      "ci_max_undefined_fraction": CI_MAX_UNDEFINED_FRACTION},
        "endpoints": endpoints,
        "per_subject": per_subject,
        "curve": curve,
        "params": _params(pp, sz, aliases),
        "evaluator": evaluator_info(),
    }
    return _clean(report)


def _recording_keys(folds):
    """Per recording: (data key, name key, scores key), each excluding the case name.

    data = window times + labels; a recording only counts as the same data when
    the data key matches AND the recording name or the scores match too, because
    on CHB-MIT ~400 seizure-free one-hour recordings of different subjects share
    identical window times and (all-zero) labels."""
    out = []
    for f in folds:
        for g in np.unique(f.groups):
            m = f.groups == g
            o = np.argsort(f.window_times[m, 0], kind="stable")
            wt = np.ascontiguousarray(f.window_times[m][o])
            yy = np.ascontiguousarray(f.y[m][o])
            data = hashlib.sha256(wt.tobytes() + yy.tobytes()).hexdigest()
            sc = hashlib.sha256(np.ascontiguousarray(f.scores[m][o]).tobytes()).hexdigest()
            out.append(((f.case, str(g)), data, str(g), sc))
    return out


def _shared_recordings(report_folds, select_folds) -> List[Tuple]:
    """Select recordings that duplicate a report recording (Amendment 5.2, review N19)."""
    rep = _recording_keys(report_folds)
    by_name = {(data, name) for _, data, name, _ in rep}
    by_scores = {(data, sc) for _, data, _, sc in rep}
    return [key for key, data, name, sc in _recording_keys(select_folds)
            if (data, name) in by_name or (data, sc) in by_scores]


def _fingerprint(folds) -> Dict[str, str]:
    """Per case: hash of (groups, window times, labels) in a canonical row order."""
    out = {}
    for f in folds:
        order = np.lexsort((f.window_times[:, 0], f.groups))
        h = hashlib.sha256()
        h.update(f.case.encode())
        h.update("\x00".join(f.groups[order].tolist()).encode())
        h.update(np.ascontiguousarray(f.window_times[order]).tobytes())
        h.update(np.ascontiguousarray(f.y[order]).tobytes())
        out[f.case] = h.hexdigest()
    return out


def _assert_paired(folds_a, folds_b, what="arms"):
    fa, fb = _fingerprint(folds_a), _fingerprint(folds_b)
    if set(fa) != set(fb):
        raise ValueError(f"{what} are not paired: different cases {sorted(set(fa) ^ set(fb))}")
    diff = sorted(c for c in fa if fa[c] != fb[c])
    if diff:
        raise ValueError(f"{what} are not paired: recordings, window times or labels differ for {diff}")


def compare(folds_a, folds_b, *, budgets=DEFAULT_BUDGETS, postprocess=None, szcore=None,
            subject_aliases=None, n_boot=2000, seed=0, select_folds=None) -> dict:
    """Endpoint differences ``a - b``, paired on subjects (same resamples for both).

    The arms must hold identical cases, recordings, window times and labels.
    ``select_folds``, when given, is the pair ``(select_folds_a, select_folds_b)``:
    each arm's thresholds are selected on its own selection folds (its DEV
    scores, Amendment 3.1); the two selection sets must be paired as well.
    """
    budgets = _check_budgets(budgets)
    pp, sz, aliases = _resolve_postprocess(postprocess), _resolve_szcore(szcore), \
        _resolve_aliases(subject_aliases)
    folds_a, folds_b = list(folds_a), list(folds_b)
    _assert_paired(folds_a, folds_b)
    sel_a = sel_b = None
    if select_folds is not None:
        if not (isinstance(select_folds, (tuple, list)) and len(select_folds) == 2):
            raise ValueError("select_folds must be the pair (select_folds_a, select_folds_b)")
        sel_a, sel_b = list(select_folds[0]), list(select_folds[1])
        _assert_paired(sel_a, sel_b, "selection folds")
    ca = _Cohort(folds_a, pp, sz, aliases, sel_a)
    cb = _Cohort(folds_b, pp, sz, aliases, sel_b)
    if ca.subjects != cb.subjects or not np.array_equal(ca.n_true, cb.n_true):
        raise ValueError("compare needs the same subjects and annotated events")
    S = len(ca.subjects)
    n_rep = int(ca.is_rep.sum())
    pa = _flatten(ca.endpoints(np.ones(S), budgets), budgets)
    pb = _flatten(cb.endpoints(np.ones(S), budgets), budgets)
    W = ca.bootstrap_weights(int(n_boot), int(seed))
    deltas = []
    for w in W:
        fa, fb = _flatten(ca.endpoints(w, budgets), budgets), _flatten(cb.endpoints(w, budgets), budgets)
        deltas.append({k: fa[k] - fb[k] for k in fa})

    def entry(key):
        c = _ci([d[key] for d in deltas], n_rep)
        d = {"delta": pa[key] - pb[key], "a": pa[key], "b": pb[key], "ci95": c["ci95"],
             "ci95_n_valid": c["n_valid"]}
        if "reason" in c:
            d["ci95_reason"] = c["reason"]
        return d

    endpoints = {"sens_at_fa24h": {}, "achieved_fa24h": {}, "time_in_warning": {},
                 "macro_f1_zero_filled": {}, "micro_f1": {}, "latency_causal_s": {},
                 "szcore_subject_averaged": {}}
    for b in budgets:
        kb = budget_key(b)
        endpoints["sens_at_fa24h"][kb] = entry(f"sens@{kb}")
        endpoints["achieved_fa24h"][kb] = entry(f"fa24h@{kb}")
        endpoints["time_in_warning"][kb] = entry(f"tiw@{kb}")
        endpoints["macro_f1_zero_filled"][kb] = entry(f"macro_f1@{kb}")
        endpoints["micro_f1"][kb] = entry(f"micro_f1@{kb}")
        endpoints["latency_causal_s"][kb] = entry(f"lat_causal@{kb}")
        endpoints["szcore_subject_averaged"][kb] = {
            name: entry(f"sa_{name}@{kb}") for name in ("sensitivity", "precision", "f1", "fp_per_24h")}
    endpoints["pr_auc_mean"] = entry("pr_auc_mean")
    endpoints["roc_auc_mean"] = entry("roc_auc_mean")
    rep_subjects = [s for i, s in enumerate(ca.subjects) if ca.is_rep[i]]
    return _clean({
        "n_subjects": n_rep, "budgets": [budget_key(b) for b in budgets],
        "design": "leave_one_subject_out" if ca.loso else "selection_cohort",
        "bootstrap": {"n": int(n_boot), "seed": int(seed), "unit": "subject", "paired": True,
                      "level": CI_LEVEL},
        "endpoints": endpoints,
        "per_subject_delta_pr_auc": {s: ca.pr_auc[ca.subjects.index(s)] - cb.pr_auc[cb.subjects.index(s)]
                                     for s in rep_subjects},
        "params": _params(pp, sz, aliases),
        "evaluator": evaluator_info(),
    })
