"""Exact scored-time chance statistics for seizure PREDICTION.

This module replaces the three chance statistics the 2026-12-04 audits found
wrong in ``sdlib/chance.py`` / ``tools/analyze_prediction_chance.py``:

* the *analytic* test used alarm OCCUPANCY (time-in-warning) as the chance
  hit probability.  A target is "predicted" when an alarm meets its occurrence
  window ``[onset - SPH - SOP, onset - SPH)``, so the chance probability is the
  probability that a SOP-long window meets an alarm -- alarms DILATED by the
  SOP -- which is far larger than occupancy for a fragmented alarm train (a
  6 s alarm every 10 min has 1 % occupancy and hits every 30-min window);
* the pooled analytic test put heterogeneous folds into ONE Binomial (Simpson's
  paradox: folds with high burden and many hits were scored at the cohort's
  low average burden);
* the alarm-time surrogate rotated alarms over the whole record span, most of
  which carries no scores (recording gaps, excluded/postictal zones).  Alarms
  can only exist where scores exist, so rotating into unscored time dilutes
  the null hit rate: an always-on predictor on a gapped record came out
  "significant".

What is computed here
---------------------
**Scored-time axis.**  ``build_scored_axis`` takes the union of the scored
windows and removes every gap, giving a monotone map ``c(t)`` = scored seconds
before recording time ``t``.  Alarms and target occurrence windows are mapped
through ``c`` (``ScoredAxis.map_intervals``); everything downstream lives on a
circle of circumference ``L`` = total scored seconds.  Because ``c`` only uses
time DIFFERENCES, every quantity is invariant to a constant shift of the time
frame (prediction caches store absolute times).

**Window-hit probability.**  ``window_hit_probability`` is the fraction of
positions on that circle at which a window of the given width meets an alarm
(= occupancy of the alarms dilated by the window width).  It is the corrected
per-target chance probability.

**Exact shift null.**  The null hypothesis is that the fitted alarm train has
no timing relationship to the targets: the observed alignment is one uniform
draw from all circular rotations of the alarm train on the scored axis.
Rotation preserves the number, durations and spacing of the alarms (hence
burden and clustering) and destroys only their phase relative to the targets.
For target ``j`` with mapped window ``[l, r)`` and alarm ``[a, b)``, the
rotation ``d`` produces a hit iff ``d in (l - b, r - a) (mod L)``; the union of
those arcs over alarms is the target's hit set, and sweeping the arc endpoints
of all targets gives the Lebesgue measure of rotations with exactly ``k`` hits
-- the EXACT null distribution of the hit count (``shift_hit_pmf``), with no
Monte Carlo.  Dependence between targets of one fold (two targets close
together are hit by the same rotated alarm) is preserved exactly.

**Pooled test.**  Each fold keeps its own distribution (its own burden, alarm
structure and targets); the cohort statistic is the TOTAL number of hits and
its null distribution is the convolution of the fold distributions
(``convolve_pmfs`` / ``pooled_shift_test``).  No fold is ever scored at
another fold's burden.

**Monte-Carlo surrogate.**  ``shift_surrogate_mc`` draws random rotations and
re-scores them by an independent code path (alarms are moved and split at the
wrap, windows stay put).  It exists ONLY to cross-check the exact distribution
(``mc_consistency``); never report its p-value in place of the exact one.

Conditioning and limits -- read before quoting a p-value
--------------------------------------------------------
* **Conditional on the fitted alarms.**  The threshold, the model and the
  post-processing are treated as fixed; only the alarm train's phase is
  random.  Uncertainty from model fitting or threshold selection is NOT in the
  null.  A threshold tuned on the held-out fold would invalidate it.
* **Folds are treated as independent.**  The pooled convolution assumes
  independent rotations per fold.  Leave-one-patient-out models share almost
  all of their training data, and two folds can be the same subject (chb01 /
  chb21), so fold results are not strictly independent; the pooled p-value is
  conditional on the fitted models and does not correct for this.
* **Stationarity on the scored axis.**  Every rotation is equally likely, i.e.
  alarm propensity is assumed uniform over scored time.  A predictor that
  merely tracks time of day or recording state can beat this null without any
  preictal physiology; that is what the periodic / circadian benchmarks are
  for.  This test is necessary for a prediction claim, not sufficient.
* **The compressed axis glues segments that were not adjacent in time**, and
  the circle joins its end to its start.  A rotated alarm may straddle a seam;
  such a configuration could not have been recorded, but it is a legitimate
  draw of "same alarms, unrelated timing".
* **Discreteness / power.**  With a handful of targets per fold the exact
  p-value is coarse: a fold with one target and a 20 % window-hit probability
  cannot go below p = 0.20 whatever the model does (``min_attainable_p``).
  "0 folds below 0.05" must be read together with how many folds could have
  reached 0.05; the pooled total-hits test is the primary statistic.
* **Scored time is what the cache kept.**  If preictal windows are a large
  share of scored time (frequent seizures, little clean interictal EEG) the
  chance hit probability is structurally high and the fold has little power.
  That is a property of the scoring design, reported, not corrected.
* **One-sided.**  All tails are ``P(null hits >= observed)``.
* **Zero-extent targets.**  A target whose occurrence window contains no
  scored time cannot be hit by any rotation (and is not hit in the data); it
  stays in ``n_targets`` and contributes zero to both the observed count and
  the null, and is counted in ``n_targets_unscored``.

Pure NumPy (no scipy / MNE), NumPy 2.x compatible.
"""
from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import numpy as np

Interval = Tuple[float, float]

#: Arc widths within this many seconds of the circumference are treated as the
#: full circle (guards the ``width >= length`` comparison against float noise).
_FULL_CIRCLE_TOL = 1e-9


# =============================================================================
# Interval utilities
# =============================================================================

def as_intervals(intervals) -> np.ndarray:
    """Coerce to an ``(m, 2)`` float64 array, dropping empty (``end <= start``) rows.

    Examples
    --------
    >>> as_intervals([(0, 4), (5, 5), (9, 7)]).tolist()
    [[0.0, 4.0]]
    >>> as_intervals([]).shape
    (0, 2)
    """
    arr = np.asarray(intervals, dtype=np.float64)
    if arr.size == 0:
        return np.zeros((0, 2), dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"intervals must have shape (m, 2), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("intervals must be finite")
    return arr[arr[:, 1] > arr[:, 0]]


def merge_intervals(intervals, tol: float = 0.0) -> np.ndarray:
    """Union of intervals as sorted, disjoint ``(m, 2)`` rows.

    Intervals that overlap, touch, or are separated by at most ``tol`` seconds
    are joined.

    Examples
    --------
    >>> merge_intervals([(2, 6), (0, 4), (10, 12), (6, 7)]).tolist()
    [[0.0, 7.0], [10.0, 12.0]]
    """
    iv = as_intervals(intervals)
    if iv.shape[0] == 0:
        return iv
    order = np.argsort(iv[:, 0], kind="stable")
    starts, ends = iv[order, 0], iv[order, 1]
    run_end = np.maximum.accumulate(ends)
    is_new = np.ones(starts.size, dtype=bool)
    is_new[1:] = starts[1:] > run_end[:-1] + float(tol)
    first = np.flatnonzero(is_new)
    last = np.concatenate((first[1:] - 1, [starts.size - 1]))
    return np.column_stack([starts[first], run_end[last]])


def intervals_length(intervals) -> float:
    """Total length of the UNION of ``intervals`` (overlaps counted once).

    Examples
    --------
    >>> intervals_length([(0, 10), (5, 20), (30, 40)])
    30.0
    """
    iv = merge_intervals(intervals)
    return float((iv[:, 1] - iv[:, 0]).sum())


# =============================================================================
# Scored-time axis
# =============================================================================

class ScoredAxis:
    """Monotone map from recording time onto the gap-free scored-time axis.

    ``segments`` are the recording-time intervals that carry scores; they are
    merged, and ``to_axis(t)`` returns the number of scored seconds before
    ``t``.  ``length`` is the total scored time, the circumference used by the
    shift null.

    Examples
    --------
    >>> ax = ScoredAxis([(100.0, 200.0), (1000.0, 1050.0)])
    >>> ax.length, ax.n_segments
    (150.0, 2)
    >>> ax.to_axis([50.0, 150.0, 500.0, 1010.0, 9999.0]).tolist()
    [0.0, 50.0, 100.0, 110.0, 150.0]
    >>> ax.map_intervals([(150.0, 1010.0), (300.0, 400.0)]).tolist()
    [[50.0, 110.0], [100.0, 100.0]]
    """

    __slots__ = ("starts", "ends", "offsets", "length")

    def __init__(self, segments, tol: float = 0.0):
        seg = merge_intervals(segments, tol)
        self.starts = np.ascontiguousarray(seg[:, 0])
        self.ends = np.ascontiguousarray(seg[:, 1])
        dur = self.ends - self.starts
        self.offsets = np.concatenate(([0.0], np.cumsum(dur)[:-1])) if dur.size else np.zeros(0)
        self.length = float(dur.sum())

    @property
    def n_segments(self) -> int:
        return int(self.starts.size)

    @property
    def segments(self) -> np.ndarray:
        """The merged scored intervals in recording time, ``(n_segments, 2)``."""
        return np.column_stack([self.starts, self.ends])

    @property
    def span(self) -> float:
        """Recording-time extent from the first scored second to the last."""
        return float(self.ends[-1] - self.starts[0]) if self.starts.size else 0.0

    def to_axis(self, t) -> np.ndarray:
        """Scored seconds strictly before recording time(s) ``t``."""
        t = np.asarray(t, dtype=np.float64)
        if self.starts.size == 0:
            return np.zeros_like(t)
        i = np.searchsorted(self.starts, t, side="right") - 1
        ic = np.clip(i, 0, None)
        pos = self.offsets[ic] + np.clip(t - self.starts[ic], 0.0,
                                         self.ends[ic] - self.starts[ic])
        return np.where(i >= 0, pos, 0.0)

    def map_intervals(self, intervals) -> np.ndarray:
        """Map recording-time intervals to the axis, ONE ROW PER INPUT.

        Row ``i`` is ``[c(start_i), c(end_i)]``.  Because ``c`` is monotone and
        continuous, the image of an interval is a single interval whose width
        is the scored time the input contains; an input lying entirely in
        unscored time maps to a zero-width row (kept, so indices stay aligned
        with the caller's targets).
        """
        arr = np.asarray(intervals, dtype=np.float64)
        if arr.size == 0:
            return np.zeros((0, 2), dtype=np.float64)
        arr = arr.reshape(-1, 2)
        return np.column_stack([self.to_axis(arr[:, 0]), self.to_axis(arr[:, 1])])


def build_scored_axis(window_times, scored=None, tol: float = 0.0) -> ScoredAxis:
    """Scored-time axis from per-window ``[start, end]`` times.

    ``scored`` is an optional boolean mask selecting the windows that actually
    carry a score (e.g. ``np.isfinite(scores)``); unscored windows contribute
    no time.  Overlapping windows (50 % overlap is the default windowing) are
    unioned, so overlap is never double counted.

    Examples
    --------
    >>> wt = np.array([[0, 4], [2, 6], [4, 8], [100, 104], [102, 106]], float)
    >>> ax = build_scored_axis(wt)
    >>> ax.length, ax.n_segments, ax.span
    (14.0, 2, 106.0)
    >>> build_scored_axis(wt + 50000.0).length        # frame-invariant
    14.0
    >>> build_scored_axis(wt, scored=[True, True, True, False, False]).length
    8.0
    """
    wt = np.asarray(window_times, dtype=np.float64)
    if wt.size == 0:
        return ScoredAxis(np.zeros((0, 2)))
    if wt.ndim != 2 or wt.shape[1] != 2:
        raise ValueError(f"window_times must have shape (n, 2), got {wt.shape}")
    if scored is not None:
        mask = np.asarray(scored, dtype=bool)
        if mask.shape != (wt.shape[0],):
            raise ValueError("scored mask must have one entry per window")
        wt = wt[mask]
    return ScoredAxis(wt, tol)


def occurrence_windows(onsets: Sequence[float], sph_s: float, sop_s: float) -> np.ndarray:
    """Target occurrence windows ``[onset - SPH - SOP, onset - SPH)``, one row each.

    Examples
    --------
    >>> occurrence_windows([5000.0], 300.0, 1800.0).tolist()
    [[2900.0, 4700.0]]
    """
    on = np.asarray(list(onsets), dtype=np.float64).reshape(-1)
    return np.column_stack([on - float(sph_s) - float(sop_s), on - float(sph_s)])


def hits_per_window(alarms, windows) -> np.ndarray:
    """Boolean per window: does any alarm overlap it (``a < r and b > l``)?

    Zero-width windows are never hit.  The open-overlap rule the harness scores
    targets with, applied on whatever axis the inputs share.

    Examples
    --------
    >>> hits_per_window([(10, 20)], [(0, 10), (19, 30), (5, 5)]).tolist()
    [False, True, False]
    """
    al = as_intervals(alarms)
    win = np.asarray(windows, dtype=np.float64).reshape(-1, 2)
    out = np.zeros(win.shape[0], dtype=bool)
    if al.shape[0] == 0:
        return out
    for j, (lo, hi) in enumerate(win):
        if hi > lo:
            out[j] = bool(np.any((al[:, 0] < hi) & (al[:, 1] > lo)))
    return out


# =============================================================================
# Exact shift null
# =============================================================================

def hit_shift_arcs(alarms, window: Interval, length: float) -> np.ndarray:
    """Rotations ``d in [0, length)`` of the alarm train that hit ``window``.

    An alarm ``[a, b)`` rotated by ``d`` overlaps ``[l, r)`` iff
    ``d in (l - b, r - a) (mod length)`` -- an arc of width
    ``(b - a) + (r - l)``.  Returns the union over alarms as sorted disjoint
    ``(m, 2)`` rows inside ``[0, length]`` (an arc crossing the wrap is split
    in two).  A zero-width window, or no alarms, gives no arcs.

    Examples
    --------
    One 10 s alarm and a 30 s window on a 100 s circle: 40 % of rotations hit.

    >>> arcs = hit_shift_arcs([(20.0, 30.0)], (35.0, 65.0), 100.0)
    >>> arcs.tolist(), float((arcs[:, 1] - arcs[:, 0]).sum())
    ([[5.0, 45.0]], 40.0)
    """
    length = float(length)
    lo, hi = float(window[0]), float(window[1])
    al = as_intervals(alarms)
    if not (length > 0.0) or not (hi > lo) or al.shape[0] == 0:
        return np.zeros((0, 2), dtype=np.float64)
    widths = (al[:, 1] - al[:, 0]) + (hi - lo)
    if np.any(widths >= length - _FULL_CIRCLE_TOL):
        return np.array([[0.0, length]], dtype=np.float64)
    starts = np.mod(lo - al[:, 1], length)
    ends = starts + widths
    wrapped = ends > length
    pieces = np.concatenate([
        np.column_stack([starts, np.minimum(ends, length)]),
        np.column_stack([np.zeros(int(wrapped.sum())), ends[wrapped] - length]),
    ])
    return merge_intervals(pieces)


def window_hit_probability(alarms, length: float, width: float) -> float:
    """Probability that a window of ``width`` at a uniform position on the
    circle of circumference ``length`` meets an alarm.

    This is the occupancy of the alarms DILATED by the window width, and it is
    the corrected chance hit probability for one target (alarm occupancy is
    the ``width -> 0`` limit).

    Examples
    --------
    A 6 s alarm every 10 min: 1 % occupancy, but every 30-min window is hit.

    >>> alarms = [(t, t + 6.0) for t in range(0, 36000, 600)]
    >>> round(window_hit_probability(alarms, 36000.0, 0.0), 6)
    0.0
    >>> window_hit_probability(alarms, 36000.0, 1800.0)
    1.0
    >>> window_hit_probability([(20.0, 30.0)], 100.0, 30.0)
    0.4
    """
    length = float(length)
    if not (length > 0.0):
        return float("nan")
    arcs = hit_shift_arcs(alarms, (0.0, float(width)), length)
    return float(min(1.0, (arcs[:, 1] - arcs[:, 0]).sum() / length))


def shift_hit_pmf(alarms, windows, length: float,
                  return_marginals: bool = False):
    """EXACT null distribution of the number of windows hit when the alarm
    train is rotated by ``d ~ Uniform[0, length)`` on a circle.

    Returns ``pmf`` with ``pmf[k] = P(exactly k windows hit)``, length
    ``n_windows + 1``, summing to 1.  With ``return_marginals=True`` also
    returns the per-window hit probabilities (their sum is the expected hit
    count).  Computed by phase integration: each window's hit set is a union
    of arcs (``hit_shift_arcs``); sorting all arc endpoints and sweeping gives
    the measure of rotations at each hit count.  No randomness.

    ``alarms`` and ``windows`` share one axis; coordinates may lie outside
    ``[0, length)`` (they are reduced modulo ``length``), which is what lets
    the same routine serve the periodic-clock benchmark.

    Examples
    --------
    >>> shift_hit_pmf([(20.0, 30.0)], [(35.0, 65.0)], 100.0).tolist()
    [0.6, 0.4]

    Two windows 50 s apart on a 100 s circle, one 10 s alarm: each is hit by
    20 % of rotations and never both at once.

    >>> shift_hit_pmf([(0.0, 10.0)], [(0.0, 10.0), (50.0, 60.0)], 100.0).tolist()
    [0.6, 0.4, 0.0]

    An alarm train that covers the whole circle hits everything at every
    rotation -- an always-on predictor has no chance of looking significant.

    >>> shift_hit_pmf([(0.0, 100.0)], [(5.0, 15.0), (70.0, 80.0)], 100.0).tolist()
    [0.0, 0.0, 1.0]
    """
    length = float(length)
    win = np.asarray(windows, dtype=np.float64).reshape(-1, 2)
    n = int(win.shape[0])
    pmf = np.zeros(n + 1, dtype=np.float64)
    marginals = np.zeros(n, dtype=np.float64)
    if not (length > 0.0):
        pmf[0] = 1.0
        return (pmf, marginals) if return_marginals else pmf

    al = merge_intervals(alarms)
    arc_sets: List[np.ndarray] = []
    for j in range(n):
        arcs = hit_shift_arcs(al, (win[j, 0], win[j, 1]), length)
        marginals[j] = min(1.0, float((arcs[:, 1] - arcs[:, 0]).sum()) / length)
        if arcs.shape[0]:
            arc_sets.append(arcs)

    if not arc_sets:
        pmf[0] = 1.0
        return (pmf, marginals) if return_marginals else pmf

    arcs_all = np.concatenate(arc_sets)
    pos = np.concatenate([arcs_all[:, 0], arcs_all[:, 1]])
    delta = np.concatenate([np.ones(arcs_all.shape[0]), -np.ones(arcs_all.shape[0])])
    # Aggregate coincident endpoints first, so the running count is never
    # evaluated "between" a -1 and a +1 that sit at the same rotation.
    upos, inv = np.unique(pos, return_inverse=True)
    step = np.zeros(upos.size, dtype=np.float64)
    np.add.at(step, inv, delta)
    count = np.rint(np.cumsum(step)).astype(np.int64)      # hits on [upos[i], upos[i+1])
    seg = np.diff(np.concatenate((upos, [length])))
    if count.min() < 0 or count.max() > n or count[-1] != 0:
        raise AssertionError("shift_hit_pmf: inconsistent arc sweep")
    pmf += np.bincount(count, weights=seg, minlength=n + 1)
    pmf[0] += upos[0]                                     # [0, first endpoint): no arc open
    total = float(pmf.sum())
    if abs(total - length) > 1e-9 * max(1.0, length):
        raise AssertionError(f"shift_hit_pmf: measure {total} != circumference {length}")
    pmf /= total
    return (pmf, marginals) if return_marginals else pmf


def pmf_tail(pmf, k: int) -> float:
    """``P(X >= k)`` for a pmf over ``0..n`` (clipped into ``[0, 1]``).

    Examples
    --------
    >>> pmf_tail([0.5, 0.25, 0.25], 1), pmf_tail([0.5, 0.25, 0.25], 3)
    (0.5, 0.0)
    """
    p = np.asarray(pmf, dtype=np.float64)
    k = int(k)
    if k <= 0:
        return 1.0            # P(X >= 0) is 1 by definition, not 1 - 1e-16
    if k >= p.size:
        return 0.0
    return float(min(1.0, max(0.0, p[k:].sum())))


def pmf_mean(pmf) -> float:
    """Expected value of a pmf over ``0..n``."""
    p = np.asarray(pmf, dtype=np.float64)
    return float(p @ np.arange(p.size))


def min_attainable_p(pmf) -> float:
    """Smallest p-value this discrete null can produce (its mass at the largest
    attainable hit count).  A fold whose value exceeds alpha cannot be
    significant whatever the model does.

    Examples
    --------
    >>> min_attainable_p([0.8, 0.2])
    0.2
    """
    p = np.asarray(pmf, dtype=np.float64)
    nz = np.flatnonzero(p > 0.0)
    return float(p[nz[-1]]) if nz.size else float("nan")


def convolve_pmfs(pmfs: Sequence[Sequence[float]]) -> np.ndarray:
    """Distribution of the SUM of independent hit counts (fold pooling).

    Examples
    --------
    >>> convolve_pmfs([[0.5, 0.5], [0.5, 0.5]]).tolist()
    [0.25, 0.5, 0.25]
    >>> convolve_pmfs([]).tolist()
    [1.0]
    """
    out = np.array([1.0], dtype=np.float64)
    for p in pmfs:
        out = np.convolve(out, np.asarray(p, dtype=np.float64))
    return out


def poisson_binomial_pmf(probs: Sequence[float]) -> np.ndarray:
    """Distribution of the number of successes of INDEPENDENT Bernoulli trials
    with per-trial probabilities ``probs``.

    The corrected "analytic" test: each target keeps its own window-hit
    probability (no pooling of heterogeneous folds into one Binomial).  It
    assumes targets are independent, which the exact shift null does not need;
    the two share the same mean.

    Examples
    --------
    >>> poisson_binomial_pmf([0.5, 0.5]).tolist()
    [0.25, 0.5, 0.25]
    >>> poisson_binomial_pmf([1.0, 0.0]).tolist()
    [0.0, 1.0, 0.0]
    """
    out = np.array([1.0], dtype=np.float64)
    for p in probs:
        p = min(max(float(p), 0.0), 1.0)
        out = np.convolve(out, [1.0 - p, p])
    return out


def shift_null_test(alarms, windows, length: float, alpha: float = 0.05) -> Dict:
    """Exact shift-null test for one fold, on an axis the inputs already share.

    ``alarms`` and ``windows`` are intervals on a circle of circumference
    ``length`` (use ``scored_time_shift_test`` to get there from recording
    time).  Returns the observed hit count, the exact null pmf, its mean, the
    exact one-sided p-value ``P(null hits >= observed)`` and the per-target
    hit probabilities.

    Examples
    --------
    >>> r = shift_null_test([(20.0, 30.0)], [(35.0, 65.0)], 100.0)
    >>> r["n_detected"], r["expected_hits"], r["p_value"]
    (0, 0.4, 1.0)
    >>> r = shift_null_test([(40.0, 50.0)], [(35.0, 65.0)], 100.0)
    >>> r["n_detected"], r["p_value"], r["min_attainable_p"]
    (1, 0.4, 0.4)
    """
    win = np.asarray(windows, dtype=np.float64).reshape(-1, 2)
    n = int(win.shape[0])
    al = merge_intervals(alarms)
    hit = hits_per_window(al, win)
    observed = int(hit.sum())
    pmf, marginals = shift_hit_pmf(al, win, length, return_marginals=True)
    p = pmf_tail(pmf, observed) if n > 0 else float("nan")
    return {
        "n_targets": n,
        "n_detected": observed,
        "hit": [bool(h) for h in hit],
        "expected_hits": pmf_mean(pmf),
        "p_value": p,
        "above_chance": bool(n > 0 and p < float(alpha)),
        "min_attainable_p": min_attainable_p(pmf) if n > 0 else float("nan"),
        "hit_probabilities": [float(m) for m in marginals],
        "pmf": [float(v) for v in pmf],
    }


def pooled_shift_test(fold_pmfs: Sequence[Sequence[float]],
                      fold_hits: Sequence[int], alpha: float = 0.05) -> Dict:
    """Exact pooled total-hits test: convolve the fold null distributions.

    Each fold is rotated independently (see the module docstring for what that
    assumes).  The statistic is the total hit count over folds.

    Examples
    --------
    Two folds, one target each, 50 % chance each, both hit: p = 0.25.

    >>> r = pooled_shift_test([[0.5, 0.5], [0.5, 0.5]], [1, 1])
    >>> r["n_targets"], r["n_detected"], r["expected_hits"], r["p_value"]
    (2, 2, 1.0, 0.25)
    """
    if len(fold_pmfs) != len(fold_hits):
        raise ValueError("fold_pmfs and fold_hits must have the same length")
    joint = convolve_pmfs(fold_pmfs)
    observed = int(sum(int(h) for h in fold_hits))
    n = int(joint.size - 1)
    p = pmf_tail(joint, observed) if n > 0 else float("nan")
    var = float(joint @ (np.arange(joint.size) ** 2)) - pmf_mean(joint) ** 2
    return {
        "n_folds": int(len(fold_pmfs)),
        "n_targets": n,
        "n_detected": observed,
        "expected_hits": pmf_mean(joint),
        "null_sd_hits": float(math.sqrt(max(var, 0.0))),
        "p_value": p,
        "above_chance": bool(n > 0 and p < float(alpha)),
        "pmf": [float(v) for v in joint],
    }


def scored_time_shift_test(window_times, alarms, onsets: Sequence[float],
                           sph_s: float, sop_s: float, scored=None,
                           alpha: float = 0.05, axis_tol: float = 0.0,
                           return_axis: bool = False) -> Dict:
    """One fold, end to end: recording time -> scored axis -> exact shift null.

    Parameters
    ----------
    window_times : ``(n, 2)`` per-window ``[start, end]`` in recording time
        (any frame; only differences matter)
    alarms : alarm intervals in the same frame
    onsets : target seizure onsets in the same frame
    sph_s, sop_s : prediction horizon / occurrence period, seconds
    scored : optional bool mask of windows that carry a score

    Besides the ``shift_null_test`` fields this reports the axis bookkeeping
    needed to audit the result: scored seconds, the alarms' scored occupancy
    (``time_in_warning``), the SOP-dilated ``window_hit_probability``, how many
    targets have no / incomplete scored occurrence windows, and the hit count
    under the recording-time rule (``n_detected_recording_time``) so a
    disagreement between the two axes is visible rather than silent.  With
    ``return_axis=True`` the mapped alarms / windows are attached under
    ``_axis_alarms`` / ``_axis_windows`` (NumPy arrays -- for
    ``shift_surrogate_mc``, not for JSON).

    Examples
    --------
    An always-on predictor on a record that is 90 % unscored gap.  Scored time
    is three 30-min occurrence windows plus one interictal hour; the alarm
    covers all of it.  Rotating on the scored axis changes nothing: p = 1.

    >>> sph, sop = 300.0, 1800.0
    >>> onsets = [3000.0, 40000.0, 80000.0]
    >>> kept = [(o - sph - sop, o - sph) for o in onsets] + [(10000.0, 13600.0)]
    >>> wt = np.concatenate([np.column_stack([np.arange(a, b, 2.0),
    ...                                       np.arange(a, b, 2.0) + 2.0])
    ...                      for a, b in kept])
    >>> r = scored_time_shift_test(wt, kept, onsets, sph, sop)
    >>> r["n_detected"], r["scored_seconds"], r["time_in_warning"], r["p_value"]
    (3, 9000.0, 1.0, 1.0)
    """
    axis = build_scored_axis(window_times, scored, axis_tol)
    wall_alarms = as_intervals(alarms)
    wall_windows = occurrence_windows(onsets, sph_s, sop_s)
    ax_alarms = merge_intervals(axis.map_intervals(wall_alarms))
    ax_windows = axis.map_intervals(wall_windows)

    out = shift_null_test(ax_alarms, ax_windows, axis.length, alpha)
    widths = ax_windows[:, 1] - ax_windows[:, 0]
    warn_scored = float((ax_alarms[:, 1] - ax_alarms[:, 0]).sum())
    out.update({
        "scored_seconds": float(axis.length),
        "n_scored_segments": int(axis.n_segments),
        "scored_span_seconds": float(axis.span),
        "warning_seconds_scored": warn_scored,
        "time_in_warning": (warn_scored / axis.length) if axis.length > 0 else float("nan"),
        "window_hit_probability": window_hit_probability(ax_alarms, axis.length, sop_s),
        "target_scored_seconds": [float(w) for w in widths],
        "n_targets_unscored": int(np.sum(widths <= 0.0)),
        "n_targets_partially_scored": int(np.sum((widths > 0.0)
                                                 & (widths < float(sop_s) - 1e-6))),
        "n_detected_recording_time": int(hits_per_window(wall_alarms, wall_windows).sum()),
    })
    if return_axis:
        out["_axis_alarms"] = ax_alarms
        out["_axis_windows"] = ax_windows
    return out


# =============================================================================
# Monte-Carlo surrogate -- a CROSS-CHECK of the exact distribution only
# =============================================================================

def shift_surrogate_mc(alarms, windows, length: float, n_surrogates: int = 2000,
                       seed=42, chunk: int = 256, return_null: bool = False) -> Dict:
    """Monte-Carlo scored-time surrogate.  CROSS-CHECK ONLY.

    Draws ``n_surrogates`` uniform rotations and re-scores each by a code path
    that shares nothing with ``shift_hit_pmf``: every alarm is moved forward by
    the rotation, split in two where it crosses the wrap, and tested for
    direct overlap against the unmoved windows.  Returns the empirical pmf and
    the add-one p-value ``(1 + #{null >= observed}) / (1 + n_surrogates)``.

    The exact pmf is the result to report; this estimate carries Monte-Carlo
    error of order ``1/sqrt(n_surrogates)`` and can never go below
    ``1 / (1 + n_surrogates)``.  ``seed`` may be an int or a sequence of ints
    (independent streams per fold: ``seed=[base_seed, fold_index]``).  With
    ``return_null=True`` the raw per-surrogate hit counts are attached under
    ``_null_counts`` (a NumPy array -- not for JSON).

    Examples
    --------
    >>> r = shift_surrogate_mc([(20.0, 30.0)], [(35.0, 65.0)], 100.0,
    ...                        n_surrogates=4000, seed=0)
    >>> abs(r["pmf"][1] - 0.4) < 0.03          # exact value is 0.4
    True
    """
    length = float(length)
    n_surrogates = int(n_surrogates)
    win = np.asarray(windows, dtype=np.float64).reshape(-1, 2)
    n = int(win.shape[0])
    al = merge_intervals(alarms)
    observed = int(hits_per_window(al, win).sum())
    counts = np.zeros(n_surrogates, dtype=np.int64)

    if n > 0 and al.shape[0] > 0 and length > 0.0 and n_surrogates > 0:
        rng = np.random.default_rng(seed)
        shifts = rng.uniform(0.0, length, size=n_surrogates)
        a0 = al[:, 0]
        dur = al[:, 1] - al[:, 0]
        # Each window as 1-2 pieces inside [0, length] (split at the wrap).
        win_pieces: List[List[Interval]] = []
        for lo, hi in win:
            width = hi - lo
            if not (width > 0.0):
                continue
            if width >= length:
                win_pieces.append([(0.0, length)])
                continue
            p0 = float(np.mod(lo, length))
            p1 = p0 + width
            pieces = [(p0, min(p1, length))]
            if p1 > length:
                pieces.append((0.0, p1 - length))
            win_pieces.append(pieces)
        for lo_i in range(0, n_surrogates, int(chunk)):
            sh = shifts[lo_i:lo_i + int(chunk)]
            s = np.mod(a0[None, :] + sh[:, None], length)      # (chunk, n_alarms)
            e = s + dur[None, :]
            e_main = np.minimum(e, length)                     # alarm piece 1: [s, e_main)
            e_wrap = e - length                                # alarm piece 2: [0, e_wrap) if > 0
            c = np.zeros(sh.size, dtype=np.int64)
            for pieces in win_pieces:
                hit = np.zeros(sh.size, dtype=bool)
                for pl, ph in pieces:                          # pl >= 0, so e_wrap > pl => e_wrap > 0
                    hit |= (((s < ph) & (e_main > pl)) | (e_wrap > pl)).any(axis=1)
                c += hit
            counts[lo_i:lo_i + sh.size] = c

    pmf = (np.bincount(counts, minlength=n + 1).astype(np.float64) / n_surrogates
           if n_surrogates > 0 else np.full(n + 1, np.nan))
    n_ge = int(np.sum(counts >= observed))
    out = {
        "n_targets": n,
        "n_detected": observed,
        "n_surrogates": n_surrogates,
        "n_null_ge_observed": n_ge,
        "mean_hits": float(counts.mean()) if n_surrogates > 0 else float("nan"),
        "p_value": float((1.0 + n_ge) / (1.0 + n_surrogates)),
        "pmf": [float(v) for v in pmf],
    }
    if return_null:
        out["_null_counts"] = counts
    return out


def mc_consistency(p_exact: float, n_null_ge_observed: int, n_surrogates: int,
                   z: float = 5.0) -> Dict:
    """Is a Monte-Carlo tail frequency compatible with the exact tail?

    Compares the plain frequency ``n_null_ge_observed / n_surrogates`` with
    ``p_exact`` against ``z`` binomial standard errors plus a ``2/n`` floor
    (the floor keeps the check meaningful when ``p_exact`` is 0 or 1 and the
    standard error vanishes).

    Examples
    --------
    >>> mc_consistency(0.40, 812, 2000)["consistent"]
    True
    >>> mc_consistency(0.40, 100, 2000)["consistent"]
    False
    """
    n = int(n_surrogates)
    if n <= 0 or not np.isfinite(p_exact):
        return {"consistent": False, "p_mc_plain": float("nan"),
                "abs_diff": float("nan"), "tolerance": float("nan")}
    p_mc = float(n_null_ge_observed) / n
    tol = float(z) * math.sqrt(max(p_exact * (1.0 - p_exact), 0.0) / n) + 2.0 / n
    diff = abs(p_mc - float(p_exact))
    return {"consistent": bool(diff <= tol), "p_mc_plain": p_mc,
            "abs_diff": float(diff), "tolerance": float(tol)}


# =============================================================================
# Periodic clock benchmark (exact)
# =============================================================================

def periodic_clock_pmf(windows, period_s: float, duty: float) -> np.ndarray:
    """EXACT distribution of the number of windows hit by a periodic clock.

    The clock fires one burst of ``duty * period_s`` seconds every
    ``period_s``, at a uniformly random phase.  A burst train with period
    ``P`` is one alarm ``[0, duty * P)`` on a circle of circumference ``P``,
    so this is ``shift_hit_pmf`` on that circle (window coordinates are
    reduced modulo ``P``).  ``windows`` are in recording time.

    A clock's burden is matched by occupancy (``duty``), but its chance of
    hitting a window of width ``w`` is ``min(1, duty + w / period_s)`` -- for
    periods comparable to the SOP the clock is a strong benchmark however
    small its duty.

    Examples
    --------
    >>> periodic_clock_pmf([(0.0, 1800.0)], 3600.0, 0.10).round(6).tolist()
    [0.4, 0.6]
    >>> periodic_clock_pmf([(0.0, 1800.0)], 3600.0, 1.0).tolist()
    [0.0, 1.0]
    >>> periodic_clock_pmf([(0.0, 1800.0)], 3600.0, 0.0).tolist()
    [1.0, 0.0]
    """
    period_s = float(period_s)
    duty = min(max(float(duty), 0.0), 1.0)
    if not (period_s > 0.0):
        raise ValueError("period_s must be positive")
    return shift_hit_pmf([(0.0, duty * period_s)], windows, period_s)
