"""Temporal post-processing of window-level seizure scores.

The window classifier emits one probability per 4 s window.  Raw thresholding of
those scores produces *isolated* false positives - a single stray window above
threshold raises an alarm.  Clinicians, however, care about seizure **events**,
not individual windows.  This module turns a per-window score stream into clean
event intervals via three pure, deterministic, I/O-free steps:

1. :func:`moving_average` - smooth the score stream so one noisy window cannot
   trip an alarm on its own.
2. :func:`k_of_n_gate` - require at least *k* positive windows within a trailing
   span of *n* before a window counts as an alarm (collapses isolated FPs;
   ``k == n`` is the strict "*n* consecutive positives" rule).
3. :func:`merge_events` - merge runs of positive windows into ``(start, end)``
   second intervals, bridging short gaps and dropping too-short events.

:func:`scores_to_events` chains all three for convenience.

All functions operate on a **single recording's** contiguous, time-ordered
windows (scores for one EDF file are predicted together in one CV fold, so they
are finite and ordered).  Times are in seconds.  Nothing here reads or writes
files - tunables are passed in by the caller (see ``config.yaml: postprocess``).
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np


def moving_average(scores: Sequence[float], window: int) -> np.ndarray:
    """Centered moving average of a 1-D score array, preserving length.

    The average at index ``i`` is taken over the samples in
    ``[i - window//2, i + (window-1)//2]`` clipped to the array bounds, so the
    window shrinks at the edges (no zero-padding bias) and even ``window`` sizes
    are very slightly left-biased.  ``window == 1`` returns an unchanged float
    copy.  Computed in O(n) via a cumulative sum, so the result is deterministic.

    Parameters
    ----------
    scores : 1-D array-like of finite floats
    window : int >= 1, smoothing length in *windows* (not seconds)

    Examples
    --------
    >>> moving_average(np.array([0., 0, 1, 0, 0]), 3).round(3)
    array([0.   , 0.333, 0.333, 0.333, 0.   ])
    >>> moving_average(np.array([1., 2, 3, 4]), 1)
    array([1., 2., 3., 4.])
    """
    scores = np.asarray(scores, dtype=float)
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    if window == 1 or scores.size == 0:
        return scores.copy()

    left = window // 2
    right = window - 1 - left
    n = scores.size
    idx = np.arange(n)
    lo = np.maximum(0, idx - left)
    hi = np.minimum(n - 1, idx + right)

    cs = np.concatenate(([0.0], np.cumsum(scores)))
    counts = (hi - lo + 1).astype(float)
    return (cs[hi + 1] - cs[lo]) / counts


def k_of_n_gate(positives: Sequence[bool], k: int, n: int) -> np.ndarray:
    """Trailing *k*-of-*n* gate over a boolean positive-window array.

    Element ``i`` of the result is ``True`` when at least ``k`` of the windows in
    the trailing span ``[i - n + 1, i]`` are positive.  The gate itself is causal
    (only past/current windows), but the pipeline it sits in is not: the
    :func:`moving_average` before it is centred and the minimum-event-duration
    rule in :func:`merge_events` needs later windows, so the alarms (and latencies
    measured from them) are not available in real time (audit K-07; corrected
    2026-12-04, see reports/ERRATA_2026-12-04.md, E13).  Near the start, where
    fewer than ``n`` windows exist, the available count is used.  ``k == n`` is
    the strict "``n`` consecutive positives" rule; ``n == 1`` is a no-op gate.

    Parameters
    ----------
    positives : 1-D array-like, truthy where a window is above threshold
    k : int >= 1, positives required within the span
    n : int >= k, length of the trailing span in windows

    Examples
    --------
    >>> k_of_n_gate(np.array([0, 1, 1, 0, 1, 0, 0]), k=2, n=3).astype(int)
    array([0, 0, 1, 1, 1, 0, 0])
    >>> k_of_n_gate(np.array([1, 1, 1, 0]), k=3, n=3).astype(int)
    array([0, 0, 1, 0])
    """
    pos = np.asarray(positives).astype(bool).astype(int)
    if n < 1 or k < 1:
        raise ValueError(f"k and n must be >= 1, got k={k}, n={n}")
    if k > n:
        raise ValueError(f"k must be <= n, got k={k}, n={n}")
    if pos.size == 0:
        return np.zeros(0, dtype=bool)

    cs = np.concatenate(([0], np.cumsum(pos)))
    idx = np.arange(pos.size)
    lo = np.maximum(0, idx - n + 1)
    counts = cs[idx + 1] - cs[lo]
    return counts >= k


def merge_events(
    positives: Sequence[bool],
    window_times: np.ndarray,
    min_duration_s: float = 0.0,
    merge_gap_s: float = 0.0,
) -> List[Tuple[float, float]]:
    """Merge runs of positive windows into ``(start_s, end_s)`` event intervals.

    Consecutive positive windows become one interval spanning the first window's
    start to the last window's end.  Two intervals separated by a gap of at most
    ``merge_gap_s`` seconds are then bridged into one (handles a brief drop-out
    mid-seizure).  Finally, intervals shorter than ``min_duration_s`` are
    dropped.  Input windows are assumed time-ordered by start (as produced by the
    dataset builder).

    Parameters
    ----------
    positives : 1-D array-like of length ``N``, truthy where a window alarms
    window_times : array of shape ``(N, 2)`` with ``[start_s, end_s]`` per window
    min_duration_s : drop merged events shorter than this (seconds)
    merge_gap_s : bridge inter-event gaps of at most this many seconds

    Returns
    -------
    list of ``(start_s, end_s)`` float tuples, in time order.

    Examples
    --------
    >>> wt = np.array([[0, 4], [2, 6], [4, 8], [10, 14], [12, 16]], float)
    >>> merge_events(np.array([1, 1, 0, 1, 1]), wt)
    [(0.0, 6.0), (10.0, 16.0)]
    >>> merge_events(np.array([1, 1, 0, 1, 1]), wt, merge_gap_s=5.0)
    [(0.0, 16.0)]
    >>> merge_events(np.array([1, 0, 0, 0, 0]), wt, min_duration_s=5.0)
    []
    """
    pos = np.asarray(positives).astype(bool)
    wt = np.asarray(window_times, dtype=float)
    if pos.size == 0:
        return []
    if wt.shape[0] != pos.size or wt.ndim != 2 or wt.shape[1] != 2:
        raise ValueError("window_times must have shape (len(positives), 2)")

    # Contiguous runs of True -> raw intervals.
    raw: List[Tuple[float, float]] = []
    start_i: Optional[int] = None
    for i, flag in enumerate(pos):
        if flag and start_i is None:
            start_i = i
        elif not flag and start_i is not None:
            raw.append((float(wt[start_i, 0]), float(wt[i - 1, 1])))
            start_i = None
    if start_i is not None:
        raw.append((float(wt[start_i, 0]), float(wt[pos.size - 1, 1])))

    if not raw:
        return []

    # Bridge short gaps.
    merged: List[Tuple[float, float]] = [raw[0]]
    for s, e in raw[1:]:
        ps, pe = merged[-1]
        if s - pe <= merge_gap_s:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))

    # Drop too-short events.
    return [(s, e) for s, e in merged if (e - s) >= min_duration_s]


def scores_to_events(
    scores: Sequence[float],
    window_times: np.ndarray,
    threshold: float,
    smooth_window: int = 1,
    k: int = 1,
    n: int = 1,
    min_duration_s: float = 0.0,
    merge_gap_s: float = 0.0,
) -> List[Tuple[float, float]]:
    """Full pipeline: smooth -> threshold -> *k*-of-*n* gate -> merge to events.

    Convenience wrapper combining :func:`moving_average`, thresholding,
    :func:`k_of_n_gate`, and :func:`merge_events`.  With the defaults
    (``smooth_window=1, k=1, n=1, min_duration_s=0, merge_gap_s=0``) it reduces
    to plain thresholding followed by adjacent-window merging.

    Parameters
    ----------
    scores : per-window probabilities for one recording (1-D, finite)
    window_times : ``(N, 2)`` array of ``[start_s, end_s]`` per window
    threshold : probability threshold applied after smoothing
    smooth_window, k, n, min_duration_s, merge_gap_s : see the step functions

    Returns
    -------
    list of ``(start_s, end_s)`` predicted seizure-event intervals.

    Examples
    --------
    >>> wt = np.array([[0, 4], [2, 6], [4, 8], [6, 10], [8, 12]], float)
    >>> sc = np.array([0.1, 0.9, 0.95, 0.2, 0.1])
    >>> scores_to_events(sc, wt, threshold=0.5)
    [(2.0, 8.0)]
    """
    smoothed = moving_average(scores, smooth_window)
    pos = smoothed >= threshold
    if n > 1 or k > 1:
        pos = k_of_n_gate(pos, k, n)
    return merge_events(pos, window_times, min_duration_s, merge_gap_s)
