"""Unit tests for sdlib.evaluate.select_threshold_event (event-targeted threshold).

These are synthetic, fully deterministic tests using small score / window_time /
group arrays.  They cover the three behaviours the selector must guarantee:

(a) it picks the HIGHEST threshold that still meets target_event_sensitivity
    (fewest alarms among the thresholds that hold detection);
(b) the unreachable-target fallback sets ``threshold_event_target_reached`` False
    and picks the lowest-event-FA candidate;
(c) per-recording matching: events in different groups never cross-match.

The event pipeline (smoothing / k-of-n / min_event / merge_gap) is configured via
``postprocess_cfg`` exactly as ``train._event_level_metrics`` configures it.
"""
import numpy as np
import pytest

from sdlib.evaluate import select_threshold_event


# A trivial post-process config: no smoothing, no gating, no min-duration/merge,
# so each above-threshold window is its own 1-window event.  This isolates the
# selector's threshold-sweep logic from the post-processing parameters.
PLAIN_PP = {
    "smoothing_window": 1,
    "k_of_n": None,
    "min_event_seconds": 0.0,
    "merge_gap_seconds": 0.0,
}


def _windows(n, step=2.0, length=4.0):
    """n contiguous (start, end) windows at the given step/length (seconds)."""
    starts = np.arange(n) * step
    return np.column_stack([starts, starts + length]).astype(float)


def _at(offsets, length=2.0):
    """(start, end) windows at explicit, well-separated time offsets (seconds)."""
    s = np.asarray(offsets, dtype=float)
    return np.column_stack([s, s + length])


def test_picks_highest_threshold_meeting_target():
    """One recording, one seizure spanning two positive windows with scores 0.8
    and 0.6, plus a noise window at 0.3.  Targeting 100% event sensitivity, the
    selector picks the HIGHEST candidate threshold that still detects the event.

    Candidate positive scores are {0.8, 0.6} (descending).  At thr=0.8 the 0.8
    window still fires and overlaps the annotated event, so the event is
    detected at the highest candidate -> thr=0.8 wins (0.6 would also detect but
    is lower, hence more alarms).
    """
    groups = np.array(["A", "A", "A"])
    wt = _windows(3)
    # windows 0,1 are the seizure; window 2 is non-seizure noise.
    y_true = np.array([1, 1, 0])
    y_score = np.array([0.8, 0.6, 0.3])

    thr, info = select_threshold_event(
        y_true, y_score, wt, groups, PLAIN_PP, target_event_sensitivity=1.0)

    assert info["threshold_event_target_reached"] is True
    assert info["threshold_oof_event_sensitivity"] == pytest.approx(1.0)
    # Highest positive score that still detects the (only) event -> 0.8.
    assert thr == pytest.approx(0.8)


def test_highest_threshold_is_chosen_over_lower_detecting_ones():
    """Two recordings, each with one seizure window. Recording A's seizure window
    scores 0.9; recording B's seizure window scores 0.5.  To keep BOTH events
    (target 100%) the threshold can be at most 0.5.  The candidate set is
    {0.9, 0.5}; thr=0.9 only detects A (50% sens), thr=0.5 detects both (100%).
    So the selector must drop to 0.5 -- the highest threshold meeting the target.
    """
    groups = np.array(["A", "A", "B", "B"])
    wt = np.vstack([_windows(2), _windows(2)])
    y_true = np.array([1, 0, 1, 0])
    y_score = np.array([0.9, 0.2, 0.5, 0.1])

    thr, info = select_threshold_event(
        y_true, y_score, wt, groups, PLAIN_PP, target_event_sensitivity=1.0)

    assert info["threshold_event_target_reached"] is True
    assert info["threshold_oof_event_sensitivity"] == pytest.approx(1.0)
    assert thr == pytest.approx(0.5)


# Post-process config with a min-event filter that drops single-window events:
# windows are 2 s long, so a lone above-threshold window forms a 2 s predicted
# event which is dropped by min_event_seconds=10.  A true event that consists of
# only one window can therefore NEVER be detected -> the 100% target is
# genuinely unreachable, exercising the fallback branch.
MIN_EVENT_PP = {
    "smoothing_window": 1,
    "k_of_n": None,
    "min_event_seconds": 10.0,
    "merge_gap_seconds": 0.0,
}


def test_unreachable_target_falls_back_to_lowest_fa():
    """Genuine unreachable target via the min-event filter.

    Recording A has a single-window true seizure (offset 0, score 0.8) plus a
    well-separated noise window (offset 50, score 0.3).  With
    ``min_event_seconds=10`` every 2 s predicted event is dropped, so the
    seizure can never be detected at any threshold -> max event sensitivity 0.0
    < target 1.0.  The selector must set ``threshold_event_target_reached``
    False and fall back to the lowest-event-FA candidate.
    """
    groups = np.array(["A", "A"])
    wt = _at([0.0, 50.0])
    y_true = np.array([1, 0])
    y_score = np.array([0.8, 0.3])

    thr, info = select_threshold_event(
        y_true, y_score, wt, groups, MIN_EVENT_PP, target_event_sensitivity=1.0)

    assert info["threshold_event_target_reached"] is False
    assert info["threshold_tuned_for"] == "event_sensitivity"
    # No predicted event can survive the min-event filter -> 0 detections, 0 FAs.
    assert info["threshold_oof_event_sensitivity"] == pytest.approx(0.0)
    assert info["threshold_oof_event_fa_per_hour"] == pytest.approx(0.0)
    # Fallback still returns a concrete (highest, lowest-FA) candidate threshold.
    assert np.isfinite(thr)
    assert thr == pytest.approx(0.8)


def test_per_recording_matching_no_cross_match():
    """A predicted event in recording A must NOT be credited against a true
    seizure in recording B.

    Recording A: seizure window @ offset 0 (score 0.9); noise window @ offset 50
        (score 0.5).
    Recording B: seizure window @ offset 0 (score 0.2, low -> only fires at a low
        threshold); noise window @ offset 50 (score 0.9 -> a high-scoring FALSE
        positive at the SAME offset as A's seizure).

    The seizure/noise offsets are well separated so windows never overlap in
    time.  If matching leaked across recordings, B's high-scoring noise window
    (0.9) at A's seizure offset could spuriously 'detect' something, and the
    selector would meet 100% at thr=0.9.  With strict per-recording matching it
    does NOT: at thr=0.9 only A's seizure is detected (B's seizure scores 0.2),
    so 100% is reached only once the threshold drops to 0.2.
    """
    groups = np.array(["A", "A", "B", "B"])
    wt = np.vstack([_at([0.0, 50.0]), _at([0.0, 50.0])])
    y_true = np.array([1, 0, 1, 0])
    #          A-seiz  A-noise  B-seiz(low)  B-noise(high)
    y_score = np.array([0.9, 0.5, 0.2, 0.9])

    thr, info = select_threshold_event(
        y_true, y_score, wt, groups, PLAIN_PP, target_event_sensitivity=1.0)

    # 100% event sensitivity requires detecting B's seizure (score 0.2), so the
    # highest threshold meeting the target is 0.2 -- the selector did NOT stop at
    # 0.9 (it would have, had cross-recording matching existed).
    assert thr == pytest.approx(0.2)
    assert info["threshold_oof_event_sensitivity"] == pytest.approx(1.0)


def test_cross_match_would_have_picked_higher_threshold():
    """Contrast to the previous test: at thr=0.9 the per-recording event
    sensitivity is exactly 0.5 (only A's seizure detected; B's 0.9 window is a
    false alarm, NOT a detection of B's seizure).  Targeting 0.5 therefore stops
    at the highest threshold 0.9 -- proving B's seizure is genuinely undetected
    at 0.9 under strict per-recording matching.
    """
    groups = np.array(["A", "A", "B", "B"])
    wt = np.vstack([_at([0.0, 50.0]), _at([0.0, 50.0])])
    y_true = np.array([1, 0, 1, 0])
    y_score = np.array([0.9, 0.5, 0.2, 0.9])

    thr, info = select_threshold_event(
        y_true, y_score, wt, groups, PLAIN_PP, target_event_sensitivity=0.5)

    assert thr == pytest.approx(0.9)
    assert info["threshold_oof_event_sensitivity"] == pytest.approx(0.5)


def test_no_positive_scores_falls_back_to_fixed():
    """Degenerate: no positive-labeled finite scores -> fixed-threshold fallback."""
    groups = np.array(["A", "A"])
    wt = _windows(2)
    y_true = np.array([0, 0])
    y_score = np.array([0.3, 0.7])

    thr, info = select_threshold_event(
        y_true, y_score, wt, groups, PLAIN_PP,
        target_event_sensitivity=1.0, fixed_threshold=0.42)

    assert thr == pytest.approx(0.42)
    assert info["threshold_tuned_for"] == "fixed"
