"""Recording-duration denominator in crosspatient._event_level_metrics.

The per-recording duration that feeds the FA/h denominator must be the window
SPAN of the recording (``max(end) - min(start)``), not ``max(end)``.  The two
agree only when the cache stores WITHIN-FILE window times (first window at
t=0, as sdlib/dataset.py emits: ``for start in range(0, n_samp - wl + 1, step)``
=> t0 = 0/sfreq = 0.0 exactly).  The prediction cache stores ABSOLUTE
wall-clock window times, where ``max(end)`` silently charges the whole
time-since-epoch as recorded hours and deflates FA/h by orders of magnitude.

Every expected value below is hand-worked in a comment; the fixtures use plain
non-overlapping 10 s windows and an explicit postprocess block so nothing here
depends on config.yaml tuning.
"""
import numpy as np
import pytest

from sdlib.crosspatient import _event_level_metrics

# smoothing/gating OFF and no min-duration/merge-gap => scores_to_events reduces
# to "threshold, then merge adjacent positive windows", which is hand-checkable.
CFG = {"postprocess": {"smoothing_window": 1, "k_of_n": None,
                       "min_event_seconds": 0.0, "merge_gap_seconds": 0.0}}
THR = 0.5


def _recording(n_windows, seizure_idx=(), alarm_idx=(), t0=0.0, win_s=10.0):
    """n contiguous non-overlapping win_s windows starting at t0.

    Returns (window_times, y, scores).  Scores are 0.9 on seizure OR alarm
    windows and 0.1 elsewhere, so the threshold 0.5 fires exactly there.
    """
    starts = t0 + win_s * np.arange(n_windows, dtype=float)
    wt = np.column_stack([starts, starts + win_s])
    y = np.zeros(n_windows, dtype=int)
    y[list(seizure_idx)] = 1
    sc = np.full(n_windows, 0.1)
    sc[list(seizure_idx)] = 0.9
    sc[list(alarm_idx)] = 0.9
    return wt, y, sc


# --- (a) within-file times: hand-computed denominator and FA/h ---------------

def test_within_file_recording_denominator_and_fa_per_hour():
    """180 x 10 s windows => [0, 1800] s = 0.5 h; 2 false alarms => 4.0 FA/h.

    Hand-work: seizure at windows 100-102 => true event (1000, 1030); the same
    windows score 0.9 => one predicted event (1000, 1030) that overlaps it =>
    1/1 detected, latency 0.  Isolated alarms at windows 20 and 150 =>
    (200, 210) and (1500, 1510), overlapping no true event => 2 false alarms.
    span = 1800.0 - 0.0 = 1800 s = 0.5 h  =>  2 / 0.5 = 4.0 FA/h,
    and 4.0 * 24 = 96.0 FA/24h.
    """
    wt, y, sc = _recording(180, seizure_idx=(100, 101, 102), alarm_idx=(20, 150))
    g = np.array(["fileA.edf"] * 180)

    m = _event_level_metrics(g, y, wt, sc, THR, CFG)

    assert m["n_true_events"] == 1
    assert m["n_detected_events"] == 1
    assert m["n_pred_events"] == 3
    assert m["n_false_alarms"] == 2
    assert m["event_false_alarms_per_hour"] == pytest.approx(4.0)
    assert m["false_alarms_per_24h"] == pytest.approx(96.0)
    # min(start) == 0 here, so span == max(end): this is exactly the case where
    # the fix is a no-op and pre-existing detection numbers stay bit-identical.
    assert wt[:, 0].min() == 0.0
    assert (wt[:, 1].max() - wt[:, 0].min()) == wt[:, 1].max() == 1800.0


# --- (b) frame invariance: the regression the fix exists for -----------------

def test_metrics_are_invariant_to_a_time_origin_shift():
    """Same windows shifted +10000 s must give IDENTICAL metrics.

    Pre-fix (`tot_seconds = max(end)`) the denominator becomes 11800 s =
    3.2778 h and FA/h collapses to 2 / 3.2778 = 0.6102 -- a 6.6x understatement
    of the false-alarm rate purely from the choice of time origin.  Post-fix the
    span is 1800 s in both frames, so every key matches.
    """
    wt, y, sc = _recording(180, seizure_idx=(100, 101, 102), alarm_idx=(20, 150))
    g = np.array(["fileA.edf"] * 180)

    base = _event_level_metrics(g, y, wt, sc, THR, CFG)
    shifted = _event_level_metrics(g, y, wt + 10000.0, sc, THR, CFG)

    assert set(base) == set(shifted)
    for key, val in base.items():
        got = shifted[key]
        if isinstance(val, float) and np.isnan(val):
            assert np.isnan(got), key
        else:
            assert got == pytest.approx(val), key
    assert shifted["event_false_alarms_per_hour"] == pytest.approx(4.0)
    # the pre-fix value, pinned so the regression is unmistakable:
    assert shifted["event_false_alarms_per_hour"] != pytest.approx(2.0 / (11800.0 / 3600.0))


# --- (c) two recordings: spans accumulate ------------------------------------

def test_two_groups_accumulate_hand_summed_span():
    """fileA span 1800 s (2 FA) + fileB span 900 s (1 FA) = 2700 s = 0.75 h.

    3 false alarms / 0.75 h = 4.0 FA/h.  fileB carries no seizure, so the true
    event count stays 1 and event_sensitivity stays 1.0.  fileB is written in an
    ABSOLUTE frame (starts at 50000 s) to show accumulation is per-recording
    span, never a global max.
    """
    wt_a, y_a, sc_a = _recording(180, seizure_idx=(100, 101, 102), alarm_idx=(20, 150))
    wt_b, y_b, sc_b = _recording(90, alarm_idx=(40,), t0=50000.0)

    g = np.array(["fileA.edf"] * 180 + ["fileB.edf"] * 90)
    wt = np.vstack([wt_a, wt_b])
    y = np.concatenate([y_a, y_b])
    sc = np.concatenate([sc_a, sc_b])

    m = _event_level_metrics(g, y, wt, sc, THR, CFG)

    assert m["n_true_events"] == 1
    assert m["event_sensitivity"] == pytest.approx(1.0)
    assert m["n_false_alarms"] == 3
    assert m["event_false_alarms_per_hour"] == pytest.approx(3.0 / 0.75)  # 4.0


# --- (d) documented corner: non-finite scores shrink the retained span -------

def test_masked_leading_windows_use_span_of_retained_windows():
    """DOCUMENTED CORNER, not a contract we depend on today.

    _event_level_metrics drops non-finite-score rows before computing the span,
    so masking out windows 0-59 leaves windows 60-179 => span
    1800.0 - 600.0 = 1200 s = 1/3 h.  The masked-away alarm at window 20
    disappears with them, leaving 1 false alarm => 1 / (1/3) = 3.0 FA/h.

    On the CURRENT scoring path this branch is unreachable: scores are
    clf.predict_proba(...)[:, pos] (finite by construction) and the score-adapt
    transforms are nan-guarded (score_adapt._apply_zscore ends in np.nan_to_num;
    quantile is a rank map).  It is pinned so that if a future scoring path can
    emit NaN, this behaviour is a deliberate choice rather than a surprise.
    """
    wt, y, sc = _recording(180, seizure_idx=(100, 101, 102), alarm_idx=(20, 150))
    sc[:60] = np.nan
    g = np.array(["fileA.edf"] * 180)

    m = _event_level_metrics(g, y, wt, sc, THR, CFG)

    assert m["n_false_alarms"] == 1
    assert m["n_detected_events"] == 1
    assert m["event_false_alarms_per_hour"] == pytest.approx(3.0)


def test_all_scores_non_finite_yields_no_duration():
    """Whole recording masked => no group contributes => nan FA/h, not a crash."""
    wt, y, sc = _recording(60, alarm_idx=(10,))
    sc[:] = np.nan
    m = _event_level_metrics(np.array(["fileA.edf"] * 60), y, wt, sc, THR, CFG)
    assert np.isnan(m["event_false_alarms_per_hour"])
    assert m["n_pred_events"] == 0
