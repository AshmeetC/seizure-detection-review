"""W1: SzCORE/NEDC-comparable event metrics (FA/24h, OVLP, TAES, time-in-warning).

These are additive: the pre-existing event keys must keep their exact values, so a
detection number computed before this milestone is still comparable afterwards.
"""
import numpy as np
import pytest

from sdlib.evaluate import (
    _merge_intervals,
    summarize_event_counts,
    taes_counts,
    warning_seconds,
)


# --- interval helpers -------------------------------------------------------

def test_merge_intervals_unions_and_sorts():
    assert _merge_intervals([(10, 20), (0, 5)]) == [(0.0, 5.0), (10.0, 20.0)]
    assert _merge_intervals([(0, 10), (5, 20)]) == [(0.0, 20.0)]
    assert _merge_intervals([(0, 10), (10, 20)]) == [(0.0, 20.0)]  # touching
    assert _merge_intervals([(5, 5), (1, 0)]) == []                # empty dropped


def test_warning_seconds_deoverlaps():
    assert warning_seconds([(0, 10), (5, 20), (30, 40)]) == 30.0
    assert warning_seconds([]) == 0.0


# --- TAES -------------------------------------------------------------------

def test_taes_exact_match_is_full_credit():
    tp, fp = taes_counts([(100.0, 140.0)], [(100.0, 140.0)])
    assert tp == pytest.approx(1.0)
    assert fp == pytest.approx(0.0)


def test_taes_gives_partial_credit_where_ovlp_gives_full():
    """The point of TAES: a sliver of overlap is not a detection."""
    true = [(0.0, 100.0)]
    pred = [(0.0, 5.0)]          # covers 5% of the seizure
    tp, fp = taes_counts(pred, true)
    assert tp == pytest.approx(0.05)
    assert fp == pytest.approx(0.0)


def test_taes_penalizes_long_alarms():
    """A 100 s alarm covering a 50 s seizure is half false alarm."""
    tp, fp = taes_counts([(0.0, 100.0)], [(0.0, 50.0)])
    assert tp == pytest.approx(1.0)
    assert fp == pytest.approx(0.5)


def test_taes_miss_scores_zero():
    tp, fp = taes_counts([(500.0, 600.0)], [(0.0, 100.0)])
    assert tp == pytest.approx(0.0)
    assert fp == pytest.approx(1.0)


def test_taes_handles_empty_inputs():
    assert taes_counts([], []) == (0.0, 0.0)
    assert taes_counts([], [(0.0, 10.0)]) == (0.0, 0.0)
    tp, fp = taes_counts([(0.0, 10.0)], [])
    assert (tp, fp) == (0.0, 1.0)


def test_taes_multiple_predictions_do_not_double_count():
    """Overlapping predictions are unioned before crediting coverage."""
    tp, _ = taes_counts([(0.0, 60.0), (30.0, 90.0)], [(0.0, 100.0)])
    assert tp == pytest.approx(0.9)


# --- TAES 1:1 pairing (NEDC comparability fix) -------------------------------

def test_taes_one_alarm_spanning_many_events_credits_only_the_first():
    """The core NEDC pairing defect: one long alarm spanning N clustered true
    events must NOT get N x full credit. Only the temporally first true event
    is paired; the rest are complete misses (FN), matching Shah et al. 2019's
    explicit rule: "if multiple reference events are detected by a single long
    hypothesis event, all but the first detections are considered as FNs."

    Pre-fix, this scored tp == 3.0 (each of the 3 true events independently
    scored against the union of predicted events). Post-fix it scores 1.0: only
    seizure #1 (fully covered) is paired; seizures #2 and #3 get nothing from
    this alarm.
    """
    pred = [(0.0, 300.0)]
    true = [(0.0, 20.0), (100.0, 120.0), (200.0, 220.0)]
    tp, fp = taes_counts(pred, true)
    assert tp == pytest.approx(1.0)
    # fp is unaffected by the pairing fix: fraction of the 300s alarm outside
    # the union of true events = (300 - 60) / 300.
    assert fp == pytest.approx(240.0 / 300.0)


def test_taes_one_alarm_spanning_many_events_partial_first_credit():
    """Same shape, but the first true event is only partially covered: the
    paired event's own fractional coverage still applies (TAES, not OVLP)."""
    pred = [(10.0, 300.0)]                       # starts 10s into seizure #1
    true = [(0.0, 20.0), (100.0, 120.0), (200.0, 220.0)]
    tp, _ = taes_counts(pred, true)
    assert tp == pytest.approx(0.5)               # only 10/20s of seizure #1


def test_taes_reverse_case_two_alarms_one_event_both_contribute():
    """Reverse of the defect: two SEPARATE alarms each covering a different
    part of one long true event both contribute (no exclusivity on the
    reference side - see the docstring's "Reverse case" section)."""
    pred = [(0.0, 40.0), (60.0, 100.0)]
    true = [(0.0, 100.0)]
    tp, fp = taes_counts(pred, true)
    assert tp == pytest.approx(0.8)
    assert fp == pytest.approx(0.0)               # both alarms fully inside the seizure


def test_taes_pairing_does_not_affect_1to1_non_clustered_case():
    """Regression guard: when events are already 1:1 and non-overlapping (the
    chb01-like case), the pairing fix changes nothing - this is exactly why
    the pre-fix chb01 numbers were reported as safe."""
    pred = [(0.0, 20.0), (100.0, 115.0), (200.0, 225.0)]
    true = [(0.0, 20.0), (100.0, 120.0), (200.0, 220.0)]
    tp, fp = taes_counts(pred, true)
    # seizure 1: full 20/20; seizure 2: 15/20; seizure 3: 20/20 (225 clipped to 220)
    expected_tp = 1.0 + 15.0 / 20.0 + 1.0
    assert tp == pytest.approx(expected_tp)


# --- summarize --------------------------------------------------------------

def test_fa_per_24h_is_consistent_with_fa_per_hour():
    m = summarize_event_counts(2, 2, 3, 1, [1.0], total_hours=4.0)
    assert m["false_alarms_per_24h"] == pytest.approx(m["event_false_alarms_per_hour"] * 24)
    assert m["false_alarms_per_24h"] == pytest.approx(6.0)


def test_ovlp_precision_and_f1():
    m = summarize_event_counts(n_true=2, n_detected=1, n_pred=3, n_false_alarms=2,
                               latencies=[0.0], total_hours=1.0)
    assert m["ovlp_sensitivity"] == pytest.approx(0.5)
    assert m["ovlp_precision"] == pytest.approx(1 / 3)
    assert m["ovlp_f1"] == pytest.approx(2 * 0.5 * (1 / 3) / (0.5 + 1 / 3))


def test_taes_block_only_present_when_requested():
    base = summarize_event_counts(1, 1, 1, 0, [0.0], 1.0)
    assert "taes_sensitivity" not in base
    assert "time_in_warning" not in base

    full = summarize_event_counts(1, 1, 1, 0, [0.0], 1.0,
                                  taes_tp=0.5, taes_fp=0.25, warning_s=360.0)
    assert full["taes_sensitivity"] == pytest.approx(0.5)
    assert full["taes_precision"] == pytest.approx(0.5 / 0.75)
    assert full["time_in_warning"] == pytest.approx(0.1)


def test_preexisting_keys_are_unchanged_by_the_new_arguments():
    """Regression guard: adding TAES/warning must not perturb the old numbers."""
    old_keys = ["n_true_events", "n_detected_events", "event_sensitivity",
                "n_pred_events", "n_false_alarms", "event_false_alarms_per_hour",
                "mean_detection_latency_s"]
    a = summarize_event_counts(5, 4, 7, 3, [1.0, 2.0], 2.5)
    b = summarize_event_counts(5, 4, 7, 3, [1.0, 2.0], 2.5,
                               taes_tp=1.0, taes_fp=2.0, warning_s=99.0)
    for k in old_keys:
        assert a[k] == b[k] or (np.isnan(a[k]) and np.isnan(b[k])), k


def test_degenerate_zero_hours_and_zero_events():
    m = summarize_event_counts(0, 0, 0, 0, [], 0.0, taes_tp=0.0, taes_fp=0.0,
                               warning_s=0.0)
    assert np.isnan(m["event_sensitivity"])
    assert np.isnan(m["false_alarms_per_24h"])
    assert np.isnan(m["taes_sensitivity"])
