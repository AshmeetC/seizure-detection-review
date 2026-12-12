"""Unit tests for event-level scoring and threshold selection in sdlib.evaluate."""
import numpy as np
import pytest

from sdlib.evaluate import (
    event_metrics,
    match_events,
    select_threshold,
    summarize_event_counts,
)


# --- match_events -----------------------------------------------------------

def test_match_events_detects_and_counts_false_alarm():
    n_det, n_fa, lat = match_events([(98, 145), (300, 305)], [(100, 140), (500, 520)])
    assert n_det == 1            # event #1 detected, #2 missed
    assert n_fa == 1             # the (300,305) prediction hits nothing
    assert lat == [0.0]          # prediction starts before onset -> clamped to 0


def test_match_events_latency_positive():
    n_det, n_fa, lat = match_events([(105, 140)], [(100, 140)])
    assert n_det == 1 and n_fa == 0
    assert lat == [5.0]


def test_match_events_one_prediction_spans_two_truths():
    n_det, n_fa, lat = match_events([(90, 530)], [(100, 140), (500, 520)])
    assert n_det == 2 and n_fa == 0
    assert lat == [0.0, 0.0]


def test_match_events_two_predictions_one_truth_no_false_alarm():
    n_det, n_fa, _ = match_events([(100, 110), (120, 140)], [(100, 140)])
    assert n_det == 1 and n_fa == 0


def test_match_events_touching_endpoints_is_not_overlap():
    n_det, n_fa, _ = match_events([(140, 150)], [(100, 140)])
    assert n_det == 0 and n_fa == 1


def test_match_events_min_overlap_threshold():
    # 1 s of overlap but min_overlap_s=2 -> not a detection.
    n_det, n_fa, _ = match_events([(139, 150)], [(100, 140)], min_overlap_s=2.0)
    assert n_det == 0 and n_fa == 1


# --- summarize_event_counts -------------------------------------------------

def test_summarize_event_counts_rates():
    m = summarize_event_counts(n_true=4, n_detected=3, n_pred=5, n_false_alarms=2,
                               latencies=[1.0, 3.0], total_hours=2.0)
    assert m["event_sensitivity"] == pytest.approx(0.75)
    assert m["event_false_alarms_per_hour"] == pytest.approx(1.0)
    assert m["mean_detection_latency_s"] == pytest.approx(2.0)


def test_summarize_event_counts_handles_empty():
    m = summarize_event_counts(0, 0, 0, 0, [], 0.0)
    assert np.isnan(m["event_sensitivity"])
    assert np.isnan(m["event_false_alarms_per_hour"])
    assert np.isnan(m["mean_detection_latency_s"])


def test_event_metrics_end_to_end():
    m = event_metrics([(98, 145), (300, 305)], [(100, 140), (500, 520)], total_hours=1.0)
    assert (m["n_detected_events"], m["n_false_alarms"]) == (1, 1)
    assert m["event_sensitivity"] == pytest.approx(0.5)


# --- select_threshold -------------------------------------------------------

Y = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0])
S = np.array([0.2, 0.4, 0.6, 0.8, 0.95, 0.05, 0.1, 0.15, 0.3, 0.5])


def test_select_threshold_target_sensitivity_catches_target_fraction():
    thr, info = select_threshold(Y, S, "target_sensitivity", target_sensitivity=0.80)
    assert thr == pytest.approx(0.4)
    assert info["threshold_oof_sensitivity"] >= 0.80
    assert info["threshold_tuned_for"] == "target_sensitivity"


def test_select_threshold_full_sensitivity():
    thr, info = select_threshold(Y, S, "target_sensitivity", target_sensitivity=0.90)
    assert thr == pytest.approx(0.2)
    assert info["threshold_oof_sensitivity"] == pytest.approx(1.0)


def test_select_threshold_f1():
    thr, info = select_threshold(Y, S, "f1")
    assert info["threshold_tuned_for"] == "f1"
    assert 0.0 <= info["threshold_oof_f1"] <= 1.0


def test_select_threshold_fixed_and_degenerate_fallback():
    thr, info = select_threshold(Y, S, "fixed", fixed_threshold=0.5)
    assert thr == 0.5 and info["threshold_tuned_for"] == "fixed"
    # single-class input -> fall back to fixed
    thr2, info2 = select_threshold(np.zeros(3), np.array([0.1, 0.2, 0.3]),
                                   "target_sensitivity")
    assert info2["threshold_tuned_for"] == "fixed"


def test_select_threshold_ignores_nan_scores():
    y = np.array([1, 1, 0, 0])
    s = np.array([0.9, np.nan, 0.1, 0.2])
    thr, info = select_threshold(y, s, "target_sensitivity", target_sensitivity=1.0)
    assert np.isfinite(thr)
