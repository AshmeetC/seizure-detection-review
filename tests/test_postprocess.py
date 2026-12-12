"""Unit tests for sdlib.postprocess (smoothing, gating, event merging)."""
import numpy as np
import pytest

from sdlib.postprocess import (
    k_of_n_gate,
    merge_events,
    moving_average,
    scores_to_events,
)


# --- moving_average ---------------------------------------------------------

def test_moving_average_identity_when_window_one():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    out = moving_average(x, 1)
    assert np.array_equal(out, x)
    assert out is not x  # returns a copy


def test_moving_average_centered_with_edge_shrink():
    out = moving_average(np.array([0.0, 0, 1, 0, 0]), 3)
    np.testing.assert_allclose(out, [0.0, 1 / 3, 1 / 3, 1 / 3, 0.0])


def test_moving_average_constant_signal_unchanged():
    x = np.full(7, 2.5)
    np.testing.assert_allclose(moving_average(x, 5), x)


def test_moving_average_empty():
    assert moving_average(np.array([]), 3).size == 0


def test_moving_average_rejects_bad_window():
    with pytest.raises(ValueError):
        moving_average(np.array([1.0, 2.0]), 0)


# --- k_of_n_gate ------------------------------------------------------------

def test_k_of_n_gate_basic():
    out = k_of_n_gate(np.array([0, 1, 1, 0, 1, 0, 0]), k=2, n=3)
    assert out.dtype == bool
    np.testing.assert_array_equal(out.astype(int), [0, 0, 1, 1, 1, 0, 0])


def test_k_of_n_gate_consecutive_when_k_equals_n():
    out = k_of_n_gate(np.array([1, 1, 1, 0]), k=3, n=3)
    np.testing.assert_array_equal(out.astype(int), [0, 0, 1, 0])


def test_k_of_n_gate_noop_when_n_one():
    pos = np.array([0, 1, 0, 1])
    np.testing.assert_array_equal(k_of_n_gate(pos, k=1, n=1).astype(int), pos)


def test_k_of_n_gate_rejects_k_greater_than_n():
    with pytest.raises(ValueError):
        k_of_n_gate(np.array([1, 0]), k=3, n=2)


# --- merge_events -----------------------------------------------------------

WT = np.array([[0, 4], [2, 6], [4, 8], [10, 14], [12, 16]], float)


def test_merge_events_adjacent_runs():
    assert merge_events(np.array([1, 1, 0, 1, 1]), WT) == [(0.0, 6.0), (10.0, 16.0)]


def test_merge_events_bridges_short_gap():
    assert merge_events(np.array([1, 1, 0, 1, 1]), WT, merge_gap_s=5.0) == [(0.0, 16.0)]


def test_merge_events_drops_short_events():
    assert merge_events(np.array([1, 0, 0, 0, 0]), WT, min_duration_s=5.0) == []


def test_merge_events_empty():
    assert merge_events(np.array([], dtype=bool), np.empty((0, 2))) == []


def test_merge_events_all_positive_single_interval():
    assert merge_events(np.ones(5), WT) == [(0.0, 16.0)]


def test_merge_events_shape_mismatch_raises():
    with pytest.raises(ValueError):
        merge_events(np.array([1, 0, 1]), WT)  # len 3 vs 5 rows


# --- scores_to_events + determinism ----------------------------------------

def test_scores_to_events_pipeline():
    wt = np.array([[0, 4], [2, 6], [4, 8], [6, 10], [8, 12]], float)
    sc = np.array([0.1, 0.9, 0.95, 0.2, 0.1])
    assert scores_to_events(sc, wt, threshold=0.5) == [(2.0, 8.0)]


def test_scores_to_events_gating_suppresses_isolated_positive():
    # One stray high window; k-of-n gating should yield no event.
    wt = np.array([[i * 2, i * 2 + 4] for i in range(6)], float)
    sc = np.array([0.0, 0.99, 0.0, 0.0, 0.0, 0.0])
    assert scores_to_events(sc, wt, threshold=0.5, k=3, n=5) == []


def test_scores_to_events_deterministic():
    rng = np.random.RandomState(0)
    sc = rng.rand(50)
    wt = np.array([[i * 2, i * 2 + 4] for i in range(50)], float)
    a = scores_to_events(sc, wt, 0.5, smooth_window=3, k=2, n=4, min_duration_s=4.0)
    b = scores_to_events(sc, wt, 0.5, smooth_window=3, k=2, n=4, min_duration_s=4.0)
    assert a == b
