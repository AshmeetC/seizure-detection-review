"""W3: above-chance testing (analytic random predictor + alarm-time surrogates)."""
import numpy as np
import pytest

from sdlib.chance import analytic_chance_test, binomial_sf, surrogate_chance_test


# --- binomial tail ----------------------------------------------------------

def test_binomial_sf_endpoints():
    assert binomial_sf(0, 10, 0.3) == pytest.approx(1.0)
    assert binomial_sf(11, 10, 0.3) == 0.0
    assert binomial_sf(10, 10, 0.5) == pytest.approx(0.5 ** 10)


def test_binomial_sf_matches_scipy_free_reference():
    """P(X>=5 | n=10, p=0.5) = 1 - CDF(4); computed here by direct summation."""
    from math import comb
    expect = sum(comb(10, i) * 0.5 ** 10 for i in range(5, 11))
    assert binomial_sf(5, 10, 0.5) == pytest.approx(expect)


def test_binomial_sf_is_monotone_in_k():
    vals = [binomial_sf(k, 20, 0.4) for k in range(21)]
    assert all(a >= b for a, b in zip(vals, vals[1:]))


def test_binomial_sf_degenerate_p():
    assert binomial_sf(0, 5, 0.0) == pytest.approx(1.0)
    assert binomial_sf(1, 5, 0.0) == 0.0
    assert binomial_sf(5, 5, 1.0) == pytest.approx(1.0)


# --- analytic chance test ---------------------------------------------------

def test_high_sensitivity_at_low_alarm_burden_beats_chance():
    r = analytic_chance_test(n_targets=52, n_detected=40, hit_probability=0.10)
    assert r["sensitivity"] == pytest.approx(40 / 52)
    assert r["p_value"] < 1e-10
    assert r["above_chance"] is True
    assert r["ci_excludes_chance"] is True


def test_sensitivity_bought_with_constant_alarming_does_not_beat_chance():
    """The whole point: 90 % sensitivity is worthless if you alarm 90 % of the time."""
    r = analytic_chance_test(n_targets=52, n_detected=47, hit_probability=0.90)
    assert r["sensitivity"] == pytest.approx(47 / 52)
    assert r["p_value"] > 0.05
    assert r["above_chance"] is False


def test_chance_level_result_is_not_significant():
    r = analytic_chance_test(n_targets=52, n_detected=16, hit_probability=0.30)
    assert 0.3 < r["p_value"] < 0.7
    assert r["above_chance"] is False


def test_wilson_interval_is_bounded_and_contains_the_estimate():
    for k in (0, 1, 26, 51, 52):
        r = analytic_chance_test(52, k, 0.2)
        assert 0.0 <= r["ci_low"] <= r["sensitivity"] <= r["ci_high"] <= 1.0


def test_small_n_widens_the_interval():
    """52 targets is a small sample; the CI must reflect that."""
    wide = analytic_chance_test(52, 26, 0.2)
    narrow = analytic_chance_test(520, 260, 0.2)
    assert (wide["ci_high"] - wide["ci_low"]) > (narrow["ci_high"] - narrow["ci_low"])
    assert (wide["ci_high"] - wide["ci_low"]) > 0.25


def test_zero_targets_is_nan_not_a_crash():
    r = analytic_chance_test(0, 0, 0.3)
    assert np.isnan(r["sensitivity"])
    assert r["above_chance"] is False


# --- surrogate test ---------------------------------------------------------

def _aligned_alarms(onsets, sph, sop):
    """One alarm sitting exactly inside each target's prediction window."""
    return [(o - sph - sop + 10.0, o - sph - 10.0) for o in onsets]


def test_perfectly_aligned_alarms_beat_the_surrogates():
    onsets = [5000.0, 20000.0, 40000.0, 60000.0, 80000.0]
    sph, sop = 300.0, 1800.0
    r = surrogate_chance_test(_aligned_alarms(onsets, sph, sop), onsets,
                              [(0.0, 100000.0)], sph, sop, n_surrogates=200)
    assert r["sensitivity"] == pytest.approx(1.0)
    assert r["p_value"] < 0.05
    assert r["above_chance"] is True
    assert r["surrogate_mean_sensitivity"] < 0.5


def test_random_alarms_do_not_beat_the_surrogates():
    rng = np.random.default_rng(0)
    onsets = [5000.0, 20000.0, 40000.0, 60000.0, 80000.0]
    starts = rng.uniform(0, 99000, size=5)
    alarms = [(float(s), float(s + 600)) for s in starts]
    r = surrogate_chance_test(alarms, onsets, [(0.0, 100000.0)], 300.0, 1800.0,
                              n_surrogates=200)
    assert r["p_value"] > 0.05
    assert r["above_chance"] is False


def test_surrogate_p_value_can_never_be_zero():
    onsets = [5000.0, 20000.0]
    r = surrogate_chance_test(_aligned_alarms(onsets, 300.0, 1800.0), onsets,
                              [(0.0, 100000.0)], 300.0, 1800.0, n_surrogates=50)
    assert r["p_value"] >= 1.0 / 51.0


def test_surrogate_is_deterministic_under_seed():
    onsets = [5000.0, 20000.0, 40000.0]
    a = _aligned_alarms(onsets, 300.0, 1800.0)
    r1 = surrogate_chance_test(a, onsets, [(0.0, 100000.0)], 300.0, 1800.0,
                               n_surrogates=100, seed=7)
    r2 = surrogate_chance_test(a, onsets, [(0.0, 100000.0)], 300.0, 1800.0,
                               n_surrogates=100, seed=7)
    assert r1 == r2


def test_surrogate_handles_no_targets():
    r = surrogate_chance_test([(0.0, 10.0)], [], [(0.0, 100.0)], 1.0, 1.0)
    assert np.isnan(r["p_value"])
    assert r["above_chance"] is False
