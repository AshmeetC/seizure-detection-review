"""Independent (verifier-authored) synthetic-ground-truth tests for
sdlib.chance.

surrogate_chance_test (and its new siblings periodic_chance_test /
circadian_chance_test) are about to be used to decide whether the
project's prediction result is real. These tests do not trust the module's
own docstrings or the developer's self-report -- they construct scenarios
where the CORRECT answer is known analytically and check the code reaches it,
with special emphasis on the failure mode an analytic (burden-only) test
cannot catch: an alarm that is on essentially all the time trivially
"predicts" every seizure and MUST NOT look statistically significant.
"""
import numpy as np
import pytest

from sdlib.chance import (
    circadian_chance_test,
    fit_circadian_density,
    periodic_chance_test,
    surrogate_chance_test,
    time_of_day_seconds,
)


def _aligned_alarms(onsets, sph, sop):
    """One alarm sitting exactly inside each target's prediction window."""
    return [(o - sph - sop + 10.0, o - sph - 10.0) for o in onsets]


ONSETS = [5000.0, 20000.0, 40000.0, 60000.0, 80000.0]
SPH, SOP = 300.0, 1800.0
RECORD_START, RECORD_END = 0.0, 100000.0
# 2026-12 audit remediation: surrogate_chance_test now takes the SCORED
# intervals instead of (record_start, record_end) -- the whole-span rotation
# was anti-conservative on records with unscored gaps.  Every scenario in this
# module is a record scored end to end, i.e. one scored interval.
SCORED = [(RECORD_START, RECORD_END)]


# --- surrogate_chance_test: the critical always-alarming failure mode ------ #

def test_always_alarming_predicts_everything_but_is_NOT_significant():
    """THE single most important property (per the verification brief): an
    alarm that is ON for literally the entire recording trivially covers
    every target window (sensitivity 1.0) but destroys no information when
    circularly shifted -- every surrogate ALSO covers everything, so the
    p-value must land at (or extremely near) 1.0, not near 0."""
    alarms = [(RECORD_START, RECORD_END)]  # ON 100% of the time
    r = surrogate_chance_test(alarms, ONSETS, SCORED, SPH, SOP,
                              n_surrogates=500, seed=1)
    assert r["sensitivity"] == pytest.approx(1.0)
    assert r["n_detected"] == len(ONSETS)
    assert r["surrogate_mean_sensitivity"] == pytest.approx(1.0), (
        "every surrogate should ALSO detect everything, since the alarm "
        "covers the entire timeline and shifting it changes nothing")
    assert r["p_value"] == pytest.approx(1.0), (
        "got p=%r; an always-on alarm must NOT look significant -- this is "
        "exactly the failure mode the analytic (burden-only) test cannot "
        "catch" % r["p_value"])
    assert r["above_chance"] is False


def test_near_full_duty_cycle_alarm_is_still_not_significant():
    """Same failure mode at ~98pct (not literally 100pct) duty cycle: a huge
    alarm block with a small gap placed far from any target window still
    scores sensitivity 1.0, but must remain nowhere near significant because
    the surrogates achieve almost the same hit rate."""
    span = RECORD_END - RECORD_START
    gap_lo = RECORD_START + 0.97 * span
    gap_hi = gap_lo + 0.02 * span
    alarms = [(RECORD_START, gap_lo), (gap_hi, RECORD_END)]
    r = surrogate_chance_test(alarms, ONSETS, SCORED, SPH, SOP,
                              n_surrogates=500, seed=2)
    assert r["sensitivity"] == pytest.approx(1.0)
    assert r["surrogate_mean_sensitivity"] > 0.9
    assert r["p_value"] > 0.2, (
        "a 98-percent-duty-cycle alarm scored p=%r; should be nowhere near "
        "significant" % r["p_value"])
    assert r["above_chance"] is False


def test_zero_alarms_gives_zero_sensitivity_and_p_one_no_crash():
    r = surrogate_chance_test([], ONSETS, SCORED, SPH, SOP,
                              n_surrogates=200, seed=3)
    assert r["sensitivity"] == 0.0
    assert r["n_detected"] == 0
    assert r["surrogate_mean_sensitivity"] == 0.0
    assert r["p_value"] == pytest.approx(1.0)
    assert r["above_chance"] is False
    assert np.isfinite(r["p_value"])


def test_perfectly_targeted_alarms_beat_chance_with_small_p():
    """Ground truth in the other direction: alarms placed to deliberately
    cover EVERY target's preictal window (and nothing else) must score
    sensitivity 1.0 with a small p-value."""
    alarms = _aligned_alarms(ONSETS, SPH, SOP)
    r = surrogate_chance_test(alarms, ONSETS, SCORED, SPH, SOP,
                              n_surrogates=500, seed=4)
    assert r["sensitivity"] == pytest.approx(1.0)
    assert r["p_value"] < 0.05
    assert r["above_chance"] is True


def test_surrogate_p_floor_holds_even_when_observed_beats_every_surrogate():
    """The add-one estimator can never return exactly 0, even in the most
    extreme case (observed beats literally all surrogates)."""
    alarms = _aligned_alarms(ONSETS, SPH, SOP)
    r = surrogate_chance_test(alarms, ONSETS, SCORED, SPH, SOP,
                              n_surrogates=1000, seed=5)
    assert r["p_value"] >= 1.0 / 1001.0
    assert r["p_value"] > 0.0


def test_random_alarms_p_values_are_roughly_uniform_across_seeds():
    """The core calibration check for a null instrument: run MANY independent
    realizations of alarms placed independently of the target onsets and
    confirm the resulting p-values are (approximately) Uniform(0, 1) -- not
    systematically tiny. A test that checks only one seed proves nothing."""
    onset_rng = np.random.default_rng(123)
    span = RECORD_END - RECORD_START
    n_trials = 60
    pvals = []
    for trial in range(n_trials):
        starts = onset_rng.uniform(0.0, span - 700.0, size=len(ONSETS))
        alarms = [(float(s), float(s + 600.0)) for s in starts]
        r = surrogate_chance_test(alarms, ONSETS, SCORED,
                                  SPH, SOP, n_surrogates=200, seed=trial)
        pvals.append(r["p_value"])
    pvals = np.array(pvals)
    assert np.all(np.isfinite(pvals))
    # NOTE: with only 5 short (600s) alarms scattered over a 100000s span vs.
    # ~1800s-wide target windows, the observed hit-count is frequently exactly
    # 0 (the minimum possible), and whenever it is, p is trivially 1.0 by
    # construction (every surrogate ties the floor). That is a discreteness
    # artifact of a sparse permutation null, not miscalibration -- it pushes
    # the mean ABOVE 0.5 (conservative), never below. The direction that
    # actually matters -- protecting against false claims of significance --
    # is that p is not systematically small, checked two ways below.
    assert pvals.mean() > 0.35, (
        "mean p=%.3f across %d independent null trials is suspiciously low "
        "for alarms placed independently of the onsets" % (pvals.mean(), n_trials))
    frac_small = float(np.mean(pvals < 0.05))
    assert frac_small <= 0.20, (
        "%.1f pct of independent null trials scored p<0.05 -- a calibrated "
        "null test should do this ~5 pct of the time, not systematically "
        "(observed over %d trials)" % (frac_small * 100.0, n_trials))


# --- wraparound arithmetic: differential test against an independent reimpl - #

def test_surrogate_wraparound_matches_independent_backward_window_reimplementation():
    """Differential test of the circular-shift wraparound handling.

    2026-12: the library's surrogate (sdlib.chance_exact.shift_surrogate_mc,
    which surrogate_chance_test now delegates to) moves every ALARM forward by
    the shift and splits an alarm that crosses the end of the axis into its two
    wrapped pieces.  This reference deliberately does it the OTHER way round --
    it moves the target WINDOW backward (mod span) and tests the part that
    wraps past the end against the start of the axis (the formula the
    pre-2026-12 library used) -- so the two share no code and no formula.
    Both describe the same circular-time semantics; if they ever disagree the
    shipped wraparound handling is wrong.  (Before 2026-12 the roles were
    swapped: the library moved windows and this reference moved alarms.)
    """
    record_start, record_end = 0.0, 1000.0
    span = record_end - record_start
    sph, sop = 0.0, 100.0
    onset = 1000.0  # target window == [900, 1000)
    onsets = [onset]
    # Single alarm placed ONLY inside what becomes the wrapped-around region
    # [0, 50) once [900, 1000) is shifted backward past record_end -- it does
    # NOT overlap the un-wrapped region near the target at all, isolating the
    # wraparound handling specifically (a bug in it cannot hide behind the
    # direct-overlap case also being true).
    alarms = [(10.0, 40.0)]

    def covers(t0, t1):
        return any(a < t1 and b > t0 for a, b in alarms)

    saw_wrap_case = False
    outcomes = set()
    disagreements = []
    for seed in range(80):
        shift = float(np.random.default_rng(seed).uniform(0.0, span, size=1)[0])
        lo, hi = onset - sph - sop, onset - sph
        lo_s = record_start + ((lo - shift - record_start) % span)
        hi_s = lo_s + (hi - lo)
        wraps = hi_s > record_end
        ref_hit = covers(lo_s, hi_s) or (wraps and covers(record_start, hi_s - span))
        if wraps:
            saw_wrap_case = True

        r = surrogate_chance_test(alarms, onsets, [(record_start, record_end)],
                                  sph, sop, n_surrogates=1, seed=seed)
        lib_hit = r["surrogate_mean_sensitivity"] > 0.5
        outcomes.add(lib_hit)
        if lib_hit != ref_hit:
            disagreements.append((seed, shift, lib_hit, ref_hit))

    assert not disagreements, (
        "library vs. independent backward-window reimplementation disagree on "
        "%d shift(s): %r" % (len(disagreements), disagreements[:5]))
    assert saw_wrap_case, (
        "test setup never actually exercised the wraparound case -- "
        "widen the seed range")
    assert outcomes == {True, False}, (
        "the 80 shifts must produce both hits and misses, otherwise agreement "
        "is trivial")


def test_surrogate_is_deterministic_and_wrap_branch_used_in_practice():
    """A realistic (not hand-crafted) config where target windows are wide
    relative to the recording, so many surrogate draws are expected to
    straddle record_end -- exercises the wraparound branch under normal
    (non-adversarial) conditions, and confirms determinism under a fixed
    seed holds even when it does."""
    onsets = [500.0, 50000.0]
    r1 = surrogate_chance_test(_aligned_alarms(onsets, 300.0, 20000.0), onsets,
                               [(0.0, 100000.0)], 300.0, 20000.0,
                               n_surrogates=300, seed=99)
    r2 = surrogate_chance_test(_aligned_alarms(onsets, 300.0, 20000.0), onsets,
                               [(0.0, 100000.0)], 300.0, 20000.0,
                               n_surrogates=300, seed=99)
    assert r1 == r2


# --- periodic_chance_test: same adversarial treatment ----------------------- #

def test_periodic_always_alarming_is_not_significant():
    """duty_cycle=1.0 -> the burst spans the ENTIRE period -> the periodic
    predictor is on 100pct of the time and trivially predicts every target;
    this must not look significant."""
    r = periodic_chance_test(ONSETS, SPH, SOP, time_in_warning=1.0,
                             period_s=3600.0, n_phases=300, seed=6,
                             observed_n_detected=len(ONSETS))
    assert r["sensitivity"] == pytest.approx(1.0)
    assert r["periodic_mean_sensitivity"] == pytest.approx(1.0)
    assert r["p_value"] == pytest.approx(1.0)
    assert r["above_chance"] is False


def test_periodic_zero_duty_gives_zero_sensitivity_no_crash():
    r = periodic_chance_test(ONSETS[:2], SPH, SOP, time_in_warning=0.0,
                             period_s=3600.0, n_phases=100, seed=7,
                             observed_n_detected=0)
    assert r["sensitivity"] == 0.0
    assert r["periodic_mean_sensitivity"] == 0.0
    assert r["p_value"] == pytest.approx(1.0)
    assert r["above_chance"] is False


def test_periodic_zero_targets_no_crash():
    r = periodic_chance_test([], SPH, SOP, time_in_warning=0.1)
    assert r["n_targets"] == 0
    assert np.isnan(r["p_value"])
    assert r["above_chance"] is False


def test_periodic_p_floor_holds_even_when_observed_beats_every_phase():
    r = periodic_chance_test(ONSETS, SPH, SOP, time_in_warning=0.001,
                             period_s=3600.0, n_phases=200, seed=8,
                             observed_n_detected=len(ONSETS))
    assert r["p_value"] >= 1.0 / 201.0
    assert r["p_value"] > 0.0


def test_periodic_p_values_roughly_calibrated_for_independent_detection_counts():
    """observed_n_detected drawn independently of phase alignment each trial
    -- p should not be systematically tiny across many independent trials."""
    many_onsets = [5000.0, 20000.0, 40000.0, 60000.0, 80000.0, 95000.0, 110000.0]
    rng = np.random.default_rng(11)
    n_trials = 50
    pvals = []
    for trial in range(n_trials):
        n_det = int(rng.integers(0, len(many_onsets) + 1))
        r = periodic_chance_test(many_onsets, SPH, SOP, time_in_warning=0.2,
                                 period_s=3600.0, n_phases=200, seed=trial,
                                 observed_n_detected=n_det)
        pvals.append(r["p_value"])
    pvals = np.array(pvals)
    assert np.all(np.isfinite(pvals))
    assert float(np.mean(pvals < 0.05)) <= 0.30


# --- circadian_chance_test: same adversarial treatment ---------------------- #

def test_circadian_always_alarming_is_not_significant():
    """duty_cycle=1.0 -> ALL bins are on -> the circadian benchmark's own
    resampling null (which also samples n_bins-out-of-n_bins bins) is
    identical to the observed schedule on EVERY draw, so
    p_value_vs_random_bins must be (numerically) 1.0, not small."""
    onsets = [1000.0, 40000.0, 90000.0]
    train_tod = [500.0, 30000.0, 60000.0, 10.0]
    r = circadian_chance_test(onsets, anchor_clock_s=0.0, sph_s=SPH, sop_s=SOP,
                              time_in_warning=1.0, train_tod_s=train_tod,
                              n_bins=24, n_surrogates=300, seed=9,
                              observed_n_detected=len(onsets))
    assert r["duty_cycle"] == pytest.approx(1.0)
    assert r["circadian_sensitivity"] == pytest.approx(1.0)
    assert r["p_value_vs_random_bins"] == pytest.approx(1.0)
    assert r["above_random_bins"] is False


def test_circadian_zero_targets_no_crash():
    r = circadian_chance_test([], anchor_clock_s=0.0, sph_s=300.0, sop_s=1800.0,
                              time_in_warning=0.1, train_tod_s=[1.0, 2.0])
    assert r["n_targets"] == 0
    assert np.isnan(r["sensitivity"])
    assert r["above_random_bins"] is False


def test_circadian_p_floor_holds_even_when_observed_beats_every_random_bin_draw():
    onsets = [1000.0, 2000.0, 3000.0]
    r = circadian_chance_test(onsets, anchor_clock_s=0.0, sph_s=SPH, sop_s=SOP,
                              time_in_warning=0.001, train_tod_s=[500.0] * 5,
                              n_bins=24, n_surrogates=200, seed=10,
                              observed_n_detected=3)
    assert r["p_value_vs_random_bins"] >= 1.0 / 201.0
    assert r["p_value_vs_random_bins"] > 0.0


def test_circadian_picks_highest_density_bins():
    """The ON bins must be exactly the highest-training-density hour(s), not
    an arbitrary tie-break."""
    train_tod = [3 * 3600.0 + 100.0] * 20  # all training onsets in hour bin 3
    r = circadian_chance_test([500000.0], anchor_clock_s=0.0, sph_s=0.0, sop_s=0.0,
                              time_in_warning=1.0 / 24.0, train_tod_s=train_tod,
                              n_bins=24, n_surrogates=50, seed=11)
    assert r["on_bins"] == [3]


def test_fit_circadian_density_sums_to_one_and_upweights_populated_bins():
    density = fit_circadian_density([3 * 3600.0] * 10, n_bins=24)
    assert density.sum() == pytest.approx(1.0)
    assert density[3] == density.max()
    assert np.all(density > 0), "add-one smoothing: no bin should be exactly zero"


def test_time_of_day_seconds_wraps_correctly_across_multiple_days():
    out = time_of_day_seconds([0.0, 86400.0, 172800.0 + 3600.0], anchor_clock_s=7200.0)
    np.testing.assert_allclose(out, [7200.0, 7200.0, 10800.0])
