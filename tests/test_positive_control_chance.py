"""Independent (verifier-authored) tests for the hour-label permutation null.

M5 P0.  On a pre-segmented corpus (Kaggle AES 2014: 10-min clips grouped into
source hours, no wall clock, no continuity) the alarm-time surrogate battery is
structurally inapplicable, so ``sdlib.chance.hour_label_permutation_test`` /
``pool_hour_label_permutation`` replace it.  These tests do not trust the
module's docstrings or the developer's self-report: each scenario has an answer
known by exact enumeration or by an analytic identity, and the two load-bearing
claims are attacked rather than inspected --

  * **the unit of exchangeability is the SOURCE HOUR** (labels move only as
    whole hours, never per window: a window-level null would fabricate
    independence and be far too easy to beat), and
  * **the alarm burden is held fixed** (scores/alarms are never recomputed
    under permutation, so an always-alarming detector cannot look significant).

Both probes are shown to BITE: the window-level mutant reaches statistic values
the real null never produces, and the fixed-burden claim is checked against a
mask deliberately inconsistent with the threshold.
"""
import itertools
import math

import numpy as np
import pytest

from sdlib.chance import (
    _tied_ranks,
    hour_label_permutation_test,
    pool_hour_label_permutation,
)
from sdlib.config import load_config


# --------------------------------------------------------------------------
# fixtures / helpers (all fixture-scale; nothing here touches the corpus)
# --------------------------------------------------------------------------

def _hours(spec):
    """Build (scores, y, groups) from [(hour_name, label, [scores...]), ...]."""
    s, y, g = [], [], []
    for name, lab, vals in spec:
        s.extend(vals)
        y.extend([lab] * len(vals))
        g.extend([name] * len(vals))
    return np.asarray(s, float), np.asarray(y, int), np.asarray(g, object)


#: Four hours with UNEQUAL window counts (2/5/3/4).  Unequal counts are what
#: makes the whole-hour probe bite: a window-level relabeling of 7 of the 14
#: windows can land 1 or 3 positive HOURS, which the hour-level null (always
#: exactly 2) can never produce.
UNEQUAL = [
    ("h1", 1, [0.90, 0.92]),
    ("h2", 1, [0.70, 0.74, 0.71, 0.69, 0.73]),
    ("h3", 0, [0.30, 0.10, 0.62]),
    ("h4", 0, [0.11, 0.09, 0.12, 0.10]),
]


def _exact_auc_support(spec, reducer=np.mean):
    """AUC values reachable by relabeling WHOLE hours, by exact enumeration."""
    names = [n for n, _, _ in spec]
    n1 = sum(lab for _, lab, _ in spec)
    stat = np.array([reducer(v) for _, _, v in spec])
    ranks = _tied_ranks(stat)
    offset = n1 * (n1 + 1) / 2.0
    denom = float(n1) * float(len(names) - n1)
    return {round(float((ranks[list(c)].sum() - offset) / denom), 12)
            for c in itertools.combinations(range(len(names)), n1)}


def _window_level_mutant_support(spec, reducer=np.mean):
    """Support of the MUTANT null that permutes labels per WINDOW.

    Each hour takes the majority label of its window-permuted labels.  This is
    the failure mode the design forbids; the test that the real null's support
    sits inside the whole-hour enumeration is only meaningful because this set
    is strictly larger.
    """
    counts = [len(v) for _, _, v in spec]
    n_win = sum(counts)
    n1_win = sum(len(v) for _, lab, v in spec if lab == 1)
    stat = np.array([reducer(v) for _, _, v in spec])
    ranks = _tied_ranks(stat)
    out = set()
    for c in itertools.combinations(range(n_win), n1_win):
        mask = np.zeros(n_win, bool)
        mask[list(c)] = True
        lo, hours = 0, []
        for k in counts:
            hours.append(mask[lo:lo + k].sum() * 2 > k)
            lo += k
        pos = np.asarray(hours)
        a, b = int(pos.sum()), int((~pos).sum())
        if a == 0 or b == 0:
            continue
        out.add(round(float((ranks[pos].sum() - a * (a + 1) / 2.0) / (a * b)), 12))
    return out


def _separable(n_hours=20, n_pre=10, sep=1.0, noise=0.05, seed=0, n_win=6):
    """Planted preictal signal: preictal hours score higher, by construction."""
    rng = np.random.default_rng(seed)
    spec = []
    for i in range(n_hours):
        lab = 1 if i < n_pre else 0
        base = sep if lab else 0.0
        spec.append((f"h{i:02d}", lab,
                     (base + rng.normal(0, noise, n_win)).tolist()))
    return _hours(spec)


# --------------------------------------------------------------------------
# (f) _tied_ranks
# --------------------------------------------------------------------------

def test_tied_ranks_hand_worked_tied_example():
    """[0.1, 0.5, 0.5, 0.9]: the two 0.5s share ranks 2 and 3 -> both 2.5."""
    got = _tied_ranks(np.array([0.1, 0.5, 0.5, 0.9]))
    assert got.tolist() == [1.0, 2.5, 2.5, 4.0]


def test_tied_ranks_hand_worked_unsorted_triple_tie():
    """[3, 1, 1, 1, 2]: the three 1s share ranks 1,2,3 -> 2.0; 2 -> 4; 3 -> 5."""
    got = _tied_ranks(np.array([3.0, 1.0, 1.0, 1.0, 2.0]))
    assert got.tolist() == [5.0, 2.0, 2.0, 2.0, 4.0]


def test_tied_ranks_all_tied_and_rank_sum_identity():
    """All-equal values -> the mean rank; ranks always sum to n(n+1)/2."""
    assert _tied_ranks(np.full(4, 7.0)).tolist() == [2.5] * 4
    rng = np.random.default_rng(3)
    for n in (1, 2, 5, 40):
        v = rng.integers(0, 4, n).astype(float)
        assert _tied_ranks(v).sum() == pytest.approx(n * (n + 1) / 2.0)


def test_tied_ranks_matches_independent_reference():
    """Brute-force average-rank reference, written here, not imported."""
    rng = np.random.default_rng(11)
    v = rng.integers(0, 6, 30).astype(float)
    ref = np.array([np.mean([i + 1 for i, s in enumerate(np.sort(v)) if s == x])
                    for x in v])
    assert _tied_ranks(v) == pytest.approx(ref)


def test_hour_auc_uses_tied_ranks_so_a_tie_is_exactly_chance():
    """Two hours with identical mean scores must give AUC 0.5, not 0 or 1."""
    s, y, g = _hours([("h1", 1, [0.5, 0.5]), ("h2", 0, [0.5, 0.5])])
    r = hour_label_permutation_test(s, y, g, threshold=0.4, n_perm=99, seed=1)
    assert r["auc_mean_hour"] == pytest.approx(0.5)
    assert r["p_auc_mean_hour"] == pytest.approx(1.0)


# --------------------------------------------------------------------------
# (a) permutation preserves SOURCE-HOUR blocks
# --------------------------------------------------------------------------

def test_null_draws_are_exactly_the_whole_hour_relabelings():
    """Every null draw is an AUC reachable by relabeling whole hours -- and,
    with enough draws, ALL of them are reached (so the support is neither
    coarser nor finer than the C(n_hours, n1) enumeration)."""
    s, y, g = _hours(UNEQUAL)
    r = hour_label_permutation_test(s, y, g, threshold=0.5, n_perm=4000, seed=5,
                                    return_null=True)
    exact = _exact_auc_support(UNEQUAL)
    seen = {round(float(v), 12) for v in r["_null_auc_mean_hour"]}
    assert seen <= exact, f"null left the whole-hour support: {seen - exact}"
    assert seen == exact, f"unreached whole-hour relabelings: {exact - seen}"


def test_the_whole_hour_probe_bites_a_window_level_mutant():
    """The support test above is non-vacuous: a per-WINDOW relabeling reaches
    AUC values the real null never produces (hour counts stop being 2/2)."""
    exact = _exact_auc_support(UNEQUAL)
    mutant = _window_level_mutant_support(UNEQUAL)
    assert mutant - exact, ("the window-level mutant is indistinguishable on "
                            "this fixture; the probe would not bite")


def test_null_draw_frequencies_match_the_uniform_hour_subset_enumeration():
    """Each of the C(4,2)=6 whole-hour relabelings must be drawn ~1/6 of the
    time: the permutation is uniform over hour subsets AND preserves counts."""
    s, y, g = _hours(UNEQUAL)
    r = hour_label_permutation_test(s, y, g, threshold=0.5, n_perm=20000,
                                    seed=9, return_null=True)
    stat = np.array([np.mean(v) for _, _, v in UNEQUAL])
    ranks = _tied_ranks(stat)
    want = {}
    for c in itertools.combinations(range(4), 2):
        v = round(float((ranks[list(c)].sum() - 3.0) / 4.0), 12)
        want[v] = want.get(v, 0) + 1
    draws = np.round(np.asarray(r["_null_auc_mean_hour"], float), 12)
    for v, mult in want.items():
        assert (draws == v).mean() == pytest.approx(mult / 6.0, abs=0.02)


OBS_KEYS = ("auc_mean_hour", "auc_max_hour", "alarm_sensitivity", "n_hours",
            "n_preictal_hours", "n_interictal_hours", "n_alarmed_hours",
            "alarmed_window_fraction", "alarmed_hour_fraction")


def test_shuffling_windows_inside_their_hour_changes_nothing_at_all():
    """A window carries no label of its own: reordering windows WITHIN their
    hour leaves every statistic and every p-value bit-identical."""
    s, y, g = _hours(UNEQUAL)
    kw = dict(threshold=0.5, n_perm=500, seed=4)
    a = hour_label_permutation_test(s, y, g, **kw)
    order = np.array([1, 0, 5, 3, 6, 2, 4, 9, 7, 8, 12, 10, 13, 11])
    assert sorted(order.tolist()) == list(range(14))
    b = hour_label_permutation_test(s[order], y[order], g[order], **kw)
    for k in OBS_KEYS + ("p_auc_mean_hour", "p_auc_max_hour",
                         "p_alarm_sensitivity"):
        assert a[k] == pytest.approx(b[k]), k


def test_interleaving_hours_leaves_the_observed_statistics_untouched():
    """Windows of one hour need not be contiguous in the arrays: with the hours
    fully interleaved the observed hour-level statistics are identical (only
    the Monte-Carlo p wobbles, since hour indices -- hence the RNG draw order
    -- change)."""
    s, y, g = _hours(UNEQUAL)
    kw = dict(threshold=0.5, n_perm=20000, seed=4)
    a = hour_label_permutation_test(s, y, g, **kw)
    order = np.array([13, 0, 6, 2, 9, 1, 12, 4, 7, 3, 10, 5, 11, 8])
    b = hour_label_permutation_test(s[order], y[order], g[order], **kw)
    for k in OBS_KEYS:
        assert a[k] == pytest.approx(b[k]), k
    assert a["p_auc_mean_hour"] == pytest.approx(b["p_auc_mean_hour"], abs=0.02)


def test_a_group_that_mixes_labels_is_rejected_not_guessed():
    """A half-preictal hour would break the exchangeability unit; the code must
    refuse rather than pick a label."""
    s, y, g = _hours([("h1", 0, [0.1, 0.2]), ("h2", 0, [0.3, 0.4])])
    y[0] = 1
    with pytest.raises(ValueError, match="single-label"):
        hour_label_permutation_test(s, y, g, threshold=0.5, n_perm=10)


def test_label_counts_preserved_so_the_null_auc_centres_on_one_half():
    """Analytic identity: averaged over all equally likely whole-hour
    relabelings with the SAME number of preictal hours, AUC has mean 0.5."""
    s, y, g = _separable(n_hours=12, n_pre=5, seed=2)
    r = hour_label_permutation_test(s, y, g, threshold=0.5, n_perm=4000, seed=6)
    assert r["null_auc_mean_hour_mean"] == pytest.approx(0.5, abs=0.02)
    assert r["null_auc_max_hour_mean"] == pytest.approx(0.5, abs=0.02)


# --------------------------------------------------------------------------
# (b) the alarm burden is held FIXED across permutations
# --------------------------------------------------------------------------

def _relabel_hours(g, lab_by_index):
    names = list(dict.fromkeys(g.tolist()))
    return np.array([lab_by_index[names.index(x)] for x in g.tolist()], dtype=int)


def test_alarm_burden_is_invariant_to_any_relabelling_of_y():
    """Mutation probe: invert the hour labels, then permute them.  The alarm
    side is computed from scores alone, so every burden figure must be
    identical -- if labels ever fed back into the alarms it would move."""
    s, y, g = _separable(n_hours=14, n_pre=6, seed=8)
    base = hour_label_permutation_test(s, y, g, threshold=0.5, n_perm=200, seed=1)
    assert 0 < base["n_alarmed_hours"] < base["n_hours"]
    inverted = 1 - y
    shuffled = _relabel_hours(
        g, np.random.default_rng(77).permutation([1] * 6 + [0] * 8).tolist())
    for mutated in (inverted, shuffled):
        m = hour_label_permutation_test(s, mutated, g, threshold=0.5,
                                        n_perm=200, seed=1)
        assert m["n_alarmed_hours"] == base["n_alarmed_hours"]
        assert m["alarmed_hour_fraction"] == base["alarmed_hour_fraction"]
        assert m["alarmed_window_fraction"] == base["alarmed_window_fraction"]


def test_null_alarm_sensitivity_is_the_hypergeometric_of_a_fixed_burden():
    """With the alarmed-hour set FIXED at size K, a permuted labeling picks n1
    hours at random, so the null sensitivity has mean K/n_hours exactly and a
    support of {k/n1}.  A null that re-derived alarms from the permuted labels
    could match neither."""
    s, y, g = _separable(n_hours=16, n_pre=6, sep=0.6, seed=12)
    r = hour_label_permutation_test(s, y, g, threshold=0.5, n_perm=6000,
                                    seed=13, return_null=True)
    K, n, n1 = r["n_alarmed_hours"], r["n_hours"], r["n_preictal_hours"]
    assert 0 < K < n, "fixture must have a non-degenerate alarm burden"
    null = np.asarray(r["_null_alarm_sensitivity"], float)
    assert null.mean() == pytest.approx(K / n, abs=0.02)
    counts = np.round(null * n1, 9)
    assert np.all(counts == np.round(counts)), "alarmed-hour counts not integral"
    assert counts.min() >= max(0, n1 - (n - K))
    assert counts.max() <= min(n1, K)


def test_an_always_alarming_detector_is_not_significant():
    """The failure mode the fixed burden exists to catch: alarms on in every
    hour give sensitivity 1.0, but so does every relabeling -> p == 1.0."""
    s, y, g = _separable(n_hours=12, n_pre=5, seed=14)
    r = hour_label_permutation_test(s, y, g, threshold=-1e9, n_perm=500, seed=2)
    assert r["alarm_sensitivity"] == pytest.approx(1.0)
    assert r["null_alarm_sensitivity_mean"] == pytest.approx(1.0)
    assert r["p_alarm_sensitivity"] == pytest.approx(1.0)
    assert r["above_chance_alarm"] is False


def test_precomputed_alarm_mask_is_used_verbatim_not_rederived():
    """A mask deliberately inconsistent with the threshold must win: this is
    how the runner passes deployment (scores_to_events) semantics."""
    s, y, g = _separable(n_hours=10, n_pre=4, seed=15)
    r = hour_label_permutation_test(s, y, g, threshold=0.5, n_perm=100, seed=3,
                                    alarmed=np.zeros(s.size, bool))
    assert r["n_alarmed_hours"] == 0
    assert r["alarmed_window_fraction"] == pytest.approx(0.0)
    assert r["alarm_sensitivity"] == pytest.approx(0.0)
    assert r["p_alarm_sensitivity"] == pytest.approx(1.0)


def test_threshold_or_alarm_mask_is_required():
    s, y, g = _hours([("h1", 1, [0.9]), ("h2", 0, [0.1])])
    with pytest.raises(ValueError, match="threshold"):
        hour_label_permutation_test(s, y, g, n_perm=10)
    with pytest.raises(ValueError, match="threshold"):
        hour_label_permutation_test(s, y, g, threshold=float("nan"), n_perm=10)


# --------------------------------------------------------------------------
# (c) determinism and per-subject stream independence
# --------------------------------------------------------------------------

def test_identical_seed_gives_identical_results():
    s, y, g = _separable(n_hours=14, n_pre=6, sep=0.4, seed=20)
    kw = dict(threshold=0.5, n_perm=400, return_null=True)
    a = hour_label_permutation_test(s, y, g, seed=42, **kw)
    b = hour_label_permutation_test(s, y, g, seed=42, **kw)
    for k in ("_null_auc_mean_hour", "_null_auc_max_hour",
              "_null_alarm_sensitivity"):
        assert np.array_equal(a[k], b[k]), k
    assert a["p_auc_mean_hour"] == b["p_auc_mean_hour"]


def test_different_seed_gives_a_different_null_draw():
    s, y, g = _separable(n_hours=14, n_pre=6, sep=0.4, seed=20)
    kw = dict(threshold=0.5, n_perm=400, return_null=True)
    a = hour_label_permutation_test(s, y, g, seed=42, **kw)
    b = hour_label_permutation_test(s, y, g, seed=43, **kw)
    assert not np.array_equal(a["_null_auc_mean_hour"], b["_null_auc_mean_hour"])


def test_per_subject_seed_streams_are_independent():
    """The config comment promises subject i gets the stream [seed, i].  Those
    streams must differ AND be uncorrelated -- a shared or merely offset stream
    would correlate the pooled null draws and understate their variance."""
    s, y, g = _separable(n_hours=18, n_pre=8, sep=0.3, seed=21)
    kw = dict(threshold=0.5, n_perm=2000, return_null=True)
    draws = [np.asarray(hour_label_permutation_test(
        s, y, g, seed=[42, i], **kw)["_null_auc_mean_hour"], float)
        for i in range(5)]
    for i, j in itertools.combinations(range(5), 2):
        assert not np.array_equal(draws[i], draws[j]), (i, j)
        rho = float(np.corrcoef(draws[i], draws[j])[0, 1])
        assert abs(rho) < 0.1, f"streams [42,{i}] vs [42,{j}]: r={rho:.3f}"
    other = hour_label_permutation_test(s, y, g, seed=[7, 0], **kw)
    assert not np.array_equal(draws[0], other["_null_auc_mean_hour"])


# --------------------------------------------------------------------------
# (d) planted signal -> small p; label-shuffled null -> non-small p
# --------------------------------------------------------------------------

def test_planted_preictal_signal_yields_the_smallest_attainable_p():
    s, y, g = _separable(n_hours=20, n_pre=10, sep=1.0, noise=0.05, seed=30)
    r = hour_label_permutation_test(s, y, g, threshold=0.5, n_perm=999, seed=31)
    assert r["status"] == "ok"
    assert r["auc_mean_hour"] == pytest.approx(1.0)
    assert r["p_auc_mean_hour"] == pytest.approx(1.0 / 1000.0)
    assert r["above_chance"] is True
    assert r["alarm_sensitivity"] == pytest.approx(1.0)
    assert r["p_alarm_sensitivity"] < 0.05
    assert r["above_chance_alarm"] is True


def test_label_shuffled_fixture_is_not_significant():
    """Same scores, hour labels shuffled: the planted contrast is destroyed and
    the test must stop calling it signal."""
    s, y, g = _separable(n_hours=20, n_pre=10, sep=1.0, noise=0.05, seed=30)
    lab = np.random.default_rng(32).permutation([1] * 10 + [0] * 10).tolist()
    y_shuf = _relabel_hours(g, lab)
    r = hour_label_permutation_test(s, y_shuf, g, threshold=0.5, n_perm=999,
                                    seed=33)
    assert r["p_auc_mean_hour"] > 0.05
    assert r["above_chance"] is False


def test_the_null_is_calibrated_under_repeated_label_shuffles():
    """Type-I control: over many label shuffles of a SIGNAL-FREE fixture the
    p-values must look uniform -- mean near 0.5 and few false positives."""
    rng = np.random.default_rng(40)
    n_hours, n_pre, n_perm, n_rep = 14, 6, 199, 200
    s, _, g = _separable(n_hours=n_hours, n_pre=n_pre, sep=0.0, noise=1.0,
                         seed=41)
    thr = float(np.median(s))
    ps = []
    for k in range(n_rep):
        lab = rng.permutation([1] * n_pre + [0] * (n_hours - n_pre)).tolist()
        ps.append(hour_label_permutation_test(
            s, _relabel_hours(g, lab), g, threshold=thr, n_perm=n_perm,
            seed=[900, k])["p_auc_mean_hour"])
    ps = np.asarray(ps)
    assert ps.mean() == pytest.approx(0.5, abs=0.08), f"mean p={ps.mean():.3f}"
    assert (ps <= 0.05).mean() <= 0.12, (
        f"type-I rate {(ps <= 0.05).mean():.3f} at alpha=0.05")


# --------------------------------------------------------------------------
# (e) degenerate inputs
# --------------------------------------------------------------------------

@pytest.mark.parametrize("lab", [1, 0])
def test_single_class_hours_report_a_degenerate_status_never_a_p_value(lab):
    """Pinned behaviour: status string + NaN statistics + above_chance False."""
    s, y, g = _hours([("h1", lab, [0.4]), ("h2", lab, [0.6])])
    r = hour_label_permutation_test(s, y, g, threshold=0.5, n_perm=100, seed=1)
    assert r["status"] == "degenerate_single_class_hours"
    assert math.isnan(r["auc_mean_hour"]) and math.isnan(r["p_auc_mean_hour"])
    assert math.isnan(r["auc_max_hour"]) and math.isnan(r["p_auc_max_hour"])
    assert math.isnan(r["alarm_sensitivity"])
    assert math.isnan(r["p_alarm_sensitivity"])
    assert r["above_chance"] is False
    assert r["above_chance_auc_max"] is False
    assert r["above_chance_alarm"] is False
    assert r["n_hours"] == 2
    assert r["n_preictal_hours"] == (2 if lab else 0)


def test_all_nonfinite_scores_report_no_scorable_hours():
    s, y, g = _hours([("h1", 1, [np.nan]), ("h2", 0, [np.inf])])
    r = hour_label_permutation_test(s, y, g, threshold=0.5, n_perm=10, seed=1)
    assert r["status"] == "no_scorable_hours"
    assert r["n_hours"] == 0
    assert r["n_hours_dropped_nonfinite"] == 2
    assert math.isnan(r["auc_mean_hour"])


def test_a_partly_nonfinite_hour_is_summarised_from_its_finite_windows():
    s, y, g = _hours([("h1", 1, [np.nan, 0.9]), ("h2", 0, [0.1, 0.2]),
                      ("h3", 0, [np.nan, np.nan])])
    r = hour_label_permutation_test(s, y, g, threshold=0.5, n_perm=99, seed=1)
    assert r["status"] == "ok"
    assert r["n_hours"] == 2
    assert r["n_hours_dropped_nonfinite"] == 1
    assert r["auc_mean_hour"] == pytest.approx(1.0)


def test_misaligned_inputs_are_rejected():
    s, y, g = _hours([("h1", 1, [0.9]), ("h2", 0, [0.1])])
    with pytest.raises(ValueError, match="aligned"):
        hour_label_permutation_test(s, y[:1], g, threshold=0.5, n_perm=10)


# --------------------------------------------------------------------------
# pooling: subject-balanced, never pools windows across subjects
# --------------------------------------------------------------------------

def _subject(seed_idx, n_hours=12, n_pre=5, sep=0.8, data_seed=50, n_perm=300):
    s, y, g = _separable(n_hours=n_hours, n_pre=n_pre, sep=sep, seed=data_seed)
    return hour_label_permutation_test(s, y, g, threshold=0.5, n_perm=n_perm,
                                       seed=[42, seed_idx], return_null=True)


def test_pooling_is_the_unweighted_mean_over_subjects():
    a = _subject(0)
    b = _subject(1, n_hours=30, n_pre=12, data_seed=51)
    p = pool_hour_label_permutation([("A", a), ("B", b)])
    assert p["n_subjects_pooled"] == 2
    assert p["auc_mean_hour"] == pytest.approx(
        np.mean([a["auc_mean_hour"], b["auc_mean_hour"]]))
    want = (np.asarray(a["_null_auc_mean_hour"]) +
            np.asarray(b["_null_auc_mean_hour"])) / 2.0
    assert p["null_auc_mean_hour_mean"] == pytest.approx(float(want.mean()))
    assert p["p_auc_mean_hour"] == pytest.approx(
        float((1.0 + np.sum(want >= p["auc_mean_hour"] - 1e-9))
              / (1.0 + a["n_perm"])))


def test_the_bigger_subject_does_not_dominate_the_pool():
    """Subject-BALANCED pooling.  A is small (12 hours, 72 windows) and
    perfectly separated (AUC 1.0); B is big (30 hours, 180 windows) and flat
    (every hour mean tied -> AUC exactly 0.5).  The unweighted mean is 0.75;
    an hour- or window-weighted mean would be 12*1.0+30*0.5)/42 = 0.714 or
    lower, so this fixture separates the pooling rules."""
    a = _subject(0)
    flat = [(f"g{i:02d}", 1 if i < 12 else 0, [0.3] * 6) for i in range(30)]
    sb, yb, gb = _hours(flat)
    b = hour_label_permutation_test(sb, yb, gb, threshold=0.5, n_perm=300,
                                    seed=[42, 1], return_null=True)
    assert a["auc_mean_hour"] == pytest.approx(1.0)
    assert b["auc_mean_hour"] == pytest.approx(0.5)
    assert b["n_hours"] == 30 and a["n_hours"] == 12
    p = pool_hour_label_permutation([("A", a), ("B", b)])
    assert p["auc_mean_hour"] == pytest.approx(0.75), (
        "pooled statistic is not the unweighted mean over subjects (an "
        "hour-weighted pool would give %.3f)" % ((12 * 1.0 + 30 * 0.5) / 42))
    assert p["n_subjects_total"] == 2
    assert p["subjects_pooled"] == ["A", "B"]


def test_a_subjects_own_null_is_unaffected_by_the_other_subjects():
    """Hour-label exchangeability holds only WITHIN a subject: pooling must not
    move a label across the subject boundary."""
    a = _subject(0)
    solo = pool_hour_label_permutation([("A", a)])
    both = pool_hour_label_permutation([("A", a), ("B", _subject(1))])
    assert solo["auc_mean_hour"] == pytest.approx(a["auc_mean_hour"])
    assert solo["null_auc_mean_hour_mean"] == pytest.approx(
        float(np.mean(a["_null_auc_mean_hour"])))
    assert solo["p_auc_mean_hour"] == pytest.approx(a["p_auc_mean_hour"])
    assert both["n_subjects_pooled"] == 2


def test_degenerate_subjects_are_excluded_with_a_reason_not_nan_propagated():
    s, y, g = _hours([("h1", 1, [0.4]), ("h2", 1, [0.6])])
    bad = hour_label_permutation_test(s, y, g, threshold=0.5, n_perm=300, seed=1)
    p = pool_hour_label_permutation([("A", _subject(0)), ("C", bad)])
    assert p["status"] == "ok"
    assert p["n_subjects_pooled"] == 1
    assert p["excluded"] == {"C": "degenerate_single_class_hours"}
    assert not math.isnan(p["p_auc_mean_hour"])


def test_pooling_with_no_scorable_subject_is_a_status_not_a_crash():
    s, y, g = _hours([("h1", 1, [0.4]), ("h2", 1, [0.6])])
    bad = hour_label_permutation_test(s, y, g, threshold=0.5, n_perm=10, seed=1)
    p = pool_hour_label_permutation([("C", bad)])
    assert p["status"] == "no_scorable_subjects"
    assert math.isnan(p["p_auc_mean_hour"])


def test_pooling_rejects_mismatched_n_perm_and_missing_null_draws():
    a = _subject(0)
    b = _subject(1, n_perm=301)
    with pytest.raises(ValueError, match="n_perm differs"):
        pool_hour_label_permutation([("A", a), ("B", b)])
    stripped = {k: v for k, v in _subject(1).items()
                if not k.startswith("_null_")}
    with pytest.raises(ValueError, match="return_null"):
        pool_hour_label_permutation([("A", a), ("B", stripped)])


# --------------------------------------------------------------------------
# config defaults
# --------------------------------------------------------------------------

def test_positive_control_chance_defaults():
    ch = load_config()["positive_control"]["chance"]
    assert ch["n_perm"] == 10000
    assert ch["seed"] == 42


# --------------------------------------------------------------------------
# the hour statistic itself: MEAN and MAX of the hour's windows, unweighted
# --------------------------------------------------------------------------

def test_hour_score_is_the_mean_not_a_window_count_weighted_sum():
    """AES hours hold 6 clips, but a cache may drop windows, so hours can
    differ in length.  The hour score must be the MEAN of its windows: a SUM
    would rank a long quiet hour above a short loud one.  Here the two
    preictal hours are short and high, the interictal hours long and low, so
    mean-AUC is 1.0 while a window-weighted sum would give 0.0."""
    s, y, g = _hours([("h1", 1, [0.20, 1.40]), ("h2", 1, [0.20, 1.20]),
                      ("h3", 0, [0.90] + [0.45] * 8 + [0.50]),
                      ("h4", 0, [0.85] + [0.35] * 9)])
    # hour MEANS   0.80 0.70 0.50 0.40 -> preictal on top  -> AUC 1.0
    # hour SUMS    1.60 1.40 5.00 4.00 -> preictal at the bottom -> AUC 0.0
    # FIRST window 0.20 0.20 0.90 0.85 -> preictal at the bottom -> AUC 0.0
    r = hour_label_permutation_test(s, y, g, threshold=1.0, n_perm=999, seed=1)
    assert r["auc_mean_hour"] == pytest.approx(1.0), (
        "hour score is not the unweighted mean of its windows (a sum or a "
        "first-window score would give 0.0 on this fixture)")
    assert r["p_auc_mean_hour"] == pytest.approx(1.0 / 6.0, abs=0.03)
    assert r["n_hours"] == 4 and r["n_windows"] == 24
    assert r["n_alarmed_hours"] == 2


def test_auc_max_hour_uses_the_hour_max_and_can_disagree_with_the_mean():
    """Hand-worked: h1=(0.10,0.90) h2=(0.10,0.80) preictal, h3=(0.60,0.62)
    h4=(0.55,0.58) interictal.  Hour MEANS rank both preictal hours LAST
    (AUC 0.0); hour MAXES rank both FIRST (AUC 1.0).  The two statistics must
    therefore come out 0.0 and 1.0 -- if either reducer were wrong they would
    agree."""
    s, y, g = _hours([("h1", 1, [0.10, 0.90]), ("h2", 1, [0.10, 0.80]),
                      ("h3", 0, [0.60, 0.62]), ("h4", 0, [0.55, 0.58])])
    r = hour_label_permutation_test(s, y, g, threshold=0.75, n_perm=999, seed=1)
    assert r["auc_mean_hour"] == pytest.approx(0.0)
    assert r["auc_max_hour"] == pytest.approx(1.0)
    assert r["p_auc_mean_hour"] == pytest.approx(1.0)
    assert r["p_auc_max_hour"] == pytest.approx(1.0 / 6.0, abs=0.03)
    assert r["n_alarmed_hours"] == 2
    assert r["alarm_sensitivity"] == pytest.approx(1.0)
