"""Above-chance testing for seizure prediction.

A predictor that raises alarms often enough will "predict" many seizures by luck.
Reporting sensitivity without comparing against a random predictor at the *same*
alarm burden is the single most common way published prediction results fail to
replicate — it is the core of the Kuhlmann et al. 2018 (*Nat. Rev. Neurol.*)
critique.  A credible result reports at least one of the two tests here.

**Random predictor** (Winterhalder/Schelter/Snyder).  If alarms are placed
independently of seizure times and every target is hit by chance with the same
probability ``p``, the number of ``n`` independent targets hit is Binomial(n, p):

    P(X >= k)  =  sum_{i>=k} C(n, i) p^i (1-p)^(n-i)

``p`` is the probability that a target's OCCURRENCE WINDOW
``[onset-SPH-SOP, onset-SPH)`` meets an alarm -- alarms dilated by the SOP, on
scored time (``sdlib.chance_exact.window_hit_probability``).  It is NOT the
time-in-warning: a 6 s alarm every 10 min is in warning 1 % of the time and
hits every 30-min window.  Until 2026-12 this module documented and its caller
passed time-in-warning here, which understates chance, severely so for a
fragmented alarm train; ``analytic_chance_test`` now names the argument
``hit_probability``.  One
Binomial is only valid for targets that share one ``p``: folds with different
alarm burdens must keep their own distributions and be pooled by convolution
(``sdlib.chance_exact.pooled_shift_test``), never merged into one Binomial.

**Alarm-time surrogates** (Andrzejak/Kreuz).  Rather than assuming independence,
randomly shift the alarm sequence in time (circularly, preserving alarm count and
duration structure) and re-score.  The p-value is the fraction of surrogates that
match or beat the observed sensitivity.  This keeps the alarm *structure* and only
destroys its temporal relationship to the seizures.  The shift must stay on
SCORED time: alarms can only exist where scores exist, so rotating them through
recording gaps and excluded zones dilutes the null and makes an always-on
predictor look significant.  ``surrogate_chance_test`` therefore takes the
scored intervals, not a record span.  It is a Monte-Carlo estimate; the exact
distribution of the same null is ``sdlib.chance_exact.shift_hit_pmf`` and is
what should be reported.

Both are one-sided: they ask whether the predictor beats chance, never the reverse.
Neither corrects for a circadian benchmark — beating chance but not beating a clock
is not a result.  ``periodic_chance_test`` and ``circadian_chance_test`` are that
comparison: seizures cluster by time of day, so a predictor that alarms with the
right *period* or the right *hour-of-day* preference can out-score independent
random chance while containing no seizure physiology at all.

**Periodic benchmark.**  Alarms fire in one contiguous burst every ``period_s``,
with the ON-duration set so the duty cycle matches the real predictor's own
``time_in_warning`` exactly (same total alarm burden).  The burst's phase is
swept uniformly at random over ``n_phases`` draws — a pure period carries no
wall-clock information of its own, so there is no principled phase to fix.
When several candidate periods are tried, the comparison that counts is against
the STRONGEST clock (the largest p over the periods); reporting the smallest p
is picking the weakest opponent.  ``sdlib.chance_exact.periodic_clock_pmf``
gives the same distribution exactly, without phase sampling.

**Circadian benchmark.**  Alarms fire during whichever hours-of-day are most
associated with seizure onset in the *training* folds (an empirical time-of-day
density, add-one smoothed), again duty-cycle-matched to the real burden.  Unlike
the periodic test the phase here is NOT random: it is the real wall clock, via
``anchor_clock_s`` (seconds-since-midnight of the coordinate origin — see
``time_of_day_seconds``).  The train/holdout split is the caller's
responsibility: never pass a held-out SUBJECT's onsets into ``train_tod_s`` —
not the held-out record's, and not those of the same person under another
record name (chb21 is the chb01 child).

Everything above assumes a CONTINUOUS recording with a wall clock.  For a
pre-segmented corpus that ships neither (Kaggle AES 2014, the P0 positive
control: 10-min clips grouped into source hours, no timestamps, no continuity,
no time-of-day) those instruments are structurally inapplicable; the
corpus-appropriate null is ``hour_label_permutation_test`` /
``pool_hour_label_permutation`` at the bottom of this module.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import chance_exact as _cx

Interval = Tuple[float, float]


def binomial_sf(k: int, n: int, p: float) -> float:
    """``P(X >= k)`` for ``X ~ Binomial(n, p)``, computed exactly in log space.

    Examples
    --------
    >>> round(binomial_sf(0, 10, 0.3), 6)
    1.0
    >>> round(binomial_sf(10, 10, 0.5), 6)
    0.000977
    >>> round(binomial_sf(5, 10, 0.5), 4)
    0.623
    """
    if n <= 0:
        return float("nan")
    k = max(0, int(k))
    if k > n:
        return 0.0
    p = min(max(float(p), 0.0), 1.0)
    if p <= 0.0:
        return 1.0 if k == 0 else 0.0
    if p >= 1.0:
        return 1.0

    total = 0.0
    for i in range(k, n + 1):
        log_term = (math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
                    + i * math.log(p) + (n - i) * math.log1p(-p))
        total += math.exp(log_term)
    return float(min(1.0, max(0.0, total)))


def analytic_chance_test(n_targets: int, n_detected: int,
                         hit_probability: float) -> Dict[str, float]:
    """Compare observed prediction sensitivity against a random predictor.

    Parameters
    ----------
    n_targets : number of target (lead) seizures — the true statistical *n*
    n_detected : how many were predicted
    hit_probability : the probability that ONE target is hit by chance, i.e.
        that its SOP-long occurrence window meets an alarm
        (``sdlib.chance_exact.window_hit_probability``: alarms dilated by the
        SOP on scored time).  **Not the time-in-warning** — the argument was
        called ``time_in_warning`` until 2026-12, and passing alarm occupancy
        here understates chance for any fragmented alarm train.

    Valid only when all ``n_targets`` share this one probability (one fold, or
    a truly homogeneous cohort).  Never pool folds with different alarm burdens
    into one call: convolve their own distributions instead
    (``sdlib.chance_exact.pooled_shift_test``).

    Returns a dict with the chance sensitivity, the observed sensitivity, the
    one-sided p-value, and the 95 % binomial confidence interval on the observed
    sensitivity (Wilson score — behaves sanely at 0 and 1, unlike the normal
    approximation, which matters when n is ~50).

    Examples
    --------
    >>> r = analytic_chance_test(52, 40, 0.30)
    >>> r["sensitivity"], round(r["p_value"], 8)
    (0.7692307692307693, 0.0)
    >>> r = analytic_chance_test(52, 16, 0.30)   # ~chance (expected 15.6 of 52)
    >>> round(r["p_value"], 3)
    0.504
    """
    n = int(n_targets)
    k = int(n_detected)
    p = float(hit_probability)
    sens = (k / n) if n > 0 else float("nan")

    out = {
        "n_targets": n,
        "n_detected": k,
        "sensitivity": float(sens),
        "chance_sensitivity": float(p),
        "p_value": binomial_sf(k, n, p) if n > 0 else float("nan"),
    }
    out["above_chance"] = bool(np.isfinite(out["p_value"]) and out["p_value"] < 0.05)

    # Wilson score interval (95%).
    if n > 0:
        z = 1.959963984540054
        denom = 1.0 + z * z / n
        centre = (sens + z * z / (2 * n)) / denom
        half = (z / denom) * math.sqrt(sens * (1 - sens) / n + z * z / (4 * n * n))
        # Clamp into [0, sens] / [sens, 1]: the Wilson bounds bracket the estimate
        # analytically, but at k=0 or k=n floating point leaves a ~1e-17 residual
        # on the wrong side of it.
        out["ci_low"] = float(min(max(0.0, centre - half), sens))
        out["ci_high"] = float(max(min(1.0, centre + half), sens))
        out["ci_excludes_chance"] = bool(out["ci_low"] > p)
    else:
        out["ci_low"] = out["ci_high"] = float("nan")
        out["ci_excludes_chance"] = False
    return out


def surrogate_chance_test(alarms: Sequence[Interval],
                          target_onsets: Sequence[float],
                          scored_intervals: Sequence[Interval],
                          sph_s: float, sop_s: float,
                          n_surrogates: int = 1000,
                          seed: int = 42) -> Dict[str, float]:
    """Alarm-time surrogate test: circularly shift alarms ON SCORED TIME,
    re-score, compare.

    A target seizure counts as predicted when an alarm falls inside its
    ``[onset-SPH-SOP, onset-SPH)`` window — the same rule used for the real
    result.  ``scored_intervals`` are the recording-time intervals that carry
    scores; gaps between them are removed (``sdlib.chance_exact.ScoredAxis``)
    and each surrogate shifts every alarm by the same random offset modulo the
    total SCORED time.  That preserves the number and duration of alarms (and
    hence the alarm burden) while destroying any real timing relationship.

    **Breaking change (2026-12).**  This function used to take
    ``record_start, record_end`` and rotate over the whole span.  Alarms cannot
    occur where there are no scores, so on a record with gaps or excluded
    zones that null was diluted and an always-on predictor came out
    significant.  A record that really is scored end to end is
    ``scored_intervals=[(record_start, record_end)]``; passing the old two
    floats raises ``TypeError`` rather than silently binding to other
    arguments.

    The p-value is ``(1 + #{surrogates >= observed}) / (1 + n_surrogates)``, the
    standard add-one estimator that cannot return exactly zero.  It is a
    Monte-Carlo estimate of ``p_value_exact``, the exact tail of the same null
    (``sdlib.chance_exact.shift_null_test``); report the exact one.
    """
    _iv = np.asarray(scored_intervals, dtype=np.float64)
    if _iv.size and (_iv.ndim != 2 or _iv.shape[1] != 2):
        raise TypeError(
            "surrogate_chance_test: scored_intervals must be a sequence of "
            "(start, end) intervals. The (record_start, record_end) signature "
            "was removed: it rotated alarms through unscored time. For a record "
            "scored end to end pass [(record_start, record_end)].")
    axis = _cx.ScoredAxis(scored_intervals)
    onsets = [float(t) for t in target_onsets]
    n = len(onsets)
    if n == 0 or axis.length <= 0:
        return {"n_targets": n, "sensitivity": float("nan"),
                "p_value": float("nan"), "above_chance": False,
                "surrogate_mean_sensitivity": float("nan")}

    ax_alarms = _cx.merge_intervals(axis.map_intervals(_cx.as_intervals(alarms)))
    ax_windows = axis.map_intervals(_cx.occurrence_windows(onsets, sph_s, sop_s))
    mc = _cx.shift_surrogate_mc(ax_alarms, ax_windows, axis.length,
                                n_surrogates=int(n_surrogates), seed=seed,
                                return_null=True)
    null = np.asarray(mc["_null_counts"], dtype=float)
    observed = int(mc["n_detected"])
    exact = _cx.shift_null_test(ax_alarms, ax_windows, axis.length)

    p = float(mc["p_value"])
    return {
        "n_targets": n,
        "n_detected": observed,
        "sensitivity": float(observed / n),
        "surrogate_mean_sensitivity": float(null.mean() / n) if null.size else float("nan"),
        "surrogate_p95_sensitivity": (float(np.percentile(null, 95) / n)
                                      if null.size else float("nan")),
        "p_value": p,
        "p_value_exact": float(exact["p_value"]),
        "above_chance": bool(p < 0.05),
        "n_surrogates": int(n_surrogates),
        "scored_seconds": float(axis.length),
    }


def _recurring_covers(lo: float, hi: float, period_s: float,
                      windows: Sequence[Interval]) -> bool:
    """True if ``[lo, hi)`` overlaps any of ``windows`` once tiled with period
    ``period_s`` over all of time (both directions).

    Each entry of ``windows`` is a ``(start, end)`` pair understood as ONE
    occurrence, in the same coordinate system as ``lo``/``hi``; every integer
    shift by ``period_s`` is also considered an occurrence.  This is the shared
    primitive behind both benchmark predictors below: the periodic one passes a
    single window per call (a burst), the circadian one passes one window per
    "on" hour-of-day bin.
    """
    for (ws, we) in windows:
        dur = we - ws
        if dur <= 0:
            continue
        m_lo = math.floor((lo - dur - ws) / period_s)
        m_hi = math.ceil((hi - ws) / period_s)
        for m in range(int(m_lo), int(m_hi) + 1):
            s = ws + m * period_s
            e = s + dur
            if s < hi and e > lo:
                return True
    return False


def periodic_chance_test(target_onsets: Sequence[float],
                         sph_s: float, sop_s: float,
                         time_in_warning: float,
                         period_s: float = 4 * 3600.0,
                         n_phases: int = 1000,
                         seed: int = 42,
                         observed_n_detected: Optional[int] = None) -> Dict[str, float]:
    """Fixed-period benchmark: one alarm burst every ``period_s``.

    The burst's ON-duration is set so its duty cycle equals ``time_in_warning``
    (the SAME total alarm burden as the real predictor being checked), and it is
    scored by the identical target-hit rule as :func:`surrogate_chance_test`:
    ``onset - sph_s - sop_s <= alarm < onset - sph_s``.  ``n_phases`` random
    phases are drawn (add-one p-value against ``observed_n_detected`` if given)
    because a pure period, unlike the circadian test, carries no wall-clock
    information to fix the phase with.

    Examples
    --------
    >>> onsets = [5000.0, 20000.0, 40000.0, 60000.0, 80000.0]
    >>> r = periodic_chance_test(onsets, 300.0, 1800.0, time_in_warning=0.10,
    ...                          period_s=3600.0, n_phases=200,
    ...                          observed_n_detected=5)
    >>> r["n_targets"], 0.0 <= r["p_value"] <= 1.0
    (5, True)
    """
    onsets = [float(t) for t in target_onsets]
    n = len(onsets)
    p = min(max(float(time_in_warning), 0.0), 1.0)
    out: Dict[str, float] = {
        "n_targets": n, "period_s": float(period_s), "duty_cycle": p,
        "n_phases": int(n_phases),
    }
    if n == 0 or period_s <= 0:
        out.update({"sensitivity": float("nan"), "p_value": float("nan"),
                    "above_chance": False,
                    "periodic_mean_sensitivity": float("nan"),
                    "periodic_p95_sensitivity": float("nan")})
        return out
    on_dur = p * period_s

    def score(phase: float) -> int:
        windows = [(phase, phase + on_dur)]
        return sum(1 for onset in onsets
                  if _recurring_covers(onset - sph_s - sop_s, onset - sph_s,
                                       period_s, windows))

    rng = np.random.default_rng(seed)
    phases = rng.uniform(0.0, period_s, size=int(n_phases))
    null = np.array([score(float(ph)) for ph in phases], dtype=float)

    out["periodic_mean_sensitivity"] = float(null.mean() / n)
    out["periodic_p95_sensitivity"] = float(np.percentile(null, 95) / n)
    if observed_n_detected is not None:
        obs = int(observed_n_detected)
        pval = float((1.0 + np.sum(null >= obs)) / (1.0 + len(null)))
        out["n_detected"] = obs
        out["sensitivity"] = float(obs / n)
        out["p_value"] = pval
        out["above_chance"] = bool(pval < 0.05)
    return out


def time_of_day_seconds(abs_times: Sequence[float],
                        anchor_clock_s: float) -> np.ndarray:
    """Map coordinate-system absolute times to true seconds-since-midnight.

    ``abs_times`` must be in the same coordinate system :func:`sdlib.prediction.
    build_file_timeline` produces: relative to one arbitrary anchor file (whose
    own timeline value is exactly 0.0), with day rollovers folded in as whole
    multiples of 86400 s.  Because whole days cancel out under ``mod 86400``,
    adding back that anchor file's own wall-clock seconds-since-midnight
    (``anchor_clock_s``) recovers the TRUE time of day — comparable across
    patients even though every patient's zero point is a different, arbitrary
    file.  The caller computes ``anchor_clock_s`` from the raw summary records
    (this module stays pure-numpy and never reads the dataset itself).

    Examples
    --------
    >>> time_of_day_seconds([0.0, 3600.0], anchor_clock_s=82800.0)
    array([82800.,     0.])
    """
    t = np.asarray(abs_times, dtype=np.float64)
    return np.mod(t + float(anchor_clock_s), 86400.0)


def fit_circadian_density(train_tod_s: Sequence[float],
                          n_bins: int = 24) -> np.ndarray:
    """Empirical time-of-day probability mass over ``n_bins`` bins spanning 24 h.

    Fit from TRAINING seizure onsets' time-of-day only (add-one Laplace
    smoothing, so an hour with zero training onsets is merely unlikely, not
    impossible).  Returns an ``(n_bins,)`` array summing to 1.
    """
    n_bins = int(n_bins)
    edges = np.linspace(0.0, 86400.0, n_bins + 1)
    tod = np.mod(np.asarray(list(train_tod_s), dtype=np.float64), 86400.0)
    counts, _ = np.histogram(tod, bins=edges)
    counts = counts.astype(np.float64) + 1.0
    return counts / counts.sum()


def circadian_chance_test(target_onsets: Sequence[float],
                          anchor_clock_s: float,
                          sph_s: float, sop_s: float,
                          time_in_warning: float,
                          train_tod_s: Sequence[float],
                          n_bins: int = 24,
                          n_surrogates: int = 1000,
                          seed: int = 42,
                          observed_n_detected: Optional[int] = None) -> Dict[str, float]:
    """Circadian benchmark: alarms fire during the hours-of-day most associated
    with seizure onset in the TRAINING folds, at the real predictor's own alarm
    burden (``time_in_warning``, matched exactly: whole bins plus one partial
    burst, never rounded up to a minimum of one bin).

    **Leakage boundary.**  ``train_tod_s`` must be onset times-of-day from
    OTHER SUBJECTS only — never the held-out patient's own onsets, and never
    those of another record of the same subject (chb01 / chb21).  This
    function does not and cannot enforce that (it has no notion of "held-out");
    the caller (``tools/analyze_prediction_chance.py``:
    ``circadian_training_pools``) is responsible for it.

    **What "same burden" does not mean.**  The benchmark matches OCCUPANCY.
    Its chance of meeting a SOP-long window is ``duty + SOP / 24 h`` for one
    contiguous block, which can be far below the window-hit probability of a
    fragmented alarm train with the same occupancy.  Exceeding this benchmark
    is therefore not by itself evidence of skill; read it next to the exact
    shift null in ``sdlib.chance_exact``.

    Reports two comparisons: the circadian benchmark's own sensitivity against
    ``observed_n_detected`` (the real model, if given) directly, AND a
    resampling p-value (``p_value_vs_random_bins``) against alarm schedules
    that spend the SAME duty cycle on randomly chosen (rather than
    highest-density) hours-of-day — i.e. whether the specific circadian shape
    fit from training data matters, not just having an hourly schedule at all.
    """
    onsets = [float(t) for t in target_onsets]
    n = len(onsets)
    n_bins = int(n_bins)
    if n == 0:
        return {"n_targets": 0, "n_bins": n_bins, "sensitivity": float("nan"),
                "p_value_vs_random_bins": float("nan"), "above_random_bins": False}

    bin_width = 86400.0 / n_bins
    density = fit_circadian_density(train_tod_s, n_bins)
    duty = min(max(float(time_in_warning), 0.0), 1.0)
    # EXACT burden matching.  The schedule is ON for duty * 24 h per day: the
    # densest bins in full, then a centred burst in the next-densest bin for
    # the remainder.  (Until 2026-12 this was max(round(duty * n_bins), 1)
    # whole bins: a floor of one bin forced >= 1/n_bins duty -- 4.2 % at 24
    # bins -- on predictors that alarm far less, and rounding mis-stated the
    # burden of the rest.)  duty == 0 is an empty schedule that hits nothing.
    on_bins_exact = duty * n_bins
    n_full = min(int(math.floor(on_bins_exact + 1e-9)), n_bins)
    frac = on_bins_exact - n_full
    if frac < 1e-9 or n_full >= n_bins:
        frac = 0.0
    # Stable sort: ties in the smoothed density (common with few training
    # onsets) resolve to the EARLIEST bin, deterministically.
    order = np.argsort(-density, kind="stable")
    on_bins = sorted(int(b) for b in order[:n_full])
    partial_bin = int(order[n_full]) if frac > 0.0 else None

    def score(full_bins: Sequence[int], part_bin: Optional[int]) -> int:
        windows = [(b * bin_width - anchor_clock_s,
                   (b + 1) * bin_width - anchor_clock_s) for b in full_bins]
        if part_bin is not None:
            centre = (part_bin + 0.5) * bin_width - anchor_clock_s
            half = 0.5 * frac * bin_width
            windows.append((centre - half, centre + half))
        return sum(1 for onset in onsets
                  if _recurring_covers(onset - sph_s - sop_s, onset - sph_s,
                                       86400.0, windows))

    observed_circadian = score(on_bins, partial_bin)

    rng = np.random.default_rng(seed)
    all_bins = np.arange(n_bins)
    n_draw = n_full + (1 if partial_bin is not None else 0)

    def random_schedule() -> int:
        # Same shape as the fitted schedule (n_full whole bins + one partial
        # burst) on randomly chosen hours instead of the densest ones.
        draw = [int(b) for b in rng.choice(all_bins, size=n_draw, replace=False)]
        if partial_bin is not None:
            return score(sorted(draw[:-1]), draw[-1])
        return score(sorted(draw), None)

    null = np.array([random_schedule() for _ in range(int(n_surrogates))], dtype=float)
    p_vs_random = float((1.0 + np.sum(null >= observed_circadian)) / (1.0 + len(null)))

    out: Dict[str, float] = {
        "n_targets": n,
        "n_bins": n_bins,
        "duty_cycle": float(duty),
        "on_seconds_per_day": float(duty * 86400.0),
        "on_bins": on_bins,
        "partial_bin": partial_bin,
        "partial_bin_fraction": float(frac),
        "n_detected_circadian": int(observed_circadian),
        "circadian_sensitivity": float(observed_circadian / n),
        "random_bin_mean_sensitivity": float(null.mean() / n),
        "p_value_vs_random_bins": p_vs_random,
        "above_random_bins": bool(p_vs_random < 0.05),
        "n_surrogates": int(n_surrogates),
    }
    if observed_n_detected is not None:
        obs = int(observed_n_detected)
        out["n_detected"] = obs
        out["sensitivity"] = float(obs / n)
        out["exceeds_circadian"] = bool(obs > observed_circadian)
    return out


# ===========================================================================
# Hour-label permutation null — pre-segmented corpora (P0 positive control)
# ===========================================================================
#
# The surrogate test rotates alarms around a recording span; the periodic and
# circadian benchmarks need real elapsed time / time-of-day.  A pre-segmented
# corpus (Kaggle AES 2014: 10-min clips grouped into source hours, no wall
# clock, no continuity between hours) offers none of that, so those
# instruments collapse there.  The corpus-appropriate null permutes the
# preictal/interictal labels across SOURCE HOURS within each subject, with
# the alarm burden held fixed.

#: Observed-vs-null comparisons are float sums of the SAME rank/indicator
#: arrays accumulated in different orders; tolerate the ~1e-16 reassociation
#: error so exact ties count as ties (the add-one estimator needs `>=`).
_PERM_TOL = 1e-9


def _tied_ranks(values: np.ndarray) -> np.ndarray:
    """1-based ranks with ties sharing their average rank (Mann-Whitney ranks).

    Examples
    --------
    >>> _tied_ranks(np.array([0.1, 0.5, 0.5, 0.9]))
    array([1. , 2.5, 2.5, 4. ])
    """
    values = np.asarray(values, dtype=np.float64)
    uniq, counts = np.unique(values, return_counts=True)
    first = np.concatenate(([0.0], np.cumsum(counts)[:-1].astype(np.float64))) + 1.0
    avg = first + (counts - 1) / 2.0
    return avg[np.searchsorted(uniq, values)]


def _hour_summaries(scores: np.ndarray, y: np.ndarray, groups: np.ndarray,
                    alarmed: np.ndarray):
    """Reduce per-window arrays to per-SOURCE-HOUR summaries.

    Returns ``(hour_labels, hour_means, hour_maxes, hour_alarmed, n_dropped)``
    in first-appearance group order.  Windows with non-finite scores are
    ignored inside an hour; an hour with NO finite-score window is dropped
    entirely and counted in ``n_dropped`` (recorded, never NaN-propagated).
    A group mixing both labels is a data error — the positive-control
    converter guarantees single-label groups (its self-test asserts it) — so
    this raises ``ValueError`` rather than guessing a label.
    """
    finite = np.isfinite(scores)
    labels: List[int] = []
    means: List[float] = []
    maxes: List[float] = []
    alarms: List[bool] = []
    n_dropped = 0
    for g in dict.fromkeys(groups.tolist()):
        m = groups == g
        uy = np.unique(y[m])
        if uy.size != 1:
            raise ValueError(f"group {g!r} mixes labels {uy.tolist()}; the "
                             "hour-label permutation unit must be single-label")
        if int(uy[0]) not in (0, 1):
            raise ValueError(f"group {g!r} has label {uy[0]!r}; expected 0/1 "
                             "(interictal/preictal)")
        mf = m & finite
        if not mf.any():
            n_dropped += 1
            continue
        labels.append(int(uy[0]))
        means.append(float(scores[mf].mean()))
        maxes.append(float(scores[mf].max()))
        alarms.append(bool(alarmed[mf].any()))
    return (np.asarray(labels, dtype=np.int64),
            np.asarray(means, dtype=np.float64),
            np.asarray(maxes, dtype=np.float64),
            np.asarray(alarms, dtype=bool),
            n_dropped)


#: Statistic keys reported (NaN under a degenerate status, never omitted).
_HOUR_PERM_STAT_KEYS = (
    "auc_mean_hour", "p_auc_mean_hour", "null_auc_mean_hour_mean",
    "auc_max_hour", "p_auc_max_hour", "null_auc_max_hour_mean",
    "alarm_sensitivity", "p_alarm_sensitivity", "null_alarm_sensitivity_mean",
)


def hour_label_permutation_test(scores, y, groups, threshold=None,
                                n_perm: int = 10000, seed=42,
                                alarmed=None,
                                return_null: bool = False) -> Dict[str, float]:
    """Hour-label permutation null for ONE subject of a pre-segmented corpus.

    **Unit of exchangeability: the SOURCE HOUR** (= the cache's ``groups``
    value).  Windows within one hour are contiguous EEG and strongly
    correlated, so they must move together; permuting window labels would
    fabricate independence and make the null far too easy to beat.

    **The null.**  Within this subject, permute the hour-level
    preictal(1)/interictal(0) labels uniformly at random across the subject's
    hours, preserving the label counts; every window inherits its hour's
    permuted label.  Scores and alarms are NEVER recomputed under permutation
    — the alarm burden is fixed by construction; only the labels move.

    **Statistics** (both reported, each with a one-sided add-one p-value
    ``p = (1 + #{perm >= observed}) / (1 + n_perm)``):

    1. ``auc_mean_hour`` — hour score = MEAN of the hour's window scores,
       Mann-Whitney AUC over hour labels (primary).  ``auc_max_hour`` — the
       same with the hour's MAX window score (secondary: sensitive to a
       single transient window).
    2. ``alarm_sensitivity`` — fraction of preictal hours containing at least
       one alarm.  ``alarmed`` (per-window bool) is derived ONCE from the
       observed scores at the operating ``threshold`` (default: raw crossing
       ``scores >= threshold``; callers wanting deployment semantics pass a
       mask precomputed via ``sdlib.postprocess.scores_to_events``, as
       ``tools/analyze_positive_control_chance.py`` does) and held fixed
       under permutation.

    **Hand-worked example.**  Four hours of two windows each; window scores
    h1=(0.9, 0.9), h2=(0.8, 0.8) preictal; h3=(0.2, 0.7), h4=(0.1, 0.1)
    interictal.  Hour means (0.9, 0.8, 0.45, 0.1) rank both preictal hours on
    top, so the observed mean-hour AUC is 1.0; of the C(4,2)=6 equally likely
    relabelings only the true one ({h1, h2}) reaches AUC 1.0, so the exact
    null probability is 1/6 ≈ 0.167.  At threshold 0.6, hours h1, h2, h3
    contain an alarmed window (the 0.7 in h3): observed
    ``alarm_sensitivity`` = 2/2 = 1.0, and any 2-subset of {h1, h2, h3} ties
    it, so the exact null probability is C(3,2)/6 = 1/2.  The Monte-Carlo
    estimates converge on those:

    >>> scores = np.array([0.9, 0.9, 0.8, 0.8, 0.2, 0.7, 0.1, 0.1])
    >>> y      = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    >>> groups = np.array(["h1", "h1", "h2", "h2", "h3", "h3", "h4", "h4"])
    >>> r = hour_label_permutation_test(scores, y, groups, threshold=0.6,
    ...                                 n_perm=5999, seed=2)
    >>> r["status"], r["n_hours"], r["n_preictal_hours"], r["n_alarmed_hours"]
    ('ok', 4, 2, 3)
    >>> r["auc_mean_hour"], r["auc_max_hour"], r["alarm_sensitivity"]
    (1.0, 1.0, 1.0)
    >>> round(r["p_auc_mean_hour"], 2), round(r["p_alarm_sensitivity"], 2)
    (0.17, 0.5)

    A subject whose hours are all one class cannot be permuted against
    anything; it reports a degenerate status (for the pooling layer to record
    and exclude — never NaN propagation):

    >>> r = hour_label_permutation_test(np.array([0.4, 0.6]), np.array([1, 1]),
    ...                                 np.array(["h1", "h2"]), threshold=0.5)
    >>> r["status"]
    'degenerate_single_class_hours'

    ``seed`` may be an int or a sequence of ints (``np.random.default_rng``
    accepts both); the pooling layer requires per-subject INDEPENDENT streams,
    e.g. ``seed=[base_seed, subject_index]``.  With ``return_null=True`` the
    raw null draws are attached under ``_null_*`` keys (NumPy arrays — for
    ``pool_hour_label_permutation``, not for JSON).
    """
    scores = np.asarray(scores, dtype=np.float64)
    y = np.asarray(y)
    groups = np.asarray(groups)
    n_perm = int(n_perm)
    if alarmed is None:
        if threshold is None or not np.isfinite(float(threshold)):
            raise ValueError("hour_label_permutation_test: need a finite "
                             "threshold or a precomputed `alarmed` mask")
        alarmed = scores >= float(threshold)
    alarmed = np.asarray(alarmed, dtype=bool)
    if not (scores.shape == y.shape == groups.shape == alarmed.shape
            and scores.ndim == 1):
        raise ValueError("scores/y/groups/alarmed must be aligned 1-D arrays")

    labels, means, maxes, h_alarm, n_dropped = _hour_summaries(
        scores, y, groups, alarmed)
    n_hours = int(labels.size)
    n1 = int((labels == 1).sum())
    n0 = n_hours - n1
    finite = np.isfinite(scores)

    out: Dict[str, float] = {
        "n_hours": n_hours,
        "n_preictal_hours": n1,
        "n_interictal_hours": n0,
        "n_hours_dropped_nonfinite": int(n_dropped),
        "n_windows": int(scores.size),
        "n_perm": n_perm,
        "threshold": float(threshold) if threshold is not None else float("nan"),
        "alarmed_window_fraction": (float(alarmed[finite].mean())
                                    if finite.any() else float("nan")),
        "n_alarmed_hours": int(h_alarm.sum()),
        "alarmed_hour_fraction": (float(h_alarm.mean())
                                  if n_hours else float("nan")),
    }
    if n_hours == 0 or n1 == 0 or n0 == 0:
        out["status"] = ("no_scorable_hours" if n_hours == 0
                         else "degenerate_single_class_hours")
        out.update({k: float("nan") for k in _HOUR_PERM_STAT_KEYS})
        out["above_chance"] = False
        out["above_chance_auc_max"] = False
        out["above_chance_alarm"] = False
        return out

    # One (n_perm, n1) matrix of uniformly random hour subsets = the hours the
    # permuted labeling calls preictal.  argsort of iid uniforms is a uniform
    # random permutation; keeping the first n1 columns preserves label counts.
    rng = np.random.default_rng(seed)
    subsets = np.argsort(rng.random((n_perm, n_hours)), axis=1)[:, :n1]

    pos = labels == 1
    offset = n1 * (n1 + 1) / 2.0
    denom = float(n1) * float(n0)
    ranks_mean = _tied_ranks(means)
    ranks_max = _tied_ranks(maxes)
    obs_auc_mean = float((ranks_mean[pos].sum() - offset) / denom)
    obs_auc_max = float((ranks_max[pos].sum() - offset) / denom)
    null_auc_mean = (ranks_mean[subsets].sum(axis=1) - offset) / denom
    null_auc_max = (ranks_max[subsets].sum(axis=1) - offset) / denom

    a = h_alarm.astype(np.float64)
    obs_sens = float(a[pos].mean())
    null_sens = a[subsets].mean(axis=1)

    def _p(null: np.ndarray, obs: float) -> float:
        return float((1.0 + np.sum(null >= obs - _PERM_TOL)) / (1.0 + n_perm))

    out.update({
        "status": "ok",
        "auc_mean_hour": obs_auc_mean,
        "p_auc_mean_hour": _p(null_auc_mean, obs_auc_mean),
        "null_auc_mean_hour_mean": float(null_auc_mean.mean()),
        "auc_max_hour": obs_auc_max,
        "p_auc_max_hour": _p(null_auc_max, obs_auc_max),
        "null_auc_max_hour_mean": float(null_auc_max.mean()),
        "alarm_sensitivity": obs_sens,
        "p_alarm_sensitivity": _p(null_sens, obs_sens),
        "null_alarm_sensitivity_mean": float(null_sens.mean()),
    })
    out["above_chance"] = bool(out["p_auc_mean_hour"] < 0.05)
    out["above_chance_auc_max"] = bool(out["p_auc_max_hour"] < 0.05)
    out["above_chance_alarm"] = bool(out["p_alarm_sensitivity"] < 0.05)
    if return_null:
        out["_null_auc_mean_hour"] = null_auc_mean
        out["_null_auc_max_hour"] = null_auc_max
        out["_null_alarm_sensitivity"] = null_sens
    return out


def pool_hour_label_permutation(subject_results) -> Dict[str, float]:
    """Subject-balanced pooling of per-subject hour-label permutation tests.

    ``subject_results``: sequence of ``(subject_id, result)`` pairs where each
    ``result`` came from ``hour_label_permutation_test(..., return_null=True)``.

    **POOLING RULE (explicit).**  Every included subject contributes with
    EQUAL weight: the pooled observed statistic is the unweighted mean of the
    per-subject observed statistics, and the j-th pooled null draw is the
    unweighted mean of the subjects' j-th null draws; the pooled p-value is
    the add-one estimator on that pooled null.  Windows and hours are NEVER
    pooled across subjects — hour-label exchangeability holds only WITHIN a
    subject (subjects differ in species, electrode count, hour counts and
    score calibration), and silently pooling windows would let the largest
    subject dominate.

    Requirements: identical ``n_perm`` across included subjects (validated;
    ``ValueError`` otherwise) and INDEPENDENT per-subject seeds (NOT
    validatable here — caller responsibility, exactly like the circadian
    test's train/holdout boundary; the runner uses
    ``seed=[base_seed, subject_index]``).  A shared seed would correlate the
    pooled null draws and understate their variance.

    Subjects whose status is not ``"ok"`` (e.g. all hours one class) are
    EXCLUDED from pooling and recorded under ``"excluded"`` with their status
    string as the reason — never propagated as NaN.

    Examples
    --------
    >>> sc = np.array([0.9, 0.9, 0.8, 0.8, 0.2, 0.7, 0.1, 0.1])
    >>> yy = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    >>> gg = np.array(["h1", "h1", "h2", "h2", "h3", "h3", "h4", "h4"])
    >>> a = hour_label_permutation_test(sc, yy, gg, threshold=0.6,
    ...                                 n_perm=5999, seed=[0, 0], return_null=True)
    >>> b = hour_label_permutation_test(sc, yy, gg, threshold=0.6,
    ...                                 n_perm=5999, seed=[0, 1], return_null=True)
    >>> bad = hour_label_permutation_test(np.array([0.4, 0.6]), np.array([0, 0]),
    ...                                   np.array(["h1", "h2"]), threshold=0.5)
    >>> pooled = pool_hour_label_permutation([("A", a), ("B", b), ("C", bad)])
    >>> pooled["n_subjects_pooled"], pooled["excluded"]
    (2, {'C': 'degenerate_single_class_hours'})
    >>> pooled["auc_mean_hour"]                     # mean of two AUCs of 1.0
    1.0
    >>> 0.0 < pooled["p_auc_mean_hour"] < 0.17      # (1/6)^2 < pooled p < 1/6
    True
    """
    included = [(str(s), r) for s, r in subject_results
                if isinstance(r, dict) and r.get("status") == "ok"]
    excluded = {str(s): str(r.get("status") if isinstance(r, dict) else "invalid")
                for s, r in subject_results
                if not (isinstance(r, dict) and r.get("status") == "ok")}
    out: Dict[str, float] = {
        "n_subjects_pooled": len(included),
        "n_subjects_total": len(list(subject_results)),
        "subjects_pooled": [s for s, _ in included],
        "excluded": excluded,
        "pooling_rule": "unweighted mean over subjects of observed and of "
                        "each null draw (subject-balanced; windows/hours "
                        "never pooled across subjects)",
    }
    if not included:
        out["status"] = "no_scorable_subjects"
        out.update({k: float("nan") for k in _HOUR_PERM_STAT_KEYS})
        return out

    null_keys = ("_null_auc_mean_hour", "_null_auc_max_hour",
                 "_null_alarm_sensitivity")
    for s, r in included:
        if any(k not in r for k in null_keys):
            raise ValueError(f"subject {s!r}: pool_hour_label_permutation needs "
                             "results from return_null=True")
    n_perms = {int(r["n_perm"]) for _, r in included}
    if len(n_perms) != 1:
        raise ValueError(f"n_perm differs across subjects ({sorted(n_perms)}); "
                         "pooled null draws must align 1:1")
    n_perm = n_perms.pop()
    out["n_perm"] = n_perm

    def _p(null: np.ndarray, obs: float) -> float:
        return float((1.0 + np.sum(null >= obs - _PERM_TOL)) / (1.0 + n_perm))

    for obs_key, null_key, p_key, null_mean_key in (
        ("auc_mean_hour", "_null_auc_mean_hour",
         "p_auc_mean_hour", "null_auc_mean_hour_mean"),
        ("auc_max_hour", "_null_auc_max_hour",
         "p_auc_max_hour", "null_auc_max_hour_mean"),
        ("alarm_sensitivity", "_null_alarm_sensitivity",
         "p_alarm_sensitivity", "null_alarm_sensitivity_mean"),
    ):
        obs = float(np.mean([r[obs_key] for _, r in included]))
        null = np.mean(np.stack([np.asarray(r[null_key], dtype=np.float64)
                                 for _, r in included], axis=0), axis=0)
        out[obs_key] = obs
        out[p_key] = _p(null, obs)
        out[null_mean_key] = float(null.mean())

    out["status"] = "ok"
    out["above_chance"] = bool(out["p_auc_mean_hour"] < 0.05)
    out["above_chance_auc_max"] = bool(out["p_auc_max_hour"] < 0.05)
    out["above_chance_alarm"] = bool(out["p_alarm_sensitivity"] < 0.05)
    return out
