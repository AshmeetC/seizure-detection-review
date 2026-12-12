"""Tests of the frozen evaluation core (sdlib/evalcore.py).

Three kinds of test, all on synthetic data (fast, no dataset needed):

* equivalence: every re-implemented primitive is checked against the legacy
  primitives the audits verified (``sdlib.postprocess`` / ``sdlib.evaluate``);
* the audits' witnesses that concern evaluation, ported as permanent tests of
  the NEW core (Model A F01/F04/F05, Model B F01/F05/F07/F08, Model C's 64
  selector fixtures, its pulse, non-monotone false-alarm and timing fixtures);
* one property test per objective of the core.

``EVALCORE_UNDER_TEST=<path>`` loads the module from another file (used by
``tools/mutate_evalcore.py`` to run this suite against mutants).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import sys

import numpy as np
import pytest

from sdlib.evaluate import match_events, select_threshold_event, szcore_counts, warning_seconds
from sdlib.postprocess import k_of_n_gate, merge_events, moving_average, scores_to_events


def _load_core():
    path = os.environ.get("EVALCORE_UNDER_TEST")
    if not path:
        from sdlib import evalcore
        return evalcore
    spec = importlib.util.spec_from_file_location("evalcore_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["evalcore_under_test"] = mod
    spec.loader.exec_module(mod)
    return mod


ec = _load_core()

PP = {"smoothing_window": 3, "k_of_n": [3, 5], "min_event_seconds": 6.0, "merge_gap_seconds": 4.0}
PLAIN = {"smoothing_window": 1, "k_of_n": None, "min_event_seconds": 0.0, "merge_gap_seconds": 0.0}
NO_ALIAS = {}


# =============================================================================
# fixtures
# =============================================================================

def times(n, t0=0.0, step=2.0, width=4.0):
    s = t0 + np.arange(n) * step
    return np.column_stack([s, s + width])


def fold(case, recs):
    """recs: list of (scores, labels[, t0]) -> one FoldScores with one group per rec."""
    sc, y, wt, g = [], [], [], []
    for i, r in enumerate(recs):
        s, lab = np.asarray(r[0], float), np.asarray(r[1], int)
        t0 = r[2] if len(r) > 2 else 0.0
        sc.append(s)
        y.append(lab)
        wt.append(times(len(s), t0))
        g.append(np.full(len(s), f"{case}_{i:02d}.edf"))
    return ec.FoldScores(case, np.concatenate(sc), np.concatenate(y), np.vstack(wt), np.concatenate(g))


def synth_subject(case, seed, n_rec=3, n_win=900, skill=0.5, blobs=2, sz_len=15, noise=False, blob_amp=0.35):
    rng = np.random.default_rng(seed)
    recs = []
    for r in range(n_rec):
        lab = np.zeros(n_win, int)
        sc = rng.beta(1.5, 8.0, n_win)
        if r < n_rec - 1:
            margin = min(60, (n_win - sz_len) // 4)
            a = int(rng.integers(margin, n_win - margin - sz_len))
            lab[a:a + sz_len] = 1
            if not noise:
                sc[a:a + sz_len] = np.clip(sc[a:a + sz_len] + rng.uniform(0.1, skill + 0.3, sz_len), 0, 1)
        for _ in range(blobs):
            b = int(rng.integers(0, n_win - 8))
            if lab[b:b + 8].any():
                continue
            if not noise:
                sc[b:b + 8] = np.clip(sc[b:b + 8] + rng.uniform(0.05, blob_amp), 0, 1)
        if noise:
            sc = rng.random(n_win)
        recs.append((sc, lab))
    return fold(case, recs)


def cohort(n=6, seed=0, **kw):
    """Subjects of varied difficulty: false-alarm blobs of growing amplitude and number."""
    out = []
    for i in range(n):
        args = {"blob_amp": 0.25 + 0.15 * (i % 3), "blobs": 1 + (i % 4), **kw}
        out.append(synth_subject(f"s{i:02d}", seed * 100 + i, **args))
    return out


def block_of(folds, pp=None, sz=None, aliases=NO_ALIAS):
    d = ec.prepare(folds, postprocess=pp, szcore=sz, subject_aliases=aliases)
    return d, d.block(d.recs_of_subjects(d.subjects))


def legacy_counts(scores, labels, wt, t, pp=PP, szp=None):
    k, n = pp["k_of_n"] or (1, 1)
    pred = scores_to_events(scores, wt, t, pp["smoothing_window"], k, n,
                            pp["min_event_seconds"], pp["merge_gap_seconds"])
    true = merge_events(np.asarray(labels) == 1, wt)
    nd, nfa, lat = match_events(pred, true)
    s = szcore_counts(pred, true, {"szcore": szp or {}})
    return {"n_true": len(true), "ov_det": nd, "ov_fa": nfa, "ov_pred": len(pred),
            "sz_det": s["szcore_n_detected_events"], "sz_units": s["szcore_n_pred_events"],
            "sz_fa": s["szcore_n_false_alarms"], "lat": sorted(lat), "warn": warning_seconds(pred)}


def core_counts(c):
    return {"n_true": c.n_true, "ov_det": c.ov_det, "ov_fa": c.ov_fa, "ov_pred": c.ov_pred,
            "sz_det": c.sz_det, "sz_units": c.sz_units, "sz_fa": c.sz_fa,
            "lat": sorted(c.lat_legacy.tolist()), "warn": c.warn_s}


# =============================================================================
# Equivalence with the audited legacy primitives
# =============================================================================

def test_moving_average_is_bit_identical_to_legacy_on_ordinary_scores():
    rng = np.random.default_rng(1)
    for _ in range(300):
        x = rng.random(int(rng.integers(0, 3000))) * rng.choice([1.0, 1e-3, 1e3, -1.0])
        w = int(rng.integers(1, 8))
        assert np.array_equal(ec._moving_average(x, w), moving_average(x, w))


def test_moving_average_is_never_far_from_the_exact_windowed_mean():
    """Stated tolerance (N18): |result - windowed mean| <= 1e-9 * max(1, |mean|), whatever the scores."""
    rng = np.random.default_rng(2)
    for _ in range(300):
        n = int(rng.integers(1, 2000))
        x = rng.random(n)
        for _ in range(int(rng.integers(0, 4))):
            x[rng.integers(0, n)] = float(rng.choice([1e8, 1e12, 1e16, -1e16, 1e300]))
        w = int(rng.integers(1, 8))
        left, right = w // 2, w - 1 - w // 2
        ref = np.array([x[max(0, i - left):min(n, i + right + 1)].sum() / (min(n, i + right + 1) - max(0, i - left))
                        for i in range(n)])
        got = ec._moving_average(x, w)
        assert np.all(np.abs(got - ref) <= 1e-9 * np.maximum(1.0, np.abs(ref))), w


def test_gate_activation_is_exactly_the_k_of_n_gate():
    rng = np.random.default_rng(2)
    for _ in range(200):
        sm = np.round(rng.random(int(rng.integers(1, 40))) * 6) / 6
        n = int(rng.integers(1, 7))
        k = int(rng.integers(1, n + 1))
        act = ec._activation(sm, k, n)
        for t in np.unique(np.r_[sm, 0.5]):
            assert np.array_equal(act >= t, k_of_n_gate(sm >= t, k, n))


@pytest.mark.parametrize("seed", range(4))
def test_event_counts_match_legacy_primitives(seed):
    rng = np.random.default_rng(100 + seed)
    for trial in range(150):
        n = int(rng.integers(1, 90))
        step, width = float(rng.choice([1.0, 2.0])), float(rng.choice([2.0, 4.0, 6.0]))
        t0 = float(rng.choice([0.0, 4096.0]))
        wt = times(n, t0, step, width)
        y = (rng.random(n) < rng.choice([0.05, 0.3])).astype(int)
        sc = np.round(rng.random(n) * 8) / 8 if trial % 2 else rng.random(n)
        kn = sorted(int(v) for v in rng.integers(1, 6, 2))
        pp = {"smoothing_window": int(rng.integers(1, 5)), "k_of_n": kn if rng.random() < .8 else None,
              "min_event_seconds": float(rng.choice([0, 6, 20])),
              "merge_gap_seconds": float(rng.choice([0, 4, 10]))}
        szp = {"preictal_tolerance_sec": float(rng.choice([0, 30])),
               "postictal_tolerance_sec": float(rng.choice([0, 60])),
               "merge_gap_sec": float(rng.choice([0, 10, 90])), "split_max_sec": float(rng.choice([0, 7, 300]))}
        f = ec.FoldScores("c", sc, y, wt, np.array(["g"] * n))
        _, blk = block_of([f], pp, szp)
        for t in rng.choice(np.r_[sc, 1.5], 4):
            got = core_counts(blk.score(float(t)))
            exp = legacy_counts(sc, y, wt, float(t), pp, szp)
            assert got["warn"] == pytest.approx(exp.pop("warn"))
            got.pop("warn")
            assert got == exp, (trial, t, pp, szp)


def test_multi_recording_counts_match_legacy_and_duration_is_the_span():
    from sdlib.evaluate import _event_counts_at_threshold
    rng = np.random.default_rng(5)
    for _ in range(40):
        f = synth_subject("c", int(rng.integers(1e6)), n_rec=4, n_win=120)
        wt = f.window_times.copy()
        for i, g in enumerate(sorted(set(f.groups))):
            wt[f.groups == g] += 100.0 * i                     # recordings not starting at 0
        f = ec.FoldScores("c", f.scores, f.y, wt, f.groups)
        _, blk = block_of([f])
        for t in (0.2, 0.4, 0.6):
            nt, nd, nfa, hours = _event_counts_at_threshold(f.y, f.scores, f.window_times, f.groups, t,
                                                            3, 3, 5, 6.0, 4.0)
            c = blk.score(t)
            assert (c.n_true, c.ov_det, c.ov_fa) == (nt, nd, nfa)
        span = sum(float(f.window_times[f.groups == g, 1].max() - f.window_times[f.groups == g, 0].min())
                   for g in set(f.groups))
        assert blk.seconds == pytest.approx(span)        # scored span, not legacy max(end)
        assert blk.seconds < hours * 3600.0             # the legacy max(end) duration is larger


def test_detection_levels_are_exact():
    rng = np.random.default_rng(6)
    for _ in range(25):
        f = synth_subject("c", int(rng.integers(1e6)), n_rec=3, n_win=80, sz_len=6)
        _, blk = block_of([f])
        sm_vals = np.unique(np.concatenate([ec._moving_average(r.raw, 3) for r in blk.recs]))
        for metric, attr in (("any_overlap", "ov_detected"), ("szcore", "sz_detected")):
            lv = blk.levels(metric)
            det = np.array([getattr(blk.score(v), attr) for v in sm_vals])     # brute force
            for j in range(blk.n_true):
                ok = sm_vals[det[:, j]]
                assert lv[j] == (ok.max() if ok.size else -np.inf)


# =============================================================================
# Objective 1 - disjoint select / report
# =============================================================================

def test_evaluate_refuses_a_shared_subject():
    folds = cohort(4)
    rule = {"kind": "budget", "fa_per_24h": 24}
    with pytest.raises(ec.SelectionLeakError):
        ec.evaluate(folds, select=["s00", "s01"], report=["s01"], rule=rule)
    r = ec.evaluate(folds, select=["s00", "s02"], report=["s01"], rule=rule)
    assert r["report"]["subjects"] == ["s01"]


def test_evaluate_refuses_a_shared_recording():
    f = synth_subject("s00", 1, n_rec=4)
    recs = sorted({("s00", g) for g in f.groups})
    rule = {"kind": "sensitivity", "target": 1.0}
    with pytest.raises(ec.SelectionLeakError):
        ec.evaluate([f], select=recs[:3], report=recs[2:], unit="recording", rule=rule)
    ec.evaluate([f], select=recs[:2], report=recs[2:], unit="recording", rule=rule)


def test_alias_makes_chb01_and_chb21_one_subject_for_selection():
    folds = [synth_subject(c, i) for i, c in enumerate(("chb01", "chb02", "chb21"))]
    rule = {"kind": "budget", "fa_per_24h": 24}
    with pytest.raises(ec.SelectionLeakError):
        ec.evaluate(folds, select=["chb21", "chb02"], report=["chb01"], rule=rule)
    with pytest.raises(ec.SelectionLeakError):
        ec.evaluate(folds, select=["chb01"], report=["chb21"], rule=rule)
    # control: with aliasing explicitly disabled the same call is allowed
    ec.evaluate(folds, select=["chb21", "chb02"], report=["chb01"], rule=rule, subject_aliases=NO_ALIAS)


def test_selected_threshold_carries_its_provenance():
    folds = cohort(3)
    st = ec.select_threshold(folds, select=["s00", "s01"], rule={"kind": "budget", "fa_per_24h": 5})
    with pytest.raises(ec.SelectionLeakError):
        ec.evaluate(folds, select=None, report=["s01"], rule={"kind": "fixed", "threshold": st})
    r = ec.evaluate(folds, select=None, report=["s02"], rule={"kind": "fixed", "threshold": st})
    assert r["threshold"] == pytest.approx(st.value)


def _thresholds(rep, subject):
    return {b: v["threshold"] for b, v in rep["per_subject"][subject]["budgets"].items()}


@pytest.mark.parametrize("perturbation", ["scores", "duration"])
def test_cohort_threshold_does_not_depend_on_the_subjects_own_rows(perturbation):
    folds = cohort(6, seed=3)
    base = ec.cohort_report(folds, budgets=(1, 5, 24), n_boot=0)
    if perturbation == "scores":                                 # flood s02 with false alarms
        new_s02 = synth_subject("s02", 999, n_rec=3, blobs=12)
        new_s02.scores[:] = np.clip(new_s02.scores + 0.4, 0, 1)
    else:                                                        # add 11 h of silent recording to s02
        f = folds[2]
        n = 20000
        new_s02 = ec.FoldScores("s02", np.r_[f.scores, np.zeros(n)], np.r_[f.y, np.zeros(n, int)],
                                np.vstack([f.window_times, times(n)]),
                                np.r_[f.groups, np.full(n, "s02_silent.edf")])
    pert = [new_s02 if f.case == "s02" else f for f in folds]
    new = ec.cohort_report(pert, budgets=(1, 5, 24), n_boot=0)
    assert _thresholds(new, "s02") == _thresholds(base, "s02")
    changed = [s for s in base["per_subject"] if s != "s02" and _thresholds(new, s) != _thresholds(base, s)]
    assert changed, "the perturbation must matter to the OTHER subjects' selections"


def test_cohort_selection_equals_the_single_entry_point():
    folds = cohort(5, seed=4)
    rep = ec.cohort_report(folds, budgets=(2, 24), n_boot=0)
    subs = sorted(rep["per_subject"])
    for s in subs:
        for b in (2, 24):
            r = ec.evaluate(folds, select=[x for x in subs if x != s], report=[s],
                            rule={"kind": "budget", "fa_per_24h": b})
            row = rep["per_subject"][s]["budgets"][str(b)]
            assert r["threshold"] == row["threshold"]
            assert r["report"]["sz_detected"] == row["sz_detected"]
            assert r["report"]["sz_false_alarms"] == row["sz_false_alarms"]
    thr = [v["threshold"] for s in subs for v in rep["per_subject"][s]["budgets"].values()]
    assert any(t is not None for t in thr) and len(set(thr)) > 2, "fixture must exercise selection"


# =============================================================================
# Audit witnesses (Model A F01; reported vs held-out)
# =============================================================================

def test_noise_scores_cannot_report_full_sensitivity():
    """Model A F01: the legacy in-sample rule reports 100 % on pure noise; the core cannot."""
    folds = [synth_subject(f"n{i:02d}", 50 + i, n_rec=6, n_win=400, noise=True) for i in range(8)]
    # legacy control: the tracked selector, evaluated in-sample, reports 100 %
    f = folds[0]
    thr, info = select_threshold_event(f.y, f.scores, f.window_times, f.groups, PP, 1.0)
    assert info["threshold_event_target_reached"] is True
    # the core: same rule, thresholds selected on the other subjects only
    det = tot = 0
    subs = [x.case for x in folds]
    for s in subs:
        r = ec.evaluate(folds, select=[x for x in subs if x != s], report=[s],
                        rule={"kind": "sensitivity", "target": 1.0})
        det += r["report"]["ov_detected"]
        tot += r["report"]["n_true_events"]
    assert det / tot < 1.0                                       # held out, it is not 100 %
    rep = ec.cohort_report(folds, budgets=(1, 24), n_boot=0)
    assert rep["endpoints"]["sens_at_fa24h"]["1"]["value"] < 0.5
    assert rep["endpoints"]["sens_at_fa24h"]["24"]["value"] < 0.75


def test_reported_sensitivity_equals_held_out_sensitivity():
    """Model A F01b: what the core reports IS the sensitivity on rows that did not choose the threshold."""
    rng = np.random.default_rng(7)
    for _ in range(6):
        f = synth_subject("p", int(rng.integers(1e6)), n_rec=8, n_win=200)
        recs = sorted({("p", g) for g in f.groups})
        for k in range(4):
            rep_r, sel_r = recs[k::4], [r for i, r in enumerate(recs) if i % 4 != k]
            out = ec.evaluate([f], select=sel_r, report=rep_r, unit="recording",
                              rule={"kind": "sensitivity", "target": 1.0}, subject_aliases=NO_ALIAS)
            t = out["threshold"] if out["threshold"] is not None else math.inf
            det = tot = 0
            for _, g in rep_r:                                   # independent recomputation
                m = f.groups == g
                c = legacy_counts(f.scores[m], f.y[m], f.window_times[m], t)
                det += c["ov_det"]
                tot += c["n_true"]
            assert (out["report"]["ov_detected"], out["report"]["n_true_events"]) == (det, tot)


# =============================================================================
# Objective 2 - subject registry
# =============================================================================

def test_chb21_is_reported_and_resampled_as_chb01():
    folds = [synth_subject(c, i) for i, c in enumerate(("chb01", "chb02", "chb03", "chb21"))]
    rep = ec.cohort_report(folds, budgets=(24,), n_boot=20)
    assert rep["n_cases"] == 4 and rep["n_subjects"] == 3
    assert rep["per_subject"]["chb01"]["cases"] == ["chb01", "chb21"]
    assert "chb21" not in rep["per_subject"]
    assert ec.subject_of("chb21") == "chb01" and ec.subject_of("chb21", NO_ALIAS) == "chb21"
    # chb01's threshold is selected without chb21's rows
    pert = [synth_subject("chb21", 77, blobs=15) if f.case == "chb21" else f for f in folds]
    assert _thresholds(ec.cohort_report(pert, budgets=(24,), n_boot=0), "chb01") == _thresholds(rep, "chb01")


def test_bootstrap_resamples_whole_subjects():
    W = ec._bootstrap_weights(5, 400, 1)
    assert W.shape == (400, 5)
    assert (W.sum(axis=1) == 5).all()
    assert (W > 0).any(axis=0).all(), "every subject must be drawable"
    assert np.array_equal(W, ec._bootstrap_weights(5, 400, 1))


# =============================================================================
# Objective 3 - one event curve; raw vs smoothed candidates (Model B F07, Model C)
# =============================================================================

def make_case(scores, labels, group=None, width=4):
    """Model C's fixture builder (audits/.../model_c_codex/implementation/threshold_check.py)."""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels)
    group = np.zeros(len(scores), dtype=int) if group is None else np.asarray(group)
    tt = np.empty((len(scores), 2))
    for key in np.unique(group):
        idx = np.flatnonzero(group == key)
        st = np.arange(len(idx)) * 2.0
        tt[idx] = np.column_stack((st, st + width))
    return labels, scores, tt, group


def codex_fixture(seed):
    rng = np.random.default_rng(seed)
    q = 24
    case = make_case(rng.integers(0, 9, size=q) / 8, rng.random(q) < 0.2, np.repeat([1, 2], q // 2))
    case[0][1] = True
    idx = rng.permutation(q)
    case = tuple(x[idx] for x in case)
    case[1][1] = np.nan
    if not np.any((case[0] == 1) & np.isfinite(case[1])):
        case[1][np.flatnonzero(case[0])[0]] = 0.25
    pp = {**PP, "smoothing_window": (1, 2, 3, 4)[seed % 4], "min_event_seconds": (0, 6, 60)[seed % 3]}
    return case, pp, (0.5, 1.0)[seed % 2]


def oracle(case, pp, target):
    """Exhaustive search over distinct smoothed scores with the legacy postprocessor."""
    labels, scores, tt, groups = case
    pieces = []
    for key in np.unique(groups):
        idx = np.flatnonzero((groups == key) & np.isfinite(scores))
        idx = idx[np.argsort(tt[idx, 0])]
        pieces.append((scores[idx], labels[idx], tt[idx]))
    cands = np.unique(np.concatenate([moving_average(s, pp["smoothing_window"]) for s, _, _ in pieces]))
    for t in cands[::-1]:
        refs = hits = 0
        for s, y, w in pieces:
            c = legacy_counts(s, y, w, float(t), pp)
            refs += c["n_true"]
            hits += c["ov_det"]
        if refs and hits >= target * refs:
            return float(t)
    return None


def core_select(case, pp, target, candidates):
    labels, scores, tt, groups = case
    f = ec.FoldScores("c", scores, labels.astype(int), tt, groups.astype(str))
    recs = sorted({("c", g) for g in f.groups})
    return ec.select_threshold([f], select=recs, unit="recording", postprocess=pp, subject_aliases=NO_ALIAS,
                               rule={"kind": "sensitivity", "target": target, "candidates": candidates})


def test_codex_64_selector_fixtures():
    unreachable = departs = 0
    for seed in range(64):
        case, pp, target = codex_fixture(seed)
        # Model C's totals, on its original fixtures (legacy selector + exhaustive oracle)
        t0, i0 = select_threshold_event(*case, pp, target)
        tr0 = oracle(case, pp, target)
        unreachable += tr0 is None
        departs += (i0["threshold_event_target_reached"] != (tr0 is not None)
                    or (i0["threshold_event_target_reached"] and t0 != tr0))
        # the core refuses the fixture's NaN window (Amendment 3.3) ...
        with pytest.raises(ec.NonFiniteScoreError):
            core_select(case, pp, target, "smoothed")
        # ... and is compared with the legacy selector on the same finite data
        case = (case[0], np.nan_to_num(case[1], nan=0.0), case[2], case[3])
        thr_leg, info = select_threshold_event(*case, pp, target)
        leg = core_select(case, pp, target, "legacy_raw")
        assert leg.value == thr_leg, seed                                 # identical on the legacy grid
        assert leg.info["target_reached"] == info["threshold_event_target_reached"], seed
        truth = oracle(case, pp, target)
        exact = core_select(case, pp, target, "smoothed")
        assert exact.info["target_reached"] == (truth is not None), seed
        if truth is not None:
            assert exact.value == truth, seed                            # exact smoothed optimum
    assert (unreachable, departs) == (24, 31)                            # Model C's recorded totals


def test_raw_candidates_miss_the_smoothed_threshold_model_b_f07():
    y = np.array([0, 0, 0, 1, 1, 1, 0, 0, 0])
    s = np.array([0, 0, 0, .9, .9, .9, 0, 0, 0], float)
    f = ec.FoldScores("c", s, y, times(9), np.array(["r"] * 9))
    rec = [("c", "r")]
    leg = ec.select_threshold([f], select=rec, unit="recording", subject_aliases=NO_ALIAS,
                              rule={"kind": "sensitivity", "target": 1.0, "candidates": "legacy_raw"})
    assert (leg.value, leg.info["target_reached"]) == (0.9, False)
    ex = ec.select_threshold([f], select=rec, unit="recording", subject_aliases=NO_ALIAS,
                             rule={"kind": "sensitivity", "target": 1.0})
    assert ex.info["target_reached"] and ex.value == pytest.approx(0.6)
    assert scores_to_events(s, times(9), ex.value, 3, 3, 5, 6.0, 4.0) == [(10.0, 18.0)]


def test_codex_pulse_fixture():
    labels, scores, tt, g = make_case([0, 0, 0, 0, .9, 0, 0, 0, 0, 0], [0, 0, 0, 0, 1, 0, 0, 0, 0, 0])
    case = (labels, scores, tt, g)
    leg = core_select(case, PP, 1.0, "legacy_raw")
    assert (leg.value, leg.info["target_reached"]) == (0.9, False)
    ex = core_select(case, PP, 1.0, "smoothed")
    assert ex.info["target_reached"] and ex.value == pytest.approx(0.3)
    f = ec.FoldScores("c", scores, labels, tt, g.astype(str))
    _, blk = block_of([f])
    c = blk.score(ex.value)
    assert (c.n_true, c.ov_det, c.ov_fa) == (1, 1, 0)


def test_codex_non_monotone_false_alarms():
    labels, scores, tt, g = make_case([.9, .9, 0, 0, 0, 0, 0, 0, 0, .9, .9, .4, .4, .4, .4, .4, .9, .9],
                                      [1, 1] + [0] * 16)
    f = ec.FoldScores("c", scores, labels, tt, g.astype(str))
    _, blk = block_of([f], PLAIN)
    lo, hi = blk.score(0.4), blk.score(0.9)
    assert (lo.n_true, lo.ov_det, lo.ov_fa) == (1, 1, 1)
    assert (hi.n_true, hi.ov_det, hi.ov_fa) == (1, 1, 2)


def test_sensitivity_target_on_explicit_grid_is_highest_feasible_grid_point():
    rng = np.random.default_rng(9)
    grid = np.linspace(0.01, 0.99, 50)
    for _ in range(10):
        folds = cohort(3, seed=int(rng.integers(1000)))
        st = ec.select_threshold(folds, select=["s00", "s01", "s02"],
                                 rule={"kind": "sensitivity", "target": 0.8, "candidates": grid})
        _, blk = block_of(folds)
        sens = np.array([blk.score(t).ov_det / blk.n_true for t in grid])
        assert st.value == grid[np.flatnonzero(sens >= 0.8).max()]


# =============================================================================
# Objective 4 - duration-aware, frame-invariant counting
# =============================================================================

def test_long_alarm_is_charged_per_five_minutes():
    n = 700                                                     # 1400 s
    s = np.zeros(n)
    s[50:650] = 0.9                                             # ~20 min continuous alarm, no seizure
    f = ec.FoldScores("c", s, np.zeros(n, int), times(n), np.array(["r"] * n))
    r = ec.evaluate([f], select=None, report=["c"], rule={"kind": "fixed", "threshold": 0.5},
                    subject_aliases=NO_ALIAS)["report"]
    assert r["ov_false_alarms"] == 1
    assert r["sz_false_alarms"] == 5                            # ceil(1200 s / 300 s) units
    assert r["time_in_warning"] == pytest.approx(r["warning_seconds"] / 1402.0)


def test_report_is_invariant_to_a_constant_time_shift():
    folds = cohort(5, seed=8)
    shifted = []
    for f in folds:
        wt = f.window_times.copy()
        for i, g in enumerate(sorted(set(f.groups))):
            wt[f.groups == g] += 2.0 ** 20 + 2048.0 * i
        shifted.append(ec.FoldScores(f.case, f.scores, f.y, wt, f.groups))
    a = ec.cohort_report(folds, budgets=(1, 24), n_boot=30)
    b = ec.cohort_report(shifted, budgets=(1, 24), n_boot=30)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    span = sum(float(f.window_times[f.groups == g, 1].max() - f.window_times[f.groups == g, 0].min())
               for f in folds for g in set(f.groups))
    assert a["hours"] == pytest.approx(span / 3600.0)


# =============================================================================
# Objective 5 - F1 zero-filled
# =============================================================================

def test_f1_is_zero_not_nan_when_nothing_is_detected_model_b_f08():
    n = 300
    s = np.full(n, 0.05)
    y = np.zeros(n, int)
    y[100:120] = 1
    s[200:210] = 0.99                                            # one false alarm, seizure missed
    f = ec.FoldScores("c", s, y, times(n), np.array(["r"] * n))
    r = ec.evaluate([f], select=None, report=["c"], rule={"kind": "fixed", "threshold": 0.9},
                    subject_aliases=NO_ALIAS)["report"]
    assert r["sz_detected"] == 0 and r["sz_false_alarms"] == 1 and r["sz_f1"] == 0.0
    r2 = ec.evaluate([f], select=None, report=["c"], rule={"kind": "fixed", "threshold": 2.0},
                     subject_aliases=NO_ALIAS)["report"]
    assert r2["sz_units"] == 0 and r2["sz_f1"] == 0.0


def test_macro_f1_is_zero_filled_and_micro_is_pooled():
    folds = cohort(4, seed=10)
    blind = synth_subject("s99", 5, noise=True)
    blind.scores[:] = 0.0                                        # never alarms
    rep = ec.cohort_report(folds + [blind], budgets=(24,), n_boot=0)
    ps = rep["per_subject"]
    f1 = [ps[s]["budgets"]["24"]["sz_f1"] for s in sorted(ps)]
    assert ps["s99"]["budgets"]["24"]["sz_f1"] == 0.0
    assert rep["endpoints"]["macro_f1_zero_filled"]["24"]["value"] == pytest.approx(np.mean(f1))
    ta = sum(ps[s]["budgets"]["24"]["sz_true_alarms"] for s in ps)
    un = sum(ps[s]["budgets"]["24"]["sz_units"] for s in ps)
    de = sum(ps[s]["budgets"]["24"]["sz_detected"] for s in ps)
    p, r = ta / un, de / rep["n_true_events"]
    assert rep["endpoints"]["micro_f1"]["24"]["value"] == pytest.approx(2 * p * r / (p + r))


def test_micro_f1_is_zero_when_no_subject_is_detected():
    folds = [synth_subject(f"z{i}", i) for i in range(3)]
    for f in folds:
        f.scores[:] = 0.0
    rep = ec.cohort_report(folds, budgets=(5,), n_boot=0)
    assert rep["endpoints"]["micro_f1"]["5"]["value"] == 0.0
    assert rep["endpoints"]["macro_f1_zero_filled"]["5"]["value"] == 0.0


# =============================================================================
# Objective 6 - causal alarm time (Model C timing fixture)
# =============================================================================

def test_codex_timing_fixture_alarm_is_causal():
    """Identical first four scores, different fifth: the legacy event START (8 s)
    precedes the end of the window whose score decides the event (12 s)."""
    evs = []
    for x in (0, 1):
        labels, scores, tt, g = make_case([0, 0, 1, 1, x, 0, 0, 0, 0, 0], [0, 0, 0, 1, 1, 0, 0, 0, 0, 0])
        f = ec.FoldScores("c", scores, labels, tt, g.astype(str))
        _, blk = block_of([f])
        evs.append(blk._level1(0.6))
        if x == 1:
            r = ec.evaluate([f], select=None, report=["c"], rule={"kind": "fixed", "threshold": 0.6},
                            subject_aliases=NO_ALIAS)["report"]
    assert evs[0][0].size == 0 and evs[1][0].size == 1
    start, alarm = evs[1][2][0] / 1e6, evs[1][4][0] / 1e6       # block times are integer microseconds
    assert start == 8.0 and start < 12.0                         # legacy timestamp: not causal
    assert alarm == 16.0                                         # window 5 is the 2nd gated window; +1 look-ahead
    assert r["latencies_legacy_s"] == [2.0] and r["latencies_causal_s"] == [10.0]


def test_alarm_times_depend_only_on_data_available_by_then():
    rng = np.random.default_rng(11)
    checked = 0
    for trial in range(150):
        n = int(rng.integers(20, 80))
        s = np.round(rng.random(n) * 4) / 4
        pp = {**PP, "smoothing_window": int(rng.choice([1, 3, 5])),
              "min_event_seconds": float(rng.choice([0, 6, 12]))}
        f = ec.FoldScores("c", s, np.zeros(n, int), times(n), np.array(["r"] * n))
        _, blk = block_of([f], pp)
        t = float(rng.choice([0.25, 0.5, 0.75]))
        alarms = blk._level1(t)[4]
        for tau in alarms.tolist():
            s2 = s.copy()
            fut = f.window_times[:, 1] > tau
            s2[fut] = np.round(rng.random(fut.sum()) * 4) / 4
            _, b2 = block_of([ec.FoldScores("c", s2, np.zeros(n, int), times(n), np.array(["r"] * n))], pp)
            assert tau in b2._level1(t)[4].tolist(), (trial, tau)
            checked += 1
    assert checked > 50


def test_causal_latency_is_legacy_plus_eight_seconds_when_not_already_in_alarm():
    n = 400
    y = np.zeros(n, int)
    y[150:180] = 1
    s = np.full(n, 0.02)
    s[155:180] = 0.95                                            # alarm starts 10 s after onset
    f = ec.FoldScores("c", s, y, times(n), np.array(["r"] * n))
    r = ec.evaluate([f], select=None, report=["c"], rule={"kind": "fixed", "threshold": 0.5},
                    subject_aliases=NO_ALIAS)["report"]
    leg, cau = r["latencies_legacy_s"], r["latencies_causal_s"]
    assert len(leg) == 1 and leg[0] > 0
    assert cau[0] - leg[0] == 8.0


# =============================================================================
# Objective 7 - budgets, other-subject selection, bootstrap, paired compare
# =============================================================================

def test_budget_rule_is_the_registered_rule():
    """Amendment 3.2: among detection levels within budget, the highest selection
    sensitivity, then the highest threshold.  Checked by brute force on the select rows."""
    rng = np.random.default_rng(12)
    outcomes = set()
    for _ in range(4):
        folds = cohort(4, seed=int(rng.integers(1000)))
        sel = ["s00", "s01", "s02"]
        _, blk = block_of(folds[:3])
        lv = blk.levels("szcore")
        cands = np.unique(lv[np.isfinite(lv)])
        for b in (1.0, 5.0, 24.0):
            feas = [t for t in cands if blk.score(t).sz_fa / blk.seconds * 86400 <= b]
            r = ec.evaluate(folds, select=sel, report=["s03"], rule={"kind": "budget", "fa_per_24h": b})
            if feas:
                best = max(blk.score(t).sz_det for t in feas)
                expected = max(t for t in feas if blk.score(t).sz_det == best)
            else:
                expected = None
            assert r["threshold"] == expected
            outcomes.add((bool(feas), bool(feas) and min(feas) > cands.min()))
    assert (True, True) in outcomes, "fixture must include a budget that binds above the lowest level"


def test_budget_is_inclusive():
    """Selection FA exactly at the budget is within it (`<=`, not `<`)."""
    n = 3599                                                     # span 2 s * 3598 + 4 s = 7200 s
    y = np.zeros(n, int)
    s = np.full(n, 0.01)
    y[500:520] = 1
    s[500:520] = 0.9                                             # seizure A: high level
    y[2000:2020] = 1
    s[2000:2020] = 0.3                                           # seizure B: low level
    s[3000:3010] = 0.5                                           # one false alarm below 0.5
    sel = ec.FoldScores("sel", s, y, times(n), np.array(["r"] * n))
    rep = synth_subject("rep", 1)
    _, blk = block_of([sel])
    lv = np.sort(blk.levels("szcore"))
    assert blk.seconds == 7200.0 and blk.score(lv[0]).sz_fa == 1          # 12 FA / 24 h exactly
    r = ec.evaluate([sel, rep], select=["sel"], report=["rep"], subject_aliases=NO_ALIAS,
                    rule={"kind": "budget", "fa_per_24h": 12})
    assert r["threshold"] == lv[0]
    co = ec.cohort_report([sel, rep], budgets=(12,), n_boot=0, subject_aliases=NO_ALIAS)
    assert co["per_subject"]["rep"]["budgets"]["12"]["threshold"] == lv[0]


def _long_alarm_selection_subject():
    """7200 s; seizure A (level ~0.9), seizure B (level 0.3), one 20-min alarm at 0.5.

    At B's level the alarm is 1 any-overlap false alarm (12 / 24 h) but 5 SzCORE
    units (60 / 24 h)."""
    n = 3599
    y = np.zeros(n, int)
    s = np.full(n, 0.01)
    y[300:320] = 1
    s[300:320] = 0.9
    y[3300:3320] = 1
    s[3300:3320] = 0.3
    s[1000:1600] = 0.5
    return ec.FoldScores("sel", s, y, times(n), np.array(["r"] * n))


def test_budget_counts_szcore_false_alarms_not_any_overlap():
    sel, rep = _long_alarm_selection_subject(), synth_subject("rep", 2)
    _, blk = block_of([sel])
    lv = np.sort(blk.levels("szcore"))
    c = blk.score(lv[0])
    assert (c.ov_fa, c.sz_fa) == (1, 5)
    r = ec.evaluate([sel, rep], select=["sel"], report=["rep"], subject_aliases=NO_ALIAS,
                    rule={"kind": "budget", "fa_per_24h": 24})
    assert r["threshold"] == lv[1]                               # 60/24h is over budget; 12/24h would not be
    co = ec.cohort_report([sel, rep], budgets=(24,), n_boot=0, subject_aliases=NO_ALIAS)
    assert co["per_subject"]["rep"]["budgets"]["24"]["threshold"] == lv[1]
    r_ov = ec.evaluate([sel, rep], select=["sel"], report=["rep"], subject_aliases=NO_ALIAS,
                       rule={"kind": "budget", "fa_per_24h": 24, "metric": "any_overlap"})
    assert r_ov["threshold"] == np.sort(blk.levels("any_overlap"))[0]


def test_bootstrap_interval_is_deterministic_and_brackets_the_point():
    folds = cohort(6, seed=13)
    a = ec.cohort_report(folds, budgets=(5,), n_boot=200, seed=3)
    b = ec.cohort_report(folds, budgets=(5,), n_boot=200, seed=3)
    assert a["endpoints"] == b["endpoints"]
    e = a["endpoints"]["sens_at_fa24h"]["5"]
    assert e["ci95"][0] <= e["value"] <= e["ci95"][1] and e["ci95"][0] < e["ci95"][1]


def test_compare_is_paired_and_antisymmetric():
    a = cohort(6, seed=14)
    rng = np.random.default_rng(141)                              # same windows and labels, other scores
    b = [ec.FoldScores(f.case, np.clip(0.6 * f.scores + 0.2 * rng.random(f.scores.size), 0, 1), f.y,
                       f.window_times, f.groups) for f in a]
    same = ec.compare(a, a, budgets=(5, 24), n_boot=100)
    for k in ("5", "24"):
        assert same["endpoints"]["sens_at_fa24h"][k]["delta"] == 0.0
        assert same["endpoints"]["sens_at_fa24h"][k]["ci95"] == [0.0, 0.0]   # paired resamples
    ab = ec.compare(a, b, budgets=(5, 24), n_boot=100)
    ba = ec.compare(b, a, budgets=(5, 24), n_boot=100)
    ra = ec.cohort_report(a, budgets=(5, 24), n_boot=0)
    rb = ec.cohort_report(b, budgets=(5, 24), n_boot=0)
    for k in ("5", "24"):
        d = ab["endpoints"]["sens_at_fa24h"][k]
        assert d["delta"] == pytest.approx(ra["endpoints"]["sens_at_fa24h"][k]["value"]
                                           - rb["endpoints"]["sens_at_fa24h"][k]["value"])
        assert d["delta"] == pytest.approx(-ba["endpoints"]["sens_at_fa24h"][k]["delta"])
        assert d["ci95"] == pytest.approx([-ba["endpoints"]["sens_at_fa24h"][k]["ci95"][1],
                                           -ba["endpoints"]["sens_at_fa24h"][k]["ci95"][0]])
    for s, v in ab["per_subject_delta_pr_auc"].items():
        assert v == pytest.approx(ra["per_subject"][s]["pr_auc"] - rb["per_subject"][s]["pr_auc"])


def test_compare_refuses_unpaired_inputs():
    a = cohort(4)
    with pytest.raises(ValueError):
        ec.compare(a, a[:3], n_boot=0)


# =============================================================================
# Report shape, serialisation, provenance, I/O
# =============================================================================

def test_cohort_report_schema_and_json():
    rep = ec.cohort_report(cohort(4, seed=15), n_boot=20)
    json.dumps(rep, allow_nan=False)
    for k in ("n_subjects", "n_cases", "n_true_events", "hours", "endpoints", "per_subject", "curve",
              "evaluator"):
        assert k in rep
    e = rep["endpoints"]
    for b in ("1", "2", "5", "24"):
        assert set(e["sens_at_fa24h"][b]) >= {"value", "ci95", "achieved_fa24h", "time_in_warning"}
    assert e["primary"]["budget"] == 5
    for k in ("macro_f1_zero_filled", "micro_f1", "latency_causal_s", "pr_auc_mean", "roc_auc_mean"):
        assert k in e
    c = rep["curve"]
    assert len(c["thresholds"]) == len(c["sensitivity"]) == len(c["fa_per_24h"]) == len(c["time_in_warning"])
    assert all(x >= y for x, y in zip(c["thresholds"], c["thresholds"][1:]))


def test_evaluator_identity_is_the_module_hash():
    info = ec.evaluator_info()
    with open(ec.__file__, "rb") as fh:
        raw = fh.read()
    assert info["sha256"] == hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()
    assert info["sha256_raw"] == hashlib.sha256(raw).hexdigest()
    assert info["version"] == ec.EVALUATOR_VERSION


def test_defaults_mirror_the_frozen_configuration():
    assert ec.POSTPROCESS_DEFAULTS == {"smoothing_window": 3, "k_of_n": (3, 5), "min_event_seconds": 6.0,
                                       "merge_gap_seconds": 4.0}
    assert ec.SZCORE_DEFAULTS == {"preictal_tolerance_sec": 30.0, "postictal_tolerance_sec": 60.0,
                                  "merge_gap_sec": 90.0, "split_max_sec": 300.0}
    assert ec.DEFAULT_BUDGETS == (1, 2, 5, 24) and ec.DEFAULT_SUBJECT_ALIASES == {"chb21": "chb01"}


def test_load_fold_scores_roundtrip(tmp_path):
    f = synth_subject("chb07", 1)
    d = tmp_path / "chb07"
    d.mkdir()
    np.savez(d / "scores.npz", scores=f.scores.astype(np.float32), y=f.y, window_times=f.window_times,
             groups=f.groups, threshold=np.float64(0.25), step_seconds=np.float64(2.0))
    g = ec.load_fold_scores(d / "scores.npz")
    assert g.case == "chb07" and g.meta["threshold"] == 0.25
    assert np.array_equal(g.y, f.y) and np.array_equal(g.groups, f.groups)
    assert np.array_equal(g.scores, f.scores.astype(np.float32).astype(float))


def test_inputs_are_validated():
    with pytest.raises(ValueError):
        ec.FoldScores("c", [0.1, 0.2], [0, 2], times(2), ["r", "r"])
    with pytest.raises(ValueError):
        ec.cohort_report([synth_subject("a", 1), synth_subject("a", 2)], n_boot=0)
    with pytest.raises(ValueError):
        ec.cohort_report(cohort(2), postprocess={"smoothing": 3}, n_boot=0)
    f = ec.FoldScores("c", [0.1, 0.2], [0, 0], np.array([[0.0, 4.0], [0.0, 4.0]]), ["r", "r"])
    with pytest.raises(ValueError):
        ec.prepare([f])
    with pytest.raises(ValueError):                              # zero-length window
        ec.FoldScores("c", [0.1, 0.2], [0, 0], np.array([[0.0, 4.0], [2.0, 2.0]]), ["r", "r"])
    with pytest.raises(ValueError):                              # alias chain
        ec.cohort_report(cohort(3), subject_aliases={"s00": "s01", "s01": "s02"}, n_boot=0)


# =============================================================================
# v1.1: review findings (research/reviews/evalcore_v1) and Amendment 3
# =============================================================================

PPR = (ec._resolve_postprocess(None), ec._resolve_szcore(None))


def _cohort_obj(folds, select_folds=None, aliases=NO_ALIAS):
    return ec._Cohort(folds, PPR[0], PPR[1], aliases, select_folds)


def cohort_het(n=6, seed=0, prefix="h"):
    """Heterogeneous subjects: different numbers of recordings, seizures, hours and false alarms."""
    return [synth_subject(f"{prefix}{i:02d}", seed * 100 + i, n_rec=2 + i % 4, n_win=500 + 150 * (i % 3),
                          blob_amp=0.25 + 0.15 * (i % 3), blobs=1 + (i % 4)) for i in range(n)]


def _materialise(folds, w, prefix="__d"):
    """A resample as data: case c drawn k times -> k cases aliased back to c."""
    by_case = {f.case: f for f in folds}
    out, alias = [], {}
    for case, k in zip(sorted(by_case), w.astype(int)):
        f = by_case[case]
        for c in range(k):
            name = case if c == 0 else f"{case}{prefix}{c}"
            if c:
                alias[name] = case
            out.append(ec.FoldScores(name, f.scores, f.y, f.window_times, f.groups))
    return out, alias


# ---- F01 / F15: non-finite scores are invalid -------------------------------

def test_nonfinite_scores_are_refused_by_every_entry_point():
    f = synth_subject("s00", 1)
    for bad in (np.nan, np.inf, -np.inf):
        s = f.scores.copy()
        s[10] = bad
        with pytest.raises(ec.NonFiniteScoreError):
            ec.FoldScores("s00", s, f.y, f.window_times, f.groups)
    clean = cohort(3)
    data = ec.prepare(clean, subject_aliases=NO_ALIAS)
    clean[1].scores[5] = np.nan                                  # changed after construction
    rule = {"kind": "budget", "fa_per_24h": 5}
    calls = [
        lambda: ec.prepare(clean),
        lambda: ec.cohort_report(clean, n_boot=0),
        lambda: ec.cohort_report(clean[:1] + clean[2:], select_folds=[clean[1]], n_boot=0),
        lambda: ec.compare(clean, clean, n_boot=0),
        lambda: ec.evaluate(clean, select=["s00"], report=["s02"], rule=rule),
        lambda: ec.select_threshold(clean, select=["s01"], rule=rule),
        lambda: ec.subject_curves(clean, [0.5]),
        lambda: ec.evaluate(data, select=["s00"], report=["s02"], rule=rule, subject_aliases=NO_ALIAS),
    ]
    for call in calls:
        with pytest.raises(ec.NonFiniteScoreError):
            call()


def test_csv_with_nan_is_refused(tmp_path):
    p = tmp_path / "chb05" / "oof_predictions.csv"
    p.parent.mkdir()
    p.write_text("file,start_s,end_s,y_true,score\nr.edf,0.00,4.00,0,0.1\nr.edf,2.00,6.00,1,nan\n")
    with pytest.raises(ec.NonFiniteScoreError):
        ec.load_oof_csv(p)


# ---- F13: F3 read-out - thresholds from a disjoint selection cohort --------

def _dev_confirm():
    dev = cohort_het(6, seed=20, prefix="s")
    conf = [synth_subject(f"c{i:02d}", 900 + i, blob_amp=0.3 + 0.1 * i, blobs=1 + i) for i in range(4)]
    return dev, conf


def test_selection_cohort_thresholds_come_only_from_select_folds():
    dev, conf = _dev_confirm()
    rep = ec.cohort_report(conf, select_folds=dev, budgets=(1, 5, 24), n_boot=0)
    assert rep["design"] == "selection_cohort" and rep["n_subjects"] == 4
    assert rep["selection_subjects"] == [f.case for f in dev]
    finite = 0
    for b in ("1", "5", "24"):
        thr = {s: rep["per_subject"][s]["budgets"][b]["threshold"] for s in rep["per_subject"]}
        assert len(set(thr.values())) == 1                         # one threshold for every report subject
        r = ec.evaluate(dev + conf, select=[f.case for f in dev], report=["c00"],
                        rule={"kind": "budget", "fa_per_24h": float(b)})
        assert r["threshold"] == thr["c00"]
        finite += thr["c00"] is not None
    assert finite >= 2
    # the report subjects' own scores never move a threshold ...
    pert = [ec.FoldScores(f.case, np.clip(f.scores + 0.5, 0, 1), f.y, f.window_times, f.groups) for f in conf]
    rep2 = ec.cohort_report(pert, select_folds=dev, budgets=(1, 5, 24), n_boot=0)
    assert all(_thresholds(rep2, s) == _thresholds(rep, s) for s in rep["per_subject"])
    # ... the selection subjects' scores do
    dev2 = [ec.FoldScores(f.case, np.clip(f.scores + (0.4 if f.case == "s01" else 0), 0, 1), f.y,
                          f.window_times, f.groups) for f in dev]
    rep3 = ec.cohort_report(conf, select_folds=dev2, budgets=(1, 5, 24), n_boot=0)
    assert any(_thresholds(rep3, s) != _thresholds(rep, s) for s in rep["per_subject"])


def test_selection_cohort_refuses_a_shared_subject():
    dev = [synth_subject(c, i) for i, c in enumerate(("chb02", "chb03", "chb21"))]
    conf = [synth_subject(c, 10 + i) for i, c in enumerate(("chb01", "chb05"))]
    with pytest.raises(ec.SelectionLeakError):
        ec.cohort_report(conf, select_folds=dev, n_boot=0)           # chb21 is chb01
    ec.cohort_report(conf, select_folds=dev[:2], budgets=(24,), n_boot=0)
    with pytest.raises(ec.SelectionLeakError):
        ec.compare(conf, conf, select_folds=(dev, dev), n_boot=0)


def test_selection_cohort_joint_bootstrap_is_the_procedure_on_the_materialised_resample():
    dev, conf = _dev_confirm()
    co = _cohort_obj(conf, dev)
    W = co.bootstrap_weights(300, 2)
    sel, rep = co.is_sel, co.is_rep
    assert (W[:, sel].sum(1) == sel.sum()).all() and (W[:, rep].sum(1) == rep.sum()).all()
    assert (W[:, sel] > 0).any(0).all() and (W[:, rep] > 0).any(0).all()
    assert (W[:, sel] != 1).any() and (W[:, rep] != 1).any()          # both sets really resampled
    subs = co.subjects
    checked = 0
    for w in W[:6]:
        ws = np.array([w[subs.index(f.case)] for f in sorted(dev, key=lambda f: f.case)])
        wr = np.array([w[subs.index(f.case)] for f in sorted(conf, key=lambda f: f.case)])
        dv, a1 = _materialise(dev, ws)
        cf, a2 = _materialise(conf, wr)
        r = ec.cohort_report(cf, select_folds=dv, subject_aliases={**a1, **a2}, budgets=(5, 24), n_boot=0)
        ep = co.endpoints(w, (5, 24))
        for b in ("5", "24"):
            s = r["endpoints"]["sens_at_fa24h"][b]
            assert s["value"] == pytest.approx(ep[b]["sens"], abs=1e-12)
            assert s["achieved_fa24h"] == pytest.approx(ep[b]["fa24h"], abs=1e-9)
            assert s["time_in_warning"] == pytest.approx(ep[b]["tiw"], abs=1e-12)
        checked += 1
    assert checked == 6


def test_compare_with_selection_folds_is_paired():
    dev, conf = _dev_confirm()
    same = ec.compare(conf, conf, select_folds=(dev, dev), budgets=(5, 24), n_boot=50)
    assert same["design"] == "selection_cohort"
    assert same["endpoints"]["sens_at_fa24h"]["24"]["ci95"] == [0.0, 0.0]
    with pytest.raises(ValueError):
        ec.compare(conf, conf, select_folds=dev, n_boot=0)               # must be the pair (a, b)


# ---- F02: the registered tie-break (see also test_budget_rule_is_the_registered_rule)

def test_budget_selection_reaches_the_best_candidate_sensitivity_within_budget():
    rng = np.random.default_rng(31)
    for _ in range(3):
        folds = cohort(5, seed=int(rng.integers(1000)))
        co = _cohort_obj(folds)
        for b in (2.0, 24.0):
            j = co.choose(np.ones(5), b)
            for i in range(5):
                W = co.selection_weights(np.ones(5))[i]
                det, fa, span = W @ co.M["sz_det"], W @ co.M["sz_fa"], W @ co.span_us
                cand = ((W @ co.owner) > 0) & (fa * 86_400e6 <= b * span)
                cand[-1] = False
                if cand.any():
                    assert det[j[i]] == det[cand].max()
                    assert j[i] == np.flatnonzero(cand & (det == det[cand].max())).max()
                else:
                    assert j[i] == co.U.size


# ---- F03: provenance under the report's alias map ---------------------------

def test_provenance_is_reresolved_under_the_report_alias_map():
    folds = [synth_subject(c, i) for i, c in enumerate(("chb01", "chb02", "chb03", "chb21"))]
    rule = {"kind": "budget", "fa_per_24h": 24}
    st = ec.select_threshold(folds, select=["chb21", "chb02"], rule=rule, subject_aliases=NO_ALIAS)
    with pytest.raises(ec.SelectionLeakError):
        ec.evaluate(folds, select=None, report=["chb01"], rule={"kind": "fixed", "threshold": st})
    g = sorted(set(folds[0].groups))[0]
    with pytest.raises(ec.SelectionLeakError):                      # subject provenance, recording report
        ec.evaluate(folds, select=None, report=[("chb01", g)], unit="recording",
                    rule={"kind": "fixed", "threshold": st})
    ec.evaluate(folds, select=None, report=["chb03"], rule={"kind": "fixed", "threshold": st})


# ---- F04: compare refuses unpaired arms --------------------------------------

def test_compare_refuses_arms_that_are_not_paired():
    a = cohort(4, seed=23)
    f = a[1]
    last = sorted(set(f.groups))[-1]                                 # the seizure-free recording
    keep = f.groups != last
    variants = {
        "fewer hours": ec.FoldScores(f.case, f.scores[keep], f.y[keep], f.window_times[keep], f.groups[keep]),
        "labels moved": ec.FoldScores(f.case, f.scores, np.roll(f.y, 40), f.window_times, f.groups),
        "times shifted": ec.FoldScores(f.case, f.scores, f.y, f.window_times + 2.0, f.groups),
    }
    for name, g in variants.items():
        b = [g if x.case == f.case else x for x in a]
        assert int(g.y.sum()) == int(f.y.sum()) or name == "fewer hours"
        with pytest.raises(ValueError, match="not paired"):
            ec.compare(a, b, budgets=(5,), n_boot=0)


# ---- F05: a non-representable constant shift changes no count --------------

def _straddle(L, side, n=1500):
    for D in np.round(np.arange(0.1, 10.0, 0.1), 1):
        for a in np.arange(0.0, 2 * (n - 400), 2.0):
            d = (a + L + D) - (a + D)
            if (d > L) if side == ">" else (d < L):
                return float(D), int(a // 2)
    raise AssertionError("no straddling case found")


@pytest.mark.parametrize("L,side,ranges,pp", [
    (600.0, ">", lambda i: [(i, i + 299)], PLAIN),
    (6.0, "<", lambda i: [(i, i + 2)], {**PLAIN, "min_event_seconds": 6.0}),
    (4.0, ">", lambda i: [(i - 3, i - 1), (i + 2, i + 4)], {**PLAIN, "merge_gap_seconds": 4.0}),
])
def test_float_shift_changes_no_count_review_f05(L, side, ranges, pp):
    D, i = _straddle(L, side)
    i = max(i, 3)
    s = np.zeros(1500)
    for a, b in ranges(i):
        s[a:b] = 0.9

    def counts(shift):
        g = ec.FoldScores("c", s, np.zeros(1500, int), times(1500) + shift, np.array(["r"] * 1500))
        r = ec.evaluate([g], select=None, report=["c"], rule={"kind": "fixed", "threshold": 0.5},
                        postprocess=pp, subject_aliases=NO_ALIAS)["report"]
        return {k: r[k] for k in ("ov_pred_events", "sz_units", "sz_false_alarms", "warning_seconds", "hours")}

    assert counts(0.0) == counts(D)


@pytest.mark.parametrize("shift", [0.1, 0.3, 12345.678])
def test_cohort_is_invariant_to_non_representable_shifts(shift):
    folds = cohort(5, seed=8)
    sh = [ec.FoldScores(f.case, f.scores, f.y, f.window_times + shift, f.groups) for f in folds]
    a = ec.cohort_report(folds, budgets=(1, 24), n_boot=20)
    b = ec.cohort_report(sh, budgets=(1, 24), n_boot=20)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


# ---- F06: gaps split recordings ---------------------------------------------

def test_time_gaps_split_a_recording_review_f06():
    n1 = 900
    wt = np.vstack([times(n1), times(n1, t0=2 * n1 + 3600.0)])
    s = np.full(2 * n1, 0.02)
    s[n1 - 10:n1] = 0.9
    s[n1:n1 + 10] = 0.9
    y = np.zeros(2 * n1, int)
    y[n1 - 30:n1 - 15] = 1
    one = ec.FoldScores("c", s, y, wt, np.array(["r"] * (2 * n1)))
    two = ec.FoldScores("c", s, y, wt, np.array(["r1"] * n1 + ["r2"] * n1))

    def rep(f):
        r = ec.evaluate([f], select=None, report=["c"], rule={"kind": "fixed", "threshold": 0.5},
                        subject_aliases=NO_ALIAS)["report"]
        return {k: v for k, v in r.items() if k not in ("n_recordings", "n_segments")}

    r1, r2 = rep(one), rep(two)
    assert r1 == r2
    assert r1["ov_pred_events"] == 2 and r1["sz_false_alarms"] == 1
    assert r1["hours"] == pytest.approx(2 * (2 * (n1 - 1) + 4) / 3600.0)    # the hour-long gap is not scored


# ---- F07 / F08: subject-averaged SzCORE aggregate ---------------------------

def test_subject_averaged_szcore_aggregate_amendment_3_4():
    folds = cohort(5, seed=24)
    free = synth_subject("s99", 3, n_rec=2)
    free.y[:] = 0                                                   # a seizure-free subject
    rep = ec.cohort_report(folds + [free], budgets=(5, 24), n_boot=50)
    for b in ("5", "24"):
        sa = rep["endpoints"]["szcore_subject_averaged"][b]
        rows = [(v["n_true_events"], v["hours"], v["budgets"][b]) for v in rep["per_subject"].values()]
        sz = [(n, h, r["sz_detected"], r["sz_false_alarms"]) for n, h, r in rows]
        sens = np.mean([tp / n for n, h, tp, fp in sz if n])
        prec = np.mean([tp / (tp + fp) for n, h, tp, fp in sz if n and tp + fp])
        f1 = np.mean([2 * tp / (2 * tp + fp + n - tp) for n, h, tp, fp in sz if n])
        fp24 = np.mean([fp / h * 24 for n, h, tp, fp in sz])
        assert sa["sensitivity"]["value"] == pytest.approx(sens)
        assert sa["precision"]["value"] == pytest.approx(prec)
        assert sa["f1"]["value"] == pytest.approx(f1)
        assert sa["fp_per_24h"]["value"] == pytest.approx(fp24)
        for k in ("sensitivity", "precision", "f1", "fp_per_24h"):
            assert sa[k]["ci95"] is not None or "undefined" in sa[k]["ci95_reason"]
        assert "time_in_warning" in sa
    assert all(rep["endpoints"]["szcore_subject_averaged"]["24"][k]["ci95"] is not None
               for k in ("sensitivity", "precision", "f1", "fp_per_24h"))
    assert any(v["budgets"]["24"]["sz_false_alarms"] for v in rep["per_subject"].values())


def test_reference_precision_is_tp_over_tp_plus_fp_review_f08():
    n = 3600
    y = np.zeros(n, int)
    s = np.full(n, 0.02)
    y[1500:1530] = 1
    s[1400:1599] = 0.9                    # 400 s alarm across the seizure: 2 units, both true alarms
    s[3000:3010] = 0.9                    # one short false alarm
    f = ec.FoldScores("c", s, y, times(n), np.array(["r"] * n))
    r = ec.evaluate([f], select=None, report=["c"], rule={"kind": "fixed", "threshold": 0.5},
                    postprocess=PLAIN, subject_aliases=NO_ALIAS)["report"]
    assert (r["sz_detected"], r["sz_units"], r["sz_true_alarms"], r["sz_false_alarms"]) == (1, 3, 2, 1)
    assert r["sz_f1"] == pytest.approx(0.8)                         # pooled-endpoint definition (units)
    assert r["sz_precision_reference"] == pytest.approx(0.5)
    assert r["sz_f1_reference"] == pytest.approx(2 / 3)


# ---- F09: latency over the reported detections ------------------------------

def test_latency_is_averaged_over_the_szcore_detections_review_f09():
    n = 600
    y = np.zeros(n, int)
    y[200:220] = 1                                                   # seizure [400, 442] s
    s = np.full(n, 0.02)
    s[232:240] = 0.95                                               # alarm after offset, inside +60 s
    f = ec.FoldScores("c", s, y, times(n), np.array(["r"] * n))
    r = ec.evaluate([f], select=None, report=["c"], rule={"kind": "fixed", "threshold": 0.5},
                    subject_aliases=NO_ALIAS)["report"]
    assert r["sz_detected"] == 1 and r["ov_detected"] == 0
    assert r["n_latency_events"] == 1 and r["latencies_causal_s"][0] > 42.0
    assert r["latencies_legacy_s"] == []
    rng = np.random.default_rng(32)
    for _ in range(20):
        g = synth_subject("c", int(rng.integers(1e6)))
        for t in (0.3, 0.5):
            rr = ec.evaluate([g], select=None, report=["c"], rule={"kind": "fixed", "threshold": t},
                             subject_aliases=NO_ALIAS)["report"]
            assert rr["n_latency_events"] == rr["sz_detected"]


# ---- F11: interval accounting ------------------------------------------------

def test_ci_is_the_95_percent_percentile_interval_with_accounting():
    assert ec.CI_LEVEL == 0.95
    v = np.random.default_rng(0).normal(size=1000)
    c = ec._ci(v, 10)
    assert c["ci95"] == [np.percentile(v, 2.5), np.percentile(v, 97.5)] and c["n_valid"] == 1000
    v2 = v.copy()
    v2[:30] = np.nan
    c2 = ec._ci(v2, 10)
    assert c2["n_valid"] == 970 and c2["ci95"] == [np.percentile(v2[30:], 2.5), np.percentile(v2[30:], 97.5)]
    v3 = v.copy()
    v3[:100] = np.nan
    c3 = ec._ci(v3, 10)
    assert c3["ci95"] is None and c3["n_valid"] == 900 and "undefined" in c3["reason"]
    assert ec._ci(v, 2)["ci95"] is None


def test_one_subject_cohort_is_refused_and_small_cohorts_have_no_interval():
    with pytest.raises(ValueError):
        ec.cohort_report(cohort(1), n_boot=10)
    rep = ec.cohort_report(cohort(2), budgets=(24,), n_boot=50)
    e = rep["endpoints"]["sens_at_fa24h"]["24"]
    assert e["ci95"] is None and "fewer than" in e["ci95_reason"] and e["ci95_n_valid"] == 50


def test_auc_mean_interval_resamples_subjects():
    folds = cohort(6, seed=22)
    rep = ec.cohort_report(folds, budgets=(5,), n_boot=200, seed=7, subject_aliases=NO_ALIAS)
    pr = np.array([rep["per_subject"][s]["pr_auc"] for s in sorted(rep["per_subject"])])
    W = ec._bootstrap_weights(6, 200, 7)
    means = (W @ pr) / W.sum(1)
    assert rep["endpoints"]["pr_auc_mean"]["ci95"] == pytest.approx(
        [np.percentile(means, 2.5), np.percentile(means, 97.5)])


# ---- F12: canonical budget keys ----------------------------------------------

def test_budget_keys_are_canonical_and_duplicates_refused():
    folds = cohort(3)
    for bud in [(5,), (5.0,), (np.int64(5),), (np.float64(5),)]:
        rep = ec.cohort_report(folds, budgets=bud, n_boot=0)
        assert list(rep["endpoints"]["sens_at_fa24h"]) == ["5"] and rep["endpoints"]["primary"]["budget"] == 5
    rep = ec.cohort_report(folds, budgets=(2.4, 24.0), n_boot=0)
    assert list(rep["endpoints"]["sens_at_fa24h"]) == ["2.4", "24"]
    with pytest.raises(ValueError):
        ec.cohort_report(folds, budgets=(5, 5.0), n_boot=0)


# ---- F14: identity independent of line endings ---------------------------------

def test_evaluator_hash_ignores_line_endings(tmp_path):
    with open(ec.__file__, "rb") as fh:
        src = fh.read().replace(b"\r\n", b"\n")
    p = tmp_path / "evalcore_crlf.py"
    p.write_bytes(src.replace(b"\n", b"\r\n"))
    spec = importlib.util.spec_from_file_location("evalcore_crlf", p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["evalcore_crlf"] = mod
    spec.loader.exec_module(mod)
    a, b = ec.evaluator_info(), mod.evaluator_info()
    assert a["sha256"] == b["sha256"] == hashlib.sha256(src).hexdigest()
    assert b["sha256_raw"] != a["sha256"]


# ---- F16: the bootstrap and the remaining guards -------------------------------

def test_bootstrap_replicate_is_the_procedure_on_the_materialised_resample():
    """Every copy of a resampled subject is excluded from its own selection, other
    subjects count with their multiplicity, and denominators are re-weighted."""
    folds = cohort_het(6, seed=21)
    co = _cohort_obj(folds)
    assert len(set(co.n_true)) > 1 and len(set(co.seconds)) > 1          # heterogeneous fixture
    W = co.bootstrap_weights(16, 4)
    checked = 0
    for w in W:
        if w.max() < 2:
            continue
        dup, alias = _materialise(folds, w)
        r = ec.cohort_report(dup, subject_aliases=alias, budgets=(2, 5, 24), n_boot=0)
        ep = co.endpoints(w, (2, 5, 24))
        for b in ("2", "5", "24"):
            s = r["endpoints"]["sens_at_fa24h"][b]
            assert s["value"] == pytest.approx(ep[b]["sens"], abs=1e-12)
            assert s["achieved_fa24h"] == pytest.approx(ep[b]["fa24h"], abs=1e-9)
            assert s["time_in_warning"] == pytest.approx(ep[b]["tiw"], abs=1e-12)
            assert r["endpoints"]["micro_f1"][b]["value"] == pytest.approx(ep[b]["micro_f1"], abs=1e-12)
        checked += 1
    assert checked >= 4


def test_selection_feasible_flag():
    folds = cohort(4, seed=25)
    rep = ec.cohort_report(folds, budgets=(0, 1000), n_boot=0)
    for v in rep["per_subject"].values():
        assert v["budgets"]["1000"]["selection_feasible"] is True
    zero = [v["budgets"]["0"] for v in rep["per_subject"].values()]
    assert any(not z["selection_feasible"] and z["threshold"] is None and z["sz_false_alarms"] == 0 for z in zero)


def test_threshold_equal_to_a_subjects_maximal_activation_is_counted():
    def clean(case):
        n = 600
        y = np.zeros(n, int)
        s = np.full(n, 0.01)
        y[300:320] = 1
        s[300:320] = 0.9
        return ec.FoldScores(case, s, y, times(n), np.array([f"{case}_r"] * n))
    rep = ec.cohort_report([clean(c) for c in ("a", "b", "c")], budgets=(24,), n_boot=0)
    assert rep["endpoints"]["sens_at_fa24h"]["24"]["value"] == 1.0


def test_causal_look_ahead_stops_at_the_recording_end():
    n = 50
    sa = np.zeros(n)
    sa[49] = 0.9
    ya = np.zeros(n, int)
    ya[49] = 1
    f = ec.FoldScores("c", np.r_[sa, np.zeros(n)], np.r_[ya, np.zeros(n, int)],
                      np.vstack([times(n), times(n)]), np.array(["a.edf"] * n + ["b.edf"] * n))
    pp = {"smoothing_window": 3, "k_of_n": None, "min_event_seconds": 0.0, "merge_gap_seconds": 0.0}
    r = ec.evaluate([f], select=None, report=["c"], rule={"kind": "fixed", "threshold": 0.4},
                    postprocess=pp, subject_aliases=NO_ALIAS)["report"]
    assert r["latencies_causal_s"] == [4.0]                         # window 49 ends 4 s after onset


def test_macro_f1_excludes_seizure_free_subjects():
    folds = cohort(4, seed=26)
    free = synth_subject("s99", 3, n_rec=2)
    free.y[:] = 0
    rep = ec.cohort_report(folds + [free], budgets=(24,), n_boot=0)
    f1 = [v["budgets"]["24"]["sz_f1"] for s, v in rep["per_subject"].items() if v["n_true_events"]]
    assert rep["endpoints"]["macro_f1_zero_filled"]["24"]["value"] == pytest.approx(np.mean(f1))


# =============================================================================
# v1.2: re-review findings (research/reviews/evalcore_v1_1) and Amendment 5
# =============================================================================

def _report(f, t=0.5, pp=None):
    return ec.evaluate([f], select=None, report=[f.case], rule={"kind": "fixed", "threshold": t},
                       postprocess=pp, subject_aliases=NO_ALIAS)["report"]


def _n17_base():
    n = 1800                                    # one hour, 4 s windows every 2 s
    y = np.zeros(n, int)
    s = np.full(n, 0.02)
    y[600:630] = 1
    s[600:630] = 0.9
    s[1200:1215] = 0.9
    return n, y, s


def _keys(r):
    return {k: r[k] for k in ("n_segments", "n_true_events", "sz_detected", "sz_false_alarms", "ov_pred_events")}


# ---- N17: the reviewer's five cases (Amendment 5.1) ---------------------------

def test_n17_regular_grid_is_one_segment():
    n, y, s = _n17_base()
    r = _report(ec.FoldScores("c", s, y, times(n), np.array(["r"] * n)))
    assert _keys(r) == {"n_segments": 1, "n_true_events": 1, "sz_detected": 1, "sz_false_alarms": 1,
                        "ov_pred_events": 2}
    assert r["hours"] * 3600 == pytest.approx(2 * (n - 1) + 4)


def test_n17_one_irregular_pair_does_not_split():
    n, y, s = _n17_base()
    base = _report(ec.FoldScores("c", s, y, times(n), np.array(["r"] * n)))
    wt = np.insert(times(n), 51, [101.0, 105.0], axis=0)              # windows at 100, 101, 102
    r = _report(ec.FoldScores("c", np.insert(s, 51, 0.02), np.insert(y, 51, 0), wt, np.array(["r"] * (n + 1))))
    assert _keys(r) == _keys(base)
    assert r["hours"] == base["hours"]


def test_n17_millisecond_jitter_does_not_split():
    n, y, s = _n17_base()
    base = _report(ec.FoldScores("c", s, y, times(n), np.array(["r"] * n)))
    jit = np.round(np.random.default_rng(0).uniform(-0.001, 0.001, n), 3)
    wt = times(n) + jit[:, None]
    r = _report(ec.FoldScores("c", s, y, wt, np.array(["r"] * n)))
    assert _keys(r) == _keys(base)
    assert r["hours"] * 3600 == pytest.approx(wt[-1, 1] - wt[0, 0], abs=1e-6)


def test_n17_step_that_is_not_a_whole_number_of_microseconds():
    n = 3600
    st = np.arange(n) * (100 / 512)                                  # 195312.5 us
    wt = np.column_stack([st, st + 4 * 100 / 512])
    y = np.zeros(n, int)
    s = np.full(n, 0.02)
    y[1000:1100] = 1
    s[1000:1100] = 0.9
    r = _report(ec.FoldScores("c", s, y, wt, np.array(["r"] * n)))
    assert r["n_segments"] == 1 and r["n_true_events"] == 1 and r["sz_detected"] == 1
    assert r["hours"] * 3600 == pytest.approx(wt[-1, 1] - wt[0, 0], abs=1e-6)


def test_n17_sparse_grid_with_one_irregular_pair():
    n = 1800
    wt = times(n, width=1.0)                                         # 1 s windows every 2 s
    s = np.full(n, 0.02)
    s[1200:1260] = 0.9
    y = np.zeros(n, int)
    pp = {"smoothing_window": 1, "k_of_n": None, "min_event_seconds": 0.0, "merge_gap_seconds": 2.0}
    base = _report(ec.FoldScores("c", s, y, wt, np.array(["r"] * n)), pp=pp)
    wt2 = np.insert(wt, 51, [101.0, 102.0], axis=0)
    r = _report(ec.FoldScores("c", np.insert(s, 51, 0.02), np.insert(y, 51, 0), wt2, np.array(["r"] * (n + 1))),
                pp=pp)
    assert base["n_segments"] == r["n_segments"] == 1
    assert r["sz_false_alarms"] == base["sz_false_alarms"] == 1
    assert r["hours"] == base["hours"] and r["hours"] * 3600 == pytest.approx(wt[-1, 1] - wt[0, 0])


def _segments_and_seconds(wt):
    f = ec.FoldScores("c", np.zeros(len(wt)), np.zeros(len(wt), int), wt, np.array(["r"] * len(wt)))
    d = ec.prepare([f], subject_aliases=NO_ALIAS)
    blk = d.block(d.recs_of_subjects(["c"]))
    return len(blk.recs), blk.seconds


def _covered_seconds(wt, cuts):
    """Independent reference: union of window coverage inside each segment, with the
    spaces between non-gap neighbours closed (Amendment 5.1 leaves them in the segment)."""
    tot = 0.0
    bounds = [0] + sorted(cuts) + [len(wt)]
    for a, b in zip(bounds[:-1], bounds[1:]):
        tot += wt[a:b, 1].max() - wt[a:b, 0].min()
    return tot


@pytest.mark.parametrize("seed", range(4))
def test_n17_property_no_split_without_a_real_gap(seed):
    """Random irregular grids.  Stated tolerance on scored time: 1 us per segment (one
    quantum of the integer time base per segment boundary)."""
    rng = np.random.default_rng(seed)
    for trial in range(25):
        kind = trial % 5
        n = int(rng.integers(50, 400))
        step = float(rng.choice([2.0, 1.0, 100 / 512, 2.048, 0.3]))
        if kind == 0:                                               # jittered grid, overlapping windows
            st = np.arange(n) * step + rng.uniform(-0.01, 0.01, n) * step
            width = 2 * step
        elif kind == 1:                                             # contiguous windows, extra windows inserted
            st = np.sort(np.r_[np.arange(n) * step, (rng.choice(n - 1, 5, replace=False) + 0.5) * step])
            width = step
        elif kind == 2:                                             # sparse grid (windows shorter than the step)
            st = np.arange(n) * step
            width = 0.5 * step
        elif kind == 3:                                             # missing windows inside overlapping windows
            st = np.delete(np.arange(n) * step, rng.choice(np.arange(5, n - 5, 3), 3, replace=False))  # non-adjacent
            width = 2 * step
        else:                                                       # non-us step, large offset
            st = 1234.567 + np.arange(n) * step * 1.0000003
            width = 1.5 * step
        st = np.unique(st)
        # real gaps: shift everything after 0-3 random points by 10-50 steps
        n_gap = int(rng.integers(0, 4))
        gap_at = sorted(rng.choice(np.arange(10, len(st) - 10), n_gap, replace=False).tolist())
        for g in gap_at:
            st[g:] += step * float(rng.uniform(10, 50)) + width
        wt = np.column_stack([st, st + width])
        n_seg, secs = _segments_and_seconds(wt)
        assert n_seg == n_gap + 1, (seed, trial, kind)
        assert abs(secs - _covered_seconds(wt, gap_at)) <= 1e-6 * n_seg + 1e-9
        if width >= step * 1.0:                                     # touching/overlapping: union of coverage
            iv = sorted(map(tuple, wt))
            union, cur = 0.0, list(iv[0])
            for a, b in iv[1:]:
                if a <= cur[1] + 1e-6:
                    cur[1] = max(cur[1], b)
                else:
                    union += cur[1] - cur[0]
                    cur = [a, b]
            union += cur[1] - cur[0]
            assert abs(secs - union) <= 1e-6 * n_seg + 1e-9


def test_touching_windows_after_a_missing_window_are_not_separated():
    st = np.delete(np.arange(100) * 2.0, 50)                         # one window missing
    for width, expected in ((4.0, 1), (2.0, 2)):                    # 4 s: next window touches; 2 s: real gap
        assert _segments_and_seconds(np.column_stack([st, st + width]))[0] == expected


# ---- N18: one huge finite score must not corrupt distant windows -------------

def test_n18_extreme_finite_score_is_local():
    n = 1800
    y = np.zeros(n, int)
    s = np.full(n, 0.02)
    y[1500:1530] = 1
    s[1500:1530] = 0.9
    s[1200:1215] = 0.9
    clean = _report(ec.FoldScores("c", s, y, times(n), np.array(["r"] * n)))
    for big in (1e12, 1e16, 1e300):
        s2 = s.copy()
        s2[100] = big
        sm = ec._moving_average(s2, 3)
        assert np.allclose(sm[102:], ec._moving_average(s, 3)[102:], rtol=0, atol=1e-9)  # beyond the window
        r = _report(ec.FoldScores("c", s2, y, times(n), np.array(["r"] * n)))
        assert r["sz_detected"] == clean["sz_detected"] == 1
        assert r["ov_pred_events"] == clean["ov_pred_events"] + 1          # only the outlier window alarms


# ---- N19: select/report disjointness by data (Amendment 5.2) -------------------

def test_n19_renamed_copy_of_report_data_is_refused():
    dev, conf = _dev_confirm()
    copy = [ec.FoldScores(f"{f.case}_rerun", f.scores, f.y, f.window_times, f.groups) for f in conf[:1]]
    with pytest.raises(ec.SelectionLeakError, match="Amendment 5.2"):
        ec.cohort_report(conf, select_folds=dev + copy, n_boot=0)
    with pytest.raises(ec.SelectionLeakError):
        ec.compare(conf, conf, select_folds=(dev + copy, dev + copy), n_boot=0)
    # a partial copy: ONE recording, renamed case and renamed recording, same scores
    f = conf[2]
    g = sorted(set(f.groups))[0]
    m = f.groups == g
    part = ec.FoldScores("zz_other", f.scores[m], f.y[m], f.window_times[m], np.array(["zz.edf"] * int(m.sum())))
    with pytest.raises(ec.SelectionLeakError):
        ec.cohort_report(conf, select_folds=dev + [part], n_boot=0)


def test_n19_identical_grids_of_different_recordings_are_accepted():
    """~400 seizure-free 1-h CHB-MIT recordings share window times and labels; a data-only
    fingerprint would refuse every legitimate F3 split.  Same grid + labels, different
    recording name and different scores is not a copy."""
    dev, conf = _dev_confirm()
    f = conf[0]
    lookalike = ec.FoldScores("zz_other", np.clip(f.scores[::-1], 0, 1), f.y, f.window_times,
                              np.char.add("zz_", f.groups))
    assert int(f.y.sum()) == int(lookalike.y.sum())
    ec.cohort_report(conf, select_folds=dev + [lookalike], budgets=(24,), n_boot=0)


# ---- the reviewer's four real-gap survivors --------------------------------------

def test_cohort_latency_counts_the_szcore_detections():
    """Cohort-path latency = mean over the SzCORE detections at the selected thresholds."""
    folds = cohort_het(6, seed=40)
    for f in folds[:3]:                                             # post-ictal-only alarms after each seizure
        for g in set(f.groups):
            m = np.flatnonzero(f.groups == g)
            pos = m[f.y[m] == 1]
            if pos.size:
                f.scores[pos] = 0.02
                f.scores[pos[-1] + 12:pos[-1] + 22] = 0.97
    rep = ec.cohort_report(folds, budgets=(5, 24), n_boot=0)
    subs = sorted(rep["per_subject"])
    tol_only = 0
    for b in ("5", "24"):
        lat = []
        for s in subs:
            r = ec.evaluate(folds, select=[x for x in subs if x != s], report=[s],
                            rule={"kind": "budget", "fa_per_24h": float(b)})["report"]
            lat += r["latencies_causal_s"]
            tol_only += r["sz_detected"] - r["ov_detected"]
        assert rep["endpoints"]["latency_causal_s"][b]["value"] == pytest.approx(np.mean(lat))
    assert tol_only > 0, "fixture must contain tolerance-only detections"


def test_subject_averaged_interval_resamples_report_subjects():
    """F3 design: the subject-averaged replicate equals the aggregate on the materialised
    resample, with report copies kept as distinct subjects (unweighted mean = weighted mean)."""
    dev, conf = _dev_confirm()
    co = _cohort_obj(conf, dev)
    subs = co.subjects
    checked = 0
    for w in co.bootstrap_weights(8, 5):
        ws = np.array([w[subs.index(f.case)] for f in sorted(dev, key=lambda f: f.case)])
        wr = np.array([w[subs.index(f.case)] for f in sorted(conf, key=lambda f: f.case)])
        if wr.max() < 2:
            continue
        dv, a1 = _materialise(dev, ws)
        cf, _ = _materialise(conf, wr)                              # report copies NOT aliased
        r = ec.cohort_report(cf, select_folds=dv, subject_aliases=a1, budgets=(24,), n_boot=0)
        ep = co.endpoints(w, (24,))["24"]
        sa = r["endpoints"]["szcore_subject_averaged"]["24"]
        for k in ("sensitivity", "f1", "fp_per_24h"):
            assert sa[k]["value"] == pytest.approx(ep[f"sa_{k}"], abs=1e-12)
        checked += 1
    assert checked >= 3


def test_compare_refuses_unpaired_selection_folds():
    dev, conf = _dev_confirm()
    f = dev[1]
    moved = ec.FoldScores(f.case, f.scores, np.roll(f.y, 30), f.window_times, f.groups)
    dev_b = [moved if x.case == f.case else x for x in dev]
    with pytest.raises(ValueError, match="not paired"):
        ec.compare(conf, conf, select_folds=(dev, dev_b), budgets=(5,), n_boot=0)


def test_times_are_rebased_before_quantisation():
    """An exactly representable shift of times on a 2**-20 s grid changes nothing; without
    re-basing, quantising absolute times rounds the product t * 1e6 at ~2**31 s."""
    n = 600
    step = round(2.048 * 2 ** 20) / 2 ** 20
    st = np.arange(n) * step
    wt = np.column_stack([st, st + 2 * step])
    s = np.full(n, 0.02)
    y = np.zeros(n, int)
    for a in range(10, n - 20, 13):
        s[a:a + 3 + (a % 4)] = 0.9
        y[a + 1:a + 3] = 1

    def run(D):
        r = _report(ec.FoldScores("c", s, y, wt + D, np.array(["r"] * n)), pp=PLAIN)
        return {k: r[k] for k in ("warning_seconds", "hours", "latencies_causal_s", "latencies_legacy_s")}

    base = run(0.0)
    for D in (2.0 ** 30, 2.0 ** 31, 2.0 ** 32):
        assert run(D) == base


def test_quantisation_rounds_to_the_nearest_microsecond():
    """Every window starts an event, so a 1 us quantisation slip on ANY window start
    shows in the warning time; non-representable shifts must change nothing."""
    n = 2000
    wt = times(n, width=2.0)                                        # contiguous windows
    s = np.where(np.arange(n) % 2 == 0, 0.9, 0.0)                   # every other window alarms
    y = np.zeros(n, int)

    def run(D):
        r = _report(ec.FoldScores("c", s, y, wt + D, np.array(["r"] * n)), pp=PLAIN)
        return r["ov_pred_events"], r["warning_seconds"], r["hours"]

    base = run(0.0)
    assert base[0] == n // 2 and base[1] == 2.0 * (n // 2)
    for D in (0.1, 0.3, 0.7, 100000.1):
        assert run(D) == base


# =============================================================================
# v1.2 final review (research/reviews/evalcore_v1_2/REVIEW.md): the seven
# non-equivalent mutant survivors
# =============================================================================

# ---- Amendment 5.1 / 6.2: the gap rule ----------------------------------------

def test_gap_step_is_the_median_start_difference():
    """Amendment 5.1: the step is the MEDIAN start difference.  4 s windows, 101 steps of
    2 s then 100 of 5 s: the step is 2 s, so every 5 s difference (> 3 s, and a 1 s hole)
    is a gap.  A mean step (3.49 s) would cut nothing."""
    st = np.r_[np.arange(102) * 2.0, 202.0 + np.arange(1, 101) * 5.0]
    d = np.diff(st)
    assert (d == 2.0).sum() == 101 and (d == 5.0).sum() == 100
    n_seg, secs = _segments_and_seconds(np.column_stack([st, st + 4.0]))
    assert n_seg == 101
    assert secs == pytest.approx(206.0 + 100 * 4.0, abs=1e-6 * n_seg)   # holes are not scored


def test_gap_needs_more_than_one_and_a_half_steps():
    """Amendment 5.1: a gap needs a start difference of MORE than 1.5 steps.  1 s windows
    every 2 s (a sparse grid): a 3 s difference is not a gap and its space is scored
    (Amendment 6.2); 3.000001 s is a gap and its 2.000001 s hole is not scored."""
    base = np.arange(100) * 2.0
    st = base.copy()
    st[50:] += 1.0                                                  # one difference of exactly 3 s
    n_seg, secs = _segments_and_seconds(np.column_stack([st, st + 1.0]))
    assert n_seg == 1
    assert secs == pytest.approx(st[-1] + 1.0 - st[0], abs=1e-6)
    st = base.copy()
    st[50:] += 1.000001                                             # 3.000001 s
    n_seg, secs = _segments_and_seconds(np.column_stack([st, st + 1.0]))
    assert n_seg == 2
    assert secs == pytest.approx((st[49] + 1.0 - st[0]) + (st[-1] + 1.0 - st[50]), abs=2e-6)


def test_gap_touch_tolerance_is_one_microsecond():
    """Amendment 5.1: windows that touch are never separated; touching is judged on the
    evaluator's integer time base (1 us).  4 s windows every 2 s: a start 1 us after the
    previous window's end (difference 4.000001 s, above 1.5 steps) touches -> 1 segment;
    a start 0.5 s after it (4.5 s) is a real gap -> 2 segments, and the 0.5 s is not scored."""
    base = np.arange(100) * 2.0
    st = base.copy()
    st[50:] += 2.000001
    n_seg, secs = _segments_and_seconds(np.column_stack([st, st + 4.0]))
    assert n_seg == 1
    assert secs == pytest.approx(st[-1] + 4.0 - st[0], abs=1e-6)
    st = base.copy()
    st[50:] += 2.5
    n_seg, secs = _segments_and_seconds(np.column_stack([st, st + 4.0]))
    assert n_seg == 2
    assert secs == pytest.approx(st[-1] + 4.0 - st[0] - 0.5, abs=2e-6)


# ---- Amendment 6.1: disjoint data on the F3 path --------------------------------

def test_f3_same_name_rescored_copy_of_a_report_recording_is_refused():
    """Amendment 6.1: same window times and labels AND the same recording name is a copy,
    whatever its scores.  A CONFIRM recording re-scored by 1e-9 under another case name
    must not select a threshold.  (Renamed AND re-scored is the stated residual: accepted.)"""
    dev, conf = _dev_confirm()
    f = conf[0]
    g = sorted(set(f.groups))[0]
    m = f.groups == g
    rescored = f.scores[m] + 1e-9
    assert rescored.tobytes() != f.scores[m].tobytes()
    copy = ec.FoldScores("zz_other", rescored, f.y[m], f.window_times[m], f.groups[m])
    assert ec._shared_recordings(conf, [copy]) == [("zz_other", g)]
    with pytest.raises(ec.SelectionLeakError):
        ec.cohort_report(conf, select_folds=dev + [copy], budgets=(24,), n_boot=0)
    renamed = ec.FoldScores("zz_other", rescored, f.y[m], f.window_times[m], np.char.add("zz_", f.groups[m]))
    ec.cohort_report(conf, select_folds=dev + [renamed], budgets=(24,), n_boot=0)


def test_f3_same_times_and_scores_with_different_labels_are_different_data():
    """Amendment 6.1: a match needs window times AND labels.  A recording with a report
    recording's times and scores but different labels (and another name) is accepted;
    with the same labels it is refused (scores branch)."""
    dev, conf = _dev_confirm()
    f = conf[0]
    g = next(g for g in sorted(set(f.groups)) if f.y[f.groups == g].any())
    m = f.groups == g
    names = np.char.add("zz_", f.groups[m])
    relabelled = ec.FoldScores("zz_other", f.scores[m], np.zeros(int(m.sum()), int), f.window_times[m], names)
    assert ec._shared_recordings(conf, [relabelled]) == []
    ec.cohort_report(conf, select_folds=dev + [relabelled], budgets=(24,), n_boot=0)
    same = ec.FoldScores("zz_other", f.scores[m], f.y[m], f.window_times[m], names)
    with pytest.raises(ec.SelectionLeakError):
        ec.cohort_report(conf, select_folds=dev + [same], budgets=(24,), n_boot=0)


# ---- N18: bit-identity with the legacy smoother after a large cumulative sum -----

def test_moving_average_bit_identical_on_small_scores_after_a_large_prefix():
    """The guard keeps the legacy value wherever it is within 1e-9 * max(1, |mean|) of the
    windowed mean.  After 1000 x 0.123457 the cumulative sum is ~123, so the legacy value of
    a 1e-6 score carries ~1e-14 absolute rounding: far within the floored tolerance, far
    outside a purely relative one.  The result must stay bit-identical to the legacy
    smoother (stored 6-decimal score sets have exactly this shape)."""
    x = np.r_[np.full(1000, 0.123457), [0.0, 0.0, 0.0, 1e-6, 0.0, 0.0]]
    legacy3 = moving_average(x, 3)
    exact3 = np.array([x[max(0, i - 1):i + 2].sum() / len(x[max(0, i - 1):i + 2]) for i in range(len(x))])
    assert (legacy3[1000:] != exact3[1000:]).any()                 # the fixture exercises the guard
    for w in (2, 3, 4, 5):
        assert ec._moving_average(x, w).tobytes() == moving_average(x, w).tobytes(), w
