"""Mutation self-check of the frozen evaluation core.

Applies single-change mutants to a temporary copy of ``sdlib/evalcore.py`` and
runs ``tests/test_evalcore.py`` against each (the test module loads the file
named by ``EVALCORE_UNDER_TEST``).  A mutant is *killed* when the suite fails.
The unmutated copy must pass first.  The repository file is never modified.

Usage:
    .venv/Scripts/python.exe tools/mutate_evalcore.py [--workers 6] [--out outputs/rederived/mutation_results.json]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "sdlib", "evalcore.py")
TESTS = os.path.join(ROOT, "tests", "test_evalcore.py")

# (name, defect it models, exact original text, replacement).  Origin: "v1.0" = the
# builder's original set, "review" = research/reviews/evalcore_v1/mutants_extra.py
# (adapted to the v1.1 text where the code changed), "v1.1" = guards added in v1.1.
MUTANTS = [
    # ---- v1.0: disjointness, subject registry, counting, operating points
    ("overlap-recordings-allowed", "v1.0", "select/report may share recordings",
     "        if shared_recs:\n            raise SelectionLeakError(",
     "        if False:\n            raise SelectionLeakError("),
    ("overlap-subjects-allowed", "v1.0", "select/report may share a subject",
     "        if shared:\n            raise SelectionLeakError(",
     "        if False:\n            raise SelectionLeakError("),
    ("cohort-selects-on-held-out", "v1.0", "held-out subject's rows enter its own selection",
     "            np.fill_diagonal(W, 0.0)                               # every copy of s is excluded",
     "            pass"),
    ("cohort-candidates-include-held-out", "v1.0", "held-out subject's detection levels become candidates",
     "        cand = (W @ self.owner) > 0",
     "        cand = (np.tile(w, (len(self.subjects), 1)) @ self.owner) > 0"),
    ("cohort-selection-uses-held-out-hours", "v1.0", "held-out hours enter the selection-set rate",
     "        sel_span = W @ self.span_us",
     "        sel_span = np.tile(w, (len(self.subjects), 1)) @ self.span_us"),
    ("evaluate-selects-on-report-rows", "v1.0", "threshold chosen on the report rows",
     "        thr, sel_info = _select_on_block(data.block(sel_recs), rule)",
     "        thr, sel_info = _select_on_block(data.block(rep_recs), rule)"),
    ("provenance-not-checked", "v1.0", "a SelectedThreshold is reported on its own rows",
     "            _assert_disjoint(\"subject\" if \"subject\" in (unit, t.unit) else \"recording\",\n"
     "                             prov_subj, t.recordings, rep_subj, rep_keys)",
     "            pass"),
    ("alias-map-dropped", "v1.0", "chb21 treated as a different subject from chb01",
     "    aliases = dict(DEFAULT_SUBJECT_ALIASES) if subject_aliases is None else {",
     "    aliases = {} if subject_aliases is None else {"),
    ("bootstrap-off-by-one", "v1.0", "last subject can never be resampled",
     "    picks = rng.integers(0, n_subjects, size=(n_boot, n_subjects))",
     "    picks = rng.integers(0, n_subjects - 1, size=(n_boot, n_subjects))"),
    ("f1-nan-on-zero-detection", "v1.0", "F1 NaN (not 0) when seizures exist and none detected",
     "    if det == 0 or units == 0:\n        return 0.0",
     "    if det == 0 or units == 0:\n        return float(\"nan\")"),
    ("macro-f1-drops-zero-detection", "v1.0", "macro F1 averages only detected subjects",
     "            wf = wr * has_sz", "            wf = wr * (f1 > 0)"),
    ("micro-f1-nan-when-nothing-detected", "v1.0", "pooled F1 NaN when nothing is detected",
     "if (micro_p + micro_r) > 0 else (0.0 if tot_true > 0 else float(\"nan\")))",
     "if (micro_p + micro_r) > 0 else float(\"nan\"))"),
    ("latency-from-event-start", "v1.0", "causal latency measured from the event start",
     "                c.lat_causal = np.maximum(0, alarm[p2] - self.ts[sd]) / _US",
     "                c.lat_causal = np.maximum(0, es[p2] - self.ts[sd]) / _US"),
    ("alarm-ignores-smoothing-lookahead", "v1.0", "alarm time ignores the centred-smoothing look-ahead",
     "            look = np.minimum(np.arange(self.n) + right, self.rec_last[self.rec])",
     "            look = np.minimum(np.arange(self.n) + 0, self.rec_last[self.rec])"),
    ("alarm-ignores-min-duration", "v1.0", "alarm raised at the first gated window, before min duration",
     "        ok_pos = np.flatnonzero((self.end[act_idx] - es[ev_of_k]) >= self.min_us)",
     "        ok_pos = np.arange(act_idx.size)"),
    ("raw-candidates", "v1.0", "exact search uses raw positive scores as candidates",
     "    elif isinstance(candidates, str):\n        cand = None",
     "    elif isinstance(candidates, str):\n        cand = np.unique(blk.positive_raw_scores())"),
    ("budget-strict-evaluate", "v1.0", "'<' instead of '<=' at a budget (single entry point)",
     "    return n_fa * _DAY_US <= budget * span_us", "    return n_fa * _DAY_US < budget * span_us"),
    ("budget-strict-cohort", "v1.0", "'<' instead of '<=' at a budget (cohort path)",
     "        feas = cand & (sel_fa * _DAY_US <= budget * sel_span[:, None])",
     "        feas = cand & (sel_fa * _DAY_US < budget * sel_span[:, None])"),
    ("budget-uses-any-overlap-fa", "v1.0", "budget counted in any-overlap false alarms (cohort)",
     "        sel_fa = W @ self.M[\"sz_fa\"]", "        sel_fa = W @ self.M[\"ov_fa\"]"),
    ("budget-uses-any-overlap-fa-evaluate", "v1.0", "budget counted in any-overlap false alarms (entry point)",
     "        fa = c.sz_fa if metric == \"szcore\" else c.ov_fa\n"
     "        det = c.sz_det if metric == \"szcore\" else c.ov_det\n        if _within_budget(",
     "        fa = c.ov_fa\n        det = c.sz_det if metric == \"szcore\" else c.ov_det\n        if _within_budget("),
    ("budget-picks-highest-feasible", "v1.0", "most conservative feasible threshold instead of max sensitivity",
     "        top = feas & (sel_det == best[:, None])", "        top = feas"),
    ("detection-level-one-step-high", "v1.0", "detection level off by one candidate",
     "                    out[j_glob] = vals[lo]",
     "                    out[j_glob] = vals[min(lo + 1, vals.size - 1)]"),
    ("sensitivity-target-strict", "v1.0", "'>' instead of '>=' for the sensitivity target",
     "        if m / n >= target:", "        if m / n > target:"),
    ("legacy-fallback-order", "v1.0", "legacy fallback prefers lower sensitivity on ties",
     "        key = (fa, -(det / n), -t)", "        key = (fa, (det / n), -t)"),
    ("szcore-split-disabled", "v1.0", "long alarms charged one false alarm",
     "                long_g = np.flatnonzero((ge - gs) > split)",
     "                long_g = np.zeros(0, dtype=np.int64)"),
    ("szcore-merge-inclusive", "v1.0", "SzCORE merge gap '<=' instead of '<'",
     "((es[1:] - ee[:-1]) < self.szgap_us)", "((es[1:] - ee[:-1]) <= self.szgap_us)"),
    ("szcore-no-postictal-tolerance", "v1.0", "post-ictal tolerance dropped",
     "                    hi_t = te + post", "                    hi_t = te"),
    ("any-overlap-touching-counts", "v1.0", "zero-length contact counted as overlap",
     "            hit = lo < hi", "            hit = lo <= hi"),
    ("smoothing-trailing", "v1.0", "moving average trailing instead of centred",
     "    left = window // 2\n    right = window - 1 - left",
     "    left = window - 1\n    right = window - 1 - left"),
    ("gate-wrong-order-statistic", "v1.0", "gate uses the (k+1)-th largest trailing value",
     "    return np.sort(view, axis=1)[:, n - k].copy()",
     "    return np.sort(view, axis=1)[:, max(n - k - 1, 0)].copy()"),
    ("annotations-bridged-with-alarm-gap", "v1.0", "annotated seizures merged with the alarm merge gap",
     "f_loc, l_loc = _runs(pos, r.start, r.end, 0, None)",
     "f_loc, l_loc = _runs(pos, r.start, r.end, self.gap_us, None)"),
    ("nonfinite-accepted", "v1.0/F01", "non-finite scores accepted",
     "    bad = ~np.isfinite(scores)\n", "    bad = np.zeros(np.shape(scores), dtype=bool)\n"),
    # ---- review (mutants_extra.py): bootstrap, intervals, guards
    ("bootstrap-excludes-one-copy", "review", "a resampled subject's other copies stay in its own selection",
     "            np.fill_diagonal(W, 0.0)                               # every copy of s is excluded",
     "            np.fill_diagonal(W, np.maximum(w - 1.0, 0.0))"),
    ("bootstrap-selection-ignores-multiplicity", "review", "re-selection ignores how often a subject was drawn",
     "            W = np.tile(w, (S, 1))\n", "            W = np.tile((w > 0).astype(float), (S, 1))\n"),
    ("bootstrap-unweighted-event-denominator", "review", "resampled sensitivity divides by the original event total",
     "        tot_true = float(wr @ self.n_true)", "        tot_true = float((self.n_true * self.is_rep).sum())"),
    ("bootstrap-unweighted-hours", "review", "resampled FA/24h and time-in-warning divide by the original hours",
     "        tot_sec = float(wr @ self.seconds)", "        tot_sec = float((self.seconds * self.is_rep).sum())"),
    ("ci-level-90", "review", "a 90 % interval labelled 95 %", "CI_LEVEL = 0.95", "CI_LEVEL = 0.90"),
    ("pr-auc-mean-ignores-resample", "review", "mean PR-AUC is not resampled",
     "out[\"pr_auc_mean\"] = float(wr[okp] @ self.pr_auc[okp] / wr[okp].sum()) if okp.any() else float(\"nan\")",
     "out[\"pr_auc_mean\"] = float(np.mean(self.pr_auc[okp])) if okp.any() else float(\"nan\")"),
    ("f1-recall-from-true-alarm-units", "review", "F1 recall = true-alarm units / seizures",
     "    p, r = ta / units, det / n_true", "    p, r = ta / units, ta / n_true"),
    ("macro-f1-counts-seizure-free-subjects", "review", "seizure-free subjects in the macro-F1 denominator",
     "            wf = wr * has_sz", "            wf = wr * 1.0"),
    ("szcore-split-inclusive", "review", "a unit of exactly 300 s is split",
     "                while end - cur > split:", "                while end - cur >= split:"),
    ("szcore-merge-across-recordings", "review", "SzCORE 90 s merge joins events of different segments",
     "            link = (rv[1:] == rv[:-1]) & (", "            link = (rv[1:] == rv[1:]) & ("),
    ("alarm-lookahead-crosses-recordings", "review", "causal look-ahead clipped at the block end",
     "            look = np.minimum(np.arange(self.n) + right, self.rec_last[self.rec])",
     "            look = np.minimum(np.arange(self.n) + right, self.n - 1)"),
    ("latency-first-event-left", "review", "legacy latency taken from the event before the matching one",
     "                p = np.searchsorted(hi, det_idx, side=\"right\")",
     "                p = np.searchsorted(hi, det_idx, side=\"left\")"),
    ("provenance-checked-at-report-unit", "review", "a subject-level SelectedThreshold checked only by recording",
     "            _assert_disjoint(\"subject\" if \"subject\" in (unit, t.unit) else \"recording\",",
     "            _assert_disjoint(unit,"),
    ("compare-skips-pairing-check", "review (adapted to F04)", "compare pairs arms with different data",
     "    if diff:\n        raise ValueError(", "    if False:\n        raise ValueError("),
    ("windows-not-sorted", "review", "windows assumed already in time order",
     "    order = np.argsort(wt[:, 0], kind=\"stable\")", "    order = np.arange(wt.shape[0])"),
    ("zero-length-windows-accepted", "review", "windows with end == start accepted",
     "        if (wt[:, 1] <= wt[:, 0]).any():", "        if (wt[:, 1] < wt[:, 0]).any():"),
    ("selection-feasible-always-true", "review", "per-subject 'selection_feasible' always true",
     "\"selection_feasible\": j < co.U.size,", "\"selection_feasible\": j <= co.U.size,"),
    ("alias-chain-allowed", "review", "alias chains accepted silently",
     "            raise ValueError(f\"alias chain {src} -> {dst} -> {aliases[dst]} is not allowed\")",
     "            pass"),
    ("cohort-matrix-stops-at-max", "review", "cohort counts zeroed AT a subject's maximal activation",
     "                if t > b.act_max:", "                if t >= b.act_max:"),
    ("ci-nan-as-zero", "review", "undefined replicates counted as 0",
     "    v = v[np.isfinite(v)]", "    v = np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)"),
    # ---- v1.1 fixes
    ("provenance-ignores-report-alias-map", "v1.1/F03", "provenance compared under the selection's alias map",
     "            prov_subj = frozenset(t.subjects) | frozenset(\n"
     "                aliases.get(case, case) for case, _ in t.recordings)",
     "            prov_subj = frozenset(t.subjects)"),
    ("gaps-not-split", "v1.1/F06", "a time gap inside a recording is bridged and counted as scored",
     "        cuts = np.flatnonzero(gap) + 1",
     "        cuts = np.zeros(0, dtype=np.int64)"),
    ("time-truncated-not-rounded", "v1.1/F05", "times truncated to us, so a float shift changes durations",
     "    s_us = np.rint((wt[:, 0] - r0) * _US).astype(np.int64)",
     "    s_us = ((wt[:, 0] - r0) * _US).astype(np.int64)"),
    ("selection-cohort-uses-report-subjects", "v1.1/F13", "F3 thresholds selected on all subjects incl. CONFIRM",
     "            W = np.tile(w * self.is_sel, (S, 1))", "            W = np.tile(w, (S, 1))"),
    ("selection-cohort-overlap-allowed", "v1.1/F13", "a subject in both the select and report cohorts",
     "        if sel_subj & rep_subj:\n            raise SelectionLeakError(",
     "        if False:\n            raise SelectionLeakError("),
    ("joint-bootstrap-select-not-resampled", "v1.1/F13", "F3 interval ignores selection-set variability",
     "            out[b, si] = np.bincount(rng.integers(0, si.size, si.size), minlength=si.size)",
     "            out[b, si] = 1.0"),
    ("reference-precision-zero-filled", "v1.1/F07", "subject precision 0 instead of undefined with no alarms",
     "        prec = tp / (tp + fp) if (tp + fp) > 0 else float(\"nan\")",
     "        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0"),
    ("reference-f1-ignores-misses", "v1.1/F08", "reference F1 without false negatives",
     "        f1 = 2 * tp / (2 * tp + fp + (n_true - tp))", "        f1 = 2 * tp / (2 * tp + fp)"),
    ("subject-averaged-fp-excludes-seizure-free", "v1.1/F07", "seizure-free subjects left out of FP/24h",
     "(3, \"fp_per_24h\", np.ones_like(has_sz))", "(3, \"fp_per_24h\", has_sz)"),
    ("latency-over-any-overlap-detections", "v1.1/F09", "latency over a different population than sensitivity",
     "            sd = np.flatnonzero(sz_detected)", "            sd = np.flatnonzero(sz_detected & ov_detected)"),
    ("budget-keys-type-dependent", "v1.1/F12", "endpoint keys depend on the budget's number type",
     "    return str(int(b)) if b.is_integer() else repr(b)", "    return repr(b)"),
    ("duplicate-budgets-accepted", "v1.1/F12", "the same budget accepted twice",
     "    if len(set(keys)) != len(keys):", "    if False:"),
    ("hash-not-line-ending-normalised", "v1.1/F14", "evaluator id depends on the checkout's line endings",
     "            \"sha256\": hashlib.sha256(raw.replace(b\"\\r\\n\", b\"\\n\")).hexdigest(),",
     "            \"sha256\": hashlib.sha256(raw).hexdigest(),"),
    ("one-subject-cohort-accepted", "v1.1/F11", "leave-one-out with nobody to select on",
     "        if self.loso and self.is_rep.sum() < 2:", "        if False:"),
    ("ci-min-subjects-ignored", "v1.1/F11", "an interval reported for a 1-2 subject cohort",
     "    elif n_subjects is not None and n_subjects < CI_MIN_SUBJECTS:", "    elif False:"),
    # ---- v1.2 fixes (Amendment 5, review N17-N19)
    ("gap-step-is-minimum", "v1.2/N17", "step estimated as the smallest start difference (v1.1 defect)",
     "        step = float(np.median(d))", "        step = float(d.min())"),
    ("gap-ignores-touching", "v1.2/N17", "touching/overlapping windows separated when the step jumps",
     "        gap = (d > GAP_FACTOR * step) & ((s_us[1:] - e_us[:-1]) > _TOUCH_TOL_US)",
     "        gap = (d > GAP_FACTOR * step)"),
    ("gap-factor-one", "v1.2/N17", "any start difference above one step is a gap",
     "GAP_FACTOR = 1.5", "GAP_FACTOR = 1.0"),
    ("f3-data-copy-accepted", "v1.2/N19", "a renamed copy of report data accepted in select_folds",
     "            if shared:\n                raise SelectionLeakError(\n                    f\"select_folds contain",
     "            if False:\n                raise SelectionLeakError(\n                    f\"select_folds contain"),
    ("f3-copy-by-name-only", "v1.2/N19", "a copy with a renamed recording but identical scores accepted",
     "            if (data, name) in by_name or (data, sc) in by_scores]",
     "            if (data, name) in by_name]"),
    ("f3-copy-by-data-only", "v1.2/N19", "different recordings with the same grid and labels refused",
     "            if (data, name) in by_name or (data, sc) in by_scores]",
     "            if data in {d for d, _ in by_name}]"),
    ("smoother-global-cumsum", "v1.2/N18", "smoothing from the unguarded global cumulative sum",
     "    return np.where(agree, legacy, local)", "    return legacy"),
    ("smoother-guard-too-loose", "v1.2/N18", "legacy value kept even when far from the windowed mean",
     "SMOOTHING_REL_TOL = 1e-9", "SMOOTHING_REL_TOL = 1e3"),
    ("smoother-windowed-only", "v1.2/N18", "legacy rounding at exact ties lost (historical gates move)",
     "    return np.where(agree, legacy, local)", "    return local"),
    # ---- the re-review's 20 new mutants (research/reviews/evalcore_v1_1/mutants_extra.py)
    ("selcohort-report-subjects-select", "review-v1.1", "F3: report (CONFIRM) subjects take part in selection",
     "            W = np.tile(w * self.is_sel, (S, 1))                   # the select cohort only",
     "            W = np.tile(w, (S, 1))                   # the select cohort only"),
    ("selcohort-report-levels-are-candidates", "review-v1.1", "F3: report subjects' detection levels become candidates",
     "        self.levels = [b.levels(\"szcore\") if self.is_sel[i] else np.zeros(0)",
     "        self.levels = [b.levels(\"szcore\") if True else np.zeros(0)",
     "EQUIVALENT: the candidate mask is W @ owner with W = w * is_sel, so a report-only level "
     "is never a candidate; it only adds columns (thresholds) that no selection can choose"),
    ("selcohort-report-not-resampled", "review-v1.1", "F3: CONFIRM subjects not resampled in the joint bootstrap",
     "            out[b, ri] = np.bincount(rng.integers(0, ri.size, ri.size), minlength=ri.size)",
     "            out[b, ri] = 1.0"),
    ("selcohort-select-not-resampled", "review-v1.1", "F3: DEV subjects not resampled",
     "            out[b, si] = np.bincount(rng.integers(0, si.size, si.size), minlength=si.size)",
     "            out[b, si] = 1.0"),
    ("selcohort-overlap-allowed", "review-v1.1", "F3: a subject in both select and report folds accepted",
     "        if sel_subj & rep_subj:", "        if False:"),
    ("compare-selection-folds-unpaired", "review-v1.1", "compare's two selection-fold sets need not be paired",
     "        _assert_paired(sel_a, sel_b, \"selection folds\")", "        pass"),
    ("gap-split-disabled", "review-v1.1 (adapted to v1.2 text)", "recordings are never split at time gaps",
     "        cuts = np.flatnonzero(gap) + 1", "        cuts = np.zeros(0, dtype=np.int64)"),
    ("no-rebase-absolute-us", "review-v1.1", "integer microseconds taken from absolute times (no re-basing)",
     "    r0 = wt[0, 0]\n", "    r0 = 0.0\n"),
    ("latency-closing-event-right", "review-v1.1", "SzCORE latency taken from the event after the touching one",
     "                p2 = np.searchsorted(lv, self.RE[sd], side=\"left\")",
     "                p2 = np.searchsorted(lv, self.RE[sd], side=\"right\")"),
    ("latency-population-any-overlap", "review-v1.1", "cohort latency reverts to the any-overlap population",
     "(\"latc_sum\", float(np.sum(c.lat_causal))), (\"latc_n\", c.lat_causal.size),",
     "(\"latc_sum\", float(np.sum(c.lat_causal_ov))), (\"latc_n\", c.lat_causal_ov.size),"),
    ("tiebreak-lowest-cohort", "review-v1.1", "cohort tie-break picks the lowest max-sensitivity threshold",
     "        j = np.where(has, J1 - 1 - np.argmax(top[:, ::-1], axis=1), self.U.size)",
     "        j = np.where(has, np.argmax(top, axis=1), self.U.size)",
     "EQUIVALENT: candidates are detection levels; a lower candidate always detects at least "
     "the event whose level it is, so selection sensitivity is strictly monotone across "
     "candidates and the set of max-sensitivity candidates has exactly one element"),
    ("tiebreak-lowest-evaluate", "review-v1.1", "single entry point tie-break picks the lowest threshold",
     "(det == best[0] and t > best[1])", "(det == best[0] and t < best[1])",
     "EQUIVALENT: same argument as tiebreak-lowest-cohort (no two candidates share a sensitivity)"),
    ("sa-f1-drops-fn", "review-v1.1", "subject-averaged F1 ignores missed seizures",
     "        f1 = 2 * tp / (2 * tp + fp + (n_true - tp))", "        f1 = 2 * tp / max(2 * tp + fp, 1)"),
    ("sa-fp-excludes-seizure-free", "review-v1.1", "seizure-free subjects dropped from subject-averaged FP/24h",
     "(3, \"fp_per_24h\", np.ones_like(has_sz))", "(3, \"fp_per_24h\", has_sz)"),
    ("sa-not-resampled", "review-v1.1", "subject-averaged aggregate ignores bootstrap weights",
     "                sa[name] = float(wr[ok] @ v[ok] / wr[ok].sum()) if ok.any() else float(\"nan\")",
     "                sa[name] = float(np.mean(v[ok])) if ok.any() else float(\"nan\")"),
    ("ci-undefined-fraction-50", "review-v1.1", "intervals reported with up to 50 % undefined replicates",
     "CI_MAX_UNDEFINED_FRACTION = 0.05", "CI_MAX_UNDEFINED_FRACTION = 0.5"),
    ("fingerprint-ignores-labels", "review-v1.1", "compare pairing ignores where the labels are",
     "        h.update(np.ascontiguousarray(f.y[order]).tobytes())", "        pass"),
    ("provenance-ignores-cases", "review-v1.1", "provenance re-resolution under the report alias map dropped",
     "            prov_subj = frozenset(t.subjects) | frozenset(\n                aliases.get(case, case) for case, _ in t.recordings)",
     "            prov_subj = frozenset(t.subjects)"),
    ("finite-check-removed-in-data", "review-v1.1", "the _Data-level finite check removed",
     "            _check_finite(f.case, f.scores, f.groups)     # also catches scores changed after construction",
     "            pass",
     "EQUIVALENT: _segments calls _check_finite on every recording's scores, so a non-finite "
     "score changed after construction is still refused at preparation"),
    ("hash-raw-bytes", "review-v1.1", "evaluator id over raw bytes again",
     "            \"sha256\": hashlib.sha256(raw.replace(b\"\\r\\n\", b\"\\n\")).hexdigest(),",
     "            \"sha256\": hashlib.sha256(raw).hexdigest(),"),
]


def run_suite(path, timeout=600):
    env = dict(os.environ, EVALCORE_UNDER_TEST=path, PYTHONDONTWRITEBYTECODE="1")
    t0 = time.perf_counter()
    try:
        p = subprocess.run([sys.executable, "-m", "pytest", TESTS, "-x", "-q", "-p", "no:cacheprovider"],
                           cwd=ROOT, env=env, capture_output=True, text=True, timeout=timeout)
        out, rc = p.stdout + p.stderr, p.returncode
    except subprocess.TimeoutExpired:
        out, rc = "TIMEOUT", -1
    failed = re.findall(r"FAILED (\S+)", out)
    errored = re.findall(r"ERROR (\S+)", out)
    return {"returncode": rc, "seconds": time.perf_counter() - t0,
            "first_failure": (failed or errored or [out.strip().splitlines()[-1] if out.strip() else ""])[0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default=os.path.join(ROOT, "outputs", "rederived", "mutation_results.json"))
    args = ap.parse_args()
    with open(SRC, encoding="utf-8") as fh:
        src = fh.read()
    tmp = tempfile.mkdtemp(prefix="evalcore_mut_")
    base = os.path.join(tmp, "evalcore_baseline.py")
    with open(base, "w", encoding="utf-8") as fh:
        fh.write(src)
    b = run_suite(base)
    print(f"baseline (unmutated copy): returncode {b['returncode']} in {b['seconds']:.1f} s", flush=True)
    if b["returncode"] != 0:
        sys.exit(f"the unmutated copy fails the suite: {b['first_failure']}")
    jobs = []
    equivalent = {}
    for i, (name, origin, defect, old, new, *eq) in enumerate(MUTANTS):
        if eq:
            equivalent[name] = eq[0]
        n = src.count(old)
        if n != 1:
            sys.exit(f"mutant {name}: original text found {n} times (must be exactly once)")
        path = os.path.join(tmp, f"evalcore_m{i:02d}.py")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(src.replace(old, new))
        jobs.append((name, f"[{origin}] {defect}", path))
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        results = list(ex.map(lambda j: (j[0], j[1], run_suite(j[2])), jobs))
    rows = []
    for name, defect, r in results:
        killed = r["returncode"] != 0
        row = {"mutant": name, "models": defect, "killed": killed, "killed_by": r["first_failure"],
               "seconds": round(r["seconds"], 1)}
        if name in equivalent:
            row["equivalent"] = equivalent[name]
        rows.append(row)
        tag = "KILLED " if killed else ("EQUIV.  " if name in equivalent else "SURVIVED")
        print(f"{tag} {name:40s} {r['first_failure'] if killed else row.get('equivalent', '')}", flush=True)
    scored = [r for r in rows if "equivalent" not in r]
    n_k = sum(r["killed"] for r in scored)
    out = {"source_sha256": __import__("hashlib").sha256(src.encode("utf-8")).hexdigest(),
           "n_mutants": len(scored), "n_killed": n_k,
           "survivors": [r["mutant"] for r in scored if not r["killed"]],
           "n_equivalent": len(rows) - len(scored),
           "equivalent_killed_anyway": [r["mutant"] for r in rows if "equivalent" in r and r["killed"]],
           "baseline_seconds": round(b["seconds"], 1), "mutants": rows}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print(f"mutation score: {n_k}/{len(scored)} killed (excluding {len(rows) - len(scored)} equivalent "
          f"mutants); survivors: {out['survivors']}")


if __name__ == "__main__":
    main()
