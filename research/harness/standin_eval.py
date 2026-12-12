"""STAND-IN for sdlib.evalcore, same API, used only until the frozen evaluator lands.

Its numbers are NOT official: every evaluation and decision made with it is stored
with standin=1 / provisional=1 and cannot unlock F3. It exists so the harness's
adjudication path can be exercised end to end. Simplifications vs the protocol:
no SzCORE tolerances/merging (an alarm is a run of windows at or above threshold,
a false alarm is a run overlapping no seizure window), raw scores (no smoothing),
and a 120-point threshold grid.
"""
from __future__ import annotations

from collections import namedtuple

import numpy as np

VERSION = "STAND-IN-0 (not the frozen evaluator)"
FoldScores = namedtuple("FoldScores", "case scores y window_times groups")


def load_fold_scores(path, case=None):  # noqa: D401 - same signature as evalcore
    with np.load(path, allow_pickle=False) as z:
        return FoldScores(case or str(z["case"]), np.asarray(z["scores"], float),
                          np.asarray(z["y"]).astype(int), np.asarray(z["window_times"], float),
                          np.asarray(z["groups"]).astype(str))


def _runs(mask):
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return np.where(d == 1)[0], np.where(d == -1)[0]


def _ap(y, s):
    order = np.argsort(-s, kind="mergesort")
    yy = y[order]
    tp = np.cumsum(yy)
    prec = tp / np.arange(1, len(yy) + 1)
    return float(prec[yy == 1].mean()) if yy.sum() else float("nan")


def _auc(y, s):
    from scipy.stats import rankdata
    r = rankdata(s)
    npos, nneg = int(y.sum()), int((1 - y).sum())
    if not npos or not nneg:
        return float("nan")
    return float((r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def _subject_stats(folds, grid, aliases):
    subj = {}
    for f in folds:
        s_id = (aliases or {}).get(f.case, f.case)
        st = subj.setdefault(s_id, {"fa": np.zeros(len(grid)), "det": np.zeros(len(grid)),
                                    "warn": np.zeros(len(grid)), "events": 0, "seconds": 0.0,
                                    "y": [], "s": []})
        st["y"].append(f.y)
        st["s"].append(f.scores)
        for rec in dict.fromkeys(f.groups.tolist()):
            idx = np.where(f.groups == rec)[0]
            idx = idx[np.argsort(f.window_times[idx, 0], kind="stable")]
            y, s, wt = f.y[idx], f.scores[idx], f.window_times[idx]
            st["seconds"] += float(wt[:, 1].max() - wt[:, 0].min())
            es, ee = _runs(y == 1)
            st["events"] += len(es)
            step = float(np.median(np.diff(wt[:, 0]))) if len(wt) > 1 else 0.0
            cy = np.concatenate([[0], np.cumsum(y)])
            for k, th in enumerate(grid):
                a = s >= th
                if not a.any():
                    continue
                as_, ae = _runs(a)
                st["fa"][k] += int(((cy[ae] - cy[as_]) == 0).sum())
                ca = np.concatenate([[0], np.cumsum(a)])
                st["det"][k] += int(((ca[ee] - ca[es]) > 0).sum())
                st["warn"][k] += float(a.sum()) * step
    for st in subj.values():
        y, s = np.concatenate(st.pop("y")), np.concatenate(st.pop("s"))
        st["pr_auc"], st["roc_auc"] = _ap(y, s), _auc(y, s)
    return subj


def _grid(folds):
    alls = np.concatenate([f.scores for f in folds])
    q = np.quantile(alls, np.clip(1 - np.logspace(-6, 0, 120), 0, 1))
    return np.unique(np.concatenate([q, [alls.max() + 1e-9]]))


def _operating(subj, grid, budget):
    """Per subject: index of the lowest threshold whose rate on the OTHER subjects
    is within budget (thresholds chosen on other subjects only)."""
    names = sorted(subj)
    fa = np.array([subj[n]["fa"] for n in names])
    sec = np.array([subj[n]["seconds"] for n in names])
    out = {}
    for i, n in enumerate(names):
        rate = (fa.sum(0) - fa[i]) / max(sec.sum() - sec[i], 1e-9) * 86400.0
        ok = np.where(rate <= budget)[0]
        out[n] = int(ok[0]) if ok.size else len(grid) - 1
    return out


def _report(folds, budgets, aliases, n_boot, seed, grid=None):
    grid = _grid(folds) if grid is None else grid
    subj = _subject_stats(folds, grid, aliases)
    names = sorted(subj)
    rng = np.random.default_rng(seed)
    boots = rng.integers(0, len(names), size=(n_boot, len(names)))
    ev = np.array([subj[n]["events"] for n in names], float)
    out = {"endpoints": {"sens_at_fa24h": {}}, "per_subject": {}, "subjects": names,
           "_det": {}, "_ev": ev}
    for b in budgets:
        op = _operating(subj, grid, b)
        det = np.array([subj[n]["det"][op[n]] for n in names])
        fa = sum(subj[n]["fa"][op[n]] for n in names)
        sec = sum(subj[n]["seconds"] for n in names)
        warn = sum(subj[n]["warn"][op[n]] for n in names)
        bs = det[boots].sum(1) / np.maximum(ev[boots].sum(1), 1)
        out["endpoints"]["sens_at_fa24h"][str(b)] = {
            "value": float(det.sum() / max(ev.sum(), 1)),
            "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "achieved_fa24h": float(fa / sec * 86400.0), "time_in_warning": float(warn / sec)}
        out["_det"][str(b)] = det
    for n in names:
        out["per_subject"][n] = {"pr_auc": subj[n]["pr_auc"], "roc_auc": subj[n]["roc_auc"]}
    out["mean_pr_auc"] = float(np.nanmean([subj[n]["pr_auc"] for n in names]))
    out["mean_roc_auc"] = float(np.nanmean([subj[n]["roc_auc"] for n in names]))
    return out, boots


def _public(rep):
    return {k: v for k, v in rep.items() if not k.startswith("_")}


def cohort_report(folds, *, budgets=(1, 2, 5, 24), postprocess=None, szcore=None,
                  subject_aliases=None, n_boot=2000, seed=0):
    rep, _ = _report(list(folds), budgets, subject_aliases, n_boot, seed)
    rep = _public(rep)
    rep["evaluator"] = {"version": VERSION, "sha256": _self_sha()}
    return rep


def compare(folds_a, folds_b, *, budgets=(1, 2, 5, 24), postprocess=None, szcore=None,
            subject_aliases=None, n_boot=2000, seed=0):
    folds_a, folds_b = list(folds_a), list(folds_b)
    a, boots = _report(folds_a, budgets, subject_aliases, n_boot, seed)
    b, _ = _report(folds_b, budgets, subject_aliases, n_boot, seed)
    if a["subjects"] != b["subjects"]:
        raise ValueError("compare needs the same subjects on both sides")
    out = {"endpoints": {"sens_at_fa24h": {}}, "evaluator": {"version": VERSION, "sha256": _self_sha()}}
    ev = a["_ev"]
    for k in a["_det"]:
        da, db = a["_det"][k], b["_det"][k]
        d = (da.sum() - db.sum()) / max(ev.sum(), 1)
        bs = (da[boots].sum(1) - db[boots].sum(1)) / np.maximum(ev[boots].sum(1), 1)
        out["endpoints"]["sens_at_fa24h"][k] = {
            "delta": float(d), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
    out["per_subject_delta_pr_auc"] = {
        n: a["per_subject"][n]["pr_auc"] - b["per_subject"][n]["pr_auc"] for n in a["subjects"]}
    return out


def _self_sha():
    import hashlib
    with open(__file__, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()
