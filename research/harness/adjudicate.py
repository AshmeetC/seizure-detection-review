"""Evaluator adapter, deterministic promotion/rejection rules, Pareto frontier.

Official numbers come only from sdlib/evalcore.py in the MAIN checkout, called
here on the harness-assembled score artifacts. Each evaluation stores the
evaluator's sha256; comparisons across different evaluator hashes are refused.
"""
from __future__ import annotations

import importlib
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import contracts, core, registry
from .core import HarnessError
from .execute import fold_score_files, run_id_for

REQUIRED_GATES = ("static_firewall", "determinism", "negative_control", "causality",
                  "resource_limits")


class EvaluatorMissing(HarnessError):
    pass


# --------------------------------------------------------------------------- #
# The one adapter to the evaluator
# --------------------------------------------------------------------------- #
def get_evaluator(allow_standin: bool = False):
    """Return (module, sha256, version, is_standin)."""
    p = core.evaluator_path()
    frozen = registry.query("SELECT payload_json FROM events WHERE kind='evaluator_frozen' "
                            "ORDER BY id DESC LIMIT 1")
    if frozen:
        want = json.loads(frozen[0]["payload_json"])["sha256"]
        have = core.evaluator_sha()
        if have != want:
            raise HarnessError(f"evaluator frozen at {want[:12]} but sdlib/evalcore.py hashes to "
                               f"{have[:12]}; refusing to evaluate")
    if p.exists():
        root = str(core.main_root())
        if root not in sys.path:
            sys.path.insert(0, root)
        mod = importlib.import_module("sdlib.evalcore")
        if Path(mod.__file__).resolve() != p.resolve():
            raise HarnessError(f"sdlib.evalcore imported from {mod.__file__}, not the main checkout")
        version = (getattr(mod, "EVALUATOR_VERSION", None) or getattr(mod, "__version__", None)
                   or getattr(mod, "VERSION", "unversioned"))
        return mod, core.evaluator_sha(), str(version), False
    if allow_standin:
        from . import standin_eval as mod
        return mod, core.sha256_lf(mod.__file__), mod.VERSION, True
    raise EvaluatorMissing("sdlib/evalcore.py is not on disk; task left awaiting_eval "
                           "(re-run `adjudicate <task>` once it lands, or pass --stand-in)")


def eval_kwargs() -> Dict:
    P = core.protocol()
    ep = P["endpoints"]
    budgets = tuple(sorted(set(ep["secondary_budgets"]) | {ep["primary"]["budget"]}))
    return {"budgets": budgets, "subject_aliases": dict(P["split"]["subject_aliases"]),
            "n_boot": int(ep["bootstrap"]["n"]), "seed": int(ep["bootstrap"]["seed"])}


def _endpoint(rep: Dict, budget) -> Dict:
    d = rep["endpoints"]["sens_at_fa24h"]
    return d.get(str(budget), d.get(budget))


def _check_report_sha(rep: Dict, sha: str) -> None:
    """The report's LF-normalised sha256 must equal the harness's (amendment 3.7)."""
    rsha = (rep.get("evaluator") or {}).get("sha256")
    if rsha and rsha != sha:
        raise HarnessError(f"evaluator reports sha {rsha[:12]} but its LF-normalised source "
                           f"hashes to {sha[:12]}")


def _folds(ev, run) -> List:
    files = fold_score_files(run)
    if not files:
        raise HarnessError(f"{run['id']}: no score artifacts")
    # case from the file name: chb21's scores live in the chb01 fold directory
    return [ev.load_fold_scores(str(p), case=p.name.split(".")[0]) for p in files]


def _store(run: Dict, kind: str, rep: Dict, sha: str) -> Dict:
    """Full report to the run directory; the registry keeps it minus the long curve."""
    path = Path(run["artifact_dir"]) / f"evaluation_{kind}_{sha[:12]}.json"
    path.write_text(json.dumps(rep, indent=1, default=registry._np_default))
    slim = {k: v for k, v in rep.items() if k != "curve"}
    slim["full_report"] = str(path)
    return slim


def f2_selection_run(run: Dict) -> Dict:
    """Amendment 3.1: a CONFIRM run's thresholds come from the SAME code hash's
    complete F2 (DEV) run. Refuses if that run is missing or incomplete."""
    sel_id = run_id_for(run["candidate_name"], run["candidate_sha"], "F2", "main", run["seed"])
    sel = registry.get_run(sel_id)
    if not sel or sel["status"] != "done":
        raise HarnessError(f"F3 refused: {sel_id} (the selection set for {run['id']}) is "
                           "missing or incomplete; CONFIRM subjects never select thresholds")
    ok = {f["subject"] for f in registry.folds_of(sel_id) if f["status"] == "ok"}
    missing = set(core.fold_subjects("F2")) - ok
    if missing:
        raise HarnessError(f"F3 refused: F2 selection run lacks folds {sorted(missing)}")
    return sel


def _selection(ev, run) -> Optional[List]:
    """select_folds for this run: the F2 DEV scores at F3, None (leave-one-subject-out) else.
    A fold set containing a CONFIRM subject is never scored without a selection set."""
    confirm = set(core.protocol()["split"]["confirm_subjects"])
    if run["fidelity"] == "F3":
        return _folds(ev, f2_selection_run(run))
    subjects = {core.subject_of(p.name.split(".")[0]) for p in fold_score_files(run)}
    if subjects & confirm:
        raise HarnessError(f"{run['id']}: CONFIRM subjects {sorted(subjects & confirm)} can be "
                           "scored only at F3 with DEV-selected thresholds")
    return None


def evaluate_run(run_id: str, allow_standin: bool = False) -> Dict:
    run = registry.get_run(run_id)
    if not run or run["status"] != "done":
        raise HarnessError(f"{run_id}: not a completed run")
    ev, sha, ver, standin = get_evaluator(allow_standin)
    prev = registry.latest_evaluation(run_id)
    if prev and prev["evaluator_sha"] == sha:
        return prev
    select = _selection(ev, run)
    kw = dict(eval_kwargs(), **({"select_folds": select} if select is not None else {}))
    rep = ev.cohort_report(_folds(ev, run), **kw)
    if select is not None:
        rep["selection_run"] = f2_selection_run(run)["id"]
    _check_report_sha(rep, sha)
    registry.add_evaluation(run_id, "cohort", _store(run, "cohort", rep, sha), sha, ver, standin,
                            adaptation=run.get("adaptation"))
    return registry.latest_evaluation(run_id)


def compare_runs(cand_id: str, ref_id: str, allow_standin: bool = False) -> Dict:
    ev, sha, ver, standin = get_evaluator(allow_standin)
    ea, eb = evaluate_run(cand_id, allow_standin), evaluate_run(ref_id, allow_standin)
    shas = {ea["evaluator_sha"], eb["evaluator_sha"], sha}
    if len(shas) != 1:
        raise HarnessError(f"refusing to compare evaluations made with different evaluator "
                           f"hashes: {sorted(s[:12] for s in shas)}")
    ra, rb = registry.get_run(cand_id), registry.get_run(ref_id)
    sa, sb = _selection(ev, ra), _selection(ev, rb)
    if (sa is None) != (sb is None):
        raise HarnessError("compare needs both runs at the same level")
    kw = dict(eval_kwargs(), **({"select_folds": (sa, sb)} if sa is not None else {}))
    rep = ev.compare(_folds(ev, ra), _folds(ev, rb), **kw)
    _check_report_sha(rep, sha)
    run = registry.get_run(cand_id)
    registry.add_evaluation(cand_id, "compare", _store(run, f"compare_vs_{ref_id.split('@')[0]}", rep, sha),
                            sha, ver, standin, other_run_id=ref_id, adaptation=run.get("adaptation"))
    return rep


# --------------------------------------------------------------------------- #
# Rules (pure; tested against protocol.json)
# --------------------------------------------------------------------------- #
def decide(fidelity: str, *, gates: Dict[str, Dict], run_ok: bool, is_reference: bool = False,
           delta: Optional[float] = None, ci: Optional[Tuple[float, float]] = None,
           cost_ratio: Optional[float] = None, per_subject_pr: Optional[Dict] = None,
           prior_returns: int = 0, P: Optional[Dict] = None) -> Tuple[str, str, Dict]:
    """Return (decision, rule, flags). Decisions: promote | hold | return | closed |
    reported | baseline. `return` = rejected, one bounded correction allowed;
    `closed` = rejected after the correction budget is spent. The reference gets
    `baseline` or, when a gate fails, `baseline_invalid` (never counted as a rejection)."""
    P = P or core.protocol()
    pr = P["promotion"]

    def reject(rule):
        return ("return" if prior_returns < pr["max_corrections"] else "closed"), rule, {}

    if is_reference:   # the reference is never rejected/closed; a failure is flagged for the director
        reject = lambda rule: ("baseline_invalid", rule, {})  # noqa: E731
    if not run_ok:
        return reject("run incomplete (a fold failed or was killed)")
    missing = [g for g in REQUIRED_GATES if g not in gates]
    failed = [g for g, d in gates.items() if not d["passed"]]
    if missing:
        raise HarnessError(f"gates not run: {missing}")
    if failed:
        return reject("validity gate failed: " + ", ".join(sorted(failed)))
    if is_reference:
        return "baseline", "reference re-run through the harness; gates pass", {}
    if fidelity == "F0":
        return "promote", "F0: all validity gates pass", {}
    if fidelity == "F3":
        return "reported", "F3: reported as measured; no selection", {}
    if delta is None:
        raise HarnessError("delta against the reference is required at F1/F2")
    if fidelity == "F1":
        r = pr["F1"]
        if delta >= r["promote_delta_min"]:
            return "promote", f"F1: delta {delta:+.3f} >= {r['promote_delta_min']}", {}
        if (cost_ratio is not None and cost_ratio <= r["cheap_cost_ratio_max"]
                and delta >= r["cheap_delta_min"]):
            return "promote", (f"F1: cheap (cost ratio {cost_ratio:.2f} <= "
                               f"{r['cheap_cost_ratio_max']}) and delta {delta:+.3f} >= "
                               f"{r['cheap_delta_min']}"), {"cheap": True}
        if delta < r["reject_delta_below"]:
            return reject(f"F1: delta {delta:+.3f} < {r['reject_delta_below']}")
        return "hold", f"F1: delta {delta:+.3f} in [{r['reject_delta_below']}, {r['promote_delta_min']}) and not cheap", {}
    if fidelity == "F2":
        r = pr["F2"]
        harm = sorted(s for s, d in (per_subject_pr or {}).items()
                      if d is not None and np.isfinite(d) and d < -pr["harm_flag_pr_auc_drop"])
        flags = {"harm_flag": harm} if harm else {}
        if ci is not None and ci[0] > 0:
            return "promote", f"F2: delta CI [{ci[0]:+.3f}, {ci[1]:+.3f}] excludes zero (positive)", flags
        if (delta >= r["noninferior_delta_min"] and cost_ratio is not None
                and cost_ratio <= r["noninferior_cost_ratio_max"]):
            return "promote", (f"F2: non-inferior (delta {delta:+.3f} >= {r['noninferior_delta_min']}) "
                               f"and cost ratio {cost_ratio:.2f} <= {r['noninferior_cost_ratio_max']}"), flags
        return "hold", "F2: no evidence (interval includes zero, not a cheap non-inferior)", flags
    raise HarnessError(f"no rule for fidelity {fidelity}")


def rank_with_ties(rows: List[Dict], floor: Optional[float]) -> List[Dict]:
    """Order by delta (descending); deltas within tie_multiple x floor of a tie group's
    leader are tied and ordered by cost (amendment 1.3). No floor -> plain delta order."""
    ranked = sorted(rows, key=lambda d: (-d["delta"], d.get("cost", float("inf")), d["name"]))
    tie = (core.amendment1().get("noise_floor", {}).get("tie_multiple", 2.0) * floor) if floor else 0.0
    out, i = [], 0
    while i < len(ranked):
        j = i + 1
        while j < len(ranked) and ranked[i]["delta"] - ranked[j]["delta"] < tie:
            j += 1
        out += sorted(ranked[i:j], key=lambda d: (d.get("cost", float("inf")), -d["delta"], d["name"]))
        i = j
    return out


def select_advancing(f1_promotions: List[Dict], cap: Optional[int] = None,
                     floor: Optional[float] = None) -> List[str]:
    """Successive halving: top-`cap` F1 promotions by delta (seed-noise ties broken by
    cost), plus any that qualified as cheap."""
    cap = cap if cap is not None else core.protocol()["promotion"]["F1"]["max_advancing"]
    ranked = rank_with_ties(f1_promotions, floor)
    keep = [d["name"] for d in ranked[:cap]]
    keep += [d["name"] for d in ranked[cap:] if d.get("cheap")]
    return keep


# --------------------------------------------------------------------------- #
# Task-level adjudication
# --------------------------------------------------------------------------- #
def candidate_path_of(contract: Dict) -> Path:
    return contracts.resolve_candidate(contract["inputs"]["candidate"])


def gate_set(sha: str, seed: int) -> Tuple[Dict[str, Dict], int]:
    """(gates, seed they were recorded at) for a decision on code `sha` at `seed`.
    Gates are properties of the code: when nothing is recorded at this seed, a set
    recorded for the same hash at another seed is used if it is complete and every
    gate in it passed (lowest such seed). A partial or failed set is never borrowed;
    a different hash never is. Otherwise this seed's own (possibly empty) set."""
    own = registry.gates_of(sha, seed)
    if own:
        return own, seed
    for s in registry.gate_seeds(sha):
        if s == seed:
            continue
        g = registry.gates_of(sha, s)
        if all(k in g for k in REQUIRED_GATES) and all(d["passed"] for d in g.values()):
            return g, s
    return own, seed


def fold_cost(run_id: str) -> Optional[float]:
    """Mean CPU-seconds (user+system over the fold's process tree) per fold (amendment 4).
    None = unknown (any fold measured before CPU time was recorded): never wall time."""
    ok = [x for x in registry.folds_of(run_id) if x["status"] == "ok"]
    if not ok or any(x.get("cpu_s") is None for x in ok):
        return None
    return float(np.mean([float(x["cpu_s"]) for x in ok]))


def fold_wall(run_id: str) -> Optional[float]:
    ok = [x for x in registry.folds_of(run_id) if x["status"] == "ok"]
    vals = [(x["fit_s"] or 0) + (x["predict_s"] or 0) for x in ok]
    return float(np.mean(vals)) if vals else None


def run_slot_class(run: Dict) -> Optional[str]:
    if run.get("slot_class"):
        return run["slot_class"]
    task = registry.get_task(run["task_id"]) if run.get("task_id") else None
    return task["contract"]["resources"]["slot_class"] if task else None


def reference_cost_fallback(ref_run: Dict) -> Tuple[Optional[float], List[str]]:
    """For a reference run whose CPU time was never recorded: the mean, over the other
    completed `main` runs of the same reference code hash at the same fidelity and slot
    class whose folds all have CPU time, of their CPU-seconds per fold (amendment 4).
    (None, []) when there is no such run."""
    rows = registry.query("SELECT * FROM runs WHERE candidate_name=? AND candidate_sha=? AND "
                          "fidelity=? AND purpose='main' AND status='done' AND id<>? ORDER BY id",
                          (ref_run.get("candidate_name"), ref_run.get("candidate_sha"),
                           ref_run.get("fidelity"), ref_run["id"]))
    slot = run_slot_class(ref_run)
    costs = {r["id"]: fold_cost(r["id"]) for r in rows if run_slot_class(r) == slot}
    costs = {k: v for k, v in costs.items() if v is not None}
    if not costs:
        return None, []
    return float(np.mean(list(costs.values()))), sorted(costs)


def cost_ratio(cand_run: Dict, ref_run: Dict) -> Tuple[Optional[float], str]:
    """CPU-cost ratio, only between runs of the same slot class; never for GPU candidates.
    If the paired reference run predates CPU-time recording, its cost is taken from the
    reference's other measured runs (`reference_cost_fallback`), named in the basis."""
    cs, rs = run_slot_class(cand_run), run_slot_class(ref_run)
    if cs == "gpu":
        return None, "gpu candidate: no cheaper route against a CPU reference"
    if cs != rs:
        return None, f"slot classes differ ({cs} vs {rs})"
    c, r = fold_cost(cand_run["id"]), fold_cost(ref_run["id"])
    basis = "cpu seconds per fold, same slot class"
    if c is not None and r is None:
        r, used = reference_cost_fallback(ref_run)
        if r is not None:
            basis += (f"; paired reference run {ref_run['id']} has no cpu time, reference cost = "
                      f"mean cpu s/fold of {', '.join(used)}")
    if c is None or r is None:
        return None, "cpu cost unknown (" + ("candidate" if c is None else "reference") + ")"
    return (c / r if r else None), basis


def extra_aggregate(rep: Dict):
    """Amendment 1.4: pass the evaluator's literature-comparable aggregate through."""
    key = core.amendment1().get("extra_reported_aggregate")
    if not key:
        return None
    for where in (rep, rep.get("endpoints", {})):
        if key in where:
            return where[key]
    return None


def noise_floor(level: str, allow_standin: bool = False) -> Dict:
    """Amendment 1.3: SD (ddof=1) of the reference's primary endpoint across the
    registered seeds at `level`. Recorded as a `noise_floor` event."""
    nf = core.amendment1().get("noise_floor", {})
    if level not in nf.get("levels", []):
        raise HarnessError(f"no noise floor is defined at {level}")
    vals, missing = {}, []
    for seed in nf["seeds"]:
        run = reference_run(level, seed)
        if not run:
            missing.append(seed)
            continue
        ev = evaluate_run(run["id"], allow_standin)
        vals[seed] = _endpoint(ev["report"], core.protocol()["endpoints"]["primary"]["budget"])["value"]
    if missing:
        raise HarnessError(f"reference runs missing at {level} for seeds {missing}")
    sd = float(np.std(list(vals.values()), ddof=1))
    registry.event("noise_floor", level=level, seeds=vals, sd=sd, evaluator_sha=ev["evaluator_sha"])
    return {"level": level, "values": vals, "sd": sd}


def current_noise_floor(level: str) -> Optional[float]:
    rows = registry.query("SELECT payload_json FROM events WHERE kind='noise_floor' ORDER BY id DESC")
    for r in rows:
        p = json.loads(r["payload_json"])
        if p["level"] == level:
            return float(p["sd"])
    return None


def reference_run(fidelity: str, seed: int) -> Optional[Dict]:
    rows = registry.query("SELECT * FROM runs WHERE candidate_name=? AND fidelity=? AND "
                          "purpose='main' AND seed=? AND status='done' ORDER BY finished DESC",
                          (core.REFERENCE_NAME, fidelity, seed))
    return rows[0] if rows else None


def evaluate_and_adjudicate(task_id: str, allow_standin: bool = False, log=print) -> str:
    task = registry.get_task(task_id)
    c = task["contract"]
    cand = candidate_path_of(c)
    spec = core.read_spec(cand)
    name, sha, fid = spec["name"], core.candidate_hash(cand), c["fidelity"]
    seed = int(c["inputs"].get("seed", 0))
    run_id = run_id_for(name, sha, fid, "main", seed)
    run = registry.get_run(run_id)
    # re-adjudicating the same task is not a new failure: count other tasks' rejections only
    prior = sum(1 for d in registry.decisions_of(name)
                if d["decision"] == "return" and d["task_id"] != task_id)
    gates, gate_seed = gate_set(sha, seed)
    evidence = {"run_id": run_id, "gates": gates, "gate_seed": gate_seed,
                "loc": core.lines_of_code(cand),
                "candidate_sha": sha, "adaptation": spec["adaptation"],
                "deployable_class": core.is_deployable(spec["adaptation"])}
    if gate_seed != seed:
        evidence["gates_reused"] = (f"gate set recorded for this code hash at seed {gate_seed} "
                                    f"(complete, all passed); gates not re-run at seed {seed}")
    is_ref = name == core.REFERENCE_NAME
    if not run or run["status"] != "done":
        evidence["run_error"] = run and run["error"]
        decision, rule, flags = decide(fid, gates=gates, run_ok=False, prior_returns=prior,
                                       is_reference=is_ref)
        registry.add_decision(task_id, name, sha, fid, decision, rule, False, evidence,
                              adaptation=spec["adaptation"])
        log(f"[{task_id}] decision: {decision} ({rule})")
        return "failed"
    ev = evaluate_run(run_id, allow_standin)
    rep = ev["report"]
    P = core.protocol()["endpoints"]
    evidence.update(evaluator_sha=ev["evaluator_sha"], evaluator_version=ev["evaluator_version"],
                    primary=_endpoint(rep, P["primary"]["budget"]), sens_at_1=_endpoint(rep, 1),
                    cost_cpu_s=fold_cost(run_id), wall_s_per_fold=fold_wall(run_id),
                    slot_class=run_slot_class(run), extra_aggregate=extra_aggregate(rep))
    if run_slot_class(run) == "gpu":
        evidence["gpu_wall_s_per_fold"] = fold_wall(run_id)
    kw = {}
    if not is_ref and fid == "F3":
        ref = reference_run("F3", seed)
        if ref:
            cmp = compare_runs(run_id, ref["id"], allow_standin)
            e = _endpoint(cmp, P["primary"]["budget"])
            evidence.update(reference_run=ref["id"], delta=e["delta"], ci=e["ci95"])
        else:
            evidence["reference_run"] = None   # reported without a contrast
    if not is_ref and fid in ("F1", "F2"):
        ref = reference_run(fid, seed)
        if not ref:
            raise EvaluatorMissing(f"no completed {core.REFERENCE_NAME} run at {fid} seed {seed}; "
                                   "queue the reference task at this level first")
        cmp = compare_runs(run_id, ref["id"], allow_standin)
        e = _endpoint(cmp, P["primary"]["budget"])
        ratio, why = cost_ratio(run, ref)
        evidence["cost_ratio_basis"] = why
        kw = {"delta": e["delta"], "ci": tuple(e["ci95"]), "cost_ratio": ratio,
              "per_subject_pr": cmp.get("per_subject_delta_pr_auc")}
        evidence.update(reference_run=ref["id"], **{k: v for k, v in kw.items()})
    decision, rule, flags = decide(fid, gates=gates, run_ok=True, is_reference=is_ref,
                                   prior_returns=prior, **kw)
    evidence.update(flags)
    registry.add_decision(task_id, name, sha, fid, decision, rule, bool(ev["standin"]), evidence,
                          adaptation=spec["adaptation"])
    log(f"[{task_id}] decision: {decision} ({rule})"
        + ("  [PROVISIONAL: stand-in evaluator]" if ev["standin"] else ""))
    return "done"


# --------------------------------------------------------------------------- #
# Frontier
# --------------------------------------------------------------------------- #
def pareto(rows: List[Dict]) -> List[Dict]:
    def dominates(o, r):
        ge = (o["primary"] >= r["primary"] and o["sens1"] >= r["sens1"]
              and o["cost"] <= r["cost"] and o["loc"] <= r["loc"])
        gt = (o["primary"] > r["primary"] or o["sens1"] > r["sens1"]
              or o["cost"] < r["cost"] or o["loc"] < r["loc"])
        return ge and gt
    return [r for r in rows if not any(dominates(o, r) for o in rows if o is not r)]


def frontier_rows() -> Dict[str, List[Dict]]:
    latest = {}
    for d in registry.query("SELECT * FROM decisions ORDER BY id"):
        ev = json.loads(d["evidence_json"])
        if not ev.get("primary"):
            continue
        adapt = d.get("adaptation") or ev.get("adaptation") or "?"
        latest[(d["fidelity"], adapt, d["candidate_name"])] = {
            "adaptation": adapt, "deployable": core.is_deployable(adapt),
            "extra": ev.get("extra_aggregate"),
            "name": d["candidate_name"], "sha": d["candidate_sha"][:10], "decision": d["decision"],
            "primary": ev["primary"]["value"], "ci": ev["primary"].get("ci95"),
            "sens1": (ev.get("sens_at_1") or {}).get("value", float("nan")),
            "cost": ev.get("cost_cpu_s") if ev.get("cost_cpu_s") is not None else float("inf"),
            "loc": ev.get("loc", 0),
            "provisional": bool(d["provisional"]), "evaluator": (ev.get("evaluator_sha") or "")[:12]}
    out: Dict[str, List[Dict]] = {}
    for (fid, adapt, _), row in sorted(latest.items()):
        out.setdefault(f"{fid} / {adapt}", []).append(row)
    return out


def _fmt_extra(extra) -> str:
    """SzCORE subject-averaged aggregate at the primary budget: sens/prec/F1/FP per 24 h."""
    if not extra:
        return "-"
    e = extra.get(str(core.protocol()["endpoints"]["primary"]["budget"]), extra)
    try:
        vals = [e[k]["value"] for k in ("sensitivity", "precision", "f1", "fp_per_24h")]
        return " / ".join("-" if v is None else f"{v:.2f}" for v in vals)
    except (KeyError, TypeError):
        return json.dumps(extra, default=str)[:60]


def write_frontier(path=None) -> str:
    path = Path(path or core.frontier_path())
    lines = ["# Frontier (generated by `python -m research.harness frontier`; do not edit)", "",
             f"Generated {time.strftime('%Y-%m-%d %H:%M')}. Pareto over primary endpoint "
             "(sensitivity at 5 FA/24h, higher), sensitivity at 1 FA/24h (higher), CPU seconds "
             "per fold, process tree, fit+score (lower; `?` = not measured) and lines of code "
             "(lower), within each fidelity level "
             "and adaptation class (protocol amendment 1); only `none`/`causal` rows are "
             "deployable. Rejected rows (return/closed) are listed but never on the frontier. "
             "F0/F1 numbers are subsampled screens, never results. PROVISIONAL rows were "
             "scored by the stand-in evaluator.", ""]
    for fid, rows in frontier_rows().items():
        front = {id(r) for r in pareto([r for r in rows if r["decision"] not in ("return", "closed")])}
        lines += [f"## {fid}", "", "| frontier | candidate | sha | decision | deployable class | "
                  "sens@5 [95% CI] | sens@1 | CPU s/fold | LOC | subj-avg sens/prec/F1/FP24h @5 | evaluator |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in sorted(rows, key=lambda r: -r["primary"]):
            ci = f" [{r['ci'][0]:.2f}, {r['ci'][1]:.2f}]" if r.get("ci") else ""
            extra = _fmt_extra(r.get("extra"))
            lines.append(f"| {'*' if id(r) in front else ''} | {r['name']} | {r['sha']} | "
                         f"{r['decision']} | {'yes' if r['deployable'] else 'no'} | "
                         f"{r['primary']:.3f}{ci} | {r['sens1']:.3f} | "
                         f"{'?' if r['cost'] == float('inf') else format(r['cost'], '.0f')} | "
                         f"{r['loc']} | {extra} | "
                         f"{r['evaluator']}{' PROVISIONAL' if r['provisional'] else ''} |")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
    return str(path)
