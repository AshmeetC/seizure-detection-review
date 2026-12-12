"""CLI: .venv/Scripts/python.exe -m research.harness <command> [...]  (see research/README.md)"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time

from . import adjudicate as adj
from . import contracts, core, execute, registry
from .core import HarnessError


def _official():
    if not core.is_main_checkout():
        raise HarnessError(f"official commands run from the main checkout ({core.main_root()})")


def cmd_init(a):
    for d in ("runs", "locks", "logs", "ws", "try"):
        (core.art_root() / d).mkdir(parents=True, exist_ok=True)
    registry.connect().close()
    registry.event("init")
    print(f"artifact root {core.art_root()}\nregistry {core.registry_path()}")
    registry.export_snapshot()


def cmd_validate(a):
    bad = 0
    for f in [f for f in a.files if not f.replace("\\", "/").endswith("contracts/schema.json")]:
        try:
            contracts.load(f)
            print(f"OK   {f}")
        except HarnessError as exc:
            bad += 1
            print(f"FAIL {exc}")
    return 1 if bad else 0


def cmd_add(a):
    _official()
    for f in a.files:
        c, sha = contracts.load(f)
        for d in c["dependencies"]:
            if not registry.get_task(d):
                raise HarnessError(f"{c['id']}: dependency {d} is not registered")
        registry.put_task(c, sha)
        print(f"registered {c['id']} ({c['kind']}, {c.get('fidelity')}, status "
              f"{registry.get_task(c['id'])['status']})")
    registry.export_snapshot()


def cmd_status(a):
    for t in registry.query("SELECT id, kind, fidelity, status, candidate FROM tasks ORDER BY created"):
        print(f"{t['id']:<28} {t['kind']:<12} {t['fidelity'] or '-':<3} {t['status']:<13} {t['candidate'] or ''}")
    print()
    for r in registry.query("SELECT id, status, error FROM runs ORDER BY started"):
        nf = registry.folds_of(r["id"])
        ok = sum(f["status"] == "ok" for f in nf)
        print(f"{r['id']:<58} {r['status']:<8} folds ok {ok}/{len(nf)}"
              + (f"  ERR {r['error'][:80]}" if r["error"] else ""))
    print()
    for d in registry.query("SELECT task_id, candidate_name, fidelity, decision, rule, provisional "
                            "FROM decisions ORDER BY id"):
        print(f"{d['task_id']:<28} {d['candidate_name']:<22} {d['fidelity']} {d['decision']:<9} "
              f"{d['rule']}{'  [provisional]' if d['provisional'] else ''}")
    if a.events:
        print()
        for e in registry.query("SELECT * FROM events ORDER BY id DESC LIMIT ?", (a.events,))[::-1]:
            print(time.strftime("%H:%M:%S", time.localtime(e["ts"])), e["pid"], e["kind"],
                  e["task_id"] or "", e["run_id"] or "", (e["payload_json"] or "")[:120])


def cmd_schedule(a):
    _official()
    launched = execute.schedule(wait=a.wait, max_launch=a.max_launch)
    print(f"launched: {launched or 'nothing runnable'}")


def cmd_execute(a):
    _official()
    st = execute.execute_task(a.task_id, allow_standin=True if a.stand_in else None)
    print(f"{a.task_id}: {st}")
    return 0 if st in ("done", "awaiting_eval") else 1


def cmd_try(a):
    """Unofficial local run: nothing is registered; artifacts under <root>/try."""
    limits = {"slot_class": a.slot, "max_wall_minutes": a.max_wall_minutes,
              "max_ram_gb": a.max_ram_gb, "gpu": a.slot == "gpu"}
    root = core.art_root() / "try"
    subjects = a.subjects.split(",") if a.subjects else None
    with execute.acquire_slot(a.slot, label=f"try:{a.candidate}"):
        run = execute.run_candidate(a.candidate, a.fidelity, seed=a.seed, limits=limits,
                                    subjects=subjects, register=False, root=root)
        print(f"run {run['status']}  -> {run['artifact_dir']}")
        if run["status"] == "done":
            for case, v in execute.load_scores(run["artifact_dir"]).items():
                print(f"  {case}: ROC-AUC {execute.roc_auc(v['y'], v['scores']):.3f} "
                      "(smoke check only, not a result)")
        if a.gates and run["status"] == "done":
            g = execute.run_gates(a.candidate, a.seed, limits, register=False, root=root,
                                  main_run=run if a.fidelity == "F0" else None)
            for k, v in g.items():
                print(f"  gate {k:<17} {'PASS' if v['passed'] else 'FAIL'}  "
                      f"{json.dumps({x: y for x, y in v.items() if x != 'passed'}, default=str)[:150]}")
    return 0 if run["status"] == "done" else 1


def cmd_regate(a):
    """Recompute cheap gates (default: the amendment-2 negative control) for a task's
    candidate, then re-adjudicate. Old runs and decisions stay in the registry."""
    _official()
    execute.warn_unpinned_evaluator()
    task = registry.get_task(a.task_id)
    if not task:
        raise HarnessError(f"unknown task {a.task_id}")
    c = task["contract"]
    cand = adj.candidate_path_of(c)
    seed = int(c["inputs"].get("seed", 0))
    # recompute the gate set this task's decision uses (another seed's, if it was reused)
    gate_seed = adj.gate_set(core.candidate_hash(cand), seed)[1]
    if gate_seed != seed:
        print(f"{a.task_id} uses the gate set recorded at seed {gate_seed}; regating that set")
    with execute.acquire_slot(c["resources"]["slot_class"], label=f"regate:{a.task_id}"):
        g = execute.run_gates(cand, gate_seed, c["resources"], task_id=a.task_id,
                              only=a.gates.split(","))
    for k, v in g.items():
        print(f"gate {k}: {'PASS' if v['passed'] else 'FAIL'} "
              f"{json.dumps({x: y for x, y in v.items() if x not in ('passed', 'per_seed_subject')}, default=str)}")
    registry.event("regated", task_id=a.task_id, gates=sorted(g), gate_seed=gate_seed)
    st = adj.evaluate_and_adjudicate(a.task_id, allow_standin=a.stand_in)
    registry.set_task_status(a.task_id, st)
    adj.write_frontier()
    registry.export_snapshot()


def cmd_evaluate(a):
    _official()
    ev = adj.evaluate_run(a.run_id, allow_standin=a.stand_in)
    print(json.dumps({"evaluator_sha": ev["evaluator_sha"], "standin": bool(ev["standin"]),
                      "endpoints": ev["report"]["endpoints"]}, indent=1)[:4000])
    registry.export_snapshot()


def cmd_adjudicate(a):
    _official()
    st = adj.evaluate_and_adjudicate(a.task_id, allow_standin=a.stand_in)
    registry.set_task_status(a.task_id, st)
    adj.write_frontier()
    registry.export_snapshot()


def cmd_advance(a):
    _official()
    latest = {}
    for d in registry.query("SELECT * FROM decisions WHERE fidelity='F1' ORDER BY id"):
        latest[d["candidate_name"]] = d
    done = {json.loads(e["payload_json"])["candidate"] for e in
            registry.query("SELECT payload_json FROM events WHERE kind='advanced'")}
    pool = []
    for name, d in latest.items():
        ev = json.loads(d["evidence_json"])
        if d["decision"] == "promote" and name not in done and not d["provisional"]:
            pool.append({"name": name, "delta": ev.get("delta", 0.0), "cheap": ev.get("cheap", False),
                         "cost": ev.get("cost_cpu_s") if ev.get("cost_cpu_s") is not None else float("inf"),
                         "adaptation": d.get("adaptation") or ev.get("adaptation")})
    floor = adj.current_noise_floor("F1")
    if floor is None:
        print("WARNING: no F1 noise floor recorded (`noise-floor F1`); ranking by delta only")
    if a.per_class:
        keep = []
        for cls in sorted({p["adaptation"] for p in pool}):
            keep += adj.select_advancing([p for p in pool if p["adaptation"] == cls], a.cap, floor)
    else:
        keep = adj.select_advancing(pool, a.cap, floor)
    for n in keep:
        registry.event("advanced", candidate=n, to="F2")
    print(f"advancing to F2: {keep}; held back: {[p['name'] for p in pool if p['name'] not in keep]}")
    registry.export_snapshot()


def cmd_noise_floor(a):
    _official()
    r = adj.noise_floor(a.level, allow_standin=a.stand_in)
    print(json.dumps(r, indent=1))
    registry.export_snapshot()


def cmd_reference_seed_contracts(a):
    """Write one contract per noise-floor seed for the reference at F1/F2 (amendment 1.3)."""
    nf = core.amendment1()["noise_floor"]
    heavy = a.level == "F2"
    for seed in nf["seeds"]:
        cid = f"ref-{a.level.lower()}-s{seed}"
        c = {"id": cid, "title": f"Reference at {a.level}, seed {seed} (noise floor)",
             "hypothesis": "The tracked pipeline re-run through the harness; its seed spread is the noise floor.",
             "kind": "candidate",
             "inputs": {"candidate": "research/candidates/reference_tracked/candidate.py", "seed": seed},
             "outputs": ["fold scores", "cohort evaluation", "baseline decision"],
             "acceptance": ["all validity gates pass"], "dependencies": [],
             "resources": {"slot_class": "cpu_heavy", "max_wall_minutes": 600 if heavy else 120,
                           "max_ram_gb": 14 if heavy else 8, "gpu": False},
             "fidelity": a.level, "workspace": None, "owner": "director", "status": "queued"}
        p = core.main_root() / "research" / "contracts" / f"{cid}.json"
        p.write_text(json.dumps(c, indent=2) + "\n", encoding="utf-8")
        print(p)


def cmd_frontier(a):
    print(adj.write_frontier())


def cmd_export(a):
    print(registry.export_snapshot())


def cmd_new_workspace(a):
    task = registry.get_task(a.task_id)
    if not task:
        raise HarnessError(f"unknown task {a.task_id}")
    ws = core.art_root() / "ws" / a.task_id
    branch = f"task/{a.task_id}"
    if ws.exists():
        raise HarnessError(f"{ws} exists")
    subprocess.run(["git", "-C", str(core.main_root()), "worktree", "add", "-q", "-b", branch,
                    str(ws), "HEAD"], check=True)
    src = core.main_root() / "research" / "contracts" / f"{a.task_id}.json"
    (ws / "research" / "contracts").mkdir(parents=True, exist_ok=True)
    body = src.read_text(encoding="utf-8") if src.exists() else json.dumps(task["contract"], indent=2)
    for dst in (ws / "TASK_CONTRACT.json", ws / "research" / "contracts" / f"{a.task_id}.json"):
        dst.write_text(body, encoding="utf-8")
    registry.execute("UPDATE tasks SET workspace=?, updated=? WHERE id=?", (str(ws), time.time(), a.task_id))
    registry.event("workspace_created", task_id=a.task_id, path=str(ws), branch=branch)
    registry.export_snapshot()
    print(f"{ws}  (branch {branch})\nRun official commands from {core.main_root()}, never from the workspace.")


def cmd_freeze_evaluator(a):
    _official()
    if not core.evaluator_path().exists():
        raise HarnessError("sdlib/evalcore.py is not on disk")
    sha = core.evaluator_sha()   # LF-normalised (amendment 3.7)
    registry.event("evaluator_frozen", sha256=sha, sha256_raw=core.sha256_file(core.evaluator_path()),
                   note=a.note)
    registry.export_snapshot()
    print(f"evaluator frozen at {sha}")


def cmd_explain(a):
    _official()
    registry.event("harm_explained", candidate=a.name, sha=a.sha, text=a.text)
    registry.export_snapshot()


def cmd_reopen(a):
    _official()
    registry.event("reopened", candidate=a.name, evidence=a.evidence)
    registry.export_snapshot()


def cmd_set_status(a):
    _official()
    task = registry.get_task(a.task_id)
    if not task:
        raise HarnessError(f"unknown task {a.task_id}")
    if a.status == "queued":   # a draft becomes runnable only once its candidate validates
        problems = contracts.validate(dict(task["contract"], status="queued"))
        if problems:
            raise HarnessError(f"{a.task_id} cannot be queued:\n  " + "\n  ".join(problems))
    registry.set_task_status(a.task_id, a.status, why=a.why)
    registry.export_snapshot()


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m research.harness")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init").set_defaults(f=cmd_init)
    s = sub.add_parser("validate"); s.add_argument("files", nargs="+"); s.set_defaults(f=cmd_validate)
    s = sub.add_parser("add"); s.add_argument("files", nargs="+"); s.set_defaults(f=cmd_add)
    s = sub.add_parser("status"); s.add_argument("--events", type=int, default=0); s.set_defaults(f=cmd_status)
    s = sub.add_parser("schedule"); s.add_argument("--wait", action="store_true")
    s.add_argument("--max-launch", type=int); s.set_defaults(f=cmd_schedule)
    s = sub.add_parser("execute"); s.add_argument("task_id"); s.add_argument("--stand-in", action="store_true")
    s.set_defaults(f=cmd_execute)
    s = sub.add_parser("try"); s.add_argument("candidate"); s.add_argument("--fidelity", default="F0",
                                                                          choices=["F0", "F1"])
    s.add_argument("--subjects"); s.add_argument("--seed", type=int, default=0)
    s.add_argument("--slot", default="cpu_light", choices=["cpu_heavy", "cpu_light", "gpu"])
    s.add_argument("--max-ram-gb", type=float, default=8.0)
    s.add_argument("--max-wall-minutes", type=float, default=60.0)
    s.add_argument("--gates", action="store_true"); s.set_defaults(f=cmd_try)
    s = sub.add_parser("regate"); s.add_argument("task_id")
    s.add_argument("--gates", default="negative_control"); s.add_argument("--stand-in", action="store_true")
    s.set_defaults(f=cmd_regate)
    s = sub.add_parser("evaluate"); s.add_argument("run_id"); s.add_argument("--stand-in", action="store_true")
    s.set_defaults(f=cmd_evaluate)
    s = sub.add_parser("adjudicate"); s.add_argument("task_id"); s.add_argument("--stand-in", action="store_true")
    s.set_defaults(f=cmd_adjudicate)
    s = sub.add_parser("advance"); s.add_argument("--cap", type=int)
    s.add_argument("--per-class", action="store_true", help="apply the cap within each adaptation class")
    s.set_defaults(f=cmd_advance)
    s = sub.add_parser("noise-floor"); s.add_argument("level", choices=["F1", "F2"])
    s.add_argument("--stand-in", action="store_true"); s.set_defaults(f=cmd_noise_floor)
    s = sub.add_parser("reference-seed-contracts"); s.add_argument("level", choices=["F1", "F2"])
    s.set_defaults(f=cmd_reference_seed_contracts)
    sub.add_parser("frontier").set_defaults(f=cmd_frontier)
    sub.add_parser("export").set_defaults(f=cmd_export)
    s = sub.add_parser("freeze-evaluator"); s.add_argument("--note", default="")
    s.set_defaults(f=cmd_freeze_evaluator)
    s = sub.add_parser("new-workspace"); s.add_argument("task_id"); s.set_defaults(f=cmd_new_workspace)
    s = sub.add_parser("explain"); s.add_argument("name"); s.add_argument("sha"); s.add_argument("text")
    s.set_defaults(f=cmd_explain)
    s = sub.add_parser("reopen"); s.add_argument("name"); s.add_argument("evidence"); s.set_defaults(f=cmd_reopen)
    s = sub.add_parser("set-status"); s.add_argument("task_id"); s.add_argument("status")
    s.add_argument("--why", default=""); s.set_defaults(f=cmd_set_status)
    a = p.parse_args(argv)
    try:
        return a.f(a) or 0
    except HarnessError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
