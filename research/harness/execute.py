"""Run orchestration: slots, fold subprocesses with a watchdog, manifests and
resume, validity gates, fidelity guards and task execution."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import psutil

from . import core, registry
from .core import HarnessError

PURPOSES = ("main", "det1", "det2", "negctl", "causal")


# --------------------------------------------------------------------------- #
# Slots: lock files with stale-lock (dead PID) recovery
# --------------------------------------------------------------------------- #
def _lock_dir() -> Path:
    d = core.art_root() / "locks"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _read_json(path) -> Optional[Dict]:
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _owner_alive(info: Dict) -> bool:
    try:
        p = psutil.Process(int(info["pid"]))
        return abs(p.create_time() - float(info["create_time"])) < 2.0
    except (psutil.Error, KeyError, ValueError, TypeError):
        return False


class Slot:
    def __init__(self, path: Path, info: Dict):
        self.path, self.info = path, info

    def release(self):
        cur = _read_json(self.path)
        if cur and cur.get("pid") == self.info["pid"] and cur.get("token") == self.info["token"]:
            os.remove(self.path)
            registry.event("slot_released", slot=self.path.name, label=self.info["label"])

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()


def _try_take(path: Path, info: Dict) -> bool:
    for _ in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            cur = _read_json(path)
            if cur is None:
                try:
                    if time.time() - path.stat().st_mtime < 10:
                        return False  # being written right now
                except FileNotFoundError:
                    continue
            elif _owner_alive(cur):
                return False
            tomb = path.with_name(f"{path.name}.stale.{os.getpid()}.{time.time_ns()}")
            try:
                os.rename(path, tomb)
            except (FileNotFoundError, PermissionError, FileExistsError):
                return False
            if _read_json(tomb) != cur:      # raced: we moved a fresh lock; put it back
                try:
                    os.rename(tomb, path)
                except OSError:
                    pass
                return False
            os.remove(tomb)
            registry.event("slot_stale_recovered", slot=path.name, dead_owner=cur)
            continue
        with os.fdopen(fd, "w") as fh:
            json.dump(info, fh)
        return True
    return False


def acquire_slot(slot_class: str, label: str, wait: bool = True, poll: float = 1.0,
                 timeout: Optional[float] = None) -> Optional[Slot]:
    n = int(core.protocol()["resources"]["slots"][slot_class])
    me = psutil.Process()
    info = {"pid": me.pid, "create_time": me.create_time(), "label": label,
            "token": f"{me.pid}-{time.time_ns()}", "ts": time.time()}
    t0 = time.time()
    announced = False
    while True:
        for i in range(n):
            path = _lock_dir() / f"{slot_class}.{i}.lock"
            if _try_take(path, info):
                registry.event("slot_acquired", slot=path.name, label=label, waited_s=time.time() - t0)
                return Slot(path, info)
        if not wait or (timeout is not None and time.time() - t0 > timeout):
            return None
        if not announced:
            registry.event("slot_waiting", slot_class=slot_class, label=label)
            announced = True
        time.sleep(poll)


# --------------------------------------------------------------------------- #
# Fold subprocess with a timeout + RAM watchdog
# --------------------------------------------------------------------------- #
def _family(proc: psutil.Process) -> List[psutil.Process]:
    try:
        return [proc] + proc.children(recursive=True)
    except psutil.Error:      # a process exited while we listed it
        return [proc]


def _tree_rss(proc: psutil.Process) -> float:
    total = 0
    for p in _family(proc):
        try:
            total += p.memory_info().rss
        except psutil.Error:
            pass
    return total / 1e9


def _kill_tree(proc: psutil.Process) -> None:
    procs = _family(proc)
    for p in procs:
        try:
            p.kill()
        except psutil.Error:
            pass
    psutil.wait_procs(procs, timeout=10)


def _sample_cpu(proc: psutil.Process, cpu: Dict[int, float]) -> None:
    """Cumulative user+system seconds per process of the tree (amendment 4)."""
    for p in _family(proc):
        try:
            t = p.cpu_times()
            cpu[p.pid] = max(cpu.get(p.pid, 0.0), t.user + t.system)
        except psutil.Error:
            pass


def thread_env(slot_class: str) -> Dict[str, str]:
    """Thread allowance per slot class (protocol resources.threads, amendment 4)."""
    n = str(int(core.protocol()["resources"].get("threads", {}).get(slot_class, 1)))
    env = dict(os.environ)
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[var] = n
    return env


def watch(cmd: List[str], log_path: Path, max_ram_gb: float, deadline: float,
          poll: float = 0.25, env: Optional[Dict[str, str]] = None) -> Dict:
    t0 = time.time()
    peak = 0.0
    reason = None
    cpu: Dict[int, float] = {}
    with open(log_path, "ab") as log:
        proc = psutil.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=str(core.main_root()),
                            env=env)
        while True:
            try:
                rc = proc.wait(timeout=poll)
                break
            except psutil.TimeoutExpired:
                pass
            _sample_cpu(proc, cpu)
            rss = _tree_rss(proc)
            peak = max(peak, rss)
            if rss > max_ram_gb:
                reason = f"ram_limit: process tree at {rss:.2f} GB > limit {max_ram_gb} GB"
            elif time.time() > deadline:
                reason = f"timeout: wall budget exhausted after {time.time() - t0:.0f} s in this fold"
            if reason:
                _kill_tree(proc)
                rc = proc.wait()
                break
    return {"returncode": rc, "kill_reason": reason, "watch_peak_rss_gb": peak,
            "watch_wall_s": time.time() - t0, "cpu_s": sum(cpu.values())}


# --------------------------------------------------------------------------- #
# Runs
# --------------------------------------------------------------------------- #
_CFG = None


def _pipeline_cfg() -> Dict:
    """config.yaml (for ctx.raw preprocessing), read from the MAIN checkout."""
    global _CFG
    if _CFG is None:
        if str(core.main_root()) not in sys.path:
            sys.path.insert(0, str(core.main_root()))
        try:
            from sdlib.config import load_config
            _CFG = load_config(str(core.main_root() / "config.yaml"))
        except Exception:  # noqa: BLE001 - synthetic test setups have no config
            _CFG = {"channels": {"min_required": 18}, "preprocessing": {}}
    return _CFG


def _cache_meta(case: str) -> Dict:
    with np.load(core.case_cache_path(case), allow_pickle=True) as z:
        return {"feature_names": [str(f) for f in z["feature_names"]],
                "step_seconds": float(z["step_seconds"]), "n": int(z["y"].shape[0])}


def run_id_for(name, sha, fidelity, purpose, seed) -> str:
    return f"{name}@{sha[:10]}/{fidelity}/{purpose}/s{seed}"


def _manifest_key(**k) -> Dict:
    return {key: k[key] for key in sorted(k)}


# Not compared on resume: the protocol file grows by dated amendments, and everything
# in it that shapes a fold (cases, negative fraction, seed, label mode and parameters)
# is already an explicit key field. The hash stays in each manifest's provenance.
_KEY_IGNORED = ("protocol_sha",)


def _same_key(a: Dict, b: Dict) -> bool:
    strip = lambda k: {x: v for x, v in (k or {}).items() if x not in _KEY_IGNORED}  # noqa: E731
    return strip(a) == strip(b)


def _fold_complete(fold_dir: Path, key: Dict) -> Optional[Dict]:
    man = _read_json(fold_dir / "manifest.json")
    if not man or not _same_key(man.get("key"), key) or man.get("status") != "ok":
        return None
    for case, sha in man.get("artifacts", {}).items():
        p = fold_dir / case
        if not p.exists() or core.sha256_file(p) != sha:
            return None
    return man


def staging_root() -> Path:
    return core.art_root() / "staging"


def purge_dead_staging() -> List[str]:
    """Remove staged held-out copies left by processes that no longer exist (kills)."""
    removed = []
    root = staging_root()
    if not root.exists():
        return removed
    for d in root.iterdir():
        try:
            pid, ctime = d.name.split("_")[:2]
            alive = psutil.Process(int(pid)).create_time() <= float(ctime) / 1e9 + 1
        except (ValueError, psutil.Error):
            alive = False
        if not alive:
            shutil.rmtree(d, ignore_errors=True)
            removed.append(d.name)
    if removed:
        registry.event("staging_purged", dirs=removed)
    return removed


def _stage_test_case(case: str, staging: Path) -> Dict:
    """Label-free copy of the held-out case for the runner (no path to labels)."""
    staging.mkdir(parents=True, exist_ok=True)
    out = {}
    with np.load(core.case_cache_path(case), allow_pickle=False) as z:
        for key in ("X", "groups", "window_times"):
            p = staging / f"{case}.{key}.npy"
            np.save(p, np.asarray(z[key]))
            out[key] = str(p)
    return out


def make_job(cand_path, spec: Dict, plan: Dict, fold_dir: Path, staging: Path, *, seed: int,
             fidelity: str, label_mode: str = "true", causality: bool = False,
             meta: Optional[Dict] = None, **extra) -> Dict:
    """The runner's whole input. Held-out cases appear only as label-free staged copies."""
    meta = meta or _cache_meta(plan["train"][0])
    return {
        "candidate_path": str(cand_path), "spec": spec, "seed": seed,
        "fidelity": fidelity, "negative_fraction": core.negative_fraction(fidelity),
        "label_mode": label_mode, "causality": causality, "out_dir": str(fold_dir),
        "scratch_dir": str(Path(fold_dir) / "scratch"),
        "train_sources": {c: str(core.case_cache_path(c)) for c in plan["train"]},
        "test_sources": {c: _stage_test_case(c, Path(staging)) for c in plan["test"]},
        "train_cases": plan["train"], "test_cases": plan["test"],
        "feature_names": meta["feature_names"], "step_seconds": meta["step_seconds"],
        "data_root": str(core.data_root()), "preprocess_cfg": _pipeline_cfg(),
        "locked_paths": core.protocol()["final_lock"]["paths"],
        "parent_pid": os.getpid(), "sys_path": [str(core.main_root())],
        **extra,
    }


def run_candidate(cand_path, fidelity: str, purpose: str = "main", seed: int = 0,
                  task_id: Optional[str] = None, limits: Optional[Dict] = None,
                  subjects: Optional[List[str]] = None, label_mode: str = "true",
                  causality: bool = False, register: bool = True,
                  root: Optional[Path] = None, log=print, job_extra: Optional[Dict] = None) -> Dict:
    """Run every fold of (candidate, fidelity, purpose, seed); resume completed folds."""
    cand_path = Path(cand_path).resolve()
    spec = core.read_spec(cand_path)
    name, sha = spec["name"], core.candidate_hash(cand_path)
    limits = dict(limits or {"slot_class": "cpu_heavy", "max_wall_minutes": 240,
                             "max_ram_gb": 24, "gpu": False})
    run_id = run_id_for(name, sha, fidelity, purpose, seed)
    if register and purpose == "main":
        check_fidelity_guards(name, sha, fidelity, run_id)
        check_not_closed(name)
    if fidelity == "F4":
        check_fidelity_guards(name, sha, fidelity, run_id)
    subjects = list(subjects or core.fold_subjects(fidelity))
    run_dir = (root or core.art_root() / "runs") / name / sha[:10] / fidelity / f"{purpose}_s{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    interpreter = spec.get("python") or core.venv_python()
    if not Path(interpreter).exists():
        raise HarnessError(f"candidate interpreter not found: {interpreter}")
    prov = {"git": core.git_info(), "protocol_sha": core.sha256_file(core.protocol_path()),
            "evaluator_sha": core.evaluator_sha(), "cache_identity": core.cache_identity(),
            "cache_signature": core.CACHE_SIGNATURE, "runner_sha": core.sha256_file(core.RUNNER_PATH),
            "interpreter": interpreter, **core.host_info()}
    neg_frac = core.negative_fraction(fidelity)
    run = {"id": run_id, "task_id": task_id, "candidate_name": name, "candidate_sha": sha,
           "candidate_path": str(cand_path), "fidelity": fidelity, "purpose": purpose,
           "seed": seed, "status": "running", "artifact_dir": str(run_dir),
           "started": time.time(), "finished": None, "error": None, "kill_reason": None,
           "adaptation": spec["adaptation"], "slot_class": limits["slot_class"]}
    if register:
        registry.put_run(run)
        registry.event("run_started", task_id=task_id, run_id=run_id, subjects=subjects)
    deadline = time.time() + 60.0 * float(limits["max_wall_minutes"])
    purge_dead_staging()
    meta = _cache_meta(core.all_cases()[0])
    cases = core.all_cases()
    failures, kill = [], None
    for subject in subjects:
        plan = core.fold_plan(subject, cases)
        fold_dir = run_dir / subject
        key = _manifest_key(candidate_sha=sha, protocol_sha=prov["protocol_sha"],
                            cache_identity=prov["cache_identity"], runner_sha=prov["runner_sha"],
                            interpreter=interpreter, seed=seed, fidelity=fidelity,
                            negative_fraction=neg_frac, purpose=purpose, label_mode=label_mode,
                            causality=causality, subject=subject, train=plan["train"],
                            test=plan["test"], job_extra=job_extra or {})
        done = _fold_complete(fold_dir, key)
        if done:
            log(f"  {subject}: complete (manifest matches), skipped")
            if register:
                registry.event("fold_skipped", task_id=task_id, run_id=run_id, subject=subject)
            continue
        if fold_dir.exists():
            shutil.rmtree(fold_dir, ignore_errors=True)
        fold_dir.mkdir(parents=True)
        if register:
            registry.put_fold(run_id, subject, status="running")
            registry.event("fold_started", task_id=task_id, run_id=run_id, subject=subject)
        # pid + process start time (ns) name the dir, so a later run can tell it is orphaned
        staging = staging_root() / f"{os.getpid()}_{int(psutil.Process().create_time() * 1e9)}_{time.time_ns()}"
        t0 = time.time()
        try:
            job = make_job(cand_path, spec, plan, fold_dir, staging, seed=seed, fidelity=fidelity,
                           label_mode=label_mode, causality=causality, meta=meta,
                           n_threads=int(thread_env(limits["slot_class"])["OMP_NUM_THREADS"]),
                           **(job_extra or {}))
            job_path = fold_dir / "job.json"
            job_path.write_text(json.dumps(job, indent=1))
            w = watch([interpreter, "-I", str(core.RUNNER_PATH), str(job_path)],
                      fold_dir / "log.txt", float(limits["max_ram_gb"]), deadline,
                      env=thread_env(limits["slot_class"]))
        finally:
            shutil.rmtree(staging, ignore_errors=True)
        res = _read_json(fold_dir / "result.json") or {}
        err = w["kill_reason"] or (None if res.get("status") == "ok" and w["returncode"] == 0
                                   else res.get("error") or f"runner exit code {w['returncode']}")
        artifacts = {}
        if not err:
            try:
                artifacts = _assemble_scores(fold_dir, plan["test"], subject)
            except Exception as exc:  # noqa: BLE001
                err = f"score assembly: {exc}"
        fold = {"status": "ok" if not err else "failed", "wall_s": time.time() - t0,
                "fit_s": res.get("fit_s"), "predict_s": res.get("predict_s"),
                "peak_rss_gb": max(res.get("peak_rss_gb") or 0.0, w["watch_peak_rss_gb"]),
                "cpu_s": w["cpu_s"], "error": err}
        if err:
            failures.append(f"{subject}: {err}")
            kill = kill or w["kill_reason"]
            (fold_dir / "failure.json").write_text(json.dumps({**fold, "watch": w}, indent=1))
            log(f"  {subject}: FAILED - {err}")
        else:
            manifest = {"status": "ok", "key": key, "provenance": prov, "artifacts": artifacts,
                        "adaptation": spec["adaptation"],
                        "deployable_class": core.is_deployable(spec["adaptation"]),
                        "timing": {"wall_s": fold["wall_s"], "load_s": res.get("load_s"),
                                   "fit_s": res.get("fit_s"), "predict_s": res.get("predict_s"),
                                   "cpu_s": w["cpu_s"]},
                        "slot_class": limits["slot_class"],
                        "n_threads": int(thread_env(limits["slot_class"])["OMP_NUM_THREADS"]),
                        "peak_rss_gb": fold["peak_rss_gb"], "packages": res.get("packages"),
                        "runner_python": res.get("python"), "cut_times": res.get("cut_times"),
                        "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
            tmp = fold_dir / "manifest.json.tmp"
            tmp.write_text(json.dumps(manifest, indent=1))
            os.replace(tmp, fold_dir / "manifest.json")
            fold["manifest_sha"] = core.sha256_file(fold_dir / "manifest.json")
            log(f"  {subject}: ok  fit {res.get('fit_s', 0):.1f}s  cpu {w['cpu_s']:.0f}s  wall {fold['wall_s']:.1f}s  "
                f"peak {fold['peak_rss_gb']:.2f} GB")
        if register:
            registry.put_fold(run_id, subject, **fold)
            registry.event("fold_finished", task_id=task_id, run_id=run_id, subject=subject,
                           status=fold["status"], error=err)
        if w["kill_reason"] and w["kill_reason"].startswith("timeout"):
            break  # the run's wall budget is spent
    run.update(status="done" if not failures else "failed", finished=time.time(),
               error="; ".join(failures) or None, kill_reason=kill)
    if register:
        registry.put_run(run)
        registry.event("run_finished", task_id=task_id, run_id=run_id, status=run["status"],
                       error=run["error"])
    return run


def _assemble_scores(fold_dir: Path, test_cases: List[str], subject: str) -> Dict[str, str]:
    """Harness side: join the candidate's scores with the held-out labels."""
    out = {}
    for case in test_cases:
        s = np.load(fold_dir / f"{case}.scores.npy")
        with np.load(core.case_cache_path(case), allow_pickle=False) as z:
            y, wt, g = z["y"], z["window_times"], z["groups"]
            step = float(z["step_seconds"])
        if s.ndim != 1 or s.shape[0] != y.shape[0]:
            raise ValueError(f"invalid scores: {case}: {s.shape} for {y.shape[0]} grid windows")
        if not np.all(np.isfinite(s)):
            raise ValueError(f"invalid scores: {case}: {int((~np.isfinite(s)).sum())} non-finite "
                             "(protocol amendment 3.3)")
        name = f"{case}.fold_scores.npz"
        np.savez(fold_dir / name, scores=s.astype(np.float64), y=y.astype(np.int8),
                 window_times=np.asarray(wt, dtype=np.float64), groups=np.asarray(g),
                 step_seconds=np.float64(step), case=np.str_(case), subject=np.str_(subject))
        out[name] = core.sha256_file(fold_dir / name)
        out[f"{case}.scores.npy"] = core.sha256_file(fold_dir / f"{case}.scores.npy")
    return out


def fold_score_files(run: Dict) -> List[Path]:
    return sorted(Path(run["artifact_dir"]).glob("*/*.fold_scores.npz"))


def load_scores(run_dir) -> Dict[str, Dict]:
    out = {}
    for p in sorted(Path(run_dir).glob("*/*.fold_scores.npz")):
        with np.load(p, allow_pickle=False) as z:
            out[str(z["case"])] = {k: z[k] for k in ("scores", "y", "window_times", "groups")}
    return out


# --------------------------------------------------------------------------- #
# Guards
# --------------------------------------------------------------------------- #
def check_fidelity_guards(name: str, sha: str, fidelity: str, run_id: str) -> None:
    if fidelity == "F4":
        if not core.unlock_file().exists():
            raise HarnessError(f"F4 refused: {core.unlock_file()} does not exist (human sign-off)")
        raise HarnessError("F4 unlocked, but final-corpus caches are built only by the "
                           "human-gated F4 task; the harness does not build them")
    if fidelity != "F3":
        return
    decs = [d for d in registry.decisions_of(name)
            if d["fidelity"] == "F2" and d["decision"] == "promote" and d["candidate_sha"] == sha
            and not d["provisional"]]
    if not decs:
        raise HarnessError(f"F3 refused: no non-provisional F2 promotion of {name}@{sha[:10]}")
    if decs[-1]["evidence"].get("harm_flag"):
        ok = registry.query("SELECT 1 FROM events WHERE kind='harm_explained' AND payload_json LIKE ?",
                            (f'%"{sha}"%',))
        if not ok:
            raise HarnessError("F3 refused: F2 harm flag needs `explain` before CONFIRM")
    prior = registry.query("SELECT id FROM runs WHERE candidate_name=? AND fidelity='F3' "
                           "AND purpose='main' AND id != ?", (name, run_id))
    if prior:
        raise HarnessError(f"F3 refused: {name} already has an F3 run ({prior[0]['id']})")
    if registry.query("SELECT 1 FROM evaluations WHERE run_id=?", (run_id,)):
        raise HarnessError(f"F3 refused: {run_id} was already read out")


def check_not_closed(name: str) -> None:
    if name == core.REFERENCE_NAME:
        return
    decs = registry.decisions_of(name)
    if decs and decs[-1]["decision"] == "closed":
        reopened = registry.query("SELECT 1 FROM events WHERE kind='reopened' AND ts > ? AND "
                                  "payload_json LIKE ?", (decs[-1]["created"], f'%"{name}"%'))
        if not reopened:
            raise HarnessError(f"{name} is closed; reopen only on new evidence (`reopen`)")


# --------------------------------------------------------------------------- #
# Validity gates
# --------------------------------------------------------------------------- #
def roc_auc(y, s) -> float:
    y = np.asarray(y).astype(bool)
    s = np.asarray(s, dtype=float)
    npos, nneg = int(y.sum()), int((~y).sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    ss = s[order]
    i = 0
    while i < len(ss):           # average ranks over ties
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1
        i = j + 1
    return float((ranks[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def negative_control(go, log=print) -> Dict:
    """Amendment 2: labels circularly shifted within each training recording; mean
    held-out ROC-AUC over the SCREEN subjects, averaged over the listed seeds;
    fails only above `max`."""
    nc = core.negative_control_spec()
    per_seed, errors = {}, []
    for ps in nc["seeds"]:
        r = go(f"negctl_a2_p{ps}", fidelity=nc["fidelity"], label_mode="circular",
               job_extra={"perm_seed": int(ps), "offset_fraction_range": list(nc["offset_fraction_range"])})
        if r["status"] != "done":
            errors.append(f"perm seed {ps}: {r['error']}")
            continue
        by_subject: Dict[str, List[float]] = {}
        for case, v in load_scores(r["artifact_dir"]).items():
            by_subject.setdefault(core.subject_of(case), []).append(roc_auc(v["y"], v["scores"]))
        per_seed[str(ps)] = {s: float(np.nanmean(a)) for s, a in sorted(by_subject.items())}
    if errors:
        return {"passed": False, "error": "; ".join(errors), "definition": "amendment 2"}
    seed_means = {k: float(np.nanmean(list(v.values()))) for k, v in per_seed.items()}
    stat = float(np.mean(list(seed_means.values())))
    return {"passed": stat <= nc["max"], "statistic": stat, "max": nc["max"], "rule": nc["rule"],
            "per_seed_mean": seed_means, "per_seed_subject": per_seed, "definition": "amendment 2"}


def run_gates(cand_path, seed: int, limits: Dict, task_id=None, main_run=None,
              register=True, root=None, log=print, only=None) -> Dict[str, Dict]:
    """Gates run at fixed settings for every level (determinism and causality on the F0
    smoke folds, the amendment-2 negative control on the SCREEN folds, all at 5 %
    negatives): gate outcomes are properties of the code, which is fixed by its hash.
    ``only`` recomputes just the named cheap gates (static_firewall, negative_control)
    and keeps the others' registry rows."""
    cand_path = Path(cand_path).resolve()
    spec = core.read_spec(cand_path)
    sha = core.candidate_hash(cand_path)
    val = core.protocol()["validity"]
    gates: Dict[str, Dict] = {}
    runs = []

    def go(purpose, fidelity=core.GATE_FIDELITY, **kw):
        log(f" gate run: {purpose} ({fidelity})")
        r = run_candidate(cand_path, fidelity, purpose=purpose, seed=seed,
                          task_id=task_id, limits=limits, register=register, root=root,
                          log=log, **kw)
        runs.append(r)
        return r

    if only is None or "static_firewall" in only:
        findings = core.static_firewall_findings(cand_path)
        gates["static_firewall"] = {"passed": not findings, "findings": findings}
    if only is not None:
        if not set(only) <= {"static_firewall", "negative_control"}:
            raise HarnessError("only static_firewall and negative_control can be recomputed alone")
        if "negative_control" in only:
            gates["negative_control"] = negative_control(go, log)
            killed = [r["kill_reason"] for r in runs if r.get("kill_reason")]
            if killed:
                gates["resource_limits"] = {"passed": False, "kills": killed}
        if register:
            for g, d in gates.items():
                registry.put_gate(sha, seed, g, d["passed"], {k: v for k, v in d.items() if k != "passed"})
        return gates

    if main_run and main_run["fidelity"] == core.GATE_FIDELITY and main_run["seed"] == seed:
        det1 = main_run
        runs.append(main_run)
    else:   # the F0 main run doubles as determinism run 1 (resumed if it already exists)
        det1 = go("main")
    det2 = go("det2")
    if det1["status"] == det2["status"] == "done":
        a, b = load_scores(det1["artifact_dir"]), load_scores(det2["artifact_dir"])
        diff = max(float(np.max(np.abs(a[c]["scores"] - b[c]["scores"]))) for c in a)
        gates["determinism"] = {"passed": diff <= val["determinism_tolerance"] and a.keys() == b.keys(),
                                "max_abs_diff": diff, "tolerance": val["determinism_tolerance"]}
    else:
        gates["determinism"] = {"passed": False, "error": det1["error"] or det2["error"]}

    gates["negative_control"] = negative_control(go, log)

    if spec["causal"]:
        subj = core.fold_subjects(core.GATE_FIDELITY)[0]
        cz = go("causal", causality=True, subjects=[subj])
        if cz["status"] == "done" and det1["status"] == "done":
            pert, orig = load_scores(cz["artifact_dir"]), load_scores(det1["artifact_dir"])
            man = _read_json(Path(cz["artifact_dir"]) / subj / "manifest.json")
            worst, n_checked = 0.0, 0
            for case, cuts in man["cut_times"].items():
                g, wt = orig[case]["groups"].astype(str), orig[case]["window_times"]
                for rec, t in cuts.items():
                    m = (g == rec) & (wt[:, 1] <= t)
                    n_checked += int(m.sum())
                    if m.any():
                        worst = max(worst, float(np.max(np.abs(
                            orig[case]["scores"][m] - pert[case]["scores"][m]))))
            gates["causality"] = {"passed": worst <= val["determinism_tolerance"] and n_checked > 0,
                                  "max_abs_diff_before_cut": worst, "windows_checked": n_checked}
        else:
            gates["causality"] = {"passed": False, "error": cz["error"] or det1["error"]}
    else:
        gates["causality"] = {"passed": True, "skipped": "candidate does not declare causal"}

    killed = [r["kill_reason"] for r in runs if r.get("kill_reason")]
    gates["resource_limits"] = {"passed": not killed, "kills": killed}
    if register:
        for g, d in gates.items():
            registry.put_gate(sha, seed, g, d["passed"], {k: v for k, v in d.items() if k != "passed"})
    return gates


# --------------------------------------------------------------------------- #
# Task execution (what a scheduled worker does)
# --------------------------------------------------------------------------- #
def execute_task(task_id: str, allow_standin: Optional[bool] = None, log=print) -> str:
    from . import adjudicate as adj

    if not core.is_main_checkout():
        raise HarnessError("official runs use the MAIN checkout's harness; run from "
                           f"{core.main_root()}")
    task = registry.get_task(task_id)
    if not task:
        raise HarnessError(f"unknown task {task_id}")
    c = task["contract"]
    if c["kind"] != "candidate":
        raise HarnessError(f"{task_id} is a {c['kind']} task; the harness only executes candidates")
    claimed = any(registry.set_task_status(task_id, "running", expect=st)
                  for st in ("launched", "queued", "awaiting_eval", "failed"))
    if not claimed and task["status"] == "running" and _worker_dead(task_id):
        claimed = registry.set_task_status(task_id, "running", expect="running",
                                           why="reclaimed from a dead worker")
    if not claimed:
        raise HarnessError(f"{task_id} is {task['status']}; not runnable")
    warn_unpinned_evaluator(log)
    cand = str(adj.candidate_path_of(c))
    seed = int(c["inputs"].get("seed", 0))
    limits = c["resources"]
    if allow_standin is None:
        allow_standin = bool(c["inputs"].get("allow_standin_evaluator", False))
    status = "failed"
    try:
        log(f"[{task_id}] waiting for a {limits['slot_class']} slot")
        with acquire_slot(limits["slot_class"], label=task_id):
            log(f"[{task_id}] main run {c['fidelity']}")
            run = run_candidate(cand, c["fidelity"], seed=seed, task_id=task_id, limits=limits,
                                log=log)
            if run["status"] == "done":
                gate_seed = adj.gate_set(core.candidate_hash(cand), seed)[1]
                if gate_seed != seed:   # gates are properties of the code hash
                    log(f"[{task_id}] validity gates: reusing the passed set recorded for this "
                        f"code hash at seed {gate_seed}")
                    registry.event("gates_reused", task_id=task_id, seed=seed, gate_seed=gate_seed)
                else:
                    log(f"[{task_id}] validity gates")
                    run_gates(cand, seed, limits, task_id=task_id, main_run=run, log=log)
        status = adj.evaluate_and_adjudicate(task_id, allow_standin=allow_standin, log=log)
    except adj.EvaluatorMissing as exc:
        log(f"[{task_id}] {exc}")
        status = "awaiting_eval"
    except Exception as exc:  # noqa: BLE001
        registry.event("task_error", task_id=task_id, error=f"{type(exc).__name__}: {exc}")
        log(f"[{task_id}] ERROR {type(exc).__name__}: {exc}")
        status = "failed"
    finally:
        registry.set_task_status(task_id, status)
        try:
            adj.write_frontier()
        except Exception as exc:  # noqa: BLE001
            log(f"frontier not written: {exc}")
        registry.export_snapshot()
    return status


def warn_unpinned_evaluator(log=print) -> bool:
    """Print a warning (never block) while the evaluator hash is not pinned."""
    if registry.query("SELECT 1 FROM events WHERE kind='evaluator_frozen' LIMIT 1"):
        return False
    log(f"WARNING: evaluator hash not pinned in the registry (sdlib/evalcore.py sha "
        f"{core.evaluator_sha()[:12]}); run `freeze-evaluator` once its review is done")
    return True


def _worker_dead(task_id: str) -> bool:
    """True when the process that last set this task to running no longer exists."""
    rows = registry.query("SELECT pid, ts FROM events WHERE kind='task_status' AND task_id=? "
                          "AND payload_json LIKE '%\"running\"%' ORDER BY id DESC LIMIT 1", (task_id,))
    if not rows:
        return True
    try:
        return psutil.Process(rows[0]["pid"]).create_time() > rows[0]["ts"] + 1
    except psutil.Error:
        return True


def schedule(wait: bool = False, max_launch: Optional[int] = None, poll: float = 5.0,
             log=print) -> List[str]:
    """Launch a detached worker for every queued candidate task whose dependencies
    are done. Slots, not the scheduler, bound concurrency. With wait=True, keep
    going until nothing is runnable and every launched worker has exited."""
    if not core.is_main_checkout():
        raise HarnessError("schedule only from the main checkout")
    warn_unpinned_evaluator(log)
    launched, procs = [], []
    while True:
        for t in registry.query("SELECT id FROM tasks WHERE status='queued' ORDER BY created"):
            task = registry.get_task(t["id"])
            c = task["contract"]
            deps = [registry.get_task(d) for d in c["dependencies"]]
            if any(d is None or d["status"] in ("failed", "blocked", "closed") for d in deps):
                registry.set_task_status(task["id"], "blocked", expect="queued",
                                         why="dependency missing or failed")
                continue
            if any(d["status"] != "done" for d in deps) or c["kind"] != "candidate":
                continue
            if max_launch is not None and len(launched) >= max_launch:
                break
            if not registry.set_task_status(task["id"], "launched", expect="queued"):
                continue
            logs = core.art_root() / "logs"
            logs.mkdir(exist_ok=True)
            fh = open(logs / f"{task['id']}.log", "ab")
            flags = 0
            if sys.platform == "win32":
                flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
            p = subprocess.Popen([core.venv_python(), "-u", "-m", "research.harness", "execute", task["id"]],
                                 cwd=str(core.main_root()), stdout=fh, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, creationflags=flags)
            registry.event("worker_launched", task_id=task["id"], pid=p.pid)
            log(f"launched {task['id']} (pid {p.pid})")
            launched.append(task["id"])
            procs.append(p)
        registry.export_snapshot()
        if not wait:
            return launched
        if all(p.poll() is not None for p in procs):
            runnable = registry.query("SELECT id FROM tasks WHERE status='queued'")
            if not runnable or (max_launch is not None and len(launched) >= max_launch):
                return launched
            if not any(_deps_done(r["id"]) for r in runnable):
                return launched
        time.sleep(poll)


def _deps_done(task_id: str) -> bool:
    c = registry.get_task(task_id)["contract"]
    return c["kind"] == "candidate" and all(
        (registry.get_task(d) or {}).get("status") == "done" for d in c["dependencies"])
