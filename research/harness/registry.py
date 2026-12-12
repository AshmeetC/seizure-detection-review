"""SQLite registry: tasks, runs, folds, gates, evaluations, decisions, events.

The events table is append-only (triggers abort UPDATE and DELETE). Every
mutating CLI command ends with ``export_snapshot()``, which writes the whole
registry to research/registry_snapshot.json (git-tracked) so state survives the
machine.
"""
from __future__ import annotations

import json
import os
import sqlite3
import time
from contextlib import contextmanager
from typing import Dict, Iterable, List, Optional

from . import core

SCHEMA = """
CREATE TABLE IF NOT EXISTS tasks (
  id TEXT PRIMARY KEY, kind TEXT NOT NULL, title TEXT, fidelity TEXT,
  candidate TEXT, status TEXT NOT NULL, contract_json TEXT NOT NULL,
  contract_sha TEXT NOT NULL, workspace TEXT, created REAL, updated REAL);
CREATE TABLE IF NOT EXISTS runs (
  id TEXT PRIMARY KEY, task_id TEXT, candidate_name TEXT, candidate_sha TEXT,
  candidate_path TEXT, fidelity TEXT, purpose TEXT, seed INTEGER, status TEXT,
  artifact_dir TEXT, started REAL, finished REAL, error TEXT, kill_reason TEXT);
CREATE TABLE IF NOT EXISTS folds (
  run_id TEXT, subject TEXT, status TEXT, wall_s REAL, fit_s REAL, predict_s REAL,
  peak_rss_gb REAL, manifest_sha TEXT, error TEXT, updated REAL,
  PRIMARY KEY (run_id, subject));
CREATE TABLE IF NOT EXISTS gates (
  candidate_sha TEXT, seed INTEGER, gate TEXT, passed INTEGER, detail_json TEXT,
  created REAL, PRIMARY KEY (candidate_sha, seed, gate));
CREATE TABLE IF NOT EXISTS evaluations (
  id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, kind TEXT, other_run_id TEXT,
  evaluator_sha TEXT, evaluator_version TEXT, standin INTEGER, report_json TEXT,
  created REAL);
CREATE TABLE IF NOT EXISTS decisions (
  id INTEGER PRIMARY KEY AUTOINCREMENT, task_id TEXT, candidate_name TEXT,
  candidate_sha TEXT, fidelity TEXT, decision TEXT, rule TEXT, provisional INTEGER,
  evidence_json TEXT, created REAL);
CREATE TABLE IF NOT EXISTS events (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, pid INTEGER, kind TEXT NOT NULL,
  task_id TEXT, run_id TEXT, payload_json TEXT);
CREATE TRIGGER IF NOT EXISTS events_no_update BEFORE UPDATE ON events
  BEGIN SELECT RAISE(ABORT, 'events are append-only'); END;
CREATE TRIGGER IF NOT EXISTS events_no_delete BEFORE DELETE ON events
  BEGIN SELECT RAISE(ABORT, 'events are append-only'); END;
"""

# Columns added after the first registry was created (protocol amendment 1).
MIGRATIONS = (("runs", "adaptation", "TEXT"), ("evaluations", "adaptation", "TEXT"),
              ("decisions", "adaptation", "TEXT"), ("folds", "cpu_s", "REAL"),
              ("runs", "slot_class", "TEXT"))

TABLES = ("tasks", "runs", "folds", "gates", "evaluations", "decisions", "events")


def connect() -> sqlite3.Connection:
    conn = sqlite3.connect(str(core.registry_path()), timeout=60, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=60000")
    conn.executescript(SCHEMA)
    for table, col, typ in MIGRATIONS:
        cols = {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}
        if col not in cols:
            try:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {typ}")
            except sqlite3.OperationalError:
                pass  # added concurrently
    return conn


@contextmanager
def db():
    conn = connect()
    try:
        yield conn
    finally:
        conn.close()


def _retry(fn):
    for i in range(20):
        try:
            return fn()
        except sqlite3.OperationalError as exc:
            if "locked" not in str(exc) and "busy" not in str(exc):
                raise
            time.sleep(0.2 * (i + 1))
    return fn()


def execute(sql: str, args: Iterable = ()) -> None:
    with db() as conn:
        _retry(lambda: conn.execute(sql, tuple(args)))


def query(sql: str, args: Iterable = ()) -> List[Dict]:
    with db() as conn:
        return [dict(r) for r in conn.execute(sql, tuple(args)).fetchall()]


def event(kind: str, task_id: Optional[str] = None, run_id: Optional[str] = None, **payload):
    execute("INSERT INTO events (ts, pid, kind, task_id, run_id, payload_json) VALUES (?,?,?,?,?,?)",
            (time.time(), os.getpid(), kind, task_id, run_id, json.dumps(payload, default=str)))


# --------------------------------------------------------------------------- #
# Tasks
# --------------------------------------------------------------------------- #
def put_task(contract: Dict, contract_sha: str) -> None:
    now = time.time()
    existing = get_task(contract["id"])
    status = existing["status"] if existing else contract.get("status", "queued")
    execute("""INSERT INTO tasks (id, kind, title, fidelity, candidate, status, contract_json,
               contract_sha, workspace, created, updated) VALUES (?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(id) DO UPDATE SET kind=excluded.kind, title=excluded.title,
               fidelity=excluded.fidelity, candidate=excluded.candidate,
               contract_json=excluded.contract_json, contract_sha=excluded.contract_sha,
               workspace=COALESCE(excluded.workspace, tasks.workspace), updated=excluded.updated""",
            (contract["id"], contract["kind"], contract["title"], contract.get("fidelity"),
             (contract.get("inputs") or {}).get("candidate"), status, json.dumps(contract),
             contract_sha, contract.get("workspace"), now, now))
    event("task_registered" if not existing else "task_updated", task_id=contract["id"],
          contract_sha=contract_sha)


def get_task(task_id: str) -> Optional[Dict]:
    rows = query("SELECT * FROM tasks WHERE id=?", (task_id,))
    if not rows:
        return None
    row = rows[0]
    row["contract"] = json.loads(row["contract_json"])
    return row


def set_task_status(task_id: str, status: str, expect: Optional[str] = None, **why) -> bool:
    """Set status; with ``expect`` only if the current status matches (atomic claim)."""
    with db() as conn:
        if expect is None:
            cur = _retry(lambda: conn.execute("UPDATE tasks SET status=?, updated=? WHERE id=?",
                                              (status, time.time(), task_id)))
        else:
            cur = _retry(lambda: conn.execute(
                "UPDATE tasks SET status=?, updated=? WHERE id=? AND status=?",
                (status, time.time(), task_id, expect)))
        ok = cur.rowcount == 1
    if ok:
        event("task_status", task_id=task_id, status=status, **why)
    return ok


# --------------------------------------------------------------------------- #
# Runs and folds
# --------------------------------------------------------------------------- #
def put_run(run: Dict) -> None:
    cols = ("id", "task_id", "candidate_name", "candidate_sha", "candidate_path", "fidelity",
            "purpose", "seed", "status", "artifact_dir", "started", "finished", "error",
            "kill_reason", "adaptation", "slot_class")
    vals = [run.get(c) for c in cols]
    execute(f"INSERT OR REPLACE INTO runs ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
            vals)


def get_run(run_id: str) -> Optional[Dict]:
    rows = query("SELECT * FROM runs WHERE id=?", (run_id,))
    return rows[0] if rows else None


def put_fold(run_id: str, subject: str, **f) -> None:
    execute("""INSERT OR REPLACE INTO folds (run_id, subject, status, wall_s, fit_s, predict_s,
               peak_rss_gb, manifest_sha, error, updated, cpu_s) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (run_id, subject, f.get("status"), f.get("wall_s"), f.get("fit_s"),
             f.get("predict_s"), f.get("peak_rss_gb"), f.get("manifest_sha"), f.get("error"),
             time.time(), f.get("cpu_s")))


def folds_of(run_id: str) -> List[Dict]:
    return query("SELECT * FROM folds WHERE run_id=? ORDER BY subject", (run_id,))


# --------------------------------------------------------------------------- #
# Gates, evaluations, decisions
# --------------------------------------------------------------------------- #
def put_gate(candidate_sha: str, seed: int, gate: str, passed: bool, detail: Dict) -> None:
    execute("INSERT OR REPLACE INTO gates VALUES (?,?,?,?,?,?)",
            (candidate_sha, seed, gate, int(bool(passed)), json.dumps(detail, default=str),
             time.time()))
    event("gate", gate=gate, candidate_sha=candidate_sha, passed=bool(passed))


def gates_of(candidate_sha: str, seed: int) -> Dict[str, Dict]:
    rows = query("SELECT * FROM gates WHERE candidate_sha=? AND seed=?", (candidate_sha, seed))
    return {r["gate"]: {"passed": bool(r["passed"]), **json.loads(r["detail_json"])} for r in rows}


def gate_seeds(candidate_sha: str) -> List[int]:
    rows = query("SELECT DISTINCT seed FROM gates WHERE candidate_sha=? ORDER BY seed", (candidate_sha,))
    return [r["seed"] for r in rows]


def add_evaluation(run_id: str, kind: str, report: Dict, ev_sha: str, ev_version: str,
                   standin: bool, other_run_id: Optional[str] = None,
                   adaptation: Optional[str] = None) -> int:
    with db() as conn:
        cur = _retry(lambda: conn.execute(
            """INSERT INTO evaluations (run_id, kind, other_run_id, evaluator_sha,
               evaluator_version, standin, report_json, created, adaptation)
               VALUES (?,?,?,?,?,?,?,?,?)""",
            (run_id, kind, other_run_id, ev_sha, ev_version, int(standin),
             json.dumps(report, default=_np_default), time.time(), adaptation)))
        eid = cur.lastrowid
    event("evaluation", run_id=run_id, eval_kind=kind, evaluator_sha=ev_sha, other=other_run_id)
    return eid


def latest_evaluation(run_id: str, kind: str = "cohort") -> Optional[Dict]:
    rows = query("SELECT * FROM evaluations WHERE run_id=? AND kind=? ORDER BY id DESC LIMIT 1",
                 (run_id, kind))
    if not rows:
        return None
    rows[0]["report"] = json.loads(rows[0]["report_json"])
    return rows[0]


def add_decision(task_id, name, sha, fidelity, decision, rule, provisional, evidence,
                 adaptation=None) -> None:
    execute("""INSERT INTO decisions (task_id, candidate_name, candidate_sha, fidelity, decision,
               rule, provisional, evidence_json, created, adaptation) VALUES (?,?,?,?,?,?,?,?,?,?)""",
            (task_id, name, sha, fidelity, decision, rule, int(provisional),
             json.dumps(evidence, default=_np_default), time.time(), adaptation))
    event("decision", task_id=task_id, candidate=name, fidelity=fidelity, decision=decision,
          rule=rule)


def decisions_of(name: str) -> List[Dict]:
    rows = query("SELECT * FROM decisions WHERE candidate_name=? ORDER BY id", (name,))
    for r in rows:
        r["evidence"] = json.loads(r["evidence_json"])
    return rows


def _np_default(o):
    try:
        import numpy as np
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
    except ImportError:
        pass
    return str(o)


# --------------------------------------------------------------------------- #
# Snapshot
# --------------------------------------------------------------------------- #
def export_snapshot(path=None) -> str:
    path = str(path or core.snapshot_path())
    out = {"exported": time.strftime("%Y-%m-%dT%H:%M:%S"), "registry": str(core.registry_path()),
           "protocol_sha": core.sha256_file(core.protocol_path())}
    with db() as conn:
        for t in TABLES:
            rows = [dict(r) for r in conn.execute(f"SELECT * FROM {t}").fetchall()]
            for r in rows:
                for k in list(r):
                    if k.endswith("_json") and r[k]:
                        r[k[:-5]] = json.loads(r.pop(k))
            out[t] = rows
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, default=str)
    for i in range(20):
        try:
            os.replace(tmp, path)
            break
        except PermissionError:
            time.sleep(0.25)
    return path
