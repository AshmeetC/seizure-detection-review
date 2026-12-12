"""Task contracts: research/contracts/<task_id>.json, validated against schema.json."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

from . import core

SCHEMA_PATH = core.REPO_ROOT / "research" / "contracts" / "schema.json"


def resolve_candidate(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else core.main_root() / p


def validate(contract: Dict, filename: str = None) -> List[str]:
    """Return a list of problems (empty = valid). Schema first, then semantics."""
    import jsonschema

    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    errors = [f"{'/'.join(map(str, e.path)) or '<root>'}: {e.message}"
              for e in jsonschema.Draft202012Validator(schema).iter_errors(contract)]
    if errors:
        return errors
    if filename and Path(filename).stem != contract["id"]:
        errors.append(f"file name {Path(filename).name} does not match id {contract['id']}")
    res = contract["resources"]
    if res["gpu"] != (res["slot_class"] == "gpu"):
        errors.append("resources.gpu must be true exactly when slot_class is 'gpu'")
    if contract["id"] in contract["dependencies"]:
        errors.append("a task cannot depend on itself")
    if contract["kind"] == "candidate":
        cand = contract["inputs"].get("candidate")
        if not cand:
            errors.append("candidate tasks need inputs.candidate")
        elif contract["status"] == "draft":
            pass   # the worker writes the file later; re-checked when moved to queued
        elif not resolve_candidate(cand).is_file():
            errors.append(f"inputs.candidate not found: {cand}")
        else:
            try:
                core.read_spec(resolve_candidate(cand))
            except core.HarnessError as exc:
                errors.append(str(exc))
        if contract["fidelity"] is None:
            errors.append("candidate tasks need a fidelity")
    return errors


def load(path) -> Tuple[Dict, str]:
    """Load and validate; raises HarnessError listing every problem."""
    raw = Path(path).read_bytes()
    try:
        contract = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise core.HarnessError(f"{path}: not JSON: {exc}") from exc
    problems = validate(contract, str(path))
    if problems:
        raise core.HarnessError(f"{path}: invalid contract:\n  " + "\n  ".join(problems))
    return contract, core.sha256_bytes(raw)
