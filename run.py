#!/usr/bin/env python3
"""Train + evaluate patient-specific seizure detectors on CHB-MIT.

Examples
--------
    # Quick test: one patient, first 6 EDF files only
    python run.py --patients chb01 --limit-files 6

    # One patient, full data
    python run.py --patients chb01

    # A few patients
    python run.py --patients chb01,chb05,chb10

    # Everyone (long!)
    python run.py --patients all

Results are written under ``output_dir/<patient>/`` and an aggregate
``output_dir/summary.csv`` / ``summary.md`` is produced across all patients run.
"""
from __future__ import annotations

import argparse
import logging
import os
import re
import sys
import time

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_DIR)

from sdlib.config import load_config  # noqa: E402
from sdlib.train import train_patient  # noqa: E402


def _resolve(path: str) -> str:
    return path if os.path.isabs(path) else os.path.normpath(os.path.join(PROJECT_DIR, path))


def discover_patients(data_root: str):
    pat = re.compile(r"^chb\d+$")
    return sorted(d for d in os.listdir(data_root)
                  if pat.match(d) and os.path.isdir(os.path.join(data_root, d)))


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(PROJECT_DIR, "config.yaml"),
                    help="Path to YAML config (default: ./config.yaml)")
    ap.add_argument("--data-root", default=None, help="Override dataset root")
    ap.add_argument("--output-dir", default=None, help="Override output directory")
    ap.add_argument("--patients", default="all",
                    help="'all' or a comma-separated list, e.g. chb01,chb05. "
                         "In --cross-patient mode this restricts which held-out "
                         "LOPO folds THIS process computes (each fold still pools "
                         "all OTHER cached patients) for parallel fan-out.")
    ap.add_argument("--cross-patient", action="store_true",
                    help="Cross-patient leave-one-patient-out (LOPO) mode: for each "
                         "held-out patient, pool all OTHER patients' cached windows, "
                         "train one model, and test on the held-out patient.")
    ap.add_argument("--mode", default=None, choices=["patient_specific", "cross_patient"],
                    help="Run mode (alias for --cross-patient when set to cross_patient).")
    ap.add_argument("--cache-dir", default=None,
                    help="(cross-patient) Directory of per-patient feature caches to "
                         "pool from. Default: <output-dir>/cache. Use to pool a shared "
                         "cache while writing LOPO results to a separate --output-dir.")
    ap.add_argument("--model", default=None, choices=["hist_gb", "random_forest", "svm"],
                    help="Override model.type")
    ap.add_argument("--limit-files", type=int, default=None,
                    help="Cap EDF files per patient (quick tests)")
    ap.add_argument("--n-splits", type=int, default=None, help="Override CV folds")
    ap.add_argument("--no-cache", action="store_true", help="Disable feature caching")
    ap.add_argument("--list", action="store_true", help="List patients and exit")
    ap.add_argument("-v", "--verbose", action="store_true")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    cfg = load_config(args.config if os.path.exists(args.config) else None)
    if args.data_root:
        cfg["data_root"] = args.data_root
    if args.output_dir:
        cfg["output_dir"] = args.output_dir
    if args.model:
        cfg["model"]["type"] = args.model
    if args.limit_files is not None:
        cfg["runtime"]["limit_files"] = args.limit_files
    if args.n_splits is not None:
        cfg["evaluation"]["n_splits"] = args.n_splits
    if args.no_cache:
        cfg["runtime"]["cache_features"] = False
    if args.cache_dir:
        cfg.setdefault("crosspatient", {})["cache_dir"] = _resolve(args.cache_dir)

    cfg["data_root"] = _resolve(cfg["data_root"])
    cfg["output_dir"] = _resolve(cfg["output_dir"])
    os.makedirs(cfg["output_dir"], exist_ok=True)

    if not os.path.isdir(cfg["data_root"]):
        print(f"ERROR: data_root not found: {cfg['data_root']}", file=sys.stderr)
        return 2

    all_patients = discover_patients(cfg["data_root"])
    if args.list:
        print("\n".join(all_patients))
        return 0

    cross_patient = args.cross_patient or args.mode == "cross_patient"
    if cross_patient:
        return _run_cross_patient(cfg, args)

    if args.patients.strip().lower() == "all":
        patients = all_patients
    else:
        patients = [p.strip() for p in args.patients.split(",") if p.strip()]
        unknown = [p for p in patients if p not in all_patients]
        if unknown:
            print(f"WARNING: not found in dataset and skipped: {unknown}", file=sys.stderr)
            patients = [p for p in patients if p in all_patients]
    if not patients:
        print("No valid patients to run.", file=sys.stderr)
        return 2

    print(f"Model        : {cfg['model']['type']}")
    print(f"Data root    : {cfg['data_root']}")
    print(f"Output dir   : {cfg['output_dir']}")
    print(f"Patients     : {len(patients)} -> {', '.join(patients)}")
    print(f"Window       : {cfg['windowing']['window_seconds']}s, "
          f"overlap {cfg['windowing']['overlap']}, "
          f"label thr {cfg['windowing']['label_overlap_threshold']}\n")

    try:
        from tqdm import tqdm
        iterator = tqdm(patients, desc="patients", unit="patient")
    except Exception:
        iterator = patients

    results = []
    for patient in iterator:
        t0 = time.time()
        try:
            summary = train_patient(cfg["data_root"], patient, cfg)
        except Exception as exc:
            logging.exception("Failed on %s", patient)
            summary = {"patient": patient, "status": f"error: {exc}"}
        if summary is None:
            summary = {"patient": patient, "status": "no_data"}
        summary["seconds"] = round(time.time() - t0, 1)
        results.append(summary)
        _print_one(summary)

    _write_summary(results, cfg["output_dir"])
    return 0


def _run_cross_patient(cfg: dict, args) -> int:
    """Cross-patient LOPO driver. Honors --patients to restrict held-out folds.

    Each held-out fold pools ALL OTHER cached patients (from outputs/cache/) for
    training, so a worker can compute a subset of folds independently. With
    --patients all (or omitted) every cached patient is a held-out fold.
    """
    from sdlib.crosspatient import run_cross_patient
    from sdlib.dataset import cached_patients

    universe = cached_patients(cfg)
    if not universe:
        print("ERROR: no cached feature matrices at the current config signature "
              f"under {os.path.join(cfg['output_dir'], 'cache')}. Build caches with "
              "a normal run.py run first (cross-patient never recomputes features).",
              file=sys.stderr)
        return 2

    if args.patients.strip().lower() == "all":
        holdouts = None  # all cached patients are held-out folds
        requested = list(universe)
    else:
        requested = [p.strip() for p in args.patients.split(",") if p.strip()]
        holdouts = requested

    print("Mode         : cross_patient (leave-one-patient-out)")
    print(f"Model        : {cfg['model']['type']}")
    print(f"Output dir   : {cfg['output_dir']}")
    print(f"Cached pool  : {len(universe)} -> {', '.join(universe)}")
    cp = cfg.get("crosspatient", {})
    print(f"Normalize    : {cp.get('normalize', True)} (scope={cp.get('normalize_scope', 'per_patient')})")
    strat = cp.get("threshold_strategy") or cfg["evaluation"].get("threshold_strategy")
    tsrc = cp.get("threshold_source", "train")
    src_note = {"train": "leakage-free (inner train-patient validation)",
                "fixed": "leakage-free (fixed)",
                "holdout": "ORACLE - tuned on held-out labels (leaks)"}.get(tsrc, tsrc)
    print(f"Threshold    : {strat} | source={tsrc} [{src_note}]")
    print(f"Held-out     : {'all cached' if holdouts is None else ', '.join(requested)}\n")

    t0 = time.time()
    results = run_cross_patient(cfg, holdout_patients=holdouts)
    for s in results:
        s.setdefault("seconds", round((time.time() - t0) / max(1, len(results)), 1))
        _print_one(s)

    _write_summary(results, cfg["output_dir"])
    return 0


def _print_one(s: dict) -> None:
    if s.get("status") != "ok":
        print(f"  {s['patient']}: {s.get('status')}")
        return
    print(f"  {s['patient']}: ROC-AUC {s.get('roc_auc', float('nan')):.3f} | "
          f"PR-AUC {s.get('pr_auc', float('nan')):.3f} | "
          f"win-sens {s.get('sensitivity', float('nan')):.3f} | "
          f"FA/h {s.get('false_alarms_per_hour', float('nan')):.2f} | "
          f"{s.get('n_seizure', 0)} sz win | {s.get('seconds', 0)}s")
    print(f"        events: {s.get('n_detected_events', 0)}/{s.get('n_true_events', 0)} detected "
          f"(evt-sens {s.get('event_sensitivity', float('nan')):.3f}) | "
          f"evt-FA/h {s.get('event_false_alarms_per_hour', float('nan')):.2f} | "
          f"latency {s.get('mean_detection_latency_s', float('nan')):.1f}s | "
          f"thr {s.get('threshold', float('nan')):.3f}")


def _write_summary(results, output_dir: str) -> None:
    cols = ["patient", "status", "n_windows", "n_seizure", "n_files_used",
            "n_seizure_files", "n_splits_used", "roc_auc", "pr_auc",
            "sensitivity", "specificity", "precision", "f1", "balanced_acc",
            "false_alarms_per_hour",
            "threshold_strategy", "threshold_source_cfg", "threshold",
            "n_true_events", "n_detected_events", "event_sensitivity",
            "n_false_alarms", "event_false_alarms_per_hour",
            "mean_detection_latency_s",
            "oracle_threshold", "oracle_event_sensitivity",
            "oracle_event_false_alarms_per_hour", "seconds"]

    # CSV
    import csv
    csv_path = os.path.join(output_dir, "summary.csv")
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in results:
            w.writerow(r)

    # Markdown + mean of the "ok" rows
    ok = [r for r in results if r.get("status") == "ok"]
    md_path = os.path.join(output_dir, "summary.md")
    with open(md_path, "w") as fh:
        fh.write("# CHB-MIT patient-specific results\n\n")
        fh.write("Window-level ranking metrics plus event-level clinical metrics "
                 "(events detected, false alarms/hour, mean detection latency) after "
                 "per-patient threshold tuning and temporal post-processing.\n\n")
        fh.write("| patient | ROC-AUC | PR-AUC | win-sens | FA/h (win) | "
                 "events detected | evt-sens | evt-FA/h | latency (s) |\n")
        fh.write("|---|---|---|---|---|---|---|---|---|\n")
        for r in results:
            if r.get("status") != "ok":
                fh.write(f"| {r['patient']} | {r.get('status')} | | | | | | | |\n")
                continue
            fh.write(f"| {r['patient']} | {r.get('roc_auc', float('nan')):.3f} | "
                     f"{r.get('pr_auc', float('nan')):.3f} | "
                     f"{r.get('sensitivity', float('nan')):.3f} | "
                     f"{r.get('false_alarms_per_hour', float('nan')):.2f} | "
                     f"{r.get('n_detected_events', 0)}/{r.get('n_true_events', 0)} | "
                     f"{r.get('event_sensitivity', float('nan')):.3f} | "
                     f"{r.get('event_false_alarms_per_hour', float('nan')):.2f} | "
                     f"{r.get('mean_detection_latency_s', float('nan')):.1f} |\n")
        if ok:
            import numpy as np
            def _m(k):
                vals = [r[k] for r in ok if isinstance(r.get(k), (int, float))
                        and not (isinstance(r.get(k), float) and np.isnan(r[k]))]
                return float(np.mean(vals)) if vals else float("nan")
            fh.write(f"\n**Mean over {len(ok)} patients** — "
                     f"ROC-AUC {_m('roc_auc'):.3f}, PR-AUC {_m('pr_auc'):.3f}, "
                     f"win-sens {_m('sensitivity'):.3f}, win-FA/hour {_m('false_alarms_per_hour'):.2f}; "
                     f"event-sensitivity {_m('event_sensitivity'):.3f}, "
                     f"event-FA/hour {_m('event_false_alarms_per_hour'):.2f}, "
                     f"latency {_m('mean_detection_latency_s'):.1f}s\n")

    print(f"\nWrote {csv_path}")
    print(f"Wrote {md_path}")


if __name__ == "__main__":
    raise SystemExit(main())
