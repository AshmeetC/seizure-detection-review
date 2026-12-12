#!/usr/bin/env python3
"""Dataset sanity-check / overview for CHB-MIT.

Walks the dataset, parses every patient's summary file, reads EDF headers, and
reports per-patient statistics: number of recordings, recording hours, seizure
recordings, seizure count, total seizure seconds, and how many of the canonical
18 channels are available.  Writes ``<output_dir>/dataset_overview.csv``.

Usage:
    python explore.py                      # uses ./config.yaml defaults
    python explore.py --data-root /path/to/CHBMIT
"""
from __future__ import annotations

import argparse
import os
import re
import sys

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_DIR)

from sdlib.config import load_config  # noqa: E402
from sdlib.edf import read_edf_header  # noqa: E402
from sdlib.preprocess import select_canonical_channels  # noqa: E402
from sdlib.summary_parser import load_patient_records  # noqa: E402


def _resolve(path: str) -> str:
    return path if os.path.isabs(path) else os.path.normpath(os.path.join(PROJECT_DIR, path))


def discover_patients(data_root: str):
    pat = re.compile(r"^chb\d+$")
    return sorted(d for d in os.listdir(data_root)
                  if pat.match(d) and os.path.isdir(os.path.join(data_root, d)))


def main() -> int:
    ap = argparse.ArgumentParser(description="CHB-MIT dataset overview")
    ap.add_argument("--config", default=os.path.join(PROJECT_DIR, "config.yaml"))
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--output-dir", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config if os.path.exists(args.config) else None)
    data_root = _resolve(args.data_root or cfg["data_root"])
    output_dir = _resolve(args.output_dir or cfg["output_dir"])
    os.makedirs(output_dir, exist_ok=True)

    if not os.path.isdir(data_root):
        print(f"ERROR: data_root not found: {data_root}", file=sys.stderr)
        return 2

    patients = discover_patients(data_root)
    print(f"Dataset root : {data_root}")
    print(f"Patients     : {len(patients)}  ({', '.join(patients)})\n")

    rows = []
    header = (f"{'patient':<8}{'files':>6}{'hours':>8}{'sz_files':>9}"
              f"{'seizures':>9}{'sz_secs':>8}{'canon_ch':>9}")
    print(header)
    print("-" * len(header))

    tot_files = tot_hours = tot_szfiles = tot_sz = tot_szsecs = 0
    for p in patients:
        recs = load_patient_records(data_root, p)["records"]
        edfs = sorted(f for f in os.listdir(os.path.join(data_root, p)) if f.endswith(".edf"))
        n_files = len(edfs)
        hours = 0.0
        canon = None
        for f in edfs:
            try:
                h = read_edf_header(os.path.join(data_root, p, f))
                hours += h["duration_s"] / 3600.0
                if canon is None:
                    canon = len(select_canonical_channels(h["labels"]))
            except Exception:
                continue
        sz_files = sum(1 for r in recs.values() if r.n_seizures > 0)
        seizures = sum(r.n_seizures for r in recs.values())
        sz_secs = sum((e - s) for r in recs.values() for (s, e) in r.seizures)

        rows.append({
            "patient": p, "n_files": n_files, "hours": round(hours, 2),
            "seizure_files": sz_files, "seizures": seizures,
            "seizure_seconds": sz_secs, "canonical_channels": canon if canon is not None else 0,
        })
        print(f"{p:<8}{n_files:>6}{hours:>8.1f}{sz_files:>9}{seizures:>9}{sz_secs:>8}"
              f"{(canon if canon is not None else 0):>9}")
        tot_files += n_files
        tot_hours += hours
        tot_szfiles += sz_files
        tot_sz += seizures
        tot_szsecs += sz_secs

    print("-" * len(header))
    print(f"{'TOTAL':<8}{tot_files:>6}{tot_hours:>8.1f}{tot_szfiles:>9}{tot_sz:>9}{tot_szsecs:>8}")

    out_csv = os.path.join(output_dir, "dataset_overview.csv")
    try:
        import pandas as pd
        pd.DataFrame(rows).to_csv(out_csv, index=False)
    except Exception:
        import csv
        with open(out_csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    print(f"\nWrote {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
