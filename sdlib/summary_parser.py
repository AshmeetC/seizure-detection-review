"""Parse CHB-MIT ``chbNN-summary.txt`` files.

These text files are the authoritative, human-readable source of seizure
annotations (the binary ``*.edf.seizures`` files encode the same start/end
times less conveniently).  Formats vary slightly across patients:

* single-seizure files use ``Seizure Start Time:`` / ``Seizure End Time:``
* multi-seizure files use ``Seizure 1 Start Time:``, ``Seizure 2 Start Time:`` ...
* a few lines carry stray extra spaces (e.g. ``End Time:  3114 seconds``)
* some patients (montage changes) repeat the ``Channels in EDF Files`` block

This parser is intentionally tolerant: it recomputes the seizure count from the
start/end pairs it actually finds rather than trusting the stated count.
"""
from __future__ import annotations

import os
import re
from typing import Dict, List, Optional, Tuple

_RATE_RE = re.compile(r"Data Sampling Rate:\s*([0-9.]+)", re.IGNORECASE)
_FILE_RE = re.compile(r"File Name:\s*(.+)", re.IGNORECASE)
_FSTART_RE = re.compile(r"File Start Time:\s*(.+)", re.IGNORECASE)
_FEND_RE = re.compile(r"File End Time:\s*(.+)", re.IGNORECASE)
# "Seizure Start Time", "Seizure 1 Start Time", "Seizure  2  Start Time" ...
_SZ_START_RE = re.compile(r"Seizure\s*(?:\d+\s*)?Start Time:\s*([0-9]+)\s*seconds", re.IGNORECASE)
_SZ_END_RE = re.compile(r"Seizure\s*(?:\d+\s*)?End Time:\s*([0-9]+)\s*seconds", re.IGNORECASE)


class RecordInfo:
    """Metadata for one EDF recording."""

    __slots__ = ("name", "start_time", "end_time", "seizures")

    def __init__(self, name: str):
        self.name: str = name
        self.start_time: Optional[str] = None
        self.end_time: Optional[str] = None
        self.seizures: List[Tuple[int, int]] = []  # list of (start_sec, end_sec)

    @property
    def n_seizures(self) -> int:
        return len(self.seizures)

    def __repr__(self) -> str:
        return f"RecordInfo({self.name}, seizures={self.seizures})"


def parse_summary(path: str) -> Dict[str, object]:
    """Parse a summary file.

    Returns
    -------
    dict with keys:
        ``sampling_rate`` : float
        ``records``       : dict mapping EDF basename -> RecordInfo
    """
    sampling_rate = 256.0
    records: Dict[str, RecordInfo] = {}
    cur: Optional[RecordInfo] = None
    starts: List[int] = []
    ends: List[int] = []

    def _flush() -> None:
        if cur is not None:
            # Pair starts with ends in order; tolerate a missing trailing value.
            cur.seizures = [(s, e) for s, e in zip(starts, ends)]

    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue

            m = _RATE_RE.search(line)
            if m:
                try:
                    sampling_rate = float(m.group(1))
                except ValueError:
                    pass
                continue

            m = _FILE_RE.match(line)
            if m:
                _flush()
                name = m.group(1).strip()
                cur = RecordInfo(name)
                records[name] = cur
                starts, ends = [], []
                continue

            if cur is None:
                continue

            m = _FSTART_RE.match(line)
            if m:
                cur.start_time = m.group(1).strip()
                continue
            m = _FEND_RE.match(line)
            if m:
                cur.end_time = m.group(1).strip()
                continue

            m = _SZ_START_RE.search(line)
            if m:
                starts.append(int(m.group(1)))
                continue
            m = _SZ_END_RE.search(line)
            if m:
                ends.append(int(m.group(1)))
                continue

    _flush()
    return {"sampling_rate": sampling_rate, "records": records}


def summary_path_for(data_root: str, patient: str) -> str:
    """Return the conventional summary-file path for a patient (e.g. chb01-summary.txt)."""
    return os.path.join(data_root, patient, f"{patient}-summary.txt")


def load_patient_records(data_root: str, patient: str) -> Dict[str, object]:
    """Convenience wrapper: parse the summary file for ``patient``.

    Returns an empty record set (not an error) if the summary file is missing,
    so recordings without annotations are simply treated as seizure-free.
    """
    path = summary_path_for(data_root, patient)
    if not os.path.exists(path):
        return {"sampling_rate": 256.0, "records": {}}
    return parse_summary(path)
