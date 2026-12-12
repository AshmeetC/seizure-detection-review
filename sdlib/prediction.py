"""Seizure **prediction** label layer (preictal/interictal), built on the detection pipeline.

Detection asks "is a seizure happening in this window?".  Prediction asks "is a
seizure about to happen?", which is a different labelling of the *same* signal.
Nothing about preprocessing, windowing, or features changes — only the labels and
the cross-validation grouping — so this module is a **pure offline transform of
the cached feature matrices**: no EDF is re-read and no feature is recomputed.
(``config_signature`` in :mod:`sdlib.config` hashes only preprocessing/channels/
windowing/features, so adding the ``prediction:`` block leaves caches valid.)

Definitions, following Maiwald/Winterhalder and the standard prediction literature:

* **SPH** (seizure prediction horizon) — the gap between an alarm and the start of
  the occurrence period.  Intervention time; a seizure occurring *inside* the SPH
  does not count as predicted.
* **SOP** (seizure occurrence period) — the window in which the seizure is
  predicted to occur.  Preictal windows are drawn from ``[onset-SPH-SOP, onset-SPH)``.
* **Postictal exclusion** — time after a seizure ends.  Post-seizure EEG is slowed
  and suppressed, so it is trivially separable from baseline; if it leaks into the
  interictal class the model learns "a seizure just happened" and scores brilliantly
  while predicting nothing.
* **Lead seizure** — a seizure preceded by at least ``lead_gap_hours`` of
  seizure-free time.  Non-lead seizures are excluded as targets because
  "predicting" them is often just detecting the previous seizure's aftermath.

The timeline
------------
CHB-MIT window times are **within-file** (``dataset.PatientDataset.window_times``)
and the group key is the EDF basename, so absolute time must be reconstructed from
the ``File Start Time:`` fields in ``chbNN-summary.txt`` (already captured by
:class:`sdlib.summary_parser.RecordInfo`).  Clocks are wall-clock ``hh:mm:ss`` with
no date, so day rollover is inferred by monotonicity.  **All absolute arithmetic is
float64** — ``window_times`` is float32, which loses precision across multi-hour
timelines.

Patients whose summary carries no ``File Start Time:`` lines cannot be placed on a
clock at all (chb24) and are reported as unusable rather than silently dropped.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .summary_parser import load_patient_records

Interval = Tuple[float, float]

# Window label codes (small ints so they can live in a NumPy array).
INTERICTAL = 0
PREICTAL = 1
ICTAL = 2
POSTICTAL = 3
EXCLUDED = 4

LABEL_NAMES = {
    INTERICTAL: "interictal",
    PREICTAL: "preictal",
    ICTAL: "ictal",
    POSTICTAL: "postictal",
    EXCLUDED: "excluded",
}

_CLOCK_RE = re.compile(r"(\d{1,2})\s*:\s*(\d{1,2})\s*:\s*(\d{1,2})")


def parse_clock(text: Optional[str]) -> Optional[float]:
    """Parse an ``hh:mm:ss`` wall-clock string to seconds since midnight.

    CHB-MIT summaries are not strict: a few files carry hours >= 24 (e.g.
    ``24:12:19``), which we fold modulo 24 h and let the day-rollover logic in
    :func:`build_file_timeline` handle.  Returns ``None`` when unparseable.

    Examples
    --------
    >>> parse_clock("11:42:54")
    42174.0
    >>> parse_clock("24:12:19")     # folded into the next day
    739.0
    >>> parse_clock(None) is None
    True
    """
    if not text:
        return None
    m = _CLOCK_RE.search(str(text))
    if not m:
        return None
    h, mi, s = (int(g) for g in m.groups())
    return float((h % 24) * 3600 + mi * 60 + s)


def build_file_timeline(records: Dict[str, object],
                        order: Optional[Sequence[str]] = None) -> Dict[str, float]:
    """Map each EDF basename to an absolute start time in seconds (float64).

    Summary files list recordings chronologically, so absolute time is
    reconstructed by walking that order and adding a day (86400 s) whenever the
    wall clock moves backwards.  The first placeable file anchors t=0.

    Returns ``{}`` when no file carries a ``File Start Time:`` — the signal that
    the patient cannot be placed on a clock (chb24).
    """
    names = list(order) if order is not None else list(records.keys())
    clocks: List[Tuple[str, float]] = []
    for name in names:
        rec = records.get(name)
        c = parse_clock(getattr(rec, "start_time", None)) if rec is not None else None
        if c is not None:
            clocks.append((name, c))

    if not clocks:
        return {}

    timeline: Dict[str, float] = {}
    day = 0.0
    prev: Optional[float] = None
    base = clocks[0][1]
    for name, c in clocks:
        if prev is not None and c < prev:
            day += 86400.0
        timeline[name] = float(c + day - base)
        prev = c
    return timeline


def file_durations(records: Dict[str, object]) -> Dict[str, float]:
    """Per-file duration in seconds, from ``File End Time`` - ``File Start Time``.

    Falls back to 3600 s (CHB-MIT files are ~1 h) when either clock is missing, and
    adds a day when the end clock wraps past midnight.
    """
    out: Dict[str, float] = {}
    for name, rec in records.items():
        s = parse_clock(getattr(rec, "start_time", None))
        e = parse_clock(getattr(rec, "end_time", None))
        if s is None or e is None:
            out[name] = 3600.0
            continue
        dur = e - s
        if dur < 0:
            dur += 86400.0
        out[name] = float(dur) if dur > 0 else 3600.0
    return out


def recording_coverage(timeline: Dict[str, float],
                       durations: Dict[str, float],
                       max_gap_s: float = 60.0) -> List[Interval]:
    """Merged ``(abs_start, abs_end)`` intervals during which the patient was recorded.

    Gaps between these intervals are times with no EEG — a preictal window may not
    span one.

    ``max_gap_s`` bridges *segmentation* gaps: CHB-MIT stores continuous monitoring
    as ~1 h files whose clocks restart a few seconds after the previous file's
    nominal end (**median 7 s across the cohort**; 507 of 641 inter-file gaps are
    under a minute).  Treating those as breaks would cap every "contiguous" run at
    one hour and make ~60 min of clean pre-onset recording almost unattainable.
    Genuine monitoring breaks — 107 cohort gaps exceed 10 minutes — stay breaks.
    """
    ivs = sorted((t, t + durations.get(name, 3600.0)) for name, t in timeline.items())
    merged: List[Interval] = []
    for s, e in ivs:
        if merged and s <= merged[-1][1] + max_gap_s:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def absolute_seizures(records: Dict[str, object],
                      timeline: Dict[str, float]) -> List[Dict]:
    """All annotated seizures on the absolute timeline, in chronological order.

    Each entry: ``{target_id, file, start, end}`` with ``start``/``end`` absolute
    seconds.  Seizures in files that could not be placed on the clock are skipped.
    """
    out: List[Dict] = []
    for name, rec in records.items():
        if name not in timeline:
            continue
        base = timeline[name]
        for (s, e) in getattr(rec, "seizures", []) or []:
            out.append({"file": name, "start": float(base + s), "end": float(base + e)})
    out.sort(key=lambda d: d["start"])
    for i, sz in enumerate(out):
        sz["target_id"] = f"{sz['file'].split('_')[0].split('.')[0]}_sz{i + 1:02d}"
    return out


def _covering_run_start(t: float, coverage: Sequence[Interval]) -> float:
    """Start of the contiguous recording run containing ``t`` (or ``t`` if outside)."""
    for s, e in coverage:
        if s - 1e-6 <= t <= e + 1e-6:
            return float(s)
    return float(t)


def clean_preonset_seconds(onset: float, prev_end: Optional[float],
                           coverage: Sequence[Interval],
                           postictal_exclusion_s: float) -> float:
    """Length of clean, contiguous, recorded time immediately before ``onset``.

    Walking backwards from onset, the usable stretch is bounded by whichever comes
    first: the start of the contiguous recording run (a gap in the EEG), or the end
    of the previous seizure's postictal shadow.
    """
    limit = _covering_run_start(onset, coverage)
    if prev_end is not None:
        limit = max(limit, prev_end + postictal_exclusion_s)
    return max(0.0, float(onset - limit))


def prediction_params(cfg: Dict) -> Dict[str, float]:
    """Pull the ``prediction:`` block out of a config, with defaults."""
    p = (cfg or {}).get("prediction", {}) or {}
    return {
        "sph_s": float(p.get("sph_minutes", 5.0)) * 60.0,
        "sop_s": float(p.get("sop_minutes", 30.0)) * 60.0,
        "postictal_s": float(p.get("postictal_exclusion_minutes", 30.0)) * 60.0,
        "lead_gap_s": float(p.get("lead_gap_hours", 4.0)) * 3600.0,
        "max_gap_s": float(p.get("max_contiguity_gap_seconds", 60.0)),
    }


def build_target_manifest(data_root: str, patient: str, cfg: Dict) -> Dict:
    """Enumerate a patient's seizures and decide which are usable prediction targets.

    A seizure is a **target** when it is a lead seizure (>= ``lead_gap_hours`` since
    the previous seizure ended, or the first of the record) **and** has at least
    ``sph + sop`` of clean contiguous recorded time before onset.

    Returns a dict with ``usable`` (bool), ``seizures`` (per-seizure detail) and
    aggregate counts.  ``usable`` is False when the patient has no ``File Start
    Time:`` anywhere — the timeline cannot be built.
    """
    par = prediction_params(cfg)
    parsed = load_patient_records(data_root, patient)
    records: Dict[str, object] = parsed["records"]  # type: ignore[assignment]

    timeline = build_file_timeline(records)
    if not timeline:
        return {
            "patient": patient, "usable": False,
            "reason": "no 'File Start Time:' lines - cannot place recordings on a wall clock",
            "seizures": [], "n_seizures": 0, "n_lead": 0, "n_targets": 0,
        }

    durations = file_durations(records)
    coverage = recording_coverage(timeline, durations, par["max_gap_s"])
    szs = absolute_seizures(records, timeline)

    need_s = par["sph_s"] + par["sop_s"]
    prev_end: Optional[float] = None
    detail: List[Dict] = []
    for sz in szs:
        clean = clean_preonset_seconds(sz["start"], prev_end, coverage, par["postictal_s"])
        gap = None if prev_end is None else float(sz["start"] - prev_end)
        is_lead = (gap is None) or (gap >= par["lead_gap_s"])
        detail.append({
            "target_id": sz["target_id"], "file": sz["file"],
            "start": sz["start"], "end": sz["end"],
            "gap_since_prev_s": gap,
            "clean_preonset_s": clean,
            "is_lead": bool(is_lead),
            "is_target": bool(is_lead and clean >= need_s),
        })
        prev_end = sz["end"]

    return {
        "patient": patient,
        "usable": True,
        "seizures": detail,
        "n_seizures": len(detail),
        "n_lead": sum(1 for d in detail if d["is_lead"]),
        "n_targets": sum(1 for d in detail if d["is_target"]),
        "n_clean_15": sum(1 for d in detail if d["clean_preonset_s"] >= 900.0),
        "n_clean_30": sum(1 for d in detail if d["clean_preonset_s"] >= 1800.0),
        "n_clean_60": sum(1 for d in detail if d["clean_preonset_s"] >= 3600.0),
    }


def label_windows(groups: np.ndarray, window_times: np.ndarray,
                  manifest: Dict, cfg: Dict,
                  timeline: Optional[Dict[str, float]] = None,
                  data_root: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Assign a prediction label and a CV group key to every cached window.

    **The group key is the critical part.** For detection the group is the source
    EDF, which is correct because a seizure lies inside one file.  For prediction
    that rule *leaks*: CHB-MIT files are ~1 h, so a 30-minute preictal segment
    routinely begins in the previous file, and grouping by file would put half of
    one seizure's preictal episode in train and half in test — near-identical,
    highly autocorrelated windows on both sides of the split.  All preictal windows
    belonging to one seizure are therefore **one sample**, keyed by ``target_id``.

    Returns ``(labels, group_ids)``, both length ``len(groups)``.  Labels use the
    module constants; ``group_ids`` are strings (``<target_id>`` for preictal,
    ``<patient>_ib<NN>`` for interictal blocks, ``<patient>_x`` otherwise).
    """
    par = prediction_params(cfg)
    patient = manifest.get("patient", "unk")

    if timeline is None:
        if data_root is None:
            raise ValueError("label_windows needs either `timeline` or `data_root`")
        recs = load_patient_records(data_root, patient)["records"]
        timeline = build_file_timeline(recs)  # type: ignore[arg-type]

    groups = np.asarray(groups)
    wt = np.asarray(window_times, dtype=np.float64)   # float64: absolute arithmetic
    n = groups.shape[0]

    # Absolute window centres (a window belongs to whichever state its midpoint is in).
    base = np.array([timeline.get(str(g), np.nan) for g in groups], dtype=np.float64)
    mid = base + (wt[:, 0] + wt[:, 1]) / 2.0

    labels = np.full(n, INTERICTAL, dtype=np.int8)
    gids = np.array([f"{patient}_x"] * n, dtype=object)
    labels[~np.isfinite(mid)] = EXCLUDED

    szs = manifest.get("seizures", []) or []

    # Order matters: later assignments overwrite earlier ones, so paint from the
    # least specific state (near-seizure exclusion) to the most specific (ictal).
    for sz in szs:
        s, e = float(sz["start"]), float(sz["end"])
        # Anything within a lead-gap of a seizure is not clean interictal.
        near = (mid > e) & (mid <= e + par["lead_gap_s"])
        near |= (mid < s) & (mid >= s - par["lead_gap_s"])
        labels[near & (labels == INTERICTAL)] = EXCLUDED

    for sz in szs:
        s, e = float(sz["start"]), float(sz["end"])
        post = (mid > e) & (mid <= e + par["postictal_s"])
        labels[post] = POSTICTAL

    for sz in szs:
        if not sz.get("is_target"):
            continue
        s = float(sz["start"])
        lo, hi = s - par["sph_s"] - par["sop_s"], s - par["sph_s"]
        pre = (mid >= lo) & (mid < hi)
        labels[pre] = PREICTAL
        gids[pre] = sz["target_id"]

    for sz in szs:
        s, e = float(sz["start"]), float(sz["end"])
        ict = (mid >= s) & (mid <= e)
        labels[ict] = ICTAL

    # Interictal blocks: contiguous runs of interictal windows in time order,
    # each its own CV group so blocks never straddle a split.
    inter_idx = np.where(labels == INTERICTAL)[0]
    if inter_idx.size:
        order = inter_idx[np.argsort(mid[inter_idx])]
        block = 0
        prev_t = None
        step = float(np.median(np.diff(np.sort(mid[np.isfinite(mid)])))) if n > 1 else 1.0
        tol = max(step * 4.0, 60.0)
        for i in order:
            t = mid[i]
            if prev_t is not None and (t - prev_t) > tol:
                block += 1
            gids[i] = f"{patient}_ib{block:02d}"
            prev_t = t

    return labels, gids


def summarize_labels(labels: np.ndarray) -> Dict[str, int]:
    """Count windows per label class (handy for reports and tests)."""
    labels = np.asarray(labels)
    return {name: int((labels == code).sum()) for code, name in LABEL_NAMES.items()}


def relabel_for_prediction(data_root: str, patient: str, cfg: Dict,
                           groups: np.ndarray, window_times: np.ndarray
                           ) -> Optional[Dict[str, np.ndarray]]:
    """Turn one patient's cached detection windows into a prediction problem.

    Keeps only ``preictal`` (positive) and ``interictal`` (negative) windows —
    ictal, postictal and excluded windows are dropped, since a *predictor* must
    never be rewarded for recognising a seizure already in progress or its
    aftermath.

    Returns ``None`` when the patient has no usable timeline or no target seizure.
    Otherwise a dict with ``keep`` (bool mask into the original arrays), ``y``
    (0/1 preictal), ``groups`` (``target_id`` / interictal-block keys), plus the
    manifest and label counts.
    """
    manifest = build_target_manifest(data_root, patient, cfg)
    if not manifest.get("usable"):
        return None

    recs = load_patient_records(data_root, patient)["records"]
    timeline = build_file_timeline(recs)  # type: ignore[arg-type]
    labels, gids = label_windows(groups, window_times, manifest, cfg, timeline=timeline)

    keep = (labels == PREICTAL) | (labels == INTERICTAL)
    y = (labels[keep] == PREICTAL).astype(np.int8)
    if y.sum() == 0:
        return None

    # Absolute window times. The detection cache stores times *within* each EDF,
    # which is fine when a group is one file. A preictal segment routinely spans a
    # file boundary, so within-file times would sort and merge incorrectly inside a
    # target group — every downstream consumer (ordering, event merging, elapsed
    # hours) needs one monotonic timeline per patient. float64 throughout: float32
    # loses seconds-level precision across a multi-day recording.
    wt = np.asarray(window_times, dtype=np.float64)
    base = np.array([timeline.get(str(g), np.nan) for g in np.asarray(groups)],
                    dtype=np.float64)
    abs_wt = np.column_stack([base + wt[:, 0], base + wt[:, 1]])

    return {
        "keep": keep,
        "y": y,
        "groups": np.asarray(gids, dtype=object)[keep].astype(str),
        "abs_window_times": abs_wt[keep],
        "labels": labels,
        "manifest": manifest,
        "counts": summarize_labels(labels),
    }
