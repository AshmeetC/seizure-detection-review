"""Turn a patient's recordings into a machine-learning dataset.

For each EDF of a patient we:
  1. load + preprocess (canonical channels, filtered),
  2. slide a window of ``window_seconds`` with ``overlap`` fractional overlap,
  3. label each window seizure(1)/non-seizure(0) by its overlap with the
     annotated seizure intervals,
  4. extract a feature vector per window.

The per-window ``group`` is the source EDF basename.  Grouping by recording is
what makes the cross-validation leakage-safe: consecutive windows are highly
correlated, so windows from one recording must never be split across train/test.
"""
from __future__ import annotations

import glob
import logging
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .config import config_signature
from .features import extract_features, feature_names
from .preprocess import load_and_preprocess
from .summary_parser import load_patient_records

logger = logging.getLogger("sdlib.dataset")


@dataclass
class PatientDataset:
    X: np.ndarray              # (n_windows, n_features) float32
    y: np.ndarray              # (n_windows,) int8
    groups: np.ndarray         # (n_windows,) str  - source EDF basename
    feature_names: List[str]
    window_times: np.ndarray   # (n_windows, 2) float - (start_s, end_s) within its file
    step_seconds: float        # time between consecutive window starts
    patient: str
    n_files_used: int
    n_files_skipped: int

    @property
    def n_seizure_files(self) -> int:
        return len(set(self.groups[self.y == 1]))


def list_patient_files(data_root: str, patient: str) -> List[str]:
    pattern = os.path.join(data_root, patient, "*.edf")
    return sorted(glob.glob(pattern))


def _label_window(t0: float, t1: float,
                  seizures: List[Tuple[int, int]], threshold: float) -> int:
    """1 if the window [t0, t1) overlaps a seizure by >= threshold fraction."""
    win = t1 - t0
    for (s, e) in seizures:
        overlap = max(0.0, min(t1, float(e)) - max(t0, float(s)))
        if overlap <= 0.0:
            continue
        if threshold <= 0.0 or (overlap / win) >= threshold:
            return 1
    return 0


def _cache_dir(cfg: Dict) -> str:
    """Directory holding per-patient feature caches.

    Defaults to ``<output_dir>/cache``.  The cross-patient path may set
    ``crosspatient.cache_dir`` to read a shared cache built under a different
    results directory (e.g. run results into ``outputs/lopo_smoke`` while pooling
    caches from ``outputs/cache``).
    """
    cp = cfg.get("crosspatient", {}) or {}
    override = cp.get("cache_dir")
    if override:
        return override
    return os.path.join(cfg["output_dir"], "cache")


def _cache_path(cfg: Dict, patient: str) -> str:
    sig = config_signature(cfg)
    return os.path.join(_cache_dir(cfg), f"{patient}__{sig}.npz")


def build_patient_dataset(data_root: str, patient: str, cfg: Dict,
                          use_cache: bool = True) -> Optional[PatientDataset]:
    """Build (or load from cache) the windowed feature dataset for one patient."""
    cache_file = _cache_path(cfg, patient)
    if use_cache and cfg["runtime"].get("cache_features", True) and os.path.exists(cache_file):
        logger.info("Loading cached features for %s", patient)
        npz = np.load(cache_file, allow_pickle=True)
        return PatientDataset(
            X=npz["X"], y=npz["y"], groups=npz["groups"],
            feature_names=list(npz["feature_names"]),
            window_times=npz["window_times"],
            step_seconds=float(npz["step_seconds"]),
            patient=patient,
            n_files_used=int(npz["n_files_used"]),
            n_files_skipped=int(npz["n_files_skipped"]),
        )

    records = load_patient_records(data_root, patient)["records"]
    files = list_patient_files(data_root, patient)
    limit = cfg["runtime"].get("limit_files")
    if limit:
        files = files[:limit]
    if not files:
        logger.warning("No EDF files found for %s under %s", patient, data_root)
        return None

    win_cfg = cfg["windowing"]
    bands = cfg["features"]["bands"]
    inter_channel = bool(cfg["features"].get("inter_channel", False))
    win_s = float(win_cfg["window_seconds"])
    overlap = float(win_cfg["overlap"])
    thr = float(win_cfg["label_overlap_threshold"])

    X_list: List[np.ndarray] = []
    y_list: List[int] = []
    groups_list: List[str] = []
    times_list: List[Tuple[float, float]] = []
    names: Optional[List[str]] = None
    step_seconds = win_s * (1.0 - overlap)
    n_used = 0
    n_skipped = 0

    for path in files:
        base = os.path.basename(path)
        try:
            result = load_and_preprocess(path, cfg)
        except Exception as exc:  # pragma: no cover - corrupt file guard
            logger.warning("Failed to read %s: %s", base, exc)
            n_skipped += 1
            continue
        if result is None:
            logger.info("Skipping %s (insufficient canonical channels)", base)
            n_skipped += 1
            continue

        data, sfreq, channels = result
        if names is None:
            names = feature_names(channels, bands, inter_channel)

        seizures = records[base].seizures if base in records else []

        wl = int(round(win_s * sfreq))
        step = int(round(wl * (1.0 - overlap))) or wl
        n_samp = data.shape[1]
        if n_samp < wl:
            n_skipped += 1
            continue

        for start in range(0, n_samp - wl + 1, step):
            seg = data[:, start:start + wl]
            t0 = start / sfreq
            t1 = (start + wl) / sfreq
            label = _label_window(t0, t1, seizures, thr)
            X_list.append(extract_features(seg, sfreq, bands, inter_channel))
            y_list.append(label)
            groups_list.append(base)
            times_list.append((t0, t1))
        n_used += 1

    if not X_list:
        logger.warning("No windows produced for %s", patient)
        return None

    X = np.vstack(X_list).astype(np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    y = np.asarray(y_list, dtype=np.int8)
    groups = np.asarray(groups_list)
    window_times = np.asarray(times_list, dtype=np.float32)

    ds = PatientDataset(
        X=X, y=y, groups=groups, feature_names=names or [],
        window_times=window_times, step_seconds=step_seconds,
        patient=patient, n_files_used=n_used, n_files_skipped=n_skipped,
    )

    if cfg["runtime"].get("cache_features", True):
        os.makedirs(os.path.dirname(cache_file), exist_ok=True)
        np.savez_compressed(
            cache_file,
            X=X, y=y, groups=groups,
            feature_names=np.array(names or [], dtype=object),
            window_times=window_times,
            step_seconds=step_seconds,
            n_files_used=n_used, n_files_skipped=n_skipped,
        )
        logger.info("Cached features -> %s", cache_file)

    return ds


# =============================================================================
# Cross-patient pooling + subject normalization helpers (Phase 4 / Workstream B)
# =============================================================================
#
# These helpers exist so the LOPO driver in ``sdlib/crosspatient.py`` can pool
# the CACHED per-patient feature matrices (outputs/cache/<patient>__<sig>.npz)
# without recomputing any features and without ever loading a raw EDF.  The two
# leakage boundaries they enforce are:
#
#   * Holdout exclusion: ``pool_patient_datasets`` only ever loads the patients
#     it is handed; the LOPO driver never includes the held-out patient in that
#     list, so the held-out patient contributes zero training windows.
#   * Normalization: with scope == "global", ``fit_normalizer`` is fit on the
#     pooled TRAINING matrix and the held-out patient's statistics are never
#     used to fit anything. With the default scope == "per_patient" each subject,
#     the held-out one included, is z-scored with its own whole-recording
#     statistics: that uses the held-out patient's entire recording, future
#     included (transductive, not causal; audit K-09, corrected 2026-12-04, see
#     reports/ERRATA_2026-12-04.md, E10).


@dataclass
class PooledDataset:
    """A pool of windows from one or more patients (cached matrices only).

    ``patient_id`` mirrors ``groups`` but at the *patient* granularity so the
    LOPO driver can prove holdout exactness by inspection (no held-out
    patient_id ever appears in the training pool).
    """
    X: np.ndarray              # (n_windows, n_features) float32
    y: np.ndarray              # (n_windows,) int8
    groups: np.ndarray         # (n_windows,) str  - source EDF basename
    patient_id: np.ndarray     # (n_windows,) str  - source patient (e.g. "chb05")
    feature_names: List[str]
    window_times: np.ndarray   # (n_windows, 2) float
    step_seconds: float
    patients: List[str]        # patients pooled, in pooling order

    @property
    def n_windows(self) -> int:
        return int(self.X.shape[0])


def load_cached_patient(cfg: Dict, patient: str) -> Optional[PatientDataset]:
    """Load a single patient's CACHED feature matrix at the current signature.

    Returns ``None`` if no cache exists for this patient at the current config
    signature.  Never recomputes features and never touches a raw EDF — this is
    the only loader the cross-patient path uses.
    """
    cache_file = _cache_path(cfg, patient)
    if not os.path.exists(cache_file):
        return None
    npz = np.load(cache_file, allow_pickle=True)
    return PatientDataset(
        X=npz["X"], y=npz["y"], groups=npz["groups"],
        feature_names=list(npz["feature_names"]),
        window_times=npz["window_times"],
        step_seconds=float(npz["step_seconds"]),
        patient=patient,
        n_files_used=int(npz["n_files_used"]),
        n_files_skipped=int(npz["n_files_skipped"]),
    )


def cached_patients(cfg: Dict) -> List[str]:
    """List patients (chbNN) that have a cache at the CURRENT config signature."""
    cache_dir = _cache_dir(cfg)
    sig = config_signature(cfg)
    found = []
    for path in glob.glob(os.path.join(cache_dir, f"*__{sig}.npz")):
        base = os.path.basename(path)
        pat = base[: -len(f"__{sig}.npz")]
        found.append(pat)
    return sorted(set(found))


def pool_patient_datasets(cfg: Dict, patients: List[str]) -> Optional[PooledDataset]:
    """Pool the CACHED feature matrices of ``patients`` into one PooledDataset.

    Pools incrementally: each patient's cached arrays are appended to per-patient
    lists and stacked once at the end (we never hold redundant copies — the only
    large allocation is the final stacked matrix).  Patients without a cache at
    the current signature are skipped with a warning.  Feature-name order is
    checked across patients to guard against mixing signatures.

    IMPORTANT (leakage): this function loads *exactly* the patients it is given.
    The LOPO driver passes "all cached patients except the held-out one", which
    is what makes the held-out patient contribute zero training windows.
    """
    X_parts: List[np.ndarray] = []
    y_parts: List[np.ndarray] = []
    g_parts: List[np.ndarray] = []
    pid_parts: List[np.ndarray] = []
    wt_parts: List[np.ndarray] = []
    names: Optional[List[str]] = None
    step_seconds: Optional[float] = None
    used: List[str] = []

    for patient in patients:
        ds = load_cached_patient(cfg, patient)
        if ds is None:
            logger.warning("No cache for %s at current signature; skipping in pool.", patient)
            continue
        if names is None:
            names = list(ds.feature_names)
            step_seconds = ds.step_seconds
        elif list(ds.feature_names) != names:
            raise ValueError(
                f"Feature-name mismatch pooling {patient}: cache was built with a "
                f"different config signature. Rebuild caches consistently."
            )
        X_parts.append(ds.X)
        y_parts.append(ds.y)
        g_parts.append(np.asarray(ds.groups))
        pid_parts.append(np.full(ds.X.shape[0], patient, dtype=object))
        wt_parts.append(ds.window_times)
        used.append(patient)
        # Drop our local reference so the only copy is the one in the lists.
        del ds

    if not X_parts:
        return None

    return PooledDataset(
        X=np.vstack(X_parts).astype(np.float32),
        y=np.concatenate(y_parts).astype(np.int8),
        groups=np.concatenate(g_parts),
        patient_id=np.concatenate(pid_parts).astype(str),
        feature_names=names or [],
        window_times=np.vstack(wt_parts).astype(np.float32),
        step_seconds=float(step_seconds) if step_seconds is not None else 0.0,
        patients=used,
    )


# ---- Subject normalization (z-scoring) ------------------------------------- #
#
# Two scopes:
#   "global"      - one (mean, std) per feature, FIT ON THE TRAINING POOL ONLY,
#                   then applied to both train and held-out matrices. The held-out
#                   patient's values are never used to compute the statistics.
#   "per_patient" - each patient is standardized by ITS OWN per-feature mean/std.
#                   This removes a subject's constant offset/scale without ever
#                   using labels or cross-subject information, so it is applied
#                   identically (and independently) to train patients and to the
#                   held-out patient. It uses no held-out *labels*, but it is
#                   transductive, not causal: the held-out patient's statistics
#                   come from its whole recording, future included, which is not
#                   available at inference time (audit K-09; corrected
#                   2026-12-04, see reports/ERRATA_2026-12-04.md, E10).

_EPS = 1e-8


def fit_normalizer(X_train: np.ndarray) -> Dict[str, np.ndarray]:
    """Fit per-feature z-score statistics on the TRAINING pool only.

    Returns ``{"mean": (n_features,), "std": (n_features,)}``. The held-out
    patient is intentionally NOT passed here — this is the train-only fit
    boundary for ``normalize_scope == "global"``.
    """
    # MEMORY: keep the big matrix at its native dtype (float32 from the cache) and
    # accumulate the reductions in float64 via ``dtype=np.float64`` rather than
    # upcasting the whole (n_windows, n_features) array to float64. mean/std are
    # tiny (n_features,); store them float32 for cheap float32 application.
    X_train = np.asarray(X_train)
    mean = X_train.mean(axis=0, dtype=np.float64)
    std = X_train.std(axis=0, dtype=np.float64)
    std = np.where(std < _EPS, 1.0, std)
    return {"mean": mean.astype(np.float32), "std": std.astype(np.float32)}


def apply_normalizer(X: np.ndarray, stats: Dict[str, np.ndarray]) -> np.ndarray:
    """Apply previously-fit z-score statistics to ``X``."""
    X = np.asarray(X, dtype=np.float32)
    out = (X - stats["mean"]) / stats["std"]
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def zscore_per_patient(X: np.ndarray, patient_id: np.ndarray) -> np.ndarray:
    """Standardize each patient's windows by that patient's OWN feature stats.

    Uses no labels and no cross-subject information. For the held-out patient it
    is transductive, not causal: the statistics come from that patient's whole
    recording (audit K-09; see reports/ERRATA_2026-12-04.md, E10). Each unique
    value in ``patient_id`` is z-scored independently.
    """
    X = np.asarray(X, dtype=np.float32)
    out = np.empty_like(X)
    pid = np.asarray(patient_id).astype(str)
    for p in np.unique(pid):
        m = pid == p
        # MEMORY: do NOT materialize a float64 copy of the (large) per-patient
        # block. numpy reduces in float64 internally when ``dtype=np.float64`` is
        # passed, giving the same numerical result as a float64 upcast without the
        # ~2x float64 allocation. mean/std are tiny (n_features,) and kept float32.
        block = X[m]  # float32 view-ish slice; no upcast
        mean = block.mean(axis=0, dtype=np.float64).astype(np.float32)
        std = block.std(axis=0, dtype=np.float64).astype(np.float32)
        std = np.where(std < _EPS, np.float32(1.0), std).astype(np.float32)
        out[m] = np.nan_to_num((block - mean) / std, nan=0.0,
                               posinf=0.0, neginf=0.0).astype(np.float32)
    return out


def normalize_train_holdout(
    X_train: np.ndarray, train_patient_id: np.ndarray,
    X_holdout: np.ndarray, holdout_patient_id: np.ndarray,
    scope: str = "per_patient",
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Normalize train + held-out matrices (training-pool statistics for "global").

    Returns ``(X_train_norm, X_holdout_norm, info)``. ``info`` records the scope
    and (for "global") the train-fit statistics so the leakage boundary is
    inspectable. The held-out patient's windows are never used to fit any
    statistic that is then applied to the training pool. With "per_patient" (the
    default) the held-out patient is standardised with its own whole-recording
    statistics, which is transductive (audit K-09; see
    reports/ERRATA_2026-12-04.md, E10).
    """
    if scope == "global":
        stats = fit_normalizer(X_train)        # <-- "global": training pool only
        Xtr = apply_normalizer(X_train, stats)
        Xho = apply_normalizer(X_holdout, stats)
        info = {"normalize_scope": "global",
                "fit_on": "train_only",
                "n_features": int(stats["mean"].shape[0])}
        return Xtr, Xho, info
    if scope == "per_patient":
        Xtr = zscore_per_patient(X_train, train_patient_id)
        Xho = zscore_per_patient(X_holdout, holdout_patient_id)
        info = {"normalize_scope": "per_patient", "fit_on": "each_subject_own_stats"}
        return Xtr, Xho, info
    raise ValueError(f"unknown crosspatient.normalize_scope: {scope!r}")
