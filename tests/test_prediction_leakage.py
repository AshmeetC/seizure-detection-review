"""W3: the prediction CV-grouping leakage boundary.

For detection the CV group is the source EDF, and that is correct because a
seizure lies inside one file.  For **prediction** it leaks: CHB-MIT files are ~1 h
and a 30-minute preictal segment routinely begins in the previous file, so
grouping by file splits one seizure's preictal episode across train and test —
near-identical, highly autocorrelated windows on both sides.

All preictal windows of a target seizure must therefore share ONE group key
(``target_id``).  These tests prove the new key holds that boundary *and* that the
probe actually bites (the old file-based key fails it), so the test cannot pass
vacuously.
"""
import glob
import os

import numpy as np
import pytest
from sklearn.model_selection import StratifiedGroupKFold

from sdlib.config import load_config
from sdlib.prediction import PREICTAL, build_file_timeline, label_windows

CACHE = "outputs/pred_cache"
needs_cache = pytest.mark.skipif(
    not glob.glob(os.path.join(CACHE, "*.npz")),
    reason="prediction cache not built (tools/build_prediction_cache.py)",
)


def _spanning_patient():
    """A preictal segment that straddles a file boundary — the leaky case.

    Two 1-hour files; the seizure starts 10 minutes into file 2, so its 30-minute
    preictal window begins inside file 1.
    """
    tl = {"f1.edf": 0.0, "f2.edf": 3600.0}
    onset = 3600.0 + 600.0
    manifest = {
        "patient": "syn", "usable": True,
        "seizures": [{"target_id": "syn_sz01", "file": "f2.edf", "start": onset,
                      "end": onset + 60.0, "gap_since_prev_s": None,
                      "clean_preonset_s": onset, "is_lead": True, "is_target": True}],
    }
    step = 2.0
    s1 = np.arange(0.0, 3600.0, step)
    s2 = np.arange(0.0, 3600.0, step)
    wt = np.column_stack([np.concatenate([s1, s2]),
                          np.concatenate([s1, s2]) + 4.0])
    groups = np.array(["f1.edf"] * len(s1) + ["f2.edf"] * len(s2))
    return manifest, groups, wt, tl


def test_preictal_segment_really_does_span_two_files():
    """Guard the premise: if this fails, the rest of the module proves nothing."""
    cfg = load_config()
    manifest, groups, wt, tl = _spanning_patient()
    labels, _ = label_windows(groups, wt, manifest, cfg, timeline=tl)
    pre = labels == PREICTAL
    assert pre.sum() > 0
    assert len(set(groups[pre].tolist())) == 2, "preictal should straddle a file boundary"


def test_target_id_keeps_one_seizures_preictal_in_one_group():
    cfg = load_config()
    manifest, groups, wt, tl = _spanning_patient()
    labels, gids = label_windows(groups, wt, manifest, cfg, timeline=tl)
    pre = labels == PREICTAL
    assert set(np.asarray(gids)[pre].tolist()) == {"syn_sz01"}


def test_file_grouping_would_split_the_target_but_target_id_does_not():
    """The mutation check: the old key fails the boundary, the new key holds it."""
    cfg = load_config()
    manifest, groups, wt, tl = _spanning_patient()
    labels, gids = label_windows(groups, wt, manifest, cfg, timeline=tl)
    pre = labels == PREICTAL
    y = pre.astype(int)

    def target_is_split(group_key):
        splitter = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=0)
        for train_idx, test_idx in splitter.split(np.zeros((len(y), 1)), y, group_key):
            tr = set(np.where(pre)[0]) & set(train_idx.tolist())
            te = set(np.where(pre)[0]) & set(test_idx.tolist())
            if tr and te:
                return True
        return False

    assert target_is_split(groups), "probe is vacuous: file grouping did not split"
    assert not target_is_split(np.asarray(gids)), "target_id must not split a target"


def test_interictal_blocks_get_distinct_group_ids():
    cfg = load_config()
    manifest, groups, wt, tl = _spanning_patient()
    labels, gids = label_windows(groups, wt, manifest, cfg, timeline=tl)
    inter = labels == 0
    if inter.sum():
        assert all(str(g).startswith("syn_ib") for g in np.asarray(gids)[inter])


# --- built-cache invariants -------------------------------------------------

@needs_cache
def test_cache_holds_only_preictal_and_interictal():
    for f in sorted(glob.glob(os.path.join(CACHE, "*.npz"))):
        z = np.load(f, allow_pickle=True)
        assert set(np.unique(z["y"]).tolist()) <= {0, 1}, f
        assert z["y"].sum() > 0, f


@needs_cache
def test_no_preictal_group_is_shared_between_patients_or_targets():
    seen = {}
    for f in sorted(glob.glob(os.path.join(CACHE, "*.npz"))):
        patient = os.path.basename(f).split("__")[0]
        z = np.load(f, allow_pickle=True)
        g, y = z["groups"], z["y"]
        for grp in set(g[y == 1].tolist()):
            assert grp not in seen, f"group {grp} appears in {seen.get(grp)} and {patient}"
            seen[grp] = patient
            # A preictal group must contain no interictal windows.
            assert set(y[g == grp].tolist()) == {1}, grp


@needs_cache
def test_cache_window_times_are_absolute_and_sorted_within_targets():
    """Within-file times would sort wrongly for a file-spanning preictal segment."""
    for f in sorted(glob.glob(os.path.join(CACHE, "*.npz"))):
        z = np.load(f, allow_pickle=True)
        assert z["window_times"].dtype == np.float64, f
        g, y, wt = z["groups"], z["y"], z["window_times"]
        for grp in set(g[y == 1].tolist()):
            idx = np.where(g == grp)[0]
            t = np.sort(wt[idx, 0])
            span_min = (t[-1] - t[0]) / 60.0
            assert span_min <= 35.0, f"{grp} preictal spans {span_min:.1f} min"
