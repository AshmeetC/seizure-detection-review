"""Fold runner: executes ONE leave-one-subject-out fold of ONE candidate.

Run as a script, possibly under the candidate's own interpreter:

    <python> -I research/harness/runner.py <job.json>

Imports only the standard library and numpy (plus sdlib.preprocess, lazily, when a
candidate asks for raw signals), so any environment with numpy can run it.

Label firewall (what the candidate can reach through the objects it is handed):
  * ``fit(train, ctx)``: ``train`` is a list of TrainCase with labels, one per
    TRAINING case. The held-out subject's cases (aliases included) are not in it.
  * ``predict(model, test, ctx)``: ``test`` is a TestCase with features, recording
    ids and window times only. It has no ``y`` and holds no path to a labelled file:
    the harness stages a label-free copy of the held-out features for this fold.
  * ``ctx`` serves unlabeled features / raw signals for the fold's train and test
    cases only; it refuses the held-out subject's alias cases and the locked final
    corpus. The job file itself contains no path to a held-out label file.
In-process code can still open any file on disk; see research/README.md.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import threading
import time
import traceback
import zlib

import numpy as np


# --------------------------------------------------------------------------- #
# Objects handed to candidates
# --------------------------------------------------------------------------- #
class TrainCase:
    """One training case. ``X`` rows are the (possibly negative-subsampled) windows
    listed in ``index`` (row numbers on the case's full window grid)."""
    __slots__ = ("name", "y", "groups", "window_times", "index", "n_windows_full", "_src", "_X")

    def __init__(self, name, src, y, groups, window_times, index, n_full):
        self.name = name
        self._src = src          # path of the TRAINING case's feature file
        self.y = y
        self.groups = groups
        self.window_times = window_times
        self.index = index
        self.n_windows_full = n_full
        self._X = None

    @property
    def X(self):
        if self._X is None:
            with np.load(self._src, allow_pickle=False) as z:
                full = z["X"]
            self._X = full if self.index.size == full.shape[0] else full[self.index]
        return self._X

    def release(self):
        """Drop the cached feature matrix (memory)."""
        self._X = None

    def __repr__(self):
        return f"TrainCase({self.name}, n={self.index.size}, pos={int(self.y.sum())})"


class TestCase:
    """The held-out case: features, recording ids and window times. No labels."""
    __slots__ = ("name", "X", "groups", "window_times")

    def __init__(self, name, X, groups, window_times):
        self.name = name
        self.X = X
        self.groups = groups
        self.window_times = window_times

    def __repr__(self):
        return f"TestCase({self.name}, n={self.X.shape[0]})"


class FirewallError(PermissionError):
    pass


class Context:
    """Label-free services for the candidate. Attributes are read-only by convention."""

    def __init__(self, job, sources, phase_ref, perturb=None):
        self.seed = int(job["seed"])
        # thread allowance of the slot class (protocol resources.threads); the harness also
        # sets OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS for this process
        self.n_threads = int(job.get("n_threads", 1))
        self.negative_fraction = float(job["negative_fraction"])
        self.fidelity = job["fidelity"]
        self.scratch_dir = job["scratch_dir"]
        self.feature_names = list(job["feature_names"])
        self.step_seconds = float(job["step_seconds"])
        self.train_cases = list(job["train_cases"])
        self.test_cases = list(job["test_cases"])
        self._needs = set(job["spec"]["needs"])
        self._adaptation = job["spec"]["adaptation"]
        self._sources = sources            # case -> label-free feature source
        self._grid = {}
        self._phase = phase_ref            # one-element list: "fit" | "predict"
        self._perturb = perturb            # causality test: case -> per-recording cut times
        self._data_root = job.get("data_root")
        self._preprocess_cfg = job.get("preprocess_cfg")
        self._locked = [p.lower().replace("\\", "/") for p in job.get("locked_paths", [])]
        os.makedirs(self.scratch_dir, exist_ok=True)

    # -- access control ----------------------------------------------------- #
    def _check(self, case, kind):
        if kind not in self._needs:
            raise FirewallError(f"SPEC.needs does not declare {kind!r}")
        if case not in self._sources:
            raise FirewallError(f"case {case!r} is not available in this fold")
        if (case in self.test_cases and self._phase[0] == "fit"
                and self._adaptation == "none"):
            raise FirewallError("adaptation='none': held-out data is not available during fit")

    def features(self, case):
        """Full unlabeled feature matrix of a fold case (train or held-out)."""
        self._check(case, "features")
        X = self._sources[case]["X"]()
        if self._perturb and case in self._perturb:
            X = _perturb_features(X, self.window_grid(case), self._perturb[case], self.seed)
        return X

    def window_grid(self, case):
        """(groups, window_times) of the case's full fixed window grid."""
        if case not in self._sources:
            raise FirewallError(f"case {case!r} is not available in this fold")
        if case not in self._grid:
            self._grid[case] = self._sources[case]["grid"]()
        return self._grid[case]

    def recordings(self, case):
        groups, _ = self.window_grid(case)
        return list(dict.fromkeys(groups.tolist()))

    def raw(self, case, recording):
        """(data [n_ch, n_samples] float, sfreq, channel_names) of one recording,
        preprocessed exactly as the cached features were (sdlib.preprocess)."""
        self._check(case, "raw")
        if recording not in self.recordings(case):
            raise FirewallError(f"{recording!r} is not a recording of {case}")
        path = os.path.join(self._data_root, case, recording)
        low = os.path.abspath(path).lower().replace("\\", "/")
        if any(p in low for p in self._locked):
            raise FirewallError("locked final-test corpus")
        from sdlib.preprocess import load_and_preprocess  # lazy: numpy-only module
        out = load_and_preprocess(path, self._preprocess_cfg)
        if out is None:
            raise FirewallError(f"{recording} lacks the canonical channels")
        data, sfreq, chans = out
        if self._perturb and case in self._perturb and recording in self._perturb[case]:
            t = self._perturb[case][recording]
            k = int(np.floor(t * sfreq))
            rng = np.random.default_rng(self.seed + 7)
            data = np.array(data, copy=True)
            data[:, k:] = rng.standard_normal(data[:, k:].shape) * (data.std() + 1.0) * 3
        return data, sfreq, chans

    def log(self, msg):
        print(f"[candidate] {msg}", flush=True)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def cut_times(groups, window_times):
    """Causality test cut per recording: start time of its middle window."""
    out = {}
    for rec in dict.fromkeys(groups.tolist()):
        idx = np.where(groups == rec)[0]
        starts = np.sort(window_times[idx, 0])
        out[rec] = float(starts[len(starts) // 2])
    return out


def _perturb_features(X, grid, cuts, seed):
    groups, wt = grid
    X = np.array(X, copy=True)
    rng = np.random.default_rng(seed + 11)
    for rec, t in cuts.items():
        rows = np.where((groups == rec) & (wt[:, 1] > t))[0]
        if rows.size:
            X[rows] = X[rng.permutation(X.shape[0])[: rows.size]] * 3.0 + rng.standard_normal(
                (rows.size, X.shape[1])).astype(X.dtype)
    return X


def permute_labels_across_recordings(cases, seed):
    """Negative control: each training recording gets another recording's label
    sequence (resampled to its length). Seizure structure is kept, alignment with
    the features is destroyed."""
    recs = []
    for c in cases:
        for rec in dict.fromkeys(c["groups"].tolist()):
            rows = np.where(c["groups"] == rec)[0]
            rows = rows[np.argsort(c["wt"][rows, 0], kind="stable")]
            recs.append((c, rows))
    rng = np.random.default_rng(seed + 1_000_003)
    perm = rng.permutation(len(recs))
    new = {id(c): c["y"].copy() for c in cases}
    for (c, rows), j in zip(recs, perm):
        src_c, src_rows = recs[j]
        src_y = src_c["y"][src_rows]
        pick = (np.arange(rows.size) * src_y.size) // max(rows.size, 1)
        new[id(c)][rows] = src_y[pick]
    for c in cases:
        c["y"] = new[id(c)]


def circular_shift_within_recordings(cases, perm_seed, offset_range):
    """Negative control (protocol amendment 2): each training recording's label
    sequence is rolled by a seeded offset drawn uniformly in offset_range x its
    length. Class balance and seizure block structure are kept per recording."""
    lo, hi = float(offset_range[0]), float(offset_range[1])
    rng = np.random.default_rng([int(perm_seed), 2])
    for c in cases:
        y = c["y"].copy()
        for rec in dict.fromkeys(c["groups"].tolist()):
            rows = np.where(c["groups"] == rec)[0]
            rows = rows[np.argsort(c["wt"][rows, 0], kind="stable")]
            off = int(np.floor(rng.uniform(lo, hi) * rows.size))
            y[rows] = np.roll(c["y"][rows], off)
        c["y"] = y


def subsample_index(y, fraction, seed, case):
    """All positives + a seeded fraction of negatives (sorted row numbers)."""
    n = y.shape[0]
    if fraction >= 1.0:
        return np.arange(n)
    neg = np.where(y == 0)[0]
    rng = np.random.default_rng([int(seed), zlib.crc32(case.encode())])
    keep = rng.choice(neg, size=int(round(fraction * neg.size)), replace=False)
    return np.sort(np.concatenate([np.where(y != 0)[0], keep]))


def peak_rss_gb():
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            class PMC(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                            ("PeakWorkingSetSize", ctypes.c_size_t),
                            ("WorkingSetSize", ctypes.c_size_t),
                            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                            ("PagefileUsage", ctypes.c_size_t),
                            ("PeakPagefileUsage", ctypes.c_size_t)]
            pmc = PMC()
            pmc.cb = ctypes.sizeof(PMC)
            k32 = ctypes.WinDLL("kernel32")
            psapi = ctypes.WinDLL("psapi")
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
            psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
            return pmc.PeakWorkingSetSize / 1e9
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    except Exception:  # noqa: BLE001
        return None


def _pid_alive(pid):
    if sys.platform == "win32":
        import ctypes
        k32 = ctypes.WinDLL("kernel32")
        h = k32.OpenProcess(0x1000 | 0x00100000, False, int(pid))  # QUERY_LIMITED | SYNCHRONIZE
        if not h:
            return False
        try:
            return k32.WaitForSingleObject(h, 0) == 0x102  # WAIT_TIMEOUT -> still running
        finally:
            k32.CloseHandle(h)
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


def _watch_parent(pid):
    """Exit if the harness that launched us dies (no orphaned heavy folds)."""
    while True:
        time.sleep(2.0)
        if not _pid_alive(pid):
            os._exit(3)


def _packages():
    out = {"numpy": np.__version__}
    for mod in ("sklearn", "torch", "scipy"):
        m = sys.modules.get(mod)
        if m is not None:
            out[mod] = getattr(m, "__version__", "?")
    return out


def load_candidate(path):
    spec = importlib.util.spec_from_file_location("candidate_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, os.path.dirname(os.path.abspath(path)))
    spec.loader.exec_module(mod)
    for attr in ("SPEC", "fit", "predict"):
        if not hasattr(mod, attr):
            raise AttributeError(f"candidate lacks {attr}")
    return mod


# --------------------------------------------------------------------------- #
# The fold
# --------------------------------------------------------------------------- #
def build_inputs(job):
    """Return (train_cases, test_cases, sources). Labels are read for TRAIN cases
    only; held-out cases come from label-free staged files."""
    sources = {}
    train_meta = []
    for case, path in job["train_sources"].items():
        with np.load(path, allow_pickle=False) as z:
            y = np.asarray(z["y"]).astype(np.int8)
            groups = np.asarray(z["groups"]).astype(str)
            wt = np.asarray(z["window_times"])
        train_meta.append({"case": case, "path": path, "y": y, "groups": groups, "wt": wt})
        sources[case] = {"X": (lambda p=path: _load_key(p, "X")),
                         "grid": (lambda g=groups, w=wt: (g, w))}
    if job["label_mode"] == "permuted":          # original definition (superseded)
        permute_labels_across_recordings(train_meta, job["seed"])
    elif job["label_mode"] == "circular":        # amendment 2
        circular_shift_within_recordings(train_meta, job["perm_seed"], job["offset_fraction_range"])
    elif job["label_mode"] != "true":
        raise ValueError(job["label_mode"])
    train = []
    for m in train_meta:
        idx = subsample_index(m["y"], job["negative_fraction"], job["seed"], m["case"])
        train.append(TrainCase(m["case"], m["path"], m["y"][idx], m["groups"][idx],
                               m["wt"][idx], idx, m["y"].shape[0]))
    tests = []
    for case, staged in job["test_sources"].items():
        X = np.load(staged["X"], allow_pickle=False)
        groups = np.load(staged["groups"], allow_pickle=False).astype(str)
        wt = np.load(staged["window_times"], allow_pickle=False)
        tests.append(TestCase(case, X, groups, wt))
        sources[case] = {"X": (lambda X=X: X), "grid": (lambda g=groups, w=wt: (g, w))}
    return train, tests, sources


def _load_key(path, key):
    with np.load(path, allow_pickle=False) as z:
        return z[key]


def run_fold(job, candidate=None):
    """Fit + predict one fold. Writes <case>.scores.npy and result.json to out_dir.
    ``candidate`` may be passed in directly (tests); otherwise it is imported."""
    out_dir = job["out_dir"]
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.perf_counter()
    result = {"status": "error", "interpreter": sys.executable,
              "python": sys.version.split()[0]}
    try:
        mod = candidate or load_candidate(job["candidate_path"])
        train, tests, sources = build_inputs(job)
        perturb = None
        if job.get("causality"):
            perturb = {t.name: cut_times(t.groups, t.window_times) for t in tests}
            result["cut_times"] = perturb
            for t in tests:
                t.X = _perturb_features(t.X, (t.groups, t.window_times), perturb[t.name], job["seed"])
        phase = ["fit"]
        ctx = Context(job, sources, phase, perturb)
        np.random.seed(int(job["seed"]) % (2 ** 32))
        t_load = time.perf_counter()
        model = mod.fit(train, ctx)
        t_fit = time.perf_counter()
        del train
        phase[0] = "predict"
        n_scored = {}
        for t in tests:
            s = np.asarray(mod.predict(model, t, ctx), dtype=np.float64).reshape(-1)
            if s.shape[0] != t.X.shape[0]:
                raise ValueError(f"{t.name}: {s.shape[0]} scores for {t.X.shape[0]} windows")
            if not np.all(np.isfinite(s)):
                raise ValueError(f"{t.name}: non-finite scores")
            np.save(os.path.join(out_dir, f"{t.name}.scores.npy"), s)
            n_scored[t.name] = int(s.shape[0])
        t_pred = time.perf_counter()
        result.update(status="ok", load_s=t_load - t0, fit_s=t_fit - t_load,
                      predict_s=t_pred - t_fit, n_scored=n_scored)
    except Exception as exc:  # noqa: BLE001 - recorded, never raised past the fold
        result.update(error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
    result["wall_s"] = time.perf_counter() - t0
    result["peak_rss_gb"] = peak_rss_gb()
    result["packages"] = _packages()
    tmp = os.path.join(out_dir, "result.json.tmp")
    with open(tmp, "w") as fh:
        json.dump(result, fh, indent=1)
    os.replace(tmp, os.path.join(out_dir, "result.json"))
    return result


def main(argv):
    with open(argv[1]) as fh:
        job = json.load(fh)
    for p in job.get("sys_path", []):
        if p not in sys.path:
            sys.path.insert(0, p)
    if job.get("parent_pid"):
        threading.Thread(target=_watch_parent, args=(job["parent_pid"],), daemon=True).start()
    res = run_fold(job)
    print(json.dumps({k: res.get(k) for k in ("status", "error", "fit_s", "peak_rss_gb")}))
    return 0 if res["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
