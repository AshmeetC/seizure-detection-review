"""Helpers for the state_gating candidate: label-free state indices, the causal
per-recording quantile offset, a small logistic fit, and an internal proxy of the
event-level endpoint used ONLY on training subjects' out-of-fold scores inside fit.
NumPy + standard library only.
"""
import bisect
import math

import numpy as np

FLAT_STD_UV = 2.0        # channel std below this = dead / zero-filled channel
SAT_PTP_UV = 1500.0      # channel ptp above this ~ saturation of a +-800 uV range
ALIASES = {"chb21": "chb01"}


def subject_of(case):
    return ALIASES.get(case, case)


# --------------------------------------------------------------------------- #
# State indices (current window only)
# --------------------------------------------------------------------------- #
def feature_columns(names):
    def cols(suffix):
        return np.array([i for i, n in enumerate(names) if n.endswith(suffix)], dtype=np.int64)
    return {"std": cols("__std"), "ptp": cols("__ptp"), "gamma_rel": cols("__gamma_rel"),
            "line_length": cols("__line_length")}


def raw_state(X, fc):
    """Unscaled per-window state measurements from the window's own raw features."""
    flat = (X[:, fc["std"]] < FLAT_STD_UV).mean(axis=1)
    sat = (X[:, fc["ptp"]] > SAT_PTP_UV).mean(axis=1)
    emg = np.median(X[:, fc["gamma_rel"]], axis=1)
    ll = np.log10(np.median(X[:, fc["line_length"]], axis=1).astype(np.float64) + 1.0)
    return np.column_stack([flat, sat, emg, ll]).astype(np.float64)


STATE_NAMES = ("flat", "sat", "emg", "ll")


def state_indices(raw, knots):
    """Hinge indices >= 0 that are zero in ordinary windows."""
    z = raw.copy()
    z[:, 2] = np.maximum(0.0, raw[:, 2] - knots["emg"])
    z[:, 3] = np.maximum(0.0, raw[:, 3] - knots["ll"])
    return z


# --------------------------------------------------------------------------- #
# Logistic regression (Newton, ridge on slopes only)
# --------------------------------------------------------------------------- #
def logistic_fit(F, y, ridge=1e-3, iters=50):
    """y ~ b0 + F b. Returns coefficients [b0, b...]."""
    A = np.column_stack([np.ones(F.shape[0]), F])
    w = np.zeros(A.shape[1])
    R = np.eye(A.shape[1]) * ridge
    R[0, 0] = 0.0
    for _ in range(iters):
        eta = np.clip(A @ w, -35, 35)
        p = 1.0 / (1.0 + np.exp(-eta))
        g = A.T @ (p - y) + R @ w
        H = (A * (p * (1 - p))[:, None]).T @ A + R + np.eye(A.shape[1]) * 1e-9
        step = np.linalg.solve(H, g)
        w = w - step
        if np.max(np.abs(step)) < 1e-8:
            break
    return w


# --------------------------------------------------------------------------- #
# Causal per-recording quantile offset
# --------------------------------------------------------------------------- #
def running_quantile(L, rec, order, q, q_pop, n0):
    """For each window: q-quantile of the logits of its recording up to and
    including it (windows taken in ``order``, which must be time order within each
    recording), shrunk toward ``q_pop`` with prior weight ``n0`` windows."""
    out = np.empty(L.shape[0], dtype=np.float64)
    cur, buf = None, []
    for i in order.tolist():
        r = rec[i]
        if r != cur:
            cur, buf = r, []
        bisect.insort(buf, float(L[i]))
        n = len(buf)
        emp = buf[int(q * (n - 1))]
        out[i] = (n0 * q_pop + n * emp) / (n0 + n)
    return out


# --------------------------------------------------------------------------- #
# Proxy of the event endpoint (training out-of-fold data only)
# --------------------------------------------------------------------------- #
class Proxy:
    """Concatenated recordings in time order. ``rec`` is an int code per window."""

    def __init__(self, rec, ws, we, y, smooth=3, k=3, n=5, min_event=6.0, bridge=4.0,
                 merge=90.0, pre=30.0, post=60.0, split=300.0):
        self.rec = np.asarray(rec, np.int64)
        off = self.rec.astype(np.float64) * 1e6           # one global timeline
        self.ws = np.asarray(ws, np.float64) + off
        self.we = np.asarray(we, np.float64) + off
        self.k, self.nn, self.smooth = k, n, smooth
        self.min_event, self.bridge, self.merge, self.split = min_event, bridge, merge, split
        y = np.asarray(y, np.int8)
        # recording durations (span of scored windows)
        b = np.flatnonzero(np.diff(self.rec)) + 1
        starts = np.concatenate(([0], b))
        ends = np.concatenate((b, [self.rec.size]))
        self.seconds = float(np.sum(self.we[ends - 1] - self.ws[starts]))
        self.first = np.zeros(self.rec.size, dtype=np.int64)  # index of the recording's first window
        for a, e in zip(starts, ends):
            self.first[a:e] = a
        # annotated events: runs of positive windows (gap <= 0 s)
        pi = np.flatnonzero(y == 1)
        if pi.size:
            brk = np.flatnonzero((np.diff(self.rec[pi]) != 0) | (self.ws[pi[1:]] > self.we[pi[:-1]])) + 1
            gs = np.split(pi, brk)
            self.ref_s = np.array([self.ws[g[0]] for g in gs]) - pre
            self.ref_e = np.array([self.we[g[-1]] for g in gs]) + post
        else:
            self.ref_s = self.ref_e = np.zeros(0)
        self.n_true = self.ref_s.size
        # merged widened references for the false-alarm test
        if self.n_true:
            o = np.argsort(self.ref_s)
            ms, me = [self.ref_s[o[0]]], [self.ref_e[o[0]]]
            for s, e in zip(self.ref_s[o[1:]], self.ref_e[o[1:]]):
                if s <= me[-1]:
                    me[-1] = max(me[-1], e)
                else:
                    ms.append(s)
                    me.append(e)
            self.m_s, self.m_e = np.array(ms), np.array(me)
        else:
            self.m_s = self.m_e = np.zeros(0)

    def _shift(self, a, d, fill):
        """a[i - d] within the same recording, else ``fill``."""
        out = np.full(a.shape, fill, dtype=np.float64)
        if d > 0:
            ok = np.arange(d, a.size) - d >= self.first[d:]
            out[d:][ok] = a[:-d][ok]
        return out

    def activation(self, p):
        """Centred moving average (3, shrinking at edges) then the k-th largest of
        the trailing n smoothed values (-inf when fewer than k exist)."""
        p = np.asarray(p, np.float64)
        same_prev = np.zeros(p.size, bool)
        same_prev[1:] = self.rec[1:] == self.rec[:-1]
        same_next = np.zeros(p.size, bool)
        same_next[:-1] = same_prev[1:]
        tot = p.copy()
        cnt = np.ones(p.size)
        tot[1:] += np.where(same_prev[1:], p[:-1], 0.0)
        cnt[1:] += same_prev[1:]
        tot[:-1] += np.where(same_next[:-1], p[1:], 0.0)
        cnt[:-1] += same_next[:-1]
        sm = tot / cnt
        stack = np.stack([self._shift(sm, d, -np.inf) for d in range(self.nn)], axis=1)
        stack.sort(axis=1)
        return stack[:, -self.k]

    def counts(self, act, t):
        """(detected references, false-alarm units) at threshold t."""
        idx = np.flatnonzero(act >= t)
        if idx.size == 0:
            return 0, 0
        brk = np.flatnonzero((np.diff(self.rec[idx]) != 0) |
                             (self.ws[idx[1:]] - self.we[idx[:-1]] > self.bridge)) + 1
        first = np.concatenate(([0], brk))
        last = np.concatenate((brk - 1, [idx.size - 1]))
        es, ee = self.ws[idx[first]], self.we[idx[last]]
        keep = (ee - es) >= self.min_event
        es, ee = es[keep], ee[keep]
        if es.size == 0:
            return 0, 0
        # SzCORE-like merge of events closer than `merge` s (same recording: the
        # global timeline puts recordings 1e6 s apart)
        mb = np.flatnonzero(es[1:] - ee[:-1] >= self.merge) + 1
        f2 = np.concatenate(([0], mb))
        l2 = np.concatenate((mb - 1, [es.size - 1]))
        us, ue = es[f2], ee[l2]
        # false alarms: merged events overlapping no widened reference, in 300 s units
        if self.m_s.size:
            j = np.searchsorted(self.m_s, ue, side="left") - 1
            hit = (j >= 0) & (self.m_e[np.maximum(j, 0)] > us)
        else:
            hit = np.zeros(us.size, bool)
        fa = int(np.sum(np.ceil((ue[~hit] - us[~hit]) / self.split)))
        det = 0
        if self.n_true:
            j = np.searchsorted(us, self.ref_e, side="left") - 1
            det = int(np.sum((j >= 0) & (ue[np.maximum(j, 0)] > self.ref_s)))
        return det, fa

    def events(self, act, t):
        """Merged alarm events (start, end) on the global timeline at threshold t."""
        idx = np.flatnonzero(act >= t)
        if idx.size == 0:
            return np.zeros(0), np.zeros(0)
        brk = np.flatnonzero((np.diff(self.rec[idx]) != 0) |
                             (self.ws[idx[1:]] - self.we[idx[:-1]] > self.bridge)) + 1
        first = np.concatenate(([0], brk))
        last = np.concatenate((brk - 1, [idx.size - 1]))
        es, ee = self.ws[idx[first]], self.we[idx[last]]
        keep = (ee - es) >= self.min_event
        es, ee = es[keep], ee[keep]
        if es.size == 0:
            return es, ee
        mb = np.flatnonzero(es[1:] - ee[:-1] >= self.merge) + 1
        f2 = np.concatenate(([0], mb))
        l2 = np.concatenate((mb - 1, [es.size - 1]))
        return es[f2], ee[l2]

    def overlaps_reference(self, s, e):
        if self.m_s.size == 0 or s.size == 0:
            return np.zeros(s.size, bool)
        j = np.searchsorted(self.m_s, e, side="left") - 1
        return (j >= 0) & (self.m_e[np.maximum(j, 0)] > s)

    def threshold_for_budget(self, act, budget):
        """Lowest activation level whose pooled FA rate is <= budget (bisection;
        the FA count is treated as non-increasing in the threshold)."""
        lv = np.unique(act[np.isfinite(act)])
        if lv.size == 0:
            return math.inf
        lo, hi = 0, lv.size - 1
        if self.counts(act, lv[hi])[1] * 86400.0 > budget * self.seconds:
            return math.inf
        while lo < hi:
            mid = (lo + hi) // 2
            if self.counts(act, lv[mid])[1] * 86400.0 <= budget * self.seconds:
                hi = mid
            else:
                lo = mid + 1
        return float(lv[lo])

    def sensitivity(self, act, budgets):
        out = {}
        for b in budgets:
            t = self.threshold_for_budget(act, b)
            det, fa = self.counts(act, t) if math.isfinite(t) else (0, 0)
            out[b] = {"thr": t, "sens": det / max(self.n_true, 1), "det": det, "fa": fa,
                      "fa24h": fa * 86400.0 / self.seconds}
        return out
