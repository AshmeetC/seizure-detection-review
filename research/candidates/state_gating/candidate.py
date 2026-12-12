"""state_gating: reference pipeline + a label-free state gate + a causal
per-recording score offset, every rule learned on training subjects only.

Base: the tracked reference reproduced exactly (per-case z-scoring with the case's
own full-record statistics, HistGB from config.yaml, balanced weights, early stopping
off). The base makes the candidate transductive; the gate uses only the current
window's own features and the offset uses only earlier windows of the same recording.

fit:
  1. base model on all training cases (identical to the reference);
  2. two half-splits of the training SUBJECTS; refit the base on each half and score
     the full window grid of the other half -> out-of-fold (OOF) logits with labels;
  3. gate: logistic regression on high-scoring OOF windows,
     y ~ a*logit + b0 + b.z(state), penalty = min(0, b/a) . z;
  4. offset: L' = L - gamma*(q90_running - q90_pop);
  5. choose gate on/off x gamma in {0, .5, 1} by an internal proxy of the event
     endpoint on the OOF grids (training subjects only).
predict: base logit -> gate -> causal offset -> expit.
See NOTES.md.
"""
import json
import os
from pathlib import Path

import numpy as np

import gating as G

SPEC = {"name": "state_gating", "causal": False, "adaptation": "transductive",
        "needs": ["features"]}

_EPS = 1e-8
GAMMAS = (0.0, 0.5, 1.0)
Q_RUN = 0.9
N0 = 450                     # prior weight of the population quantile, in windows (15 min)
HIGH_Q = 0.99                # gate is fit on OOF windows above this background quantile
BUDGETS = (1.0, 2.0, 5.0, 24.0)
TIE = 0.005
INNER_MAX_ITER = 100         # inner (OOF-only) models: fewer boosting rounds, for cost


def _stats(X):
    mean = X.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = X.std(axis=0, dtype=np.float64).astype(np.float32)
    return mean, np.where(std < _EPS, np.float32(1.0), std).astype(np.float32)


def _z(X, mean, std):
    return np.nan_to_num((X - mean) / std, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _config():
    import sdlib
    from sdlib.config import load_config
    return load_config(str(Path(sdlib.__file__).resolve().parents[1] / "config.yaml"))


def _new_model(cfg):
    from sdlib.model import build_model
    clf, needs_sw = build_model(cfg)
    if "early_stopping" in clf.get_params(deep=False):
        clf.set_params(early_stopping=False)
    return clf, needs_sw


def _fit_model(cfg, X, y, max_iter=None):
    from sklearn.utils.class_weight import compute_sample_weight
    clf, needs_sw = _new_model(cfg)
    if max_iter is not None and "max_iter" in clf.get_params(deep=False):
        clf.set_params(max_iter=max_iter)
    sw = compute_sample_weight(class_weight="balanced", y=y) if needs_sw else None
    clf.fit(X, y, sample_weight=sw)
    return clf


def _time_order(groups, wt):
    """Window indices sorted by (recording in first-appearance order, start time)."""
    codes = {g: i for i, g in enumerate(dict.fromkeys(groups.tolist()))}
    rec = np.array([codes[g] for g in groups.tolist()], dtype=np.int64)
    return rec, np.lexsort((wt[:, 0], rec))


def _transform(L, z, rec, order, gate_b, gamma, q_pop):
    """Gated + offset logit for one set of recordings."""
    Lg = L + (z @ gate_b if gate_b is not None else 0.0)
    if gamma == 0.0:
        return Lg
    q = G.running_quantile(Lg, rec, order, Q_RUN, q_pop, N0)
    return Lg - gamma * (q - q_pop)


def fit(train, ctx):
    import time
    t0 = time.perf_counter()
    cfg = _config()
    fc = G.feature_columns(ctx.feature_names)
    train = sorted(train, key=lambda c: c.name)
    n = sum(c.index.size for c in train)
    X = np.empty((n, len(ctx.feature_names)), dtype=np.float64)
    y = np.empty(n, dtype=np.int8)
    span = {}
    pos = 0
    for c in train:                                   # identical to the reference
        full = ctx.features(c.name)
        mean, std = _stats(full)
        rows = full if c.index.size == full.shape[0] else full[c.index]
        X[pos:pos + rows.shape[0]] = _z(rows, mean, std)
        y[pos:pos + rows.shape[0]] = c.y
        span[c.name] = (pos, pos + rows.shape[0])
        pos += rows.shape[0]
        del full, rows
    base = _fit_model(cfg, X, y)
    ctx.log(f"base fitted on {n} rows ({time.perf_counter() - t0:.0f} s)")

    # ---- out-of-fold scores on training subjects (two subject halves) ----------
    subjects = sorted({G.subject_of(c.name) for c in train})
    halves = [set(subjects[0::2]), set(subjects[1::2])]
    oof = {}
    for h, held in enumerate(halves):
        mask = np.ones(n, dtype=bool)
        for c in train:
            if G.subject_of(c.name) in held:
                a, b = span[c.name]
                mask[a:b] = False
        inner = _fit_model(cfg, X[mask], y[mask], max_iter=INNER_MAX_ITER)
        ctx.log(f"inner model {h} fitted on {int(mask.sum())} rows; scoring {sorted(held)} "
                f"({time.perf_counter() - t0:.0f} s)")
        for c in train:
            if G.subject_of(c.name) not in held:
                continue
            full = ctx.features(c.name)
            mean, std = _stats(full)
            L = inner.decision_function(_z(full, mean, std)).astype(np.float64)
            groups, wt = ctx.window_grid(c.name)
            yf = np.zeros(full.shape[0], dtype=np.int8)
            yf[c.index] = c.y
            oof[c.name] = {"L": L, "raw": G.raw_state(full, fc), "y": yf,
                           "groups": np.asarray(groups).astype(str), "wt": np.asarray(wt, np.float64)}
            del full
        del inner
    del X, y
    ctx.log(f"OOF grids scored ({time.perf_counter() - t0:.0f} s)")

    # ---- concatenate OOF grids in time order ----------------------------------
    Ls, raws, ys, recs, wss, wes = [], [], [], [], [], []
    base_code = 0
    for name in sorted(oof):
        o = oof[name]
        rec, order = _time_order(o["groups"], o["wt"])
        Ls.append(o["L"][order]); raws.append(o["raw"][order]); ys.append(o["y"][order])
        recs.append(rec[order] + base_code); wss.append(o["wt"][order, 0]); wes.append(o["wt"][order, 1])
        base_code += int(rec.max()) + 1
    oof.clear()
    L = np.concatenate(Ls); raw = np.concatenate(raws); yy = np.concatenate(ys)
    rec = np.concatenate(recs); ws = np.concatenate(wss); we = np.concatenate(wes)
    del Ls, raws, ys, recs, wss, wes
    order = np.arange(L.size)                         # already in time order

    knots = {"emg": float(np.quantile(raw[:, 2], 0.99)), "ll": float(np.quantile(raw[:, 3], 0.99))}
    z = G.state_indices(raw, knots)

    # ---- gate ------------------------------------------------------------------
    tau = float(np.quantile(L[yy == 0], HIGH_Q))
    H = L >= tau
    F = np.column_stack([L[H], z[H]])
    w = G.logistic_fit(F, yy[H].astype(np.float64))
    a, bz = w[1], w[2:]
    gate_b = np.minimum(0.0, bz / a) if a > 0 else np.zeros_like(bz)
    ctx.log(f"gate: tau={tau:.3f} n_high={int(H.sum())} pos_high={int(yy[H].sum())} "
            f"slope={a:.3f} b/a={np.round(bz / a if a > 0 else bz, 3).tolist()} -> {np.round(gate_b, 3).tolist()}")

    # ---- choose configuration by the proxy endpoint on OOF grids --------------
    px = G.Proxy(rec, ws, we, yy)
    q_pop = {False: float(np.quantile(L, Q_RUN)), True: float(np.quantile(L + z @ gate_b, Q_RUN))}
    results, acts = [], {}
    for gamma in GAMMAS:
        for gate_on in (False, True):
            Lt = _transform(L, z, rec, order, gate_b if gate_on else None, gamma, q_pop[gate_on])
            act = px.activation(1.0 / (1.0 + np.exp(-Lt)))
            acts[(gate_on, gamma)] = act
            sens = px.sensitivity(act, BUDGETS)
            obj = float(np.mean([sens[b]["sens"] for b in BUDGETS]))
            results.append({"gate": gate_on, "gamma": gamma, "objective": obj,
                            "per_budget": {str(b): sens[b] for b in BUDGETS}})
            ctx.log(f"proxy gate={gate_on} gamma={gamma}: obj={obj:.4f} "
                    + " ".join(f"@{b:g}:{sens[b]['det']}/{px.n_true},fa{sens[b]['fa']}" for b in BUDGETS))
    best = max(r["objective"] for r in results)
    chosen = next(r for r in results if r["objective"] >= best - TIE)   # simplest first
    ctx.log(f"chosen: gate={chosen['gate']} gamma={chosen['gamma']} (best {best:.4f}) "
            f"({time.perf_counter() - t0:.0f} s)")

    # ---- what the gate removes on training subjects (base threshold @ 5/24h) ---
    removal = {}
    for b in BUDGETS:
        a0 = acts[(False, 0.0)]
        a1 = acts[(True, 0.0)]
        t = px.threshold_for_budget(a0, b)
        if not np.isfinite(t):
            continue
        s0, e0 = px.events(a0, t)
        s1, e1 = px.events(a1, t)
        if s1.size:
            j = np.searchsorted(s1, e0, side="left") - 1
            survives = (j >= 0) & (e1[np.maximum(j, 0)] > s0)
        else:
            survives = np.zeros(s0.size, bool)
        on_sz = px.overlaps_reference(s0, e0)
        removal[str(b)] = {"threshold": t, "alarms_base": int(s0.size), "alarms_on_seizure": int(on_sz.sum()),
                           "removed": int((~survives).sum()),
                           "removed_on_seizure": int((~survives & on_sz).sum())}
    ctx.log(f"gate removal on training OOF at the base threshold: {removal}")
    report = {"n_oof_windows": int(L.size), "n_true_events": px.n_true, "hours": px.seconds / 3600,
              "tau": tau, "n_high": int(H.sum()), "pos_high": int(yy[H].sum()), "logit_coef": w.tolist(),
              "gate_b": gate_b.tolist(), "state_names": list(G.STATE_NAMES), "knots": knots,
              "state_prevalence": {nm: float(np.mean(z[:, i] > 0)) for i, nm in enumerate(G.STATE_NAMES)},
              "q_pop": {str(k): v for k, v in q_pop.items()}, "configs": results,
              "chosen": {"gate": chosen["gate"], "gamma": chosen["gamma"]}, "removal": removal,
              "subject_halves": [sorted(h) for h in halves]}
    try:
        with open(os.path.join(ctx.scratch_dir, "fit_report.json"), "w") as fh:
            json.dump(report, fh, indent=1, default=float)
    except OSError:
        pass
    return {"base": base, "fc": fc, "knots": knots, "gate_b": gate_b, "q_pop": q_pop,
            "gate_on": chosen["gate"], "gamma": chosen["gamma"]}


def predict(model, test, ctx):
    mean, std = _stats(test.X)
    L = model["base"].decision_function(_z(test.X, mean, std)).astype(np.float64)
    z = G.state_indices(G.raw_state(test.X, model["fc"]), model["knots"])
    rec, order = _time_order(np.asarray(test.groups).astype(str), np.asarray(test.window_times, np.float64))
    gb = model["gate_b"] if model["gate_on"] else None
    out = _transform(L, z, rec, order, gb, model["gamma"], model["q_pop"][model["gate_on"]])
    # variants for the worker's own analysis (label-free; scratch only)
    try:
        variants = {"base": L, "gate": _transform(L, z, rec, order, model["gate_b"], 0.0, 0.0),
                    "offset": _transform(L, z, rec, order, None, 1.0, model["q_pop"][False]),
                    "gate_offset": _transform(L, z, rec, order, model["gate_b"], 1.0, model["q_pop"][True]),
                    "chosen": out}
        for k, v in variants.items():
            np.save(os.path.join(ctx.scratch_dir, f"{test.name}.variant_{k}.npy"), v)
    except OSError:
        pass
    return 1.0 / (1.0 + np.exp(-out))
