"""Independent tests for score adaptation."""
import logging
import os

import numpy as np
import pytest

from sdlib.config import load_config
from sdlib.crosspatient import evaluate_holdout
from sdlib.dataset import _cache_path
import sdlib.score_adapt as sa


def test_zscore_matches_definition():
    rng = np.random.RandomState(0)
    scores = rng.randn(200) * 3.0 + 5.0
    params = sa.fit_transform_params(scores, "zscore")
    out = sa.apply_transform(scores, params, "zscore")
    expected = (scores - scores.mean()) / scores.std()
    np.testing.assert_allclose(out, expected, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(out.mean(), 0.0, atol=1e-8)
    np.testing.assert_allclose(out.std(), 1.0, atol=1e-8)


def test_zscore_degenerate_std_falls_back_to_one_not_nan():
    scores = np.full(50, 7.0)
    params = sa.fit_transform_params(scores, "zscore")
    out = sa.apply_transform(scores, params, "zscore")
    assert np.all(np.isfinite(out))
    np.testing.assert_array_equal(out, np.zeros_like(out))


def test_quantile_is_rank_transform_in_unit_interval():
    rng = np.random.RandomState(1)
    scores = rng.randn(500)
    params = sa.fit_transform_params(scores, "quantile")
    out = sa.apply_transform(scores, params, "quantile")
    assert np.all(np.isfinite(out))
    assert out.min() >= 0.0 and out.max() <= 1.0
    order = np.argsort(scores)
    assert np.all(np.diff(out[order]) >= -1e-12)


def test_quantile_ties_get_averaged_rank_not_nan_or_inf():
    scores = np.array([1.0, 1.0, 1.0, 2.0, 3.0, 3.0])
    params = sa.fit_transform_params(scores, "quantile")
    out = sa.apply_transform(scores, params, "quantile")
    assert np.all(np.isfinite(out))
    assert out[0] == out[1] == out[2]
    assert out[4] == out[5]
    assert out[0] < out[3] < out[4]


def test_quantile_extrapolation_outside_reference_is_clamped_finite():
    ref = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    params = sa.fit_transform_params(ref, "quantile")
    out = sa.apply_transform(np.array([-100.0, 100.0, np.nan, np.inf]), params, "quantile")
    assert np.isfinite(out[0]) and out[0] == 0.0
    assert np.isfinite(out[1]) and out[1] == 1.0


def test_none_method_is_identity():
    scores = np.array([0.1, 0.9, 0.5])
    out = sa.apply_transform(scores, None, "none")
    np.testing.assert_array_equal(out, scores)
    assert sa.fit_transform_params(scores, "none") is None


def test_leading_window_mask_is_per_patient_and_bounded():
    pid = np.array(["a"] * 10 + ["b"] * 10)
    mask = sa.leading_window_mask(pid, step_seconds=60.0, minutes=3.0)
    assert mask.sum() == 6
    assert np.all(mask[:3]) and not np.any(mask[3:10])
    assert np.all(mask[10:13]) and not np.any(mask[13:20])


def test_leading_window_mask_zero_or_negative_minutes_is_all_false():
    pid = np.array(["a"] * 5)
    for m in (0, -1, None):
        mask = sa.leading_window_mask(pid, step_seconds=2.0, minutes=m)
        assert not np.any(mask)


def test_unsupervised_branch_never_touches_y_even_if_caller_passes_one():
    rng = np.random.RandomState(2)
    scores = rng.randn(80)
    pid = np.array(["p"] * 80)

    out_no_y, info_no_y = sa.adapt_scores_per_patient(scores, pid, "zscore")
    out_with_y, info_with_y = sa.adapt_scores_per_patient(
        scores, pid, "zscore", y=np.ones(80, dtype=int))
    np.testing.assert_array_equal(out_no_y, out_with_y)
    assert info_no_y["arm"] == info_with_y["arm"] == "unsupervised"


def test_onboarding_requires_y_and_refuses_to_run_without_it():
    scores = np.random.RandomState(3).randn(40)
    pid = np.array(["p"] * 40)
    with pytest.raises(ValueError):
        sa.adapt_scores_per_patient(scores, pid, "zscore", onboarding_minutes=5.0)


def test_onboarding_fits_only_on_leading_interictal_window():
    n = 100
    pid = np.array(["p"] * n)
    step = 1.0
    y = np.zeros(n, dtype=int)
    y[3:6] = 1
    scores = np.zeros(n)
    scores[:10] = 5.0
    scores[3:6] = 999.0
    scores[10:] = -999.0

    out, info = sa.adapt_scores_per_patient(
        scores, pid, "zscore", onboarding_minutes=10.0 / 60.0, step_seconds=step, y=y)
    assert info["arm"] == "onboarding"
    assert info["onboarding_n_windows_total"] == 7
    leading_interictal_idx = [0, 1, 2, 6, 7, 8, 9]
    np.testing.assert_allclose(out[leading_interictal_idx], 0.0, atol=1e-8)
    assert np.all(np.abs(out[3:6]) > 5.0)
    assert np.all(np.abs(out[10:]) > 5.0)


def test_onboarding_falls_back_to_unsupervised_when_no_interictal_in_window():
    n = 30
    pid = np.array(["p"] * n)
    y = np.zeros(n, dtype=int)
    y[:5] = 1
    scores = np.random.RandomState(4).randn(n)
    out, info = sa.adapt_scores_per_patient(
        scores, pid, "zscore", onboarding_minutes=5.0 / 60.0, step_seconds=1.0, y=y)
    assert "p" in info["fallback_patients"].split(",")
    expected = sa.self_normalize(scores, "zscore")
    np.testing.assert_allclose(out, expected)


def _write_cache(cfg, patient, X, y, groups, window_times, step_seconds=2.0):
    path = _cache_path(cfg, patient)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    names = ["f%d" % i for i in range(X.shape[1])]
    np.savez_compressed(
        path,
        X=np.asarray(X, dtype=np.float32), y=np.asarray(y, dtype=np.int8),
        groups=np.asarray(groups),
        feature_names=np.array(names, dtype=object),
        window_times=np.asarray(window_times, dtype=np.float32),
        step_seconds=float(step_seconds),
        n_files_used=len(set(groups)), n_files_skipped=0,
    )
    return path


def _windows(n, n_feat=5, pos_frac=0.25, seed=0, prefix="rec", base=0.0):
    rng = np.random.RandomState(seed)
    y = np.zeros(n, dtype=np.int8)
    n_pos = max(2, int(n * pos_frac))
    y[:n_pos] = 1
    X = rng.randn(n, n_feat) + base
    X[y == 1, 0] += 4.0
    starts = np.arange(n) * 2.0
    wt = np.column_stack([starts, starts + 4.0])
    groups = np.array(["%s_0.edf" % prefix] * n)
    return X, y, groups, wt


N_TRAIN_EACH = 80
N_HOLDOUT = 60
TRAIN_IDS = ["chb71", "chb72", "chb73", "chb74"]
HOLDOUT_ID = "chb70"


def _base_cfg(tmp_path, score_adapt="none", onboarding_minutes=0,
              threshold_source="train"):
    cfg = load_config()
    cfg["output_dir"] = str(tmp_path / "out")
    cfg["crosspatient"]["cache_dir"] = str(tmp_path / "cache")
    cfg["crosspatient"]["normalize"] = True
    cfg["crosspatient"]["normalize_scope"] = "per_patient"
    cfg["crosspatient"]["threshold_source"] = threshold_source
    cfg["crosspatient"]["record_oracle"] = True
    cfg["crosspatient"]["score_adapt"] = score_adapt
    cfg["crosspatient"]["onboarding_minutes"] = onboarding_minutes
    return cfg


def _build_caches(cfg, holdout_y=None):
    for i, pid in enumerate(TRAIN_IDS):
        X, y, g, wt = _windows(N_TRAIN_EACH, seed=i, prefix=pid, base=float(i))
        _write_cache(cfg, pid, X, y, g, wt)
    Xh, yh, gh, wth = _windows(N_HOLDOUT, seed=99, prefix=HOLDOUT_ID, base=2.0)
    if holdout_y is not None:
        yh = np.asarray(holdout_y, dtype=np.int8)
    _write_cache(cfg, HOLDOUT_ID, Xh, yh, gh, wth)


def _run(tmp_path, **cfg_kwargs):
    cfg = _base_cfg(tmp_path, **cfg_kwargs)
    _build_caches(cfg)
    summary = evaluate_holdout(cfg, HOLDOUT_ID, list(TRAIN_IDS))
    assert summary["status"] == "ok", summary
    return summary, cfg


@pytest.mark.parametrize("method", ["zscore", "quantile"])
def test_roc_pr_auc_invariant_under_score_adapt(tmp_path, method):
    s_none, _ = _run(tmp_path / "none", score_adapt="none")
    s_adapt, _ = _run(tmp_path / method, score_adapt=method)
    assert s_none["roc_auc"] == pytest.approx(s_adapt["roc_auc"], abs=1e-9)
    assert s_none["pr_auc"] == pytest.approx(s_adapt["pr_auc"], abs=1e-9)


def test_score_adapt_none_sets_arm_none_and_matches_unadapted_scores():
    scores = np.array([0.1, 0.4, 0.9])
    pid = np.array(["h", "h", "h"])
    out, info = sa.adapt_scores_per_patient(scores, pid, "none")
    np.testing.assert_array_equal(out, scores)
    assert info["arm"] == "none"


@pytest.mark.parametrize("method", ["zscore", "quantile"])
def test_unsupervised_arm_is_byte_identical_under_holdout_label_permutation(
        tmp_path, method):
    y_a = np.zeros(N_HOLDOUT, dtype=np.int8)
    y_a[:15] = 1
    y_b = np.zeros(N_HOLDOUT, dtype=np.int8)
    y_b[-15:] = 1
    y_c = 1 - y_a

    outs = {}
    for label_name, y_variant in (("a", y_a), ("b", y_b), ("c", y_c)):
        cfg = _base_cfg(tmp_path / label_name, score_adapt=method,
                        threshold_source="train")
        _build_caches(cfg, holdout_y=y_variant)
        summary = evaluate_holdout(cfg, HOLDOUT_ID, list(TRAIN_IDS))
        assert summary["status"] == "ok"
        npz = np.load(os.path.join(cfg["output_dir"], HOLDOUT_ID, "scores.npz"))
        outs[label_name] = (summary["threshold"], npz["scores"])

    thr_a, sc_a = outs["a"]
    thr_b, sc_b = outs["b"]
    thr_c, sc_c = outs["c"]
    assert thr_a == thr_b == thr_c, (
        "LEAKAGE (%s): threshold moved when only held-out LABELS changed: "
        "%r vs %r vs %r" % (method, thr_a, thr_b, thr_c))
    np.testing.assert_array_equal(sc_a, sc_b)
    np.testing.assert_array_equal(sc_a, sc_c)


def test_sa_meta_records_arm_and_never_conflates_unsupervised_and_onboarding(
        tmp_path):
    s_unsup, _ = _run(tmp_path / "unsup", score_adapt="zscore",
                      onboarding_minutes=0)
    assert s_unsup["score_adapt_arm"] == "unsupervised"
    assert s_unsup["onboarding_minutes_used"] == 0.0

    s_onboard, _ = _run(tmp_path / "onboard", score_adapt="zscore",
                        onboarding_minutes=1.0)
    assert s_onboard["score_adapt_arm"] == "onboarding"
    assert s_onboard["onboarding_minutes_used"] == 1.0
    assert s_onboard["onboarding_n_windows_total"] is not None
    assert s_onboard["onboarding_n_windows_total"] > 0


def test_fixed_threshold_source_skips_adaptation(tmp_path, caplog):
    caplog.set_level(logging.WARNING, logger="sdlib.crosspatient")
    s_none, _ = _run(tmp_path / "fx_none", score_adapt="none",
                     threshold_source="fixed")
    s_zscore, _ = _run(tmp_path / "fx_zscore", score_adapt="zscore",
                       threshold_source="fixed")
    out_dir_none = os.path.join(str(tmp_path / "fx_none" / "out"), HOLDOUT_ID)
    out_dir_zscore = os.path.join(str(tmp_path / "fx_zscore" / "out"), HOLDOUT_ID)
    sc_none = np.load(os.path.join(out_dir_none, "scores.npz"))["scores"]
    sc_zscore = np.load(os.path.join(out_dir_zscore, "scores.npz"))["scores"]
    np.testing.assert_array_equal(sc_none, sc_zscore)
    assert s_none["threshold"] == s_zscore["threshold"]
    assert any("score_adapt" in r.message and "fixed" in r.message
              for r in caplog.records)


def test_onboarding_arm_bounded_by_declared_window(tmp_path):
    captured = []
    real_fn = sa.adapt_scores_per_patient

    def _spy(scores, patient_id, method, **kw):
        out, info = real_fn(scores, patient_id, method, **kw)
        if info.get("arm") == "onboarding":
            captured.append((np.array(scores, copy=True), info))
        return out, info

    cfg = _base_cfg(tmp_path, score_adapt="zscore", onboarding_minutes=2.0,
                    threshold_source="train")
    mp = pytest.MonkeyPatch()
    try:
        mp.setattr("sdlib.crosspatient.adapt_scores_per_patient", _spy)
        _build_caches(cfg)
        summary = evaluate_holdout(cfg, HOLDOUT_ID, list(TRAIN_IDS))
    finally:
        mp.undo()
    assert summary["status"] == "ok"
    ho_calls = [c for c in captured if c[1].get("onboarding_minutes") == 2.0]
    assert ho_calls, "onboarding arm never invoked on the held-out patient"
    n_total = ho_calls[-1][1]["onboarding_n_windows_total"]
    assert 0 < n_total <= 60


def test_train_and_holdout_call_adaptation_with_matching_method_and_onboarding(
        tmp_path):
    calls = []
    real_fn = sa.adapt_scores_per_patient

    def _spy(scores, patient_id, method, **kw):
        calls.append({"method": method,
                      "onboarding_minutes": kw.get("onboarding_minutes", 0.0),
                      "n": int(np.asarray(scores).shape[0])})
        return real_fn(scores, patient_id, method, **kw)

    cfg = _base_cfg(tmp_path, score_adapt="quantile", onboarding_minutes=0,
                    threshold_source="train")
    mp = pytest.MonkeyPatch()
    try:
        mp.setattr("sdlib.crosspatient.adapt_scores_per_patient", _spy)
        _build_caches(cfg)
        summary = evaluate_holdout(cfg, HOLDOUT_ID, list(TRAIN_IDS))
    finally:
        mp.undo()
    assert summary["status"] == "ok"
    assert len(calls) >= 2, "expected at least a train-side and a holdout-side call"
    methods = {c["method"] for c in calls}
    ob_minutes = {c["onboarding_minutes"] for c in calls}
    assert methods == {"quantile"}, "train/holdout adaptation method mismatch: %r" % methods
    assert ob_minutes == {0.0}, "train/holdout onboarding_minutes mismatch: %r" % ob_minutes


def test_holdout_oracle_threshold_selected_in_same_adapted_space_as_scores(
        tmp_path):
    summary, cfg = _run(tmp_path, score_adapt="zscore",
                        threshold_source="holdout")
    npz = np.load(os.path.join(cfg["output_dir"], HOLDOUT_ID, "scores.npz"))
    thr = summary["threshold"]
    scores = npz["scores"]
    y = npz["y"]
    pred = (scores >= thr).astype(int)
    tp = int(np.sum((pred == 1) & (y == 1)))
    fn = int(np.sum((pred == 0) & (y == 1)))
    sens = tp / max(tp + fn, 1)
    assert sens == pytest.approx(summary["sensitivity"], abs=1e-9)
