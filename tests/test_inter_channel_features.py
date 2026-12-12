"""Unit tests for Workstream B: inter-channel correlation features and the
config-signature cache key (sdlib.features + sdlib.config).

These verify the feature contract independently of any developer-reported
numbers: names<->values length parity, the exact n*(n-1)/2 inter-channel block
size with names matching ``_channel_pairs`` ordering, constant-channel handling,
and that ``config_signature`` changes when ``features.inter_channel`` toggles.
"""
import copy

import numpy as np
import pytest

from sdlib.config import config_signature, load_config
from sdlib.features import (
    _channel_pairs,
    _inter_channel_corr,
    extract_features,
    feature_names,
    n_inter_channel_features,
)


BANDS = {
    "delta": [0.5, 4.0],
    "theta": [4.0, 8.0],
    "alpha": [8.0, 13.0],
    "beta": [13.0, 30.0],
    "gamma": [30.0, 50.0],
}
SFREQ = 256.0


def _synthetic_window(n_ch=18, seconds=4.0, seed=0):
    rng = np.random.default_rng(seed)
    n_samp = int(round(seconds * SFREQ))
    return rng.standard_normal((n_ch, n_samp)).astype(np.float64)


@pytest.mark.parametrize("n_ch", [4, 18])
def test_feature_names_length_matches_output_inter_channel_off(n_ch):
    channels = [f"CH{i}" for i in range(n_ch)]
    win = _synthetic_window(n_ch)
    names = feature_names(channels, BANDS, inter_channel=False)
    feat = extract_features(win, SFREQ, BANDS, inter_channel=False)
    assert len(names) == feat.shape[0]


@pytest.mark.parametrize("n_ch", [4, 18])
def test_feature_names_length_matches_output_inter_channel_on(n_ch):
    channels = [f"CH{i}" for i in range(n_ch)]
    win = _synthetic_window(n_ch)
    names = feature_names(channels, BANDS, inter_channel=True)
    feat = extract_features(win, SFREQ, BANDS, inter_channel=True)
    assert len(names) == feat.shape[0]


def test_inter_channel_block_size_is_n_choose_2():
    channels = [f"CH{i}" for i in range(18)]
    win = _synthetic_window(18)
    feat_off = extract_features(win, SFREQ, BANDS, inter_channel=False)
    feat_on = extract_features(win, SFREQ, BANDS, inter_channel=True)
    delta = feat_on.shape[0] - feat_off.shape[0]
    assert delta == 18 * 17 // 2 == 153
    assert delta == n_inter_channel_features(channels)


def test_inter_channel_names_match_channel_pairs_ordering():
    channels = [f"CH{i}" for i in range(18)]
    names_off = feature_names(channels, BANDS, inter_channel=False)
    names_on = feature_names(channels, BANDS, inter_channel=True)
    appended = names_on[len(names_off):]
    pairs = _channel_pairs(channels)
    assert len(appended) == len(pairs)
    for k, (i, j) in enumerate(pairs):
        assert appended[k] == f"corr__{channels[i]}__{channels[j]}"


def test_inter_channel_values_align_with_names():
    """The k-th appended value equals the correlation for the k-th pair name."""
    channels = [f"CH{i}" for i in range(18)]
    win = _synthetic_window(18, seed=7)
    names_off = feature_names(channels, BANDS, inter_channel=False)
    feat_on = extract_features(win, SFREQ, BANDS, inter_channel=True)
    pairs = _channel_pairs(range(18))
    ref = _inter_channel_corr(win, pairs).astype(np.float32)
    tail = feat_on[len(names_off):]
    assert tail.shape[0] == len(pairs)
    assert np.array_equal(tail, ref)


def test_inter_channel_values_clipped_to_unit_range():
    win = _synthetic_window(18, seed=3)
    pairs = _channel_pairs(range(18))
    corr = _inter_channel_corr(win, pairs)
    assert corr.min() >= -1.0
    assert corr.max() <= 1.0


def test_constant_channel_yields_zero_correlation_not_nan():
    win = _synthetic_window(18, seed=1)
    win[5, :] = 42.0  # zero-variance channel
    pairs = _channel_pairs(range(18))
    corr = _inter_channel_corr(win, pairs)
    assert not np.isnan(corr).any()
    ch5_idx = [k for k, (i, j) in enumerate(pairs) if i == 5 or j == 5]
    assert np.allclose(corr[ch5_idx], 0.0)


def test_self_correlation_logic_perfectly_correlated_pair_is_one():
    win = _synthetic_window(4, seed=2)
    win[1, :] = win[0, :] * 3.0  # CH1 is a positive scaling of CH0 -> corr +1
    pairs = _channel_pairs(range(4))
    corr = _inter_channel_corr(win, pairs)
    k = pairs.index((0, 1))
    assert corr[k] == pytest.approx(1.0, abs=1e-5)


def test_config_signature_differs_when_inter_channel_toggles():
    cfg = load_config()
    cfg_off = copy.deepcopy(cfg)
    cfg_on = copy.deepcopy(cfg)
    cfg_off["features"]["inter_channel"] = False
    cfg_on["features"]["inter_channel"] = True
    assert config_signature(cfg_off) != config_signature(cfg_on)
