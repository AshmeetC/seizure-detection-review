"""Channel selection and NumPy FFT-based filtering.

Two responsibilities:

1. ``select_canonical_channels`` maps each recording's heterogeneous montage
   onto a fixed 18-channel bipolar set so every patient yields a consistent
   feature dimensionality.  CHB-MIT montages vary (extra channels, duplicated
   ``T8-P8``, mid-recording montage changes), so matching is done by normalized
   name with the first match wins.

2. ``filter_signals`` applies a zero-phase band-pass and optional power-line
   notch using the FFT (rfft -> mask -> irfft).  This keeps the dependency
   footprint to NumPy only; for very long recordings an IIR/FIR design (scipy /
   MNE) would be more memory-efficient, but per-file 1-hour @ 256 Hz is fine.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

import numpy as np

# The 18 bipolar channels common to (nearly) all CHB-MIT patients, in a fixed order.
CANONICAL_CHANNELS: List[str] = [
    "FP1-F7", "F7-T7", "T7-P7", "P7-O1",
    "FP1-F3", "F3-C3", "C3-P3", "P3-O1",
    "FP2-F4", "F4-C4", "C4-P4", "P4-O2",
    "FP2-F8", "F8-T8", "T8-P8", "P8-O2",
    "FZ-CZ", "CZ-PZ",
]


def normalize_channel(name: str) -> str:
    """Normalize an EDF channel label for matching.

    Upper-cases, strips whitespace, and removes a trailing ``-<digit>`` suffix
    that some readers append to de-duplicate repeated labels (e.g. a second
    ``T8-P8`` becomes ``T8-P8-1``).  A legitimate label like ``P7-O1`` is
    unaffected because the suffix pattern requires a hyphen followed only by
    digits at the very end.
    """
    n = name.strip().upper().replace(" ", "")
    n = re.sub(r"-\d+$", "", n)
    return n


def select_canonical_channels(labels: List[str]) -> List[Tuple[str, int]]:
    """Return [(canonical_name, signal_index), ...] for channels found in ``labels``.

    Order follows ``CANONICAL_CHANNELS``; only the first occurrence of each name
    is used; channels not present are simply omitted.
    """
    norm = [normalize_channel(lbl) for lbl in labels]
    picks: List[Tuple[str, int]] = []
    used: set = set()
    for canon in CANONICAL_CHANNELS:
        for i, nm in enumerate(norm):
            if nm == canon and i not in used:
                picks.append((canon, i))
                used.add(i)
                break
    return picks


def _fft_filter(data: np.ndarray, sfreq: float,
                l_freq: Optional[float], h_freq: Optional[float],
                notch_freq: Optional[float]) -> np.ndarray:
    """Zero-phase band-pass + notch via rfft. data: (n_ch, n_samp)."""
    n = data.shape[1]
    if n < 4:
        return data.astype(np.float32, copy=False)
    freqs = np.fft.rfftfreq(n, d=1.0 / sfreq)
    mask = np.ones(freqs.shape, dtype=np.float64)
    if l_freq is not None:
        mask[freqs < l_freq] = 0.0
    if h_freq is not None:
        mask[freqs > h_freq] = 0.0
    if notch_freq is not None:
        # Remove a +-1 Hz band around the mains frequency and its harmonics in range.
        f0 = notch_freq
        while f0 < freqs[-1]:
            mask[(freqs >= f0 - 1.0) & (freqs <= f0 + 1.0)] = 0.0
            f0 += notch_freq
    spec = np.fft.rfft(data, axis=1)
    spec *= mask  # broadcast over channels
    out = np.fft.irfft(spec, n=n, axis=1)
    return out.astype(np.float32)


def filter_signals(data: np.ndarray, sfreq: float, pp_cfg: Dict) -> np.ndarray:
    """Apply preprocessing described by the ``preprocessing`` config block."""
    out = _fft_filter(
        data, sfreq,
        l_freq=pp_cfg.get("l_freq"),
        h_freq=pp_cfg.get("h_freq"),
        notch_freq=pp_cfg.get("notch_freq"),
    )
    return out


def load_and_preprocess(path: str, cfg: Dict):
    """Read an EDF, select canonical channels, filter, and return clean signals.

    Returns ``(data, sfreq, channel_names)`` or ``None`` if the recording lacks
    enough canonical channels (per ``channels.min_required``).
    """
    from .edf import read_edf_header, read_edf

    head = read_edf_header(path)
    picks = select_canonical_channels(head["labels"])
    if len(picks) < cfg["channels"]["min_required"]:
        return None

    names = [c for c, _ in picks]
    idx = [i for _, i in picks]
    edf = read_edf(path, wanted_indices=idx)  # returns channels in canonical order

    data = edf.data
    if cfg["preprocessing"].get("to_microvolts", True):
        # CHB-MIT physical units are already microvolts; this is a safe no-op-ish
        # guard kept for clarity / other datasets.
        pass

    data = filter_signals(data, edf.sfreq, cfg["preprocessing"])
    return data, edf.sfreq, names
