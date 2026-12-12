"""A minimal, dependency-free EDF reader tailored to the CHB-MIT database.

EDF (European Data Format) has a simple, well-specified layout:

* a 256-byte top header (version, patient/recording id, start date/time,
  header length, number of data records, record duration, number of signals)
* a per-signal header block (label, transducer, physical/digital min & max,
  samples-per-record, ...) of 256 bytes per signal
* the data: ``num_records`` records, each holding, per signal,
  ``samples_per_record[i]`` little-endian int16 values

Every CHB-MIT recording uses a single uniform sampling rate (256 Hz) and standard
EDF (not EDF+ with embedded annotations), so this reader covers the dataset fully.
For other datasets, swap in MNE (`mne.io.read_raw_edf`) behind the same interface.

Reference: Kemp & Olivan (2003), "European data format 'plus' (EDF+)".
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np


@dataclass
class EdfData:
    labels: List[str]          # signal labels, in file order
    data: np.ndarray           # shape (n_signals, n_samples), float32, physical units
    sfreq: float               # sampling frequency (Hz), assumed uniform across signals
    n_samples: int
    duration_s: float

    def channel_index(self, name: str) -> int:
        return self.labels.index(name)


def _read_ascii(buf: bytes) -> str:
    return buf.decode("ascii", errors="ignore").strip()


def read_edf(path: str, wanted_indices: Optional[List[int]] = None) -> EdfData:
    """Read an EDF file into physical-unit float32 samples.

    Parameters
    ----------
    path : str
        Path to the .edf file.
    wanted_indices : list[int], optional
        If given, only these signal indices are decoded and returned (in this
        order).  Decoding a subset still requires reading the full file but
        avoids building large arrays for channels we will discard.
    """
    with open(path, "rb") as fh:
        header = fh.read(256)
        if len(header) < 256:
            raise ValueError(f"{path}: file shorter than EDF header")

        num_data_records = int(_read_ascii(header[236:244]))
        record_duration = float(_read_ascii(header[244:252]))
        n_signals = int(_read_ascii(header[252:256]))

        # Per-signal header: each field is (field_width * n_signals) bytes.
        sig_header = fh.read(256 * n_signals)
        if len(sig_header) < 256 * n_signals:
            raise ValueError(f"{path}: truncated signal header")

        def field(offset_units: int, width: int) -> List[bytes]:
            start = offset_units
            return [sig_header[start + i * width: start + (i + 1) * width] for i in range(n_signals)]

        off = 0
        labels = [_read_ascii(b) for b in field(off, 16)]; off += 16 * n_signals
        off += 80 * n_signals  # transducer type (unused)
        off += 8 * n_signals   # physical dimension (unused)
        phys_min = np.array([float(_read_ascii(b)) for b in field(off, 8)]); off += 8 * n_signals
        phys_max = np.array([float(_read_ascii(b)) for b in field(off, 8)]); off += 8 * n_signals
        dig_min = np.array([float(_read_ascii(b)) for b in field(off, 8)]); off += 8 * n_signals
        dig_max = np.array([float(_read_ascii(b)) for b in field(off, 8)]); off += 8 * n_signals
        off += 80 * n_signals  # prefiltering (unused)
        samples_per_record = np.array([int(_read_ascii(b)) for b in field(off, 8)]); off += 8 * n_signals

        # Raw data: one record after another, signals concatenated within a record.
        raw = np.fromfile(fh, dtype="<i2")

    total_per_record = int(samples_per_record.sum())
    if num_data_records < 0:
        # Unknown record count: infer from data length.
        num_data_records = raw.size // total_per_record
    expected = num_data_records * total_per_record
    if raw.size < expected:
        # Tolerate a truncated final record by trimming to whole records.
        num_data_records = raw.size // total_per_record
        expected = num_data_records * total_per_record
    raw = raw[:expected].reshape(num_data_records, total_per_record)

    # Per-signal scaling from digital to physical units.
    span_dig = (dig_max - dig_min)
    span_dig[span_dig == 0] = 1.0
    gain = (phys_max - phys_min) / span_dig

    # Column offsets of each signal within a single record.
    offsets = np.concatenate([[0], np.cumsum(samples_per_record)])

    indices = wanted_indices if wanted_indices is not None else list(range(n_signals))
    out_signals = []
    for i in indices:
        cols = raw[:, offsets[i]: offsets[i + 1]]            # (num_records, spr_i)
        phys = (cols.astype(np.float32) - dig_min[i]) * gain[i] + phys_min[i]
        out_signals.append(phys.reshape(-1))                  # flatten records -> continuous

    data = np.vstack(out_signals).astype(np.float32) if out_signals else np.empty((0, 0), np.float32)

    # Uniform sampling rate assumption (true for CHB-MIT). Use the first wanted signal.
    spr0 = samples_per_record[indices[0]] if indices else samples_per_record[0]
    sfreq = float(spr0) / record_duration if record_duration > 0 else 256.0
    n_samples = data.shape[1] if data.size else 0
    duration_s = n_samples / sfreq if sfreq else 0.0
    out_labels = [labels[i] for i in indices]

    return EdfData(labels=out_labels, data=data, sfreq=sfreq,
                   n_samples=n_samples, duration_s=duration_s)


def read_edf_header(path: str) -> dict:
    """Read just the header fields (fast; no signal decoding)."""
    with open(path, "rb") as fh:
        header = fh.read(256)
        n_signals = int(_read_ascii(header[252:256]))
        sig_header = fh.read(256 * n_signals)
    labels = [_read_ascii(sig_header[i * 16:(i + 1) * 16]) for i in range(n_signals)]
    num_data_records = int(_read_ascii(header[236:244]))
    record_duration = float(_read_ascii(header[244:252]))
    off = 16 * n_signals + 80 * n_signals + 8 * n_signals + 8 * n_signals * 4 + 80 * n_signals
    spr = [int(_read_ascii(sig_header[off + i * 8: off + (i + 1) * 8])) for i in range(n_signals)]
    sfreq = spr[0] / record_duration if record_duration > 0 else 256.0
    return {
        "n_signals": n_signals,
        "labels": labels,
        "num_data_records": num_data_records,
        "record_duration": record_duration,
        "samples_per_record": spr,
        "sfreq": sfreq,
        "duration_s": num_data_records * record_duration,
    }
