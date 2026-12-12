"""sdlib - building blocks for CHB-MIT patient-specific seizure detection.

Modules
-------
config          : load/merge YAML configuration with sensible defaults
summary_parser  : parse chbNN-summary.txt -> seizure intervals + record metadata
edf             : minimal pure-NumPy EDF reader (tailored to CHB-MIT)
preprocess      : NumPy FFT-based band-pass + notch filtering, channel selection
features        : per-window time- and frequency-domain feature extraction
dataset         : turn a patient's recordings into (X, y, groups) for ML
model           : build the chosen scikit-learn classifier
evaluate        : imbalance-aware metrics + ROC/PR plots
train           : per-patient leakage-safe cross-validation + final model
"""

__version__ = "0.1.0"
