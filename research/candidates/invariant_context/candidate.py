"""invariant_context, UNION arm (the submitted candidate): the tracked 432 per-channel
features (raw, no per-subject normalisation) plus 360 causal derived features that do
not depend on which channel carries the seizure and that contrast each window with a
contamination-resistant background of the same recording (ic_features.py).

Adaptation: causal. Derived features use only earlier windows of the same recording
(blocks ending 30-90 s or more before the window); nothing crosses recordings. The
model is a HistGradientBoosting classifier with the tracked model settings. The
comparison arms (dev/arm_tracked.py.txt, dev/arm_derived.py.txt; restore as .py next
to this file to run them) share the code and differ only in the columns.
Design, pre-registered failure criteria and results: NOTES.md.
"""
from ic_features import fit_arm, predict_arm

SPEC = {"name": "invariant_context", "causal": True, "adaptation": "causal",
        "needs": ["features"]}

ARM = "union"


def fit(train, ctx):
    return fit_arm(ARM, train, ctx)


def predict(model, test, ctx):
    return predict_arm(ARM, model, test, ctx)
