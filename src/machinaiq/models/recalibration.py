"""Recalibration of a trained model's predictions on a new machine from a few measured layers.

All methods work at layer level: ``pred`` is a model's mean prediction over a layer, ``wear`` the
layer's label and ``c`` its mean cumulated contact time (s). They are fitted on calibration layers
(measured on the new machine) and applied to other layers. None of them retrains the base model.
"""

from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression

METHODS = ("none", "offset", "linear", "time_from_calibration")

# A slope fitted on a few early layers can be extreme (their predictions span a narrow range); clip it
# to a plausible range so the correction cannot amplify errors without bound.
SLOPE_RANGE = (0.5, 2.0)
MIN_LAYERS_LINEAR = 4


class Recalibrator:
    def __init__(self, method: str):
        if method not in METHODS:
            raise ValueError(f"unknown method {method!r}; choose from {METHODS}")
        self.method = method

    def fit(self, pred: np.ndarray, wear: np.ndarray, c: np.ndarray) -> Recalibrator:
        pred, wear, c = (np.asarray(a, float) for a in (pred, wear, c))
        self.a_, self.b_ = 0.0, 1.0
        if self.method == "offset" or (self.method == "linear" and len(pred) < MIN_LAYERS_LINEAR):
            self.a_ = float(np.mean(wear - pred))
        elif self.method == "linear":
            b, a = np.polyfit(pred, wear, 1) if np.ptp(pred) > 0 else (1.0, np.mean(wear - pred))
            self.b_ = float(np.clip(b, *SLOPE_RANGE))
            self.a_ = float(np.mean(wear) - self.b_ * np.mean(pred))
        elif self.method == "time_from_calibration":
            # Wear as a function of contact time, from the calibration layers alone. Beyond their range it
            # stays flat (no extrapolation), like the E1 time baselines.
            self.iso_ = IsotonicRegression(out_of_bounds="clip").fit(c, wear)
        return self

    def transform(self, pred: np.ndarray, c: np.ndarray) -> np.ndarray:
        if self.method == "time_from_calibration":
            return self.iso_.predict(np.asarray(c, float))
        return self.a_ + self.b_ * np.asarray(pred, float)
