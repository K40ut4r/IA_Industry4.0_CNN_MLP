"""Baselines and classical regressors for flank-wear estimation."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR


class TrainMeanBaseline(BaseEstimator, RegressorMixin):
    """Predicts the training mean: the floor any model must clear."""

    def fit(self, X, y):
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.mean_)


class TimeOnlyBaseline(BaseEstimator, RegressorMixin):
    """Wear as a monotone function of cumulated contact time only, pooled over the training tools.

    This is what an engineer knows without any sensor: how long the tool has been cutting.
    Sensor models are only useful if they beat it.
    """

    def fit(self, X, y):
        self.iso_ = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(np.ravel(X), y)
        return self

    def predict(self, X):
        return self.iso_.predict(np.ravel(X))


class MachineTimeBaseline(BaseEstimator, RegressorMixin):
    """Time-only, but fitted per machine: wear(contact time) learnt from the other tools of the same
    machine. This is the fair reference for leave-one-tool-out, where the test machine has been seen:
    an engineer would know that machine's typical tool life. Falls back to the pooled curve for a
    machine without training tools (leave-one-machine-out, where it equals TimeOnlyBaseline).

    X columns: [contact time, machine id]. The machine id is allowed here only, never in sensor models.
    """

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        self.pooled_ = TimeOnlyBaseline().fit(X[:, :1], y)
        self.per_machine_ = {
            m: TimeOnlyBaseline().fit(X[X[:, 1] == m, :1], y[X[:, 1] == m]) for m in np.unique(X[:, 1])
        }
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        out = np.empty(len(X))
        for m in np.unique(X[:, 1]):
            sel = X[:, 1] == m
            out[sel] = self.per_machine_.get(m, self.pooled_).predict(X[sel, :1])
        return out


def make_model(name: str, hp: dict[str, Any], seed: int) -> BaseEstimator | Pipeline:
    if name == "random_forest":
        return RandomForestRegressor(random_state=seed, n_jobs=-1, **hp)
    if name == "xgboost":
        from xgboost import XGBRegressor

        return XGBRegressor(random_state=seed, n_jobs=-1, tree_method="hist", **hp)
    if name == "svr":
        return make_pipeline(StandardScaler(), SVR(**hp))
    raise ValueError(f"unknown model {name!r}")
