"""Unfamiliarity (novelty) detectors on engineered features.

Each detector is fitted on runs from known conditions and returns a score per run: higher means the
run looks less like anything seen in training. A score is evidence of *unfamiliar input*, not of a
wrong prediction or of a failing tool; E6 measures how far those three coincide.
"""

from __future__ import annotations

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

DETECTORS = ("mahalanobis", "knn", "isolation_forest")


class NoveltyDetector:
    """Standardize on the training runs, then score distance from them."""

    def __init__(self, kind: str, k: int = 10, n_estimators: int = 200, seed: int = 0):
        if kind not in DETECTORS:
            raise ValueError(f"unknown detector {kind!r}; choose from {DETECTORS}")
        self.kind, self.k, self.n_estimators, self.seed = kind, k, n_estimators, seed

    def fit(self, X: np.ndarray) -> NoveltyDetector:
        self.scaler_ = StandardScaler().fit(X)
        Z = self.scaler_.transform(X)
        if self.kind == "mahalanobis":
            # Ledoit-Wolf shrinkage: the 41 features are strongly correlated and the plain covariance
            # is close to singular.
            self.model_ = LedoitWolf().fit(Z)
        elif self.kind == "knn":
            self.model_ = NearestNeighbors(n_neighbors=self.k).fit(Z)
        else:
            self.model_ = IsolationForest(
                n_estimators=self.n_estimators, random_state=self.seed, n_jobs=-1
            ).fit(Z)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        Z = self.scaler_.transform(X)
        if self.kind == "mahalanobis":
            return np.sqrt(self.model_.mahalanobis(Z))
        if self.kind == "knn":
            dist, _ = self.model_.kneighbors(Z)
            return dist.mean(axis=1)
        return -self.model_.score_samples(Z)


def auroc(familiar: np.ndarray, unfamiliar: np.ndarray) -> float:
    """P(score of an unfamiliar run > score of a familiar run), ties counted half (Mann-Whitney)."""
    from scipy.stats import rankdata

    s = np.concatenate([familiar, unfamiliar])
    r = rankdata(s)[len(familiar) :]
    n0, n1 = len(familiar), len(unfamiliar)
    return float((r.sum() - n1 * (n1 + 1) / 2) / (n0 * n1))
