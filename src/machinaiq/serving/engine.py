"""Inference engine for one replay scenario: features -> estimate -> calibrated interval -> familiarity.

Every computation reuses the experiment code:
- features: ``machinaiq.features.signal.run_features`` on the raw signals (the only preprocessing path);
- estimate: the scenario's E1 Random Forest;
- intervals: ``machinaiq.analysis.intervals.interval`` with the scenario's E10 calibration layers;
- quantile-forest bounds: ``machinaiq.analysis.intervals.qrf_quantiles``;
- familiarity: the scenario's E6 detector and ``machinaiq.analysis.intervals.machine_alarm``.

Inference never sees a label. Runs are read with their label group dropped
(:func:`read_signals`), files are only opened through names in the label-free run index, and the
feature schema is checked against the leakage rules. Intervals are only produced for a completed
layer, the unit E10 calibrated them on.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from machinaiq.analysis.intervals import interval, machine_alarm, qrf_quantiles
from machinaiq.config import PROJECT_ROOT, raw_dir
from machinaiq.data.io import Run, read_run
from machinaiq.features.leakage import assert_no_leakage
from machinaiq.features.signal import run_features

MANIFEST = Path("reports") / "platform" / "manifest.json"


class ArtifactError(RuntimeError):
    """A bundle is missing, altered, or does not belong to the manifest."""


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest(root: Path = PROJECT_ROOT) -> dict:
    path = root / MANIFEST
    if not path.exists():
        raise ArtifactError(f"no platform manifest at {path}; run `dvc repro platform_artifacts`")
    return json.loads(path.read_text(encoding="utf-8"))


def load_bundle(scenario_id: str, root: Path = PROJECT_ROOT, manifest: dict | None = None) -> dict:
    """Load a bundle after checking its SHA-256 against the manifest (refuse on any mismatch)."""
    manifest = manifest or load_manifest(root)
    entry = next((e for e in manifest["scenarios"] if e["scenario"]["scenario_id"] == scenario_id), None)
    if entry is None:
        raise ArtifactError(f"unknown scenario {scenario_id!r}")
    path = root / entry["bundle"]["path"]
    if not path.exists():
        raise ArtifactError(f"bundle missing: {path}")
    if _sha256(path) != entry["bundle"]["sha256"]:
        raise ArtifactError(f"bundle {scenario_id} does not match its manifest hash")
    bundle = joblib.load(path)
    if bundle["scenario"] != entry["scenario"]:
        raise ArtifactError(f"bundle {scenario_id} contract differs from the manifest")
    return bundle


def load_run_index(root: Path = PROJECT_ROOT, manifest: dict | None = None) -> pd.DataFrame:
    manifest = manifest or load_manifest(root)
    path = root / manifest["run_index"]["path"]
    if _sha256(path) != manifest["run_index"]["sha256"]:
        raise ArtifactError("run index does not match its manifest hash")
    idx = pd.read_parquet(path)
    if "wear" in idx.columns:
        raise ArtifactError("the replay run index must not contain labels")
    return idx


def read_signals(path: Path) -> Run:
    """A run's signals only: the HDF5 label group (wear, contact time, ids) is dropped."""
    run = read_run(path)
    return Run(filename=run.filename, labels={}, machine=run.machine, sensor=run.sensor)


@dataclass(frozen=True)
class LayerEstimate:
    tool: int
    layer: int
    n_runs: int
    c: float  # mean contact time of the layer's runs (s), from the run index
    pred: float  # layer-mean Random Forest estimate (um)
    sigma: float  # std over trees of the layer-mean estimate (um)
    quantiles: dict[str, float]  # quantile-forest bounds, layer means of run-level quantiles


class InferenceEngine:
    def __init__(self, bundle: dict, raw: Path | None = None):
        self.bundle = bundle
        self.scenario = bundle["scenario"]
        self.model_cols = list(bundle["feature_schema"]["model"])
        self.fam_cols = list(bundle["feature_schema"]["familiarity"])
        assert_no_leakage(self.model_cols + self.fam_cols)
        self.rf = bundle["rf"]
        self.raw = raw or raw_dir()
        cfg = bundle["interval_config"]
        self.qs = sorted(
            {round(a / 2, 6) for a in cfg["alphas"]} | {round(1 - a / 2, 6) for a in cfg["alphas"]}
        )

    # --- features -------------------------------------------------------------------------------
    def features_from_raw(self, filename: str) -> dict[str, float]:
        """Feature values for one run, from its raw signals. ``filename`` must come from the run index."""
        f = run_features(read_signals(self.raw / filename))
        row = {c: float(f[c]) for c in [*self.model_cols, *self.fam_cols]}
        bad = [c for c, v in row.items() if not np.isfinite(v)]
        if bad:
            raise ValueError(f"{filename}: non-finite features {bad}")
        return row

    # --- estimates ------------------------------------------------------------------------------
    def run_estimate(self, rows: pd.DataFrame) -> np.ndarray:
        return self.rf.predict(rows[self.model_cols].to_numpy(float))

    def layer_estimate(self, tool: int, layer: int, rows: pd.DataFrame, c: float) -> LayerEstimate:
        """Layer quantities exactly as E10 computed them (means over the layer's runs)."""
        X = rows[self.model_cols].to_numpy(float)
        pred = self.rf.predict(X)
        trees = np.stack([t.predict(X) for t in self.rf.estimators_])  # (n_trees, n_runs)
        qv = qrf_quantiles(
            self.bundle["rf_leaves_train"], self.rf.apply(X), self.bundle["rf_y_train"], self.qs
        )
        return LayerEstimate(
            tool=int(tool),
            layer=int(layer),
            n_runs=len(rows),
            c=float(c),
            pred=float(pred.mean()),
            sigma=float(trees.mean(axis=1).std()),
            quantiles={f"q{q:g}": float(v) for q, v in zip(self.qs, qv.mean(axis=0), strict=True)},
        )

    def interval(self, est: LayerEstimate, method: str, alpha: float, source: str) -> dict:
        """E10 interval for a completed layer, from the scenario's calibration layers."""
        cfg = self.bundle["interval_config"]
        if method not in cfg["methods"]:
            raise ValueError(f"method {method!r} is not served; choose from {cfg['methods']}")
        cal = self.bundle["calibration"][source]
        t = pd.DataFrame([{"tool": est.tool, "layer": est.layer, "pred": est.pred, "sigma": est.sigma}])
        if method == "qrf":
            lo, hi = f"q{alpha / 2:g}", f"q{1 - alpha / 2:g}"
            t = t.assign(lo=est.quantiles[lo], hi=est.quantiles[hi])
            cal = cal.assign(lo=cal[lo], hi=cal[hi])
        r = interval(t, cal, method, alpha, cfg).iloc[0]
        return {
            "method": method,
            "nominal_target": round(1 - alpha, 6),
            "calibration_source": source,
            "calibration_tools": int(cal.tool.nunique()),
            "lower_um": float(r.lower),
            "upper_um": float(r.upper),
            "width_um": float(r.width),
            "q": float(r.q),
            "k": int(r.k),
            "n": int(r.n),
            "capped": bool(r.capped),
            "flag": str(r.flag),
            "formal_guarantee": False,
        }

    # --- familiarity ----------------------------------------------------------------------------
    def familiarity_scores(self, rows: pd.DataFrame, mode: str) -> np.ndarray:
        det = self.bundle["detectors"][mode]["detector"]
        return det.score(rows[self.fam_cols].to_numpy(float))

    def familiarity(self, first_layer_rows: pd.DataFrame, mode: str = "cv_tools") -> dict:
        """Machine-level decision from the runs of the first layer cut on the machine (E10 rule)."""
        thr = self.bundle["detectors"][mode]["threshold"]
        share = self.bundle["policy"]["alarm"]["first_layer_share"]
        s = self.familiarity_scores(first_layer_rows, mode)
        alarm = machine_alarm(s, thr, share)
        return {
            "state": "unfamiliar" if alarm else "familiar",
            "threshold_mode": mode,
            "threshold": thr,
            "runs": len(s),
            "runs_above": int((s > thr).sum()),
            "share_required": share,
            "detector": "isolation_forest/controller",
        }
