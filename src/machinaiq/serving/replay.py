"""Replay controller: plays one scenario's held-out runs in cutting order through the serving engines.

Order. The held-out tools are cut one after another, the calibration tool first (E8/E10: its first
layer decides machine familiarity and, on an unfamiliar machine, it is the tool inspected for
calibration); the others follow in ascending id. Within a tool, runs are played in run order. The
dataset records no clock across tools, so this sequence is a convention, documented in the contract.

Steps. Step k plays run k: features, run estimate and a provisional layer estimate, with no interval
(``interval_status = awaiting_completed_layer``). A layer is complete when the next run starts a new
layer (the tool returned to the start of the workpiece) or another tool. That step first closes the
previous layer: E10 interval, familiarity (first layer only), decision, inspections. A last step closes
the final layer. Nothing about a layer is decided before it is complete, and no run is looked ahead at.

Guarantees. A replay is deterministic for a given scenario and configuration; the store refuses a run
or layer twice and moves its cursor one step at a time; a reset closes the replay, invalidates its
calibration and keeps its evidence; :meth:`ReplayController.resume` re-derives the in-memory state and
checks it against the stored evidence before continuing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from machinaiq.config import PROJECT_ROOT
from machinaiq.serving.contract import INTERVAL_SOURCE
from machinaiq.serving.decision import Decision, MachineState, Measurement, decide
from machinaiq.serving.engine import InferenceEngine, load_bundle, load_manifest, load_run_index
from machinaiq.serving.reference import LABEL_KIND, ReferenceLabels
from machinaiq.serving.store import EvidenceStore, _json

DEFAULTS = {
    "method": "abs",  # E10 primary policy
    "alpha": 0.1,
    "margin_um": 0.0,
    "threshold_mode": "cv_tools",  # E10 primary familiarity threshold
    "calibration_tool": None,  # default: first held-out tool
    "feature_source": "precomputed",  # or "raw": recompute from the HDF5 signals (identical, slower)
    "inspections": "simulated",  # calibration inspections read the dataset label
}
TIME_COL = "cumulated_tool_contact_time"
TOL = 1e-9


class ReplayError(RuntimeError):
    """An operation that the replay's state does not allow."""


class ConfigError(ReplayError):
    """An invalid replay option."""


def validate_config(config: dict | None, bundle: dict) -> dict:
    cfg = {**DEFAULTS, **(config or {})}
    unknown = set(cfg) - set(DEFAULTS)
    if unknown:
        raise ConfigError(f"unknown replay options {sorted(unknown)}")
    icfg, scen = bundle["interval_config"], bundle["scenario"]
    if cfg["method"] not in icfg["methods"]:
        raise ConfigError(f"method must be one of {icfg['methods']}")
    if cfg["alpha"] not in icfg["alphas"]:
        raise ConfigError(f"alpha must be one of {icfg['alphas']}")
    if cfg["margin_um"] not in bundle["policy"]["margins"]:
        raise ConfigError(f"margin_um must be one of {bundle['policy']['margins']} (the evaluated margins)")
    if cfg["threshold_mode"] not in bundle["detectors"]:
        raise ConfigError(f"threshold_mode must be one of {sorted(bundle['detectors'])}")
    if cfg["calibration_tool"] is None:
        cfg["calibration_tool"] = scen["calibration_tool_options"][0]
    if cfg["calibration_tool"] not in scen["calibration_tool_options"]:
        raise ConfigError(f"calibration_tool must be one of {scen['calibration_tool_options']}")
    if cfg["feature_source"] not in ("precomputed", "raw"):
        raise ConfigError("feature_source must be 'precomputed' or 'raw'")
    if cfg["inspections"] != "simulated":
        raise ConfigError("only simulated calibration inspections are available in replay")
    return cfg


def replay_order(index: pd.DataFrame, scenario: dict, calibration_tool: int) -> pd.DataFrame:
    tools = [calibration_tool] + [t for t in scenario["replay_tool_order"] if t != calibration_tool]
    rank = {t: i for i, t in enumerate(tools)}
    runs = index[index.tool.isin(tools)].copy()
    runs["_tool_rank"] = runs.tool.map(rank)
    runs = runs.sort_values(["_tool_rank", "run"]).drop(columns="_tool_rank").reset_index(drop=True)
    if runs.filename.duplicated().any():
        raise ReplayError("duplicate runs in the replay order")
    return runs


@dataclass
class _Open:
    tool: int
    layer: int
    filenames: list[str] = field(default_factory=list)
    rows: list[dict] = field(default_factory=list)
    run_estimates: list[float] = field(default_factory=list)
    c: list[float] = field(default_factory=list)


@dataclass
class StepRecord:
    step: int
    runs: list[dict] = field(default_factory=list)
    layers: list[dict] = field(default_factory=list)
    inspections: list[dict] = field(default_factory=list)
    references: list[dict] = field(default_factory=list)
    events: list[tuple[str, dict]] = field(default_factory=list)


class ReplayController:
    def __init__(
        self, scenario_id: str, store: EvidenceStore, root: Path = PROJECT_ROOT, raw: Path | None = None
    ):
        self.root, self.store = root, store
        self.manifest = load_manifest(root)
        self.bundle = load_bundle(scenario_id, root, self.manifest)
        self.engine = InferenceEngine(self.bundle, raw=raw)
        self.scenario = self.bundle["scenario"]
        entry = next(e for e in self.manifest["scenarios"] if e["scenario"]["scenario_id"] == scenario_id)
        self.bundle_sha = entry["bundle"]["sha256"]
        self.index = load_run_index(root, self.manifest)
        self.replay_id: int | None = None
        self._features: pd.DataFrame | None = None
        self._labels: ReferenceLabels | None = None

    # --- lifecycle --------------------------------------------------------------------------------
    def start(self, config: dict | None = None) -> int:
        sid = self.scenario["scenario_id"]
        if self.store.active_replay(sid) is not None:
            raise ReplayError(f"a replay of {sid} is running: reset it before starting another")
        self._prepare(validate_config(config, self.bundle))
        manifest_sha = hashlib.sha256(
            (self.root / "reports" / "platform" / "manifest.json").read_bytes()
        ).hexdigest()
        self.store.begin()
        self.store.register_model(sid, self.bundle_sha, manifest_sha, self.bundle["bundle_version"])
        self.replay_id = self.store.create_replay(sid, self.config, self.bundle_sha, self.n_steps)
        self.store.add_event(
            self.replay_id, 0, "replay_started", {"config": self.config, "order": self.tool_order}
        )
        self.store.commit()
        return self.replay_id

    @classmethod
    def resume(cls, store: EvidenceStore, replay_id: int, root: Path = PROJECT_ROOT, raw: Path | None = None):
        """Rebuild a running replay from the store, verifying every stored step on the way."""
        r = store.replay(replay_id)
        if r is None or r["status"] != "running":
            raise ReplayError(f"replay {replay_id} is not running")
        self = cls(r["scenario_id"], store, root, raw)
        if r["bundle_sha256"] != self.bundle_sha:
            raise ReplayError("the bundle changed since this replay started")
        self._prepare(json.loads(r["config_json"]))
        self.replay_id = replay_id
        tables = ("run_predictions", "layer_results", "inspections", "reference_labels")
        stored = {t: store.rows(t, replay_id) for t in tables}
        beyond = [t for t in tables if any(row["step"] >= r["cursor"] for row in stored[t])]
        if beyond:
            raise ReplayError(f"stored {beyond} rows past the cursor (step {r['cursor']})")
        for k in range(r["cursor"]):
            self._verify(self._execute(k), stored)
        return self

    def reset(self, reason: str = "operator reset") -> None:
        if self.replay_id is None:
            raise ReplayError("no replay to reset")
        status = self.store.replay(self.replay_id)["status"]
        if status == "reset":
            raise ReplayError("replay already reset")
        self.state.calibration.invalidate(reason)
        self.store.begin()
        self.store.add_event(
            self.replay_id, self.cursor, "replay_reset", {"reason": reason, "from_status": status}
        )
        self.store.close_replay(self.replay_id, "reset")
        self.store.commit()

    # --- stepping ---------------------------------------------------------------------------------
    @property
    def cursor(self) -> int:
        return int(self.store.replay(self.replay_id)["cursor"])

    def step(self, n: int = 1) -> list[StepRecord]:
        if self.replay_id is None:
            raise ReplayError("start the replay first")
        out = []
        for _ in range(n):
            r = self.store.replay(self.replay_id)
            if r["status"] != "running":
                raise ReplayError(f"replay is {r['status']}")
            k = int(r["cursor"])
            rec = self._execute(k)
            self.store.begin()
            try:
                self._persist(rec)
                self.store.advance(self.replay_id, k)
                if k == self.n_steps - 1:
                    self.store.add_event(self.replay_id, k, "replay_finished", self._summary())
                    self.store.close_replay(self.replay_id, "finished")
                self.store.commit()
            except Exception:
                self.store.rollback()
                raise
            out.append(rec)
            if k == self.n_steps - 1:
                break
        return out

    def run_to_end(self) -> int:
        n = 0
        while self.store.replay(self.replay_id)["status"] == "running":
            n += len(self.step(256))
        return n

    def status(self) -> dict:
        r = self.store.replay(self.replay_id) if self.replay_id is not None else None
        cal = self.state.calibration if r is not None else None
        nxt = self.order.iloc[r["cursor"]] if r is not None and r["cursor"] < len(self.order) else None
        return {
            "scenario_id": self.scenario["scenario_id"],
            "replay_id": self.replay_id,
            "status": r["status"] if r is not None else "not_started",
            "cursor": r["cursor"] if r is not None else 0,
            "n_steps": self.n_steps if r is not None else None,
            "next_run": None
            if nxt is None
            else {
                "machine": int(nxt.machine),
                "tool": int(nxt.tool),
                "run": int(nxt.run),
            },
            "familiarity": self.state.familiarity if r is not None else None,
            "calibration": None
            if cal is None
            else {
                "status": cal.status,
                "tool": cal.tool,
                "done": len(cal.measurements),
                "required": cal.required,
                "offset_um": cal.offset_um,
            },
            "config": self.config if r is not None else None,
        }

    # --- internals --------------------------------------------------------------------------------
    def _prepare(self, config: dict) -> None:
        self.config = config
        self.order = replay_order(self.index, self.scenario, config["calibration_tool"])
        self.tool_order = [int(t) for t in pd.unique(self.order.tool)]
        self.n_steps = len(self.order) + 1  # one step per run, and a last step closing the final layer
        self.state = MachineState(
            machine=self.scenario["held_out_machines"][0], protocol=self.scenario["protocol"]
        )
        self.policy = self.bundle["policy"]
        self.open: _Open | None = None
        if config["feature_source"] == "precomputed" and self._features is None:
            cols = list(dict.fromkeys(self.engine.model_cols + self.engine.fam_cols))
            f = pd.read_parquet(
                self.root / "data" / "processed" / "features.parquet", columns=["filename", *cols]
            )
            self._features = f.set_index("filename")  # feature columns only: no label is loaded here
        if self._labels is None:
            self._labels = ReferenceLabels(self.root, self.scenario["held_out_tools"])

    def _features_of(self, filename: str) -> dict:
        if self.config["feature_source"] == "raw":
            return self.engine.features_from_raw(filename)
        row = self._features.loc[filename]
        return {c: float(row[c]) for c in dict.fromkeys(self.engine.model_cols + self.engine.fam_cols)}

    def _execute(self, k: int) -> StepRecord:
        rec = StepRecord(step=k)
        run = self.order.iloc[k] if k < len(self.order) else None
        if self.open is not None and (
            run is None or run.tool != self.open.tool or run.layer != self.open.layer
        ):
            self._close_layer(rec, tool_ends=run is None or run.tool != self.open.tool)
        if run is None:
            return rec
        if self.open is None:
            if k == 0 or self.order.iloc[k - 1].tool != run.tool:
                rec.events.append(("tool_started", {"tool": int(run.tool)}))
            self.open = _Open(tool=int(run.tool), layer=int(run.layer))
        feats = self._features_of(run.filename)
        est = float(self.engine.run_estimate(pd.DataFrame([feats]))[0])
        o = self.open
        o.filenames.append(run.filename)
        o.rows.append(feats)
        o.run_estimates.append(est)
        o.c.append(float(run[TIME_COL]))
        rec.runs.append(
            {
                "filename": run.filename,
                "machine": int(run.machine),
                "tool": int(run.tool),
                "run": int(run.run),
                "layer": int(run.layer),
                "c": float(run[TIME_COL]),
                "run_estimate_um": est,
                "provisional_layer_estimate_um": float(np.mean(o.run_estimates)),
                "layer_runs_so_far": len(o.run_estimates),
                "interval_status": "awaiting_completed_layer",
                "familiarity": self.state.familiarity,
            }
        )
        return rec

    def _close_layer(self, rec: StepRecord, tool_ends: bool) -> None:
        o, st, cfg = self.open, self.state, self.config
        rows = pd.DataFrame(o.rows)
        est = self.engine.layer_estimate(o.tool, o.layer, rows, float(np.mean(o.c)))
        if st.familiarity == "pending":
            fam = self.engine.familiarity(rows, cfg["threshold_mode"])
            required = int(self.policy["calibration_layers"])
            st.set_familiarity(fam, cfg["calibration_tool"], list(range(required)), required)
            rec.events.append(("familiarity_decided", {**fam, "tool": o.tool, "layer": o.layer}))
            if st.familiarity == "unfamiliar":
                rec.events.append(
                    ("calibration_started", {"tool": st.calibration.tool, "required": required})
                )
        source = INTERVAL_SOURCE[self.scenario["protocol"]][st.familiarity]
        iv = self.engine.interval(est, cfg["method"], cfg["alpha"], source)
        d: Decision = decide(o.tool, o.layer, est.pred, iv, st, self.policy, cfg["margin_um"])
        label = self._labels.layer_wear(o.tool, o.layer)  # evaluation path: after the decision
        if d.action == "calibration_inspection":
            st.calibration.add(Measurement(o.tool, o.layer, label, "simulated_from_dataset", est.pred, est.c))
            rec.inspections.append(
                {
                    "tool": o.tool,
                    "layer": o.layer,
                    "kind": "calibration",
                    "status": "done",
                    "vb_um": label,
                    "source": "simulated_from_dataset",
                }
            )
            rec.events.append(
                (
                    "calibration_measurement",
                    {"tool": o.tool, "layer": o.layer, "n": len(st.calibration.measurements)},
                )
            )
            if st.calibration.status == "calibrated":
                rec.events.append(("calibration_completed", st.calibration.evidence()))
        elif d.action == "inspect_now":
            rec.inspections.append(
                {
                    "tool": o.tool,
                    "layer": o.layer,
                    "kind": "requested",
                    "status": "open",
                    "vb_um": None,
                    "source": None,
                }
            )
        rec.layers.append(
            {
                "tool": o.tool,
                "layer": o.layer,
                "n_runs": est.n_runs,
                "c": est.c,
                "estimate_um": est.pred,
                "sigma_um": est.sigma,
                "interval_json": iv,
                "decision_json": {
                    "action": d.action,
                    "status": d.status,
                    "reasons": d.reasons,
                    "rule_fired": d.rule_fired,
                    "threshold_um": d.threshold_um,
                    "estimate_um": d.estimate_um,
                    "interval": d.interval,
                    "correction": d.correction,
                },
                "action": d.action,
                "decision_value_um": float(d.decision_value_um),
                "familiarity": st.familiarity,
                "calibration_status": st.calibration.status,
            }
        )
        rec.references.append({"tool": o.tool, "layer": o.layer, "wear_um": label})
        rec.events.append(("layer_completed", {"tool": o.tool, "layer": o.layer, "action": d.action}))
        if tool_ends:
            if st.calibration.status == "collecting_measurements" and o.tool == st.calibration.tool:
                st.calibration.mark_insufficient(
                    f"calibration tool ended after {len(st.calibration.measurements)} layers"
                )
                rec.events.append(("calibration_insufficient", {"tool": o.tool}))
            rec.events.append(("tool_finished", {"tool": o.tool, "layers": o.layer + 1}))
        self.open = None

    def _persist(self, rec: StepRecord) -> None:
        rid, k, s = self.replay_id, rec.step, self.store
        for r in rec.runs:
            s.add_run(rid, k, r)
        for r in rec.layers:
            s.add_layer(rid, k, r)
        for r in rec.inspections:
            s.add_inspection(rid, k, **r)
        for r in rec.references:
            s.add_reference(rid, k, r["tool"], r["layer"], r["wear_um"], LABEL_KIND)
        for t, p in rec.events:
            s.add_event(rid, k, t, p)

    def _verify(self, rec: StepRecord, stored: dict) -> None:
        """Every stored field of a step must equal what the deterministic replay produces."""
        k = rec.step
        expected = {
            "run_predictions": [{"step": k, **r} for r in rec.runs],
            "layer_results": [
                {
                    "step": k,
                    **x,
                    "interval_json": _json(x["interval_json"]),
                    "decision_json": _json(x["decision_json"]),
                }
                for x in rec.layers
            ],
            "inspections": [{"step": k, **x} for x in rec.inspections],
            "reference_labels": [{"step": k, **x, "label_kind": LABEL_KIND} for x in rec.references],
        }
        for table, exp in expected.items():
            drop = ("replay_id", "inspection_id")
            got = [{c: v for c, v in r.items() if c not in drop} for r in stored[table] if r["step"] == k]
            if table == "inspections":  # an operator may have recorded a reading since
                blank = {"status": "open", "vb_um": None, "source": None}
                got = [{**g, **blank} if g["source"] == "operator_entered" else g for g in got]
            if len(got) != len(exp):
                raise ReplayError(f"step {k}: stored {table} rows differ from the replay")
            for a, b in zip(got, exp, strict=True):
                for c, v in b.items():
                    w = a.get(c)
                    same = abs(w - v) <= TOL if isinstance(v, float) and isinstance(w, float) else w == v
                    if not same:
                        raise ReplayError(f"step {k}: stored {table}.{c} differs from the replay")

    def _summary(self) -> dict:
        rows = self.store.rows("layer_results", self.replay_id)
        return {
            "layers": len(rows),
            "actions": pd.Series([r["action"] for r in rows]).value_counts().to_dict(),
            "familiarity": self.state.familiarity,
            "calibration": self.state.calibration.status,
        }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Replay one scenario to the end and print a summary.")
    ap.add_argument("scenario")
    ap.add_argument("--store", default=":memory:")
    ap.add_argument("--calibration-tool", type=int)
    ap.add_argument("--feature-source", default="precomputed", choices=["precomputed", "raw"])
    args = ap.parse_args(argv)
    ctl = ReplayController(args.scenario, EvidenceStore(args.store))
    ctl.start({"calibration_tool": args.calibration_tool, "feature_source": args.feature_source})
    ctl.run_to_end()
    print(ctl.status())
    print(ctl._summary())


if __name__ == "__main__":
    main()
