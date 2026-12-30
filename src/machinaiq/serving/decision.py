"""Decision engine: machine familiarity, E8 calibration state and the E10 inspection rule.

This module holds state and rules only. It never reads data, labels or models: estimates and
intervals come from :mod:`machinaiq.serving.engine`, inspection measurements are supplied by the
caller with their source.

Rules (all from E10's policy, ``params.yaml: e10.policy``):
- An inspection is due when the decision value, max(interval upper bound, estimate), reaches the
  threshold (100 um minus the margin). Only completed layers get a decision.
- Familiarity is decided once per machine, from the first layer of the first tool cut.
- On an unfamiliar machine, the calibration tool is inspected at its first ``calibration_layers``
  layers; E8's offset (``machinaiq.models.recalibration.Recalibrator("offset")``) is then fitted on
  those layers and applied to the eligible layers. The interval keeps its width (shifted only).
- Eligible layers follow the E10 policy simulation: every layer of the machine's other tools, and
  the calibration tool's layers after its measured ones. E8 itself evaluated the other tools only;
  the calibration tool's later layers are marked ``e10_policy_extension``.

An unfamiliar-machine warning is evidence of unfamiliar input, not of a wrong estimate, and a
threshold crossing of the upper bound is not a probability of failure. Reasons are reported as
separate codes so that each can be traced and counted.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from machinaiq.models.recalibration import Recalibrator

ACTIONS = ("continue_monitoring", "inspect_now", "calibration_inspection")

REASONS = {
    "LAYER_INCOMPLETE": "The layer is still being cut: no calibrated interval and no decision yet.",
    "FAMILIARITY_PENDING": "Machine familiarity is decided once the first layer of the first tool is cut.",
    "UNFAMILIAR_MACHINE": (
        "Controller signals differ from every training machine (E6): unfamiliar input, not a measured error."
    ),
    "CALIBRATION_INCOMPLETE": (
        "Unfamiliar machine without the required calibration inspections: the estimate is not corrected."
    ),
    "CALIBRATION_INSPECTION_DUE": "Scheduled calibration inspection of the calibration tool.",
    "OFFSET_APPLIED": "Estimate and interval shifted by the machine offset from calibration (E8).",
    "UPPER_BOUND_AT_THRESHOLD": "The interval upper bound reaches the inspection threshold.",
    "LOWER_BOUND_AT_THRESHOLD": "The whole interval is at or above the inspection threshold.",
    "POINT_ESTIMATE_AT_THRESHOLD": "The estimate itself reaches the inspection threshold.",
    "BELOW_THRESHOLD": "Estimate and upper bound are below the inspection threshold.",
}

SOURCES = ("simulated_from_dataset", "operator_entered")
CAL_STATES = (
    "not_required",
    "uncalibrated",
    "collecting_measurements",
    "calibrated",
    "insufficient_measurements",
    "invalidated",
)


class StateError(ValueError):
    """An operation that the current state does not allow."""


@dataclass
class Measurement:
    tool: int
    layer: int
    vb_um: float
    source: str  # simulated_from_dataset (replay: the dataset's interpolated label) or operator_entered
    layer_pred_um: float  # the uncorrected layer estimate it is compared with
    c: float

    def __post_init__(self):
        if self.source not in SOURCES:
            raise StateError(f"unknown measurement source {self.source!r}; choose from {SOURCES}")
        if not np.isfinite(self.vb_um) or self.vb_um < 0:
            raise StateError(f"invalid VB value {self.vb_um!r}")


@dataclass
class Calibration:
    """E8 calibration state of one machine."""

    status: str = "not_required"
    tool: int | None = None
    required: int = 8
    expected_layers: list[int] = field(default_factory=list)  # the calibration tool's first layers
    measurements: list[Measurement] = field(default_factory=list)
    offset_um: float | None = None
    note: str = ""

    def start(self, tool: int, tool_layers: list[int], required: int) -> None:
        if self.status not in ("not_required", "uncalibrated"):
            raise StateError(f"calibration already {self.status}")
        self.status, self.tool, self.required = "collecting_measurements", int(tool), int(required)
        self.expected_layers = sorted(int(x) for x in tool_layers)[:required]
        self.measurements, self.offset_um, self.note = [], None, ""

    def due(self, tool: int, layer: int) -> bool:
        return (
            self.status == "collecting_measurements"
            and tool == self.tool
            and layer in self.expected_layers
            and layer not in {m.layer for m in self.measurements}
        )

    def add(self, m: Measurement) -> None:
        """Record a calibration measurement: only the next expected layer of the calibration tool."""
        if self.status != "collecting_measurements":
            raise StateError(f"not collecting measurements (status {self.status})")
        if m.tool != self.tool:
            raise StateError(f"measurement on tool {m.tool}, calibration tool is {self.tool}")
        nxt = self.expected_layers[len(self.measurements)]
        if m.layer != nxt:
            raise StateError(f"expected a measurement of layer {nxt}, got layer {m.layer}")
        self.measurements.append(m)
        if len(self.measurements) == self.required:
            ms = self.measurements
            rc = Recalibrator("offset").fit(
                [x.layer_pred_um for x in ms], [x.vb_um for x in ms], [x.c for x in ms]
            )
            self.offset_um, self.status = float(rc.a_), "calibrated"
            self._rc = rc

    def mark_insufficient(self, reason: str) -> None:
        if self.status == "collecting_measurements":
            self.status, self.note = "insufficient_measurements", reason

    def invalidate(self, reason: str) -> None:
        self.status, self.offset_um, self.note = "invalidated", None, reason

    @property
    def sources(self) -> list[str]:
        return sorted({m.source for m in self.measurements})

    def eligible(self, tool: int, layer: int) -> str | None:
        """Why a layer gets the offset (``e8_target_tool`` / ``e10_policy_extension``), or None."""
        if self.status != "calibrated":
            return None
        if tool != self.tool:
            return "e8_target_tool"
        return "e10_policy_extension" if layer > max(self.expected_layers) else None

    def correct(self, values: np.ndarray) -> np.ndarray:
        return self._rc.transform(np.asarray(values, float), np.zeros(len(np.atleast_1d(values))))

    def evidence(self) -> dict:
        d = {k: v for k, v in asdict(self).items() if k != "measurements"}
        d["measurements"] = [asdict(m) for m in self.measurements]
        d["sources"] = self.sources
        d["validity"] = (
            "replay: simulated from the dataset's interpolated labels (not microscope readings)"
            if self.sources == ["simulated_from_dataset"]
            else "includes operator-entered measurements: not equivalent to the E8 replay evaluation"
            if self.measurements
            else ""
        )
        return d


@dataclass
class MachineState:
    machine: int
    protocol: str
    familiarity: str = "pending"  # pending / familiar / unfamiliar
    familiarity_evidence: dict = field(default_factory=dict)
    calibration: Calibration = field(default_factory=Calibration)

    def set_familiarity(
        self, evidence: dict, calibration_tool: int, tool_layers: list[int], required: int
    ) -> None:
        """One-time machine-level transition; starts calibration on an unfamiliar machine."""
        if self.familiarity != "pending":
            raise StateError(f"familiarity already decided ({self.familiarity})")
        self.familiarity, self.familiarity_evidence = evidence["state"], evidence
        if self.familiarity == "unfamiliar":
            self.calibration.status = "uncalibrated"
            self.calibration.start(calibration_tool, tool_layers, required)


@dataclass
class Decision:
    action: str | None
    status: str  # decided / awaiting_completed_layer
    reasons: list[dict]
    rule_fired: bool  # the E10 threshold rule, independently of calibration inspections
    threshold_um: float
    decision_value_um: float | None
    estimate_um: float | None
    interval: dict | None
    correction: dict | None


def _reason(code: str, **evidence) -> dict:
    return {"code": code, "text": REASONS[code], **({"evidence": evidence} if evidence else {})}


def pending_decision(threshold_um: float, familiarity: str) -> Decision:
    reasons = [_reason("LAYER_INCOMPLETE")]
    if familiarity == "pending":
        reasons.append(_reason("FAMILIARITY_PENDING"))
    return Decision(None, "awaiting_completed_layer", reasons, False, threshold_um, None, None, None, None)


def decide(
    tool: int,
    layer: int,
    estimate_um: float,
    iv: dict,
    state: MachineState,
    policy: dict,
    margin_um: float = 0.0,
) -> Decision:
    """Decision for a completed layer, given its uncorrected estimate and E10 interval."""
    if state.familiarity == "pending":
        raise StateError("familiarity must be decided before the first completed-layer decision")
    thr = float(policy["threshold_um"]) - float(margin_um)
    cal = state.calibration
    reasons = []
    if state.familiarity == "unfamiliar":
        reasons.append(
            _reason(
                "UNFAMILIAR_MACHINE",
                **{k: state.familiarity_evidence[k] for k in ("runs_above", "runs", "threshold_mode")},
            )
        )
    est, lo, up = estimate_um, iv["lower_um"], iv["upper_um"]
    correction = None
    why = cal.eligible(tool, layer)
    if why:
        est, lo, up = (float(v) for v in cal.correct(np.array([est, lo, up])))
        correction = {
            "offset_um": cal.offset_um,
            "eligibility": why,
            "method": "E8 offset",
            "sources": cal.sources,
        }
        reasons.append(_reason("OFFSET_APPLIED", offset_um=round(cal.offset_um, 3), eligibility=why))
    elif state.familiarity == "unfamiliar" and cal.status != "calibrated":
        reasons.append(
            _reason(
                "CALIBRATION_INCOMPLETE", status=cal.status, done=len(cal.measurements), required=cal.required
            )
        )
    due = cal.due(tool, layer)
    if due:
        reasons.append(
            _reason("CALIBRATION_INSPECTION_DUE", inspection=len(cal.measurements) + 1, of=cal.required)
        )
    value = max(up, est)
    fired = value >= thr
    if up >= thr:
        reasons.append(_reason("UPPER_BOUND_AT_THRESHOLD", upper_um=round(up, 3), threshold_um=thr))
    if lo >= thr:
        reasons.append(_reason("LOWER_BOUND_AT_THRESHOLD", lower_um=round(lo, 3), threshold_um=thr))
    if est >= thr:
        reasons.append(_reason("POINT_ESTIMATE_AT_THRESHOLD", estimate_um=round(est, 3), threshold_um=thr))
    if not fired:
        reasons.append(_reason("BELOW_THRESHOLD", upper_um=round(up, 3), threshold_um=thr))
    action = "calibration_inspection" if due else "inspect_now" if fired else "continue_monitoring"
    shown = {**iv, "lower_um": lo, "upper_um": up, "corrected": correction is not None}
    return Decision(action, "decided", reasons, fired, thr, value, est, shown, correction)
