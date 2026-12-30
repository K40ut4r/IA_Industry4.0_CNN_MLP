"""Evaluation contracts for the twelve replay scenarios (3 leave-one-machine-out, 9 leave-one-tool-out).

A scenario is one outer fold of the experiments. Its model, unfamiliarity detector and interval
calibration all come from that same fold, and it may only replay the fold's held-out runs: the data
the model never saw. Folds are produced by ``machinaiq.evaluation.splits.grouped_folds``, the
function every experiment used, so fold membership cannot drift from E1-E10.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import pandas as pd

from machinaiq.evaluation.splits import grouped_folds

LOTO, LOMO = "leave_one_tool_out", "leave_one_machine_out"
SHORT = {LOTO: "LOTO", LOMO: "LOMO"}

# Which E10 calibration source an interval uses, by protocol and machine familiarity (E10 policy).
INTERVAL_SOURCE = {
    LOTO: {"familiar": "nested_tools", "unfamiliar": "nested_tools"},
    LOMO: {"familiar": "naive_tools", "unfamiliar": "cross_machine"},
}
# E10 time reference per protocol (model, input set as stored in E1).
TIME_MODEL = {LOTO: ("time_per_machine", "time+machine"), LOMO: ("time_only", "time")}


@dataclass(frozen=True)
class Scenario:
    scenario_id: str  # e.g. LOMO-M3, LOTO-T7
    protocol: str
    fold: str  # fold name as in every report (M3, T7)
    fold_index: int  # position in grouped_folds (E6's inner-tool rotation depends on it)
    train_tools: list[int]
    held_out_tools: list[int]
    train_machines: list[int]
    held_out_machines: list[int]
    n_train_runs: int
    n_held_out_runs: int
    # Replay: held-out tools in ascending id, runs in ascending run number. The first tool cut is the
    # one whose first layer decides machine familiarity and, on an unfamiliar machine, the default
    # calibration tool (E8/E10 rotate it over all held-out tools: ``calibration_tool_options``).
    replay_tool_order: list[int] = field(default_factory=list)
    calibration_tool_options: list[int] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def scenarios(feats: pd.DataFrame) -> list[Scenario]:
    """All twelve scenarios, built from the same folds as the experiments."""
    out = []
    machine_of = feats.groupby("tool").machine.first()
    for protocol in (LOMO, LOTO):
        for i, fold in enumerate(grouped_folds(feats, protocol)):
            tr = sorted(int(t) for t in feats.tool.iloc[fold.train].unique())
            te = sorted(int(t) for t in feats.tool.iloc[fold.test].unique())
            out.append(
                Scenario(
                    scenario_id=f"{SHORT[protocol]}-{fold.name}",
                    protocol=protocol,
                    fold=fold.name,
                    fold_index=i,
                    train_tools=tr,
                    held_out_tools=te,
                    train_machines=sorted({int(machine_of[t]) for t in tr}),
                    held_out_machines=sorted({int(machine_of[t]) for t in te}),
                    n_train_runs=len(fold.train),
                    n_held_out_runs=len(fold.test),
                    replay_tool_order=te,
                    calibration_tool_options=te,
                )
            )
    return out


def check_scenario(s: Scenario) -> None:
    """A scenario must never train on what it replays."""
    if set(s.train_tools) & set(s.held_out_tools):
        raise AssertionError(f"{s.scenario_id}: tools on both sides")
    if s.protocol == LOMO and set(s.train_machines) & set(s.held_out_machines):
        raise AssertionError(f"{s.scenario_id}: held-out machine in training")
