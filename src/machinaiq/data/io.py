"""Read one run file (HDF5) of the Hannover milling dataset."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np

FILENAME_RE = re.compile(r"^M(?P<machine>\d+)T(?P<tool>\d+)R(?P<run>\d+)C(?P<C>\d+)VB(?P<VB>\d+)\.h5$")

LABEL_KEYS = ("machine", "tool", "run", "cumulated_tool_contact_time", "wear")


@dataclass(frozen=True)
class FilenameLabels:
    machine: int
    tool: int
    run: int
    cumulated_tool_contact_time: int  # seconds
    wear: int  # micrometres


def parse_filename(name: str) -> FilenameLabels:
    """Parse labels encoded in a file name such as ``M2T6R30C170VB45.h5``.

    Used only for integrity checks: labels from file names never become model features.
    """
    m = FILENAME_RE.match(Path(name).name)
    if m is None:
        raise ValueError(f"not a dataset run file name: {name!r}")
    return FilenameLabels(int(m["machine"]), int(m["tool"]), int(m["run"]), int(m["C"]), int(m["VB"]))


@dataclass
class Run:
    """One shoulder-milling run: labels plus controller (500 Hz) and dynamometer (25 kHz) signals."""

    filename: str
    labels: dict[str, float]
    machine: dict[str, np.ndarray] = field(default_factory=dict)
    sensor: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def t_machine(self) -> np.ndarray:
        return self.machine["time_machine"]

    @property
    def t_sensor(self) -> np.ndarray:
        return self.sensor["time_sensor"]


def read_run(path: str | Path) -> Run:
    """Load a run file. Signals are returned as 1-D float32 arrays."""
    path = Path(path)
    with h5py.File(path, "r") as f:
        labels = {k: float(np.asarray(f["labels"][k]).ravel()[0]) for k in LABEL_KEYS}
        machine = {k: np.asarray(v, dtype=np.float32).ravel() for k, v in f["signals_machine"].items()}
        sensor = {k: np.asarray(v, dtype=np.float32).ravel() for k, v in f["signals_sensor"].items()}
    return Run(filename=path.name, labels=labels, machine=machine, sensor=sensor)
