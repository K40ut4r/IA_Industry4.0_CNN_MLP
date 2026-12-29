"""Data-validation rules for the run index, derived from the E0 audit.

Column checks are Pandera schemas. Cross-row design rules (tools nested in machines, wear never
decreasing within a tool, ...) are explicit functions so a failure names the broken assumption.
"""

from __future__ import annotations

import pandas as pd
import pandera.pandas as pa

from machinaiq.config import data_config

FILELIST_SCHEMA = pa.DataFrameSchema(
    {
        "filename": pa.Column(str, pa.Check.str_matches(r"^M\d+T\d+R\d+C\d+VB\d+\.h5$"), unique=True),
        "machine": pa.Column(int, pa.Check.isin([1, 2, 3])),
        "tool": pa.Column(int, pa.Check.in_range(1, 9)),
        "run": pa.Column(int, pa.Check.ge(1)),
        "cumulated_tool_contact_time": pa.Column(int, pa.Check.ge(0)),
        "wear": pa.Column(int, pa.Check.in_range(0, 200)),
    },
    strict=True,
    coerce=True,
)


class DesignViolation(AssertionError):
    """A structural assumption about the dataset does not hold."""


def check_design(index: pd.DataFrame) -> None:
    """Raise DesignViolation if the run index breaks an assumption the evaluation relies on."""
    cfg = data_config()["design"]

    machines_per_tool = index.groupby("tool")["machine"].nunique()
    if (machines_per_tool > 1).any():
        raise DesignViolation(
            f"tools on several machines: {machines_per_tool[machines_per_tool > 1].index.tolist()}"
        )

    expected = {int(m): sorted(v["tools"]) for m, v in cfg["machines"].items()}
    observed = {int(m): sorted(g.unique().tolist()) for m, g in index.groupby("machine")["tool"]}
    if observed != {m: t for m, t in expected.items() if m in observed}:
        raise DesignViolation(f"tool/machine assignment {observed} differs from configs/data.yaml {expected}")

    ordered = index.sort_values(["tool", "run"])
    by_tool = ordered.groupby("tool")
    if (by_tool["run"].diff().dropna() != 1).any():
        raise DesignViolation("run numbers are not contiguous within a tool")
    if (by_tool["cumulated_tool_contact_time"].diff().dropna() <= 0).any():
        raise DesignViolation("contact time does not strictly increase within a tool")
    if (by_tool["wear"].diff().dropna() < 0).any():
        raise DesignViolation("wear decreases within a tool")


def check_labels_consistent(index: pd.DataFrame) -> None:
    """File-name labels, HDF5 labels and filelist.csv must agree."""
    for col in ["machine", "tool", "run", "cumulated_tool_contact_time", "wear"]:
        bad = index[index[f"h5_{col}"] != index[col]]
        if len(bad):
            raise DesignViolation(
                f"{len(bad)} files where HDF5 label {col!r} differs, e.g. {bad.filename.iloc[0]}"
            )
