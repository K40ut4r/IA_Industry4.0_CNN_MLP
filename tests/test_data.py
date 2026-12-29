from __future__ import annotations

import json

import pandas as pd
import pytest

from machinaiq.data.audit import build_index, main, summarize_index
from machinaiq.data.io import parse_filename, read_run
from machinaiq.data.layers import assign_layers
from machinaiq.data.schemas import FILELIST_SCHEMA, DesignViolation, check_design

from .conftest import LAYERS, RUNS_PER_LAYER, TOOLS


def test_parse_filename_matches_article_example():
    lab = parse_filename("M2T6R30C170VB45.h5")
    assert (lab.machine, lab.tool, lab.run, lab.cumulated_tool_contact_time, lab.wear) == (2, 6, 30, 170, 45)


@pytest.mark.parametrize("bad", ["M2T6R30C170.h5", "x.h5", "M2T6R30C170VB45.csv"])
def test_parse_filename_rejects_other_names(bad):
    with pytest.raises(ValueError):
        parse_filename(bad)


def test_read_run_flattens_signals(fake_raw):
    run = read_run(next(fake_raw.glob("*.h5")))
    assert run.t_machine.ndim == 1 and run.t_sensor.ndim == 1
    assert set(run.labels) == {"machine", "tool", "run", "cumulated_tool_contact_time", "wear"}
    assert "force_sensor_x" in run.sensor and "torque_spindle" in run.machine


def test_build_index_counts_and_layers(fake_raw):
    index = build_index(fake_raw)
    assert len(index) == len(TOOLS) * LAYERS * RUNS_PER_LAYER
    assert index.groupby("tool")["layer"].nunique().eq(LAYERS).all()
    assert index.groupby(["tool", "layer"]).size().eq(RUNS_PER_LAYER).all()
    assert set(index["tool_batch"]) == {"A"}
    summary = summarize_index(index)
    assert summary["files_with_nan"] == 0 and summary["n_layers"] == len(TOOLS) * LAYERS


def test_audit_cli_writes_outputs(fake_raw, tmp_path):
    main(["--raw-dir", str(fake_raw), "--out-dir", str(tmp_path)])
    assert (tmp_path / "data" / "interim" / "run_index.parquet").exists()
    summary = json.loads((tmp_path / "reports" / "audit_summary.json").read_text(encoding="utf-8"))
    assert summary["n_runs"] == len(TOOLS) * LAYERS * RUNS_PER_LAYER


def test_missing_listed_file_is_an_error(fake_raw):
    next(fake_raw.glob("*.h5")).unlink()
    with pytest.raises(FileNotFoundError):
        build_index(fake_raw)


def test_filelist_schema_rejects_unknown_machine(fake_raw):
    fl = pd.read_csv(fake_raw / "filelist.csv")
    fl.loc[0, "machine"] = 7
    with pytest.raises(Exception, match="isin"):
        FILELIST_SCHEMA.validate(fl)


def _index(fake_raw):
    return FILELIST_SCHEMA.validate(pd.read_csv(fake_raw / "filelist.csv"))


def test_design_accepts_fixture(fake_raw):
    check_design(_index(fake_raw))


def test_design_rejects_decreasing_wear(fake_raw):
    idx = _index(fake_raw)
    idx.loc[idx.index[2], "wear"] = 0
    with pytest.raises(DesignViolation, match="wear decreases"):
        check_design(idx)


def test_design_rejects_tool_on_two_machines(fake_raw):
    idx = _index(fake_raw)
    idx.loc[idx.index[0], "machine"] = 2
    with pytest.raises(DesignViolation, match="several machines"):
        check_design(idx)


def test_design_rejects_run_gaps(fake_raw):
    idx = _index(fake_raw).drop(index=1)
    with pytest.raises(DesignViolation, match="contiguous"):
        check_design(idx)


def test_assign_layers_restarts_per_tool():
    df = pd.DataFrame(
        {
            "tool": [1, 1, 1, 1, 2, 2],
            "run": [1, 2, 3, 4, 1, 2],
            "tool_position_x__mean": [11, 91, 11, 91, 11, 91],
        }
    )
    assert assign_layers(df).tolist() == [0, 0, 1, 1, 0, 0]


@pytest.mark.realdata
def test_real_dataset_matches_audit(real_raw):
    """Re-checks the E0 numbers on the real data (local only; about 1 minute)."""
    index = build_index(real_raw, workers=6)
    s = summarize_index(index)
    assert (s["n_runs"], s["n_tools"], s["n_machines"], s["n_layers"]) == (6418, 9, 3, 222)
    assert s["files_with_nan"] == 0 and s["non_increasing_time_samples"] == 0
