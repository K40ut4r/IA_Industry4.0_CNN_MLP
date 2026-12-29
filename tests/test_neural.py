from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from machinaiq.features.windows import evenly_spaced_windows  # noqa: E402
from machinaiq.models.nn import (  # noqa: E402
    MLP,
    TrainConfig,
    WindowCNN,
    fit,
    inner_validation_tool,
    predict,
    set_seed,
)
from machinaiq.pipelines.e2e3_neural import _split_inner, _window_tensors, run_neural  # noqa: E402

from .test_evaluation import _design  # noqa: E402


def test_evenly_spaced_windows_cover_signal_and_pad_short_input():
    x = np.arange(20, dtype=float)[None, :]
    w = evenly_spaced_windows(x, k=3, length=5)
    assert w.shape == (3, 1, 5)
    assert w[0, 0, 0] == 0 and w[-1, 0, -1] == 19
    short = evenly_spaced_windows(np.arange(3, dtype=float)[None, :], k=2, length=5)
    assert short.shape == (2, 1, 5) and short[0, 0, -1] == 2


def test_window_samples_stay_with_their_run():
    runs = np.array([4, 9])
    windows = {
        "force": np.arange(10)[:, None, None, None] * np.ones((10, 8, 2, 6)),
        "ctrl": np.arange(10)[:, None, None, None] * np.ones((10, 3, 2, 4)),
    }
    w, run_of = _window_tensors(windows, runs, k_force=8, k_ctrl=3)
    assert w["force"].shape == (16, 2, 6) and w["ctrl"].shape == (16, 2, 4)
    assert run_of.tolist() == [4] * 8 + [9] * 8
    # every sample's force and ctrl window come from the run it is labelled with
    assert (w["force"][:, 0, 0] == run_of).all() and (w["ctrl"][:, 0, 0] == run_of).all()


def test_inner_validation_tool_is_a_training_tool_and_rotates():
    tools = np.array([1, 2, 3, 5, 6])
    picks = {inner_validation_tool(tools, i) for i in range(5)}
    assert picks == set(tools.tolist())
    df = _design()
    train = np.flatnonzero(df.machine != 2)
    inner, val = _split_inner(df, train, 0)
    assert set(df.tool.iloc[val]).isdisjoint(df.tool.iloc[inner])
    assert len(set(df.tool.iloc[val])) == 1 and set(df.machine.iloc[val]) <= {1, 3}


def test_models_output_one_value_per_sample():
    assert MLP(5)(torch.zeros(7, 5)).shape == (7,)
    m = WindowCNN(("force", "ctrl"))
    assert m(force=torch.zeros(4, 2, 1000), ctrl=torch.zeros(4, 2, 512)).shape == (4,)


def test_fit_learns_a_simple_relation_and_restores_best_weights():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(400, 3, generator=g)
    y = 50 + 20 * x[:, 0]
    set_seed(0)
    model, info = fit(
        MLP(3, (16,)),
        {"x": x[:300]},
        y[:300],
        {"x": x[300:]},
        y[300:],
        TrainConfig(max_epochs=80, patience=10, batch_size=64),
        dev=torch.device("cpu"),
    )
    mae = np.abs(predict(model, {"x": x[300:]}) - y[300:].numpy()).mean()
    assert mae < 5 and info["best_val_mae"] == pytest.approx(mae, rel=1e-4)


def test_run_neural_mlp_end_to_end():
    rng = np.random.default_rng(0)
    df = _design(runs_per_tool=6)
    df["filename"] = [f"r{i}" for i in range(len(df))]
    df["cumulated_tool_contact_time"] = df.run * 4
    df["wear"] = (df.run * 5).astype(float)
    for c in ("force_xy__mean", "ctrl_torque_spindle__mean"):
        df[c] = df.wear + rng.normal(0, 1, len(df))
    cfg = {
        "protocols": ["leave_one_machine_out"],
        "input_sets": ["force", "both"],
        "hidden": [8],
        "dropout": 0.0,
        "lr": 0.01,
        "batch_size": 16,
        "max_epochs": 5,
        "patience": 2,
        "seeds": 1,
    }
    fm, preds = run_neural(df, cfg, "mlp")
    assert len(fm) == 3 * 2 and preds.pred.notna().all()
    assert isinstance(fm, pd.DataFrame) and (fm.val_tool > 0).all()


def test_seeded_cpu_training_is_reproducible():
    g = torch.Generator().manual_seed(1)
    x = torch.randn(200, 3, generator=g)
    y = 50 + 20 * x[:, 0]
    out = []
    for _ in range(2):
        set_seed(3)
        model, _ = fit(
            MLP(3, (8,)),
            {"x": x[:150]},
            y[:150],
            {"x": x[150:]},
            y[150:],
            TrainConfig(max_epochs=5, patience=5, batch_size=32, seed=3),
            dev=torch.device("cpu"),
        )
        out.append(predict(model, {"x": x[150:]}))
    np.testing.assert_array_equal(out[0], out[1])
