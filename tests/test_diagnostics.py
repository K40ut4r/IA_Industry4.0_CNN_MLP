import numpy as np
import pandas as pd
import pytest

from machinaiq.analysis.diagnostics import (
    alias_frequency,
    band_share,
    error_by_wear,
    matched_shift,
    tool_life,
    variance_shares,
    wear_sensitivity,
)

EDGES = [0, 50, 100, 200]


def _layers(seed=0, shift_m3=0.0, shift_t2=0.0):
    """3 machines x 3 tools x 20 layers. Feature a rises with wear; machine 3 is offset by shift_m3,
    tool 2 (machine 1) by shift_t2. Feature b is noise."""
    rng = np.random.default_rng(seed)
    rows = []
    for m in (1, 2, 3):
        for k in range(3):
            t = 3 * (m - 1) + k + 1
            for la in range(20):
                w = 20 + 6 * la
                a = 0.1 * w + rng.normal(0, 1) + (shift_m3 if m == 3 else 0) + (shift_t2 if t == 2 else 0)
                rows.append({"machine": m, "tool": t, "layer": la, "wear": w, "a": a, "b": rng.normal(0, 1)})
    return pd.DataFrame(rows)


def test_matched_shift_recovers_a_machine_offset_in_std_units():
    lay = _layers(shift_m3=5.0)
    s = matched_shift(lay, ["a", "b"], EDGES, "machine", "other_machines").set_index("machine")
    assert s.loc[3, "a"] > 1.0 and abs(s.loc[3, "b"]) < 0.5
    assert s.loc[1, "a"] < 0 and s.loc[2, "a"] < 0  # the others look low against a reference containing M3
    assert (s.n_layers_matched == 60).all()


def test_sibling_shift_finds_the_odd_tool_and_ignores_machine_offsets():
    lay = _layers(shift_m3=5.0, shift_t2=4.0)
    s = matched_shift(lay, ["a"], EDGES, "tool", "sibling_tools").set_index("tool")
    assert s.loc[2, "a"] > 1.0
    assert s.drop(index=[1, 2, 3])["a"].abs().max() < 1.0  # M3's offset is shared by its tools
    with pytest.raises(ValueError):
        matched_shift(lay, ["a"], EDGES, "tool", "nope")


def test_variance_shares_sum_to_one_and_see_the_machine():
    lay = _layers(shift_m3=10.0)
    v = variance_shares(lay, ["a", "b"], EDGES).set_index("feature")
    np.testing.assert_allclose(v[["machine_share", "tool_share", "within_tool_share"]].sum(axis=1), 1.0)
    assert v.loc["a", "machine_share"] > 0.5 > v.loc["b", "machine_share"]


def test_wear_sensitivity_slopes_and_sign_consistency():
    lay = _layers()
    s = wear_sensitivity(lay, ["a", "b"]).set_index("feature")
    assert s.loc["a", "same_sign_all_tools"] and s.loc["a", "rho_min"] > 0.8
    assert s.loc["a", "slope_ratio"] < 1.5
    assert not s.loc["b", "same_sign_all_tools"]


def test_tool_life_thresholds_and_rate():
    df = pd.DataFrame(
        {
            "machine": 1,
            "tool": 1,
            "tool_batch": "A",
            "layer": np.arange(11) // 2,
            "cumulated_tool_contact_time": np.arange(11) * 100.0,
            "wear": np.arange(11) * 12.0,
        }
    )
    t = tool_life(df, [50, 100]).iloc[0]
    assert t.t_vb50_s == 500 and t.t_vb100_s == 900 and t.tool_life_s == 1000
    assert t.final_vb == 120 and t.n_layers == 6
    assert t.rate_50_100_um_per_ks == pytest.approx(50 / 400 * 1000)


def test_error_by_wear_is_layer_level():
    p = pd.DataFrame(
        {
            "protocol": "p",
            "model": "m",
            "input_set": "x",
            "machine": 1,
            "tool": 1,
            "layer": [0, 0, 1, 1],
            "wear": [10.0, 10.0, 60.0, 60.0],
            "pred": [12.0, 14.0, 50.0, 50.0],
        }
    )
    e = error_by_wear(p, EDGES, "machine").set_index("bin")
    assert e.loc["[0, 50)", "bias"] == pytest.approx(3.0) and e.loc["[0, 50)", "n_layers"] == 1
    assert e.loc["[50, 100)", "mae"] == pytest.approx(10.0)


def test_alias_frequency_and_band_share():
    assert alias_frequency(531.0, 500) == pytest.approx(31.0)
    assert alias_frequency(132.75, 500) == pytest.approx(132.75)
    assert alias_frequency(265.5, 500) == pytest.approx(234.5)
    assert alias_frequency(1062.0, 500) == pytest.approx(62.0)
    f = np.arange(10.0)
    psd = np.array([[1, 1, 1, 1, 1, 1, 1, 1, 1, 1.0]])
    assert band_share(f, psd, 2, 4)[0] == pytest.approx(0.2)


def test_probe_aliasing_is_visible_on_a_synthetic_unfiltered_signal():
    """A 531 Hz tone sampled at 500 Hz without a filter shows up at 31 Hz."""
    from scipy.signal import welch

    t = np.arange(0, 4, 1 / 500)
    f, p = welch(np.sin(2 * np.pi * 531 * t), fs=500, nperseg=256)
    assert abs(f[np.argmax(p)] - 31.0) < 2


def test_wear_equivalent_converts_an_offset_with_the_reference_slope():
    from machinaiq.analysis.diagnostics import wear_equivalent

    lay = _layers(shift_t2=3.0)  # feature a = 0.1 * wear + noise; tool 2 offset by +3 = 30 µm worth
    w = wear_equivalent(lay, "a", EDGES, "tool", "sibling_tools")
    t2 = w[(w.unit == 2) & (w.bin == "all")].iloc[0]
    assert t2.ref_slope_per_um == pytest.approx(0.1, abs=0.01)
    assert t2.difference == pytest.approx(3.0, abs=1.0) and t2.um_equivalent == pytest.approx(30, abs=10)
    others = wear_equivalent(lay, "a", EDGES, "tool", "other_tools")
    assert others[(others.unit == 2) & (others.bin == "all")].um_equivalent.iloc[0] > 15
    assert set(w.bin) - {"all"} and (w[w.bin != "all"].n_layers > 0).all()
