# E0: Dataset audit (Hannover milling dataset, Mendeley V3)

Date: 2026-12-28. Sources:
- The data itself: all 6,418 `.h5` files plus `filelist.csv`, every file opened.
- The data article: Denkena, Klemme, Stiehl, *Data in Brief* 50 (2023) 109574, [doi:10.1016/j.dib.2023.109574](https://doi.org/10.1016/j.dib.2023.109574), CC BY 4.0.

This is a first-pass audit. It will be re-run as a reproducible pipeline stage under `src/machinaiq/data/`, with the same checks written as data-validation tests.

## 1. Integrity

| Check | Result |
|---|---|
| Archive | 9,746,069,628 bytes; 6,419 entries (6,418 `.h5` + `filelist.csv`); no unsafe paths; every CRC verified on extraction; 10.6 GB unpacked |
| File readability | 6,418 / 6,418 opened, 0 errors |
| Labels in file name vs. inside the file vs. `filelist.csv` | 0 mismatches (machine, tool, run, C, VB) |
| NaNs | none in any signal |
| Time vectors | strictly increasing; Δt = 2.0 ms for the controller (500 Hz), 40 µs for the sensor (25 kHz) |
| Run duration | about 4.41 s (M1), 4.51 s (M2), 4.41–4.48 s (M3). Lengths vary, so windows must be fixed-length |

## 2. Design: what the groups really are

| Machine | Model / control / feed drive | Tools | Tool batch | Runs | Layers | Tool life C (s) |
|---|---|---|---|---|---|---|
| M1 | DMG Mori Milltap 700, Sinumerik 840D sl, ball screw, 4 kW | T1, T2, T3 | A | 609 / 609 / 638 | 21 / 21 / 22 | about 3,420–3,650 |
| M2 | DMG Mori HSC 30 linear, Sinumerik 840D sl, direct drive, 15 kW | T4, T5, T6 | **B** | 928 each | 32 each | about 5,170–5,180 |
| M3 | DMG Mori HSC 55 linear, Heidenhain iTNC 530, direct drive, 55 kW | T7, T8, T9 | A | 609 / 560 / 609 | 21 / 20 / 21 | about 3,440–3,470 |

- Tools are **nested** in machines (no tool id appears on two machines). There are 3 tools per machine and 9 independent tools in total.
- **Machine is confounded with tool batch.** All M2 tools come from batch B; all others from batch A. M2's tools lasted about 50% longer, and with this data that difference cannot be attributed to the machine rather than the batch. The leave-M2-out fold therefore tests *new machine + new tool batch* together, and the results will say so.
- Process parameters, NC program, workpiece material batch and set-up are identical across machines (per the article).

## 3. Labels: most wear values are interpolated

- VB was measured with a digital microscope (Keyence VHX-600, 100×). It is the mean over the 4 cutting edges, with a stated measurement uncertainty of about **5 µm**.
- Measurements were taken **after every layer** in the initial and final phases of tool life, and **after every second layer** in the linear phase. All other runs got a VB **linearly interpolated over contact time** (article, section 3). The files do not flag which ones carry a direct measurement.
- Each workpiece layer contains exactly **29 recorded runs** (44 machined, minus the discarded first and last run of each layer, hole-affected runs and corrupt runs). Layers can be recovered from the resets of `tool_position_x` (the tool steps across the workpiece, then returns). In total: **222 layers**.
- Consequence: the effective number of independent wear labels is on the order of **120–220 measurements, not 6,418**. Neighbouring runs share almost the same label.
- Observed: VB never decreases (0 negative steps), and Spearman(C, VB) ≥ 0.999 for every tool. Both are consistent with interpolation. Real microscope readings would show about ±5 µm noise.
- **Decision for evaluation:**
  - The primary metric is computed at layer level: the mean prediction over a layer's 29 runs vs. the layer's label.
  - Errors below about 5 µm are below measurement uncertainty and will not be claimed as differences.
  - Recovering the exact measurement points (as knots of the piecewise-linear VB(C)) is a follow-up E0 task.
- Tool T8: the first runs are missing (it starts at VB = 34 µm, C = 177 s). Its 1st layer has 9 runs.
- Wear curve shape: a fast break-in (VB 3 → about 40 µm within the first layer), a long linear phase, then acceleration after about 100 µm.

## 4. Units and naming issues

- **C (cumulated tool contact time) is in seconds** (article, table 1; ΔC = 4 per run ≈ a 4.4 s run). The `unit` attribute inside the HDF5 files says `min`, which is **wrong**. Jumps of 19–24 s in C correspond to discarded runs.
- Wear is an integer in µm.

## 5. Signals: what is comparable across machines

| Signal group | M1 | M2 | M3 | Note |
|---|---|---|---|---|
| `force_sensor_{x,y,z}` (dynamometer, 25 kHz) | ✓ | ✓ | ✓ | Same sensor everywhere. Time-aligned to the controller by cross-correlation; **±100 ms misalignment possible** |
| `torque_spindle` (controller) | ✓ | ✓ aliased | ✓ | **M2: aliasing** (controller low-pass filter disabled) |
| `position_control_deviation_axis_{x,y}` | ✓ | ✓ | ✓ rotated for T7/T8 | Coordinate system rotated 1–2° for T7, T8 |
| `torque_axis_{x,y,z}` (Nm) | ✓ | — | — | Ball-screw drive only |
| `force_axis_{x,y,z}` (N) | — | ✓ aliased | ✓ rotated for T7/T8 | Linear drives only |
| `tool_position_{x,y,z}` | ✓ | ✓ | ✓ | Workpiece coordinates; describes *where* the cut is |

Implications:
- **Controller-only, cross-machine** models can only use the signals common to all three machines: `torque_spindle` plus the position-control deviations. The feed-drive channels are different physical quantities on M1 (torque) and M2/M3 (force), and cannot be pooled as one feature.
- Use **rotation-invariant XY features** (resultant magnitudes) for the position-deviation and feed-force channels, so the T7/T8 coordinate mismatch does not matter.
- **No features that depend on exact timing between the dynamometer and the controller** (for example the lag between the two). Run-level fusion is fine.
- `tool_position_*` is excluded from model features. It identifies the location in the layer, and can be used for segmentation (cutting vs. entry/exit) only.
- Signal scale differs strongly by machine. For example, the median RMS of `force_sensor_y` is 83 N (M1), 186 N (M2) and 195 N (M3). A pooled model will see a large machine shift. Any per-machine normalization has to use training data or early runs of the new machine (the recalibration experiment), never the test machine's full history.

## 6. Leakage register

| Source | Risk | Rule |
|---|---|---|
| `VB` in file name | label | never parsed into features |
| `C`, `R` in file name or file | time proxy (Spearman with VB = 1.0) | excluded from sensor models; used **only** by the time-only baseline |
| Interpolated labels | neighbouring runs share a label, so they look like independent samples | split by tool or machine only; report at layer level |
| Windows from one run | the same run on both sides of a split | windows inherit the run's tool and machine group |
| `tool_position_*` | identifies geometry, not condition | excluded from features |
| Normalization statistics | test-machine information | fitted on training folds only |

## 7. What the time-only baseline will face

At the same contact time, wear differs by machine (and batch). At C ≈ 3,400 s, VB ≈ 145–155 µm on M1 and M3, but only ≈ 88 µm on M2. A time-only model trained on two machines will therefore be strongly biased on the third. This is exactly where sensor signals can (or cannot) show their value, and E1 will measure it.

## 8. Open items

- Recover the measured points (knots) per tool and check them against the stated measurement schedule.
- Look at signal segments: entry, steady cut, exit; trim to the steady cut for features.
- Check whether the M2 aliasing visibly affects `torque_spindle` spectra.
- Visual review of a few raw runs per machine (notebook `01_data_audit`).
