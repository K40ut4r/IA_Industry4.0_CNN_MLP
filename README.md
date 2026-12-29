# MachinaIQ — Industrial Process Intelligence Platform

*From industrial sensor data to explainable operational decisions.*

> **Status: rebuild in progress.** E0 (dataset audit), E1 (baselines and classical models), E2 (MLP), E3 (1D CNN), E4 (cross-machine diagnostics), E5 (sensor configurations), E6 (unfamiliar-machine detection), E7 (explainability), E8 (early-run recalibration), E9 (label robustness) and E10 (intervals and inspection decisions) are done. Every number here comes from a reproducible, grouped-validation pipeline (`dvc repro`).

MachinaIQ is a decision-support platform for CNC milling. It estimates tool flank wear from machine signals, flags operating conditions the models have not seen before, explains which signals drive an estimate, and ranks tools for inspection. The engineer stays in control: the platform provides evidence and recommendations, never maintenance orders.

## Central question

**Do sensor-based models provide useful information about tool wear beyond what an engineer already knows from elapsed cutting time, and does that still hold on a machine the model has never seen?**

- **RQ1, predictive performance:** how accurately can classical ML and deep learning models estimate flank wear (VB) from process signals?
- **RQ2, cross-machine generalization (primary):** how does performance change on a machine excluded entirely from training?
- **RQ3, cross-tool generalization:** how well do models generalize to unseen milling cutters?
- **Sensor efficiency:** can signals that the machine controller already records (500 Hz) match models built on a dedicated force dynamometer (25 kHz)?

## Data

[Multivariate time series data of milling processes with varying tool wear and machine tools](https://doi.org/10.17632/zpxs87bjt8.3) (Stiehl, Leibniz Universität Hannover, Mendeley Data V3, CC BY 4.0; article: [doi:10.1016/j.dib.2023.109574](https://doi.org/10.1016/j.dib.2023.109574)).

- Nine solid-carbide end mills worn from new to end of life (VB ≈ 150 µm), shoulder milling of cast iron.
- Three 5-axis milling centres of similar size, with identical set-ups and process parameters.
- Signals: dynamometer process forces (25 kHz); spindle and feed-drive force/torque and position-control deviation from the controller (500 Hz).

This is **controlled experimental data collected on production machines**, not unrestricted shop-floor data: one material, one tool model, one set of process parameters. Conclusions are limited to that setting.

The dataset is not stored in Git. The first-pass audit is in [docs/E0_data_audit.md](docs/E0_data_audit.md). In particular, only about 120–220 of the 6,418 wear labels are direct measurements; the rest are interpolated.

## Getting started

```bash
conda env create -f environment.yml
conda activate machinaiq
pip install torch --index-url https://download.pytorch.org/whl/cu128   # GPU build (CPU: .../whl/cpu)
pip install -e ".[dev,ml,dl,tracking,pipeline,explain]"
```

**Getting the data.** Download *Download All* (9.08 GB) from the [Mendeley page](https://data.mendeley.com/datasets/zpxs87bjt8/3) and extract it so that `filelist.csv` and the `.h5` files sit in one folder. Then point `data/raw` at that folder:

```powershell
# Windows (directory junction)
New-Item -ItemType Junction -Path data\raw -Target "D:\path\to\hannover_milling_v3"
```

```bash
# Linux / macOS
ln -s /path/to/hannover_milling_v3 data/raw
```

Alternatively, set `MACHINAIQ_RAW_DIR` to the folder.

**Run the pipeline and tests.**

```bash
dvc repro                                  # E0 audit -> data/interim/run_index.parquet, reports/audit_summary.json
pytest                                     # unit + data-validation tests on a synthetic miniature
MACHINAIQ_RAW_DIR=/path/to/data pytest     # also re-checks the audit numbers on the real data
```

## Evaluation principles

- **Grouped validation only.** Leave-one-tool-out and leave-one-machine-out, never random splits of measurements. Windows cut from one run never appear on both sides of a split.
- **The test set never informs a decision** (features, hyperparameters, thresholds). One documented exception: E6's second threshold calibration was added after seeing the first one's results, and both are reported.
- **Mandatory time-only baseline.** Cumulative contact time and the run index are encoded in the file names and are excluded from model features. A time-only model is the bar that sensor models have to beat.
- **Interpolated labels are treated as a limitation, not hidden.** Most VB labels are interpolated between microscope measurements, and the dataset does not mark which runs were measured ([E0](docs/E0_data_audit.md), [E9](docs/E9_label_robustness.md)). Results are reported at layer level, and E9 checks how sensitive the conclusions are to label errors. That is a sensitivity analysis, not validation against measured values.
- **Per-fold reporting.** Three machines give three folds, so every fold is reported with its sample counts. Nothing is claimed about machines in general.
- **Uncertainty is measured, not promised.** E10's prediction intervals have their coverage measured on held-out tools and machines, with no formal guarantee claimed: with 9 tools nested in 3 machines, none can be supported.
- **Unflattering results are reported.** An anomaly is not a failure, and a feature attribution is not a cause.

## Results so far

**E1, classical models** ([full report](docs/E1_classical_results.md)), layer-level MAE in µm:

- **Known machine (leave-one-tool-out):** elapsed time, fitted per machine, reaches 3.7 µm and beats every sensor model (the best, Random Forest on force features, reaches 6.3 µm). The labels between measurements are themselves interpolated over time, which favours time-based predictors.
- **Unseen machine (leave-one-machine-out):** no method transfers reliably. Time-only fails on M2 (23.7 µm, whose tools lasted about 50% longer); force models fix M2 (6.2 µm) but overestimate on M3 (22.3 µm).
- **End of life (VB ≥ 100 µm) on an unseen machine:** force features beat time-only on all three held-out machines (12–20 vs. 20–27 µm). They are the more useful evidence where inspection decisions are made, but the errors are still large.
- **Controller-only models do not transfer across machines without calibration** (errors of ±50 µm).

**E2 and E3, neural networks** ([full report](docs/E2_E3_neural_results.md)):

- **Neither the MLP (on the same features) nor the 1D CNN (on raw force and controller windows) beats E1's Random Forest**: 7.6 vs. 6.3 µm at best on a known machine, 14.8 vs. 12.5 µm on an unseen machine.
- **The CNN is more even across unseen machines** (16.7 / 14.3 / 16.1 µm on M1 / M2 / M3 vs. 9.1 / 6.2 / 22.3 for Random Forest), so its worst case is better, but with three machines that is not an established advantage.
- **At end of life on an unseen machine the networks are no better than time-only** (22–24 vs. 24 µm), while Random Forest on force features is (15 µm).
- **The bottleneck is the shift between machines, not model capacity.** Raw signals did not recover what the engineered features missed.

**E4, why the machines behave differently** ([full report](docs/E4_cross_machine_diagnostics.md); diagnostic only, no model trained; signals compared at matched wear):

- **The wear-time relation does not transfer across machines.** M2 (the only tool batch B) reaches 100 µm 1.6× later than M1 and M3; machine and batch cannot be separated. Within a machine, the three tools wear almost identically, which is why time-per-machine wins on a known machine.
- **The mean Z force is the one signal that behaves the same way everywhere.** It falls with wear on all 9 tools (Spearman −0.98 to −1.00) at nearly the same rate (−0.63 to −0.81 N per µm), and only 11% of its matched-wear variance is between machines.
- **The XY force level is machine-specific.** At the same wear, M3's is higher (+14.6 µm of wear equivalent, up to +31 µm on new tools) and M1's lower (−21 µm): the force model's errors on those machines. Controller signals are machine fingerprints (94–97% of their matched-wear variance is between machines).
- **T7's Z force is 10.5 N lower than its sibling tools' at the same wear** (it reads as about 17 µm more worn), not because of a sensor zero offset. Across the 9 tools, the Z-force offset correlates at 0.83 with the Random Forest's bias on an unseen tool.
- **M2's spindle-torque aliasing** is detectable at the predicted frequencies but small (under 4% of the power), and it is not what makes M2's torque different. M1 shows comparable aliasing-consistent lines.

**E10, intervals and inspection decisions** ([full report](docs/E10_intervals_inspection.md); cross-fitted, tool-level calibrated intervals around the force Random Forest; **no formal coverage guarantee**, coverage is measured):

- **Known machine:** 97.7–100% coverage at a nominal 90% target, but 45–67 µm wide. The sensor-free time-per-machine interval is narrower (30 µm, 99%).
- **Unseen machine, calibrated on known machines only:** under-covers (87% overall, 63% on M3). **Cross-machine calibration** restores coverage (97.7%) by doubling the width (111 µm).
- **Inspection rule** (inspect when the upper bound reaches 100 µm): no interval policy missed a worn tool, while the point estimate alone missed 2 of 9 unseen tools and all M1 tools on an unseen machine.
- **The E6 alarm** fired on all 9 unfamiliar-machine cases and on no known-machine tool. On an unfamiliar machine the system becomes about as costly as always inspecting, until 8 simulated inspections calibrate it.

**E5, which sensor configuration to deploy** ([full report](docs/E5_sensor_configurations.md); consolidation of saved results, no model trained; ranking criteria fixed before running):

- **Recommendation: a force dynamometer with the Random Forest for wear, and the controller data for detecting an unfamiliar machine, not for wear.** Force-only Random Forest has the best pre-registered rank sum: 12.5 µm on unseen machines, 6.3 µm on unseen tools.
- **Adding controller features never helps measurably:** a tie on known machines (flips in up to 40% of label draws), worse for 4 of 5 models on unseen machines (by 3.7–7.7 µm).
- **Controller-only fails on unseen machines** (23–46 µm) but is the best machine fingerprint (AUROC 0.97–1.00 in E6).
- **Limits:** sensor models beat time-only on an unseen machine only on M2, whose tools last 1.6× longer. On a known machine, the sensor-free time curve per machine (3.7 µm) beats every configuration. MLP and CNN train on one tool fewer.

**E6, unfamiliar-machine detection** ([full report](docs/E6_unfamiliar_results.md)):

- **A new machine is detected from its first layer.** Isolation Forest on controller features flags 99–100% of the runs of every held-out machine, with 1.3% false alarms on new tools of known machines. Controller signals mostly describe the machine: that stops them from transferring, and it makes them a reliable machine fingerprint.
- **"Unfamiliar" is not "wrong".** The warning fires on all three new machines, including the two where the force-based model is accurate. It means "new machine, verify with a measurement", not "the prediction is wrong".
- **Within a machine, the score barely tracks the prediction error** (correlations −0.36 to +0.61). The force-based score fired mainly on the one machine where the force model failed (M3), but only under a threshold revised after seeing results. That is a hypothesis to test on new data, not a finding.
- **Calibrating the threshold on one validation tool was unreliable** (thresholds varied about 5×). Pooling held-out scores from all training tools fixed it. That revision is reported as post hoc, next to the pre-registered result.

**E8, early-run recalibration on a new machine** ([full report](docs/E8_recalibration_results.md)):

- **A few early measurements do not fix a new machine. They make the sensor models worse** (one measured layer: 12.5 → 19.0 µm). The error depends on the wear level, so it is not a constant offset.
- **Once the first tool has been measured to VB ≈ 75 µm**, rescaling the known machines' time curve gives 8.4 µm on the machine's other tools, better than any uncorrected model, with no sensor at all.
- **One fully measured tool beats everything:** its time curve gives 4.3 µm on the other tools. Recalibration barely helps the sensor models (Random Forest on force about 10 µm, M3 stays at 16–17 µm).
- Under one constant process per machine, the reliable route on a new machine is a **measured tool-life curve**. Sensor predictions remain a secondary signal, most useful at end of life.

**E7, what the Random Forest relies on** ([full report](docs/E7_explainability.md); SHAP and permutation importance on the E1 models, refitted and checked to reproduce E1 exactly; describes the model, not causes):

- **On a known machine, it reads mainly the Z force level** (about 60% of attributions in every fold; shuffling that family raises the error by 11–12 µm). Explanations are stable across held-out tools; controller inputs add little.
- **On an unseen machine, the explanation changes with the machine**, because each machine shifts some inputs at the same wear and the model reads the shift as wear.
- **M3's over-estimation (+20 µm) is carried almost entirely by the XY force level**, which is 2.5–4 standard deviations higher on M3 at the same wear, mostly on new tools. Why M3's forces are higher cannot be identified from the data.
- **Controller inputs hurt on M1 through the contour deviation**, which sits 6–13 standard deviations away from M2 and M3 and turns a −7.5 µm bias into +15.6 µm. That is the mechanism behind E1's finding that controller features do not transfer.
- SHAP and permutation importance agree on feature families but not on single features, which are near-duplicates. Only families are interpreted.

**E9, robustness to how the labels were made** ([full report](docs/E9_label_robustness.md)):

- **Directly measured wear values cannot be identified** in the Hannover data: nothing in the files or the dataset article marks them. So there is no measured-only evaluation. Instead, the saved E1–E3 predictions are re-scored (no retraining) under simulated label errors, which are sensitivity scenarios, not a model of the microscope.
- **The headline conclusions hold.** Under independent label errors up to σ = 5 µm, the best model never changes, and every pre-registered comparison keeps its sign, except two that were already ties. Time-per-machine's lead on a known machine is the most label-dependent result (3.7 → up to 6.9 µm), but it stays first in ≥ 99.5% of draws.
- **Systematic per-tool label errors make the unseen-machine ranking less certain.** Random Forest on force stays best in 80.5% of draws.
- **Time to reach 100 µm** (a decision metric): within 110 s of the label on a known machine (time-per-machine, about the label's own uncertainty). On an unseen machine, every force-based or combined model and time-only is 480–790 s off on average.

## Planned experiments

| ID | Experiment |
|---|---|
| E0 | Dataset audit: files, signals, tools per machine, tool batch vs. machine, measured vs. interpolated labels, temporal ordering |
| E1 | Time-only baseline; Random Forest, XGBoost and SVR on engineered features |
| E2 | MLP on engineered features |
| E3 | 1D CNN on raw signal windows |
| E4 | Cross-machine diagnostics: wear trajectories, signals at matched wear, error by wear level, sensor offsets, controller aliasing |
| E5 | Sensor configuration comparison: force, controller, both, across models, protocols, machines and tools, with deployment considerations |
| — | Every model is evaluated with both protocols (cross-tool, cross-machine) and three input sets (force, controller-only, both) |
| E6 | Unfamiliar-machine detection: does the warning fire when the error is high? |
| E7 | Explainability: SHAP and permutation importance of the Random Forest, stability across folds, and the source of each machine's bias |
| E8 | Early-run recalibration on a new machine |
| E9 | Robustness of the conclusions to label construction (measured values are not identifiable) |
| E10 | Cross-fitted, tool-level calibrated intervals (coverage measured, no formal guarantee) and a transparent inspection rule tied to the E6 alarm |

## Scope change: MATWI → Hannover

MATWI (KU Leuven, images plus sensors, 17 tools) was selected first, to study image and signal fusion. In December 2026 every dataset page and file on the KU Leuven RDR redirected to a KU Leuven institutional login, so the data could not be obtained. The project switched to the openly available Hannover dataset, which has no images but does make cross-machine evaluation possible. **Out of scope as a result:** the image CNN, image + signal fusion, Grad-CAM and wear-type classification. No wear-type target is invented for Hannover.

## Legacy

The previous version of this repository (an AI4I 2020 MLP and a Kaggle casting-defect CNN) is preserved at tag [`v0-legacy`](../../tree/v0-legacy). It was removed for these reasons:

- The AI4I script kept the failure-mode columns (TWF, HDF, PWF, OSF, RNF) as inputs. Those columns define the `Machine failure` target, so the model was given the answer.
- It used a random split and reported accuracy on a target with about 3% positives.
- The casting notebook depended on a local dataset path that was not in the repository.
