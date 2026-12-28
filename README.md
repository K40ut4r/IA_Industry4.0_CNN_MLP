# MachinaIQ — Industrial Process Intelligence Platform

*From industrial sensor data to explainable operational decisions.*

> **Status: rebuild in progress (phase E0, dataset audit).** No experimental results are reported yet. Every number that appears here will come from a reproducible, grouped-validation pipeline.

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
pip install -e ".[dev,pipeline]"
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
- **The test set never informs a decision** (features, hyperparameters, thresholds).
- **Mandatory time-only baseline.** Cumulative contact time and the run index are encoded in the file names and are excluded from model features. A time-only model is the bar that sensor models have to beat.
- **Measured vs. interpolated labels are kept apart.** The main evaluation uses directly measured wear.
- **Per-fold reporting.** Three machines give three folds, so every fold is reported with its sample counts. Nothing is claimed about machines in general.
- **Uncertainty is measured, not promised.** Coverage of conformal intervals is checked on the held-out machine.
- **Unflattering results are reported.** An anomaly is not a failure, and a feature attribution is not a cause.

## Planned experiments

| ID | Experiment |
|---|---|
| E0 | Dataset audit: files, signals, tools per machine, tool batch vs. machine, measured vs. interpolated labels, temporal ordering |
| E1 | Time-only baseline; Random Forest, XGBoost and SVR on engineered features |
| E2 | MLP on engineered features |
| E3 | 1D CNN on raw signal windows |
| — | Every model is evaluated with both protocols (cross-tool, cross-machine) and three input sets (force, controller-only, both) |
| E6 | Unfamiliar-machine detection: does the warning fire when the error is high? |
| E7 | Explainability (SHAP) |
| E8 | Transparent inspection-priority score (predicted wear, unfamiliarity, interval width) and early-run recalibration on a new machine |

## Scope change: MATWI → Hannover

MATWI (KU Leuven, images plus sensors, 17 tools) was selected first, to study image and signal fusion. In December 2026 every dataset page and file on the KU Leuven RDR redirected to a KU Leuven institutional login, so the data could not be obtained. The project switched to the openly available Hannover dataset, which has no images but does make cross-machine evaluation possible. **Out of scope as a result:** the image CNN, image + signal fusion, Grad-CAM and wear-type classification. No wear-type target is invented for Hannover.

## Legacy

The previous version of this repository (an AI4I 2020 MLP and a Kaggle casting-defect CNN) is preserved at tag [`v0-legacy`](../../tree/v0-legacy). It was removed for these reasons:

- The AI4I script kept the failure-mode columns (TWF, HDF, PWF, OSF, RNF) as inputs. Those columns define the `Machine failure` target, so the model was given the answer.
- It used a random split and reported accuracy on a target with about 3% positives.
- The casting notebook depended on a local dataset path that was not in the repository.
