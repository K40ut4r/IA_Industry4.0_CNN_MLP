# E6: Unfamiliar-machine detection

Date: 2026-12-29. Reproduce with `dvc repro` (stages `e6_unfamiliar`, `e6_plots`). The numbers come from `reports/e6/summary.csv` and `reports/e6/fold_metrics.csv`. Runs are logged to MLflow (experiment `E6_unfamiliar`).

## Question

E1–E3 showed that no wear model transfers reliably to a machine it was not trained on. Can MachinaIQ at least **tell** that it is looking at an unfamiliar machine, early enough to act? And does that warning fire **where the predictions are actually wrong**?

An unfamiliarity warning says *"this input does not look like the training data"*. It does not say that the prediction is wrong, and it does not say that the tool is failing. E6 measures how far these coincide.

## Set-up

- **Folds:** the same as E1–E3.
  - **Leave-one-tool-out (LOTO), 9 folds:** the test tool is new, but its machine is known. **An alarm here is a false alarm.**
  - **Leave-one-machine-out (LOMO), 3 folds:** the test machine is new. **An alarm here is a detection.**
- **Inputs:** the E1 features (force, controller-only or both). No time, wear, machine or tool information is used.
- **Detectors** (`src/machinaiq/models/novelty.py`), standardized on the training runs:
  - **Mahalanobis distance**, with a Ledoit-Wolf shrunk covariance.
  - **k-nearest-neighbour distance**: the mean distance to the 10 nearest training runs.
  - **Isolation Forest**, 200 trees.
- **Alarm threshold:** the 95th percentile of *familiar reference* scores. These are scores of tools the detector never saw, from machines it knows. So the target is a 5% false-alarm rate on new tools of known machines, and the test fold never sets the threshold. Two calibrations:
  - **inner_tool** (pre-registered): one inner validation tool, the same rotation as E2/E3.
  - **cv_tools** (**added after seeing the inner_tool results**, see below): every training tool is scored by a detector fitted without it, and the scores are pooled. The final detector is fitted on all training tools.
- **Metrics per fold:**
  - **AUROC:** how well scores separate test runs from the familiar reference runs.
  - **Alarm rate:** per run, and per layer (a layer alarms when the median score of its runs is above the threshold).
  - **First-layer alarm rate:** can the warning fire from the first layer?
  - **Spearman correlation** between a layer's median score and the absolute layer error of E1's predictions (Random Forest on force; time-only).
- **No tuning.** All settings are fixed in `params.yaml`.

## Why there are two thresholds

With the pre-registered inner_tool threshold, the false-alarm rate on known machines was far above 5% for Mahalanobis and kNN: 15–23% on average, and **every run** of tool T3 was flagged. Two causes, both real:

1. **Some tools are atypical even on their own machine.** Scored by a detector that never saw them, tools T3 and T9 have median Mahalanobis (force) scores of 9.3 and 12.8, against 3.7–5.8 for the other seven tools.
2. **One tool is a fragile calibration set.** Depending on which tool calibrates it, the threshold ranged from 5.7 to 27.3 (Mahalanobis, force). The M2 tools score low, so calibrating on one of them gives a tight threshold.

The cv_tools threshold pools all training tools, atypical ones included. It was added **after** looking at LOTO results, so it is a design revision, not a pre-registered test. Both are reported.

## Results

### False alarms on known machines (LOTO, 9 folds; target 5%)

| threshold | detector | inputs | mean run alarm rate | worst tool | tools above 20% |
|---|---|---|---|---|---|
| cv_tools | isolation_forest | controller | **1.3%** | 3.3% | 0 |
| cv_tools | isolation_forest | both | 3.4% | 14.3% | 0 |
| cv_tools | isolation_forest | force | 3.9% | 25.3% | 1 |
| cv_tools | knn | force | 5.6% | 46.3% | 1 |
| cv_tools | knn | both | 6.3% | 38.8% | 1 |
| cv_tools | mahalanobis | both | 7.5% | 37.9% | 2 |
| cv_tools | mahalanobis | force | 7.6% | 63.0% | 1 |
| cv_tools | mahalanobis | controller | 9.2% | 81.8% | 1 |
| cv_tools | knn | controller | 10.3% | 92.3% | 1 |
| inner_tool | isolation_forest | controller | 5.4% | 15.8% | 0 |
| inner_tool | isolation_forest | both | 6.0% | 22.0% | 1 |
| inner_tool | isolation_forest | force | 10.9% | 55.8% | 1 |
| inner_tool | mahalanobis | controller | 15.5% | 100% | 1 |
| inner_tool | mahalanobis | both | 17.1% | 100% | 2 |
| inner_tool | knn | controller | 19.2% | 100% | 2 |
| inner_tool | mahalanobis | force | 20.1% | 100% | 2 |
| inner_tool | knn | both | 21.3% | 100% | 3 |
| inner_tool | knn | force | 22.9% | 100% | 3 |

The tools flagged most often are T3 (controller features) and T9 (force features): the two atypical tools above.

### Detection of a new machine (LOMO, 3 folds)

Run alarm rate per held-out machine, with AUROC against the familiar reference in brackets:

| threshold | detector | inputs | M1 | M2 | M3 | first layer flagged (mean) |
|---|---|---|---|---|---|---|
| cv_tools | isolation_forest | controller | 100% (1.00) | 99% (0.99) | 100% (1.00) | 100% |
| cv_tools | isolation_forest | both | 98% (0.98) | 67% (0.96) | 92% (0.98) | 96% |
| cv_tools | knn | controller | 100% (1.00) | 65% (0.95) | 100% (1.00) | 97% |
| cv_tools | mahalanobis | controller | 100% (1.00) | 0% (0.91) | 100% (0.99) | 67% |
| cv_tools | mahalanobis | both | 87% (0.98) | 0% (0.82) | 100% (1.00) | 67% |
| cv_tools | knn | both | 76% (0.97) | 0% (0.83) | 100% (1.00) | 67% |
| cv_tools | mahalanobis | force | 3% (0.80) | 0% (0.54) | 75% (0.95) | 33% |
| cv_tools | knn | force | 3% (0.86) | 0% (0.55) | 64% (0.93) | 26% |
| cv_tools | isolation_forest | force | 0% (0.74) | 0% (0.57) | 36% (0.82) | 19% |
| inner_tool | mahalanobis | both | 100% (1.00) | 100% (1.00) | 100% (1.00) | 100% |
| inner_tool | knn | both | 100% (1.00) | 100% (1.00) | 100% (1.00) | 100% |
| inner_tool | isolation_forest | controller | 99% (0.98) | 100% (1.00) | 100% (1.00) | 100% |
| inner_tool | mahalanobis | controller | 100% (1.00) | 100% (1.00) | 99% (0.98) | 100% |
| inner_tool | knn | controller | 100% (1.00) | 100% (1.00) | 98% (1.00) | 100% |
| inner_tool | mahalanobis | force | 92% (0.98) | 48% (0.89) | 74% (0.84) | 89% |
| inner_tool | knn | force | 99% (1.00) | 52% (0.93) | 57% (0.71) | 80% |
| inner_tool | isolation_forest | both | 47% (0.95) | 98% (0.99) | 66% (0.94) | 78% |
| inner_tool | isolation_forest | force | 33% (0.92) | 26% (0.85) | 37% (0.58) | 75% |

For reference, the E1 Random Forest (force) layer MAE on these machines is 9.1 / 6.2 / 22.3 µm, and time-only gets 8.4 / 23.7 / 11.1 µm.

### Does the score track the error?

Spearman correlation, within each held-out machine, between a layer's median score and the absolute layer error of Random Forest on force (cv_tools threshold):

| detector | inputs | M1 | M2 | M3 |
|---|---|---|---|---|
| isolation_forest | controller | 0.06 | 0.30 | 0.61 |
| isolation_forest | force | −0.00 | 0.47 | 0.38 |
| mahalanobis | force | −0.11 | −0.07 | 0.33 |
| knn | controller | −0.36 | −0.30 | 0.59 |

![Unfamiliarity score and Random Forest error along tool life on each held-out machine](../reports/e6/lomo_unfamiliarity.png)

## Findings

1. **A new machine is easy to detect from controller signals, from the first layer.**
   - Isolation Forest on controller features flags 99–100% of the runs of every held-out machine, including the first layer, with AUROC 0.99–1.00.
   - On new tools of known machines, it raises 1.3% false alarms on average (worst tool 3.3%) with the cv_tools threshold, and 5.4% with the pre-registered one.
   - This is the property that made controller-only *regression* fail across machines in E1–E3: spindle torque and position deviation mostly describe the machine (drive, controller, structure). What hurts transfer is exactly what makes them a reliable machine fingerprint.
2. **"Unfamiliar" is not "wrong".** The controller-based warning fires on all three new machines, including M1 and M2, where Random Forest on force is accurate (9.1 and 6.2 µm). Used as a stop signal, it would block good predictions as often as bad ones. Its job is to say: this machine is new, so verify with a measurement or recalibrate (E8).
3. **Force-based unfamiliarity is more selective, but fragile.**
   - With the cv_tools threshold, the force detectors fire mainly on M3: Mahalanobis flags 75% of its runs, against 3% on M1 and 0% on M2. M3 is where Random Forest on force fails (+20 µm bias, errors up to +60 µm early in tool life).
   - With the pre-registered inner_tool threshold, the same detector flags 92% of M1 and 48% of M2, and the pattern disappears.
   - With three machines and a threshold that was revised after seeing results, this is a hypothesis for a new dataset, not a finding.
4. **Within a machine, the score barely tracks the error.** Correlations between layer score and layer error are weak and change sign between machines (−0.36 to +0.61). They are positive only on M3, where both the score and the error are highest early in tool life. The warning works at the level of *which machine*, not *which layer*.
5. **Calibration matters as much as the detector.**
   - A single validation tool is not a reliable reference: thresholds varied by a factor of about 5 between folds.
   - Pooling held-out scores from every training tool gives a stable false-alarm rate. It will be the default for MachinaIQ's warning, with the caveats in the next section.

## Threats to validity

- **Three machines.** Detection rates on new machines rest on three folds. The Isolation Forest scores separate new machines almost perfectly (AUROC 0.99–1.00), but they sit only 5–10% above the threshold (see the figure), because Isolation Forest scores are bounded. A fourth machine closer to the training machines could pass undetected.
- **The cv_tools threshold was chosen after seeing the inner_tool results.** It was motivated by LOTO false alarms, not by LOMO detections, but the choice of which configuration to highlight (Isolation Forest, controller) is post hoc. All 18 configurations are reported above.
- **The machine is confounded with the tool batch on M2** (batch B), as in E0–E3: "new machine" on M2 also means "new batch".
- **Runs of a tool are not independent.** Alarm rates are fractions of highly correlated runs. The effective sample size is closer to the number of tools than to the number of runs.
- **No tuning** of k, the number of trees or the quantile. Other settings would move the false-alarm and detection rates.

## What this means for the platform

- MachinaIQ will show a **"new machine, verify"** warning based on Isolation Forest on controller features, calibrated with cv_tools. It is a prompt for the engineer to measure VB, not a verdict on the prediction or the tool.
- The force-based unfamiliarity score will be shown as a secondary, explicitly experimental indicator.
- **Next (E8):** once a new machine is flagged, can a few early measured layers remove its bias?
