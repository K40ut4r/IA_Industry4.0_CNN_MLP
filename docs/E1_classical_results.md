# E1: Baselines and classical models under grouped validation

Date: 2026-12-29. Reproduce with `dvc repro` (stages `features`, `e1_classical`, `e1_plots`). Numbers below are copied from `reports/e1/summary.csv` and `reports/e1/fold_metrics.csv` by a script, not retyped. Runs are logged to MLflow (`mlflow ui --backend-store-uri sqlite:///mlflow.db`, experiment `E1_classical`).

## Set-up

- **Target:** flank wear VB (µm).
- **Primary metric:** **layer-level MAE**, the mean prediction over a layer's 29 runs vs. the layer's label. Wear was measured between layers and interpolated within them (see [E0](E0_data_audit.md)).
- **Other metrics:**
  - **End-of-life MAE** (EOL): layers labelled ≥ 100 µm, where an estimate decides an inspection.
  - **Bias:** prediction minus label, a systematic offset.
- **Protocols:**
  - **Leave-one-tool-out** (LOTO): 9 folds. The test tool is unseen, but its machine is known through two sibling tools.
  - **Leave-one-machine-out** (LOMO): 3 folds. The test machine is entirely unseen. For M2, the tool batch is also unseen (batch B), so the M2 fold tests *new machine + new batch*.
- **Features:** 41 computed per run, from the steady part of the cut; 40 are used as model inputs (22 force, 18 controller). The 41st, the tooth-pass frequency, is 531 Hz on every run and is excluded.
  - **Force:** dynamometer, rotation-invariant XY magnitude and Z. Statistics plus spectral shares around the tooth-pass frequency (estimated at 531 Hz on all machines).
  - **Controller:** spindle torque and XY position-deviation magnitude. Only the channels present on all three machines.
  - **Both:** the union.
- **Models:**
  - Training mean.
  - **Time-only:** isotonic wear(contact time), pooled over the training tools.
  - **Time-per-machine** (LOTO only): the same, fitted on the test machine's two sibling tools. This is what an engineer who knows the machine's typical tool life would predict.
  - Random Forest, XGBoost and SVR. Hyperparameters are fixed in `params.yaml`, with no tuning, so no test fold influenced any choice.
- **Folds beating time ref:** the number of folds where the model's layer MAE is below the strongest time baseline for that protocol (time-per-machine for LOTO, time-only for LOMO).

## Results

### Leave-one-tool-out (9 folds)

| model | inputs | layer MAE mean | std | worst fold | mean abs bias | EOL MAE | folds beating time ref |
|---|---|---|---|---|---|---|---|
| time_per_machine | time+machine | 3.7 | 1.6 | 7.2 | 2.8 | 5.5 | 0 |
| random_forest | force | 6.3 | 3.7 | 14.7 | 4.0 | 8.5 | 1 |
| random_forest | both | 6.3 | 3.6 | 13.0 | 4.2 | 8.7 | 2 |
| xgboost | force | 6.7 | 3.6 | 15.1 | 4.3 | 9.3 | 0 |
| xgboost | both | 6.8 | 3.6 | 13.9 | 4.5 | 9.1 | 1 |
| random_forest | controller | 8.0 | 4.9 | 18.3 | 5.8 | 9.7 | 0 |
| svr | controller | 8.3 | 3.9 | 13.6 | 5.3 | 11.6 | 0 |
| xgboost | controller | 8.6 | 4.9 | 18.7 | 5.8 | 10.6 | 0 |
| time_only | time | 9.3 | 2.6 | 12.3 | 8.1 | 14.4 | 1 |
| svr | both | 10.2 | 5.9 | 19.7 | 3.9 | 15.8 | 2 |
| svr | force | 10.6 | 6.6 | 22.6 | 4.5 | 15.8 | 1 |
| train_mean | none | 24.5 | 2.5 | 28.1 | 2.4 | 42.0 | 0 |

Per tool (layer MAE, µm):

| model | inputs | T1 | T2 | T3 | T4 | T5 | T6 | T7 | T8 | T9 |
|---|---|---|---|---|---|---|---|---|---|---|
| time_per_machine | time+machine | 7.2 | 4.8 | 4.1 | 2.4 | 2.1 | 2.6 | 3.3 | 4.4 | 2.4 |
| random_forest | force | 8.6 | 5.3 | 5.1 | 2.7 | 4.9 | 2.2 | 14.7 | 6.6 | 6.4 |
| xgboost | force | 7.2 | 6.2 | 6.4 | 3.4 | 4.9 | 2.7 | 15.1 | 8.0 | 6.2 |
| svr | force | 10.3 | 9.1 | 14.9 | 2.8 | 5.0 | 2.5 | 15.1 | 12.9 | 22.6 |
| time_only | time | 10.9 | 4.8 | 6.2 | 10.3 | 11.5 | 12.3 | 7.8 | 11.4 | 8.4 |

### Leave-one-machine-out (3 folds; 64 / 96 / 62 layers, of which 16 / 19 / 19 at end of life)

| model | inputs | layer MAE mean | std | worst fold | mean abs bias | EOL MAE | folds beating time ref |
|---|---|---|---|---|---|---|---|
| random_forest | force | 12.5 | 8.6 | 22.3 | 9.9 | 14.8 | 1 |
| xgboost | force | 13.6 | 9.8 | 24.9 | 11.3 | 15.9 | 1 |
| time_only | time | 14.4 | 8.2 | 23.7 | 13.6 | 24.4 | 0 |
| svr | force | 15.9 | 4.8 | 21.1 | 9.8 | 21.4 | 1 |
| random_forest | both | 16.2 | 7.3 | 20.8 | 9.6 | 15.9 | 1 |
| xgboost | both | 19.0 | 7.6 | 25.2 | 15.0 | 14.6 | 1 |
| svr | both | 20.1 | 5.1 | 24.2 | 7.2 | 23.4 | 1 |
| svr | controller | 23.1 | 4.5 | 26.6 | 10.3 | 27.1 | 1 |
| train_mean | none | 24.5 | 2.2 | 26.7 | 1.3 | 42.1 | 1 |
| xgboost | controller | 43.4 | 14.8 | 55.1 | 41.7 | 35.7 | 0 |
| random_forest | controller | 45.9 | 15.7 | 59.0 | 44.6 | 34.4 | 0 |

Per held-out machine (µm):

| model | inputs | MAE M1 | MAE M2 | MAE M3 | bias M1 | bias M2 | bias M3 | EOL MAE M1 | EOL MAE M2 | EOL MAE M3 |
|---|---|---|---|---|---|---|---|---|---|---|
| time_only | time | 8.4 | 23.7 | 11.1 | −7.6 | +23.2 | −10.1 | 20.5 | 26.8 | 25.9 |
| random_forest | force | 9.1 | 6.2 | 22.3 | −7.5 | +2.4 | +20.0 | 19.6 | 12.3 | 12.4 |
| xgboost | force | 8.5 | 7.4 | 24.8 | −5.6 | +4.8 | +23.5 | 17.3 | 16.6 | 13.9 |
| svr | force | 14.7 | 11.8 | 21.1 | −6.7 | +10.5 | +12.1 | 28.4 | 16.4 | 19.3 |
| random_forest | both | 20.8 | 7.8 | 20.1 | +15.6 | +5.6 | +7.7 | 11.7 | 15.8 | 20.3 |
| xgboost | both | 25.2 | 10.4 | 21.3 | +20.5 | +9.7 | +14.9 | 11.1 | 19.1 | 13.5 |
| random_forest | controller | 59.0 | 28.5 | 50.1 | +58.2 | +25.5 | −50.1 | 18.6 | 14.8 | 69.9 |

![E1 leave-one-machine-out trajectories](../reports/e1/lomo_trajectories.png)

## Findings

1. **When the machine is known, elapsed time beats every sensor model.**
   - Under LOTO, time-per-machine reaches 3.7 µm layer MAE. The best sensor model (Random Forest on force) reaches 6.3 µm, and no sensor model beats time-per-machine in more than 2 of 9 folds.
   - The 3.7 µm is below the 5 µm measurement uncertainty, so the remaining differences cannot be resolved with these labels.
   - **Caveat that favours time models:** between measurements the labels *are* a linear function of contact time (E0). Any time-based predictor is partly predicting how the labels were constructed. This finding may therefore overstate time's advantage, but E1 cannot show that.
   - The pooled time-only baseline (9.3 µm) looks much worse only because it mixes machines whose tools wear at different rates. Comparing sensor models against it alone would have produced a misleading "sensors win" result.
2. **On an unseen machine, nothing transfers reliably, and the failure mode differs by machine.**
   - Time-only is fine on M1 (8.4 µm) and M3 (11.1 µm). On M2 (new machine and new tool batch) it is badly off (23.7 µm, bias +23 µm), worse than predicting the training mean. M2's tools simply lasted about 50% longer.
   - Force models fix M2 (Random Forest 6.2 µm, bias +2 µm): the force signals register that those tools are wearing more slowly.
   - But force models fail on M3, overestimating wear by about 20 µm. M3 shows much higher force for the same wear early in tool life: at VB ≤ 60 µm, the median XY-force RMS is 395 N on M3 vs. 239 N on M1 (283 N on M2). The levels converge above about 90 µm, which is why the M3 overestimate is concentrated in early life (see the figure).
   - Averaged over the three folds, Random Forest on force (12.5 µm) edges out time-only (14.4 µm), but it wins on only 1 of 3 folds. **That is not evidence of cross-machine generalization.**
3. **At end of life, force features are the better evidence on an unseen machine.**
   - On layers labelled ≥ 100 µm, Random Forest on force has lower error than time-only on all three held-out machines: 19.6 vs 20.5, 12.3 vs 26.8 and 12.4 vs 25.9 µm.
   - Time-only flattens near end of life on M1 and M3 (see the figure), because its curve is pooled with M2's slower tools.
   - This is the most decision-relevant result, but it rests on only 16–19 layers per fold. EOL errors of 12–20 µm are also still large relative to the 150 µm end-of-life criterion.
4. **Controller-only models do not transfer across machines without calibration.**
   - The tree models are off by ±50 µm, worse than the training mean.
   - Spindle torque levels depend on the spindle (4, 15 and 55 kW machines), and M2's controller signals are aliased.
   - Within a known machine, controller features carry real information: under LOTO, the controller models (8.0–8.6 µm) beat pooled time-only, though not time-per-machine. The "sensor-efficient" proposition therefore needs per-machine calibration.
5. **Combining force and controller features does not help across machines.** The controller features import their machine offsets (for example, Random Forest on M1 goes from 9.1 to 20.8 µm).
6. **SVR is the weakest learner here.** It is the only scale-sensitive model, and the features' scale shifts by machine.

## Open questions this raises (to test, not assume)

- **Per-machine calibration from early runs:** normalize features using only the first layers of the new machine. This targets the M3 force offset and the controller offset, and is the planned recalibration experiment.
- **Time + sensors:** use the sensors to correct a time-based estimate, rather than replace it. Would that keep time's accuracy on known machines and the force signals' robustness on M2?
- **The T7 outlier:** sensor models err about 15 µm on T7 under LOTO, while time-per-machine errs 3.3 µm. T7 is one of the two tools with a rotated coordinate frame, but the force features are rotation-invariant, so the cause is still unknown.
- **The measured points:** recover the knots of the piecewise-linear labels and evaluate on them only, to remove the interpolation advantage noted in finding 1.

## Threats to validity

- Only three machines and nine tools. Per-fold numbers are reported because averages over 3 folds hide opposite behaviours (findings 2 and 3).
- Machine M2 is confounded with tool batch B.
- Labels are interpolated from about 5 µm-uncertain measurements. Differences below about 5 µm are not interpretable.
- No hyperparameter tuning. A tuned model might do better, but tuning has to use inner grouped folds, never the outer test fold.
