# E9: Robustness of the conclusions to how the wear labels were made

Date: 2026-12-29. Reproduce with `dvc repro e9_label_robustness`. Numbers come from `reports/e9/*.csv`.

**No model was retrained.** E9 re-scores the saved E1–E3 predictions (`data/processed/e{1,2,3}_predictions.parquet`). Before any perturbation, the pipeline recomputes the original layer MAE and end-of-life MAE of all 213 fold-level rows (protocol × fold × model × inputs): 141 from E1 (12 model/input combinations × 9 tool folds + 11 × 3 machine folds, since time-per-machine exists only for leave-one-tool-out), 36 from E2 and 36 from E3. It checks them against `reports/e{1,2,3}/fold_metrics.csv` with an absolute tolerance of 0.0006 µm, because those files are rounded to 3 decimals. All 213 match, and the run stops on any mismatch. No E1–E3 prediction or metric was changed. E9 writes only to `reports/e9/` and `data/processed/e9_draws.parquet`.

## 1. Why there is no "measured-only" evaluation

The original goal was to re-score the models on directly measured microscope values only. **That subset cannot be identified**, so it was not built.

- **Measurement process** (dataset article, Denkena, Klemme & Stiehl, *Data in Brief* 2023, section 3):
  - VB was measured following ISO 8688-2 with a Keyence VHX-600 microscope at 100×, as the mean of the four cutting edges, with an uncertainty of "about 5 µm".
  - It was measured after every layer in the initial and final phases of tool life, and after every second layer in the linear phase.
  - All other runs were labelled by linear interpolation over cumulated contact time.
  - The first and last runs of each layer, runs disturbed by the mounting holes, and corrupt runs were discarded *after* labelling. A layer was 44 runs; 29 remain in the data.
- **What the data and its documentation contain:**
  - The dataset holds the 6,418 run files and `filelist.csv`, nothing else. The CSV repeats the filename labels.
  - The only HDF5 attributes in all 6,418 files are units.
  - The article publishes no list of measured runs, measured values or measurement times.
- **What the VB sequences show:**
  - Within every layer, VB is a straight line in contact time, up to integer rounding (largest deviation 0.77 µm over 222 layers). So slope changes happen only at layer boundaries.
  - In the linear phase, VB rises about 3 µm per layer, through about 4 integer values. The ratio between consecutive layer slopes varies from 0.56 to 1.97 (10th–90th percentile) through rounding alone, so a measured boundary cannot be told apart from an interpolated one. That is also the phase where only every second boundary was measured.
  - A measurement was taken *between* layers. The runs closest to it (the first and last run of each layer) were deleted, so no remaining run can be shown to carry a measured value.
- **Consequence:** layer boundaries are *possible* measurement points, not verified ones. Treating them as measurements would fabricate the subset, so E9 does not.
- Only the authors' raw measurement log would allow a real measured-only evaluation.

## 2. What E9 tests instead

### A. Label-uncertainty sensitivity (`machinaiq.analysis.label_robustness`)

- **Perturbation as an additive error field.**
  - Each tool gets anchors at its first run, at every layer boundary (midway between the last run of a layer and the first run of the next) and at its last run.
  - Each anchor gets an error ε. The error is linearly interpolated over contact time onto every run and added to the original label, which is how linear interpolation spreads errors in the measurements.
  - With ε = 0 the labels and metrics are exactly the originals, which is tested.
- **Two scenarios.** They are **sensitivity what-ifs, not a model of the microscope process**:
  - `anchor_noise`: an independent ε ~ N(0, σ²) at every anchor, with σ = 1, 2.5 and 5 µm. The article's "about 5 µm" is not defined as a standard deviation, so σ is scanned. Perturbing *every* boundary adds more noise than the real schedule implies, since in the linear phase only every second boundary was measured. The scenario is therefore deliberately pessimistic.
  - `tool_offset`: one constant ε ~ N(0, σ²) for all of a tool's labels, with σ = 2.5 and 5 µm. It stands in for a systematic bias in one tool's measurements, such as an edge-reading or calibration offset.
- **200 draws per scenario and σ** (1,000 label sets in total).
- **Identical observations.** Every draw is scored on the same runs, layers and folds as the original evaluation. The end-of-life set (layers labelled ≥ 100 µm) is fixed by the *original* labels.
- **The comparisons were fixed in `params.yaml` before E9 was run.** They are the conclusions stated in the E1, E2/E3 and E8 reports.

### B. Time-to-threshold

- **Definition:** the contact time at which a test tool's layer-mean VB first reaches 100 µm, interpolated between consecutive layers. It is computed for the labels and for each saved prediction set.
- **Error:** predicted minus label. **Negative means the prediction crosses early**, which is safe (an inspection comes too soon). **Positive means late**, which is unsafe.
- **Censoring:** if the prediction never reaches 100 µm, the tool is *censored*. Two columns are reported:
  - the mean over tools that cross;
  - a lower bound that counts each censored tool as late by at least the time from the label crossing to the tool's last run.
  - Censored tools are never treated as crossings: they have no predicted time and no error, and they are left out of the mean, the signed mean, the latest and earliest error, and `error_pct_life` in `threshold_crossing.csv`. They enter only the lower-bound column, at their smallest possible error.
- **Label uncertainty of the crossing:**
  - the duration of the layer around the crossing (mean 164 s), since a measurement brackets it within a layer or two;
  - the 5–95% spread of the label crossing under `anchor_noise` σ = 2.5 µm: 100–220 s depending on the tool.
- **What it changes and what it doesn't:** it tests a *decision* (when does a tool reach 100 µm?) rather than a pointwise error. It still relies on the same interpolated labels. It is less sensitive to how labels are shaped within a layer, but it is not independent of interpolation.

## 3. Results: label-uncertainty sensitivity

### Rankings

Kendall τ between the original model ranking (by fold-mean layer MAE) and the ranking under each label set:

| scenario | σ (µm) | protocol | models | best model (original) | best unchanged | τ mean | τ min |
|---|---|---|---|---|---|---|---|
| anchor_noise | 1.0 | LOTO | 18 | time_per_machine | 100% | 0.993 | 0.961 |
| anchor_noise | 2.5 | LOTO | 18 | time_per_machine | 100% | 0.980 | 0.948 |
| anchor_noise | 5.0 | LOTO | 18 | time_per_machine | 100% | 0.962 | 0.895 |
| tool_offset | 2.5 | LOTO | 18 | time_per_machine | 100% | 0.938 | 0.817 |
| tool_offset | 5.0 | LOTO | 18 | time_per_machine | 99.5% | 0.872 | 0.673 |
| anchor_noise | 1.0 | LOMO | 17 | random_forest / force | 100% | 1.000 | 0.985 |
| anchor_noise | 2.5 | LOMO | 17 | random_forest / force | 100% | 0.996 | 0.956 |
| anchor_noise | 5.0 | LOMO | 17 | random_forest / force | 100% | 0.987 | 0.941 |
| tool_offset | 2.5 | LOMO | 17 | random_forest / force | 99.5% | 0.965 | 0.868 |
| tool_offset | 5.0 | LOMO | 17 | random_forest / force | 80.5% | 0.931 | 0.809 |

### Pre-registered comparisons

These are the comparisons fixed before E9 ran. The flip rate is the share of draws in which the sign of the difference reverses.

| protocol | comparison | fold | metric | original difference (µm) | max flip rate | in scenario |
|---|---|---|---|---|---|---|
| LOTO | time_per_machine − RF force | mean | layer MAE | −2.55 | 0.5% | tool_offset 5 |
| LOTO | time_per_machine − RF force | mean | EOL MAE | −3.00 | 0% | — |
| LOTO | RF force − time_only | mean | layer MAE | −3.01 | 0% | — |
| LOTO | RF force − RF controller | mean | layer MAE | −1.75 | 1% | tool_offset 5 |
| LOTO | RF force − MLP force | mean | layer MAE | −3.36 | 0% | — |
| LOTO | RF force − CNN force | mean | layer MAE | −3.92 | 0% | — |
| LOMO | RF force − time_only | mean | layer MAE | −1.89 | 9% | tool_offset 5 |
| LOMO | RF force − time_only | mean | EOL MAE | −9.65 | 0% | — |
| LOMO | RF force − time_only | M1 | layer MAE | +0.68 | 8% | tool_offset 5 |
| LOMO | RF force − time_only | M1 | EOL MAE | −0.90 | 0% | — |
| LOMO | RF force − time_only | M2 | layer MAE | −17.54 | 0% | — |
| LOMO | RF force − time_only | M2 | EOL MAE | −14.52 | 0% | — |
| LOMO | RF force − time_only | M3 | layer MAE | +11.20 | 0% | — |
| LOMO | RF force − time_only | M3 | EOL MAE | −13.52 | 0% | — |
| LOMO | RF force − CNN force | mean / M1 / M2 / M3 | layer MAE | −3.18 / −7.60 / −8.11 / +6.17 | 0.5% / 0% / 0% / 1% | tool_offset 5 |
| LOMO | RF force − MLP force | mean | layer MAE | −5.36 | 0% | — |
| LOMO | RF force − RF controller | mean | layer MAE | −33.35 | 0% | — |
| LOMO | CNN force − time_only | mean | layer MAE | +1.30 | 26% | tool_offset 5 |
| LOMO | CNN force − time_only | mean | EOL MAE | −0.09 | 48.5% | tool_offset 5 |

The flip rates are 0% under `anchor_noise` at every σ, except two comparisons:

- **CNN force vs. time-only, unseen machine, end of life:** 14%, 38% and 42% at σ = 1, 2.5 and 5. This was already a tie (−0.09 µm).
- **RF force vs. time-only on M1:** 2% at σ = 5. It is a near-tie (+0.68 µm).

### How much the errors move

Fold-mean layer MAE (µm), original value and the 5–95% range under each scenario:

| protocol | model | original (rank) | anchor σ=2.5 | anchor σ=5 | offset σ=2.5 | offset σ=5 |
|---|---|---|---|---|---|---|
| LOTO | time_per_machine | 3.7 (1) | 3.8–4.2 | 4.3–5.1 | 3.5–5.3 | 4.2–6.9 |
| LOTO | RF force | 6.3 (2) | 6.3–6.8 | 6.6–7.5 | 5.9–7.6 | 6.2–9.3 |
| LOTO | MLP controller | 7.6 (6) | 7.5–8.0 | 7.8–8.6 | 7.1–8.9 | 7.2–10.4 |
| LOTO | time_only | 9.3 (12) | 9.1–9.6 | 9.3–10.3 | 8.7–10.7 | 8.6–12.0 |
| LOTO | CNN force | 10.2 (14) | 10.0–10.6 | 10.1–11.1 | 9.5–11.4 | 9.2–12.7 |
| LOMO | RF force | 12.5 (1) | 12.4–12.9 | 12.6–13.5 | 11.9–13.6 | 11.6–14.7 |
| LOMO | time_only | 14.4 (3) | 14.2–14.7 | 14.3–15.3 | 13.7–15.8 | 13.4–16.9 |
| LOMO | CNN both | 14.7 (4) | 14.6–15.1 | 14.6–15.5 | 14.2–15.5 | 14.1–16.8 |
| LOMO | CNN force | 15.7 (5) | 15.4–16.0 | 15.3–16.3 | 14.9–16.8 | 14.3–17.6 |
| LOMO | MLP force | 17.9 (8) | 17.7–18.2 | 17.7–18.7 | 17.2–19.0 | 16.5–20.1 |

Per held-out machine (layer MAE / EOL MAE, µm), `anchor_noise` σ = 5:

| model | M1 | M2 | M3 |
|---|---|---|---|
| RF force | 9.1 (8.8–10.4) / 19.6 (17.7–21.8) | 6.2 (6.2–7.6) / 12.3 (11.0–14.1) | 22.3 (21.4–23.4) / 12.4 (10.9–14.0) |
| time_only | 8.4 (8.2–9.9) / 20.5 (18.6–22.7) | 23.7 (23.2–24.6) / 26.8 (25.1–28.6) | 11.1 (10.8–12.5) / 25.9 (23.9–27.6) |
| CNN force | 16.7 (16.0–17.8) / 28.0 (26.1–30.1) | 14.3 (13.7–15.1) / 20.7 (19.1–22.5) | 16.1 (15.5–17.4) / 24.2 (22.4–25.9) |

## 4. Results: time-to-threshold (VB = 100 µm)

Mean absolute error in seconds of contact time (mean tool life: about 3,400 s on M1 and M3, 5,100 s on M2). The label crossing itself is uncertain by about 160 s (the layer bracket), or a 5–95% width of 100–220 s under `anchor_noise` σ = 2.5 µm.

| protocol | model | inputs | censored tools | mean abs error (s) | lower bound incl. censored (s) | mean signed (s) | latest (s) | earliest (s) |
|---|---|---|---|---|---|---|---|---|
| LOTO | time_per_machine | time+machine | 0 | **110** | 110 | +1 | +308 | −253 |
| LOTO | random_forest | both | 0 | 171 | 171 | −49 | +361 | −434 |
| LOTO | xgboost | force | 0 | 171 | 171 | −49 | +251 | −411 |
| LOTO | mlp | controller | 0 | 190 | 190 | −35 | +330 | −391 |
| LOTO | random_forest | force | 0 | 199 | 199 | −47 | +270 | −450 |
| LOTO | cnn | force | 0 | 279 | 279 | +63 | +845 | −786 |
| LOTO | random_forest | controller | 0 | 448 | 448 | −308 | +263 | −2,418 |
| LOTO | time_only | time | 0 | 651 | 651 | −279 | +461 | −1,437 |
| LOMO | random_forest | both | 0 | **483** | **483** | −399 | +379 | −731 |
| LOMO | cnn | force | 1 | 475 | 523 | +153 | +851 | −435 |
| LOMO | cnn | both | 0 | 536 | 536 | −106 | +865 | −678 |
| LOMO | xgboost | force | 0 | 573 | 573 | −454 | +320 | −1,906 |
| LOMO | random_forest | force | 0 | 632 | 632 | −302 | +663 | −1,804 |
| LOMO | time_only | time | 0 | 792 | 792 | −255 | +610 | −1,614 |
| LOMO | mlp | force | 1 | 818 | 789 | −744 | +241 | −2,186 |
| LOMO | random_forest | controller | 3 | 2,167 | 1,757 | −2,167 | −1,742 | −2,707 |

Per tool on an unseen machine (error in s; positive = late):

| model | T1 | T2 | T3 | T4 | T5 | T6 | T7 | T8 | T9 |
|---|---|---|---|---|---|---|---|---|---|
| RF force | +663 | +406 | +415 | −357 | −401 | −236 | −1,804 | −481 | −923 |
| RF both | −637 | −731 | −560 | −495 | −605 | −338 | −97 | +379 | −504 |
| time_only | +448 | +106 | +227 | −1,497 | −1,600 | −1,614 | +466 | +610 | +560 |
| CNN force | +851 | +523 | never | −386 | −435 | −353 | −112 | +320 | +816 |

## 5. Findings

1. **No headline conclusion depends on the label details within the tested range.**
   - Under independent label errors up to σ = 5 µm, the best model stays the best in every draw (time-per-machine on a known machine, Random Forest on force on an unseen one).
   - Every pre-registered comparison keeps its sign in every draw, except the two that were already ties.
   - The end-of-life advantage of force over time on unseen machines (−9.7 µm on average, and on each of M1, M2 and M3) never flips in any scenario.
2. **Time-per-machine's lead on a known machine is the result most affected, but it holds.**
   - Its MAE rises the most in relative terms: 3.7 → 4.3–5.1 µm under σ = 5 anchor noise, and up to 6.9 µm under a 5 µm per-tool offset.
   - The lead over Random Forest shrinks: the difference ranges from −2.9 to −1.1 µm under the strongest offset.
   - That fits the suspicion that part of its 3.7 µm comes from labels interpolated in time. Even so, it is ranked first in ≥ 99.5% of all draws.
3. **Systematic per-tool label errors matter more than random ones.**
   - A 5 µm offset per tool lowers τ to 0.67–0.81 in the worst draws, and makes RF force the best on unseen machines in only 80.5% of draws. CNN both takes over in 11% of draws, time-only in 8% and CNN force in 0.5%.
   - So the *unseen-machine* ranking between RF force (12.5), time-only (14.4) and CNN both (14.7) is less certain than the original single numbers suggest.
4. **Time-to-threshold confirms the known-machine result, and puts the unseen-machine result in decision terms.**
   - **Known machine:** time-per-machine crosses 100 µm within 110 s of the label on average, which is within the label's own uncertainty (about 100–220 s). The other sensor models are at 170–320 s, and the controller-only trees at about 450 s.
   - **Unseen machine:** every force-based or combined model and time-only is off by 480–790 s on average (censored tools counted at their lower bound), well beyond the label uncertainty. That is roughly 15–25% of a 3,400 s tool life. MLP on force + controller (1,368 s) and the controller-only models are far worse.
   - **The failure modes differ:**
     - Time-only calls the M2 tools 1,500–1,600 s early (safe but wasteful), and M1 and M3 up to 610 s late.
     - RF force is up to 663 s late on M1 and up to 1,804 s early on M3.
     - Random Forest and XGBoost on force + controller are late on only one tool each. RF both is late only on T8, by 379 s. Only the controller-only models and the training mean are never late, and they are useless (always far too early, or never crossing). On average, RF both gives the best threshold timing, but by layer MAE it is clearly worse than RF force in E1 (16.2 vs 12.5 µm).
   - So the choice of metric changes which unseen-machine model looks best. With 9 tools and about 160 s of label uncertainty, the differences of 50–150 s between the top sensor models are not resolvable.
5. **What does not change: controller-only models fail on unseen machines under every metric.** The tree and neural controller-only models are 1,300–2,300 s early on average. SVR on controller features is close on the six tools it crosses, but like every controller-only model it never reaches the threshold on any M3 tool.

## 6. Limitations

- **The perturbations are not the measurement process.** They are additive what-ifs on top of the existing labels. They test sensitivity to label *errors*, not whether the true wear between two measurements followed a straight line.
- **The smoothness of the interpolated labels within a segment cannot be removed without the raw measurements.** It favours smooth, time-based predictors, and E9 cannot measure that effect. Scoring at layer level (means over a layer's 29 runs) reduces it, but doesn't eliminate it.
- **`anchor_noise` perturbs every layer boundary,** including boundaries that were interpolated in the linear phase. It is pessimistic on purpose. `tool_offset` assumes a fully systematic error per tool. Reality is probably in between.
- **σ is scanned because "about 5 µm" is undefined.** The conclusions are reported for each σ, not for one assumed value.
- **The time-to-threshold metric uses interpolated labels too.** Its label uncertainty (the layer bracket and the perturbation spread) is given next to the errors. It rests on 9 tools per protocol. The threshold (100 µm) was fixed before running, to match the end-of-life definition used since E1.
- **Sample counts:**
  - LOTO: 9 folds, 222 layers in total, 9 tools for the threshold metric.
  - LOMO: 3 folds with 64 / 96 / 62 layers (16 / 19 / 19 at end of life), 9 tools.
  - Unseen-machine statements rest on three machines.
- **No retraining.** Models trained on perturbed labels might rank differently. E9 only tests evaluation sensitivity.

## 7. What this changes in the earlier reports

Nothing in E1–E3 is replaced. The E1–E3 numbers stand as reported, with three qualifications:
- the known-machine time result is partly label-dependent but robust in rank;
- the unseen-machine ranking among the top three models is uncertain under systematic label error;
- the choice of decision metric (time-to-threshold vs. layer MAE) changes which unseen-machine model looks best.
