# E7: What the Random Forest relies on, and why it over-estimates M3

Date: 2026-12-29. Reproduce with `dvc repro e7_explain e7_plots`. Numbers come from `reports/e7/*.csv`.

**This report describes how a fitted model uses its inputs. It is not a causal analysis.**
- A large attribution means the model's output moves with that input. It does not mean the signal causes wear, or that changing it would change wear.
- On an unseen machine, SHAP explains a wrong prediction as fluently as a right one.

## 1. What was explained, and how

- **Models.** The E1 Random Forest, the best sensor model in E1. Two input sets:
  - force only (22 features);
  - force + controller (40 features).
  - Both protocols: 9 unseen-tool folds and 3 unseen-machine folds, so 24 models in total.
- **Same models as E1, no retraining into E1.**
  - E1 kept predictions, not fitted models. So each model is refitted in memory with the E1 settings and seed.
  - The pipeline stops unless the refit reproduces the saved E1 test predictions to 1e-9 µm. The largest difference observed over all 24 refits is 6e-14 µm.
  - The layer MAE that the permutation test starts from matches `reports/e1/fold_metrics.csv` for all 24.
  - Nothing is written into E1.
- **SHAP.**
  - Method: exact TreeSHAP (`shap` 0.51, path-dependent, no background sample). It is computed on each fold's **held-out runs**, which are the predictions E1 scored.
  - Additivity is checked on every row: the base value plus the SHAP values must equal the prediction to 1e-6 µm.
  - Importance is the mean |SHAP| per feature, as a share of the total.
- **Feature families.** Means, RMS, medians and percentiles of one signal are near-duplicates, so the model can use any of them and SHAP splits credit between them arbitrarily. Conclusions are therefore drawn at family level. The six families, fixed in `params.yaml` before running:

  | family | features |
  |---|---|
  | force XY level | mean, std, rms, p05, p50, p95, log power of the XY force (7) |
  | force XY spectrum | tooth-pass harmonics 1–3, spindle-revolution and high-frequency shares (5) |
  | force Z level | mean, std, rms, p05, p50, p95 of the Z force (6) |
  | force shape | skewness and kurtosis of XY and Z force (4) |
  | spindle torque | 10 controller torque statistics |
  | contour deviation | 8 controller contour-deviation statistics |

  Family SHAP is the signed sum of its features' SHAP values on each run, so it stays additive. Its share is the mean of |family sum|.
- **Permutation importance (sanity check).**
  - The increase in layer MAE (the E1 primary metric) when a feature is shuffled across the held-out runs, averaged over 10 repeats.
  - It is also computed per family, with all of a family's columns shuffled with the same permutation. Shuffling one of several near-duplicate features barely hurts, because its twins still carry the information.
- **Stability.**
  - Spearman correlation and top-5 overlap (Jaccard) of the rankings between every pair of folds: 36 pairs for unseen tools, 3 for unseen machines.
  - Families use the top 2 instead of the top 5.
- **Held-out machine bias (matched-wear decomposition).** For each unseen-machine fold, the model is also explained on its training runs.
  - Layers of the held-out machine and of the training machines are compared within the same wear bins (layer-mean VB: 0–25, 25–50, …, 125–175 µm). Bins are weighted by the held-out machine's layers; all its layers fall in a bin.
  - Within a bin, the difference in mean prediction equals the sum of the families' differences in mean SHAP, because the base value is shared and SHAP is additive.
  - This says which inputs carry the extra prediction. The training layers are in-sample for the model: their predictions sit within 0.1 µm of their labels on average.
  - The raw feature shift is reported as well: (held-out mean − training mean) / training std, within each wear bin.

## 2. On a known machine, the model reads mostly the Z force level

Mean SHAP share per family (min–max over folds) and mean permutation increase in layer MAE (µm):

| family | force: unseen tool | force: unseen machine | force + ctrl: unseen tool | force + ctrl: unseen machine |
|---|---|---|---|---|
| force Z level | **0.62** (0.49–0.69), +12.0 | 0.49 (0.21–0.67), +7.6 | **0.59** (0.48–0.66), +11.0 | 0.34 (0.16–0.62), +5.6 |
| force XY level | 0.29 (0.22–0.41), +4.6 | 0.43 (0.24–0.69), +3.4 | 0.23 (0.18–0.34), +3.1 | 0.32 (0.17–0.57), +3.0 |
| force XY spectrum | 0.05 (0.03–0.08), +0.2 | 0.05 (0.02–0.08), −0.2 | 0.02 (0.01–0.06), −0.1 | 0.02 (0.01–0.03), 0.0 |
| force shape | 0.03 (0.02–0.04), +0.1 | 0.03 (0.02–0.07), 0.0 | 0.02 (0.01–0.02), 0.0 | 0.03 (0.01–0.06), −0.1 |
| spindle torque | — | — | 0.06 (0.03–0.11), +0.2 | 0.05 (0.01–0.09), +0.1 |
| contour deviation | — | — | 0.08 (0.05–0.11), +0.9 | 0.25 (0.04–0.51), 0.0 |

- **On an unseen tool, the explanation is the same for every tool.**
  - Z force level carries about 60% of the attributions. The mean and median of the Z force alone carry about 50%.
  - Shuffling the Z force level family raises the layer MAE by 11–12 µm. No other family comes close.
  - Family rankings agree between all 36 pairs of folds (Spearman 0.92 mean, 0.80 minimum, force model), and the top 2 families are always the same.
- **Adding controller features barely changes how force is used.**
  - The ranking of the 22 force features is nearly identical with or without controller features (Spearman 0.95 on unseen tools, 0.97 on unseen machines).
  - On unseen tools the controller families take 10–21% of the attributions. Their permutation effect is under 1 µm.
- **Physical plausibility, not proof.** A worn flank rubs the workpiece and raises the cutting forces, and the mean Z force follows that. This is consistent with what the model uses, but E7 cannot show that this is *why* the model works.

## 3. On an unseen machine, the explanation depends on which machine is held out

| held-out machine | force XY level | force Z level | contour deviation (force + ctrl) |
|---|---|---|---|
| M1 | 0.36 | 0.58 | **0.51** |
| M2 | 0.24 | 0.67 | 0.04 |
| M3 | **0.69** | 0.21 | 0.19 |

Shares are from the force model, except the contour deviation column (force + controller).

- **Rankings are less stable than on unseen tools:**
  - **Feature level:** Spearman 0.62 (force) and 0.54 (force + controller) between the 3 pairs of unseen-machine folds, against 0.87 and 0.86 between unseen tools. The top 5 overlap only 0.59 and 0.25 (Jaccard), against 0.75 and 0.70.
  - **Family level:** Spearman 0.73 (force model) and 0.41 (force + controller model).
- **Shares are computed on the held-out machine's runs.** A large share there means the held-out machine's values of that family move the prediction a lot. It usually happens when they lie outside what the model saw in training (section 4).

## 4. Why the force model over-estimates M3, and why controller features hurt M1

Prediction on the held-out machine minus prediction on the training machines, at matched wear (µm). The difference in mean label is under 0.4 µm in every case.

| held-out | inputs | bias on held-out machine | prediction gap | force XY level | force Z level | force XY spectrum | force shape | spindle torque | contour deviation |
|---|---|---|---|---|---|---|---|---|---|
| M1 | force | −7.5 | −7.3 | **−6.3** | −0.9 | −0.2 | 0.0 | — | — |
| M2 | force | +2.4 | +2.0 | +3.5 | −2.3 | −0.5 | +1.3 | — | — |
| M3 | force | **+20.0** | +20.4 | **+20.2** | −0.8 | +0.7 | +0.3 | — | — |
| M1 | force + ctrl | **+15.6** | +15.8 | −7.9 | −1.1 | −0.5 | +0.1 | +0.3 | **+24.8** |
| M2 | force + ctrl | +5.6 | +5.3 | +3.0 | −1.8 | −0.6 | +1.6 | +3.2 | −0.2 |
| M3 | force + ctrl | +7.7 | +8.0 | +15.4 | −0.3 | +0.2 | +0.1 | −1.5 | −5.9 |

- **M3's over-estimation is carried almost entirely by the XY force level** (+20.2 of +20.4 µm).
  - At the same wear, M3's XY force features are well above M1 and M2's: std +3.9, p95 +3.2, rms +2.5 and log power +2.6 training standard deviations. The model reads that as more wear.
  - Z force level, the family it relies on most elsewhere, contributes almost nothing to the gap (−0.8 µm). M3's Z force is close to the training machines at the same wear (within ±0.4 SD).
  - **The gap is largest on a new tool** and shrinks as the tool wears:

    | wear bin (µm) | 0–25 | 25–50 | 50–75 | 75–100 | 100–125 | 125–175 |
    |---|---|---|---|---|---|---|
    | gap (µm) | +42.5 | +34.0 | +29.4 | +17.8 | +10.0 | −1.9 |

    So M3's force level is offset at low wear, not scaled with wear.
  - **What E7 cannot say: why M3's XY forces are higher at equal wear.** The dataset records no explanation. Possible reasons include machine dynamics, spindle or fixture stiffness, dynamometer mounting or calibration, and the workpiece. None of these can be tested with this data.
  - Two of M3's spectral features are also far off (tooth-pass harmonic 3 +8.9 SD, high-frequency share +7.3 SD). The model gives them little weight, so they contribute little.
- **Adding controller features makes M1 worse, through the contour deviation.**
  - M1's contour-deviation statistics sit 6–13 SD above M2 and M3's at the same wear (p95 +13.1, rms +11.8, std +9.1). The model trained on M2 and M3 attributes +24.8 µm to them.
  - This turns a −7.5 µm under-estimate (force) into a +15.6 µm over-estimate, and raises M1's layer MAE from 9.1 to 20.8 µm.
  - That is the mechanism behind the E1 finding that controller features hurt on an unseen machine. Contour deviation is a machine-specific controller signal, and it does not transfer.
- **On M3, force + controller looks better, but only through offsetting errors.**
  - Its bias is +7.7 instead of +20.0 µm. The XY force level still pushes predictions up (+15.4 µm), and contour deviation and spindle torque pull them back down (−5.9 and −1.5 µm), because M3's controller statistics are lower than M1 and M2's.
  - This is two machine-specific shifts partly cancelling, not a better reading of wear. The gap swings from +38 µm on a new tool to −31 µm at end of life.

## 5. SHAP vs. permutation importance

Spearman correlation between SHAP share and permutation increase, per fold (mean, min–max):

| level | force: unseen tool | force: unseen machine | force + ctrl: unseen tool | force + ctrl: unseen machine |
|---|---|---|---|---|
| family | 0.89 (0.80–1.00) | 0.93 (0.80–1.00) | 0.76 (0.49–0.94) | 0.52 (0.31–0.89) |
| feature | 0.49 (0.12–0.81) | 0.36 (0.11–0.49) | 0.31 (−0.48–0.75) | 0.26 (−0.24–0.51) |

- **The two methods agree on families, not on single features.** That is expected with near-duplicate features: a duplicate gets SHAP credit, but shuffling it costs nothing while its twins remain.
- **Feature-level permutation rankings barely repeat across folds** (mean Spearman −0.11 to 0.32). Single-feature rankings, by either method, are therefore not reported as findings.
- **The two methods measure different things.** SHAP measures how much the output moves. Permutation measures how much the error depends on an input. That is why contour deviation gets 25% of the SHAP share on unseen machines but a permutation increase of 0.0 µm on average:
  - shuffling it helps on M2 (−0.87 µm);
  - it hurts slightly on M3 (+0.88 µm);
  - on M1 it is neutral (0.00 µm), because shuffling within M1 keeps its values high, so the offset remains.
- **Shuffling some features *reduces* the error on an unseen machine.** The model uses them in a way that does not transfer:
  - on M2, XY force mean (−0.96 µm with controller, −0.43 µm force only) and two contour-deviation statistics;
  - on M3, tooth-pass harmonic 2 (−0.80 µm).

## 6. Findings

1. **Known machine:** the Random Forest relies mainly on the Z force level, the same way for every held-out tool. Controller inputs add little.
2. **Unseen machine:** the explanation changes with the machine, because each machine shifts some inputs at the same wear. The model then reads that shift as wear.
3. **M3 over-estimation:** the XY force level accounts for +20.2 of the +20.4 µm gap. M3's XY forces are 2.5–4 SD higher at the same wear, mostly on new tools. Why they are higher is not identifiable here.
4. **Controller features on an unseen machine:** M1's contour deviation (6–13 SD off) turns a −7.5 µm bias into +15.6 µm. On M3 they partly cancel the force offset, so their apparent help there is accidental.
5. **For the platform:**
   - Explanations should be shown at family level, next to a check of whether the inputs lie inside the training range at the same wear.
   - The E6 novelty score is a coarser version of that check; family-level feature shift would say *which* signal is out of range.
   - A large attribution on an out-of-range input is a warning sign, not a reason to trust the prediction.

## 7. Limitations

- **Not causal.** SHAP describes the model; it says nothing about the process. Correlated features share credit arbitrarily, which is why only families are interpreted.
- **Path-dependent TreeSHAP** uses the trees' own training proportions. Interventional SHAP with a background sample could split credit differently between correlated features. The family-level conclusions are expected to be less sensitive to that choice, but it was not tested.
- **Three machines.** Every unseen-machine statement rests on one fold per machine, so the family shares there are three observations, not a distribution.
- **In-sample reference.** The matched-wear comparison uses the training machines' runs, which are in-sample for the model. It explains the prediction *gap*. It does not estimate how a model would behave on a fourth machine.
- **Labels.** Matching by wear uses the interpolated labels; E9 shows the conclusions are robust to label errors of this size, not that the labels are exact.
- **Scope.** Only the Random Forest is explained, on the E1 features. E7 does not explain the MLP, the CNN or XGBoost.
