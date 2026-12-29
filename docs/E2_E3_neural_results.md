# E2 and E3: neural networks under grouped validation

Date: 2026-12-29. Reproduce with `dvc repro` (stages `e2_mlp`, `windows`, `e3_cnn`, `e3_patience_check`). The numbers below come from `reports/e2/`, `reports/e3/` and `reports/e1/fold_metrics.csv`, tabulated by a script, not retyped. Runs are logged to MLflow (experiments `E2_mlp` and `E3_cnn`).

The set-up, metrics and protocols are the same as in [E1](E1_classical_results.md): layer-level MAE in µm, end-of-life (EOL) MAE on layers labelled ≥ 100 µm, bias = prediction − label, leave-one-tool-out (LOTO, 9 folds) and leave-one-machine-out (LOMO, 3 folds). The reference rows (time baselines, Random Forest on force features) are copied from E1.

## Question

Does a neural network, either on the same 40 engineered features as E1 (E2) or directly on raw signal windows (E3), predict wear better than E1's best model, and in particular does it transfer better to an unseen machine?

## Set-up

- **E2, MLP:**
  - Inputs: the E1 features (force, controller-only or both), standardized on the training tools.
  - Network: 2 hidden layers (128, 64), ReLU, dropout 0.1.
  - Ensemble: 5 seeds, predictions averaged.
- **E3, 1D CNN:**
  - **Force windows:** 8 per run from the steady part of the cut. Fxy magnitude and Fz, decimated from 25 kHz to 5 kHz with a zero-phase FIR filter, which keeps the 531 Hz tooth-pass frequency and its first harmonics. Each window is 1,000 samples (0.2 s).
  - **Controller windows:** 3 per run, |spindle torque| and XY position-deviation magnitude, 512 samples each (about 1 s at 500 Hz).
  - **Architecture:** one convolution branch per signal source (four Conv1d k7 + BatchNorm + ReLU + MaxPool blocks, widths 16/32/64/64, then mean and max pooling over time). Branches are concatenated for "both", followed by a small regression head.
  - **Aggregation:** a run's prediction is the mean of its window predictions. Windows never cross runs or folds.
- **Training (both):**
  - Loss: Huber on wear/100, optimizer AdamW, batch size 256.
  - **Early stopping on an inner validation tool:** one training tool, rotated deterministically between folds, is held out from training. The weights with the lowest MAE on that tool are kept. The test tool or test machine never influences training or stopping.
  - Hyperparameters are fixed in `params.yaml`, with no tuning.
- **Compute:** RTX 2060. The full E3 run took about 15 minutes (36 fits).

## Results

### Leave-one-tool-out (9 folds, known machine)

| model | inputs | layer MAE mean | std | worst fold | mean abs bias | EOL MAE | folds beating time ref |
|---|---|---|---|---|---|---|---|
| time_per_machine | time+machine | 3.7 | 1.6 | 7.2 | 2.8 | 5.5 | 0 |
| random_forest (E1) | force | 6.3 | 3.7 | 14.7 | 4.0 | 8.5 | 1 |
| mlp | controller | 7.6 | 3.3 | 11.8 | 4.7 | 10.6 | 0 |
| cnn | controller | 8.4 | 4.3 | 16.5 | 6.4 | 10.6 | 0 |
| cnn | both | 8.8 | 5.2 | 16.9 | 6.3 | 14.7 | 2 |
| time_only | time | 9.3 | 2.6 | 12.3 | 8.1 | 14.4 | 1 |
| mlp | force | 9.6 | 5.9 | 19.1 | 4.7 | 12.9 | 0 |
| cnn | force | 10.2 | 6.2 | 22.6 | 8.2 | 16.1 | 0 |
| mlp | both | 10.3 | 6.0 | 18.6 | 5.3 | 12.0 | 0 |

Per tool (layer MAE, µm):

| model | inputs | T1 | T2 | T3 | T4 | T5 | T6 | T7 | T8 | T9 |
|---|---|---|---|---|---|---|---|---|---|---|
| time_per_machine | time+machine | 7.2 | 4.8 | 4.1 | 2.4 | 2.1 | 2.6 | 3.3 | 4.4 | 2.4 |
| random_forest | force | 8.6 | 5.3 | 5.1 | 2.7 | 4.9 | 2.2 | 14.7 | 6.6 | 6.3 |
| mlp | controller | 9.7 | 5.5 | 10.6 | 3.8 | 4.1 | 4.0 | 11.4 | 11.8 | 7.5 |
| mlp | force | 9.3 | 7.4 | 7.5 | 3.3 | 5.3 | 3.2 | 19.1 | 15.0 | 16.5 |
| cnn | controller | 14.1 | 7.6 | 16.5 | 3.7 | 4.1 | 5.7 | 7.3 | 8.9 | 7.7 |
| cnn | both | 7.2 | 7.4 | 3.7 | 2.2 | 6.2 | 6.5 | 15.7 | 13.1 | 16.9 |
| cnn | force | 8.6 | 6.0 | 6.3 | 5.4 | 7.6 | 5.7 | 18.3 | 11.2 | 22.6 |

### Leave-one-machine-out (3 folds, unseen machine)

| model | inputs | layer MAE mean | std | worst fold | mean abs bias | EOL MAE | folds beating time ref |
|---|---|---|---|---|---|---|---|
| random_forest (E1) | force | 12.5 | 8.6 | 22.3 | 9.9 | 14.8 | 1 |
| time_only | time | 14.4 | 8.2 | 23.7 | 13.6 | 24.4 | 0 |
| cnn | both | 14.8 | 3.6 | 17.2 | 6.7 | 23.9 | 1 |
| cnn | force | 15.7 | 1.3 | 16.7 | 8.4 | 24.3 | 1 |
| mlp | force | 17.9 | 6.2 | 24.9 | 15.0 | 22.5 | 1 |
| mlp | both | 25.6 | 10.4 | 32.6 | 16.6 | 23.9 | 1 |
| cnn | controller | 37.8 | 13.8 | 50.4 | 36.7 | 45.4 | 1 |
| mlp | controller | 43.5 | 42.0 | 90.4 | 41.9 | 34.9 | 1 |

Per held-out machine (µm):

| model | inputs | MAE M1 | MAE M2 | MAE M3 | bias M1 | bias M2 | bias M3 | EOL MAE M1 | EOL MAE M2 | EOL MAE M3 |
|---|---|---|---|---|---|---|---|---|---|---|
| time_only | time | 8.4 | 23.7 | 11.1 | −7.6 | +23.2 | −10.1 | 20.5 | 26.8 | 25.9 |
| random_forest | force | 9.1 | 6.2 | 22.3 | −7.5 | +2.4 | +20.0 | 19.6 | 12.3 | 12.4 |
| mlp | force | 15.4 | 13.3 | 24.9 | −13.9 | +9.9 | +21.3 | 22.9 | 31.9 | 12.8 |
| mlp | both | 32.6 | 13.6 | 30.4 | +32.3 | +2.6 | +14.8 | 17.1 | 27.0 | 27.8 |
| mlp | controller | 90.4 | 9.5 | 30.7 | +90.4 | −7.9 | −27.2 | 36.3 | 6.9 | 61.4 |
| cnn | force | 16.7 | 14.3 | 16.1 | −16.7 | −3.3 | −5.4 | 28.0 | 20.7 | 24.2 |
| cnn | both | 10.6 | 17.2 | 16.4 | +3.7 | +1.8 | −14.5 | 11.0 | 29.7 | 30.9 |
| cnn | controller | 40.2 | 23.0 | 50.3 | +39.8 | −20.0 | −50.3 | 18.3 | 43.8 | 74.0 |

### Sensitivity check: early-stopping patience (LOMO only)

10 of the 36 E3 fits stopped after 7 epochs with patience 6, which means the best inner-validation epoch was the first. To check that the CNN was not simply undertrained, LOMO was rerun with patience 20. This check is reported only. It was not used to choose the E3 configuration, because that would let the held-out machines influence model selection.

| inputs | patience | MAE M1 | MAE M2 | MAE M3 | mean | EOL MAE mean | epochs (mean) |
|---|---|---|---|---|---|---|---|
| force | 6 | 16.7 | 14.3 | 16.1 | 15.7 | 24.3 | 10 |
| force | 20 | 17.4 | 8.0 | 16.1 | 13.8 | 22.3 | 28 |
| both | 6 | 10.6 | 17.2 | 16.4 | 14.7 | 23.9 | 12 |
| both | 20 | 10.6 | 17.5 | 16.3 | 14.8 | 23.4 | 26 |
| controller | 6 | 40.2 | 23.0 | 50.3 | 37.8 | 45.4 | 12 |
| controller | 20 | 40.2 | 20.1 | 50.0 | 36.7 | 44.1 | 29 |

Longer patience changes little: the inner validation tool still prefers early epochs in most folds. Only force on M2 improves (14.3 → 8.0 µm). The conclusions below hold with either setting.

## Findings

1. **Neither network beats E1's Random Forest on force features**, on a known machine (LOTO 6.3 µm vs. at best 7.6) or on an unseen one (LOMO 12.5 µm vs. at best 14.8). On a known machine, time-per-machine (3.7 µm) is still the best predictor by a wide margin.
2. **The CNN is more even across unseen machines, but not better on average.**
   - CNN force: 16.7 / 14.3 / 16.1 µm on M1 / M2 / M3 (standard deviation 1.3 µm).
   - Random Forest: 9.1 / 6.2 / 22.3 µm, which does much better on M1 and M2 but overestimates M3 by +20 µm.
   - The CNN's worst machine (16.7 µm) is better than the worst for Random Forest (22.3) or time-only (23.7). For a deployment where the worst case matters, that is a real but modest advantage. With three folds it is not a statistically established one.
3. **At end of life on an unseen machine, the networks lose the advantage that force features gave in E1.**
   - Random Forest, force: 14.8 µm EOL MAE, better than time-only (24.4) on all three machines.
   - Networks: 22–24 µm on force or both, about the same as time-only. The CNN on force underestimates M1 by 16.7 µm, i.e. it would report a worn tool as healthier than it is.
4. **Controller-only signals still do not transfer across machines**, whatever the model: 37.8 µm (CNN) and 43.5 µm (MLP), with biases up to +90 µm (MLP on M1). Within a known machine they are competitive: the controller-only MLP (7.6 µm) is the best of the neural models on LOTO, and better than E1's controller-only trees (8.0–8.6 µm). This supports a sensor-efficiency use **with per-machine calibration**, which E8 will test, not as a drop-in cross-machine model.
5. **Raw windows did not reveal information the 40 features missed.** In other words, the bottleneck is the shift between machines, not the model's capacity. The same pattern appears on LOTO, where tools T7–T9 (M3, with the rotated XY frame) are the hardest for every sensor model.

## Threats to validity

- **Three LOMO folds.** Every cross-machine claim rests on three numbers. The differences between the CNN and Random Forest are within the range one machine can swing.
- **No hyperparameter search.** A tuned network could do better. Tuning would need nested grouped validation (an inner LOMO on two machines), which is not reliable with only three machines.
- **Early stopping on one inner tool.** The inner validation tool is a noisy signal: it often prefers the first epoch. A different rotation would change some fold results by a few µm.
- **GPU non-determinism.** Seeds are fixed, including the initial weights, and CPU training is bit-reproducible (tested). On the GPU, cuDNN benchmark mode can choose different convolution algorithms between runs, so repeated GPU runs differ slightly. The fold-level differences between models discussed above are larger than that noise, but individual numbers can move.
- **Labels are interpolated between measurements**, as in E1. That favours smooth, time-like predictors on LOTO.
- **The windows cover only part of each run.** There are 8 force windows of 0.2 s from the steady cut, about 1.6 s of the ~4.5 s recording. Longer or more windows were not tested.

## Engineering notes

- **cuDNN memory blow-up:** with cuDNN's default heuristic, the Conv1d backward pass at batch 256 needed a 12.7 GB workspace on the 6 GB RTX 2060. It spilled into system memory and took 3.8 s per step. Benchmark mode (`torch.backends.cudnn.benchmark = True`) picks an algorithm that fits: 11 ms per step and about 400 MB peak.
- **Initial weights were unseeded** in the first version: models were built before the seed was set. Seeding now happens before construction, and a CPU reproducibility test guards it. All results above come from the corrected run.

## Next

- **E6:** unfamiliar-machine detection. Does a warning fire on the LOMO folds where the error is large (Random Forest on M3, time-only on M2)?
- **E8:** early-run recalibration. Can a few measured layers on a new machine remove the per-machine bias that dominates the LOMO errors, in particular for controller-only signals?
