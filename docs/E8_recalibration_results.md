# E8: Early-run recalibration on a new machine

Date: 2026-12-29. Reproduce with `dvc repro` (stages `e8_recalibration`, `e8_plots`). The numbers come from `reports/e8/summary.csv` and `reports/e8/case_metrics.csv`. Runs are logged to MLflow (experiment `E8_recalibration`).

## Question

E1–E3: no model transfers reliably to an unseen machine. E6: MachinaIQ can at least tell that a machine is new. The practical next step is that the engineer measures flank wear on the new machine's first tool. **How many measurements does it take before the predictions for the machine's other tools become trustworthy, and which correction should use them?**

## Set-up

- **Scenario (leave-one-machine-out):**
  - A model trained on two machines meets the third.
  - On one tool of the new machine (the *calibration tool*), the first *n* layers are measured: n = 1, 2, 4, 8, 12, 16, 20 or all.
  - The correction is scored on the machine's **other two tools**, which no step has seen.
  - Each of the machine's three tools takes a turn as the calibration tool, so there are 9 cases per configuration (3 machines × 3 tools).
  - The values 12, 16 and 20 were added after the first run, which used 1, 2, 4, 8 and all. They add resolution to the curve and don't change any other setting.
- **Base predictions** are the E1 and E3 leave-one-machine-out predictions, not retrained:
  - Random Forest on force features and on controller features;
  - time-only (wear vs. contact time, pooled over the two training machines);
  - the CNN on force windows.
- **Corrections** (`src/machinaiq/models/recalibration.py`), fitted at layer level on the calibration layers:
  - **offset:** add the mean residual.
  - **linear:** `a + b·prediction`, with the slope clipped to [0.5, 2]. With fewer than 4 layers it falls back to the offset.
  - **time curve of the calibration tool:** isotonic wear(contact time) from the calibration layers alone, ignoring the base model. Beyond the measured range it stays flat. This is the "just measure one tool and go by time" reference.
- **Metric:** layer MAE on the evaluation tools, plus end-of-life (EOL) MAE on layers labelled ≥ 100 µm.

## Results

Layer MAE on the other tools of the new machine (µm, mean over 9 cases). Below the number of layers is the mean VB that the calibration tool had reached by its last measured layer.

| base | correction | 0 | 1 | 2 | 4 | 8 | 12 | 16 | 20 | all |
|---|---|---|---|---|---|---|---|---|---|---|
| *mean VB reached (µm)* | | | *22* | *44* | *53* | *63* | *76* | *94* | *118* | *147* |
| Random Forest, force | offset | 12.5 | 19.0 | 14.6 | 12.8 | 11.7 | 10.9 | 10.5 | 10.3 | 10.0 |
| Random Forest, force | linear | 12.5 | 19.0 | 14.6 | 22.6 | 12.3 | 11.0 | 11.7 | 10.8 | 10.5 |
| Random Forest, controller | offset | 45.9 | 49.0 | 38.2 | 30.1 | 24.0 | 20.2 | 18.1 | 17.2 | 17.2 |
| Random Forest, controller | linear | 45.9 | 49.0 | 38.2 | 32.0 | 22.4 | 17.3 | 16.9 | 15.6 | 15.6 |
| CNN, force | offset | 15.7 | 22.5 | 19.3 | 16.9 | 14.2 | 13.7 | 13.8 | 14.1 | 14.4 |
| time-only (known machines) | offset | 14.4 | 14.9 | 14.9 | 14.9 | 14.0 | 12.8 | 12.2 | 11.7 | 11.9 |
| time-only (known machines) | linear | 14.4 | 14.9 | 14.9 | 15.7 | 11.5 | **8.4** | **8.0** | **7.0** | 6.9 |
| time curve of the calibration tool | — | — | 59.8 | 39.0 | 31.2 | 23.9 | 17.0 | 10.5 | 7.0 | **4.3** |

End-of-life layer MAE, same cases:

| base | correction | 0 | 1 | 4 | 8 | 12 | 16 | 20 | all |
|---|---|---|---|---|---|---|---|---|---|
| Random Forest, force | offset | 14.8 | 28.3 | 20.3 | 18.9 | 18.0 | 17.3 | 15.9 | 15.2 |
| time-only (known machines) | linear | 24.4 | 25.0 | 24.5 | 17.4 | 14.6 | 14.2 | 13.8 | 12.2 |
| time curve of the calibration tool | — | — | 101.7 | 70.8 | 60.3 | 47.4 | 30.0 | 18.2 | **6.2** |

Per new machine (layer MAE, µm; bias in brackets):

| configuration | M1 | M2 | M3 |
|---|---|---|---|
| Random Forest force, no correction | 9.1 (−7.5) | 6.2 (+2.4) | 22.3 (+20.0) |
| Random Forest force + offset, 12 layers | 8.0 (−3.8) | 7.3 (+1.5) | 17.5 (−8.5) |
| time-only, no correction | 8.4 (−7.6) | 23.7 (+23.2) | 11.1 (−10.1) |
| time-only + linear, 12 layers | 6.7 (−1.5) | 10.2 (+5.2) | 8.3 (−5.8) |
| time curve of the calibration tool, whole tool | 6.1 (−0.1) | 2.7 (0.0) | 4.0 (+0.2) |

![Layer MAE on the new machine's other tools vs. the number of measured layers](../reports/e8/recalibration_curve.png)

## Findings

1. **A few early measurements do not fix a new machine. They make the sensor models worse.**
   - With one measured layer, an offset raises the Random Forest (force) error from 12.5 to 19.0 µm. Up to 8 layers (VB ≈ 63 µm), no correction is clearly better than none: the best is 11.5 µm (time-only + linear, 8 layers) against 12.5.
   - The reason: the error on a new machine is **not a constant offset**. It depends on the wear level. On M3, Random Forest overestimates by up to 60 µm at the start of tool life and by almost nothing at the end (see the [E6 figure](../reports/e6/lomo_unfamiliarity.png)). A correction learned on early layers is the wrong correction later.
2. **Rescaling the known machines' time curve is the best use of a partial measurement.**
   - Once the first tool has been measured to about 75 µm (12 layers), the time-only model with a linear correction reaches 8.4 µm. That's better than any uncorrected model (12.5 µm at best).
   - It fixes M2 (23.7 → 10.2 µm), whose tools last about 50% longer: the slope rescales the time axis.
   - It needs no sensor at all.
3. **One fully measured tool beats everything.** A time curve from the calibration tool alone gives 4.3 µm on the machine's other tools (6.2 µm at end of life). That is close to E1's time-per-machine result on known machines (3.7 µm), and better than any sensor model in E1–E3 under any protocol. The catch is cost: it takes one complete tool life with about 20–30 microscope measurements. A partial curve is useless, because it cannot extrapolate (59.8 µm after one layer).
4. **The sensor models barely benefit from recalibration.**
   - Random Forest on force improves from 12.5 to about 10 µm, but M3 stays at 16–17 µm whatever is measured.
   - The CNN does not improve.
   - Controller-only models improve the most, from 45.9 to 15.6 µm with a whole tool measured. That's still worse than time alone.
   - Their machine-specific errors have a shape that a one- or two-parameter correction cannot remove.
5. **The practical answer for a new machine.** Under this dataset's conditions (one constant process per machine, identical tools), the reliable route to good wear estimates on a new machine is a **measured tool-life curve**, not a sensor model. Before that curve exists, rescale the known machines' time curve with the measurements gathered so far, once VB has reached about 75 µm. Sensor-based predictions stay useful as a secondary signal, in particular at end of life, where Random Forest on force (14.8 µm with no correction) is as good as anything short of a complete curve.

## Threats to validity

- **Labels are interpolated over contact time** between measurements (E0). Time-based methods predict exactly the quantity used to make the labels, so their advantage is partly built into the labels. With raw microscope readings (±5 µm), every MAE would rise, and the time-based ones probably the most.
- **One process per machine.** All tools on a machine ran the same cutting parameters. A time curve only transfers between tools under the same process. With varying feeds, speeds or materials, the sensor models would have more to offer, and this dataset cannot test that.
- **The calibration layers are taken in order, as an engineer would**, but not all of them are real measurements. The files do not flag which ones are (E0). The early phase was measured after every layer, the linear phase after every second layer.
- **Three machines, 9 cases**, and the cases of one machine share its two evaluation tools. Differences of 1–2 µm between configurations are not meaningful.
- **The values 12, 16 and 20 were added after the first run.** They only add points to the curve: no method or setting was changed after seeing results.

## What this means for the platform

- When a machine is flagged as new (E6), MachinaIQ asks for VB measurements on the first tool. It shows how much of the tool life has been measured, and which estimate is currently the most trustworthy:
  - the uncorrected sensor model (Random Forest, force) before VB ≈ 75 µm;
  - the rescaled time curve after that;
  - the tool's own time curve once a full tool life is measured.
- No correction is applied from one or two early measurements, because E8 shows that it makes the estimates worse.
