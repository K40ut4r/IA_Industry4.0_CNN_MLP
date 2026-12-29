# E5: Which sensor configuration to deploy?

Date: 2026-12-29. Reproduce with `dvc repro e5_sensor_comparison e5_plots`. Numbers come from `reports/e5/*.csv`.

**Question:** which sensor configuration gives the best balance of wear-estimation accuracy, cross-machine generalisation and deployment practicality?

**E5 trains nothing.** It consolidates the saved results of:
- E1: Random Forest, XGBoost, SVR;
- E2: MLP;
- E3: CNN;
- E9: label robustness and time to reach 100 µm;
- E6: unfamiliar-machine detection.

The ranking criteria were fixed in `params.yaml` before the stage was run.

## 1. The three configurations

| configuration | inputs | hardware on the machine | sampling | notes |
|---|---|---|---|---|
| **force** | 22 features from the X, Y, Z cutting force (XY as a rotation-invariant magnitude) | a 3-axis table dynamometer under the workpiece: an external sensor | 25 kHz | The same sensor on all three machines. It must be mounted in the work area and is not part of a standard machine. |
| **controller** | 18 features from spindle torque and XY position-control deviation | nothing added: the CNC's own drive data | 500 Hz | These are the only channels common to the Sinumerik (M1, M2) and Heidenhain (M3) controllers. M2 was recorded with its anti-alias filter off (E4: a minor effect). |
| **force + controller** | all 40 | both acquisition chains | 25 kHz + 500 Hz | The two are aligned only to about 100 ms, so they are fused per run. |

- **Feature count.** 41 features are computed per run, but the 41st (tooth-pass frequency) is 531 Hz on every run and is never used. The E1 and E2/E3 reports said "41 features"; they now say 40 used.
- **The CNN uses raw signal windows, not these features.** For the CNN, "force" and "controller" mean the signal source.
- **MLP and CNN train on one tool fewer than the others.** One training tool is held out for early stopping:
  - unseen machine: 3,554 instead of 4,279 training runs (83%);
  - unseen tool: 4,992 instead of 5,705 (87.5%).

  Their results are therefore not a strictly equal comparison with RF, XGBoost and SVR.

## 2. Accuracy by configuration

Layer MAE in µm: mean over folds (worst fold), with end-of-life MAE.

| model | force | controller | force + controller |
|---|---|---|---|
| **Unseen tool, known machine (9 folds)** | | | |
| Random Forest | **6.3** (14.7) · EOL 8.5 | 8.0 (18.3) · EOL 9.7 | 6.3 (13.0) · EOL 8.7 |
| XGBoost | 6.7 (15.1) · EOL 9.4 | 8.6 (18.7) · EOL 10.6 | 6.9 (13.9) · EOL 9.1 |
| SVR | 10.6 (22.6) · EOL 15.8 | 8.3 (13.6) · EOL 11.6 | 10.2 (19.7) · EOL 15.8 |
| MLP* | 9.6 (19.1) · EOL 12.9 | 7.6 (11.8) · EOL 10.5 | 10.3 (18.6) · EOL 12.0 |
| CNN* | 10.2 (22.6) · EOL 16.1 | 8.4 (16.5) · EOL 10.6 | 8.8 (16.9) · EOL 14.7 |
| *time per machine, no sensor* | *3.7 (7.2) · EOL 5.5* | | |
| **Unseen machine (3 folds)** | | | |
| Random Forest | **12.5** (22.3) · EOL 14.8 | 45.9 (59.0) · EOL 34.4 | 16.3 (20.8) · EOL 15.9 |
| XGBoost | 13.6 (24.8) · EOL 15.9 | 43.4 (55.1) · EOL 35.7 | 19.0 (25.2) · EOL **14.6** |
| SVR | 15.9 (21.1) · EOL 21.4 | 23.1 (26.6) · EOL 27.1 | 20.1 (24.2) · EOL 23.4 |
| MLP* | 17.9 (24.9) · EOL 22.5 | 43.5 (90.4) · EOL 34.9 | 25.6 (32.6) · EOL 23.9 |
| CNN* | 15.7 (**16.7**) · EOL 24.3 | 37.8 (50.3) · EOL 45.4 | 14.7 (17.2) · EOL 23.9 |
| *time only, no sensor* | *14.4 (23.7) · EOL 24.4* | | |

\*Trained on one tool fewer.

![sensor configurations](../reports/e5/sensor_configurations.png)

## 3. Same model, same fold: what changes when the inputs change

Difference in layer MAE (µm, negative = the first configuration is better), mean over folds, with the number of folds it wins:

| model | force − controller (unseen tool) | force − both (unseen tool) | force − controller (unseen machine) | force − both (unseen machine) |
|---|---|---|---|---|
| Random Forest | −1.8 (6 of 9) | −0.05 (2 of 9) | −33.3 (3 of 3) | −3.7 (2 of 3) |
| XGBoost | −1.9 (6 of 9) | −0.2 (4 of 9) | −29.8 (3 of 3) | −5.4 (2 of 3) |
| SVR | +2.3 (5 of 9) | +0.3 (4 of 9) | −7.2 (3 of 3) | −4.2 (3 of 3) |
| MLP* | +2.0 (4 of 9) | −0.7 (5 of 9) | −25.7 (2 of 3) | −7.7 (3 of 3) |
| CNN* | +1.8 (4 of 9) | +1.4 (3 of 9) | −22.1 (3 of 3) | +0.9 (2 of 3) |

The last column is a mean difference, and folds won can disagree with its sign: for the CNN, force is worse on average (+0.9) yet wins 2 of the 3 machines.

**Under E9's label perturbations** (anchor noise σ 1–5 µm and per-tool offsets σ 2.5–5 µm), the largest share of draws in which the comparison changes sign:

| model | force vs controller, unseen tool | force vs both, unseen tool | force vs controller, unseen machine | force vs both, unseen machine |
|---|---|---|---|---|
| Random Forest | 1.0% | **39.5%** | 0% | 0.5% |
| XGBoost | 0.5% | 30.5% | 0% | 0% |
| SVR | 0% | 20.0% | 0% | 0% |
| MLP* | 0% | 10.5% | 0% | 0% |
| CNN* | 1.0% | 1.5% | 0% | **36.0%** |

What these tables show:
- **On an unseen machine, force beats controller-only for every model**, by 7–33 µm. The sign never flips under any label scenario.
- **Adding controller features to force makes 4 of 5 models worse on an unseen machine**, by 3.7–7.7 µm. Those comparisons are robust (at most 0.5% of draws flip). The exception is the CNN: +0.9 µm in favour of the combination, which flips in 36% of draws, so it is a tie.
- **On a known machine, force and force + controller tie for every model**: |difference| ≤ 1.4 µm, flipping in up to 40% of draws. The extra sensor chain buys nothing measurable.
- **On a known machine, the order of force vs controller depends on the model.**
  - The tree models do better on force (by about 1.8 µm, robust).
  - SVR, MLP and CNN do better on controller (by about 2 µm). Controller-only is their best configuration there (7.6–8.4 µm).
  - On a known machine the controller signals already carry the machine's identity, so they work as well as force.

Per held-out machine, force is the best input set for 11 of the 15 model × machine combinations. The exceptions are:
- CNN on M1 (force + controller, 10.6 vs 16.7 µm);
- RF and XGBoost on M3 (force + controller, by 2.2 and 3.5 µm);
- MLP on M2 (controller, by 3.8 µm).

On unseen tools of a known machine, no input set wins consistently: force wins 14, controller 16 and force + controller 15 of the 45 tool × model combinations.

## 4. Decision quality and monitoring value

**Time to reach VB = 100 µm** (from E9; mean absolute error in seconds, censored tools counted at their lower bound):

| model | force: unseen tool | controller: unseen tool | both: unseen tool | force: unseen machine | controller: unseen machine | both: unseen machine |
|---|---|---|---|---|---|---|
| Random Forest | 199 | 448 | **171** | 632 | 1,757 (3 never cross) | **483** |
| XGBoost | 171 | 448 | 204 | 573 | 1,732 (3 never cross) | 649 |
| SVR | 317 (1 never crosses) | 205 | 314 | 550 | 502 (3 never cross) | 524 (4 never cross) |
| MLP* | 195 | 190 | 313 | 789 (1 never crosses) | 1,199 (3 never cross) | 1,368 |
| CNN* | 279 | 237 | 261 | 523 (1 never crosses) | 1,411 (6 never cross) | 536 |

The label's own crossing is uncertain by about 160 s, and time per machine (known machine) is 110 s off.

- **Combined inputs give the best unseen-machine timing for Random Forest** (483 against 632 s). This is the one metric where the combination looks better.
- **Controller-only fails as a decision signal on a new machine.** Its models are 1,200–1,750 s off. SVR is the exception (502 s), but its predictions never reach 100 µm on 3 of the 9 tools.

**Detecting an unfamiliar machine** (E6; range over all 3 detectors × 2 threshold modes, so no configuration is singled out):

| configuration | AUROC on new machines | runs flagged on new machines | false alarms on new tools of known machines |
|---|---|---|---|
| controller | **0.97–1.00** | 67–100% | 1.3–19% |
| force + controller | 0.93–1.00 | 59–100% | 3.4–21% |
| force | 0.71–0.90 | 12–72% | 3.9–23% |

- **Controller signals are the best machine fingerprint.** The very property that ruins them as wear inputs on a new machine (94–97% of their matched-wear variance is between machines, E4) makes them nearly perfect at detecting a new machine.

## 5. Scorecard (criteria fixed before running)

Ranks among the 15 sensor configurations. Lower is better, and the unseen machine is weighted 3:1, because cross-machine transfer is the primary research question.

| rank | model | inputs | unseen machine: mean MAE (rank) | worst machine (rank) | end of life (rank) | unseen tool: mean MAE (rank) | rank sum |
|---|---|---|---|---|---|---|---|
| 1 | Random Forest | force | **12.5** (1) | 22.3 (5) | 14.8 (2) | **6.3** (1) | **9** |
| 2 | Random Forest | both | 16.3 (6) | 20.8 (3) | 15.9 (4) | 6.3 (2) | 15 |
| 2 | XGBoost | force | 13.6 (2) | 24.8 (7) | 15.9 (3) | 6.7 (3) | 15 |
| 4 | XGBoost | both | 19.0 (8) | 25.2 (9) | **14.6** (1) | 6.9 (4) | 22 |
| 5 | CNN* | both | 14.7 (3) | 17.2 (2) | 23.9 (8) | 8.8 (10) | 23 |
| 6 | CNN* | force | 15.7 (4) | **16.7** (1) | 24.3 (10) | 10.2 (12) | 27 |
| 7 | SVR | force | 15.9 (5) | 21.1 (4) | 21.4 (5) | 10.6 (15) | 29 |
| 8 | MLP* | force | 17.9 (7) | 24.9 (8) | 22.5 (6) | 9.6 (11) | 32 |

All controller-only configurations rank below these.

## 6. Recommendation

**Measure force with a dynamometer, estimate wear with the Random Forest on force features, and use the controller data to monitor whether the machine is familiar, not to estimate wear.**

The arguments:
1. **Force-only Random Forest is the most defensible wear estimator.**
   - It has the lowest rank sum. It is 1st on mean unseen-machine MAE (12.5 µm) and on unseen-tool MAE (6.3 µm), 2nd at end of life, and 5th on the worst machine.
   - It is one of only two sensor configurations that beat time-only on average on an unseen machine (14.4 µm); XGBoost on force is the other.
   - Its lead over controller-only never flips under label noise.
   - E4 explains why it works: the mean Z force falls with wear at nearly the same rate on every machine.
2. **Adding the controller does not pay for a second acquisition chain.**
   - On a known machine it changes nothing measurable (a tie in every model).
   - On a new machine it makes 4 of 5 models worse, through machine-specific signals such as M1's contour deviation (E7).
   - Its only advantage is Random Forest's time to 100 µm on new machines (483 against 632 s). That rests on 9 tools and is offset by worse MAE.
3. **Controller data is free and has one strong use: detecting an unfamiliar machine** (AUROC 0.97–1.00). This is the trigger for E8's recalibration and for the warnings planned in E10.
4. **Where nothing has been measured yet, no configuration is good enough to trust blindly.**
   - Even the best model is 22.3 µm off on M3, and every model under-predicts end of life on M1 and M3 by 20–40 µm (E4).
   - The best estimator on a machine with history is the time curve per machine (3.7 µm, no sensor at all).
   - The practical route on a new machine is therefore: force-based estimate + novelty alarm + early inspections to build the machine's own curve (E8).
5. **If a dynamometer cannot be installed:**
   - on a known machine with measured tool lives, the time curve per machine already beats every sensor configuration;
   - on a new machine, there is no sensor-free substitute. Controller-only estimates are off by 23–46 µm on average and must not be used for wear.

**What this does not settle:**
- **The CNN has the smallest worst-machine error** (16.7 µm on force, 17.2 µm on both), against 22.3 µm for Random Forest on force, but its end-of-life errors are much larger. If the worst case matters more than the average, it is a candidate.
- **XGBoost on force + controller** is marginally best at end of life on an unseen machine (14.6 against 14.8 µm), which is within label uncertainty.
- **No sensor configuration beats time-only on the layer MAE of M1 or M3.** All 13 wins over time-only on an unseen machine are on M2, the machine whose tools last 1.6 times longer (E4). The force advantage is that it does not depend on tool life, not that it is more accurate on a typical machine. At end of life, Random Forest on force does beat time-only on all three machines (E9).

## 7. Limitations

- **Three machines.** Every unseen-machine ranking rests on 3 folds, and the per-machine winner changes between folds. The recommendation is about which configuration is safest across what was seen, not a claim about machines in general.
- **Unequal training sets.** MLP and CNN train on 83–87.5% of the runs. Some of their gap to the tree models may come from that, not from the inputs.
- **Fixed hyperparameters.** No model was tuned (by design, E1–E3). A tuned SVR or MLP could rank differently.
- **Interpolated labels.** The label scenarios in E9 change the force-vs-combined verdict on a known machine (it flips in up to 40% of draws), so that comparison is a tie, not a preference.
- **Practicality is described, not costed.** The hardware facts come from the dataset article and the E0 audit. E5 does not estimate prices, installation effort or reliability of a dynamometer in production.
- **Machine and tool batch are confounded on M2**, as in every experiment.
