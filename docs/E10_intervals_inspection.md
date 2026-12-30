# E10: Intervals and inspection decisions

Date: 2026-12-29. Reproduce with `dvc repro e10_intervals e10_plots`. Numbers come from `reports/e10/*.csv`.

**Question:** can MachinaIQ communicate the uncertainty of its wear estimates well enough to support inspection decisions, especially on an unfamiliar machine?

E10 does not try to prove that the model knows when it is wrong. It shows:
- how the uncertainty is communicated;
- what happens when the machine is unfamiliar;
- how conservative the system becomes when evidence is missing.

**No interval in E10 has a formal finite-sample guarantee.** "90%" and "80%" are nominal targets. Every coverage number is measured, and section 1 explains why no guarantee holds.

## 1. Design (fixed before running, reviewed in three amendments)

- **Base model:** the E1 Random Forest on force features (the E5 recommendation).
  - Each fold's final model is refitted in memory. All 24 final refits (12 Random Forest, 12 time models) reproduce the saved E1 predictions within the 1e-9 tolerance: max run-level difference 5.7e-14 (printed by the stage; `reproduction.csv` rounds it to 0.0 at 6 decimals).
  - Nothing in E1–E9 is changed.
- **Statistical unit: the tool.** Every calibration score is one number per calibration tool: the largest error over its layers.
- **Nested cross-fitting.** No calibration prediction comes from a model that saw the test tool or machine.

  | protocol | calibration source | calibration models | tool scores |
  |---|---|---|---|
  | unseen tool T | `nested_tools` | for each other tool c: train on the 7 tools other than T and c, predict c | 8 |
  | unseen machine M | `naive_tools`: known machines only | for each of the 6 training tools c: train on the other 5, predict c | 6 |
  | unseen machine M | `cross_machine` | for each training machine: train on the other training machine, predict it | 6 tools, 2 machines |

  That makes 108 Random Forest fits, 96 of them nested. A unit test asserts that no model trains on its test or calibration tools.

- **Why there is no guarantee:**
  - Calibration models train on fewer tools than the final model (7 vs 8, 5 vs 6, 1 vs 2 machines), so calibration and test scores are not exchangeable.
  - The tools are nested in 3 machines.
  - CV+, the symmetric construction, would remove the first problem, not the second.
- **The order statistic** k = ⌈(1−α)(n+1)⌉, capped at n, is used only as a construction rule. With 8 or 6 tools it selects **the largest tool score at both 80% and 90%**. So **the two targets give identical intervals for methods A, B and C**. This comes from the small sample, not from a bug. The cap is flagged in `quantiles.csv`.

**Methods** (ŷ = final-model layer-mean estimate):

| method | tool score | interval |
|---|---|---|
| A. absolute residual | max \|y − ŷ\| | [ŷ − q, ŷ + q]; q in µm |
| B. wear band | the same, within the band of the *predicted* wear (<50, 50–100, ≥100 µm); at least 3 layers per tool, at least 3 tools, otherwise A's q (flagged) | [ŷ − q_b, ŷ + q_b] |
| C. normalized | max \|y − ŷ\| ÷ max(σ, 1 µm), where σ = standard deviation of the 300 trees' layer-mean predictions | ŷ ∓ q·max(σ, 1); **q dimensionless** |
| D. quantile forest + correction | max over layers of max(lo − y, y − hi), with lo and hi the leaf-weighted training quantiles | [lo − q, hi + q]; q in µm, can be negative |
| CV+ (standard) | R_c = max \|y − μ₋c\| with the model that excluded c | lower = ⌊α(n+1)⌋-th smallest of μ₋c(x) − R_c, **−∞ if the index is 0**; upper = ⌈(1−α)(n+1)⌉-th smallest of μ₋c(x) + R_c, **+∞ if the index exceeds n** |
| CV+ clipped | the same, with both indices clipped to [1, n] | **a modified empirical variant, not CV+** |
| time reference | method A on the protocol's time model (time per machine / time only), same nesting | |

- **CV+ uses different points.** Its endpoints come from the leave-one-tool-out models μ₋c, not from the final estimate ŷ. The estimate shown to a user is always ŷ; CV+ only supplies the interval around it.
- **Standard CV+ is infinite at 90% for every fold and protocol.** With n = 8, ⌊0.9⌋ = 0 and ⌈8.1⌉ = 9 > 8, and the same happens with n = 6. At 80% it is finite.

## 2. Coverage and width (nominal 90% target)

Layer coverage is the share of layers whose label is inside the interval. Whole-tool coverage is the share of tools whose entire life is inside. Widths are in µm. The tool-bootstrap range (2.5–97.5%) is over the 9 test tools.

| protocol / calibration | method | layer coverage (bootstrap) | whole-tool coverage | mean width |
|---|---|---|---|---|
| **unseen tool, nested** | A abs | 99.5% (98.5–100) | 8 of 9 | 61.9 |
| | B band | 97.7% (95.8–99.5) | 5 of 9 | 45.3 |
| | C norm | 98.6% (96.1–100) | 8 of 9 | 67.2 |
| | D qrf | 100% (100–100) | 9 of 9 | 47.4 |
| | CV+ clipped (modified) | 99.5% | 8 of 9 | 64.3 |
| | *time per machine, A* | *99.1% (97.0–100)* | *8 of 9* | *29.7* |
| **unseen machine, naive** | A abs | **87.4% (73.8–97.0)** | 3 of 9 | 55.7 |
| | B band | **81.5% (64.0–95.7)** | 3 of 9 | 46.0 |
| | C norm | 99.5% | 8 of 9 | 124.3 |
| | D qrf | 94.6% (87.0–99.2) | 5 of 9 | 57.4 |
| | *time only, A* | *78.8%* | *5 of 9* | *73.0* |
| **unseen machine, cross-machine** | A abs | 97.7% (93.5–100) | 7 of 9 | **111.1** |
| | B band | 95.5% | 5 of 9 | 101.9 |
| | C norm | 94.1% | 5 of 9 | 88.9 |
| | D qrf | 99.1% | 7 of 9 | 91.8 |
| | *time only, A* | *80.6%* | *6 of 9* | *89.2* |

**Per machine** (method A, layer coverage, and the share of layers where the label falls **above** / **below** the interval):

| calibration | M1 | M2 | M3 |
|---|---|---|---|
| naive | 94% (6.2% above) | 99% (1.0% below) | **63% (35.5% below, 1.6% above)** |
| cross-machine | 100% | 100% | 92% (8.1% below) |

**By true wear** (method A, layers at or above 100 µm): unseen tool 98% (width 61.8); unseen machine naive 83% (55.2); cross-machine 100% (108.5).

What this shows:
1. **On a known machine, the intervals over-cover.** Every method is at 97.7% or more. That is expected, because the score is the largest error of a whole tool. They are still wide: 45–67 µm across methods, in a wear range of roughly 0–150 µm.
   - **The best interval on a known machine has no sensor:** time per machine is 30 µm wide with 99% coverage. This matches E5, where a known machine's tool history beats every sensor configuration.
2. **Naive calibration does not survive a machine shift.** On M3, 37% of layers fall outside method A's interval (35.5% below it, 1.6% above), because the model over-predicts there by about 20 µm (E4). Method B, the tightest on known machines, fails worst there (44% coverage on M3). Method D holds up better (87% on M3).
3. **Cross-machine calibration restores coverage by doubling the width** (111 µm for A). An interval spanning about 110 µm only says that the tool is somewhere between nearly new and worn out. Coverage is restored, but such an interval cannot drive decisions alone.
4. **Method C behaves differently.** On an unseen machine with naive calibration it covers 99.5% only because it becomes very wide (124 µm, and 210 µm on M3): tree disagreement grows on unfamiliar inputs. That makes it a crude built-in unfamiliarity signal, not a usable interval.
5. **The direction of failure matters.** On M3 the misses are mostly on the safe side (labels below the interval, so the system would inspect too early). On M1 they are on the unsafe side (6.2% above). No method can know the direction in advance on a new machine.
6. **80% vs 90%:** identical for A, B and C (see section 1). For D the base quantiles differ. At 80%, q absorbs the narrower base, and the interval can come out *wider* (cross-machine: 103.5 vs 91.8 µm).

**Label sensitivity** (E9 scenarios; all labels perturbed, calibration and test, intervals rebuilt): mean coverage moves by about 1 percentage point at most in any scenario. The 5–95% range across draws reaches about ±6 points in the worst case (time-only, naive, tool offset σ = 5 µm: 73–85%). For naive method A on unseen machines it is 83–93%. The conclusions above do not depend on the label interpolation within E9's ranges.

## 3. Inspection decisions

**Rule:**
- Inspect at the end of a layer when the upper bound (or the estimate, whichever is higher) reaches 100 µm − margin.
- **The E6 alarm** (controller Isolation Forest) is decided once per machine, from the first layer of the first tool cut: unfamiliar if at least 50% of its runs exceed the threshold.
- **On an unfamiliar machine:**
  1. A designated calibration tool is inspected at layers 1–8, starting immediately after layer 1. These are simulated inspections, read from the dataset's interpolated labels, not microscope readings.
  2. The interval is the cross-machine one.
  3. After 8 inspections, E8's offset (mean of y − ŷ over the 8 layers) is applied to the rest of that tool and to the machine's other tools. The interval is shifted and keeps its width.
- **Unseen-tool protocol:** there is no cross-machine interval, so a false alarm would add the 8 inspections and the offset only.
- The calibration tool rotates over the 3 tools of the new machine, as in E8.

**E6 alarm:**
- It fired on all 9 unseen-machine cases with both thresholds (cv_tools and the pre-registered inner_tool).
- It fired on none of the 9 unseen tools of known machines.
- At machine level, there were no missed detections and no false alarms. These are per-run E6 scores aggregated over the first layer, so the result is stronger than E6's per-run alarm rates.

Results, margin 0, primary interval (method A, 90% target). "Unnecessary" = inspections of layers still below 100 µm; calibration inspections are counted separately.

| protocol | policy | missed worn tools | unnecessary per tool | calibration inspections per case | lead time, mean (min) s |
|---|---|---|---|---|---|
| **unseen tool** (9 tools) | always inspect | 0 | 18.7 | 0 | 2,966 (2,186) |
| | point estimate only | **2** (3 worn layers) | 0.7 | 0 | 47 (−270) |
| | RF interval A | 0 | 9.3 | 0 | 1,482 (773) |
| | RF interval D (qrf) | 0 | 5.7 | 0 | 912 (542) |
| | RF interval B (band) | 0 | 5.9 | 0 | 983 (371) |
| | time-per-machine interval | 0 | **3.8** | 0 | 642 (42) |
| | *oracle (unattainable: knows the true label)* | *0* | *0* | *0* | *0* |
| **unseen machine** (27 tool evaluations) | always inspect | 0 | 18.7 | 0 | 2,966 (2,186) |
| | point estimate only | **9** (30 worn layers, all on M1) | 2.2 | 0 | 302 (−663) |
| | point estimate, margin 10 µm | 0 | 4.7 | 0 | 899 (141) |
| | naive interval, alarm ignored | 0 | 9.9 | 0 | 1,596 (629) |
| | **cross-machine interval with E6 alarm** | 0 | 16.2 | 8 | 2,660 (463) |
| | time-only interval | 0 | 13.1 | 0 | 2,129 (1,976) |
| | *oracle (unattainable: knows the true label)* | *0* | *0* | *0* | *0* |

What this shows:
1. **The interval policies never missed a worn tool** in any configuration (all methods, both targets, both margins, all alarm settings). The point estimate alone missed 2 of 9 unseen tools and 9 of 27 tool evaluations on unseen machines, all M1 tools, which wear faster than the model expects (E4).
2. **On a known machine the intervals halve the inspection effort** compared with always inspecting (9.3 vs 18.7 per tool with A; 5.7 with D). The time-per-machine interval is cheaper still (3.8), consistent with E5.
3. **On an unfamiliar machine the system becomes nearly as costly as always inspecting.**
   - Per case: 8 calibration inspections + 3 × 16.2 ≈ 57, against 3 × 18.7 = 56.
   - This is the intended conservative response, not a failure: with no history on the machine and a 111 µm interval, the evidence does not justify skipping inspections.
4. **Ignoring the alarm would have been cheaper here (9.9) and missed nothing, by luck of direction.** M3's shift is an over-prediction, which triggers inspections early. On M1, 6.2% of layers lie above the naive interval. The data cannot show that a naive interval is safe on a new machine, only that it was not punished on these three.
5. **Lead times stay positive under every interval policy.** The shortest is 196 s, about 1.4 layers, over all methods, targets and settings; for the primary policy with the alarm it is 463 s. Standard CV+ at 90% (infinite interval) reduces to always inspecting.

## 4. What MachinaIQ would communicate

A real case from the run: tool T8, second layer, M3 held out as the unfamiliar machine, T8 as its calibration tool.

> Wear estimate 86 µm (not calibrated for this machine).
> Interval 41–130 µm (cross-machine calibration, nominal 90%, no formal guarantee).
> **Machine flagged as unfamiliar** (controller signals; 9 of 9 first-layer runs above the E6 threshold).
> **Inspect now**: scheduled calibration inspection 2 of 8; the upper bound is also above 100 µm.

The label at that layer is 50 µm. The estimate is 36 µm too high, which is the M3 over-prediction from E4, and the interval contains the label.

There is no risk score and no failure probability. Every element can be traced to a reported result.

## 5. Limitations

- **No formal guarantee** (section 1). Coverage on unseen machines rests on 3 machines and 2 calibration machines per fold. The tool bootstrap does not capture the machine-level uncertainty, which is larger.
- **Simulated inspections:** E8's limitations carry over. The calibration values and every coverage check use the dataset's *interpolated* labels. Which labels were microscope-measured cannot be identified (E0, E9).
- **The tool-level maximum score is conservative by construction.** It makes intervals cover whole trajectories, which is why known-machine coverage exceeds the target.
- **Decisions are scored at layer resolution** (about 141 s), and lead times use E9's linear interpolation. No tool in the data is censored at 100 µm, but censored handling is implemented and tested.
- **Fixed choices.** The policy uses margin 0 and 10 µm, the first-layer 50% alarm rule, and 8 calibration layers taken from E8. The cv_tools E6 threshold was chosen after E6's results; the pre-registered inner_tool threshold gave identical machine-level decisions.
- **Machine and tool batch are confounded on M2**, as in every experiment.
