# E4: Why the machines behave differently (cross-machine diagnostics)

Date: 2026-12-29. Reproduce with `dvc repro e4_raw_probe e4_diagnostics e4_plots`. The raw-data probe needs the dataset; everything else runs on saved artifacts. Numbers come from `reports/e4/*.csv`.

**Question:** which measurable differences between machines (and between tools) go with the differences in model performance seen in E1–E9?

**No model is trained in E4.** It compares layer means at **matched wear**: within the same label bin (0–25, 25–50, …, 125–175 µm), so that a difference in a signal is not just a difference in how worn the tools were. It also re-reads the saved E1–E3 predictions, and probes the raw signals for two questions the run features cannot answer.

The comparisons are descriptive. A difference that lines up with a model's error is an explanation of *the model's* behaviour, not a demonstrated physical cause.

## 1. Wear trajectories: M2 wears about 40% slower

| machine | tools | batch | time to VB 50 µm (s) | time to VB 100 µm (s) | time to VB 125 µm (s) | wear rate 50→100 µm (µm per 1,000 s) | tool life (s) |
|---|---|---|---|---|---|---|---|
| M1 | T1–T3 | A | 341–513 | 2,446–2,787 | 3,030–3,258 | 20.8–23.8 | 3,418–3,646 |
| M2 | T4–T6 | **B** | 284–670 | 4,009–4,137 | 4,490–4,702 | 13.0–14.5 | 5,171–5,181 |
| M3 | T7–T9 | A | 400–622 | 2,380–2,495 | 2,977–3,088 | 25.3–26.7 | 3,439–3,473 |

![wear trajectories](../reports/e4/wear_trajectories.png)

- **M2's tools reach 100 µm about 1.6 times later** (mean 4,090 s, against 2,530 s on M1 and M3), and wear at 13–14.5 instead of 21–27 µm per 1,000 s of contact.
- **Machine and batch cannot be separated.** M2 is the only machine using tool batch B, so its slower wear may come from the machine, from the tools, or from both.
- **This is why time-only fails on M2:**
  - A wear curve learned on M1 + M3 runs too fast for M2. On an unseen machine, time-only is +40 µm too high on M2 around 75–125 µm (section 2).
  - Pooling M2 into the training curve slows it down for M1 and M3. At end of life, time-only then under-predicts M1 and M3 by 34–37 µm.
- **Within a machine, the three tools wear almost identically.** That is why time-per-machine is the best model on a known machine (E1, 3.7 µm).

## 2. Where along tool life each unseen machine's error arises

Layer bias (prediction − label, µm) on the held-out machine, by true-wear bin:

| held out | model | 0–25 | 25–50 | 50–75 | 75–100 | 100–125 | 125–175 |
|---|---|---|---|---|---|---|---|
| M1 | time-only | +0.4 | +0.2 | −3.3 | −4.7 | −12.5 | −34.0 |
| M1 | RF force | +10.1 | −3.6 | −4.9 | −3.8 | −14.2 | −28.6 |
| M1 | RF force + controller | +49.5 | +30.8 | +24.5 | +17.1 | −2.0 | −20.6 |
| M2 | time-only | −0.1 | +0.8 | +7.3 | **+40.9** | **+39.9** | +14.9 |
| M2 | RF force | +6.6 | +1.3 | −0.3 | +2.6 | +15.4 | −2.3 |
| M3 | time-only | −0.3 | +3.2 | −1.5 | −9.0 | −17.8 | −37.1 |
| M3 | RF force | **+42.9** | **+34.8** | **+28.3** | +17.7 | +11.9 | −4.9 |
| M3 | RF force + controller | +38.7 | +28.7 | +22.4 | +9.0 | −9.7 | −34.4 |

![bias by wear](../reports/e4/bias_by_wear.png)

- **Time-only errors** depend on how long tools last. Time-only over-predicts the slow machine (M2) in mid-life, and under-predicts the fast ones (M1, M3) at end of life.
- **RF force on M3** starts +43 µm too high on new tools, and the offset disappears by the end of life. It is an offset at low wear, not a scaling with wear (section 4).
- **Adding controller features** shifts M1 up by 25–40 µm at every wear level. That is a machine-level offset (section 5).
- **The common failure at end of life:** on M1 and M3, every model shown except RF force on M3 under-predicts the last bin (125–175 µm), by 21–40 µm. The final rise in wear is the hardest part to transfer.

## 3. Which signals describe the machine, and which describe wear

At matched wear, the variance of each feature's layer means splits into three parts:
- between machines;
- between the tools of one machine;
- within a tool (that part still contains the wear variation inside a 25 µm bin).

Median over each family's features:

| family | between machines | between tools | within a tool | features with the same sign of wear correlation on all 9 tools |
|---|---|---|---|---|
| contour deviation | **0.97** | 0.02 | 0.03 | 4 of 8 |
| spindle torque | **0.94** | 0.01 | 0.05 | 5 of 10 |
| force XY level | 0.61 | 0.21 | 0.25 | 5 of 7 |
| force Z level | 0.51 | 0.30 | 0.18 | 5 of 6 |
| force shape | 0.48 | 0.33 | 0.15 | 1 of 4 |
| force XY spectrum | 0.37 | 0.49 | 0.14 | 0 of 5 |

| feature | between machines | between tools | within a tool | Spearman with wear (9 tools) | slope by machine (N per µm) |
|---|---|---|---|---|---|
| Z force mean | **0.11** | 0.31 | 0.58 | −0.98 to −1.00 | −0.66 / −0.81 / −0.63 |
| Z force median | **0.06** | 0.32 | 0.62 | −0.97 to −1.00 | — |
| XY force mean | 0.59 | 0.08 | 0.32 | +0.82 to +1.00 | +3.1 / +4.1 / +2.2 |
| spindle torque mean | 0.95 | 0.01 | 0.04 | +0.98 to +1.00 | — |
| contour deviation p95 | 0.97 | 0.02 | 0.02 | −0.76 to +1.00 | — |

- **The mean Z force is the one signal that behaves the same way on every machine.**
  - It falls with wear on all 9 tools (Spearman −0.98 to −1.00), at almost the same rate (−0.63 to −0.81 N per µm, a factor of 1.3 between machines).
  - Only 11% of its variance at matched wear is between machines.
  - That is why it is the Random Forest's main input (E7) and why force transfers better than anything else.
- **XY force tracks wear just as tightly within a tool, but its level and slope depend on the machine.**
  - 59% of its variance is between machines, and its slope differs by a factor of 1.9 (2.2 N/µm on M3, 4.1 on M2).
  - A model that learns the XY level of two machines misreads the third.
- **Controller signals are machine fingerprints.**
  - Spindle torque and contour deviation have 94–97% of their matched-wear variance between machines.
  - Spindle torque rises with wear within each tool, but its level is set by the machine (4, 15 and 55 kW spindles).
  - Contour deviation does not even move with wear in the same direction on every tool.
  - This is the regression-side counterpart of E6, where the same signals made the best novelty detector.

## 4. M3's XY force shift and M1's contour-deviation shift, in µm of wear

A feature's matched-wear difference converted to µm of wear, using the reference group's own slope of that feature on wear. A positive value means the unit looks more worn than it is, to anything that reads the feature the way the reference does.

| held out | XY force mean: difference (N) | in µm of wear | Z force mean: difference (N) | in µm of wear | RF force bias on the unseen machine (µm) |
|---|---|---|---|---|---|
| M1 | −68.1 | **−21.0** | −1.4 | +1.9 | −7.5 |
| M2 | +14.3 | +5.3 | +2.0 | −3.2 | +2.4 |
| M3 | +53.7 | **+14.6** | −0.6 | +0.9 | **+20.0** |

![equivalent vs bias](../reports/e4/equivalent_vs_bias.png)

- **M3: the XY force at the same wear is higher than on M1 + M2, mostly on new tools.**

  | wear bin (µm) | 0–25 | 25–50 | 50–75 | 75–100 | 100–125 | 125–175 |
  |---|---|---|---|---|---|---|
  | XY force mean, M3 minus M1 + M2 (N) | +106.6 | +115.7 | +93.9 | +39.5 | −13.1 | −2.0 |
  | in µm of wear | +29.1 | +31.5 | +25.6 | +10.8 | −3.6 | −0.5 |

  - This has the same shape as the Random Forest's M3 bias: +43 µm falling to −5 µm.
  - It matches E7's SHAP decomposition, which attributed +20.2 of M3's +20.4 µm gap to the XY force level.
  - M3's Z force, the most transferable signal, is normal (+0.9 µm equivalent).
- **M1: the XY force is lower at the same wear (−21 µm equivalent).** The force model under-predicts M1 (−7.5 µm overall, −28.6 µm at end of life).
- **M1's contour deviation** is 6.8 SD (median over its 8 statistics) away from M2 and M3 at the same wear, the largest family shift of any machine. It gets no µm scale: its relation to wear does not have the same sign on every tool, so a slope would be meaningless.
  - E7 showed that the model with controller inputs, trained on M2 and M3, attributes +24.8 µm to it. That is the uniform +25–40 µm upward shift on M1 in section 2.

## 5. M2's spindle-torque aliasing

The dataset article states that M2's controller low-pass filter was disabled, so its 500 Hz controller signals are aliased. E4 checks this on the spindle-torque spectrum of every run: the median share of power per frequency bin, steady cut only. The spindle turns at 132.75 Hz (tooth-pass 531 Hz, 4 edges). Its harmonics above 250 Hz would fold to predictable frequencies:

| spindle harmonic | tone (Hz) | appears at (Hz) | M1 | M2 | M3 |
|---|---|---|---|---|---|
| 1× (below Nyquist) | 132.75 | 132.75 | 0.67 | **0.93** | 0.32 |
| 2× | 265.5 | 234.5 | **0.090** | 0.001 | 0.003 |
| 3× | 398.25 | 101.75 | 0.019 | **0.032** | 0.000 |
| 4× = tooth pass | 531 | 31.0 | 0.004 | **0.008** | 0.002 |
| 6× | 796.5 | 203.5 | 0.059 | 0.003 | 0.012 |
| 8× = 2nd tooth pass | 1,062 | 62.0 | 0.001 | 0.000 | 0.000 |

Each share is the median share of power within ±3 Hz of the line.

![torque spectrum](../reports/e4/torque_spectrum.png)

- **On M2, aliasing is detectable but small.**
  - Lines appear exactly where the tooth-pass (31 Hz) and the 3× spindle harmonic (101.75 Hz) would fold: 0.8% and 3.2% of the power, 2–3 times M1 and far above M3.
  - M2 also has the strongest 1× spindle line (93% of the power), which is consistent with a missing low-pass filter.
- **M1 shows aliasing-consistent lines too**, and larger ones:
  - 9% of the power at 234 Hz, exactly where the 2× spindle harmonic would fold;
  - a strong line at 199–201 Hz, which matches no spindle harmonic.
- **M3 has about half its power near 74 Hz**, which matches no spindle harmonic either. With 500 Hz sampling, folded and genuine components cannot be told apart.
- **Conclusion:** the controller spectra are distinct per machine, which is the fingerprint seen in section 3. Aliasing on M2 is real but minor, and it is not what makes M2's torque different:
  - M2's spindle-torque family shift is 2.0 SD, smaller than M3's 3.2 SD;
  - spindle torque carries only about 5% of the attributions in the controller model (E7).

## 6. Tool/batch confounding on M2: force transfers even where time does not

- **Force at the same wear looks like the other machines.** M2's matched-wear force differences are small: XY +5.3 and Z −3.2 µm of wear equivalent. The Random Forest on force is nearly unbiased on M2 (+2.4 µm), while time-only is +23 µm off.
- **So the force–wear relation carries over to M2; the wear–time relation does not.** M2's tools take longer to reach a given wear, but at a given wear their forces look like those of batch-A tools on M1 and M3.
- **This does not separate machine from batch.** A slower-wearing batch, a gentler machine, or both would produce exactly this pattern.

## 7. Sensor zero offsets, and T7

The raw probe measures the dynamometer's mean force in the air before the tool enters the workpiece (zero offset), and the change between before and after the cut (drift within a run). It expresses both in µm of wear on the Z-force scale (−0.71 N per µm, all layers pooled).

| tool | air Z offset (N) | in µm | Z drift within a run (N) | in µm |
|---|---|---|---|---|
| T1–T3 (M1) | 0.06–0.15 | −0.1 to −0.2 | −0.5 to −0.6 | +0.7 to +0.9 |
| T4–T6 (M2) | 2.30–2.44 | −3.3 to −3.5 | −2.9 to −3.1 | +4.1 to +4.4 |
| T7–T9 (M3) | 0.29–0.39 | −0.4 to −0.6 | −1.1 to −1.2 | +1.5 to +1.7 |

- **The feature pipeline does not zero the dynamometer.** Offsets and drift are at most 4.4 µm of wear equivalent, so they are no larger than the label uncertainty (about 5 µm).
- **M2's Z offset is about 2.2 N higher than the other machines'.** That is the same size as its +2.0 N matched-wear Z difference, so M2's small Z shift is consistent with a sensor zero offset.
- **A cheap fix for the platform:** subtract each run's air level before computing features. It is not applied here, because it would change the E1–E3 features.

**T7** is the tool where every sensor model errs about 15 µm on an unseen tool, while time-per-machine errs 3.3 µm (E1):

| tool | Z force mean vs every other tool (µm of wear) | XY force mean vs every other tool (µm of wear) | RF force bias on an unseen tool (µm) | time-per-machine bias (µm) |
|---|---|---|---|---|
| T7 | **+11.4** | **+18.3** | **+14.6** | +2.3 |
| T8 | −9.5 | +7.2 | −6.0 | −2.9 |
| T9 | +0.3 | +12.4 | +1.2 | +0.6 |
| T1–T6 | −4.1 to +3.2 | −19.4 to +3.9 | −7.9 to +3.6 | −7.0 to +3.9 |

- **T7's Z force is 10.5 N lower than T8 and T9's at the same wear** (17.4 µm equivalent), and the gap grows with wear:

  | wear bin (µm) | 25–50 | 50–75 | 75–100 | 100–125 | 125–175 |
  |---|---|---|---|---|---|
  | T7 Z force mean minus T8 + T9 (N) | −4.7 | −7.6 | −14.0 | −18.1 | −6.8 |

  The Z force falls with wear, so a lower Z force reads as a more worn tool, which is why the model over-predicts T7.
- **It is not a sensor zero offset.** T7's air offset (0.39 N) is the same as T8 (0.29 N) and T9 (0.35 N). The difference arises during the cut.
- **It is not the rotated coordinate frame.** The rotation affects X and Y only, and the XY features are rotation-invariant magnitudes.
- **T7 wears like its siblings** (VB 100 µm at 2,495 s, against 2,380 and 2,413 s), so time-per-machine is accurate on it.
- **Across all 9 tools, the Z-force wear equivalent and the RF force bias correlate at 0.83** (0.51 for XY force). The model's errors on an unseen tool follow how far that tool's forces sit from the others at the same wear.
- **What E4 cannot identify:** why T7 cuts with less Z force. Possible reasons are tool-to-tool differences in geometry, runout or clamping. The dataset records none of them.

## 8. The engineering explanation, in one place

1. **Within one machine, wear is predictable from contact time.** The three tools of a machine reach 100 µm within 115–340 s of each other, so a time curve per machine is the best estimator (E1), on T7 as well.
2. **Across machines, the wear-time relation does not transfer.** M2 (batch B) reaches 100 µm 1.6 times later, and machine and batch are confounded.
3. **The force-wear relation transfers partly.**
   - The mean Z force falls with wear at nearly the same rate on every machine and tool, which is why force-based models beat time on an unseen machine at end of life (E1, E9).
   - The XY force level is machine-specific. M3's is higher at the same wear (+14.6 µm equivalent, up to +31 µm on new tools), and M1's lower (−21 µm). These are the errors of the force model on those machines (E7).
4. **Controller signals describe the machine, not the tool.** 94–97% of their variance at matched wear is between machines, so they break transfer (M1's contour deviation, E7). They are useful for detecting an unfamiliar machine (E6).
5. **Individual tools can sit off the common force-wear line** (T7 and T8, ±10 µm). That is the remaining error on a known machine for sensor models, and time does not suffer from it.
6. **For the platform:**
   - Report which family is out of range at matched wear: the E7 explanations and these shifts agree.
   - Zero the dynamometer per run.
   - Treat any controller-based estimate on a new machine as unreliable until that machine has been calibrated (E8).

## 9. Limitations

- **Diagnostics, not causes.** E4 shows where machines and tools differ and that model errors line up with those differences. It does not identify the physical reason (machine dynamics, fixture, tool geometry, batch).
- **Matched wear uses interpolated labels.** Bins are 25 µm wide, so within-bin wear differences remain. Bins with fewer than 2 reference layers are skipped: every machine layer is matched, but T7 and T9 each lose their first layer in the sibling comparison (T8 has no layer below 25 µm).
- **Wear equivalents use one linear slope per reference group.** The wear curves are not linear at break-in and end of life, so the equivalents are approximate there.
- **Three machines, nine tools.** The tool-level correlation (0.83) rests on 9 points, and machine-level statements on one machine each.
- **Spectra are medians of 500 Hz controller data.** Aliasing can be shown to be *consistent with* the observed lines, but folded and genuine components cannot be separated at this sampling rate.
- **Machine and tool batch are confounded on M2.** No analysis of this data can separate them.
