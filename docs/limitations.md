# Limitations

This page lists what MachinaIQ shows and, above all, what it does not show. It is meant to be read before any of the results are quoted.

## What the data can support

| Limit | Consequence |
|---|---|
| **One process.** One material (cast iron), one tool model, one set of cutting parameters, shoulder milling | No claim about other materials, tools, parameters or operations. Constant process conditions are also why elapsed time predicts wear so well |
| **Three machines, nine tools** (3 per machine) | Leave-one-machine-out has 3 folds. Every fold is reported; nothing is claimed about machines in general |
| **Machine and tool batch are confounded.** M2 is the only machine with batch B, and its tools last about 1.6× longer | M2's behaviour cannot be attributed to the machine or to the batch (E4) |
| **Labels are mostly interpolated.** About 120–220 of 6,418 wear values are microscope measurements, and the files do not say which | Every metric is against interpolated labels, evaluated per layer. There is no measured-only evaluation. E9's robustness checks are sensitivity analyses, not validation (E0, E9) |
| **Interpolation favours time.** The labels between measurements follow elapsed time | Time-only's lead on a known machine (3.7 µm) is partly a property of the labels |
| **Controlled experimental data** recorded on production machines, not unrestricted shop-floor data | No tool breakage, no process changes, no unplanned events |

## What the models and methods do not establish

- **No formal coverage guarantee.**
  - E10's intervals are calibrated on held-out tools, cross-fitted, and their coverage is measured: 97.7–100% on known machines, 97.7% with cross-machine calibration on unseen ones.
  - With 9 tools nested in 3 machines, no finite-sample guarantee can be claimed, and the 97.7% is not a promise for another machine.
- **The unseen-machine result rests on three folds, and one of them is hard.**
  - On M3 the force model over-estimates by about 20 µm.
  - E7 traces this to M3's higher XY force level at the same wear. Why M3's forces are higher cannot be identified from the data.
- **Recalibration is partial.**
  - E8's constant offset from 8 inspections improves M3, but the error depends on the wear level, so it is not constant.
  - On tool 8 of M3, the corrected estimate stays 10–35 µm below the reference (see the [demo](demo.md)).
  - E8's most reliable route on a new machine is a measured tool-life curve, not the sensor model.
- **The E8 offset in the platform extends what E8 evaluated.**
  - E8 evaluated the offset on the held-out machine's other tools. Applying it to the calibration tool's later layers follows E10's policy simulation; those layers are marked `e10_policy_extension`.
  - E6 never flagged a known machine (0 of 9 LOTO scenarios), so the offset has never been validated in that case.
- **E6 is a fingerprint, not an error detector.** It detects a new machine from its first layer. Within a machine, its score barely tracks the prediction error. The primary threshold (`cv_tools`) was chosen after the first calibration's results; the pre-registered one (`inner_tool`) is also served.
- **Explanations describe the model.** TreeSHAP shows what the Random Forest relies on, not what causes wear. Only feature families are interpreted, because single features are near-duplicates.
- **Neural networks trained on one tool fewer**, so the comparison with the Random Forest is slightly unfavourable to them (E2, E3, E5).
- **No failure probability, no remaining useful life.** The data cannot calibrate either. The platform gives an estimate, an interval and a threshold rule.

## What the platform is not

- **Not connected to a machine.**
  - It replays recorded runs in cutting order.
  - There is no streaming ingestion, no controller interface and no real-time guarantee.
  - "Steps per second" is replay speed, not machine speed.
- **Inspections are simulated.**
  - The E8 calibration readings are the dataset's interpolated labels, recorded as `simulated_from_dataset`.
  - The platform has not been validated with real microscope inspections.
- **Operator measurements are evidence only.** They are stored with their source and never recalibrate the model. A workflow that uses real readings for calibration would need its own validation.
- **Monitoring is operational.**
  - Prometheus and Grafana show requests, replays, inference latency, alarms and integrity.
  - They cannot show live accuracy, because there are no live labels, and there is no drift detection beyond E6's familiarity alarm.
- **Alerts notify no one.** Prometheus evaluates 6 alert rules, but no Alertmanager and no notification receiver (email, chat, paging) is configured. A firing alert is visible only on Prometheus's alerts page (the Grafana panels show the underlying metrics, not alert states); someone has to be looking.
- **Not hardened for a network.**
  - There is no authentication, authorisation or TLS on the API, and Grafana allows anonymous viewing.
  - All ports are bound to 127.0.0.1. Exposing the stack needs at least an authenticating reverse proxy and TLS.
- **Single process by design.**
  - One Uvicorn worker and one SQLite writer keep the evidence ordered.
  - Replay steps are serialised, so `/health` and `/metrics` can wait about 1 s behind a long step.
  - Load was checked only up to 8 concurrent clients. The design does not scale horizontally.
- **Reproducible, but not distributed.**
  - Artifacts are not published: there is no public DVC remote. A deployment builds them from the 9 GB dataset.
  - Images are Linux x86_64 only (wheel-only installs), and they were tested on Docker Desktop with WSL 2.
- **One known numerical difference from E10:**
  - the `qrf` interval method matches E10 except for 2 of 1,332 bounds, which differ by 0.17 µm;
  - the cause is that E10 computed its quantiles over a whole batch;
  - the primary method (`abs`) and the other two methods are exact.

## Where each limit is documented

E0 [data audit](E0_data_audit.md) · E1 [classical](E1_classical_results.md) · E2/E3 [neural](E2_E3_neural_results.md) · E4 [cross-machine](E4_cross_machine_diagnostics.md) · E5 [sensors](E5_sensor_configurations.md) · E6 [unfamiliar](E6_unfamiliar_results.md) · E7 [explainability](E7_explainability.md) · E8 [recalibration](E8_recalibration_results.md) · E9 [labels](E9_label_robustness.md) · E10 [intervals](E10_intervals_inspection.md) · platform [engineering log](platform_phase1_artifacts.md)
