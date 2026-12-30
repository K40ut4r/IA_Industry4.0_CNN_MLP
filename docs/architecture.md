# Architecture and technical decisions

MachinaIQ has two halves that share one code base:

- **Research pipeline:** offline, DVC. It turns the raw dataset into features, experiments E0–E10 and, last, one deployable bundle per evaluation scenario.
- **Platform:** Docker Compose. It replays recorded runs through those bundles, makes inspection decisions, stores the evidence, shows it and monitors itself.

The platform never trains a model, and the research code never serves one.

```mermaid
flowchart TB
    subgraph offline["Research pipeline: dvc repro"]
        direction LR
        raw[("raw HDF5<br/>9 GB")] --> audit[audit] --> features[features] --> e1[E1 RF] & e6[E6 IForest] & e10[E10 intervals]
        e1 & e6 & e10 --> pa["platform_artifacts<br/>(reproduction checks)"]
    end
    pa --> bundles[("artifacts/platform<br/>12 bundles + run index<br/>manifest with SHA-256")]

    subgraph api["API container (one Uvicorn worker)"]
        direction TB
        svc["Service<br/>verifies bundles · resumes replays"]
        ctl["ReplayController<br/>one per scenario"]
        eng["ServingEngine<br/>run + layer estimates, intervals,<br/>familiarity, TreeSHAP"]
        dec["DecisionEngine<br/>calibration state machine,<br/>inspection rule, reason codes"]
        svc --> ctl --> eng & dec
    end
    bundles -->|read-only| svc
    store[("evidence.sqlite<br/>named volume")]
    ctl <--> store
    dash["dashboard container<br/>Streamlit, HTTP client"] -->|REST| svc
    prom[Prometheus] -->|"/metrics"| svc
    graf[Grafana] --> prom
```

## One step of a replay

1. **Read the next run.** `POST /replay/step` takes the next run in cutting order. Its features come from `data/processed/features.parquet`, or, with `feature_source: raw`, are recomputed from the HDF5 file with the same code as the research.
2. **Run estimate.** The scenario's E1 Random Forest makes an uncorrected run estimate. No interval is given at run level.
3. **Layer boundary.** A layer is closed when the tool's X position resets, which is label-free, or at the replay's final step. Closing a layer gives:
   - a **layer estimate** (the mean of its runs);
   - the **E10 interval** for the configured method and nominal target;
   - after calibration on an unfamiliar machine, the **E8 offset**.
4. **Familiarity (E6).** Decided once, from the first layer of the first tool: `familiar` or `unfamiliar`. Unfamiliar starts the E8 calibration: the calibration tool's first 8 layers are inspected. In replay, those readings are simulated from the dataset's interpolated labels and marked as such.
5. **Decision.** `inspect_now` when `max(upper bound, estimate) ≥ 100 − margin`. Otherwise `continue_monitoring`, or `calibration_inspection` when one is due. Each decision carries reason codes (`UPPER_BOUND_AT_THRESHOLD`, `UNFAMILIAR_MACHINE`, `OFFSET_APPLIED`, …).
6. **Commit.** The run prediction, the layer result, inspections and events are written in one transaction. The cursor then moves only if it is still where the step started.

## Technical decisions

| Decision | Why | Consequence |
|---|---|---|
| **A scenario is an evaluation fold.** LOMO-M1…M3 and LOTO-T1…T9, each with the model trained without its held-out machine or tool | A replay is then a true out-of-sample demonstration. `/predictions` refuses runs the model was trained on | 12 bundles (7–10 MB each, 110 MB in total) instead of one model |
| **Bundles are rebuilt, then checked against the experiments.** E1 within 1e-9 µm, E6 exactly, E10 quantiles equal | The served model must be the evaluated model, not a re-implementation | The DVC stage fails loudly on any drift |
| **SHA-256 manifest, verified at startup and on load** | A changed or corrupted artifact must never serve silently | A failed bundle is reported in `/health` and in metrics; its scenario cannot load |
| **Decisions per completed layer; no interval for an incomplete one** (`interval: null`, `interval_status: awaiting_completed_layer`) | E10 calibrated its intervals on layers. A run-level interval would claim a coverage nobody measured | Run estimates are shown as uncorrected points |
| **The interval drives the decision, with no failure probability** | E10: the upper-bound rule missed no worn tool, while the point estimate missed 2 of 9. The data cannot support a calibrated failure probability | The decision says which bound crossed the threshold |
| **"Unfamiliar" ≠ "wrong"** | E6's alarm fires on all three new machines, including the two where the model is accurate | The alarm leads to calibration inspections, not to a hidden or rejected estimate |
| **E8 calibration state is separate from prediction state.** Operator readings are evidence only | Recalibrating from any typed value would make results unreproducible and invite silent drift | A recorded reading says it was "stored as evidence and has not been used to recalibrate the model" |
| **SQLite evidence store, one writer, one worker** | Evidence must be ordered and complete. A replay step reads and writes several tables atomically | A store lock refuses a second process. Steps are serialised, so `/health` and `/metrics` can wait about 1 s behind a long step |
| **Resume by re-execution** | A stored replay is trusted only if re-running its steps reproduces it | A tampered or inconsistent replay is closed as `integrity_failed`, and an alert fires |
| **Optimistic concurrency** (`expected_replay_id`, cursor check) | Two browser tabs or a stale page must never step the wrong replay or run a step twice | A stale action gets `409 Conflict`. Concurrent steps never duplicate or skip a run |
| **Chronological, deterministic, resettable replay** | The same configuration must give the same evidence, byte for byte | `scripts/platform_replay_check.py` compares all 12 scenarios with a stored reference |
| **No paths from requests** | The API reads files only from its configured directories | Run ids must match `M<m>-T<t>-R<n>`; reports come from a fixed list |
| **Labels kept away from inference** | File names carry the wear value and contact time; interpolated labels are not measurements | Never used as features. Reference labels appear only under `/replays/{id}/evaluation`, marked `interpolated_dataset_label`. A test and the e2e validation scan every response |
| **The dashboard is a thin client** | One place for decisions makes them auditable, and the UI cannot drift from the API | The dashboard image has no scikit-learn, SHAP or model code |
| **Pinned, wheel-only images built from the research environment's versions** | The container must compute exactly what the research did | `docker/constraints.txt` pins every package version from the research environment. A test checks the pins |
| **Monitoring watches operation, not accuracy** | There are no live labels, so live accuracy would be invented | Metrics: requests, replay progress, inference latency, alarms, calibration, integrity. Labels are bounded: route templates, scenario ids, fixed codes. The 6 alert rules have no Alertmanager or receiver: they show on Prometheus's alerts page, nobody is notified |
| **Local-only exposure** | It is a demonstration stack: anonymous Grafana viewer, no API authentication | Every port is bound to 127.0.0.1. Exposing it on a network needs authentication and TLS first (see [limitations](limitations.md)) |

## Code map

| Module | Role |
|---|---|
| `pipelines/platform_artifacts.py` | Builds and verifies the 12 bundles and `reports/platform/manifest.json` |
| `serving/contract.py` | Scenario definitions, feature lists, allowed configurations |
| `serving/engine.py` | Loads a verified bundle; run and layer estimates, intervals, familiarity, TreeSHAP; raw-signal feature extraction |
| `serving/decision.py` | Actions, reason codes, the E8 calibration state machine |
| `serving/replay.py` | Chronological order, layer boundaries, one step, reset, resume-by-verification |
| `serving/store.py` | SQLite schema, transactions, cursor check, store lock |
| `api/app.py` | FastAPI routes, request validation, error mapping, startup checks |
| `api/metrics.py` | Prometheus registry: counters and histograms, plus a collector that reads state at scrape time |
| `dashboard/` | `client.py` (HTTP), `ui.py` (sidebar, banner, state), `charts.py`, `views/` (the five pages) |

The engineering log, with every contract, check and validation result, is in [platform_phase1_artifacts.md](platform_phase1_artifacts.md).
