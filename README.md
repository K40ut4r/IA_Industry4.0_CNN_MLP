# MachinaIQ: Industrial Process Intelligence Platform

*From CNC milling signals to explainable, uncertainty-aware inspection decisions, with the evidence to check every one.*

[![CI](https://github.com/K40ut4r/IA_Industry4.0_CNN_MLP/actions/workflows/ci.yml/badge.svg)](https://github.com/K40ut4r/IA_Industry4.0_CNN_MLP/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue)
![Data: CC BY 4.0](https://img.shields.io/badge/data-CC%20BY%204.0-lightgrey)

MachinaIQ estimates the flank wear of milling cutters from force and controller signals and decides when a tool should be inspected. The estimate comes with an empirically calibrated interval, the decision with its reason codes. It warns when a machine looks unlike anything the model was trained on, calibrates itself on such a machine from a few inspections, and explains each estimate.

The platform replays the recorded runs of the [Hannover milling dataset](https://doi.org/10.17632/zpxs87bjt8.3) in cutting order. **It is not connected to a CNC machine**, and every screen says so.

![Operations Overview: an unseen machine (M3) flagged as unfamiliar and calibrated from 8 simulated inspections](docs/screenshots/01_operations_overview.jpg)

## Why it is built this way

The research (E0–E10) came first, and it shaped the product:

- **On a known machine, elapsed time beats every sensor model** (3.7 vs. 6.3 µm MAE). Sensors are worth deploying only where time fails: on a new machine, and near end of life.
- **On a machine never seen in training, no model transfers reliably.** That is why the platform:
  - detects an unfamiliar machine (E6, from its first layer);
  - widens its intervals there (E10, cross-machine calibration);
  - asks for calibration inspections (E8) instead of trusting the estimate.
- **Decisions use the interval, not the point estimate.** Inspecting when the upper bound reaches 100 µm missed no worn tool in any evaluation fold. The point estimate alone missed 2 of 9 unseen tools.

Full methodology and findings: [docs/research.md](docs/research.md). What none of this proves: [docs/limitations.md](docs/limitations.md).

## Architecture

```mermaid
flowchart LR
    subgraph research["Research pipeline (DVC, offline)"]
        raw[("Hannover dataset<br/>6,418 runs, HDF5")] --> audit["E0 audit<br/>run index, layers"]
        audit --> feat["features<br/>22 force + 18 controller"]
        feat --> exp["E1–E10<br/>grouped validation"]
        exp --> bundles["platform_artifacts<br/>12 scenario bundles<br/>SHA-256 manifest<br/>E1/E6 reproduced"]
    end

    subgraph runtime["Docker Compose (127.0.0.1 only)"]
        api["FastAPI service<br/>serving engine · decision engine<br/>replay controller"]
        store[("SQLite<br/>evidence store")]
        dash["Streamlit dashboard<br/>API client only"]
        prom["Prometheus<br/>6 alert rules"]
        graf["Grafana<br/>3 dashboards"]
        api <--> store
        dash -->|HTTP| api
        prom -->|"scrape /metrics"| api
        graf --> prom
    end

    bundles -->|"read-only mount"| api
    raw -.->|"optional, read-only:<br/>raw signal plots"| api
```

- **Research → artifacts:** a DVC stage packages each of the 12 evaluation scenarios into a hashed bundle. The scenarios are 3 unseen machines and 9 unseen tools. Each bundle holds the E1 Random Forest, the E6 Isolation Forest, the E10 interval quantiles and the E8 policy. The stage fails if it cannot reproduce E1 within 1e-9 µm and E6 exactly.
- **API → decisions:** the API verifies every bundle at startup and replays runs chronologically. It decides at the end of each layer: `continue_monitoring`, `inspect_now` or `calibration_inspection`, with reason codes. Every run prediction, layer decision and event is written once to a SQLite evidence store and never updated, so replays survive restarts and are re-verified before they resume.
- **Dashboard → engineer:** the dashboard only calls the API. It holds no model and makes no decision.
- **Monitoring:** Prometheus and Grafana watch the platform (requests, replay progress, inference latency, alarms, integrity), not model accuracy, which needs labels the platform does not have.

Design decisions and their reasons: [docs/architecture.md](docs/architecture.md).

## Quick start

You need Docker with Compose v2, and the built artifacts (`dvc repro platform_artifacts`, see the [deployment guide](docs/deployment.md)).

```bash
docker compose up -d --build
docker compose ps          # all four services "healthy"
```

| Service | URL |
|---|---|
| Dashboard | http://127.0.0.1:8501 |
| API (OpenAPI docs) | http://127.0.0.1:8000/docs |
| Grafana (anonymous, read-only) | http://127.0.0.1:3001 |
| Prometheus | http://127.0.0.1:9091 |

`docker compose stop` keeps every replay; `docker compose down -v` deletes them.

**A 10-minute demo** (an unseen tool, then an unseen machine): [docs/demo.md](docs/demo.md).

## What you can do with it

| Page | What it shows |
|---|---|
| **Operations Overview** | Run a replay; KPIs; the current tool's wear curve with its interval; the inspection recommendation and why; the inspection queue; operator measurements; the event log |
| **Machine Explorer** | Raw controller (500 Hz) and dynamometer (25 kHz) signals of any played run; feature trends; tool comparison; the cross-machine differences found in E4 |
| **Predictive Intelligence** | Per-layer estimates and intervals for each tool, with an optional retrospective overlay of the reference labels |
| **Engineering Investigation** | Exact TreeSHAP of any layer, from the baseline to the estimate; replay errors; the research context of the scenario |
| **Data & Model Quality** | Model provenance and bundle hash, the reproduction checks, calibration scope and limits, measured interval coverage, replay integrity |

<table>
<tr>
<td><img src="docs/screenshots/03_predictive_intelligence.jpg" alt="Predictive Intelligence"/></td>
<td><img src="docs/screenshots/04_engineering_investigation.jpg" alt="Engineering Investigation"/></td>
</tr>
<tr>
<td><img src="docs/screenshots/02_machine_explorer.jpg" alt="Machine Explorer"/></td>
<td><img src="docs/screenshots/05_data_model_quality.jpg" alt="Data and Model Quality"/></td>
</tr>
<tr>
<td><img src="docs/screenshots/06_grafana_platform_overview.jpg" alt="Grafana platform overview"/></td>
<td><img src="docs/screenshots/08_grafana_model_decisions.jpg" alt="Grafana model and decisions"/></td>
</tr>
</table>

More screenshots: [docs/screenshots](docs/screenshots).

## Results at a glance

Layer-level MAE (µm), grouped validation. A layer is about 29 runs. Details and per-fold numbers are in [docs/research.md](docs/research.md).

| Setting | Time-only | Random Forest (force) | Best neural net | Note |
|---|---|---|---|---|
| New tool, known machine (9 folds) | **3.7** (per machine) | 6.3 | 7.6 (MLP) | time wins: labels are interpolated over time |
| Unseen machine (3 folds) | 14.4 | **12.5** | 14.8 (CNN) | per machine: 9.1 / 6.2 / 22.3 |
| Unseen machine, VB ≥ 100 µm | 24.4 | **14.8** | 22–24 | where inspection decisions are made |

| Decision layer | Result |
|---|---|
| Unfamiliar machine (E6) | flagged on 9/9 unseen-machine cases, from the first layer; 1.3% false alarms on new tools of known machines |
| Intervals (E10, nominal 90%) | 97.7–100% measured coverage on known machines; 97.7% on unseen machines with cross-machine calibration (twice as wide). Measured, not guaranteed |
| Inspection rule | no worn tool missed by any interval policy; the point estimate alone missed 2 of 9 unseen tools |

## Engineering quality

- **196 tests** (`pytest`): models, decision rules, replay determinism, API integrity, isolation between replays, metrics and packaging. CI runs lint and the tests that need neither the dataset nor the built artifacts.
- **End-to-end validation** (`scripts/e2e_validate.py`): 47 checks on a fresh Docker stack. Examples:
  - all 12 scenarios equal to the local reference within 1e-9 µm;
  - no label leakage;
  - restart, persistence and tampering;
  - a corrupted bundle;
  - alerting and Grafana.
- **Integrity:**
  - bundles are hash-verified at startup and on load;
  - stored replays are re-executed and compared before they resume;
  - artifacts and the raw data are mounted read-only;
  - containers run as non-root with read-only filesystems.
- **Honesty built in:**
  - reference labels appear only on the evaluation path, marked as interpolated;
  - "unfamiliar" is never shown as "wrong";
  - there are no failure probabilities;
  - operator measurements are stored as evidence and never silently recalibrate the model.

## Repository layout

```
src/machinaiq/
  data/, features/, models/, evaluation/, analysis/   research code (E0–E10)
  pipelines/            one module per DVC stage, incl. platform_artifacts
  serving/              contract, engine, decision rules, replay controller, SQLite store
  api/                  FastAPI app and Prometheus metrics
  dashboard/            Streamlit client (pages in views/)
docker/                 Dockerfiles, pinned requirements, Prometheus and Grafana provisioning
scripts/                platform_replay_check.py, e2e_validate.py
reports/                experiment outputs (DVC) and platform reports
docs/                   research, architecture, deployment, demo, limitations, E0–E10 reports
tests/                  pytest suite (synthetic miniature; `realdata` tests need the dataset)
```

## Documentation

| Document | For |
|---|---|
| [docs/research.md](docs/research.md) | Research question, data, evaluation principles, E0–E10 findings |
| [docs/architecture.md](docs/architecture.md) | Components, data flow, technical decisions |
| [docs/deployment.md](docs/deployment.md) | Installation, building the artifacts, Docker, configuration, operations |
| [docs/demo.md](docs/demo.md) | A guided demo of two industrial scenarios |
| [docs/limitations.md](docs/limitations.md) | What the research and the platform do not show |
| [docs/platform_phase1_artifacts.md](docs/platform_phase1_artifacts.md) | Platform engineering log: contracts, checks, validation results |
| `docs/E0_…` to `docs/E10_…` | Full experiment reports |

## Data and provenance

The dataset is *Multivariate time series data of milling processes with varying tool wear and machine tools*, by Stiehl, Leibniz Universität Hannover, Mendeley Data V3, [doi:10.17632/zpxs87bjt8.3](https://doi.org/10.17632/zpxs87bjt8.3), **CC BY 4.0**. Its article is [doi:10.1016/j.dib.2023.109574](https://doi.org/10.1016/j.dib.2023.109574). The dataset is not redistributed here. Only about 120–220 of its 6,418 wear values are direct microscope measurements, and the files do not say which ones. Everything else is interpolated (see [E0](docs/E0_data_audit.md), [E9](docs/E9_label_robustness.md)).

The previous version of this repository (AI4I and casting-defect notebooks) is kept at tag [`v0-legacy`](https://github.com/K40ut4r/IA_Industry4.0_CNN_MLP/tree/v0-legacy). [research.md](docs/research.md#legacy) explains why it was replaced.
