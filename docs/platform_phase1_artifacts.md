# Platform phase 1: scenario artifacts, serving and decision engines

Status: built and verified locally. Not committed. No HTTP, UI, Docker or monitoring.

## What a scenario is

The platform replays the twelve evaluated outer folds: LOMO-M1..M3 and LOTO-T1..T9.
Each fold comes from `grouped_folds`, the same function E1, E6, E8 and E10 used, so its fold index matches theirs.

A scenario may replay only the tools held out of its fold. Its model, detector and calibration are fitted on that same fold.

`artifacts/platform/<scenario>.joblib` holds one bundle per scenario. `reports/platform/manifest.json` records, for each bundle:

- training and held-out tools and machines;
- model, parameters and seed;
- the feature schema (40 model features and 18 familiarity features);
- the detector and its thresholds;
- the interval sources and calibration tools;
- the quantiles and the policy;
- references to the original reports;
- the verification results and SHA-256 hashes.

No model trained on all data is served.

## Verification: the stage fails if any check is violated

| check | requirement | result (all 12 scenarios) |
|---|---|---|
| RF test predictions vs `e1_predictions.parquet` | ≤ 1e-9 µm | max 5.7e-14 |
| time model vs E1 | ≤ 1e-9 µm | 0 |
| E6 scores, cv_tools and inner_tool | exactly equal | 0 |
| E6 thresholds | exactly equal | 0 |
| calibration quantiles vs `reports/e10/quantiles.csv` | equal | all equal |
| layer intervals A, B, C vs `e10_intervals.parquet` | ≤ 1e-9 µm | max about 6e-14 |
| layer intervals D (QRF) | see issue 1 | 2 of 1,332 bounds differ, by 0.17 µm |
| replayed decisions vs `reports/e10/policy_cases.csv`, every calibration-tool choice | equal | equal |
| features recomputed from raw HDF5 (label group dropped) | 0 | 0 |

The decision check compares the alarm, missed worn layers, unnecessary inspections and flag time.

## Differences from the experiment protocols

1. **E8 was evaluated on LOMO only.**
   - E8 rotated the calibration tool over the held-out machine's three tools and evaluated on the other two.
   - The decision engine applies the offset as E10's policy simulation did. Other tools are marked `e8_target_tool`. The calibration tool's layers after layer 8 are marked `e10_policy_extension`, because E8 never evaluated those layers.
   - In LOTO, E6 never raised the machine alarm (0 of 9 scenarios), so calibration is not triggered there.
   - If a LOTO machine were ever flagged, the offset would be unvalidated for that case.
2. **The calibration tool is a replay choice.**
   - E8 and E10 averaged over every possible calibration tool. A replay has to choose one.
   - Each contract lists `calibration_tool_options`. The default `replay_tool_order` is ascending tool id, with the calibration tool cut first.
   - The tests replay every option.
3. **There are two E6 detectors per scenario.**
   - The cv_tools detector is fit on the full training fold, the same fold as the Random Forest. It is primary, as in E10, and its threshold was chosen after seeing the results.
   - The inner_tool detector is pre-registered. It is a different fit, on the training fold minus one inner validation tool.
   - Both are stored, and the manifest names which one is primary.
4. **Layer boundaries come from the tool's X position.**
   - E0 derives them from tool-path resets, not from labels.
   - Replay can therefore tell when a layer is complete without seeing wear.
   - The replay index (`run_index.parquet`) has no wear columns, and the loader refuses an index that has them.
5. **CV+ is not served.** It needs all nested models, and at 90% it gives infinite bounds (E10). The served methods are abs, band, norm and qrf.
6. **Size and runtime:**
   - 12 bundles total 109.9 MB plus a 0.1 MB run index with compression level 3, 6.9 to 9.9 MB each.
   - The stage takes about 1 minute.
   - The two consistency tests take about 3.5 minutes.

## Unresolved

1. **E10's `qrf_quantiles` depends on the batch.**
   - It takes one cumulative sum over the whole test batch.
   - So, wherever a run's cumulative weight ties a quantile exactly, the run's quantile depends on rounding from other runs in the same batch.
   - Serving computes each layer on its own, so method D matches E10 except for 2 of 1,332 bounds. Each of those differs by one label step averaged over the layer (0.17 µm).
   - Methods A to C, including the primary policy method abs, are exact.
   - Making D exact would mean changing `analysis/intervals.py` and rerunning E10. That is not done without approval.
2. **Simulated inspections are not microscope readings.** In replay they read the dataset's interpolated label and are recorded as `simulated_from_dataset`. Operator entries are recorded separately, and their evidence says they are not equivalent to the E8 replay.

# Phase 3: replay controller and evidence store

Status: built and tested locally. Not committed. There is no HTTP yet; the future `/replay/*` endpoints will call these methods.

## Order and steps (`serving/replay.py`)

- **Tool order.** The held-out tools are cut one after another, calibration tool first, then the others in ascending id. Within a tool, runs play in run order. The dataset has no clock across tools, so this order is a convention.
- **One run per step.** Each step reads the run's features, then computes the run estimate and the provisional layer mean. Its interval is `null` and its status is `awaiting_completed_layer`.
- **Layer completion.** A layer completes when the next run starts a new layer or another tool, and a final step closes the last layer.
  - That step computes the E10 interval, decides familiarity (first layer only), makes the decision and handles inspections.
  - Only after that does it record the layer's reference label.
- **No look-ahead.** No future run is looked at.
  - Calibration expects layers 0 to 7 of the calibration tool, without consulting how many layers that tool has.
  - If the tool ends before layer 8, the state becomes `insufficient_measurements`.
- **Options are a closed set:** method, alpha, margin (an evaluated margin only), threshold mode, calibration tool (from the contract) and feature source.
  - Feature source is `precomputed` (feature columns only) or `raw` (recomputed from HDF5).
  - Unknown options are refused, and no option is a file path.

## Store (`serving/store.py`, stdlib SQLite)

- **Tables:**
  - `model_versions`, `replays` (status, configuration, bundle hash, cursor);
  - `run_predictions`, `layer_results` (interval, decision with reason codes, decision value);
  - `inspections` (calibration inspections done and simulated; requested inspections left open);
  - `reference_labels` (evaluation path only), `events`.
- **Uniqueness.** A run can be stored only once per replay, and a layer decided only once. The cursor moves by one step under a compare-and-set, and each step is one transaction.
- **Reset.** A reset closes the replay and invalidates its calibration, but keeps its evidence. A new start gets a new `replay_id` and begins at the first run.
- **Resume.** Resume re-runs the stored steps, checks every estimate and decision against the store, and refuses tampered evidence.

## Checks

- Determinism: two replays with the same configuration store identical evidence, ignoring ids and timestamps.
- A resumed replay ends identical to an uninterrupted one.
- Full replays of every scenario match `reports/e10/policy_cases.csv`.
- Tests: `tests/test_replay.py`.

# Phase 4: HTTP API (`src/machinaiq/api/app.py`)

Status: built and tested locally. Not committed.

- **Install and run.** Install with the `platform` extra (FastAPI, uvicorn, pydantic); the research extras and CI are unchanged. Run `uvicorn machinaiq.api.app:app`. The store defaults to `artifacts/runtime/evidence.sqlite` and can be overridden with `MACHINAIQ_STORE`.
- **Endpoints:**
  - `GET /health`, `/version`, `/scenarios`, `/scenarios/{id}`;
  - `GET /replay/status`, `POST /replay/start`, `/replay/step` (1–500 steps), `/replay/reset`;
  - `GET /replays/{id}/runs`, `/layers`, `/events`, `/evaluation`;
  - `GET /queue`, `POST /inspections`, `POST /predictions` (diagnostic).
- **Inputs:** only scenario ids and label-free run ids (`M3-T7-R12`).
  - Dataset file names encode the wear label (`…VB55.h5`), so the API never accepts or returns them; the store keeps them internally for audit.
  - Request bodies refuse unknown fields, and no field is a filesystem path.
  - `/predictions` refuses a run its scenario's model was trained on.
- **Labels:** inference responses never contain a label. Reference labels are served only by `/replays/{id}/evaluation`, marked as interpolated dataset labels.
- **Operator readings:** `POST /inspections` records an operator's reading of an open requested inspection as `operator_entered` evidence. It does not change estimates or calibration; calibration in replay is the validated E8 procedure on simulated inspections.
- **Concurrency and restarts:** one lock serialises all calls. On startup the API resumes running replays and verifies them against the store.
- **Errors:** 404 unknown scenario, replay or run; 409 state conflicts; 422 invalid requests or options; 503 artifact mismatch.
- **Tests:** `tests/test_api.py` runs against a live uvicorn server on localhost; no new test dependency.

## Deployment and integrity (Phase 4 review)

- **One process per store.**
  - Replay state lives in the API process, and one in-process lock serialises requests.
  - The server takes an exclusive lock on `<store>.lock` at startup. A second worker or server on the same store is refused.
  - Run it with `python -m machinaiq.api`, which always starts one uvicorn worker. Multi-worker deployment is not supported in this release.
- **Resume checks every stored field.** It replays deterministically and compares every stored field of every step:
  - run predictions, layer results (interval and decision JSON), inspections and reference labels;
  - plus any rows past the cursor.
  - A replay that does not match is closed as `integrity_failed`, with a `resume_rejected` event, and reported in `/health`. It is never resumed.
- **Operator readings.** The `POST /inspections` response states: *"Operator measurement recorded. This observation is stored as evidence and has not been used to recalibrate the model."* (`used_for_recalibration: false`). The replay status and layer results are unchanged by it.
- **Tests (`tests/test_api_integrity.py`, live servers):**
  - four simultaneous step requests give steps 0–99 with no gap or repeat;
  - reset then replay, and a server restart mid-layer, both give evidence identical to an uninterrupted replay;
  - five kinds of tampering are rejected;
  - a second process is refused;
  - no inference response contains a label key, a file name or `VB`, and every `vb_um` is tagged with its source;
  - an operator reading changes nothing else.
- **Inspection readings in responses.** Calibration inspections in replay show their simulated reading (`vb_um`, `source: simulated_from_dataset`), because the E8 procedure consumes it. All other reference labels are served only by `/evaluation`.

# Phase 5: dashboard (`src/machinaiq/dashboard/`)

Status: built and tested locally. Not committed.

- **Install and run.** Install with the `dashboard` extra (streamlit 1.69.0, plotly 7.3.0, requests). Start the API, then run `streamlit run src/machinaiq/dashboard/app.py`. The API address is `MACHINAIQ_API_URL`, default `http://127.0.0.1:8000`.
- **An API client only.** A test checks that no dashboard module imports the serving, model, analysis, feature or pipeline code, scikit-learn, joblib, h5py or shap, or reads parquet files. Every number on screen comes from the API.
- **Banner.** Every page shows a permanent "HISTORICAL DATA REPLAY" banner: the data are recorded runs, and nothing is connected to a CNC machine or live telemetry.
- **Pages:**
  1. *Operations Overview*:
     - replay configuration (evaluated options only) and controls: start, one run, next layer, 100 runs, run to end, reset;
     - machine familiarity, the E8 calibration state with its inspection count, and the latest decision with its reason codes;
     - the inspection queue with operator entry (showing the evidence-only message), and the event log.
  2. *Machine Explorer*:
     - raw controller and dynamometer signals of a played run (bin mean with min–max band);
     - feature trends over contact time and per-tool distributions;
     - E4 cross-machine shifts, labelled as research diagnostics.
  3. *Predictive Intelligence*:
     - per tool: completed-layer estimates (marked as E8-corrected once calibrated) with their interval band, plus uncorrected run estimates of the layer in progress, which have no interval;
     - the threshold and margin, a decision table, and a "why this decision" panel with the interval method, calibration source and k/n;
     - reference labels are off by default; switching them on draws a separate dotted series marked "evaluation only".
  4. *Engineering Investigation*:
     - exact TreeSHAP attributions of a decided layer's (uncorrected) estimate, by family and by feature, computed by the API with E7's `tree_shap`;
     - replay errors against the reference labels, under a "retrospective evaluation" heading;
     - this fold's E1–E3 errors, and E7 machine bias for LOMO.
  5. *Data & Model Quality*:
     - provenance: contract, model, detector thresholds, bundle hash and reproduction results;
     - calibration scope and limits; E10 empirical coverage;
     - replay integrity: resumed or rejected replays, and every replay of the scenario.
- **New API endpoints:**
  - `GET /replays` (by scenario);
  - `POST /replay/step` with `until_layer`;
  - `GET /reports`, `GET /reports/{key}` (a fixed whitelist of research tables);
  - `GET /replays/{id}/features` (played runs and known feature names only);
  - `GET /replays/{id}/runs/{run_id}/signals` (played runs only);
  - `GET /replays/{id}/layers/{tool}/{layer}/explanation` (decided layers only; checks that the attributions add up to the estimate).
- **Tests:** `tests/test_dashboard.py` (every page against a live API, before and during an unfamiliar replay, plus one button driving the API) and `tests/test_api_investigation.py`.

## Phase 5 review checks

- **Replay isolation:**
  - The sidebar has a replay selector. Every page reads evidence by the selected replay id only. A closed replay is read-only, and its state is rebuilt from its own evidence.
  - Each dashboard action carries the replay id the page showed. The API refuses with 409 a step or reset whose `expected_replay_id` is no longer the scenario's running replay, so a stale browser tab cannot step a replay another session started.
  - `tests/test_isolation.py` checks four things. Two scenarios played interleaved, with one reset and restarted midway, give the same evidence as each played alone. Stale ids are refused. A page refresh shows the API's state. Of two dashboard sessions, a stale one cannot act on the other's replay, and switching replays shows each one's own state.
- **SHAP wording:** the page says "These values explain the model's estimate, not the physical cause of tool wear." It shows the baseline (expected model output on the training data), the sum of contributions, the model estimate (baseline + sum) and, once calibrated, the decision estimate after the E8 offset. All values are in µm of VB, and a waterfall goes from the baseline to the estimate.
- **Coverage wording:** coverage figures are tied to their scope: this dataset, its held-out folds, interpolated labels. They are not a prediction for other machines; the 97.7% cross-machine figure is named as an example.

# Phase 6: packaging (`compose.yaml`, `docker/`)

Two images; the research environment is not changed.

| Service | Image contents | Reads | Writes |
|---|---|---|---|
| `api` | `src/machinaiq`, `params.yaml`, `configs/`, pinned API dependencies | `artifacts/platform`, `reports/`, `data/processed`, optional raw HDF5: all mounted **read-only** | the evidence store, in the named volume `evidence` |
| `dashboard` | `src/machinaiq/__init__.py` and `src/machinaiq/dashboard` only, pinned dashboard dependencies (no scikit-learn, SHAP or model code) | the API over HTTP | nothing |

- **Pins:**
  - `docker/requirements-{api,dashboard}.txt` pin each service's direct dependencies.
  - `docker/constraints.txt` pins every distribution at the version installed in the local `machinaiq` environment, so transitive versions cannot drift.
  - Installs are wheel-only (`--only-binary=:all:`). Every pinned version was checked to have a Linux x86_64 wheel for CPython 3.11 on PyPI.
  - `tests/test_packaging.py` fails if a pin and the local environment disagree.
- **Process model:**
  - The API runs `python -m machinaiq.api`, which configures one Uvicorn worker. The store lock also refuses a second process.
  - Both containers run as non-root users with read-only root filesystems; only `/tmp` and the evidence volume are writable.
  - Ports are bound to 127.0.0.1.
- **Startup:** the API's health check calls `/health`, and the dashboard starts only once the API is healthy. At startup the API resumes running replays after verifying them, or closes them as `integrity_failed`, as in Phase 4.
- **Configuration:**
  - `MACHINAIQ_STORE`, `MACHINAIQ_RAW_DIR` and `MACHINAIQ_API_URL` are set in the compose file.
  - `MACHINAIQ_RAW_HOST_DIR` points at the raw dataset on the host. It is optional: without it, the raw-signal plots report that the data are unavailable.

## Run

The host needs Docker with Compose v2, and the DVC outputs present (`artifacts/platform`, `reports/`, `data/processed`, from `dvc pull` or `dvc repro`).

```
docker compose up -d --build        # dashboard http://127.0.0.1:8501, API http://127.0.0.1:8000
docker compose ps                   # both services should become "healthy"
docker compose logs -f api
docker compose stop                 # stop; replays and evidence are kept
docker compose start                # running replays are verified and resumed
docker compose down                 # remove containers; the evidence volume is kept
docker compose down -v              # remove containers and the evidence volume (every replay)
```

A single replay is reset from the dashboard or with `POST /replay/reset`. Its evidence is kept, and the next start begins from step 0.

## Packaged = local check

`scripts/platform_replay_check.py` replays scenarios end to end through any API and records or compares every run estimate, layer estimate, interval, decision and state. It needs only the standard library. `reports/platform/replay_reference.json` holds the local (Windows) run of all 12 scenarios. Against the containers:

```
python scripts/platform_replay_check.py --api http://127.0.0.1:8000 --compare reports/platform/replay_reference.json
docker compose restart api
python scripts/platform_replay_check.py --api http://127.0.0.1:8000 --compare reports/platform/replay_reference.json
```

The comparison tolerance is 1e-9 µm, and a different set of model bundles is refused.

**Result** (Docker 29.10.2, Compose v5.8.1, WSL 2; images `machinaiq-api:0.1.0` 1.26 GB and `machinaiq-dashboard:0.1.0` 927 MB):
- **Clean start:** both services were healthy within about 10 s of `up` on a fresh volume. `/version` served the same bundle hashes as the local manifest.
- **Packaged = local:** all 12 scenarios replayed end to end in the containers match the local Windows reference. Every run estimate, layer estimate, interval, decision, state and event was compared within 1e-9 µm: ALL MATCH.
- **Restart mid-replay:**
  - The API container was restarted with LOMO-M3 at step 700 (calibrated) and with LOTO-T8 at step 300.
  - Each replay was verified and resumed (`resumed_on_startup`, nothing rejected), with the same status as before the restart.
  - Finishing them gave runs and layers identical to the reference.
- **Persistence:** replays survive `stop`/`start` and `down`/`up`. `down -v` removes the volume, and the next start has no replays.
- **Read-only:** writes into `artifacts/platform`, `reports`, `data/processed`, the raw data and the code fail inside the API container. Only the evidence volume is writable. The API runs as uid 10001.
- **Dashboard isolation:** the dashboard container has no scikit-learn and only `machinaiq/__init__.py` and `machinaiq/dashboard`.
- **Browser:** a LOMO-M3 replay driven from the containerised dashboard showed the same state as locally: unfamiliar machine, E8 calibrated after 8 inspections, offset −44.7 µm. Rebuilding the dashboard container mid-replay lost nothing, because the state is read back from the API.

# Phase 7: monitoring (`src/machinaiq/api/metrics.py`, `docker/prometheus`, `docker/grafana`)

Monitoring answers one question: is the platform working? It covers requests, replays, inference, integrity and the inspection queue. It does **not** measure model accuracy, because a deployment has no live wear labels. Retrospective accuracy against the dataset's interpolated labels stays on the dashboard's evaluation pages. Every Grafana dashboard says so in its header.

## Metrics (`GET /metrics`, Prometheus text format)

| Area | Metrics |
|---|---|
| HTTP | `machinaiq_http_requests_total{route,method,status}`, `machinaiq_http_request_duration_seconds{route,method}`; `route` is the route template (`/replays/{replay_id}/layers`), never the raw path |
| Replay pipeline | `machinaiq_replay_steps_total{scenario}`, `machinaiq_replay_step_duration_seconds{scenario}`, `machinaiq_replay_lifecycle_total{scenario,event}` (started, reset, finished, refused_stale), `machinaiq_replay_progress_ratio`, `machinaiq_replay_running`, `machinaiq_replays{status}` |
| Inference | `machinaiq_inference_duration_seconds{stage}` (run_estimate, layer_estimate, interval, familiarity, features_from_raw) |
| Decisions | `machinaiq_layers_decided_total{scenario,action}`, `machinaiq_decision_reasons_total{code}`, `machinaiq_familiarity_decisions_total{scenario,outcome}`, `machinaiq_machine_unfamiliar`, `machinaiq_calibration_state{scenario,state}`, `machinaiq_inspection_queue_open`, `machinaiq_inspection_requests_total`, `machinaiq_operator_readings_total` |
| Integrity | `machinaiq_bundles{result}`: every bundle's SHA-256 is checked against the manifest at startup and also reported in `/health`. Also `machinaiq_artifact_errors_total`, `machinaiq_startup_replays{outcome}` (resumed, rejected), `machinaiq_errors_total{kind}` (config, conflict, artifact, unexpected) |

- **No sensitive values:** metrics carry no wear value, reference label, interval bound, run identity or file name. Label values come from fixed vocabularies: manifest scenario ids, route templates, actions, reason codes and states.
- **Process model:** each app instance has its own registry. State gauges are read from the evidence store at scrape time, so they are correct after a restart. Counters restart at zero.
- **Serving code unchanged:** inference timing wraps the engine instance inside the API layer.
- **Tests:** `tests/test_metrics.py` checks that the metrics agree with a replay (steps, layers, familiarity, calibration, inference counts, finished replays). It checks that labels are bounded and that routes are templates, and that the exposition contains no label, file name, run id or wear field.

## Prometheus and Grafana (compose services `prometheus`, `grafana`)

- **Images:**
  - `prom/prometheus:v3.17.0` scrapes `api:8000/metrics` every 5 s and keeps 15 days in the `prometheus-data` volume.
  - `grafana/grafana:13.0.16` keeps its state in the `grafana-data` volume.
- **Alert rules** (`docker/prometheus/alerts.yml`, checked with `promtool`):
  - the API is down;
  - a bundle failed verification;
  - a replay was rejected at startup;
  - unexpected 5xx responses;
  - slow replay steps;
  - inspection requests are open.
- **Grafana access:**
  - The data source and three dashboards are provisioned read-only, in the "MachinaIQ" folder.
  - Anonymous Viewer access, no login form, and no analytics or update checks.
- **Dashboards** (`docker/grafana/build_dashboards.py` generates the JSON):
  - *Platform overview* is the home dashboard: service state, bundles, startup recovery, replays, alarms, and HTTP rates, latency and errors.
  - *Replay pipeline*: progress per scenario, replays by status, throughput, step latency, lifecycle events and integrity.
  - *Model and decisions*: inference latency by stage, familiarity, E8 calibration state, the inspection queue, actions, reason codes and operator readings.
- **Light and dark:** Grafana follows `GRAFANA_THEME` (default dark). Add `?theme=light` or `?theme=dark` to any dashboard URL.
- **Host ports** are bound to 127.0.0.1 and can be changed: `MACHINAIQ_API_PORT` (8000), `MACHINAIQ_DASHBOARD_PORT` (8501), `MACHINAIQ_GRAFANA_PORT` (3001), `MACHINAIQ_PROMETHEUS_PORT` (9091). The Grafana and Prometheus defaults avoid 3000 and 9090, which other local stacks often use.
- **Single-lock latency:** while replay steps run, `/health` and `/metrics` wait for the single replay lock. Their p95 latency in Grafana shows it, which is the documented one-worker design.

## Dashboard theme (`.streamlit/config.toml`)

- **Themes:** light and dark themes are defined. The default follows the operating system, and viewers switch under Settings. Fonts are Streamlit's bundled ones, so there are no external requests.
- **Operations Overview layout:**
  - KPI cards: replay, progress, familiarity, E8 calibration, open requests;
  - a wear-evolution chart of the current tool (completed-layer band and threshold);
  - an *Inspection recommendation* card with the action, estimate, interval (method and nominal empirical target) and the reason codes behind it.
- **Wording kept out:** the redesign doesn't use "real-time", "connected", "95%", "split conformal", time-to-threshold forecasts or "tool healthy". None of them is supported by the platform.

# Phase 8: end-to-end validation

```bash
MACHINAIQ_RAW_HOST_DIR=/path/to/hannover_milling_v3 python scripts/e2e_validate.py --out reports/platform/e2e_validation.json
```

The script uses only the standard library and the Docker CLI. It builds and starts its own compose project, `machinaiq-e2e`, on ports 8100/8601/3101/9191 with fresh volumes, so the regular `machinaiq` stack and its data are never touched. It removes that project and its volumes at the end (`--keep` leaves it running). Exit status 0 means every check passed. The last run's report is in `reports/platform/e2e_validation.json`: **47/47 checks passed**.

| Area | What is checked |
|---|---|
| Clean start | All four services healthy from empty volumes (74 s, including the image build check); 12/12 bundle hashes verified; served bundle and run-index hashes equal the reference build |
| All scenarios | All 12 scenarios (3 LOMO, 9 LOTO) replayed through the containers equal `replay_reference.json` within 1e-9 µm: runs, layers, intervals, decisions and event sequence |
| Label leakage | No inference response (status, runs, layers, events, queue, explanation, features, signals, `/predictions`) carries a file name, a `VB…` wear label or a reference field. `/metrics` carries no run id, file name or wear value. A prediction on a training run is refused. Reference labels appear only under `/replays/{id}/evaluation`, marked `interpolated_dataset_label` |
| Failure handling | 404/409/422 for unknown scenarios, replays or reports, invalid configs, unknown fields, oversized steps, malformed or path-traversal run ids, and stepping without a replay. A stale replay id gets 409. 8 concurrent step requests give 200 runs, in order, with no duplicate and no skip |
| Restart and persistence | API restart with a 1,200-step replay in progress: verified, resumed at the same cursor (87 s), finished identical to the reference. Replays survive stop/start of the whole stack. A stored layer edited in SQLite is rejected at startup and closed as `integrity_failed`, not resumed |
| Artifact integrity | A one-byte corruption of a bundle copy: detected at startup (1 failed, 11 verified) and refused on load |
| Monitoring | Prometheus target up; 6 alert rules loaded; `ReplayRejectedOnStartup` fires after the tamper test; Prometheus replay counts equal the API's; Grafana serves the 3 dashboards; all 36 panel queries are valid PromQL |
| Resources | Snapshot below |

**Resource usage** (WSL 2, 7.65 GiB available to Docker, while a replay is stepping):

| Container | CPU | Memory | Image |
|---|---|---|---|
| api | ~92–109% (one core, single worker) | 355–440 MiB | 1.27 GB |
| dashboard | <3% | ~80 MiB | 927 MB |
| prometheus | <1% | 50–85 MiB | 401 MB |
| grafana | <2% | 170–210 MiB | 1.5 GB |

Volumes after the full run: evidence 3.8 MB, Prometheus 3.3 MB, Grafana 51 MB.

**Checked by hand in the browser:**
- All five dashboard pages load without errors.
- With the API container stopped, the dashboard shows "Platform API unavailable" with no traceback, and it recovers when the API is back. Replays in progress are verified and resumed on API restart.

**Timing caveat:** scenario replay times are wall-clock, 29–278 s on this laptop. In the recorded run, LOTO-T5 shows 16,622 s because the laptop slept for 4 h 33 min (battery critical). The replay continued after the wake and still matched the reference. The report's `notes` field records this.

**Not covered:**
- No load testing beyond 8 concurrent clients. The single-worker design serialises replay steps, so `/health` and `/metrics` latency rises to about 1 s while a long step runs.
- No live CNC connection and no new microscope inspections: all evidence is the historical dataset.
