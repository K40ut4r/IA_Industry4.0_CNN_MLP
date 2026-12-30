# Installation and deployment

The platform runs in Docker. It needs artifacts that are built once, from the raw dataset, by the research pipeline. The data and the artifacts are not in Git, and there is no public DVC remote, so a fresh clone builds them locally.

| Step | Needs | Produces |
|---|---|---|
| 1. Environment | conda | the `machinaiq` research environment |
| 2. Data | 9.08 GB download | `data/raw` (or `MACHINAIQ_RAW_DIR`) |
| 3. Artifacts | steps 1–2 | `artifacts/platform`, `reports/`, `data/processed` |
| 4. Containers | Docker, Compose v2, step 3 | the four services |

## 1. Research environment

```bash
git clone https://github.com/K40ut4r/IA_Industry4.0_CNN_MLP.git
cd IA_Industry4.0_CNN_MLP
conda env create -f environment.yml
conda activate machinaiq
pip install -e ".[dev,ml,pipeline,explain,platform,dashboard]"
```

These extras are enough to build the platform artifacts and run the test suite. The neural-network experiments (E2, E3) also need PyTorch:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128   # GPU build; CPU: .../whl/cpu
pip install -e ".[dl,tracking]"
```

## 2. Dataset

1. Open the [Mendeley Data page](https://data.mendeley.com/datasets/zpxs87bjt8/3) and use *Download All* (9.08 GB, CC BY 4.0).
2. Extract it so that `filelist.csv` and the `.h5` files are in one folder.
3. Point the project at that folder in one of two ways:
   - set `MACHINAIQ_RAW_DIR=/path/to/hannover_milling_v3` (it overrides `params.yaml`);
   - or link the folder as `data/raw`:

```powershell
New-Item -ItemType Junction -Path data\raw -Target "D:\path\to\hannover_milling_v3"   # Windows
```

```bash
ln -s /path/to/hannover_milling_v3 data/raw                                          # Linux / macOS
```

## 3. Build the artifacts

The platform stage depends only on the audit, the features, E1, E6 and E10, so it does not need PyTorch:

```bash
dvc repro platform_artifacts      # audit -> features -> e1_classical, e6_unfamiliar, e10_intervals -> platform_artifacts
dvc status                        # "Data and pipelines are up to date."
```

`dvc repro` with no argument rebuilds every experiment (E0–E10), including the neural networks.

The platform stage refuses to write a bundle unless it reproduces E1's predictions within 1e-9 µm, E6's scores and thresholds exactly, and E10's calibration quantiles. Its checks are recorded in `reports/platform/manifest.json`, along with each bundle's SHA-256.

Then run the tests:

```bash
pytest -q                                          # synthetic miniature; platform tests use the built artifacts
MACHINAIQ_RAW_DIR=/path/to/data pytest -q          # also the `realdata` tests
```

## 4. Start the platform

```bash
export MACHINAIQ_RAW_HOST_DIR=/path/to/hannover_milling_v3    # optional: raw-signal plots
docker compose up -d --build
docker compose ps                                              # wait for four "healthy" services
```

| Service | URL | Notes |
|---|---|---|
| Dashboard | http://127.0.0.1:8501 | starts once the API is healthy |
| API | http://127.0.0.1:8000 (`/docs`, `/health`, `/metrics`) | one Uvicorn worker |
| Grafana | http://127.0.0.1:3001 | anonymous viewer; home is *Platform overview*; `?theme=light` |
| Prometheus | http://127.0.0.1:9091 | scrape every 5 s, 15-day retention, 6 alert rules (no Alertmanager: alerts are shown, not sent) |

A clean start takes about 10 s to 75 s on a laptop. Most of it is the API checking 12 bundle hashes and, when it holds stored replays, re-verifying them. A long running replay can take a minute or more to re-verify.

**What the API container reads and writes:**
- **Read-only:** `artifacts/platform`, `reports/`, `data/processed`, and the raw dataset when `MACHINAIQ_RAW_HOST_DIR` is set.
- **Writes:** only the named volume `evidence` (SQLite) and a tmpfs `/tmp`.

Both application containers run as non-root users with read-only root filesystems.

### Configuration

| Variable | Where | Default | Meaning |
|---|---|---|---|
| `MACHINAIQ_RAW_HOST_DIR` | host, compose | `./data/raw` | raw dataset folder, mounted read-only. On Windows, give the real folder: Docker does not follow a junction |
| `MACHINAIQ_API_PORT` / `_DASHBOARD_PORT` / `_GRAFANA_PORT` / `_PROMETHEUS_PORT` | host, compose | 8000 / 8501 / 3001 / 9091 | host ports, always bound to 127.0.0.1 |
| `GRAFANA_THEME` | host, compose | `dark` | Grafana's default theme (`light` or `dark`) |
| `MACHINAIQ_STORE` | API | `/var/lib/machinaiq/evidence.sqlite` (container), `artifacts/runtime/evidence.sqlite` (local) | evidence store |
| `MACHINAIQ_RAW_DIR` | API, pipeline | `params.yaml: data.raw_dir` | raw dataset inside the process |
| `MACHINAIQ_API_URL` | dashboard | `http://api:8000` (container), `http://127.0.0.1:8000` (local) | API the dashboard calls |

### Operations

```bash
docker compose logs -f api            # startup checks, resumed or rejected replays
docker compose stop                   # stop; replays, evidence and monitoring history are kept
docker compose start                  # running replays are verified, then resumed
docker compose restart api            # same verification on the API alone
docker compose down                   # remove containers; volumes are kept
docker compose down -v                # also delete the volumes: every replay and all monitoring history
```

A single replay is reset from the dashboard or with `POST /replay/reset`. Its evidence is kept, and the next start begins at step 0.

## 5. Check a deployment

Two scripts use only the Python standard library and the Docker CLI:

```bash
# Replays every scenario through a running API and compares it with the recorded local reference (1e-9 um).
# It resets the running replay of each scenario it checks.
python scripts/platform_replay_check.py --compare reports/platform/replay_reference.json

# Full end-to-end validation (47 checks) on a separate compose project, its own ports and fresh volumes.
# It never touches the regular stack. Takes about 30 minutes.
python scripts/e2e_validate.py --out reports/platform/e2e_validation.json
```

The last validation's results are in [platform_phase1_artifacts.md](platform_phase1_artifacts.md#phase-8-end-to-end-validation).

## Running without Docker

For development, in the `machinaiq` environment:

```bash
python -m machinaiq.api                           # http://127.0.0.1:8000, store in artifacts/runtime/
streamlit run src/machinaiq/dashboard/app.py      # http://127.0.0.1:8501
```

Only one API process may use a store: a second one is refused.

## Troubleshooting

| Symptom | Cause, fix |
|---|---|
| The API exits at startup with `FileNotFoundError: …artifacts/platform/run_index.parquet` | the artifacts are not built: the manifest is in Git, but the run index and bundles it lists are DVC outputs. Run `dvc repro platform_artifacts` |
| The API exits at startup with `ArtifactError: no platform manifest …` | `reports/platform/manifest.json` is missing. Run `dvc repro platform_artifacts` |
| The API exits at startup with `ArtifactError: run index does not match its manifest hash` | `artifacts/platform` comes from a different build than the manifest. Rebuild with `dvc repro platform_artifacts` |
| `/health` lists `bundles_failed` | a bundle is missing or its hash differs from the manifest. The API still starts, but requests for that scenario get `503` with the `ArtifactError` message until it is rebuilt |
| A replay is listed in `rejected_on_startup` | its stored evidence no longer reproduces: closed as `integrity_failed`; the alert `ReplayRejectedOnStartup` fires. Start a new replay |
| Explorer: "Signals unavailable: raw dataset not available on this server" | `MACHINAIQ_RAW_HOST_DIR` is not set or is not the extracted folder |
| A port is already in use | set the matching `MACHINAIQ_*_PORT` |
| A dashboard action reports a conflict | another tab moved or replaced that replay. Refresh, then select the running replay |
