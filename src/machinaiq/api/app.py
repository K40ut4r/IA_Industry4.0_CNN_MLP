"""HTTP API over the replay controller, the evidence store and the diagnostic prediction path.

Run: ``uvicorn machinaiq.api.app:app`` (store path: ``MACHINAIQ_STORE``, default
artifacts/runtime/evidence.sqlite).

Every request names a scenario and, where needed, a run by its file name; both are checked against
the manifest and the label-free run index. No request carries a filesystem path. Responses on the
inference path never contain reference labels: those are served only by
``/replays/{id}/evaluation``, marked as the dataset's interpolated labels.

Endpoints
- GET  /health, /version, /scenarios, /scenarios/{scenario_id}
- GET  /replay/status?scenario_id=...      POST /replay/start, /replay/step, /replay/reset
- GET  /replays/{replay_id}/runs | layers | events | evaluation
- GET  /queue?scenario_id=...               POST /inspections  (operator reading of a requested inspection)
- POST /predictions                         diagnostic run-level estimate, outside any replay
"""

from __future__ import annotations

import json
import math
import os
import re
import threading
import time
from contextlib import asynccontextmanager
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field

import machinaiq
from machinaiq.api.metrics import Metrics
from machinaiq.config import PROJECT_ROOT, params, raw_dir
from machinaiq.serving.decision import StateError
from machinaiq.serving.engine import (
    ArtifactError,
    InferenceEngine,
    _sha256,
    load_bundle,
    load_manifest,
    load_run_index,
    read_signals,
)
from machinaiq.serving.replay import DEFAULTS, ConfigError, ReplayController, ReplayError
from machinaiq.serving.store import EvidenceStore

SCENARIO_RE = re.compile(r"^(LOMO-M[1-3]|LOTO-T[1-9])$")
RUN_ID_RE = re.compile(r"^M([1-3])-T([1-9])-R(\d{1,4})$")
MAX_STEPS = 500
MAX_PAGE = 1000


def run_id(machine: int, tool: int, run: int) -> str:
    """Label-free run identifier. Dataset file names encode the wear label, so the API never shows them."""
    return f"M{int(machine)}-T{int(tool)}-R{int(run)}"


def public_run(r: dict) -> dict:
    out = {k: v for k, v in r.items() if k != "filename"}
    return {"run_id": run_id(r["machine"], r["tool"], r["run"]), **out, "interval": None}


def clean(obj):
    """JSON-safe copy: non-finite floats become null."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [clean(v) for v in obj]
    if hasattr(obj, "item"):  # numpy scalars
        return clean(obj.item())
    return obj


# --- request bodies ---------------------------------------------------------------------------------
class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ReplayConfig(Strict):
    method: str = DEFAULTS["method"]
    alpha: float = DEFAULTS["alpha"]
    margin_um: float = DEFAULTS["margin_um"]
    threshold_mode: str = DEFAULTS["threshold_mode"]
    calibration_tool: int | None = None
    feature_source: str = DEFAULTS["feature_source"]


class StartRequest(Strict):
    scenario_id: str
    config: ReplayConfig = Field(default_factory=ReplayConfig)


class StepRequest(Strict):
    scenario_id: str
    n: int = Field(1, ge=1, le=MAX_STEPS)
    until_layer: bool = False  # stop early at the first step that completes a layer
    expected_replay_id: int | None = None  # refuse if the scenario's running replay is another one


class ResetRequest(Strict):
    scenario_id: str
    reason: str = Field("operator reset", max_length=200)
    expected_replay_id: int | None = None


class InspectionRequest(Strict):
    replay_id: int
    tool: int
    layer: int
    vb_um: float = Field(ge=0, le=1000)


class PredictionRequest(Strict):
    scenario_id: str
    run_id: str
    feature_source: str = "precomputed"


# Research tables the dashboard may show: aggregate metrics only (no run file names, checked by a test).
REPORTS = {
    "e1.fold_metrics": "reports/e1/fold_metrics.csv",
    "e1.summary": "reports/e1/summary.csv",
    "e4.machine_shift": "reports/e4/machine_shift.csv",
    "e4.error_by_wear": "reports/e4/error_by_wear.csv",
    "e4.tool_life": "reports/e4/tool_life.csv",
    "e6.summary": "reports/e6/summary.csv",
    "e7.importance": "reports/e7/importance.csv",
    "e7.family_importance": "reports/e7/family_importance.csv",
    "e7.machine_bias": "reports/e7/machine_bias.csv",
    "e7.feature_shift": "reports/e7/feature_shift.csv",
    "e8.summary": "reports/e8/summary.csv",
    "e10.coverage": "reports/e10/coverage.csv",
    "e10.naive_vs_cross": "reports/e10/naive_vs_cross.csv",
    "e10.policy_summary": "reports/e10/policy_summary.csv",
    "e10.alarm_effect": "reports/e10/alarm_effect.csv",
}
MAX_SIGNAL_POINTS = 4000

OPERATOR_NOTE = (
    "Operator measurement recorded. This observation is stored as evidence and has not been used to "
    "recalibrate the model."
)


class StoreLock:
    """Exclusive lock on ``<store>.lock`` for the life of the process.

    The request lock below is per process, and each replay's state lives in that process, so one store
    must be served by exactly one process: run uvicorn with a single worker. A second process (another
    worker or server) on the same store fails at startup instead of interleaving replays.
    """

    def __init__(self, store_path: str):
        self.fh = None
        if store_path == ":memory:":
            return
        path = Path(store_path).with_suffix(Path(store_path).suffix + ".lock")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.fh = open(path, "a+b")  # noqa: SIM115 - held open for the process lifetime
        try:
            if os.name == "nt":
                import msvcrt

                self.fh.seek(0)
                msvcrt.locking(self.fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(self.fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            self.fh.close()
            self.fh = None
            raise RuntimeError(
                "the evidence store is already served by another process: run a single uvicorn worker"
            ) from exc

    def release(self) -> None:
        if self.fh is None:
            return
        if os.name == "nt":
            import msvcrt

            self.fh.seek(0)
            msvcrt.locking(self.fh.fileno(), msvcrt.LK_UNLCK, 1)
        self.fh.close()
        self.fh = None


# --- service ----------------------------------------------------------------------------------------
class Service:
    """Holds the store and one controller per scenario; every call runs under one lock."""

    def __init__(self, root: Path, store_path: str, raw: Path | None = None, metrics: Metrics | None = None):
        self.root, self.raw, self.metrics = root, raw, metrics
        self.lock = threading.Lock()
        self.store_lock = StoreLock(store_path)
        self.manifest = load_manifest(root)
        self.index = load_run_index(root, self.manifest)
        self.store = EvidenceStore(store_path)
        self.entries = {e["scenario"]["scenario_id"]: e for e in self.manifest["scenarios"]}
        # Integrity at startup: every bundle's SHA-256 against the manifest (loading re-checks it).
        self.bundle_check = {"verified": [], "failed": []}
        for sid, e in self.entries.items():
            path = root / e["bundle"]["path"]
            ok = path.exists() and _sha256(path) == e["bundle"]["sha256"]
            self.bundle_check["verified" if ok else "failed"].append(sid)
        self.controllers: dict[str, ReplayController] = {}
        self.engines: dict[str, InferenceEngine] = {}
        self.resumed, self.rejected = [], []
        for r in self.store.running_replays():
            try:
                ctl = ReplayController.resume(self.store, r["replay_id"], root, raw)
            except (ReplayError, ArtifactError) as exc:
                # Inconsistent evidence is never resumed: the replay is closed and the reason recorded.
                self.store.add_event(r["replay_id"], r["cursor"], "resume_rejected", {"reason": str(exc)})
                self.store.close_replay(r["replay_id"], "integrity_failed")
                self.rejected.append(
                    {"replay_id": r["replay_id"], "scenario_id": r["scenario_id"], "reason": str(exc)}
                )
                continue
            self.adopt(r["scenario_id"], ctl)
            self.resumed.append(r["replay_id"])
        if metrics is not None:
            metrics.startup.labels("resumed").set(len(self.resumed))
            metrics.startup.labels("rejected").set(len(self.rejected))
            metrics.bundles.labels("verified").set(len(self.bundle_check["verified"]))
            metrics.bundles.labels("failed").set(len(self.bundle_check["failed"]))
            metrics.up.set(time.time())

    def adopt(self, sid: str, ctl: ReplayController) -> None:
        if self.metrics is not None:
            self.metrics.instrument_engine(ctl.engine)
        self.controllers[sid] = ctl

    def close(self) -> None:
        self.store.close()
        self.store_lock.release()

    def scenario(self, sid: str) -> dict:
        if not SCENARIO_RE.match(sid) or sid not in self.entries:
            raise HTTPException(404, f"unknown scenario {sid!r}")
        return self.entries[sid]

    def controller(self, sid: str, expected_replay_id: int | None = None) -> ReplayController:
        self.scenario(sid)
        ctl = self.controllers.get(sid)
        if ctl is None or ctl.replay_id is None:
            raise HTTPException(409, f"no replay of {sid} has been started")
        if expected_replay_id is not None and ctl.replay_id != expected_replay_id:
            if self.metrics is not None:
                self.metrics.replay_events.labels(sid, "refused_stale").inc()
            raise HTTPException(
                409,
                f"replay {expected_replay_id} is no longer the running replay of {sid} (now {ctl.replay_id})",
            )
        return ctl

    def features(self) -> pd.DataFrame:
        """Precomputed feature columns of every run (no label column is read)."""
        if not hasattr(self, "_features"):
            eng = self.engine(next(iter(self.entries)))
            cols = list(dict.fromkeys(eng.model_cols + eng.fam_cols))
            f = pd.read_parquet(
                self.root / "data" / "processed" / "features.parquet", columns=["filename", *cols]
            )
            self._features = f.set_index("filename")
        return self._features

    def played(self, replay_id: int) -> pd.DataFrame:
        """Runs already played in a replay (internal: carries file names)."""
        return pd.DataFrame(self.store.rows("run_predictions", replay_id))

    def engine(self, sid: str) -> InferenceEngine:
        if sid not in self.engines:
            self.engines[sid] = InferenceEngine(load_bundle(sid, self.root, self.manifest), raw=self.raw)
            if self.metrics is not None:
                self.metrics.instrument_engine(self.engines[sid])
        return self.engines[sid]


def step_view(rec) -> dict:
    """A step as the API returns it: no reference label (evaluation path)."""
    return {
        "step": rec.step,
        "runs": [public_run(r) for r in rec.runs],
        "layers": [layer_view(x) for x in rec.layers],
        "inspections": rec.inspections,
        "events": [{"type": t, "payload": p} for t, p in rec.events],
    }


def layer_view(x: dict) -> dict:
    iv = x["interval_json"] if isinstance(x["interval_json"], dict) else json.loads(x["interval_json"])
    d = x["decision_json"] if isinstance(x["decision_json"], dict) else json.loads(x["decision_json"])
    return {
        "tool": x["tool"],
        "layer": x["layer"],
        "n_runs": x["n_runs"],
        "estimate_um": x["estimate_um"],
        "sigma_um": x["sigma_um"],
        "interval_status": "calibrated_completed_layer",
        "interval": iv,
        "decision": d,
        "familiarity": x["familiarity"],
        "calibration_status": x["calibration_status"],
        **({"step": x["step"]} if "step" in x else {}),
    }


def create_app(root: Path = PROJECT_ROOT, store_path: str | None = None, raw: Path | None = None) -> FastAPI:
    store_path = (
        store_path
        or os.environ.get("MACHINAIQ_STORE")
        or str(root / "artifacts" / "runtime" / "evidence.sqlite")
    )
    holder: dict = {}
    metrics = Metrics(lambda: holder.get("svc"))

    @asynccontextmanager
    async def lifespan(_app):
        holder["svc"] = Service(root, store_path, raw, metrics)
        yield
        holder["svc"].close()

    app = FastAPI(title="MachinaIQ replay platform", version="0.1", lifespan=lifespan)
    app.state.metrics = metrics

    @app.middleware("http")
    async def _observe(request: Request, call_next):
        t0 = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            route = request.scope.get("route")
            template = getattr(route, "path", None) or "unmatched"  # a template, never the raw path
            metrics.http_latency.labels(template, request.method).observe(time.perf_counter() - t0)
            metrics.http_requests.labels(template, request.method, str(status)).inc()
            if status >= 500 and status != 503:
                metrics.errors.labels("unexpected").inc()

    def svc() -> Service:
        return holder["svc"]

    def reply(obj, status: int = 200) -> JSONResponse:
        return JSONResponse(clean(obj), status_code=status)

    @app.exception_handler(ConfigError)
    async def _config(_req, exc):
        metrics.errors.labels("config").inc()
        return JSONResponse({"detail": str(exc)}, status_code=422)

    @app.exception_handler(ReplayError)
    @app.exception_handler(StateError)
    async def _conflict(_req, exc):
        metrics.errors.labels("conflict").inc()
        return JSONResponse({"detail": str(exc)}, status_code=409)

    @app.exception_handler(ArtifactError)
    async def _artifact(_req, exc):
        metrics.errors.labels("artifact").inc()
        metrics.artifact_errors.inc()
        return JSONResponse({"detail": str(exc)}, status_code=503)

    # --- platform -------------------------------------------------------------------------------
    @app.get("/health")
    def health():
        s = svc()
        with s.lock:
            return reply(
                {
                    "status": "ok",
                    "scenarios": len(s.entries),
                    "running_replays": len(s.store.running_replays()),
                    "resumed_on_startup": s.resumed,
                    "rejected_on_startup": s.rejected,
                    "bundles_verified": len(s.bundle_check["verified"]),
                    "bundles_failed": s.bundle_check["failed"],
                }
            )

    @app.get("/version")
    def version_info():
        s = svc()
        try:
            pkg = version("machinaiq")
        except PackageNotFoundError:  # run from source (e.g. the container): the package's own version
            pkg = machinaiq.__version__
        bundles = {sid: e["bundle"]["sha256"] for sid, e in s.entries.items()}
        return reply(
            {
                "package": pkg,
                "bundle_version": s.manifest["bundle_version"],
                "bundles_sha256": bundles,
                "run_index_sha256": s.manifest["run_index"]["sha256"],
                "e1_tolerance": s.manifest["e1_tolerance"],
            }
        )

    @app.get("/scenarios")
    def scenarios():
        s = svc()
        out = []
        for e in s.entries.values():
            out.append(
                {
                    **e["scenario"],
                    "familiarity_thresholds": e["familiarity"]["thresholds"],
                    "interval_sources": e["intervals"]["sources"],
                    "verification": e["verification"],
                }
            )
        return reply(out)

    @app.get("/scenarios/{scenario_id}")
    def scenario(scenario_id: str):
        return reply(svc().scenario(scenario_id))

    # --- replay ---------------------------------------------------------------------------------
    @app.get("/replay/status")
    def replay_status(scenario_id: str = Query(...)):
        s = svc()
        s.scenario(scenario_id)
        with s.lock:
            ctl = s.controllers.get(scenario_id)
            if ctl is None or ctl.replay_id is None:
                last = s.store.latest_replay(scenario_id)
                return reply(
                    {
                        "scenario_id": scenario_id,
                        "status": "not_started" if last is None else last["status"],
                        "replay_id": None if last is None else last["replay_id"],
                    }
                )
            return reply(ctl.status())

    @app.post("/replay/start")
    def replay_start(req: StartRequest):
        s = svc()
        s.scenario(req.scenario_id)
        with s.lock:
            ctl = ReplayController(req.scenario_id, s.store, s.root, s.raw)
            ctl.start(req.config.model_dump())
            s.adopt(req.scenario_id, ctl)
            metrics.replay_events.labels(req.scenario_id, "started").inc()
            return reply(ctl.status(), 201)

    @app.post("/replay/step")
    def replay_step(req: StepRequest):
        s = svc()
        with s.lock:
            ctl = s.controller(req.scenario_id, req.expected_replay_id)
            t0 = time.perf_counter()
            if req.until_layer:
                recs = []
                while len(recs) < req.n and ctl.status()["status"] == "running":
                    recs += ctl.step(1)
                    if recs[-1].layers:
                        break
            else:
                recs = ctl.step(req.n)
            metrics.observe_steps(req.scenario_id, recs, time.perf_counter() - t0)
            if ctl.status()["status"] == "finished" and recs:
                metrics.replay_events.labels(req.scenario_id, "finished").inc()
            return reply({"status": ctl.status(), "steps": [step_view(r) for r in recs]})

    @app.post("/replay/reset")
    def replay_reset(req: ResetRequest):
        s = svc()
        with s.lock:
            ctl = s.controller(req.scenario_id, req.expected_replay_id)
            ctl.reset(req.reason)
            metrics.replay_events.labels(req.scenario_id, "reset").inc()
            out = ctl.status()
            del s.controllers[req.scenario_id]
            return reply(out)

    # --- evidence -------------------------------------------------------------------------------
    def _replay_row(s: Service, replay_id: int):
        r = s.store.replay(replay_id)
        if r is None:
            raise HTTPException(404, f"unknown replay {replay_id}")
        return r

    @app.get("/replays")
    def replays(scenario_id: str = Query(...)):
        s = svc()
        s.scenario(scenario_id)
        with s.lock:
            rows = s.store.list_replays(scenario_id)
        return reply([{**r, "config": json.loads(r.pop("config_json"))} for r in rows])

    @app.get("/replays/{replay_id}/runs")
    def runs(replay_id: int, offset: int = Query(0, ge=0), limit: int = Query(200, ge=1, le=MAX_PAGE)):
        s = svc()
        with s.lock:
            _replay_row(s, replay_id)
            rows = s.store.page("run_predictions", replay_id, offset, limit)
            return reply([public_run(r) for r in rows])

    @app.get("/replays/{replay_id}/layers")
    def layers(replay_id: int, offset: int = Query(0, ge=0), limit: int = Query(200, ge=1, le=MAX_PAGE)):
        s = svc()
        with s.lock:
            _replay_row(s, replay_id)
            return reply([layer_view(x) for x in s.store.page("layer_results", replay_id, offset, limit)])

    @app.get("/replays/{replay_id}/events")
    def events(replay_id: int, offset: int = Query(0, ge=0), limit: int = Query(200, ge=1, le=MAX_PAGE)):
        s = svc()
        with s.lock:
            _replay_row(s, replay_id)
            rows = s.store.page("events", replay_id, offset, limit)
            return reply([{**r, "payload": json.loads(r.pop("payload_json"))} for r in rows])

    @app.get("/replays/{replay_id}/evaluation")
    def evaluation(replay_id: int):
        """Evaluation path: the dataset's interpolated reference labels of decided layers."""
        s = svc()
        with s.lock:
            _replay_row(s, replay_id)
            rows = s.store.rows("reference_labels", replay_id)
            return reply(
                {
                    "note": "interpolated dataset labels, not microscope readings of every layer",
                    "layers": rows,
                }
            )

    # --- inspections ----------------------------------------------------------------------------
    @app.get("/queue")
    def queue(scenario_id: str = Query(...)):
        s = svc()
        with s.lock:
            ctl = s.controller(scenario_id)
            return reply({"replay_id": ctl.replay_id, "open": s.store.open_inspections(ctl.replay_id)})

    @app.post("/inspections")
    def inspection(req: InspectionRequest):
        """An operator's reading of a requested inspection. It is recorded as evidence only: it does not
        change estimates or calibration (calibration in replay uses the validated E8 procedure)."""
        s = svc()
        with s.lock:
            _replay_row(s, req.replay_id)
            n = s.store.resolve_inspection(req.replay_id, req.tool, req.layer, req.vb_um, "operator_entered")
            if n != 1:
                raise HTTPException(409, "no open requested inspection for this replay, tool and layer")
            s.store.add_event(
                req.replay_id,
                s.store.replay(req.replay_id)["cursor"],
                "inspection_recorded",
                {"tool": req.tool, "layer": req.layer, "vb_um": req.vb_um, "source": "operator_entered"},
            )
            metrics.operator_readings.inc()
            return reply(
                {
                    "status": "recorded",
                    "source": "operator_entered",
                    "used_for_recalibration": False,
                    "affects_estimates": False,
                    "message": OPERATOR_NOTE,
                },
                201,
            )

    # --- diagnostic prediction ------------------------------------------------------------------
    @app.post("/predictions")
    def predictions(req: PredictionRequest):
        """Run-level estimate for one held-out run of a scenario. Diagnostic: no layer, so no interval
        and no decision, and no replay state is touched."""
        s = svc()
        entry = s.scenario(req.scenario_id)
        m = RUN_ID_RE.match(req.run_id)
        if not m:
            raise HTTPException(422, "run_id must look like M3-T7-R12")
        machine, tool, run = (int(g) for g in m.groups())
        idx = s.index
        row = idx[(idx.machine == machine) & (idx.tool == tool) & (idx.run == run)]
        if row.empty:
            raise HTTPException(404, "run not in the run index")
        filename = row.filename.iloc[0]  # internal only
        if int(row.tool.iloc[0]) not in entry["scenario"]["held_out_tools"]:
            raise HTTPException(422, f"run is not held out in {req.scenario_id}: the model was trained on it")
        if req.feature_source not in ("precomputed", "raw"):
            raise HTTPException(422, "feature_source must be 'precomputed' or 'raw'")
        with s.lock:
            eng = s.engine(req.scenario_id)
            feats = (
                eng.features_from_raw(filename)
                if req.feature_source == "raw"
                else _precomputed(s, eng, filename)
            )
            frame = pd.DataFrame([feats])
            est = float(eng.run_estimate(frame)[0])
            fam = float(eng.familiarity_scores(frame, "cv_tools")[0])
        thr = entry["familiarity"]["thresholds"]["cv_tools"]
        return reply(
            {
                "scenario_id": req.scenario_id,
                "run_id": req.run_id,
                "tool": int(row.tool.iloc[0]),
                "layer": int(row.layer.iloc[0]),
                "run_estimate_um": est,
                "interval": None,
                "interval_status": "awaiting_completed_layer",
                "decision": None,
                "familiarity_score": fam,
                "familiarity_threshold": thr,
                "note": "diagnostic single-run estimate: intervals and decisions come per completed layer",
            }
        )

    # --- investigation ----------------------------------------------------------------------------
    @app.get("/metrics", include_in_schema=False)
    def prometheus_metrics():
        """Prometheus exposition: operational metrics only (no wear values, labels or file names)."""
        return Response(metrics.exposition(), media_type="text/plain; version=0.0.4; charset=utf-8")

    @app.get("/reports")
    def reports():
        return reply(sorted(REPORTS))

    @app.get("/reports/{key}")
    def report(key: str):
        if key not in REPORTS:
            raise HTTPException(404, f"unknown report {key!r}")
        return reply(pd.read_csv(svc().root / REPORTS[key]).to_dict("records"))

    def _played_run(s: Service, replay_id: int, rid_text: str) -> pd.Series:
        m = RUN_ID_RE.match(rid_text)
        if not m:
            raise HTTPException(422, "run_id must look like M3-T7-R12")
        machine, tool, run = (int(g) for g in m.groups())
        runs = s.played(replay_id)
        hit = runs[(runs.machine == machine) & (runs.tool == tool) & (runs.run == run)] if len(runs) else runs
        if hit.empty:
            raise HTTPException(404, "run not played in this replay yet")
        return hit.iloc[0]

    @app.get("/replays/{replay_id}/features")
    def features(replay_id: int, names: str = Query(..., max_length=2000)):
        """Feature values of the runs played so far (inputs only)."""
        s = svc()
        with s.lock:
            _replay_row(s, replay_id)
            wanted = [n for n in names.split(",") if n]
            known = set(s.features().columns)
            bad = [n for n in wanted if n not in known]
            if bad or not wanted:
                raise HTTPException(422, f"unknown feature names {bad}")
            runs = s.played(replay_id)
            if runs.empty:
                return reply([])
            f = s.features().loc[runs.filename, wanted].reset_index(drop=True)
            ids = [run_id(m, t, r) for m, t, r in zip(runs.machine, runs.tool, runs.run, strict=True)]
            out = pd.concat([runs[["step", "tool", "run", "layer", "c"]].reset_index(drop=True), f], axis=1)
            return reply(out.assign(run_id=ids).to_dict("records"))

    @app.get("/replays/{replay_id}/runs/{rid}/signals")
    def signals(replay_id: int, rid: str, max_points: int = Query(1500, ge=50, le=MAX_SIGNAL_POINTS)):
        """Raw signals of a played run, as bin means (and bin min/max) of at most ``max_points`` bins."""
        s = svc()
        with s.lock:
            _replay_row(s, replay_id)
            row = _played_run(s, replay_id, rid)
        raw = s.raw or raw_dir()
        path = raw / row.filename
        if not path.exists():
            raise HTTPException(503, "raw dataset not available on this server")
        r = read_signals(path)
        out = {}
        for group, sig, tkey in (
            ("controller", r.machine, "time_machine"),
            ("dynamometer", r.sensor, "time_sensor"),
        ):
            t = sig[tkey]
            n = len(t)
            bins = max(1, min(max_points, n))
            edges = np.linspace(0, n, bins + 1).astype(int)
            chans = {}
            for k, v in sig.items():
                if k == tkey or len(v) != n:
                    continue
                chans[k] = {
                    "mean": np.add.reduceat(v, edges[:-1]) / np.diff(edges),
                    "min": np.minimum.reduceat(v, edges[:-1]),
                    "max": np.maximum.reduceat(v, edges[:-1]),
                }
            out[group] = {
                "time_s": t[edges[:-1]].tolist(),
                "n_samples": n,
                "bins": bins,
                "channels": {k: {a: b.tolist() for a, b in v.items()} for k, v in chans.items()},
            }
        return reply({"run_id": rid, "tool": int(row.tool), "layer": int(row.layer), "signals": out})

    @app.get("/replays/{replay_id}/layers/{tool}/{layer}/explanation")
    def explanation(replay_id: int, tool: int, layer: int, top: int = Query(10, ge=1, le=40)):
        """Exact TreeSHAP attributions of a decided layer's estimate (mean over its runs), E7's method."""
        from machinaiq.analysis.explain import family_map, family_phi, tree_shap

        s = svc()
        with s.lock:
            r = _replay_row(s, replay_id)
            lay = [
                x
                for x in s.store.rows("layer_results", replay_id)
                if x["tool"] == tool and x["layer"] == layer
            ]
            if not lay:
                raise HTTPException(404, "layer not decided in this replay yet")
            runs = s.played(replay_id)
            names = runs[(runs.tool == tool) & (runs.layer == layer)].filename
            eng = s.engine(r["scenario_id"])
            X = s.features().loc[names, eng.model_cols].to_numpy(float)
        pred = eng.rf.predict(X)
        base, phi = tree_shap(eng.rf, X, pred, params()["e7"]["additivity_tol"])
        fmap = family_map(eng.model_cols, params()["e7"]["families"])
        fam = family_phi(phi, eng.model_cols, fmap).mean()
        feat = pd.Series(phi.mean(axis=0), index=eng.model_cols)
        top_feat = feat.reindex(feat.abs().sort_values(ascending=False).index)[:top]
        est = lay[0]["estimate_um"]
        if abs(base + feat.sum() - est) > 1e-6:
            raise HTTPException(500, "attributions do not add up to the layer estimate")
        return reply(
            {
                "tool": tool,
                "layer": layer,
                "n_runs": len(names),
                "estimate_um": est,
                "base_value_um": base,
                "families": [
                    {"family": k, "contribution_um": float(v)} for k, v in fam.sort_values().items()
                ],
                "features": [
                    {"feature": k, "family": fmap[k], "contribution_um": float(v)}
                    for k, v in top_feat.items()
                ],
                "method": "exact TreeSHAP (path-dependent), mean over the layer runs, uncorrected estimate",
                "note": "These values explain the model's estimate, not the physical cause of tool wear.",
            }
        )

    return app


def _precomputed(s: Service, eng: InferenceEngine, filename: str) -> dict:
    """Feature columns only (no label column is read)."""
    row = s.features().loc[filename]
    return {c: float(row[c]) for c in dict.fromkeys(eng.model_cols + eng.fam_cols)}


app = create_app()  # artifacts and store are opened at startup, not at import
