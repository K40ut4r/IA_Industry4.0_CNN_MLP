"""Prometheus metrics of the replay platform: operations only, never wear values, labels or file names.

Monitoring answers "is the platform working": request rates and errors, replay progress and failures,
inference latency, familiarity alarms, the inspection queue and artifact integrity. It does not measure
model accuracy, because there are no live labels in production. Retrospective accuracy against the
dataset's reference labels is on the dashboard's evaluation pages, not here.

Every label value is bounded: scenario ids from the manifest, route templates (not raw paths), actions,
reason codes and states from fixed vocabularies. Each app gets its own registry, so several apps can
live in one process (the tests).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from functools import wraps

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from prometheus_client.core import GaugeMetricFamily

from machinaiq.serving.decision import CAL_STATES

NS = "machinaiq"
FAST = (0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5)
HTTP = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0)
ENGINE_CALLS = {  # InferenceEngine method -> stage label
    "run_estimate": "run_estimate",
    "layer_estimate": "layer_estimate",
    "interval": "interval",
    "familiarity": "familiarity",
    "features_from_raw": "features_from_raw",
}
REPLAY_STATUSES = ("running", "finished", "reset", "integrity_failed")


class Metrics:
    def __init__(self, service_getter: Callable):
        self.registry = CollectorRegistry(auto_describe=True)
        r = self.registry
        self.http_requests = Counter(
            f"{NS}_http_requests", "HTTP requests by route template, method and status code",
            ["route", "method", "status"], registry=r,
        )  # fmt: skip
        self.http_latency = Histogram(
            f"{NS}_http_request_duration_seconds", "HTTP request latency by route template",
            ["route", "method"], buckets=HTTP, registry=r,
        )  # fmt: skip
        self.inference_latency = Histogram(
            f"{NS}_inference_duration_seconds", "Model inference latency by stage",
            ["stage"], buckets=FAST, registry=r,
        )  # fmt: skip
        self.step_latency = Histogram(
            f"{NS}_replay_step_duration_seconds", "Latency of one replay step (one run), by scenario",
            ["scenario"], buckets=FAST, registry=r,
        )  # fmt: skip
        self.steps = Counter(f"{NS}_replay_steps", "Replay steps processed", ["scenario"], registry=r)
        self.replay_events = Counter(
            f"{NS}_replay_lifecycle", "Replay lifecycle events (started, reset, finished, refused_stale)",
            ["scenario", "event"], registry=r,
        )  # fmt: skip
        self.layers = Counter(
            f"{NS}_layers_decided", "Completed layers decided, by action", ["scenario", "action"], registry=r
        )
        self.reasons = Counter(
            f"{NS}_decision_reasons", "Reason codes attached to layer decisions", ["code"], registry=r
        )
        self.familiarity = Counter(
            f"{NS}_familiarity_decisions", "Machine familiarity decisions (E6), by outcome",
            ["scenario", "outcome"], registry=r,
        )  # fmt: skip
        self.inspection_requests = Counter(
            f"{NS}_inspection_requests",
            "Inspection requests raised by the threshold rule",
            ["scenario"],
            registry=r,
        )
        self.errors = Counter(
            f"{NS}_errors", "Handled errors by kind (config, conflict, artifact, unexpected)",
            ["kind"], registry=r,
        )  # fmt: skip
        self.operator_readings = Counter(
            f"{NS}_operator_readings", "Operator-entered inspection readings stored as evidence", registry=r
        )
        self.startup = Gauge(
            f"{NS}_startup_replays", "Replays found running at startup, by outcome (resumed, rejected)",
            ["outcome"], registry=r,
        )  # fmt: skip
        self.bundles = Gauge(
            f"{NS}_bundles", "Model bundles checked against the manifest SHA-256 at startup, by result",
            ["result"], registry=r,
        )  # fmt: skip
        self.artifact_errors = Counter(
            f"{NS}_artifact_errors", "Requests refused because an artifact failed verification", registry=r
        )
        self.up = Gauge(f"{NS}_service_start_time_seconds", "Unix time the service started", registry=r)
        r.register(_StateCollector(service_getter))

    # --- instrumentation ------------------------------------------------------------------------------
    def instrument_engine(self, engine) -> None:
        """Time the engine's inference calls on this instance (the serving code stays metric-free)."""
        if getattr(engine, "_metrics_wrapped", False):
            return
        for name, stage in ENGINE_CALLS.items():
            fn = getattr(engine, name, None)
            if fn is not None:
                setattr(engine, name, self._timed(fn, stage))
        engine._metrics_wrapped = True

    def _timed(self, fn, stage):
        hist = self.inference_latency.labels(stage)

        @wraps(fn)
        def inner(*a, **k):
            t0 = time.perf_counter()
            try:
                return fn(*a, **k)
            finally:
                hist.observe(time.perf_counter() - t0)

        return inner

    def observe_steps(self, sid: str, records, seconds: float) -> None:
        if not records:
            return
        self.steps.labels(sid).inc(len(records))
        per = seconds / len(records)
        hist = self.step_latency.labels(sid)
        for rec in records:
            hist.observe(per)
            for layer in rec.layers:
                d = layer["decision_json"]
                self.layers.labels(sid, d.get("action") or "none").inc()
                for reason in d.get("reasons", []):
                    self.reasons.labels(reason["code"] if isinstance(reason, dict) else str(reason)).inc()
            for x in rec.inspections:
                if x["kind"] == "requested":
                    self.inspection_requests.labels(sid).inc()
            for kind, payload in rec.events:
                if kind == "familiarity_decided":
                    self.familiarity.labels(sid, payload["state"]).inc()

    def exposition(self) -> bytes:
        return generate_latest(self.registry)


class _StateCollector:
    """Current platform state, read from the service at scrape time (survives restarts)."""

    def __init__(self, service_getter: Callable):
        self.svc = service_getter

    def describe(self):
        return []

    def collect(self):
        s = self.svc()
        if s is None:
            return
        progress = GaugeMetricFamily(
            f"{NS}_replay_progress_ratio",
            "Steps done / total, latest replay of each scenario",
            labels=["scenario"],
        )
        running = GaugeMetricFamily(
            f"{NS}_replay_running", "1 if the scenario has a running replay", labels=["scenario"]
        )
        replays = GaugeMetricFamily(
            f"{NS}_replays", "Replays in the evidence store, by status", labels=["status"]
        )
        queue = GaugeMetricFamily(
            f"{NS}_inspection_queue_open",
            "Open inspection requests, running replays",
            labels=["scenario", "kind"],
        )
        unfamiliar = GaugeMetricFamily(
            f"{NS}_machine_unfamiliar", "1 if the running replay's machine was judged unfamiliar (E6 alarm)",
            labels=["scenario"],
        )  # fmt: skip
        calib = GaugeMetricFamily(
            f"{NS}_calibration_state", "E8 calibration state of the running replay (1 = current state)",
            labels=["scenario", "state"],
        )  # fmt: skip
        with s.lock:
            counts = dict.fromkeys(REPLAY_STATUSES, 0)
            for row in s.store.db.execute("SELECT status, COUNT(*) FROM replays GROUP BY status"):
                counts[row[0]] = row[1]
            for status, n in counts.items():
                replays.add_metric([status], n)
            for sid in s.entries:
                r = s.store.latest_replay(sid)
                ctl = s.controllers.get(sid)
                live = (
                    ctl is not None
                    and ctl.replay_id is not None
                    and r is not None
                    and r["status"] == "running"
                )
                running.add_metric([sid], 1.0 if live else 0.0)
                if r is not None and r["n_steps"]:
                    progress.add_metric([sid], r["cursor"] / r["n_steps"])
                if not live:
                    continue
                kinds: dict[str, int] = {}
                for x in s.store.open_inspections(ctl.replay_id):
                    kinds[x["kind"]] = kinds.get(x["kind"], 0) + 1
                for kind in ("requested",):
                    queue.add_metric([sid, kind], kinds.pop(kind, 0))
                for kind, n in kinds.items():
                    queue.add_metric([sid, kind], n)
                fam = ctl.state.familiarity
                if fam in ("familiar", "unfamiliar"):
                    unfamiliar.add_metric([sid], 1.0 if fam == "unfamiliar" else 0.0)
                cal = ctl.state.calibration
                if cal is not None:
                    for state in CAL_STATES:
                        calib.add_metric([sid, state], 1.0 if cal.status == state else 0.0)
        yield from (progress, running, replays, queue, unfamiliar, calib)
