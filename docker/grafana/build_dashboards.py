# ruff: noqa: E501  (PromQL queries and panel text are kept on one line each)
"""Generate the provisioned Grafana dashboards (docker/grafana/dashboards/*.json).

    python docker/grafana/build_dashboards.py

The JSON is committed; this script is its source. Dashboards follow Grafana's light or dark theme.
"""

from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).parent / "dashboards"
DS = {"type": "prometheus", "uid": "prometheus"}
NOTE = (
    "**HISTORICAL DATA REPLAY**: recorded runs of the Hannover milling dataset; nothing here is connected to a "
    "CNC machine. These panels monitor whether the platform works (requests, replays, inference, integrity). "
    "They do not measure model accuracy: there are no live wear labels. Retrospective accuracy is on the "
    "dashboard's evaluation pages."
)
GREEN, AMBER, RED, BLUE, GREY = "green", "#F2A93B", "red", "#5794F2", "#8E8E8E"


class Board:
    def __init__(self, uid: str, title: str, description: str):
        self.uid, self.title, self.description = uid, title, description
        self.panels: list[dict] = []
        self.y = 0
        self.x = 0
        self.row_h = 0
        self.next_id = 1

    def _place(self, w: int, h: int) -> dict:
        if self.x + w > 24:
            self.x, self.y, self.row_h = 0, self.y + self.row_h, 0
        pos = {"x": self.x, "y": self.y, "w": w, "h": h}
        self.x += w
        self.row_h = max(self.row_h, h)
        return pos

    def newline(self):
        if self.x:
            self.x, self.y, self.row_h = 0, self.y + self.row_h, 0

    def add(self, panel: dict, w: int, h: int):
        panel = {"id": self.next_id, "gridPos": self._place(w, h), "datasource": DS, **panel}
        self.next_id += 1
        self.panels.append(panel)

    def section(self, title: str):
        self.newline()
        self.panels.append({"id": self.next_id, "type": "row", "title": title, "collapsed": False,
                            "gridPos": {"x": 0, "y": self.y, "w": 24, "h": 1}, "panels": []})  # fmt: skip
        self.next_id += 1
        self.y += 1

    def text(self, content: str, w=24, h=3):
        self.add({"type": "text", "title": "", "options": {"mode": "markdown", "content": content}}, w, h)

    def json(self) -> dict:
        return {
            "uid": self.uid,
            "title": self.title,
            "description": self.description,
            "tags": ["machinaiq"],
            "timezone": "browser",
            "schemaVersion": 39,
            "version": 1,
            "editable": False,
            "graphTooltip": 1,
            "refresh": "10s",
            "time": {"from": "now-30m", "to": "now"},
            "links": [
                {"type": "dashboards", "tags": ["machinaiq"], "asDropdown": False, "title": "MachinaIQ"}
            ],
            "templating": {"list": []},
            "annotations": {"list": []},
            "panels": self.panels,
        }


def target(expr: str, legend: str = "", instant: bool = False) -> dict:
    t = {"datasource": DS, "expr": expr, "legendFormat": legend or "__auto", "refId": "A"}
    if instant:
        t.update(instant=True, range=False)
    return t


def targets(*pairs) -> list[dict]:
    out = []
    for i, (expr, legend) in enumerate(pairs):
        t = target(expr, legend)
        t["refId"] = chr(65 + i)
        out.append(t)
    return out


def stat(title, expr, unit="none", steps=None, desc="", mappings=None, decimals=None, legend=""):
    defaults = {
        "unit": unit,
        "color": {"mode": "thresholds"},
        "thresholds": {"mode": "absolute", "steps": steps or [{"color": BLUE, "value": None}]},
        "mappings": mappings or [],
    }
    if decimals is not None:
        defaults["decimals"] = decimals
    return {
        "type": "stat",
        "title": title,
        "description": desc,
        "targets": [target(expr, legend, instant=True)],
        "fieldConfig": {"defaults": defaults, "overrides": []},
        "options": {"reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False},
                    "colorMode": "background", "graphMode": "none", "textMode": "auto", "justifyMode": "center"},
    }  # fmt: skip


def series(
    title, tgts, unit="none", desc="", stack=False, bars=False, legend_calcs=("mean", "max", "lastNotNull")
):
    return {
        "type": "timeseries",
        "title": title,
        "description": desc,
        "targets": tgts,
        "fieldConfig": {
            "defaults": {
                "unit": unit,
                "custom": {
                    "drawStyle": "bars" if bars else "line",
                    "lineWidth": 2,
                    "fillOpacity": 25 if (stack or bars) else 12,
                    "gradientMode": "opacity",
                    "showPoints": "never",
                    "spanNulls": True,
                    "stacking": {"mode": "normal" if stack else "none", "group": "A"},
                },
                "color": {"mode": "palette-classic"},
            },
            "overrides": [],
        },
        "options": {
            "legend": {"displayMode": "table", "placement": "bottom", "calcs": list(legend_calcs)},
            "tooltip": {"mode": "multi", "sort": "desc"},
        },
    }


def bargauge(title, expr, legend, unit="none", max_=None, desc="", steps=None):
    defaults = {"unit": unit, "min": 0, "color": {"mode": "thresholds"},
                "thresholds": {"mode": "absolute", "steps": steps or [{"color": BLUE, "value": None}]}}  # fmt: skip
    if max_ is not None:
        defaults["max"] = max_
    return {
        "type": "bargauge",
        "title": title,
        "description": desc,
        "targets": [target(expr, legend, instant=True)],
        "fieldConfig": {"defaults": defaults, "overrides": []},
        "options": {"orientation": "horizontal", "displayMode": "gradient", "showUnfilled": True,
                    "reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False},
                    "valueMode": "color", "namePlacement": "left", "sizing": "auto"},
    }  # fmt: skip


def table(title, expr, desc="", rename=None, hide=("Time", "__name__", "instance", "job")):
    return {
        "type": "table",
        "title": title,
        "description": desc,
        "targets": [{**target(expr, instant=True), "format": "table"}],
        "transformations": [
            {
                "id": "organize",
                "options": {"excludeByName": dict.fromkeys(hide, True), "renameByName": rename or {}},
            }
        ],
        "fieldConfig": {"defaults": {}, "overrides": []},
        "options": {"showHeader": True, "cellHeight": "sm"},
    }


OK_BAD = [{"color": GREEN, "value": None}, {"color": RED, "value": 1}]
P95 = "histogram_quantile(0.95, sum by (le, {by}) (rate({m}_bucket[$__rate_interval])))"
P50 = "histogram_quantile(0.50, sum by (le, {by}) (rate({m}_bucket[$__rate_interval])))"


def overview() -> dict:
    b = Board(
        "machinaiq-overview", "MachinaIQ · Platform overview", "Health of the replay platform at a glance."
    )
    b.text(NOTE)
    b.section("Service")
    b.add(stat("API", 'up{job="machinaiq-api"}', steps=[{"color": RED, "value": None}, {"color": GREEN, "value": 1}],
               mappings=[{"type": "value", "options": {"0": {"text": "DOWN"}, "1": {"text": "UP"}}}]), 4, 4)  # fmt: skip
    b.add(stat("Uptime", "time() - machinaiq_service_start_time_seconds", unit="s", decimals=0), 4, 4)
    b.add(stat("Bundles OK", 'machinaiq_bundles{result="verified"}', desc="SHA-256 of each model bundle "
               "checked against the manifest at startup.", steps=[{"color": RED, "value": None},
               {"color": GREEN, "value": 12}]), 4, 4)  # fmt: skip
    b.add(stat("Bundle errors", 'sum(machinaiq_bundles{result="failed"}) + sum(machinaiq_artifact_errors_total)', desc="Bundles failing their hash at startup, plus requests refused for an artifact error.",
               steps=OK_BAD), 4, 4)  # fmt: skip
    b.add(stat("Resumed at start", 'machinaiq_startup_replays{outcome="resumed"}'), 4, 4)
    b.add(stat("Rejected at start", 'machinaiq_startup_replays{outcome="rejected"}',
               desc="Stored replays whose evidence failed verification: closed, never resumed.", steps=OK_BAD), 4, 4)  # fmt: skip
    b.section("Replays")
    b.add(stat("Running", "sum(machinaiq_replay_running)"), 4, 4)
    b.add(stat("Steps / s", "sum(rate(machinaiq_replay_steps_total[1m]))", unit="none", decimals=1), 4, 4)
    b.add(stat("Unfamiliar", "sum(machinaiq_machine_unfamiliar)", desc="Running replays whose machine the E6 detector judged unfamiliar (an input alarm, not a measured error).",
               steps=[{"color": GREEN, "value": None}, {"color": AMBER, "value": 1}]), 4, 4)  # fmt: skip
    b.add(stat("Open requests", "sum(machinaiq_inspection_queue_open) or vector(0)", desc="Open inspection requests raised by the threshold rule in running replays.",
               steps=[{"color": GREEN, "value": None}, {"color": AMBER, "value": 1}]), 4, 4)  # fmt: skip
    b.add(stat("Integrity failed", 'machinaiq_replays{status="integrity_failed"}', steps=OK_BAD), 4, 4)
    b.add(stat("5xx (1 h)", 'sum(increase(machinaiq_errors_total{kind="unexpected"}[1h])) or vector(0)',
               steps=OK_BAD, decimals=0), 4, 4)  # fmt: skip
    b.section("HTTP API")
    b.add(series("Requests / s by route", targets(("sum by (route) (rate(machinaiq_http_requests_total[$__rate_interval]))",
                 "{{route}}")), unit="reqps"), 12, 8)  # fmt: skip
    b.add(series("Latency p95 by route", targets((P95.format(by="route", m="machinaiq_http_request_duration_seconds"),
                 "{{route}}")), unit="s"), 12, 8)  # fmt: skip
    b.add(series("Responses / s by status", targets(("sum by (status) (rate(machinaiq_http_requests_total[$__rate_interval]))",
                 "{{status}}")), unit="reqps", stack=True), 12, 7)  # fmt: skip
    b.add(series("Handled errors by kind", targets(("sum by (kind) (increase(machinaiq_errors_total[$__rate_interval]))",
                 "{{kind}}")), bars=True, desc="config = 422, conflict = 409 (e.g. a stale replay id), "
                 "artifact = 503, unexpected = other 5xx."), 12, 7)  # fmt: skip
    return b.json()


def replay() -> dict:
    b = Board(
        "machinaiq-replay", "MachinaIQ · Replay pipeline", "Progress, throughput and failures of replays."
    )
    b.text(NOTE)
    b.add(bargauge("Progress of the latest replay, by scenario", "machinaiq_replay_progress_ratio", "{{scenario}}",
                   unit="percentunit", max_=1, steps=[{"color": BLUE, "value": None}, {"color": GREEN, "value": 1}]),
          12, 10)  # fmt: skip
    b.add(table("Replays in the evidence store", "machinaiq_replays", rename={"status": "Status", "Value": "Replays"}),
          6, 10)  # fmt: skip
    b.add(table("Running now", "machinaiq_replay_running == 1", rename={"scenario": "Scenario", "Value": "Running"}),
          6, 10)  # fmt: skip
    b.add(series("Steps / s by scenario", targets(("sum by (scenario) (rate(machinaiq_replay_steps_total[$__rate_interval]))",
                 "{{scenario}}")), stack=True), 12, 8)  # fmt: skip
    b.add(series("Step latency (one run)", targets(
        (P50.format(by="scenario", m="machinaiq_replay_step_duration_seconds").replace("le, scenario", "le"), "p50"),
        (P95.format(by="scenario", m="machinaiq_replay_step_duration_seconds").replace("le, scenario", "le"), "p95"),
    ), unit="s"), 12, 8)  # fmt: skip
    b.add(series("Lifecycle events", targets(("sum by (event) (increase(machinaiq_replay_lifecycle_total[$__rate_interval]))",
                 "{{event}}")), bars=True, desc="refused_stale: a step or reset named a replay that is no longer "
                 "the scenario's running replay (another session restarted it)."), 12, 8)  # fmt: skip
    b.add(series("Integrity", targets(
        ('machinaiq_replays{status="integrity_failed"}', "replays closed as integrity_failed"),
        ('machinaiq_startup_replays{outcome="rejected"}', "rejected at last startup"),
        ('machinaiq_bundles{result="failed"}', "bundles failing their hash"),
    ), legend_calcs=("lastNotNull",)), 12, 8)  # fmt: skip
    return b.json()


def model() -> dict:
    b = Board("machinaiq-model", "MachinaIQ · Model and decisions",
              "Inference latency, familiarity alarms, calibration and the inspection queue.")  # fmt: skip
    b.text(
        NOTE + " Familiarity alarms flag unfamiliar controller signals (E6); they are not measured errors."
    )
    b.add(series("Inference latency p95 by stage", targets((P95.format(by="stage", m="machinaiq_inference_duration_seconds"),
                 "{{stage}}")), unit="s", desc="run_estimate: Random Forest on one run; layer_estimate: layer mean, "
                 "tree spread and QRF quantiles; interval: E10 interval; familiarity: E6 detector at the first "
                 "layer."), 12, 8)  # fmt: skip
    b.add(series("Inference calls / s by stage", targets(("sum by (stage) (rate(machinaiq_inference_duration_seconds_count[$__rate_interval]))",
                 "{{stage}}"))), 12, 8)  # fmt: skip
    b.add(table("Machine familiarity (running replays)", "machinaiq_machine_unfamiliar",
                desc="1 = the E6 alarm fired on the first layer: unfamiliar machine, cross-machine intervals and E8 "
                "calibration apply.", rename={"scenario": "Scenario", "Value": "Unfamiliar"}), 8, 9)  # fmt: skip
    b.add(table("E8 calibration state (running replays)", "machinaiq_calibration_state == 1",
                rename={"scenario": "Scenario", "state": "State", "Value": "Current"}), 8, 9)  # fmt: skip
    b.add(table("Open inspection requests", "machinaiq_inspection_queue_open",
                rename={"scenario": "Scenario", "kind": "Kind", "Value": "Open"}), 8, 9)  # fmt: skip
    b.add(series("Layers decided by action", targets(("sum by (action) (increase(machinaiq_layers_decided_total[$__rate_interval]))",
                 "{{action}}")), bars=True, stack=True), 12, 8)  # fmt: skip
    b.add(bargauge("Reason codes attached to decisions (since start)", "sum by (code) (machinaiq_decision_reasons_total)",
                   "{{code}}"), 12, 8)  # fmt: skip
    b.add(series("Familiarity decisions", targets(("sum by (outcome) (increase(machinaiq_familiarity_decisions_total[$__rate_interval]))",
                 "{{outcome}}")), bars=True), 8, 7)  # fmt: skip
    b.add(series("Inspection requests raised", targets(("sum by (scenario) (increase(machinaiq_inspection_requests_total[$__rate_interval]))",
                 "{{scenario}}")), bars=True), 8, 7)  # fmt: skip
    b.add(stat("Operator readings stored (evidence only)", "machinaiq_operator_readings_total or vector(0)",
               desc="Operator-entered readings are stored as evidence and never used to recalibrate the model."), 8, 7)  # fmt: skip
    return b.json()


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for board in (overview(), replay(), model()):
        path = OUT / f"{board['uid']}.json"
        path.write_text(json.dumps(board, indent=2) + "\n", encoding="utf-8", newline="\n")
        print("wrote", path.name, len(board["panels"]), "panels")
