"""Evidence store: every prediction, decision, inspection, label and event of a replay, in SQLite.

Standard-library ``sqlite3`` only. Each replay has its own ``replay_id``; a reset closes the replay
and keeps its history, and a new start begins from the first run. Within a replay a run can be
stored only once (``UNIQUE(replay_id, filename)``) and a layer decided only once.

The evaluation path is kept apart: ``reference_labels`` holds the dataset's interpolated labels of
completed layers, written after the layer's decision, and is never read by the inference path.
Rows carry the replay step (a logical clock); wall-clock times are kept for audit only.
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS model_versions (
    scenario_id TEXT NOT NULL, bundle_sha256 TEXT NOT NULL, manifest_sha256 TEXT NOT NULL,
    bundle_version INTEGER NOT NULL, PRIMARY KEY (scenario_id, bundle_sha256));
CREATE TABLE IF NOT EXISTS replays (
    replay_id INTEGER PRIMARY KEY AUTOINCREMENT, scenario_id TEXT NOT NULL, status TEXT NOT NULL,
    config_json TEXT NOT NULL, bundle_sha256 TEXT NOT NULL, cursor INTEGER NOT NULL DEFAULT 0,
    n_steps INTEGER NOT NULL, created_at REAL NOT NULL, closed_at REAL);
CREATE TABLE IF NOT EXISTS run_predictions (
    replay_id INTEGER NOT NULL, step INTEGER NOT NULL, filename TEXT NOT NULL, machine INTEGER NOT NULL,
    tool INTEGER NOT NULL, run INTEGER NOT NULL, layer INTEGER NOT NULL, c REAL NOT NULL,
    run_estimate_um REAL NOT NULL, provisional_layer_estimate_um REAL NOT NULL,
    layer_runs_so_far INTEGER NOT NULL, interval_status TEXT NOT NULL, familiarity TEXT NOT NULL,
    UNIQUE (replay_id, filename), UNIQUE (replay_id, step));
CREATE TABLE IF NOT EXISTS layer_results (
    replay_id INTEGER NOT NULL, step INTEGER NOT NULL, tool INTEGER NOT NULL, layer INTEGER NOT NULL,
    n_runs INTEGER NOT NULL, c REAL NOT NULL, estimate_um REAL NOT NULL, sigma_um REAL NOT NULL,
    interval_json TEXT NOT NULL, decision_json TEXT NOT NULL, action TEXT NOT NULL,
    decision_value_um REAL NOT NULL, familiarity TEXT NOT NULL, calibration_status TEXT NOT NULL,
    UNIQUE (replay_id, tool, layer));
CREATE TABLE IF NOT EXISTS inspections (
    inspection_id INTEGER PRIMARY KEY AUTOINCREMENT, replay_id INTEGER NOT NULL, step INTEGER NOT NULL,
    tool INTEGER NOT NULL, layer INTEGER NOT NULL, kind TEXT NOT NULL, status TEXT NOT NULL,
    vb_um REAL, source TEXT, UNIQUE (replay_id, tool, layer, kind));
CREATE TABLE IF NOT EXISTS reference_labels (
    replay_id INTEGER NOT NULL, step INTEGER NOT NULL, tool INTEGER NOT NULL, layer INTEGER NOT NULL,
    wear_um REAL NOT NULL, label_kind TEXT NOT NULL, UNIQUE (replay_id, tool, layer));
CREATE TABLE IF NOT EXISTS events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT, replay_id INTEGER NOT NULL, step INTEGER NOT NULL,
    type TEXT NOT NULL, payload_json TEXT NOT NULL, created_at REAL NOT NULL);
"""

TABLES = ("run_predictions", "layer_results", "inspections", "reference_labels", "events")


def _json(obj) -> str:
    return json.dumps(obj, sort_keys=True, allow_nan=True, default=float)


class EvidenceStore:
    def __init__(self, path: Path | str = ":memory:"):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        # Callers serialise access (the API holds one lock), so the connection may cross threads.
        self.db = sqlite3.connect(self.path, isolation_level=None, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys = ON")
        self.db.executescript(SCHEMA)

    # --- transactions -----------------------------------------------------------------------------
    def begin(self) -> None:
        self.db.execute("BEGIN")

    def commit(self) -> None:
        self.db.execute("COMMIT")

    def rollback(self) -> None:
        self.db.execute("ROLLBACK")

    def close(self) -> None:
        self.db.close()

    # --- replays ----------------------------------------------------------------------------------
    def register_model(self, scenario_id: str, bundle_sha: str, manifest_sha: str, version: int) -> None:
        self.db.execute(
            "INSERT OR IGNORE INTO model_versions VALUES (?, ?, ?, ?)",
            (scenario_id, bundle_sha, manifest_sha, version),
        )

    def active_replay(self, scenario_id: str) -> sqlite3.Row | None:
        return self.db.execute(
            "SELECT * FROM replays WHERE scenario_id = ? AND status = 'running' "
            "ORDER BY replay_id DESC LIMIT 1",
            (scenario_id,),
        ).fetchone()

    def create_replay(self, scenario_id: str, config: dict, bundle_sha: str, n_steps: int) -> int:
        cur = self.db.execute(
            "INSERT INTO replays (scenario_id, status, config_json, bundle_sha256, cursor, n_steps, "
            "created_at) VALUES (?, 'running', ?, ?, 0, ?, ?)",
            (scenario_id, _json(config), bundle_sha, n_steps, time.time()),
        )
        return int(cur.lastrowid)

    def replay(self, replay_id: int) -> sqlite3.Row:
        return self.db.execute("SELECT * FROM replays WHERE replay_id = ?", (replay_id,)).fetchone()

    def advance(self, replay_id: int, expected_cursor: int) -> None:
        """Move the cursor by one step; refuses if another writer moved it (no step runs twice)."""
        cur = self.db.execute(
            "UPDATE replays SET cursor = cursor + 1 "
            "WHERE replay_id = ? AND cursor = ? AND status = 'running'",
            (replay_id, expected_cursor),
        )
        if cur.rowcount != 1:
            raise RuntimeError(f"replay {replay_id}: cursor is not at step {expected_cursor}")

    def close_replay(self, replay_id: int, status: str) -> None:
        self.db.execute(
            "UPDATE replays SET status = ?, closed_at = ? WHERE replay_id = ?",
            (status, time.time(), replay_id),
        )

    # --- evidence ---------------------------------------------------------------------------------
    def add_run(self, replay_id: int, step: int, row: dict) -> None:
        cols = ["replay_id", "step", *row]
        self.db.execute(
            f"INSERT INTO run_predictions ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
            (replay_id, step, *row.values()),
        )

    def add_layer(self, replay_id: int, step: int, row: dict) -> None:
        row = {
            **row,
            "interval_json": _json(row["interval_json"]),
            "decision_json": _json(row["decision_json"]),
        }
        cols = ["replay_id", "step", *row]
        self.db.execute(
            f"INSERT INTO layer_results ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
            (replay_id, step, *row.values()),
        )

    def add_inspection(self, replay_id: int, step: int, tool: int, layer: int, kind: str, status: str,
                       vb_um: float | None = None, source: str | None = None) -> None:  # fmt: skip
        self.db.execute(
            "INSERT INTO inspections (replay_id, step, tool, layer, kind, status, vb_um, source) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (replay_id, step, tool, layer, kind, status, vb_um, source),
        )

    def add_reference(
        self, replay_id: int, step: int, tool: int, layer: int, wear_um: float, kind: str
    ) -> None:
        self.db.execute(
            "INSERT INTO reference_labels VALUES (?, ?, ?, ?, ?, ?)",
            (replay_id, step, tool, layer, wear_um, kind),
        )

    def add_event(self, replay_id: int, step: int, type_: str, payload: dict | None = None) -> None:
        self.db.execute(
            "INSERT INTO events (replay_id, step, type, payload_json, created_at) VALUES (?, ?, ?, ?, ?)",
            (replay_id, step, type_, _json(payload or {}), time.time()),
        )

    def resolve_inspection(self, replay_id: int, tool: int, layer: int, vb_um: float, source: str) -> int:
        """Record the reading of an open requested inspection; returns the number of rows updated."""
        cur = self.db.execute(
            "UPDATE inspections SET status = 'done', vb_um = ?, source = ? "
            "WHERE replay_id = ? AND tool = ? AND layer = ? AND kind = 'requested' AND status = 'open'",
            (vb_um, source, replay_id, tool, layer),
        )
        return cur.rowcount

    def open_inspections(self, replay_id: int) -> list[dict]:
        q = "SELECT * FROM inspections WHERE replay_id = ? AND status = 'open' ORDER BY inspection_id"
        return [dict(r) for r in self.db.execute(q, (replay_id,))]

    def latest_replay(self, scenario_id: str):
        q = "SELECT * FROM replays WHERE scenario_id = ? ORDER BY replay_id DESC LIMIT 1"
        return self.db.execute(q, (scenario_id,)).fetchone()

    def list_replays(self, scenario_id: str) -> list[dict]:
        q = "SELECT * FROM replays WHERE scenario_id = ? ORDER BY replay_id"
        return [dict(r) for r in self.db.execute(q, (scenario_id,))]

    def running_replays(self) -> list[dict]:
        return [dict(r) for r in self.db.execute("SELECT * FROM replays WHERE status = 'running'")]

    def page(self, table: str, replay_id: int, offset: int, limit: int) -> list[dict]:
        return self.rows(table, replay_id)[offset : offset + limit]

    # --- reading ----------------------------------------------------------------------------------
    def rows(self, table: str, replay_id: int) -> list[dict]:
        if table not in TABLES:
            raise ValueError(f"unknown table {table!r}")
        key = {"inspections": "inspection_id", "events": "event_id"}.get(table, "step")
        q = f"SELECT * FROM {table} WHERE replay_id = ? ORDER BY {key}"
        return [dict(r) for r in self.db.execute(q, (replay_id,))]
