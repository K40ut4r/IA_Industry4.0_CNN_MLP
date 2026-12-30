"""HTTP client of the platform API. The dashboard reads and changes state only through it."""

from __future__ import annotations

import os

import requests

DEFAULT_URL = "http://127.0.0.1:8000"


class ApiError(RuntimeError):
    def __init__(self, status: int, detail: str):
        super().__init__(f"{status}: {detail}")
        self.status, self.detail = status, detail


class Api:
    def __init__(self, base_url: str | None = None, timeout: float = 300.0):
        self.base = (base_url or os.environ.get("MACHINAIQ_API_URL") or DEFAULT_URL).rstrip("/")
        self.timeout = timeout

    def _call(self, method: str, path: str, **kw):
        try:
            r = requests.request(method, f"{self.base}{path}", timeout=self.timeout, **kw)
        except requests.RequestException as exc:
            raise ApiError(0, f"API not reachable at {self.base} ({exc.__class__.__name__})") from exc
        if r.status_code >= 400:
            try:
                detail = r.json().get("detail", r.text)
            except ValueError:
                detail = r.text
            raise ApiError(r.status_code, detail if isinstance(detail, str) else str(detail))
        return r.json()

    def get(self, path: str, **params):
        return self._call("GET", path, params=params or None)

    def post(self, path: str, body: dict):
        return self._call("POST", path, json=body)

    # --- convenience ------------------------------------------------------------------------------
    def health(self):
        return self.get("/health")

    def scenarios(self):
        return self.get("/scenarios")

    def scenario(self, sid: str):
        return self.get(f"/scenarios/{sid}")

    def status(self, sid: str):
        return self.get("/replay/status", scenario_id=sid)

    def start(self, sid: str, config: dict):
        return self.post("/replay/start", {"scenario_id": sid, "config": config})

    def step(self, sid: str, n: int = 1, until_layer: bool = False, replay_id: int | None = None):
        body = {"scenario_id": sid, "n": n, "until_layer": until_layer, "expected_replay_id": replay_id}
        return self.post("/replay/step", body)

    def reset(self, sid: str, reason: str = "operator reset", replay_id: int | None = None):
        return self.post(
            "/replay/reset", {"scenario_id": sid, "reason": reason, "expected_replay_id": replay_id}
        )

    def replays(self, sid: str):
        return self.get("/replays", scenario_id=sid)

    def runs(self, rid: int):
        return self.get(f"/replays/{rid}/runs", limit=1000) + self._rest(f"/replays/{rid}/runs")

    def layers(self, rid: int):
        return self.get(f"/replays/{rid}/layers", limit=1000)

    def events(self, rid: int, limit: int = 1000):
        return self.get(f"/replays/{rid}/events", limit=limit)

    def evaluation(self, rid: int):
        return self.get(f"/replays/{rid}/evaluation")

    def queue(self, sid: str):
        return self.get("/queue", scenario_id=sid)

    def inspect(self, rid: int, tool: int, layer: int, vb_um: float):
        return self.post("/inspections", {"replay_id": rid, "tool": tool, "layer": layer, "vb_um": vb_um})

    def features(self, rid: int, names: list[str]):
        return self.get(f"/replays/{rid}/features", names=",".join(names))

    def signals(self, rid: int, run_id: str, max_points: int = 1500):
        return self.get(f"/replays/{rid}/runs/{run_id}/signals", max_points=max_points)

    def explanation(self, rid: int, tool: int, layer: int, top: int = 10):
        return self.get(f"/replays/{rid}/layers/{tool}/{layer}/explanation", top=top)

    def report(self, key: str):
        return self.get(f"/reports/{key}")

    def version(self):
        return self.get("/version")

    def _rest(self, path: str, page: int = 1000):
        """Pages after the first (runs can exceed one page)."""
        out, offset = [], page
        while True:
            chunk = self.get(path, offset=offset, limit=page)
            out += chunk
            if len(chunk) < page:
                return out
            offset += page
