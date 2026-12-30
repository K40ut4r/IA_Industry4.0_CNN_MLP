"""Replay scenarios end to end through a running MachinaIQ API and record or compare the evidence.

Used to show that a packaged deployment (docker compose) gives the same outputs as the local one:

    python scripts/platform_replay_check.py --write reports/platform/replay_reference.json
    python scripts/platform_replay_check.py --compare reports/platform/replay_reference.json

Each scenario is replayed from a fresh start with its default configuration and first evaluated calibration
tool. Run estimates, layer estimates, intervals, decisions and states are compared field by field; floats
within --tol (default 1e-9 um). Only the Python standard library is used, so it runs on any host.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import urllib.error
import urllib.request

DROP = {"replay_id", "created_at"}


def call(api: str, method: str, path: str, body: dict | None = None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(
        api + path, data=data, method=method, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.load(r)
    except urllib.error.HTTPError as exc:
        raise SystemExit(f"{method} {path}: HTTP {exc.code} {exc.read().decode(errors='replace')}") from exc


def pages(api: str, path: str) -> list[dict]:
    out, offset = [], 0
    while True:
        batch = call(api, "GET", f"{path}?offset={offset}&limit=1000")
        out += batch
        if len(batch) < 1000:
            return out
        offset += 1000


def strip(obj):
    if isinstance(obj, dict):
        return {k: strip(v) for k, v in obj.items() if k not in DROP}
    if isinstance(obj, list):
        return [strip(v) for v in obj]
    return obj


def replay(api: str, sid: str) -> dict:
    scen = call(api, "GET", f"/scenarios/{sid}")["scenario"]
    cal = (scen.get("calibration_tool_options") or [None])[0]
    status = call(api, "GET", f"/replay/status?scenario_id={sid}")
    if status.get("status") == "running":
        call(api, "POST", "/replay/reset", {"scenario_id": sid, "reason": "replay check"})
    config = {} if cal is None else {"calibration_tool": cal}
    rid = call(api, "POST", "/replay/start", {"scenario_id": sid, "config": config})["replay_id"]
    t0 = time.time()
    while call(api, "POST", "/replay/step", {"scenario_id": sid, "n": 500})["status"]["status"] == "running":
        pass
    runs = pages(api, f"/replays/{rid}/runs")
    layers = pages(api, f"/replays/{rid}/layers")
    events = [(e["step"], e["type"]) for e in pages(api, f"/replays/{rid}/events")]
    print(f"{sid}: {len(runs)} runs, {len(layers)} layers in {time.time() - t0:.0f}s", flush=True)
    return {"config": config, "runs": strip(runs), "layers": strip(layers), "events": events}


def diff(a, b, tol: float, path: str = "") -> list[str]:
    if (
        isinstance(a, float)
        and isinstance(b, (int, float))
        or isinstance(b, float)
        and isinstance(a, (int, float))
    ):
        ok = math.isclose(a, b, rel_tol=0.0, abs_tol=tol)
        return [] if ok else [f"{path}: {a!r} != {b!r}"]
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            return [f"{path}: keys {sorted(a.keys() ^ b.keys())}"]
        return [d for k in a for d in diff(a[k], b[k], tol, f"{path}.{k}")]
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{path}: length {len(a)} != {len(b)}"]
        return [d for i, (x, y) in enumerate(zip(a, b, strict=True)) for d in diff(x, y, tol, f"{path}[{i}]")]
    return [] if a == b else [f"{path}: {a!r} != {b!r}"]


def artifacts(version: dict) -> dict:
    return {"bundles_sha256": version["bundles_sha256"], "run_index_sha256": version["run_index_sha256"]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--api", default="http://127.0.0.1:8000")
    ap.add_argument("--scenarios", nargs="*", help="default: every scenario the API serves")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", help="record the evidence to this JSON file")
    group.add_argument("--compare", help="compare against this recorded JSON file")
    ap.add_argument("--tol", type=float, default=1e-9)
    args = ap.parse_args()
    api = args.api.rstrip("/")
    version = call(api, "GET", "/version")
    ref = None
    if args.compare:
        with open(args.compare, encoding="utf-8") as f:
            ref = json.load(f)
        if ref["artifacts"] != artifacts(version):
            print("the API serves different model bundles than the reference was recorded with")
            return 1
    sids = args.scenarios or (
        sorted(ref["scenarios"]) if ref else [s["scenario_id"] for s in call(api, "GET", "/scenarios")]
    )
    got = {sid: replay(api, sid) for sid in sids}
    if args.write:
        out = {"artifacts": artifacts(version), "tolerance_um": args.tol, "scenarios": got}
        with open(args.write, "w", encoding="utf-8", newline="\n") as f:
            json.dump(out, f, sort_keys=True, separators=(",", ":"))
            f.write("\n")
        print(f"wrote {len(got)} scenarios to {args.write}")
        return 0
    failed = 0
    for sid in sids:
        problems = diff(ref["scenarios"][sid], json.loads(json.dumps(got[sid])), args.tol, sid)
        failed += bool(problems)
        print(f"{sid}: {'MATCH' if not problems else f'{len(problems)} DIFFERENCES'}")
        for p in problems[:10]:
            print("   ", p)
    print("ALL MATCH" if not failed else f"{failed} scenario(s) differ")
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
