"""End-to-end validation of the packaged platform, from a clean Docker start (Phase 8).

    python scripts/e2e_validate.py --out reports/platform/e2e_validation.json

It starts its own compose project (default ``machinaiq-e2e``) on separate ports with fresh volumes, so the
regular ``machinaiq`` stack and its persisted data are never touched, then checks, in order:

  1. clean start: all four services healthy; bundles verified; time to healthy;
  2. all 12 scenarios replayed through the containers equal the local reference (1e-9 um);
  3. no label leakage: no inference response or metric carries file names, wear labels or reference fields;
  4. failure handling: invalid input is refused with the right status; stale replay ids are refused; two
     simultaneous step requests never duplicate or skip a run;
  5. restart and persistence: a replay interrupted by an API restart resumes and finishes identically;
     replays survive stop/start; a tampered stored replay is rejected (and alerted), not resumed;
  6. artifact integrity: a corrupted bundle copy is detected at startup and refused on load;
  7. monitoring: Prometheus scrapes the API, all alert rules load, every Grafana panel query is valid,
     and Prometheus agrees with the API's state;
  8. resource usage: CPU and memory per container, image and volume sizes.

Only the Python standard library and the Docker CLI are used. The e2e project is removed with its volumes at
the end unless ``--keep`` is given. Exit status 0 means every check passed.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import platform_replay_check as prc  # noqa: E402

LABEL_IN_TEXT = re.compile(r"VB\d|\.h5\b")
FORBIDDEN_KEYS = {"filename", "wear", "wear_um", "reference_wear_um", "label_kind"}
SERVICES = ("api", "dashboard", "prometheus", "grafana")


class Validator:
    def __init__(self, args):
        self.args = args
        self.project = args.project
        p = args.ports
        self.api = f"http://127.0.0.1:{p[0]}"
        self.dash = f"http://127.0.0.1:{p[1]}"
        self.grafana = f"http://127.0.0.1:{p[2]}"
        self.prom = f"http://127.0.0.1:{p[3]}"
        self.env = {
            **os.environ,
            "MACHINAIQ_API_PORT": str(p[0]),
            "MACHINAIQ_DASHBOARD_PORT": str(p[1]),
            "MACHINAIQ_GRAFANA_PORT": str(p[2]),
            "MACHINAIQ_PROMETHEUS_PORT": str(p[3]),
        }
        if args.raw:
            self.env["MACHINAIQ_RAW_HOST_DIR"] = args.raw
        self.ref = json.loads(Path(args.reference).read_text(encoding="utf-8"))
        self.results: list[dict] = []
        self.extra: dict = {}

    # --- plumbing ---------------------------------------------------------------------------------------
    def docker(self, *a, check=True, capture=True) -> str:
        cmd = ["docker", "compose", "-p", self.project, *a]
        out = subprocess.run(cmd, cwd=ROOT, env=self.env, capture_output=capture, text=True)
        if check and out.returncode:
            raise RuntimeError(f"{' '.join(cmd)} failed: {out.stderr[-2000:]}")
        return out.stdout

    def http(self, method: str, url: str, body: dict | None = None, timeout: float = 600):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(
            url, data=data, method=method, headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                text = r.read().decode()
                return r.status, text
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read().decode()
        except (urllib.error.URLError, ConnectionError, TimeoutError) as exc:
            return 0, str(exc)

    def j(self, method: str, path: str, body: dict | None = None, base: str | None = None):
        code, text = self.http(method, (base or self.api) + path, body)
        try:
            return code, json.loads(text)
        except json.JSONDecodeError:
            return code, text

    def check(self, name: str, ok: bool, **detail) -> bool:
        self.results.append({"check": name, "passed": bool(ok), **({"detail": detail} if detail else {})})
        print(
            f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail and not ok else ""),
            flush=True,
        )
        return ok

    def wait_healthy(self, services=SERVICES, timeout=300) -> float:
        t0 = time.time()
        while time.time() - t0 < timeout:
            rows = [json.loads(x) for x in self.docker("ps", "--format", "json").splitlines() if x.strip()]
            health = {r["Service"]: r.get("Health") for r in rows}
            if all(health.get(s) == "healthy" for s in services):
                return time.time() - t0
            time.sleep(2)
        raise RuntimeError(f"services not healthy after {timeout}s: {health}")

    def wait_api(self, timeout=300) -> dict:
        t0 = time.time()
        while time.time() - t0 < timeout:
            code, body = self.j("GET", "/health")
            if code == 200:
                return body
            time.sleep(1)
        raise RuntimeError("API did not come back")

    def finish(self, sid: str, rid: int | None = None) -> None:
        body = {"scenario_id": sid, "n": 500, **({"expected_replay_id": rid} if rid else {})}
        while self.j("POST", "/replay/step", body)[1]["status"]["status"] == "running":
            pass

    def start(self, sid: str, cfg: dict | None = None) -> int:
        code, st = self.j("GET", f"/replay/status?scenario_id={sid}")
        if st.get("status") == "running":
            self.j("POST", "/replay/reset", {"scenario_id": sid, "reason": "e2e"})
        code, st = self.j("POST", "/replay/start", {"scenario_id": sid, "config": cfg or {}})
        assert code == 201, st
        return st["replay_id"]

    def evidence(self, rid: int, cfg: dict) -> dict:
        api = self.api
        return {
            "config": cfg,
            "runs": prc.strip(prc.pages(api, f"/replays/{rid}/runs")),
            "layers": prc.strip(prc.pages(api, f"/replays/{rid}/layers")),
            "events": [[e["step"], e["type"]] for e in prc.pages(api, f"/replays/{rid}/events")],
        }

    def compare(self, sid: str, got: dict, events: bool = True) -> list[str]:
        d = prc.diff(self.ref["scenarios"][sid], json.loads(json.dumps(got)), 1e-9, sid)
        return d if events else [x for x in d if not x.startswith(f"{sid}.events")]

    # --- 1. clean start ---------------------------------------------------------------------------------
    def clean_start(self):
        print("1. clean start", flush=True)
        self.docker("down", "-v", "--remove-orphans", check=False)
        t0 = time.time()
        self.docker("up", "-d", "--build")
        healthy = self.wait_healthy() + 0
        self.extra["seconds_to_healthy"] = round(time.time() - t0, 1)
        h = self.j("GET", "/health")[1]
        self.check("four services healthy from fresh volumes", True, seconds=self.extra["seconds_to_healthy"])
        self.check(
            "12 bundles verified at startup",
            h["bundles_verified"] == 12 and not h["bundles_failed"],
            health=h,
        )
        self.check("no replay in a fresh store", h["running_replays"] == 0 and not h["resumed_on_startup"])
        _, v = self.j("GET", "/version")
        ref_art = self.ref["artifacts"]
        self.check(
            "served bundles are the reference bundles",
            v["bundles_sha256"] == ref_art["bundles_sha256"]
            and v["run_index_sha256"] == ref_art["run_index_sha256"],
        )
        code, _ = self.http("GET", self.dash + "/_stcore/health")
        self.check("dashboard answers", code == 200)
        del healthy

    # --- 2. all scenarios -------------------------------------------------------------------------------
    def all_scenarios(self):
        print("2. replay all 12 scenarios", flush=True)
        timings = {}
        for sid in sorted(self.ref["scenarios"]):
            cfg = self.ref["scenarios"][sid]["config"]
            t0 = time.time()
            rid = self.start(sid, cfg)
            self.finish(sid, rid)
            timings[sid] = round(time.time() - t0, 1)
            problems = self.compare(sid, self.evidence(rid, cfg))
            self.check(f"{sid} equals the local reference", not problems, first=problems[:3])
        self.extra["replay_seconds"] = timings

    # --- 3. leakage --------------------------------------------------------------------------------------
    def leakage(self):
        print("3. label leakage", flush=True)
        rid = self.start("LOMO-M3", {"calibration_tool": 7})
        _, step = self.j("POST", "/replay/step", {"scenario_id": "LOMO-M3", "n": 300})
        runs = prc.pages(self.api, f"/replays/{rid}/runs")
        lay = prc.pages(self.api, f"/replays/{rid}/layers")
        run_id = runs[-1]["run_id"]
        paths = [
            "/health",
            "/version",
            "/scenarios",
            "/scenarios/LOMO-M3",
            "/replay/status?scenario_id=LOMO-M3",
            "/replays?scenario_id=LOMO-M3",
            f"/replays/{rid}/runs?limit=1000",
            f"/replays/{rid}/layers?limit=1000",
            f"/replays/{rid}/events?limit=1000",
            "/queue?scenario_id=LOMO-M3",
            f"/replays/{rid}/layers/{lay[-1]['tool']}/{lay[-1]['layer']}/explanation",
            f"/replays/{rid}/features?names=force_xy__rms,force_z__mean",
        ]
        if self.args.raw:
            paths.append(f"/replays/{rid}/runs/{run_id}/signals?max_points=200")
        bad = []
        bodies = {"POST /replay/step": step}
        for p in paths:
            code, body = self.j("GET", p)
            if code != 200:
                bad.append((p, code))
            bodies[p] = body
        code, pred = self.j("POST", "/predictions", {"scenario_id": "LOMO-M3", "run_id": run_id})
        bodies["POST /predictions"] = pred
        self.check("inference endpoints answer", not bad and code == 200, failed=bad)

        def keys(o, acc):
            if isinstance(o, dict):
                for k, v in o.items():
                    acc.add(k)
                    keys(v, acc)
            elif isinstance(o, list):
                for v in o:
                    keys(v, acc)
            return acc

        leaks = {p: sorted(keys(b, set()) & FORBIDDEN_KEYS) for p, b in bodies.items()}
        leaks = {p: k for p, k in leaks.items() if k}
        texts = {p: bool(LABEL_IN_TEXT.search(json.dumps(b))) for p, b in bodies.items()}
        self.check(
            "no file name or label field in inference responses",
            not leaks and not any(texts.values()),
            keys=leaks,
            text=[p for p, t in texts.items() if t],
        )
        _, metrics = self.http("GET", self.api + "/metrics")
        self.check(
            "no file name, run id or wear field in /metrics",
            not LABEL_IN_TEXT.search(metrics) and not re.search(r"M\dT\dR\d|wear|reference", metrics, re.I),
        )
        code, body = self.j("POST", "/predictions", {"scenario_id": "LOMO-M3", "run_id": "M1-T1-R5"})
        self.check("prediction on a training run is refused", code == 422 and "trained" in body["detail"])
        code, ev = self.j("GET", f"/replays/{rid}/evaluation")
        self.check(
            "reference labels only on the evaluation path, marked as such",
            code == 200 and all(x.get("label_kind") == "interpolated_dataset_label" for x in ev["layers"]),
        )

    # --- 4. failure handling ------------------------------------------------------------------------------
    def failures(self):
        print("4. failure handling", flush=True)
        cases = [
            ("unknown scenario", "GET", "/replay/status?scenario_id=LOMO-M9", None, 404),
            (
                "invalid config",
                "POST",
                "/replay/start",
                {"scenario_id": "LOTO-T1", "config": {"method": "magic"}},
                422,
            ),
            ("unknown field", "POST", "/replay/step", {"scenario_id": "LOTO-T1", "n": 1, "x": 1}, 422),
            ("step size over the cap", "POST", "/replay/step", {"scenario_id": "LOMO-M3", "n": 501}, 422),
            ("path traversal in a run id", "GET", "/replays/1/runs/..%2F..%2Fetc/signals", None, (404, 422)),
            ("malformed run id", "GET", "/replays/1/runs/R12/signals", None, 422),
            ("unknown report", "GET", "/reports/e1.secret", None, 404),
            ("unknown replay", "GET", "/replays/99999/layers", None, 404),
            ("step without a replay", "POST", "/replay/step", {"scenario_id": "LOTO-T2", "n": 1}, 409),
        ]
        for name, method, path, body, want in cases:
            code, _ = self.j(method, path, body)
            ok = code in want if isinstance(want, tuple) else code == want
            self.check(f"{name} -> {want}", ok, got=code)
        rid = self.start("LOTO-T5")
        self.j("POST", "/replay/reset", {"scenario_id": "LOTO-T5"})
        rid2 = self.start("LOTO-T5")
        code, _ = self.j(
            "POST", "/replay/step", {"scenario_id": "LOTO-T5", "n": 1, "expected_replay_id": rid}
        )
        self.check("stale replay id refused (409)", code == 409)
        with cf.ThreadPoolExecutor(8) as ex:
            list(
                ex.map(
                    lambda _: self.j("POST", "/replay/step", {"scenario_id": "LOTO-T5", "n": 25}), range(8)
                )
            )
        runs = prc.pages(self.api, f"/replays/{rid2}/runs")
        steps = [r["step"] for r in runs]
        ids = [r["run_id"] for r in runs]
        self.check(
            "8 concurrent step requests: 200 runs, none duplicated or skipped",
            len(runs) == 200 and steps == list(range(200)) and len(set(ids)) == 200,
            n=len(runs),
        )

    # --- 5. restart, persistence, tampering ------------------------------------------------------------
    def restarts(self):
        print("5. restart and persistence", flush=True)
        sid, cfg = "LOMO-M2", self.ref["scenarios"]["LOMO-M2"]["config"]
        rid = self.start(sid, cfg)
        for _ in range(3):
            self.j("POST", "/replay/step", {"scenario_id": sid, "n": 400})
        before = self.j("GET", f"/replay/status?scenario_id={sid}")[1]
        t0 = time.time()
        self.docker("restart", "api")
        h = self.wait_api()
        self.extra["api_restart_seconds_with_1200_step_replay"] = round(time.time() - t0, 1)
        after = self.j("GET", f"/replay/status?scenario_id={sid}")[1]
        self.check(
            "interrupted replay verified and resumed after an API restart",
            rid in h["resumed_on_startup"] and before == after,
            cursor=after.get("cursor"),
        )
        self.finish(sid, rid)
        problems = self.compare(sid, self.evidence(rid, cfg))
        self.check("resumed replay finishes identical to the reference", not problems, first=problems[:3])

        n_before = {s: len(self.j("GET", f"/replays?scenario_id={s}")[1]) for s in ("LOTO-T1", "LOMO-M2")}
        self.docker("stop")
        self.docker("start")
        self.wait_healthy()
        n_after = {s: len(self.j("GET", f"/replays?scenario_id={s}")[1]) for s in ("LOTO-T1", "LOMO-M2")}
        self.check("replays survive stop/start of the whole stack", n_before == n_after, before=n_before)

        rid = self.start("LOTO-T9")
        self.j("POST", "/replay/step", {"scenario_id": "LOTO-T9", "n": 100})
        self.docker("stop", "api")
        code = (
            "import sqlite3; db = sqlite3.connect('/var/lib/machinaiq/evidence.sqlite'); "
            "n = db.execute(\"UPDATE layer_results SET action = 'tampered' "
            f'WHERE replay_id = {rid} AND layer = 0").rowcount; '
            "db.commit(); print(n)"
        )
        changed = self.docker("run", "--rm", "--no-deps", "--entrypoint", "python", "api", "-c", code).strip()
        self.docker("start", "api")
        h = self.wait_api()
        rejected = [r["replay_id"] for r in h["rejected_on_startup"]]
        _, st = self.j("GET", "/replay/status?scenario_id=LOTO-T9")
        rows = {r["replay_id"]: r["status"] for r in self.j("GET", "/replays?scenario_id=LOTO-T9")[1]}
        self.check(
            "tampered stored replay rejected, closed as integrity_failed, not resumed",
            changed == "1"
            and rid in rejected
            and rows[rid] == "integrity_failed"
            and st["status"] != "running",
            changed=changed,
            rejected=rejected,
        )
        self.extra["tampered_replay"] = rid

    # --- 6. artifact integrity --------------------------------------------------------------------------
    def artifacts(self):
        print("6. artifact integrity", flush=True)
        tmp = Path(tempfile.mkdtemp(prefix="machinaiq-e2e-"))
        try:
            dst = tmp / "platform"
            shutil.copytree(ROOT / "artifacts" / "platform", dst)
            victim = dst / "LOTO-T3.joblib"
            data = bytearray(victim.read_bytes())
            data[len(data) // 2] ^= 0xFF
            victim.write_bytes(bytes(data))
            code = (
                "from machinaiq.api.app import Service\n"
                "from machinaiq.config import PROJECT_ROOT\n"
                "from machinaiq.serving.engine import ArtifactError, load_bundle\n"
                "s = Service(PROJECT_ROOT, '/tmp/e2e.sqlite')\n"
                "print(sorted(s.bundle_check['failed']), len(s.bundle_check['verified']))\n"
                "try:\n    load_bundle('LOTO-T3'); print('loaded')\n"
                "except ArtifactError as e:\n    print('refused:', e)\n"
            )
            mount = f"{dst.as_posix()}:/app/artifacts/platform:ro"
            out = self.docker(
                "run", "--rm", "--no-deps", "-v", mount, "--entrypoint", "python", "api", "-c", code
            )
            lines = out.strip().splitlines()
            self.check(
                "corrupted bundle detected at startup (1 failed, 11 verified)",
                lines and lines[0] == "['LOTO-T3'] 11",
                out=lines[:2],
            )
            self.check("corrupted bundle refused on load", len(lines) > 1 and lines[1].startswith("refused:"))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    # --- 7. monitoring -----------------------------------------------------------------------------------
    def promql(self, q: str):
        code, body = self.j("GET", "/api/v1/query?query=" + urllib.parse.quote(q), base=self.prom)
        return body if code == 200 else {"status": "error", "error": body}

    def monitoring(self):
        print("7. monitoring", flush=True)
        time.sleep(12)  # two scrapes after the last change
        up = self.promql('up{job="machinaiq-api"}')
        self.check(
            "Prometheus scrapes the API", up["data"]["result"] and up["data"]["result"][0]["value"][1] == "1"
        )
        _, rules = self.j("GET", "/api/v1/rules", base=self.prom)
        rr = [r for g in rules["data"]["groups"] for r in g["rules"]]
        self.check("6 alert rules loaded and healthy", len(rr) == 6 and all(r["health"] == "ok" for r in rr))
        deadline = time.time() + 90
        state = None
        while time.time() < deadline:
            _, rules = self.j("GET", "/api/v1/rules", base=self.prom)
            state = next(
                r["state"]
                for g in rules["data"]["groups"]
                for r in g["rules"]
                if r["name"] == "ReplayRejectedOnStartup"
            )
            if state == "firing":
                break
            time.sleep(5)
        self.check(
            "ReplayRejectedOnStartup alert fires after the tampered replay", state == "firing", state=state
        )
        rejected = self.promql('machinaiq_startup_replays{outcome="rejected"}')["data"]["result"]
        self.check("Prometheus reports the rejected replay", rejected and rejected[0]["value"][1] == "1")
        fin = self.promql('machinaiq_replays{status="finished"}')["data"]["result"]
        api_fin = sum(
            r["status"] == "finished"
            for s in self.ref["scenarios"]
            for r in self.j("GET", f"/replays?scenario_id={s}")[1]
        )
        self.check(
            "Prometheus replay counts agree with the API",
            fin and int(float(fin[0]["value"][1])) == api_fin,
            prometheus=fin and fin[0]["value"][1],
            api=api_fin,
        )
        _, found = self.j("GET", "/api/search?tag=machinaiq", base=self.grafana)
        uids = sorted(d["uid"] for d in found)
        self.check(
            "Grafana serves the 3 provisioned dashboards",
            uids == ["machinaiq-model", "machinaiq-overview", "machinaiq-replay"],
        )
        bad, n = [], 0
        for uid in uids:
            _, dash = self.j("GET", f"/api/dashboards/uid/{uid}", base=self.grafana)
            for p in dash["dashboard"]["panels"]:
                for t in p.get("targets", []):
                    n += 1
                    q = t["expr"].replace("$__rate_interval", "1m")
                    res = self.promql(q)
                    if res.get("status") != "success":
                        bad.append((uid, p["title"], str(res.get("error"))[:120]))
        self.check(f"all {n} Grafana panel queries are valid PromQL", not bad, bad=bad)

    # --- 8. resources ------------------------------------------------------------------------------------
    def resources(self):
        print("8. resource usage", flush=True)
        names = [f"{self.project}-{s}-1" for s in SERVICES]

        def stats():
            out = subprocess.run(
                ["docker", "stats", "--no-stream", "--format", "{{json .}}", *names],
                capture_output=True,
                text=True,
            ).stdout
            return {
                json.loads(x)["Name"]: {"cpu": json.loads(x)["CPUPerc"], "mem": json.loads(x)["MemUsage"]}
                for x in out.splitlines()
                if x.strip()
            }

        idle = stats()
        rid = self.start("LOTO-T6")
        with cf.ThreadPoolExecutor(1) as ex:
            fut = ex.submit(self.finish, "LOTO-T6", rid)
            time.sleep(8)
            busy = stats()
            fut.result()
        imgs = subprocess.run(
            ["docker", "images", "--format", "{{.Repository}}:{{.Tag}} {{.Size}}"],
            capture_output=True,
            text=True,
        ).stdout.splitlines()
        imgs = [
            x
            for x in imgs
            if x.startswith(("machinaiq-", "prom/prometheus:v3.17.0", "grafana/grafana:13.0.16"))
        ]
        vols = subprocess.run(
            ["docker", "system", "df", "-v", "--format", "{{json .Volumes}}"], capture_output=True, text=True
        ).stdout
        sizes = {}
        try:
            for v in json.loads(vols):
                if v["Name"].startswith(self.project + "_"):
                    sizes[v["Name"]] = v["Size"]
        except (json.JSONDecodeError, TypeError, KeyError):
            pass
        self.extra["resources"] = {"idle": idle, "replaying": busy, "images": imgs, "volumes": sizes}
        mem = [s["mem"] for s in busy.values()]
        self.check("resource snapshot recorded (idle and while replaying)", len(busy) == 4, replaying=busy)
        del mem

    def run(self) -> int:
        t0 = time.time()
        try:
            self.clean_start()
            self.all_scenarios()
            self.leakage()
            self.failures()
            self.restarts()
            self.artifacts()
            self.monitoring()
            self.resources()
        except Exception as exc:  # report what ran, then fail
            self.check("validation run completed without an exception", False, error=repr(exc)[:500])
        finally:
            if not self.args.keep:
                self.docker("down", "-v", "--remove-orphans", check=False)
        passed = sum(r["passed"] for r in self.results)
        report = {
            "project": self.project,
            "ports": dict(zip(("api", "dashboard", "grafana", "prometheus"), self.args.ports, strict=True)),
            "duration_seconds": round(time.time() - t0),
            "passed": passed,
            "failed": len(self.results) - passed,
            "checks": self.results,
            **self.extra,
        }
        if self.args.out:
            Path(self.args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\n{passed}/{len(self.results)} checks passed in {report['duration_seconds']}s")
        return 0 if passed == len(self.results) else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--project", default="machinaiq-e2e")
    ap.add_argument(
        "--ports",
        nargs=4,
        type=int,
        default=[8100, 8601, 3101, 9191],
        metavar=("API", "DASHBOARD", "GRAFANA", "PROMETHEUS"),
    )
    ap.add_argument("--reference", default=str(ROOT / "reports" / "platform" / "replay_reference.json"))
    ap.add_argument(
        "--raw", default=os.environ.get("MACHINAIQ_RAW_HOST_DIR"), help="raw dataset dir on the host"
    )
    ap.add_argument("--out", default=None)
    ap.add_argument("--keep", action="store_true", help="keep the e2e project running afterwards")
    return Validator(ap.parse_args()).run()


if __name__ == "__main__":
    sys.exit(main())
