"""Run the sidecar and gateway load scenarios on a Colab CPU runtime."""

import argparse
import json
import os
import platform
import shutil
import signal
import socket
import subprocess
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta, timezone
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from urllib.error import URLError
from urllib.request import urlopen

import psutil
from pydantic import TypeAdapter

from agent_risk.dataset import json_mapping, read_json, sha256
from agent_risk.serving.config import config_path, read_config
from agent_risk.serving.contracts import Route
from agent_risk.serving.gateway_capacity import summary
from agent_risk.serving.load_client import SECONDS, TimelineEntry, percentiles

CAPACITY_RATES = (25, 50, 100, 200, 400, 800, 1600)
GATEWAY_RATES = (50, 100, 200, 400, 800)
GATEWAY_WORKERS = (1, 2, 4)
SERVER_THREAD_ENV = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
TIMELINE = TypeAdapter(list[TimelineEntry])


def _write(path: Path, value: object) -> None:
    draft = path.with_suffix(".new")
    draft.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    draft.replace(path)


def _commands(command: str) -> str | None:
    path = shutil.which(command)
    return (
        subprocess.check_output([path], text=True, env={**os.environ, "LC_ALL": "C"}).strip()
        if path
        else None
    )


def _available_cpus() -> tuple[list[int], float | None]:
    get_affinity = getattr(os, "sched_getaffinity", None)
    ids = sorted(get_affinity(0)) if get_affinity else list(range(os.cpu_count() or 1))
    cpu_max = Path("/sys/fs/cgroup/cpu.max")
    if cpu_max.exists():
        quota, period = cpu_max.read_text(encoding="utf-8").split()
        return ids, float(quota) / float(period) if quota != "max" else None
    return ids, None


def _pin(command: list[str], cpus: tuple[int, ...]) -> list[str]:
    if cpus and shutil.which("taskset"):
        return ["taskset", "-c", ",".join(str(cpu) for cpu in cpus), *command]
    return command


def _port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port: int = sock.getsockname()[1]
        return port


def _ready_worker(url: str) -> str | None:
    try:
        with urlopen(url, timeout=0.3) as response:
            status: object = response.status
            if status == 200:
                worker: str = response.headers.get("X-Risk-Worker") or response.headers.get(
                    "X-Gateway-Worker", "unknown"
                )
                return worker
    except (URLError, TimeoutError, ConnectionError):
        pass
    return None


@dataclass(slots=True)
class Service:
    entry: str
    port: int
    readiness: str
    cpus: tuple[int, ...]
    workers: int = 1
    env: dict[str, str] = field(default_factory=dict)
    process: subprocess.Popen[bytes] | None = None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> None:
        command = [
            sys.executable,
            "-m",
            "uvicorn",
            self.entry,
            "--factory",
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--workers",
            str(self.workers),
            "--no-access-log",
        ]
        self.process = subprocess.Popen(
            _pin(command, self.cpus),
            start_new_session=True,
            stdout=subprocess.DEVNULL,
            env={**os.environ, **SERVER_THREAD_ENV, **self.env},
        )

    def wait_ready(self) -> None:
        assert self.process is not None
        deadline = monotonic() + 45
        ready_workers: set[str] = set()
        while monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f"{self.entry} exited ({self.process.returncode})")
            if (worker := _ready_worker(self.url + self.readiness)) is not None:
                ready_workers.add(worker)
            if len(ready_workers) == self.workers:
                return
            sleep(0.1)
        raise TimeoutError(f"not ready: {self.entry}")

    def stop(self, *, abrupt: bool = False) -> None:
        if self.process is None:
            return
        process, self.process = self.process, None
        try:
            os.killpg(process.pid, signal.SIGKILL if abrupt else signal.SIGTERM)
            process.wait(timeout=3)
        except ProcessLookupError:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=3)

    def process_usage(self) -> tuple[dict[int, float], float, int]:
        if self.process is None or self.process.poll() is not None:
            return {}, 0, 0
        root = psutil.Process(self.process.pid)
        cpu: dict[int, float] = {}
        rss = 0
        for process in (root, *root.children(recursive=True)):
            try:
                times = process.cpu_times()
                rss += process.memory_info().rss
                cpu[process.pid] = times.user + times.system
            except (psutil.NoSuchProcess, psutil.ZombieProcess):
                continue
        return cpu, rss / (1024**2), len(cpu)


@dataclass(slots=True)
class Usage:
    service: Service
    rss_mib: list[float] = field(default_factory=list)
    cpu_percent_of_one_core: list[float] = field(default_factory=list)
    processes: int = 0
    timeline: list[dict[str, float | None]] = field(default_factory=list)
    _previous: dict[int, float] = field(default_factory=dict)
    _last: float | None = None

    def sample(self, started: float | None = None) -> None:
        stamp = monotonic()
        times, rss, processes = self.service.process_usage()
        self.rss_mib.append(rss)
        self.processes = max(self.processes, processes)
        cpu = None
        if self._last is not None:
            delta = sum(
                total - self._previous[pid] for pid, total in times.items() if pid in self._previous
            )
            cpu = 100 * delta / (stamp - self._last)
            self.cpu_percent_of_one_core.append(cpu)
        if started is not None:
            self.timeline.append(
                {"elapsed_s": stamp - started, "rss_mib": rss, "cpu_pct_of_one_core": cpu}
            )
        self._previous, self._last = times, stamp

    def result(self) -> dict[str, object]:
        cpu = self.cpu_percent_of_one_core
        return {
            "samples": len(self.rss_mib),
            "max_processes": self.processes,
            "rss_mib": percentiles(self.rss_mib),
            "cpu_pct_of_one_core": percentiles(cpu),
            "cpu_pct_mean": sum(cpu) / len(cpu) if cpu else None,
        }


@dataclass(frozen=True, slots=True)
class Scenario:
    name: str
    rate: int
    duration: float
    gateway: bool = False
    stop_at: float | None = None
    restart_at: float | None = None


@dataclass(slots=True)
class Outage:
    stop_at: float
    restart_at: float
    stop_lead_s: float
    stop_signal: float | None = None
    stopped: float | None = None
    restart: float | None = None
    ready: float | None = None

    def tick(self, risk: Service, relative: float, start: float) -> None:
        # Inject between the final healthy arrival and the first outage arrival.
        if self.stop_signal is None and relative >= self.stop_at - self.stop_lead_s:
            self.stop_signal = monotonic() - start
            risk.stop(abrupt=True)
            self.stopped = monotonic() - start
        if self.restart is None and relative >= self.restart_at:
            self.restart = monotonic() - start
            risk.start()
        if (
            self.restart is not None
            and self.ready is None
            and _ready_worker(risk.url + risk.readiness) is not None
        ):
            self.ready = monotonic() - start

    def result(self, entries: list[TimelineEntry]) -> dict[str, object]:
        def window(begin: float, end: float) -> dict[str, object]:
            rows = [entry for entry in entries if begin <= entry.planned_s < end]
            hold = sum(entry.route is Route.HOLD for entry in rows)
            return {
                "start_s": begin,
                "end_s": end,
                "requests": len(rows),
                "hold": hold,
                "allow": sum(entry.route is Route.ALLOW for entry in rows),
                "confirm": sum(entry.route is Route.CONFIRM for entry in rows),
                "no_route": sum(entry.route is None for entry in rows),
                "reasons": dict(Counter(entry.reason for entry in rows if entry.reason)),
                "all_hold": bool(rows) and hold == len(rows),
            }

        healthy = [
            entry.finished_s
            for entry in entries
            if self.restart is not None
            and entry.planned_s >= self.restart
            and entry.route is entry.expected
            and entry.error is None
        ]
        first = min(healthy, default=None)
        return {
            **asdict(self),
            "nominal_window": window(self.stop_at, self.restart_at),
            "process_down_window": window(self.stopped, self.restart)
            if self.stopped is not None and self.restart is not None
            else None,
            "unready_window": window(self.stopped, self.ready)
            if self.stopped is not None and self.ready is not None
            else None,
            "first_normal_completion_s": first,
            "recovery_from_restart_s": first - self.restart
            if first is not None and self.restart is not None
            else None,
            "recovery_from_readiness_s": first - self.ready
            if first is not None and self.ready is not None
            else None,
        }


@dataclass(frozen=True, slots=True)
class Affinity:
    generator: tuple[int, ...]
    services: tuple[int, ...]


def _affinity(cpus: list[int], effective: int, workers: int) -> Affinity:
    if not shutil.which("taskset") or effective <= workers:
        return Affinity((), ())
    return Affinity((cpus[-1],), tuple(cpus[:-1]))


def _measure(
    scenario: Scenario,
    risk: Service,
    gateway: Service | None,
    affinity: Affinity,
    data: Path,
    scratch: Path,
    *,
    phases: tuple[Scenario, ...] = (),
) -> dict[str, object]:
    target = gateway.url + "/v1/tool-calls" if gateway else risk.url + "/v1/score"
    start_file = scratch / f"{scenario.name}.start"
    sample_file = scratch / f"{scenario.name}.json"
    command = [
        sys.executable,
        "-m",
        "agent_risk.serving.load_client",
        "--url",
        target,
        "--name",
        scenario.name,
        "--rate",
        str(scenario.rate),
        "--duration",
        str(scenario.duration),
        "--data",
        str(data),
        "--start-file",
        str(start_file),
        "--output",
        str(sample_file),
    ]
    if gateway:
        command.append("--gateway")
    for phase in phases:
        if phase.gateway:
            assert gateway is not None
            url = gateway.url + "/v1/tool-calls"
        else:
            url = risk.url + "/v1/score"
        command.extend(
            [
                "--phase",
                phase.name,
                url,
                str(phase.rate),
                str(phase.duration),
                "gateway" if phase.gateway else "direct",
            ]
        )
    outage = None
    if scenario.stop_at is not None and scenario.restart_at is not None:
        command.append("--keep-timeline")
        outage = Outage(scenario.stop_at, scenario.restart_at, 0.5 / scenario.rate)
    risk_usage, gateway_usage = Usage(risk), Usage(gateway) if gateway is not None else None
    print(
        f"{scenario.name}: {scenario.rate} rps for {scenario.duration:g} s, "
        f"{risk.workers} risk workers",
        flush=True,
    )
    with subprocess.Popen(_pin(command, affinity.generator)) as generator:
        try:
            init_deadline = monotonic() + 40
            while not start_file.exists():
                if generator.poll() is not None or monotonic() >= init_deadline:
                    raise RuntimeError(f"load generator did not start ({generator.poll()})")
                sleep(0.05)
            started = float(start_file.read_text(encoding="utf-8"))
            next_sample = started
            deadline = started + scenario.duration + 20
            heartbeat = started + 20
            while generator.poll() is None:
                now = monotonic()
                if now >= deadline:
                    raise TimeoutError("load generator did not finish")
                if outage is not None:
                    outage.tick(risk, now - started, started)
                if now >= next_sample and now < started + scenario.duration:
                    risk_usage.sample(started if phases else None)
                    if gateway_usage is not None:
                        gateway_usage.sample()
                    next_sample += 0.5
                if now >= heartbeat:
                    print(f"{scenario.name}: {now - started:.1f} s", flush=True)
                    heartbeat += 20
                sleep(0.01 if outage is not None else 0.05)
            if generator.returncode != 0:
                raise RuntimeError(f"load generator exited {generator.returncode}")
        finally:
            if generator.poll() is None:
                generator.kill()
    result = json_mapping(read_json(sample_file))
    result.update(
        {
            "risk_workers": risk.workers,
            "affinity": asdict(affinity),
            "risk_usage": risk_usage.result(),
        }
    )
    if gateway_usage is not None:
        result["gateway_usage"] = gateway_usage.result()
    if outage is not None:
        result["outage"] = outage.result(TIMELINE.validate_python(result["timeline"]))
    if phases:
        result["risk_usage_timeline"] = risk_usage.timeline
    return result


def _service_pair(
    workers: int, affinity: Affinity, limit: int, gateway_workers: int = 1
) -> tuple[Service, Service]:
    risk = Service(
        "agent_risk.serving.risk:create_app",
        _port(),
        "/readyz",
        affinity.services,
        workers,
        {"RISK_MODE": "shadow", "RISK_MAX_CONCURRENT_REQUESTS": str(limit)},
    )
    gateway_port = _port()
    while gateway_port == risk.port:
        gateway_port = _port()
    gateway = Service(
        "agent_risk.serving.gateway:create_app",
        gateway_port,
        "/readyz",
        affinity.services,
        gateway_workers,
        env={
            "RISK_URL": risk.url,
            "RISK_MODE": "shadow",
            "RISK_TIMEOUT_MS": "100",
            "RISK_BREAKER_FAILURES": "3",
            "RISK_BREAKER_COOLDOWN_S": "2",
        },
    )
    return risk, gateway


def _environment(
    cpus: list[int],
    quota: float | None,
    data: Path,
    platform_name: str,
    revision: str | None,
    workers: list[int],
    smoke: bool,
    steady_only: bool,
) -> dict[str, object]:
    return {
        "started_utc_plus_3": datetime.now(UTC)
        .astimezone(timezone(timedelta(hours=3)))
        .isoformat(),
        "run_platform": platform_name,
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "revision": revision,
        "smoke": smoke,
        "steady_only": steady_only,
        "risk_workers": workers,
        "nproc": _commands("nproc"),
        "lscpu": _commands("lscpu"),
        "logical_cpu_ids": cpus,
        "cpu_quota_cores": quota,
        "memory_mib": psutil.virtual_memory().total / 1024**2,
        "server_thread_environment": SERVER_THREAD_ENV,
        "packages": {
            name: version(name)
            for name in (
                "agent-risk",
                "aiohttp",
                "catboost",
                "fastapi",
                "httpx",
                "numpy",
                "prometheus-client",
                "psutil",
                "pydantic",
                "scikit-learn",
                "scipy",
                "starlette",
                "uvicorn",
            )
        },
        "data_manifest_sha256": sha256(data / "manifest.json"),
        "validation_calls_sha256": sha256(data / "validation/calls.csv.gz"),
        "config_sha256": sha256(Path(os.getenv("RISK_CONFIG", "models/serving.json"))),
        "sampling_seed": 20261114,
    }


def _run_overload(
    out: Path,
    data: Path,
    cpus: list[int],
    quota: float | None,
    platform_name: str,
    revision: str | None,
    smoke: bool,
) -> None:
    effective = min(len(cpus), max(1, int(quota))) if quota is not None else len(cpus)
    affinity = _affinity(cpus, effective, 1)
    configured_limit = read_config(config_path()).max_concurrent_requests
    if configured_limit == 0:
        raise ValueError("models/serving.json must enable admission for this comparison")
    env = _environment(cpus, quota, data, platform_name, revision, [1], smoke, False)
    env["max_concurrent_requests"] = configured_limit
    _write(out / "overload_environment.json", env)
    phases = (
        Scenario("before", 10, 2 if smoke else 20, gateway=True),
        Scenario("burst", 10 if smoke else 800, 2 if smoke else 30),
        Scenario("after", 10, 4 if smoke else 60, gateway=True),
    )
    with TemporaryDirectory(prefix="overload-point-", dir=out) as scratch_dir:
        scratch = Path(scratch_dir)
        for name, limit in (("unlimited", 0), ("limited", configured_limit)):
            risk, gateway = _service_pair(1, affinity, limit)
            try:
                risk.start()
                risk.wait_ready()
                gateway.start()
                gateway.wait_ready()
                point = Scenario(
                    f"overload_{name}", phases[1].rate, sum(p.duration for p in phases)
                )
                result = _measure(point, risk, gateway, affinity, data, scratch, phases=phases)
                after = json_mapping(json_mapping(result["phases"])["after"])
                seconds = SECONDS.validate_python(after["seconds"])
                result["first_clean_second_after_burst"] = next(
                    (b.second for b in seconds if b.scheduled > 0 and b.successful == b.scheduled),
                    None,
                )
                result["last_unclean_second_after_burst"] = next(
                    (b.second for b in reversed(seconds) if b.successful != b.scheduled),
                    None,
                )
                result["max_concurrent_requests"] = limit
                _write(out / f"overload_{name}.json", result)
            finally:
                try:
                    gateway.stop()
                finally:
                    risk.stop()


def _run_gateway_capacity(
    out: Path,
    data: Path,
    cpus: list[int],
    quota: float | None,
    platform_name: str,
    revision: str | None,
    smoke: bool,
) -> None:
    effective = min(len(cpus), max(1, int(quota))) if quota is not None else len(cpus)
    physical = psutil.cpu_count(logical=False) or effective
    limit = read_config(config_path()).max_concurrent_requests
    workers = [1] if smoke else list(GATEWAY_WORKERS)
    env = _environment(cpus, quota, data, platform_name, revision, workers, smoke, False)
    affinity = _affinity(cpus, effective, 1)
    env.update(
        {
            "max_concurrent_requests": limit,
            "gateway_workers": workers,
            "physical_cores": physical,
            "affinity": asdict(affinity),
        }
    )
    _write(out / "gateway_capacity_environment.json", env)
    points: dict[int, list[dict[str, object]]] = {}
    with TemporaryDirectory(prefix="gateway-point-", dir=out) as scratch_dir:
        scratch = Path(scratch_dir)
        for count in workers:
            points[count] = []
            for rate in (10,) if smoke else GATEWAY_RATES:
                # Fresh processes: breaker state and leftover work stay within one step.
                risk, gateway = _service_pair(count, affinity, limit, count)
                try:
                    risk.start()
                    risk.wait_ready()
                    gateway.start()
                    gateway.wait_ready()
                    point = Scenario(
                        f"gateway-{count}-{rate}", rate, 1.5 if smoke else 30, gateway=True
                    )
                    points[count].append(_measure(point, risk, gateway, affinity, data, scratch))
                finally:
                    try:
                        gateway.stop()
                    finally:
                        risk.stop()
                _write(out / "gateway_capacity.json", summary(points, physical))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("reports/metrics/load"))
    parser.add_argument("--data", type=Path, default=Path("data/synthetic/v1"))
    parser.add_argument("--platform", default="unspecified")
    parser.add_argument("--revision")
    parser.add_argument("--smoke", action="store_true", help="short 10 rps plumbing check")
    scenarios = parser.add_mutually_exclusive_group()
    scenarios.add_argument(
        "--steady-only", action="store_true", help="only compare the two steady 10 rps paths"
    )
    scenarios.add_argument(
        "--overload-only",
        action="store_true",
        help="compare overload and recovery with and without admission limits",
    )
    scenarios.add_argument(
        "--scenario",
        choices=("gateway-capacity",),
        help="step load through the gateway with 1, 2 and 4 processes per service",
    )
    args = parser.parse_args()
    out: Path = args.out
    data: Path = args.data
    cpus, quota = _available_cpus()
    out.mkdir(parents=True, exist_ok=True)
    if args.scenario == "gateway-capacity":
        _run_gateway_capacity(out, data, cpus, quota, args.platform, args.revision, args.smoke)
        return
    if args.overload_only:
        _run_overload(out, data, cpus, quota, args.platform, args.revision, args.smoke)
        return
    effective = min(len(cpus), max(1, int(quota))) if quota is not None else len(cpus)
    worker_counts = (1,) if args.smoke or args.steady_only else (1, 2, 4)
    workers = [n for n in worker_counts if n <= effective]
    limit = read_config(config_path()).max_concurrent_requests
    env = _environment(
        cpus, quota, data, args.platform, args.revision, workers, args.smoke, args.steady_only
    )
    env["max_concurrent_requests"] = limit
    _write(out / "environment.json", env)
    print(f"Available CPUs: {cpus}, quota: {quota}, worker counts: {workers}", flush=True)
    summary: dict[str, list[dict[str, object]]] = {}
    with TemporaryDirectory(prefix="load-point-", dir=out) as scratch_dir:
        scratch = Path(scratch_dir)
        affinity = _affinity(cpus, effective, 1)
        risk, gateway = _service_pair(1, affinity, limit)
        try:
            risk.start()
            risk.wait_ready()
            duration = 1.5 if args.smoke else 120
            direct = Scenario("br06", 10, duration)
            _write(out / "br06.json", _measure(direct, risk, None, affinity, data, scratch))
            # Start the paired gateway path with a fresh sidecar and a fresh gateway.
            risk.stop()
            risk.start()
            risk.wait_ready()
            gateway.start()
            gateway.wait_ready()
            steady = Scenario("gateway", 10, duration, gateway=True)
            _write(out / "gateway.json", _measure(steady, risk, gateway, affinity, data, scratch))
            if not args.steady_only:
                failure = (
                    Scenario("outage", 10, 9, True, 1, 2.5)
                    if args.smoke
                    else Scenario("outage", 10, 90, True, 30, 60)
                )
                _write(
                    out / "outage.json", _measure(failure, risk, gateway, affinity, data, scratch)
                )
        finally:
            try:
                gateway.stop()
            finally:
                risk.stop()

        if args.steady_only:
            return
        # Overload trials use fresh servers so leftover work cannot enter the steady scenarios.
        for count in workers:
            affinity = _affinity(cpus, effective, count)
            risk, _ = _service_pair(count, affinity, limit)
            try:
                risk.start()
                risk.wait_ready()
                points = summary[str(count)] = []
                for rate in (10,) if args.smoke else CAPACITY_RATES:
                    point = Scenario(f"capacity-{count}-{rate}", rate, 1.5 if args.smoke else 30)
                    points.append(_measure(point, risk, None, affinity, data, scratch))
                    _write(out / "capacity.json", summary)
            finally:
                risk.stop()


if __name__ == "__main__":
    main()
