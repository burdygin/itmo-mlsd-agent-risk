"""Wire, journal, disk and memory footprint of the service on validation v1."""

import shutil
import socket
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from threading import Thread
from time import monotonic, sleep

import httpx
import uvicorn
from fastapi import FastAPI

from agent_risk.dataset import OpenSplit, json_mapping, load_examples, read_json, sha256
from agent_risk.serving.config import GatewayConfig, read_config
from agent_risk.serving.contracts import (
    SCHEMA_VERSION,
    GatewayReply,
    ScoreReply,
    ScoreRequest,
    ToolCallRequest,
)
from agent_risk.serving.gateway import create_app as gateway_app
from agent_risk.serving.load_client import percentiles
from agent_risk.serving.risk import create_app as risk_app
from agent_risk.tables import write_manifest

IMAGE_MODEL_FILES = ("manifest.json", "catboost.cbm", "catboost.json", "serving.json")


def sizes(samples: list[int]) -> dict[str, float]:
    summary = percentiles([float(value) for value in samples])
    if summary is None:
        raise ValueError("no size samples")
    return {name: summary[name] for name in ("p50", "p95", "max")}


def header_bytes(start_line: str, headers: list[tuple[bytes, bytes]]) -> int:
    """HTTP/1.1 head on the wire: start line, ``name: value`` lines and the blank line."""
    return len(start_line) + 2 + sum(len(k) + 2 + len(v) + 2 for k, v in headers) + 2


@contextmanager
def _serve(app: FastAPI) -> Iterator[str]:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port: int = sock.getsockname()[1]
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, access_log=False, log_level="warning")
    )
    thread = Thread(target=server.run, daemon=True)
    thread.start()
    deadline = monotonic() + 30
    while not server.started:
        if not thread.is_alive() or monotonic() >= deadline:
            raise RuntimeError("server did not start")
        sleep(0.02)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=10)


def _exchange(
    url: str, path: str, requests: list[ScoreRequest]
) -> tuple[dict[str, object], list[bytes]]:
    measured: dict[str, list[int]] = {
        name: []
        for name in ("request_body", "request_headers", "response_body", "response_headers")
    }
    bodies: list[bytes] = []
    with httpx.Client(base_url=url, timeout=5.0, trust_env=False) as client:
        for request in requests:
            response = client.post(
                path,
                content=request.model_dump_json(),
                headers={"Content-Type": "application/json", "X-Request-ID": request.request_id},
            )
            response.raise_for_status()
            sent = response.request
            measured["request_body"].append(len(sent.content))
            measured["request_headers"].append(
                header_bytes(f"POST {path} HTTP/1.1", sent.headers.raw)
            )
            measured["response_body"].append(len(response.content))
            measured["response_headers"].append(
                header_bytes(
                    f"HTTP/1.1 {response.status_code} {response.reason_phrase}",
                    response.headers.raw,
                )
            )
            bodies.append(response.content)
    return {name: sizes(values) for name, values in measured.items()}, bodies


def _lines(lines: list[str]) -> dict[str, float]:
    return sizes([len(line.encode()) + 1 for line in lines])


def _usage(result: object) -> dict[str, object]:
    point = json_mapping(result)
    out: dict[str, object] = {"offered_rps": point["offered_rps"]}
    for key in ("risk_usage", "gateway_usage"):
        if key in point:
            usage = json_mapping(point[key])
            rss = json_mapping(usage["rss_mib"])
            out[key.removesuffix("_usage")] = {
                "rss_mib_p50": rss["p50"],
                "rss_mib_max": rss["max"],
                "cpu_pct_of_one_core_mean": usage["cpu_pct_mean"],
            }
    return out


def _load_usage(load: Path) -> dict[str, object]:
    capacity = json_mapping(read_json(load / "capacity.json"))
    upper: dict[str, object] = {}
    for workers, points in capacity.items():
        if not isinstance(points, list):
            raise ValueError("expected a list of load points")
        upper[workers] = [_usage(point) for point in points[-2:]]
    return {
        "direct_10_rps": _usage(read_json(load / "br06.json")),
        "gateway_10_rps": _usage(read_json(load / "gateway.json")),
        "sidecar_upper_steps_by_workers": upper,
        "source_sha256": {
            name: sha256(load / name) for name in ("br06.json", "gateway.json", "capacity.json")
        },
    }


def _image(name: str | None) -> dict[str, object]:
    docker = shutil.which("docker")
    if name is None or docker is None:
        return {"name": name, "bytes": None, "reason": "image was not built"}
    done = subprocess.run(
        [docker, "image", "inspect", "--format", "{{.Size}} {{.Os}}/{{.Architecture}}", name],
        capture_output=True,
        text=True,
    )
    if done.returncode != 0:
        return {"name": name, "bytes": None, "reason": "docker image inspect failed"}
    size, target = done.stdout.split()
    used = subprocess.run(
        [docker, "run", "--rm", name, "du", "-sx", "--block-size=1", "/"],
        capture_output=True,
        text=True,
    ).stdout.split()
    return {
        "name": name,
        "platform": target,
        # With the containerd image store this is the compressed content, not the files.
        "inspect_size_bytes": int(size),
        "unpacked_filesystem_bytes": int(used[0]) if used and used[0].isdecimal() else None,
    }


def resources(data: Path, models: Path, load: Path, output: Path, image: str | None) -> None:
    """Replay validation through real uvicorn servers and collect sizes."""
    rows = load_examples(data, OpenSplit.VALIDATION)
    config = read_config(models / "serving.json")
    direct = [
        ScoreRequest(
            schema_version=SCHEMA_VERSION,
            request_id=row.features.call_id,
            features=row.features,
        )
        for row in rows
    ]
    through: list[ScoreRequest] = [
        ToolCallRequest(
            schema_version=SCHEMA_VERSION,
            request_id=row.features.call_id,
            features=row.features,
            allowed_tools=(row.features.tool,),
        )
        for row in rows
    ]
    risk_lines: list[str] = []
    gateway_lines: list[str] = []
    with _serve(risk_app(config, model_dir=models, audit=risk_lines.append)) as risk_url:
        score_sizes, score_bodies = _exchange(risk_url, "/v1/score", direct)
        sidecar_journal = _lines(risk_lines)
        settings = GatewayConfig.model_validate({"risk_url": risk_url})
        app = gateway_app(settings, risk_settings=config, audit=gateway_lines.append)
        with _serve(app) as gateway_url:
            tool_sizes, tool_bodies = _exchange(gateway_url, "/v1/tool-calls", through)
    refused = sum(ScoreReply.model_validate_json(b).refusal is not None for b in score_bodies)
    held = sum(GatewayReply.model_validate_json(b).reason is not None for b in tool_bodies)
    if refused or held:
        raise ValueError(f"unexpected refusals during measurement: {refused}, {held}")
    files = {name: (models / name).stat().st_size for name in IMAGE_MODEL_FILES}
    write_manifest(
        output,
        {
            "split": "validation",
            "calls": len(rows),
            "mode": config.mode,
            "data_manifest_sha256": sha256(data / "manifest.json"),
            "config_sha256": sha256(models / "serving.json"),
            "units": "bytes",
            "http": {"/v1/score": score_sizes, "/v1/tool-calls": tool_sizes},
            "journal_line": {"sidecar": sidecar_journal, "gateway": _lines(gateway_lines)},
            "image_model_files": {"files": files, "total": sum(files.values())},
            "load": _load_usage(load),
            "docker_image": _image(image),
        },
    )
