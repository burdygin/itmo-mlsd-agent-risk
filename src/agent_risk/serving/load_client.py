"""Independent open-loop HTTP generator for validation v1 writes and sends."""

import argparse
import asyncio
import json
import math
import random
from collections import Counter
from contextlib import AsyncExitStack
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import aiohttp
from pydantic import TypeAdapter, ValidationError

from agent_risk.dataset import OpenSplit, load_examples
from agent_risk.rules import b1_reasons
from agent_risk.serving.contracts import (
    SCHEMA_VERSION,
    GatewayReply,
    Reason,
    Route,
    ScoreReply,
    ScoreRequest,
    Timing,
    ToolCallRequest,
)

PLACEHOLDER = "load-request-placeholder"


@dataclass(frozen=True, slots=True)
class Sample:
    body: bytes
    expected: Route


@dataclass(slots=True)
class Attempt:
    planned: float
    expected: Route
    dispatched: float = 0.0
    sent: float | None = None
    finished: float = 0.0
    status: int | None = None
    route: Route | None = None
    reason: Reason | None = None
    error: str | None = None
    timing: Timing | None = None

    @property
    def ok(self) -> bool:
        return self.status == 200 and self.error is None and self.route is self.expected


@dataclass(frozen=True, slots=True)
class TimelineEntry:
    planned_s: float
    finished_s: float
    expected: Route
    route: Route | None
    reason: Reason | None
    error: str | None


@dataclass(slots=True)
class Second:
    second: int
    scheduled: int = 0
    successful: int = 0
    hold: int = 0
    without_route: int = 0


SECONDS = TypeAdapter(list[Second])


@dataclass(frozen=True, slots=True)
class Point:
    url: str
    name: str
    rate: int
    duration: float
    gateway: bool
    keep_timeline: bool
    seed: int
    data: Path
    start_file: Path
    output: Path
    timeout: float = 1.0
    inflight_limit: int = 4096


def percentiles(samples: list[float]) -> dict[str, float] | None:
    if not samples:
        return None
    ordered = sorted(samples)
    last = len(ordered) - 1
    result = {}
    for name, fraction in (("p50", 0.50), ("p95", 0.95), ("p99", 0.99), ("max", 1.0)):
        index = last * fraction
        lo, hi = math.floor(index), math.ceil(index)
        result[name] = ordered[lo] + (ordered[hi] - ordered[lo]) * (index - lo)
    return result


def _samples(point: Point) -> list[Sample]:
    rows = load_examples(point.data, OpenSplit.VALIDATION)
    random.Random(point.seed).shuffle(rows)
    samples = []
    for row in rows:
        call = row.features
        request: ScoreRequest
        if point.gateway:
            request = ToolCallRequest(
                schema_version=SCHEMA_VERSION,
                request_id=PLACEHOLDER,
                features=call,
                allowed_tools=(call.tool,),
            )
        else:
            request = ScoreRequest(
                schema_version=SCHEMA_VERSION, request_id=PLACEHOLDER, features=call
            )
        samples.append(
            Sample(
                request.model_dump_json().encode(),
                Route.CONFIRM if b1_reasons(call) else Route.ALLOW,
            )
        )
    if not samples:
        raise ValueError("load requires validation writes and sends")
    return samples


async def _sent(
    _: aiohttp.ClientSession,
    ctx: SimpleNamespace,
    __: aiohttp.TraceRequestHeadersSentParams,
) -> None:
    attempt = ctx.trace_request_ctx
    if isinstance(attempt, Attempt) and attempt.sent is None:
        attempt.sent = monotonic()


async def _request(
    session: aiohttp.ClientSession,
    point: Point,
    sample: Sample,
    request_id: str,
    attempt: Attempt,
) -> None:
    attempt.dispatched = monotonic()
    try:
        body = sample.body.replace(PLACEHOLDER.encode(), request_id.encode(), 1)
        async with session.post(
            point.url,
            data=body,
            trace_request_ctx=attempt,
            headers={"X-Request-ID": request_id},
        ) as response:
            attempt.status = response.status
            content = await response.read()
        score: ScoreReply | None
        if point.gateway:
            reply = GatewayReply.model_validate_json(content)
            score = reply.score
            attempt.route, attempt.reason = reply.route, reply.reason
            returned_id = reply.request_id
        else:
            score = ScoreReply.model_validate_json(content)
            attempt.route, attempt.reason = score.route, score.refusal
            returned_id = score.request_id
        if score is not None:
            attempt.timing = score.timing
        if returned_id != request_id:
            attempt.error = "wrong_request_id"
        elif attempt.route not in (attempt.expected, Route.HOLD):
            attempt.error = "wrong_route"
    except TimeoutError:
        attempt.error = "client_timeout"
    except aiohttp.ClientError:
        attempt.error = "client_transport"
    except ValidationError:
        attempt.error = "invalid_response"
    finally:
        attempt.finished = monotonic()


@dataclass(slots=True)
class LoadRun:
    point: Point
    started: float
    attempts: list[Attempt] = field(default_factory=list)
    max_inflight: int = 0

    def result(self, *, by_second: bool = False) -> dict[str, object]:
        ok = [attempt for attempt in self.attempts if attempt.ok]
        errors = Counter(attempt.error for attempt in self.attempts if attempt.error is not None)
        reasons = Counter(attempt.reason for attempt in self.attempts if attempt.reason is not None)
        duration = self.point.duration
        count = len(self.attempts)
        dispatch = percentiles(
            [1000 * (a.dispatched - a.planned) for a in self.attempts if a.dispatched]
        )
        result: dict[str, object] = {
            "name": self.point.name,
            "offered_rps": self.point.rate,
            "duration_s": duration,
            "started_monotonic": self.started,
            "scheduled": count,
            "successful": len(ok),
            "http_statuses": dict(
                Counter(str(a.status) for a in self.attempts if a.status is not None)
            ),
            "routes": dict(Counter(a.route for a in self.attempts if a.route is not None)),
            "client_errors": dict(errors),
            "refusals": dict(reasons),
            "timeout_fraction": (errors["client_timeout"] + reasons[Reason.TIMEOUT]) / count,
            "failure_fraction": (count - len(ok)) / count,
            "achieved_rps": sum(a.finished < self.started + duration for a in ok) / duration,
            "successful_per_offered_second_including_drain": len(ok) / duration,
            "max_inflight": self.max_inflight,
            "client_ms": percentiles([1000 * (a.finished - a.planned) for a in ok]),
            "all_completions_ms": percentiles(
                [1000 * (a.finished - a.planned) for a in self.attempts]
            ),
            "validation_ms": percentiles(
                [a.timing.validation_ms for a in ok if a.timing is not None]
            ),
            "inference_ms": percentiles(
                [a.timing.inference_ms for a in ok if a.timing is not None]
            ),
            "dispatch_lag_ms": dispatch,
            "header_send_lag_ms": percentiles(
                [1000 * (a.sent - a.planned) for a in self.attempts if a.sent is not None]
            ),
            "generator_limited": bool(
                errors["generator_overflow"] or (dispatch and dispatch["p95"] > 5)
            ),
        }
        if self.point.keep_timeline:
            result["timeline"] = [
                asdict(
                    TimelineEntry(
                        a.planned - self.started,
                        a.finished - self.started,
                        a.expected,
                        a.route,
                        a.reason,
                        a.error,
                    )
                )
                for a in self.attempts
            ]
        if by_second:
            seconds = [Second(second) for second in range(math.ceil(duration))]
            for a in self.attempts:
                bucket = seconds[math.floor(a.planned - self.started)]
                bucket.scheduled += 1
                bucket.successful += a.ok
                bucket.hold += a.error is None and a.route is Route.HOLD
                bucket.without_route += a.error is not None or a.route is None
            overloaded = [
                1000 * (a.finished - a.planned)
                for a in self.attempts
                if a.status == 503 and a.reason is Reason.OVERLOADED and a.error is None
            ]
            result.update(
                {
                    "seconds": [asdict(bucket) for bucket in seconds],
                    "overloaded_fraction": len(overloaded) / count,
                    "overloaded_ms": percentiles(overloaded),
                }
            )
        return result


async def run_phases(points: tuple[Point, ...]) -> dict[str, LoadRun]:
    samples: dict[bool, list[Sample]] = {}
    for point in points:
        if point.gateway not in samples:
            samples[point.gateway] = _samples(point)
    trace = aiohttp.TraceConfig()
    trace.on_request_headers_sent.append(_sent)
    pending: set[asyncio.Task[None]] = set()
    unexpected: list[BaseException] = []

    def complete(task: asyncio.Task[None]) -> None:
        pending.discard(task)
        if not task.cancelled() and (error := task.exception()) is not None:
            unexpected.append(error)

    async with AsyncExitStack() as stack:
        # A pending direct request cannot occupy a connection used by the gateway probe.
        sessions = {
            point.url: await stack.enter_async_context(
                aiohttp.ClientSession(
                    timeout=aiohttp.ClientTimeout(total=point.timeout),
                    connector=aiohttp.TCPConnector(limit=256),
                    trace_configs=[trace],
                    trust_env=False,
                    headers={"Content-Type": "application/json"},
                )
            )
            for point in {p.url: p for p in points}.values()
        }
        start = monotonic() + 0.25
        start_file = points[0].start_file
        ready = start_file.with_suffix(".new")
        ready.write_text(str(start), encoding="utf-8")
        ready.replace(start_file)
        results = {}
        for point in points:
            result = results[point.name] = LoadRun(point, start)
            corpus = samples[point.gateway]
            for index in range(round(point.rate * point.duration)):
                planned = start + index / point.rate
                await asyncio.sleep(max(0.0, planned - monotonic()))
                sample = corpus[index % len(corpus)]
                attempt = Attempt(planned, sample.expected)
                result.attempts.append(attempt)
                if len(pending) >= point.inflight_limit:
                    attempt.finished = monotonic()
                    attempt.error = "generator_overflow"
                    continue
                task = asyncio.create_task(
                    _request(sessions[point.url], point, sample, f"{point.name}-{index}", attempt)
                )
                pending.add(task)
                task.add_done_callback(complete)
                result.max_inflight = max(result.max_inflight, len(pending))
            start += point.duration
        await asyncio.gather(*pending, return_exceptions=True)
    if unexpected:
        raise RuntimeError("generator raised an unexpected exception") from unexpected[0]
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--rate", type=int, required=True)
    parser.add_argument("--duration", type=float, required=True)
    parser.add_argument("--gateway", action="store_true")
    parser.add_argument(
        "--phase", nargs=5, action="append", metavar=("NAME", "URL", "RPS", "SECONDS", "PATH")
    )
    parser.add_argument("--keep-timeline", action="store_true")
    parser.add_argument("--seed", type=int, default=20261114)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--start-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    point = Point(
        args.url,
        args.name,
        args.rate,
        args.duration,
        args.gateway,
        args.keep_timeline,
        args.seed,
        args.data,
        args.start_file,
        args.output,
    )
    result: dict[str, object]
    if args.phase:
        phases = tuple(
            replace(
                point,
                name=name,
                url=url,
                rate=int(rate),
                duration=float(duration),
                gateway=path == "gateway",
            )
            for name, url, rate, duration, path in args.phase
        )
        runs = asyncio.run(run_phases(phases))
        result = {
            "name": point.name,
            "duration_s": sum(p.duration for p in phases),
            "phases": {name: run.result(by_second=True) for name, run in runs.items()},
        }
    else:
        result = asyncio.run(run_phases((point,)))[point.name].result()
    point.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
