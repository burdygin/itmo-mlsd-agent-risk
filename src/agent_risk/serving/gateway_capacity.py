"""Typed reading of the step load through the gateway and the capacity criterion."""

from collections.abc import Mapping
from dataclasses import asdict, dataclass

from agent_risk.dataset import json_mapping

P95_BUDGET_MS = 50.0
FAILURE_LIMIT = 0.01


def _number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        raise ValueError(f"expected a number: {value!r}")
    return float(value)


@dataclass(frozen=True, slots=True)
class CapacityPoint:
    offered_rps: int
    p95_all_ms: float
    failure_fraction: float
    hold_fraction: float
    client_error_fraction: float
    successful_rps: float
    generator_limited: bool

    @property
    def passes(self) -> bool:
        return self.p95_all_ms <= P95_BUDGET_MS and self.failure_fraction < FAILURE_LIMIT

    @classmethod
    def from_result(cls, result: object) -> "CapacityPoint":
        """``failure_fraction`` counts every attempt without the expected normal route."""
        point = json_mapping(result)
        scheduled = _number(point["scheduled"])
        if scheduled <= 0:
            raise ValueError("load point without attempts")
        limited = point["generator_limited"]
        if not isinstance(limited, bool):
            raise ValueError("generator_limited must be boolean")
        errors = json_mapping(point["client_errors"])
        return cls(
            offered_rps=int(_number(point["offered_rps"])),
            p95_all_ms=_number(json_mapping(point["all_completions_ms"])["p95"]),
            failure_fraction=_number(point["failure_fraction"]),
            hold_fraction=_number(json_mapping(point["routes"]).get("hold", 0)) / scheduled,
            client_error_fraction=sum(map(_number, errors.values())) / scheduled,
            successful_rps=_number(point["achieved_rps"]),
            generator_limited=limited,
        )


def capacity_rps(points: list[CapacityPoint]) -> int | None:
    """Highest measured step that keeps both the latency budget and the failure limit."""
    return max((point.offered_rps for point in points if point.passes), default=None)


def summary(
    results: Mapping[int, list[dict[str, object]]], physical_cores: int
) -> dict[str, object]:
    workers: dict[str, object] = {}
    for count, raw in results.items():
        points = [CapacityPoint.from_result(item) for item in raw]
        workers[str(count)] = {
            "service_processes": 2 * count,
            "exceeds_physical_cores": 2 * count > physical_cores,
            "capacity_rps": capacity_rps(points),
            "steps": [{**asdict(p), "passes": p.passes} for p in points],
            "results": raw,
        }
    return {
        "criterion": {
            "p95_all_attempts_ms_at_most": P95_BUDGET_MS,
            "failure_fraction_below": FAILURE_LIMIT,
        },
        "circuit_breaker": "separate in every gateway worker process",
        "physical_cores": physical_cores,
        "by_workers": workers,
    }
