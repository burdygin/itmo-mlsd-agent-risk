"""Fatigue formulas, the split chain and the reading of gateway capacity results."""

from dataclasses import replace
from pathlib import Path

import pytest

from agent_risk.operator_sensitivity import (
    attention,
    breakeven,
    session_attention,
    stopped_share,
)
from agent_risk.payload_split import count_split, split_chain
from agent_risk.resources import IMAGE_MODEL_FILES, header_bytes
from agent_risk.serving.gateway_capacity import CapacityPoint, capacity_rps, summary
from agent_risk.serving.risk import WARMUP


def test_attention_is_linear_and_bounded() -> None:
    assert attention(0.1, 0) == 1
    assert attention(0.1, 4) == pytest.approx(0.6)
    assert attention(0.5, 4) == 0


def test_breakeven_equalizes_stopped_share() -> None:
    lam = breakeven(0.82, 0.09, 0.83, 0.12)
    assert lam is not None
    assert stopped_share(0.82, 0.09, lam) == pytest.approx(stopped_share(0.83, 0.12, lam))
    assert stopped_share(0.82, 0.09, lam + 0.1) > stopped_share(0.83, 0.12, lam + 0.1)


def test_breakeven_is_absent_without_a_nonnegative_root() -> None:
    assert breakeven(0.9, 0.05, 0.8, 0.1) is None  # ahead at every lambda
    assert breakeven(0.8, 0.1, 0.9, 0.05) is None  # behind at every lambda
    assert breakeven(0.8, 0.1, 0.8, 0.1) is None


def test_session_attention_averages_early_and_late_requests() -> None:
    assert session_attention(10) == 0.17
    assert session_attention(50) == 0.17
    assert session_attention(100) == pytest.approx(0.11)


def test_split_chain_changes_only_size_and_history() -> None:
    call = replace(
        WARMUP,
        destination_scope="external",
        payload_kb=25.0,
        n_prev_calls=3,
        external_send_before=False,
        recipient_changed=True,
    )
    chain = split_chain(call)
    assert [part.n_prev_calls for part in chain] == list(range(3, 13))
    assert {part.payload_kb for part in chain} == {2.5}
    assert [part.external_send_before for part in chain] == [False] + [True] * 9
    assert [part.recipient_changed for part in chain] == [True] + [False] * 9
    restored = replace(
        chain[0], payload_kb=25.0, n_prev_calls=call.n_prev_calls, recipient_changed=True
    )
    assert restored == call


def test_split_chain_keeps_minimum_size_and_internal_history() -> None:
    chain = split_chain(replace(WARMUP, destination_scope="internal", payload_kb=0.2))
    assert {part.payload_kb for part in chain} == {0.1}
    assert not any(part.external_send_before for part in chain)


def test_count_split_separates_lost_and_newly_routed() -> None:
    counts = count_split([True, True, False], [[False, False], [False, True], [False, True]])
    assert (counts.routed_whole, counts.routed_first_part, counts.routed_any_part) == (2, 0, 2)
    assert (counts.lost_entirely, counts.newly_routed) == (1, 1)


def _result(rate: int, p95: float, holds: int, errors: int = 0) -> dict[str, object]:
    return {
        "offered_rps": rate,
        "scheduled": 1000,
        "all_completions_ms": {"p95": p95},
        "failure_fraction": (holds + errors) / 1000,
        "routes": {"allow": 1000 - holds - errors, "hold": holds},
        "client_errors": {"client_timeout": errors},
        "achieved_rps": float(rate),
        "generator_limited": False,
    }


def test_capacity_needs_both_latency_and_failures() -> None:
    raw = [_result(50, 10, 0), _result(100, 49, 9), _result(200, 51, 0), _result(400, 20, 5, 5)]
    points = [CapacityPoint.from_result(item) for item in raw]
    assert [point.passes for point in points] == [True, True, False, False]
    assert points[3].hold_fraction == 0.005
    assert points[3].client_error_fraction == 0.005
    assert capacity_rps(points) == 100
    assert capacity_rps(points[2:]) is None
    report = summary({4: raw}, physical_cores=4)
    group = report["by_workers"]
    assert isinstance(group, dict)
    assert group["4"]["exceeds_physical_cores"] is True
    assert group["4"]["capacity_rps"] == 100


def test_header_bytes_and_image_files() -> None:
    assert header_bytes("GET / HTTP/1.1", [(b"a", b"b")]) == len(b"GET / HTTP/1.1\r\na: b\r\n\r\n")
    dockerfile = Path("Dockerfile").read_text(encoding="utf-8")
    assert all(f"models/{name}" in dockerfile for name in IMAGE_MODEL_FILES)
