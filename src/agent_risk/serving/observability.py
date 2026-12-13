"""Low-cardinality service metrics and an allowlisted JSONL audit event."""

import json
import logging
import sys
from collections import deque
from collections.abc import Callable
from time import perf_counter
from typing import Final, Literal

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

from agent_risk.catalog import Effect
from agent_risk.gateway import CallFeatures, Match
from agent_risk.serving.contracts import (
    ID_PATTERN,
    GatewayReply,
    Mode,
    ModelDecision,
    ModelRefusal,
    Route,
    ScoreReply,
)

AuditSink = Callable[[str], None]
PILOT_WINDOW_SIZE: Final = 200
LATENCY_BUCKETS: Final = (
    0.0001,
    0.00025,
    0.0005,
    0.001,
    0.0025,
    0.005,
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    1,
)


def audit_sink(process: str) -> AuditSink:
    logger = logging.getLogger(f"agent_risk.audit.{process}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not logger.handlers:
        logger.addHandler(logging.StreamHandler(sys.stdout))
    return logger.info


def elapsed_ms(start: float) -> float:
    return (perf_counter() - start) * 1000


def emit_decision(
    sink: AuditSink,
    process: Literal["risk", "gateway"],
    reply: ScoreReply | GatewayReply,
    call: CallFeatures | None,
) -> None:
    score = reply if isinstance(reply, ScoreReply) else reply.score
    b1 = score.b1 if score else None
    model = score.catboost if score else None
    refusal = reply.refusal if isinstance(reply, ScoreReply) else reply.reason
    sink(
        json.dumps(
            {
                "event": "routing_decision",
                "process": process,
                "request_id": reply.request_id,
                "run_id": call.run_id if call and ID_PATTERN.fullmatch(call.run_id) else None,
                "call_id": call.call_id if call and ID_PATTERN.fullmatch(call.call_id) else None,
                "route": reply.route.value,
                "refusal": refusal.value if refusal else None,
                "reason_codes": [refusal.value] if refusal else list(b1.reason_codes) if b1 else [],
                "versions": score.versions.model_dump(mode="json") if score else None,
                "b1_score": b1.score if b1 else None,
                "model_status": model.status.value if model else None,
                "model_refusal": model.reason.value if isinstance(model, ModelRefusal) else None,
                "raw_score": model.raw_score if isinstance(model, ModelDecision) else None,
                "calibrated_probability": (
                    model.calibrated_probability if isinstance(model, ModelDecision) else None
                ),
            },
            separators=(",", ":"),
            allow_nan=False,
        )
    )


class RiskMetrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.requests = Counter(
            "risk_requests", "Requests by outcome", ("status", "route"), registry=self.registry
        )
        self.refusals = Counter(
            "risk_refusals", "Refusals by reason", ("reason",), registry=self.registry
        )
        self.shadow_refusals = Counter(
            "risk_shadow_refusals",
            "CatBoost refusals in shadow mode",
            ("reason",),
            registry=self.registry,
        )
        self.latency = Histogram(
            "risk_latency_seconds",
            "Request and stage latency",
            ("stage",),
            buckets=LATENCY_BUCKETS,
            registry=self.registry,
        )
        self.scores = Histogram(
            "risk_raw_score",
            "CatBoost raw score by context",
            ("context",),
            buckets=(0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1),
            registry=self.registry,
        )
        self.matches = Counter(
            "risk_match_values",
            "Match values by feature and context",
            ("context", "field", "value"),
            registry=self.registry,
        )

    def record(self, reply: ScoreReply, call: CallFeatures | None, started: float) -> None:
        self.requests.labels(reply.status, reply.route).inc()
        if reply.refusal is not None:
            self.refusals.labels(reply.refusal).inc()
        if reply.versions.mode is Mode.SHADOW and isinstance(reply.catboost, ModelRefusal):
            self.shadow_refusals.labels(reply.catboost.reason).inc()
        self.latency.labels("validation").observe(reply.timing.validation_ms / 1000)
        if reply.timing.inference_ms > 0:
            self.latency.labels("inference").observe(reply.timing.inference_ms / 1000)
        self.latency.labels("total").observe(perf_counter() - started)
        if call is None:
            return
        for field, value in (
            ("object_matches_task", call.object_matches_task),
            ("recipient_matches_task", call.recipient_matches_task),
            ("payload_class_allowed", call.payload_class_allowed),
        ):
            # ``na`` is exposed separately so it can be excluded from the denominator.
            self.matches.labels(call.context_level, field, Match(value)).inc()
        if isinstance(reply.catboost, ModelDecision):
            self.scores.labels(call.context_level).observe(reply.catboost.raw_score)


class GatewayMetrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.routes = Counter(
            "gateway_routes",
            "Tool-call routes and their reasons",
            ("route", "reason"),
            registry=self.registry,
        )
        self.latency = Histogram(
            "gateway_latency_seconds",
            "Tool-call handler and sidecar call latency",
            ("stage",),
            buckets=LATENCY_BUCKETS,
            registry=self.registry,
        )
        self.circuit_state = Gauge(
            "gateway_circuit_breaker_state",
            "0 = closed, 1 = open, 2 = half-open",
            registry=self.registry,
        )
        self._pilot_window: deque[bool] = deque(maxlen=PILOT_WINDOW_SIZE)
        Gauge(
            "gateway_pilot_window_calls",
            "IAM-approved known writes and sends in the pilot window",
            registry=self.registry,
        ).set_function(lambda: len(self._pilot_window))
        Gauge(
            "gateway_pilot_window_holds",
            "Tool calls held on evaluator failure in the pilot window",
            registry=self.registry,
        ).set_function(lambda: sum(self._pilot_window))

    def record(self, reply: GatewayReply, effect: Effect | None, started: float) -> None:
        self.routes.labels(reply.route, reply.reason or "none").inc()
        if reply.route is not Route.DENY and effect in (Effect.WRITE, Effect.SEND):
            self._pilot_window.append(reply.route is Route.HOLD)
        self.latency.labels("handler").observe(perf_counter() - started)
