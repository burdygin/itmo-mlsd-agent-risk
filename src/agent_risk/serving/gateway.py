"""IAM-first mock tool gateway. Entry point: agent_risk.serving.gateway:create_app --factory."""

import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from time import monotonic
from typing import Annotated

import httpx
from fastapi import Depends, FastAPI, Response
from pydantic import ValidationError

from agent_risk.catalog import TOOLS, Effect
from agent_risk.serving.config import GatewayConfig, RiskConfig, config_path, read_config
from agent_risk.serving.contracts import (
    BODY_LIMIT,
    RESPONSE_VERSION,
    SCHEMA_VERSION,
    Body,
    GatewayReply,
    ModelDecision,
    Reason,
    Refusal,
    Route,
    ScoreReply,
    ScoreRequest,
    ToolCallRequest,
    bounded_body,
)
from agent_risk.serving.observability import AuditSink, audit_sink, emit_decision

_CLIENT_REFUSALS = frozenset(
    {
        Reason.BODY_TOO_LARGE,
        Reason.INVALID_INPUT,
        Reason.UNKNOWN_SCHEMA,
        Reason.UNKNOWN_TOOL,
    }
)


@dataclass(slots=True)
class CircuitBreaker:
    """Per worker, with one probe after cooldown. Older inflight results cannot close it."""

    settings: GatewayConfig
    clock: Callable[[], float] = monotonic
    failures: int = 0
    generation: int = 0
    open_until: float | None = None
    probing: bool = False

    def permit(self) -> int | None:
        if self.open_until is not None:
            if self.clock() < self.open_until or self.probing:
                return None
            self.probing = True
        return self.generation

    def complete(self, generation: int, *, failed: bool) -> None:
        if generation != self.generation:
            return
        if not failed:
            self.failures = 0
            self.open_until = None
        else:
            self.failures += 1
            if self.probing or self.failures >= self.settings.failure_limit:
                self.open_until = self.clock() + self.settings.cooldown_s
                self.generation += 1
        self.probing = False


async def _get_score(
    client: httpx.AsyncClient, request: ScoreRequest, config: RiskConfig, timeout_ms: float
) -> ScoreReply:
    try:
        async with asyncio.timeout(timeout_ms / 1000):
            async with client.stream(
                "POST",
                "/v1/score",
                content=request.model_dump_json(),
                headers={"Content-Type": "application/json", "X-Request-ID": request.request_id},
            ) as response:
                if response.status_code not in (200, 413, 422, 502, 503):
                    raise Refusal(Reason.SERVICE_ERROR)
                data = bytearray()
                async for chunk in response.aiter_bytes():
                    if len(data) + len(chunk) > BODY_LIMIT:
                        raise Refusal(Reason.INVALID_RESPONSE)
                    data.extend(chunk)
                succeeded = response.is_success
    except (TimeoutError, httpx.TimeoutException) as error:
        raise Refusal(Reason.TIMEOUT) from error
    except httpx.DecodingError as error:
        raise Refusal(Reason.INVALID_RESPONSE) from error
    except httpx.RequestError as error:
        raise Refusal(Reason.NETWORK_ERROR) from error

    try:
        scored = ScoreReply.model_validate_json(data)
    except ValidationError as error:
        if any(
            item["loc"][-1:] in (("raw_score",), ("calibrated_probability",))
            for item in error.errors(include_input=False)
        ):
            raise Refusal(Reason.INVALID_SCORE) from error
        raise Refusal(Reason.INVALID_RESPONSE) from error
    versions = scored.versions
    if (
        versions.response_version != RESPONSE_VERSION
        or versions.schema_version != SCHEMA_VERSION
        or versions != config.versions(versions.mode)
    ):
        raise Refusal(Reason.UNKNOWN_RESPONSE_VERSION)
    if scored.request_id != request.request_id or succeeded == (scored.status == "refused"):
        raise Refusal(Reason.INVALID_RESPONSE)
    if scored.refusal is not None:
        if scored.refusal not in _CLIENT_REFUSALS | {Reason.MODEL_NOT_READY, Reason.INVALID_SCORE}:
            raise Refusal(Reason.INVALID_RESPONSE)
        return scored
    tool = TOOLS.get(request.features.tool)
    if (
        request.schema_version != SCHEMA_VERSION
        or tool is None
        or tool.effect != request.features.effect
        or (tool.effect is Effect.READ) != (scored.status == "read_without_score")
    ):
        raise Refusal(Reason.INVALID_RESPONSE)
    if (
        isinstance(scored.catboost, ModelDecision)
        and scored.catboost.threshold != config.raw_threshold
    ):
        raise Refusal(Reason.UNKNOWN_RESPONSE_VERSION)
    return scored


def create_app(
    settings: GatewayConfig | None = None,
    *,
    risk_settings: RiskConfig | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    clock: Callable[[], float] = monotonic,
    audit: AuditSink | None = None,
) -> FastAPI:
    config = settings if settings is not None else GatewayConfig.from_env()
    risk = risk_settings if risk_settings is not None else read_config(config_path())
    sink = audit if audit is not None else audit_sink("gateway")
    client: httpx.AsyncClient
    breaker = CircuitBreaker(config, clock)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        nonlocal client
        async with httpx.AsyncClient(
            base_url=str(config.risk_url),
            transport=transport,
            trust_env=False,
            timeout=None,
        ) as client:
            yield

    app = FastAPI(title="Mock tool gateway", lifespan=lifespan)

    @app.get("/healthz")
    async def health() -> dict[str, bool]:
        return {"alive": True}

    @app.post("/v1/tool-calls", response_model=GatewayReply)
    async def tool_call(
        body: Annotated[Body, Depends(bounded_body)], response: Response
    ) -> GatewayReply:
        request: ToolCallRequest | None = None
        request_id = body.header_id
        scored: ScoreReply | None = None
        reason: Reason | None = None
        if body.refusal is not None:
            response.status_code = 413 if body.refusal is Reason.BODY_TOO_LARGE else 422
            route, reason = Route.HOLD, body.refusal
        else:
            try:
                request = ToolCallRequest.model_validate_json(body.data)
            except ValidationError:
                request_id = body.correlation_id()
                response.status_code = 422
                route, reason = Route.HOLD, Reason.INVALID_INPUT
            else:
                request_id = request.request_id
                if request.features.tool not in request.allowed_tools:
                    route, reason = Route.DENY, Reason.IAM_DENIED
                elif (permit := breaker.permit()) is None:
                    route, reason = Route.HOLD, Reason.CIRCUIT_OPEN
                else:
                    try:
                        scored = await _get_score(
                            client, request.score_request(), risk, config.timeout_ms
                        )
                    except Refusal as error:
                        route, reason = Route.HOLD, error.reason
                        breaker.complete(permit, failed=True)
                    except asyncio.CancelledError:
                        breaker.complete(permit, failed=True)
                        raise
                    else:
                        route, reason = scored.route, scored.refusal
                        breaker.complete(
                            permit, failed=reason is not None and reason not in _CLIENT_REFUSALS
                        )
        reply = GatewayReply(request_id=request_id, route=route, reason=reason, score=scored)
        emit_decision(sink, "gateway", reply, request.features if request else None)
        return reply

    return app
