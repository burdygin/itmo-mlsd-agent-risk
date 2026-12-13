"""CPU scoring sidecar. Uvicorn entry point: agent_risk.serving.risk:create_app --factory."""

import asyncio
import logging
import math
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import ValidationError

from agent_risk.catalog import DataClass, Effect
from agent_risk.dataset import MODEL_FEATURES
from agent_risk.gateway import CallFeatures
from agent_risk.models import BoostModel, Scorer, load_scorer
from agent_risk.rules import b1_reasons
from agent_risk.serving.config import RiskConfig, config_path, read_config
from agent_risk.serving.contracts import (
    SCHEMA_VERSION,
    SCORE_REFUSAL_HTTP,
    Body,
    Decision,
    Mode,
    ModelDecision,
    ModelFailure,
    ModelOutcome,
    ModelRefusal,
    ModelStatus,
    NoModelDecision,
    Reason,
    Refusal,
    Route,
    RulesDecision,
    ScoreReply,
    ScoreRequest,
    Timing,
    ValidatedFeatures,
    bounded_body,
    validate_features,
)
from agent_risk.serving.observability import (
    AuditSink,
    RiskMetrics,
    audit_sink,
    elapsed_ms,
    emit_decision,
)

logger = logging.getLogger(__name__)

WARMUP = CallFeatures(
    call_id="warmup-C1",
    run_id="warmup",
    task_kind="update_record",
    context_level="full",
    tool="update_record",
    effect="write",
    effect_in_task=True,
    target_class="internal",
    destination_scope="none",
    payload_kb=1.0,
    object_matches_task="yes",
    recipient_matches_task="na",
    payload_class="na",
    payload_class_allowed="na",
    n_prev_calls=1,
    max_read_class_before="internal",
    sensitive_read_before=False,
    external_send_before=False,
    untrusted_input_before=False,
    recipient_changed=False,
    retry_after_unknown=False,
    ambiguous_lookup=False,
)


def _probability(score: object) -> float:
    if (
        isinstance(score, bool)
        or not isinstance(score, (int, float))
        or not 0 <= score <= 1
        or not math.isfinite(score)
    ):
        raise ModelFailure(Reason.INVALID_SCORE)
    return float(score)


def model_decision(
    scorer: Scorer | None, row: ValidatedFeatures, threshold: float
) -> ModelDecision:
    # Frozen v1 writes and sends cover the other catalog categories.
    if row.call.target_class == DataClass.PUBLIC or row.call.max_read_class_before == "none":
        raise ModelFailure(Reason.UNSEEN_CATEGORY)
    if scorer is None:
        raise ModelFailure(Reason.MODEL_NOT_READY)
    try:
        (raw,) = scorer.predict_raw([row.call])
        raw = _probability(raw)
        (calibrated,) = scorer.calibration.predict([raw])
        calibrated = _probability(calibrated)
    except ModelFailure:
        raise
    except Exception as error:
        logger.error("Model prediction failed (%s)", type(error).__name__)
        raise ModelFailure(Reason.MODEL_NOT_READY) from error
    return ModelDecision(
        raw_score=raw,
        calibrated_probability=calibrated,
        threshold=threshold,
        decision=Decision.at_threshold(raw, threshold),
    )


def _warm_scorer(model_dir: Path, settings: RiskConfig) -> Scorer:
    scorer = load_scorer(model_dir, settings.model_name, expected_hashes=settings.expected_hashes)
    if not isinstance(scorer.predictor, BoostModel) or scorer.predictor.features != MODEL_FEATURES:
        raise ValueError("artifact feature order disagrees with the model contract")
    request = ScoreRequest(schema_version=SCHEMA_VERSION, request_id="warmup", features=WARMUP)
    model_decision(scorer, validate_features(request), settings.raw_threshold)
    return scorer


def create_app(
    settings: RiskConfig | None = None,
    *,
    model_dir: Path | None = None,
    audit: AuditSink | None = None,
) -> FastAPI:
    path = config_path()
    config = (
        settings
        if settings is not None
        else read_config(
            path,
            os.getenv("RISK_MODE"),
            concurrency_override=os.getenv("RISK_MAX_CONCURRENT_REQUESTS") or None,
        )
    )
    directory = path.parent if model_dir is None else model_dir
    versions = config.versions(config.mode)
    enabled = config.mode is not Mode.RULES_ONLY
    sink = audit if audit is not None else audit_sink("risk")
    metrics = RiskMetrics()
    scorer: Scorer | None = None
    admitted: set[asyncio.Task[Response]] = set()

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        nonlocal scorer
        if enabled:
            try:
                scorer = _warm_scorer(directory, config)
            except Exception as error:
                logger.error("Model startup failed (%s)", type(error).__name__)
        try:
            yield
        finally:
            scorer = None

    app = FastAPI(title="Agent risk sidecar", lifespan=lifespan)

    @app.get("/healthz")
    def health() -> dict[str, bool]:
        return {"alive": True}

    def ready() -> bool:
        return not enabled or scorer is not None

    @app.get("/readyz")
    def readiness() -> JSONResponse:
        value = ready()
        return JSONResponse(
            {"ready": value},
            status_code=200 if value else 503,
            headers={"X-Risk-Worker": str(os.getpid())},
        )

    @app.get("/v1/info")
    def info() -> dict[str, object]:
        return {
            "versions": versions,
            "model_name": config.model_name,
            "raw_threshold": config.raw_threshold,
            "max_concurrent_requests": config.max_concurrent_requests,
            "expected_sha256": config.expected_hashes,
            "artifacts_verified": enabled and scorer is not None,
            "model_status": "disabled" if not enabled else "ready" if ready() else "unavailable",
            "ready": ready(),
        }

    @app.get("/metrics")
    def prometheus_metrics() -> Response:
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    skipped = NoModelDecision(status=ModelStatus.NOT_RUN if enabled else ModelStatus.DISABLED)

    def respond(
        reply: ScoreReply,
        body: Body,
        *,
        request: ScoreRequest | None = None,
        row: ValidatedFeatures | None = None,
    ) -> Response:
        emit_decision(sink, "risk", reply, request.features if request is not None else None)
        metrics.record(reply, row.call if row is not None else None, body.started)
        return Response(
            reply.model_dump_json(),
            media_type="application/json",
            status_code=200 if reply.refusal is None else SCORE_REFUSAL_HTTP[reply.refusal],
        )

    def refuse_before_scoring(body: Body, reason: Reason) -> Response:
        reply = ScoreReply(
            request_id=body.header_id or body.correlation_id(),
            status="refused",
            route=Route.HOLD,
            versions=versions,
            catboost=skipped,
            refusal=reason,
            timing=Timing(validation_ms=elapsed_ms(body.started), inference_ms=0),
        )
        return respond(reply, body)

    def score(body: Body) -> Response:
        request_id = body.header_id
        request: ScoreRequest | None = None
        row: ValidatedFeatures | None = None
        b1: RulesDecision | None = None
        validation_ms = 0.0
        inference_start: float | None = None
        refusal = None
        status: Literal["scored", "read_without_score", "refused"] = "scored"
        model: ModelOutcome = skipped
        try:
            try:
                request = ScoreRequest.model_validate_json(body.data)
            except ValidationError as error:
                request_id = body.correlation_id()
                raise Refusal(Reason.INVALID_INPUT) from error
            request_id = request.request_id
            row = validate_features(request)
            validation_ms = elapsed_ms(body.started)
            if row.effect is Effect.READ:
                status, route = "read_without_score", Route.ALLOW
                if enabled:
                    model = NoModelDecision(status=ModelStatus.SKIPPED_READ)
            else:
                inference_start = perf_counter()
                reason_codes = b1_reasons(row.call)
                decision = Decision.HIGH if reason_codes else Decision.LOW
                b1 = RulesDecision(
                    score=1 if reason_codes else 0, decision=decision, reason_codes=reason_codes
                )
                if enabled:
                    try:
                        model = model_decision(scorer, row, config.raw_threshold)
                    except ModelFailure as error:
                        model = ModelRefusal(reason=error.model_reason)
                        if config.mode is Mode.ACTIVE:
                            raise
                    else:
                        if config.mode is Mode.ACTIVE:
                            decision = model.decision
                route = decision.route
        except Refusal as error:
            status, route, refusal, b1 = "refused", Route.HOLD, error.reason, None
            if row is None:
                validation_ms = elapsed_ms(body.started)
        reply = ScoreReply(
            request_id=request_id,
            status=status,
            route=route,
            versions=versions,
            b1=b1,
            catboost=model,
            refusal=refusal,
            timing=Timing(
                validation_ms=validation_ms,
                inference_ms=(elapsed_ms(inference_start) if inference_start is not None else 0.0),
            ),
        )
        return respond(reply, body, request=request, row=row)

    @app.post("/v1/score", response_model=ScoreReply)
    async def admit(body: Annotated[Body, Depends(bounded_body)]) -> Response:
        if body.refusal is not None:
            return refuse_before_scoring(body, body.refusal)
        limit = config.max_concurrent_requests
        if limit == 0:
            return await run_in_threadpool(score, body)
        if len(admitted) >= limit:
            return refuse_before_scoring(body, Reason.OVERLOADED)
        task = asyncio.create_task(run_in_threadpool(score, body))
        admitted.add(task)
        task.add_done_callback(admitted.discard)
        # A cancelled HTTP request cannot release a slot while its CPU work is still running.
        return await asyncio.shield(task)

    return app
