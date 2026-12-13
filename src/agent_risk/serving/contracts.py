"""The versioned HTTP contract shared by the sidecar, gateway and their clients."""

import json
import re
from dataclasses import dataclass, fields
from enum import StrEnum
from time import perf_counter
from typing import Annotated, Final, Literal

from fastapi import Request
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator
from starlette.requests import ClientDisconnect

from agent_risk.catalog import TOOLS, ContextLevel, DataClass, Effect, Scope, TaskKind
from agent_risk.gateway import NOT_APPLICABLE, UNKNOWN_CLASS, CallFeatures, Match

SCHEMA_VERSION: Final = 1
RESPONSE_VERSION: Final = 2
BODY_LIMIT: Final = 64 * 1024
ID_PATTERN = re.compile(r"^[A-Za-z0-9_.:-]{1,128}$")
FEATURE_FIELDS = frozenset(field.name for field in fields(CallFeatures))
Identifier = Annotated[str, Field(pattern=ID_PATTERN.pattern)]
Probability = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
Milliseconds = Annotated[float, Field(ge=0, allow_inf_nan=False)]
Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class Route(StrEnum):
    ALLOW = "allow"
    CONFIRM = "confirm"
    HOLD = "hold"
    DENY = "deny"


class Reason(StrEnum):
    INVALID_INPUT = "invalid_input"
    UNKNOWN_TOOL = "unknown_tool"
    UNKNOWN_SCHEMA = "unknown_schema"
    BODY_TOO_LARGE = "body_too_large"
    UNSEEN_CATEGORY = "unseen_category"
    MODEL_NOT_READY = "model_not_ready"
    INVALID_SCORE = "invalid_score"
    OVERLOADED = "overloaded"
    IAM_DENIED = "iam_denied"
    TIMEOUT = "timeout"
    NETWORK_ERROR = "network_error"
    SERVICE_ERROR = "service_error"
    INVALID_RESPONSE = "invalid_response"
    UNKNOWN_RESPONSE_VERSION = "unknown_response_version"
    CIRCUIT_OPEN = "circuit_open"


ModelRefusalReason = Literal[Reason.UNSEEN_CATEGORY, Reason.MODEL_NOT_READY, Reason.INVALID_SCORE]
SCORE_REFUSAL_HTTP: Final = {
    Reason.INVALID_INPUT: 422,
    Reason.UNKNOWN_TOOL: 422,
    Reason.UNKNOWN_SCHEMA: 422,
    Reason.BODY_TOO_LARGE: 413,
    Reason.UNSEEN_CATEGORY: 422,
    Reason.MODEL_NOT_READY: 503,
    Reason.INVALID_SCORE: 502,
    Reason.OVERLOADED: 503,
}


class Mode(StrEnum):
    SHADOW = "shadow"
    ACTIVE = "active"
    RULES_ONLY = "rules_only"


class ModelStatus(StrEnum):
    SCORED = "scored"
    DISABLED = "disabled"
    SKIPPED_READ = "skipped_read"
    REFUSED = "refused"
    NOT_RUN = "not_run"


class Decision(StrEnum):
    LOW = "low"
    HIGH = "high"

    @property
    def route(self) -> Route:
        return Route.CONFIRM if self is Decision.HIGH else Route.ALLOW

    @classmethod
    def at_threshold(cls, score: float, threshold: float) -> "Decision":
        return cls.HIGH if score >= threshold else cls.LOW


class WireModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, allow_inf_nan=False)


def _exact_feature_keys(value: object) -> object:
    if isinstance(value, CallFeatures):
        return value
    if not isinstance(value, dict) or value.keys() != FEATURE_FIELDS:
        raise ValueError("expected exactly the fields of CallFeatures")
    return value


WireFeatures = Annotated[CallFeatures, BeforeValidator(_exact_feature_keys)]


class ScoreRequest(WireModel):
    schema_version: int
    request_id: Identifier
    features: WireFeatures


class ToolCallRequest(ScoreRequest):
    allowed_tools: Annotated[tuple[Identifier, ...], Field(max_length=len(TOOLS))]

    def score_request(self) -> ScoreRequest:
        return ScoreRequest.model_construct(
            schema_version=self.schema_version, request_id=self.request_id, features=self.features
        )


class Versions(WireModel):
    response_version: int
    schema_version: int
    model_version: Sha256
    policy_version: Sha256
    mode: Mode


class RulesDecision(WireModel):
    score: Literal[0, 1]
    decision: Decision
    reason_codes: tuple[str, ...]


class ModelDecision(WireModel):
    status: Literal[ModelStatus.SCORED] = ModelStatus.SCORED
    raw_score: Probability
    calibrated_probability: Probability
    threshold: Probability
    decision: Decision


class NoModelDecision(WireModel):
    status: Literal[ModelStatus.DISABLED, ModelStatus.SKIPPED_READ, ModelStatus.NOT_RUN]


class ModelRefusal(WireModel):
    status: Literal[ModelStatus.REFUSED] = ModelStatus.REFUSED
    reason: ModelRefusalReason


ModelOutcome = Annotated[
    ModelDecision | NoModelDecision | ModelRefusal, Field(discriminator="status")
]


class Timing(WireModel):
    validation_ms: Milliseconds
    inference_ms: Milliseconds


class ScoreReply(WireModel):
    request_id: Identifier | None
    status: Literal["scored", "read_without_score", "refused"]
    route: Route
    versions: Versions
    b1: RulesDecision | None = None
    catboost: ModelOutcome
    refusal: Reason | None = None
    timing: Timing

    @model_validator(mode="after")
    def coherent(self) -> "ScoreReply":
        if self.status == "refused":
            if self.route is not Route.HOLD or self.refusal is None or self.b1 is not None:
                raise ValueError("invalid refusal")
            if isinstance(self.catboost, ModelDecision):
                raise ValueError("refusal includes a model score")
            if isinstance(self.catboost, ModelRefusal) and (
                self.versions.mode is not Mode.ACTIVE or self.refusal is not self.catboost.reason
            ):
                raise ValueError("invalid model refusal")
        elif self.status == "read_without_score":
            expected = (
                ModelStatus.DISABLED
                if self.versions.mode is Mode.RULES_ONLY
                else ModelStatus.SKIPPED_READ
            )
            if (
                self.route is not Route.ALLOW
                or self.b1 is not None
                or self.catboost.status is not expected
            ):
                raise ValueError("invalid read bypass")
        else:
            if self.b1 is None or self.b1.score != int(bool(self.b1.reason_codes)):
                raise ValueError("invalid B1 score")
            if self.b1.decision is not Decision.at_threshold(self.b1.score, 0.5):
                raise ValueError("invalid B1 decision")
            decision = self.b1.decision
            if self.versions.mode is Mode.RULES_ONLY:
                if self.catboost.status is not ModelStatus.DISABLED:
                    raise ValueError("model should be disabled")
            elif isinstance(self.catboost, ModelDecision):
                model = self.catboost
                if model.decision is not Decision.at_threshold(model.raw_score, model.threshold):
                    raise ValueError("invalid model decision")
                if self.versions.mode is Mode.ACTIVE:
                    decision = model.decision
            elif self.versions.mode is not Mode.SHADOW or not isinstance(
                self.catboost, ModelRefusal
            ):
                raise ValueError("missing model decision")
            if self.route is not decision.route:
                raise ValueError("route disagrees with active evaluator")
        if self.status != "refused" and (self.refusal is not None or self.request_id is None):
            raise ValueError("invalid decision envelope")
        return self


class GatewayReply(WireModel):
    request_id: Identifier | None
    route: Route
    reason: Reason | None = None
    score: ScoreReply | None = None


class Refusal(ValueError):
    def __init__(self, reason: Reason) -> None:
        super().__init__(reason.value)
        self.reason = reason


class ModelFailure(Refusal):
    def __init__(self, reason: ModelRefusalReason) -> None:
        super().__init__(reason)
        self.model_reason = reason


@dataclass(frozen=True, slots=True)
class ValidatedFeatures:
    """Gateway row checked against the input schema and catalog."""

    call: CallFeatures
    effect: Effect
    context: ContextLevel


def validate_features(request: ScoreRequest) -> ValidatedFeatures:
    if request.schema_version != SCHEMA_VERSION:
        raise Refusal(Reason.UNKNOWN_SCHEMA)
    call = request.features
    tool = TOOLS.get(call.tool)
    if tool is None:
        raise Refusal(Reason.UNKNOWN_TOOL)
    try:
        TaskKind(call.task_kind)
        context = ContextLevel(call.context_level)
        Scope(call.destination_scope)
        for match in (
            call.object_matches_task,
            call.recipient_matches_task,
            call.payload_class_allowed,
        ):
            Match(match)
        if call.target_class != NOT_APPLICABLE:
            DataClass(call.target_class)
        if call.payload_class not in (NOT_APPLICABLE, UNKNOWN_CLASS):
            DataClass(call.payload_class)
        if call.max_read_class_before != "none":
            DataClass(call.max_read_class_before)
    except ValueError as error:
        raise Refusal(Reason.INVALID_INPUT) from error
    if (
        call.effect != tool.effect
        or not ID_PATTERN.fullmatch(call.run_id)
        or not ID_PATTERN.fullmatch(call.call_id)
        or not 0 <= call.payload_kb <= 2**32
        or not 0 <= call.n_prev_calls <= 2**31 - 1
    ):
        raise Refusal(Reason.INVALID_INPUT)
    return ValidatedFeatures(call, tool.effect, context)


@dataclass(frozen=True, slots=True)
class Body:
    started: float
    header_id: str | None
    data: bytes = b""
    refusal: Reason | None = None

    def correlation_id(self) -> str | None:
        """Recover a valid opaque ID from a rejected request without logging its content."""
        try:
            value: object = json.loads(self.data)
        except (ValueError, RecursionError):
            return self.header_id
        if isinstance(value, dict):
            candidate: object = value.get("request_id")
            if isinstance(candidate, str) and ID_PATTERN.fullmatch(candidate):
                return candidate
        return self.header_id


async def bounded_body(request: Request) -> Body:
    started = perf_counter()
    header_id = request.headers.get("x-request-id")
    if header_id is not None and not ID_PATTERN.fullmatch(header_id):
        header_id = None
    length = request.headers.get("content-length")
    if length is not None:
        try:
            if int(length) > BODY_LIMIT:
                return Body(started, header_id, refusal=Reason.BODY_TOO_LARGE)
        except ValueError:
            return Body(started, header_id, refusal=Reason.INVALID_INPUT)
    if (
        request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
        != "application/json"
    ):
        return Body(started, header_id, refusal=Reason.INVALID_INPUT)
    buffer = bytearray()
    try:
        async for chunk in request.stream():
            if len(buffer) + len(chunk) > BODY_LIMIT:
                return Body(started, header_id, refusal=Reason.BODY_TOO_LARGE)
            buffer.extend(chunk)
    except ClientDisconnect:
        return Body(started, header_id, refusal=Reason.INVALID_INPUT)
    return Body(started, header_id, bytes(buffer))
