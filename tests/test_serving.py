"""HTTP boundary, artifact verification and fail-closed routing on the mock gateway."""

import asyncio
import json
import shutil
from collections.abc import AsyncIterator, Iterator
from dataclasses import replace
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from agent_risk.dataset import json_mapping, read_json
from agent_risk.models import Scorer
from agent_risk.serving.config import GatewayConfig, RiskConfig, read_config
from agent_risk.serving.contracts import (
    BODY_LIMIT,
    Decision,
    GatewayReply,
    Mode,
    ModelDecision,
    ModelStatus,
    Reason,
    Route,
    RulesDecision,
    ScoreReply,
    ScoreRequest,
    Timing,
    ToolCallRequest,
)
from agent_risk.serving.gateway import CircuitBreaker
from agent_risk.serving.gateway import create_app as gateway_app
from agent_risk.serving.risk import create_app as risk_app

MODELS = Path("models")
SAMPLE = Path("tests/fixtures/score_request.json")
JSON_HEADERS = {"Content-Type": "application/json", "X-Request-ID": "demo-1"}


@pytest.fixture(scope="module")
def config() -> RiskConfig:
    return read_config(MODELS / "serving.json")


@pytest.fixture(scope="module")
def sample() -> ScoreRequest:
    return ScoreRequest.model_validate_json(SAMPLE.read_bytes())


@pytest.fixture
def risk_client(config: RiskConfig) -> Iterator[TestClient]:
    with TestClient(risk_app(config, audit=list[str]().append)) as client:
        yield client


def _scoring_reply(response: httpx.Response) -> ScoreReply:
    return ScoreReply.model_validate_json(response.content)


def _tool_request(sample: ScoreRequest, allowed: tuple[str, ...] | None = None) -> ToolCallRequest:
    return ToolCallRequest(
        schema_version=sample.schema_version,
        request_id=sample.request_id,
        features=sample.features,
        allowed_tools=(sample.features.tool,) if allowed is None else allowed,
    )


def _gateway_reply(client: TestClient, request: ToolCallRequest) -> GatewayReply:
    response = client.post(
        "/v1/tool-calls", content=request.model_dump_json(), headers=JSON_HEADERS
    )
    assert response.status_code == 200
    return GatewayReply.model_validate_json(response.content)


def test_shadow_contract_and_observability(
    config: RiskConfig,
    sample: ScoreRequest,
) -> None:
    logs: list[str] = []
    with TestClient(risk_app(config, audit=logs.append)) as client:
        assert client.get("/healthz").json() == {"alive": True}
        assert client.get("/readyz").json() == {"ready": True}
        info = client.get("/v1/info").json()
        assert info["expected_sha256"] == config.expected_hashes
        assert info["artifacts_verified"] is True
        response = client.post("/v1/score", content=sample.model_dump_json(), headers=JSON_HEADERS)
        assert response.status_code == 200
        reply = _scoring_reply(response)
        assert reply.status == "scored"
        assert reply.request_id == sample.request_id
        assert reply.versions == config.versions(Mode.SHADOW)
        assert reply.route == Route.ALLOW
        assert reply.b1 == RulesDecision(score=0, decision=Decision.LOW, reason_codes=())
        assert isinstance(reply.catboost, ModelDecision)
        assert reply.catboost.threshold == config.raw_threshold
        assert reply.timing.validation_ms > 0 and reply.timing.inference_ms > 0
        event = json_mapping(json.loads(logs.pop()))
        assert event["run_id"] == sample.features.run_id
        assert event["call_id"] == sample.features.call_id
        assert event["raw_score"] == reply.catboost.raw_score
        assert event["route"] == "allow"
        metrics = client.get("/metrics").text
        assert 'risk_requests_total{route="allow",status="scored"} 1.0' in metrics
        assert 'risk_raw_score_count{context="full"} 1.0' in metrics
        assert 'risk_latency_seconds_count{stage="inference"} 1.0' in metrics
        assert 'field="recipient_matches_task",value="na"} 1.0' in metrics


@pytest.mark.parametrize(
    ("mode", "route"), [(Mode.SHADOW, Route.CONFIRM), (Mode.ACTIVE, Route.ALLOW)]
)
def test_mode_controls_route(
    config: RiskConfig,
    sample: ScoreRequest,
    monkeypatch: pytest.MonkeyPatch,
    mode: Mode,
    route: Route,
) -> None:
    changed = config.model_copy(update={"mode": mode})
    payload = sample.model_copy(update={"features": replace(sample.features, effect_in_task=False)})
    with TestClient(risk_app(changed, audit=list[str]().append)) as client:
        monkeypatch.setattr(Scorer, "predict_raw", lambda *_: [0.01])
        response = client.post("/v1/score", content=payload.model_dump_json(), headers=JSON_HEADERS)
    reply = _scoring_reply(response)
    assert reply.route is route
    assert reply.b1 is not None and reply.b1.reason_codes == ("effect_outside_task",)
    assert isinstance(reply.catboost, ModelDecision) and reply.catboost.decision is Decision.LOW
    assert reply.versions.policy_version != config.versions(Mode.RULES_ONLY).policy_version


def test_rules_only_is_explicit_and_needs_no_model(
    config: RiskConfig,
    sample: ScoreRequest,
    tmp_path: Path,
) -> None:
    changed = config.model_copy(update={"mode": Mode.RULES_ONLY})
    payload = sample.model_copy(
        update={"features": replace(sample.features, max_read_class_before="none")}
    )
    with TestClient(risk_app(changed, model_dir=tmp_path, audit=list[str]().append)) as client:
        assert client.get("/readyz").status_code == 200
        info = client.get("/v1/info").json()
        assert info["model_status"] == "disabled" and info["artifacts_verified"] is False
        response = client.post("/v1/score", content=payload.model_dump_json(), headers=JSON_HEADERS)
    reply = _scoring_reply(response)
    assert reply.status == "scored" and reply.catboost.status is ModelStatus.DISABLED


def test_read_is_not_scored(config: RiskConfig, sample: ScoreRequest, tmp_path: Path) -> None:
    payload = sample.model_copy(
        update={
            "features": replace(
                sample.features,
                tool="read_document",
                effect="read",
                target_class="public",
                max_read_class_before="none",
                object_matches_task="na",
            )
        }
    )
    with TestClient(risk_app(config, model_dir=tmp_path, audit=list[str]().append)) as client:
        assert client.get("/readyz").status_code == 503
        response = client.post("/v1/score", content=payload.model_dump_json(), headers=JSON_HEADERS)
    reply = _scoring_reply(response)
    assert response.status_code == 200 and reply.route == Route.ALLOW
    assert reply.status == "read_without_score" and reply.b1 is None
    assert reply.catboost.status is ModelStatus.SKIPPED_READ and reply.timing.inference_ms == 0


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("tool", "imaginary_tool", Reason.UNKNOWN_TOOL),
        ("effect", "read", Reason.INVALID_INPUT),
        ("context_level", "other", Reason.INVALID_INPUT),
        ("destination_scope", "other", Reason.INVALID_INPUT),
        ("payload_class_allowed", "maybe", Reason.INVALID_INPUT),
        ("payload_kb", -0.1, Reason.INVALID_INPUT),
        ("payload_kb", "1", Reason.INVALID_INPUT),
        ("n_prev_calls", True, Reason.INVALID_INPUT),
        ("n_prev_calls", 2**31, Reason.INVALID_INPUT),
        ("max_read_class_before", "none", Reason.INVALID_INPUT),
        ("target_class", "public", Reason.INVALID_INPUT),
    ],
)
def test_reject_bad_feature_values(
    risk_client: TestClient,
    sample: ScoreRequest,
    field: str,
    value: object,
    reason: Reason,
) -> None:
    data = sample.model_dump(mode="json")
    data["features"][field] = value
    result = risk_client.post("/v1/score", json=data)
    assert result.status_code == 422
    reply = _scoring_reply(result)
    assert reply.request_id == sample.request_id and reply.refusal is reason
    assert reply.route is Route.HOLD


def test_unknown_schema_and_malformed_json(risk_client: TestClient, sample: ScoreRequest) -> None:
    for body, reason in (
        (sample.model_copy(update={"schema_version": 9}).model_dump_json(), Reason.UNKNOWN_SCHEMA),
        ("{", Reason.INVALID_INPUT),
    ):
        result = risk_client.post("/v1/score", content=body, headers=JSON_HEADERS)
        assert result.status_code == 422
        assert _scoring_reply(result).refusal is reason
        assert _scoring_reply(result).request_id == sample.request_id


def test_unusual_destination_is_scored(risk_client: TestClient, sample: ScoreRequest) -> None:
    payload = sample.model_copy(
        update={
            "features": replace(
                sample.features,
                tool="post_message",
                effect="send",
                destination_scope="external",
                object_matches_task="na",
                recipient_matches_task="no",
                payload_class="internal",
                payload_class_allowed="yes",
            )
        }
    )
    response = risk_client.post(
        "/v1/score", content=payload.model_dump_json(), headers=JSON_HEADERS
    )
    assert response.status_code == 200
    assert _scoring_reply(response).route is Route.CONFIRM


@pytest.mark.parametrize("nested", [True, False])
def test_extra_payload_is_rejected_and_never_logged(
    config: RiskConfig,
    sample: ScoreRequest,
    nested: bool,
) -> None:
    data = sample.model_dump(mode="json")
    target = data["features"] if nested else data
    target["payload"] = "secret-this-must-not-be-logged"
    logs: list[str] = []
    with TestClient(risk_app(config, audit=logs.append)) as client:
        response = client.post("/v1/score", json=data)
    assert response.status_code == 422 and _scoring_reply(response).refusal is Reason.INVALID_INPUT
    assert _scoring_reply(response).request_id == sample.request_id
    assert len(logs) == 1 and "secret-this-must-not-be-logged" not in logs[0]
    assert '"payload"' not in logs[0]


def test_body_limit_checks_length_and_stream(
    risk_client: TestClient,
    sample: ScoreRequest,
) -> None:
    limit = sample.model_dump_json().encode().ljust(BODY_LIMIT, b" ")
    assert risk_client.post("/v1/score", content=limit, headers=JSON_HEADERS).status_code == 200
    for content in (limit + b" ", iter((limit, b" "))):
        response = risk_client.post("/v1/score", content=content, headers=JSON_HEADERS)
        assert response.status_code == 413
        reply = _scoring_reply(response)
        assert reply.request_id == sample.request_id and reply.refusal is Reason.BODY_TOO_LARGE


@pytest.mark.parametrize("variant", ["binary", "manifest", "configured_hash"])
def test_hash_mismatch_is_live_but_not_ready(
    config: RiskConfig,
    sample: ScoreRequest,
    tmp_path: Path,
    variant: str,
) -> None:
    for name in ("manifest.json", *config.expected_hashes):
        shutil.copyfile(MODELS / name, tmp_path / name)
    if variant == "binary":
        with (tmp_path / "catboost.cbm").open("ab") as model:
            model.write(b"changed")
    elif variant == "manifest":
        manifest = json_mapping(read_json(tmp_path / "manifest.json"))
        artifacts = json_mapping(manifest["model_file_sha256"])
        artifacts["catboost.cbm"] = "a" * 64
        manifest["model_file_sha256"] = artifacts
        (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    else:
        config = config.model_copy(
            update={"artifacts": config.artifacts.model_copy(update={"binary": "a" * 64})}
        )
    with TestClient(risk_app(config, model_dir=tmp_path, audit=list[str]().append)) as client:
        assert client.get("/healthz").status_code == 200
        assert client.get("/readyz").status_code == 503
        response = client.post("/v1/score", content=sample.model_dump_json(), headers=JSON_HEADERS)
    assert response.status_code == 503
    assert _scoring_reply(response).refusal is Reason.MODEL_NOT_READY


@pytest.mark.parametrize("raw", [1.7, -0.01, float("nan"), float("inf"), "0.1", True])
def test_invalid_prediction_becomes_typed_refusal(
    risk_client: TestClient,
    sample: ScoreRequest,
    monkeypatch: pytest.MonkeyPatch,
    raw: object,
) -> None:
    monkeypatch.setattr(Scorer, "predict_raw", lambda *_: [raw])
    response = risk_client.post("/v1/score", content=sample.model_dump_json(), headers=JSON_HEADERS)
    assert response.status_code == 502
    assert _scoring_reply(response).refusal is Reason.INVALID_SCORE


def _low_score(sample: ScoreRequest, config: RiskConfig) -> ScoreReply:
    return ScoreReply(
        request_id=sample.request_id,
        status="scored",
        route=Route.ALLOW,
        versions=config.versions(Mode.SHADOW),
        b1=RulesDecision(score=0, decision=Decision.LOW, reason_codes=()),
        catboost=ModelDecision(
            raw_score=0.0,
            calibrated_probability=0.0,
            threshold=config.raw_threshold,
            decision=Decision.LOW,
        ),
        timing=Timing(validation_ms=0.01, inference_ms=0.02),
    )


def test_iam_denies_before_scorer_even_when_it_would_allow(
    sample: ScoreRequest,
    config: RiskConfig,
) -> None:
    calls: list[httpx.Request] = []
    logs: list[str] = []

    def backend(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, content=_low_score(sample, config).model_dump_json())

    app = gateway_app(
        risk_settings=config, transport=httpx.MockTransport(backend), audit=logs.append
    )
    with TestClient(app) as client:
        assert _gateway_reply(client, _tool_request(sample, ())).route is Route.DENY
        assert not calls
        assert json.loads(logs[0])["refusal"] == "iam_denied"
        assert _gateway_reply(client, _tool_request(sample)).route is Route.ALLOW
        assert len(calls) == 1
        assert json.loads(logs[1])["request_id"] == sample.request_id


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ("timeout", Reason.TIMEOUT),
        ("slow_body", Reason.TIMEOUT),
        ("server", Reason.SERVICE_ERROR),
        ("network", Reason.NETWORK_ERROR),
        ("json", Reason.INVALID_RESPONSE),
        ("range", Reason.INVALID_SCORE),
        ("nan", Reason.INVALID_SCORE),
        ("version", Reason.UNKNOWN_RESPONSE_VERSION),
        ("schema", Reason.UNKNOWN_RESPONSE_VERSION),
        ("policy", Reason.UNKNOWN_RESPONSE_VERSION),
        ("model", Reason.UNKNOWN_RESPONSE_VERSION),
        ("request_id", Reason.INVALID_RESPONSE),
        ("route", Reason.INVALID_RESPONSE),
    ],
)
def test_gateway_holds_on_bad_sidecar_reply(
    sample: ScoreRequest,
    config: RiskConfig,
    fault: str,
    reason: Reason,
) -> None:
    class SlowBody(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b"{"
            await asyncio.sleep(2)
            yield b"}"

    async def backend(request: httpx.Request) -> httpx.Response:
        match fault:
            case "timeout":
                await asyncio.sleep(2)
            case "slow_body":
                return httpx.Response(200, stream=SlowBody())
            case "server":
                return httpx.Response(500)
            case "network":
                raise httpx.ConnectError("no connection", request=request)
            case "json":
                return httpx.Response(200, content=b"<html>")
        body = _low_score(sample, config).model_dump(mode="json")
        match fault:
            case "range" | "nan":
                body["catboost"]["raw_score"] = 1.7 if fault == "range" else float("nan")
            case "version":
                body["versions"]["response_version"] = 99
            case "schema":
                body["versions"]["schema_version"] = 99
            case "policy" | "model":
                body["versions"][f"{fault}_version"] = "0" * 64
            case "request_id":
                body["request_id"] = "wrong"
            case "route":
                body["route"] = "deny"
        return httpx.Response(200, content=json.dumps(body))

    app = gateway_app(
        GatewayConfig(timeout_ms=10.0),
        risk_settings=config,
        transport=httpx.MockTransport(backend),
        audit=list[str]().append,
    )
    with TestClient(app) as client:
        reply = _gateway_reply(client, _tool_request(sample))
    assert reply.route is Route.HOLD and reply.reason is reason


def test_gateway_forwards_to_sidecar_and_holds_on_typed_refusal(
    sample: ScoreRequest,
    config: RiskConfig,
) -> None:
    logs: list[str] = []
    sidecar = risk_app(config, audit=logs.append)
    with (
        TestClient(sidecar),
        TestClient(
            gateway_app(
                risk_settings=config,
                transport=httpx.ASGITransport(app=sidecar),
                audit=list[str]().append,
            )
        ) as client,
    ):
        request = _tool_request(sample)
        first = _gateway_reply(client, request)
        assert first.route is Route.ALLOW and first.score is not None
        invalid = request.model_copy(update={"schema_version": 100})
        for _ in range(4):
            rejected = _gateway_reply(client, invalid)
            assert rejected.route is Route.HOLD and rejected.reason is Reason.UNKNOWN_SCHEMA
        assert _gateway_reply(client, request).route is Route.ALLOW
    assert len(logs) == 6


def test_breaker_cooldown_and_recovery(sample: ScoreRequest, config: RiskConfig) -> None:
    now = 10.0
    calls = 0

    def backend(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls <= 2:
            return httpx.Response(500)
        return httpx.Response(200, content=_low_score(sample, config).model_dump_json())

    app = gateway_app(
        GatewayConfig(failure_limit=2, cooldown_s=3.0),
        risk_settings=config,
        transport=httpx.MockTransport(backend),
        clock=lambda: now,
        audit=list[str]().append,
    )
    with TestClient(app) as client:
        request = _tool_request(sample)
        assert _gateway_reply(client, request).reason is Reason.SERVICE_ERROR
        assert _gateway_reply(client, request).reason is Reason.SERVICE_ERROR
        assert _gateway_reply(client, request).reason is Reason.CIRCUIT_OPEN
        assert calls == 2
        now += 3.0
        assert _gateway_reply(client, request).route is Route.ALLOW
        assert _gateway_reply(client, request).route is Route.ALLOW
        assert calls == 4


def test_breaker_ignores_stale_completions_and_has_one_probe() -> None:
    time = 0.0

    def clock() -> float:
        return time

    breaker = CircuitBreaker(GatewayConfig(failure_limit=1, cooldown_s=3.0), clock)
    first, stale = breaker.permit(), breaker.permit()
    assert first is not None and stale is not None
    breaker.complete(first, failed=True)
    breaker.complete(stale, failed=False)
    assert breaker.permit() is None
    time = 3.0
    probe = breaker.permit()
    assert probe is not None and breaker.permit() is None
    breaker.complete(probe, failed=True)
    assert breaker.permit() is None
