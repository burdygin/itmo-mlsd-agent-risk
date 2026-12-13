"""HTTP boundary, artifact verification and fail-closed routing on the mock gateway."""

import asyncio
import json
import shutil
from collections.abc import AsyncIterator, Iterator
from dataclasses import replace
from pathlib import Path
from threading import Event

import httpx
import pytest
from fastapi.testclient import TestClient

from agent_risk.dataset import json_mapping, read_json
from agent_risk.gateway import CallFeatures
from agent_risk.models import Scorer
from agent_risk.serving.config import GatewayConfig, RiskConfig, read_config
from agent_risk.serving.contracts import (
    BODY_LIMIT,
    Decision,
    GatewayReply,
    Mode,
    ModelDecision,
    ModelRefusal,
    ModelStatus,
    NoModelDecision,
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
@pytest.mark.parametrize("mode", [Mode.SHADOW, Mode.ACTIVE])
def test_hash_mismatch_is_live_but_not_ready(
    config: RiskConfig,
    sample: ScoreRequest,
    tmp_path: Path,
    variant: str,
    mode: Mode,
) -> None:
    config = config.model_copy(update={"mode": mode})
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
    _assert_model_refusal(response, mode, ModelRefusal(reason=Reason.MODEL_NOT_READY), 503)


def _assert_model_refusal(
    response: httpx.Response,
    mode: Mode,
    model: ModelRefusal,
    active_status: int,
    b1_route: Route = Route.ALLOW,
) -> None:
    reply = _scoring_reply(response)
    assert reply.catboost == model and reply.request_id == "demo-1"
    if mode is Mode.SHADOW:
        assert response.status_code == 200 and reply.status == "scored"
        assert reply.refusal is None and reply.route is b1_route
        assert reply.b1 is not None and reply.b1.decision.route is b1_route
    else:
        assert response.status_code == active_status and reply.status == "refused"
        assert reply.refusal is model.reason and reply.route is Route.HOLD and reply.b1 is None


@pytest.mark.parametrize("mode", [Mode.SHADOW, Mode.ACTIVE])
@pytest.mark.parametrize("field", ["max_read_class_before", "target_class"])
def test_unseen_categories_only_refuse_the_model(
    config: RiskConfig,
    sample: ScoreRequest,
    mode: Mode,
    field: str,
) -> None:
    config = config.model_copy(update={"mode": mode})
    data = sample.model_dump(mode="json")
    data["features"][field] = "public" if field == "target_class" else "none"
    data["features"]["effect_in_task"] = False
    logs: list[str] = []
    with TestClient(risk_app(config, audit=logs.append)) as client:
        response = client.post("/v1/score", json=data)
        metrics = client.get("/metrics").text
    _assert_model_refusal(
        response, mode, ModelRefusal(reason=Reason.UNSEEN_CATEGORY), 422, Route.CONFIRM
    )
    event = json_mapping(json.loads(logs[0]))
    assert event["model_refusal"] == "unseen_category"
    if mode is Mode.SHADOW:
        assert event["refusal"] is None and event["reason_codes"] == ["effect_outside_task"]
        assert 'risk_shadow_refusals_total{reason="unseen_category"} 1.0' in metrics
        assert 'risk_refusals_total{reason="unseen_category"}' not in metrics
    else:
        assert 'risk_refusals_total{reason="unseen_category"} 1.0' in metrics
        assert 'risk_shadow_refusals_total{reason="unseen_category"}' not in metrics


@pytest.mark.parametrize("mode", [Mode.SHADOW, Mode.ACTIVE, Mode.RULES_ONLY])
def test_common_input_refusals_are_mode_independent(
    config: RiskConfig,
    sample: ScoreRequest,
    mode: Mode,
) -> None:
    config = config.model_copy(update={"mode": mode})
    with TestClient(risk_app(config, audit=list[str]().append)) as client:
        for field, value, reason in (
            ("tool", "unknown_tool", Reason.UNKNOWN_TOOL),
            ("effect", "read", Reason.INVALID_INPUT),
        ):
            data = sample.model_dump(mode="json")
            data["features"][field] = value
            reply = _scoring_reply(client.post("/v1/score", json=data))
            assert reply.refusal is reason and reply.route is Route.HOLD
        unknown = sample.model_copy(update={"schema_version": 91})
        reply = _scoring_reply(
            client.post("/v1/score", content=unknown.model_dump_json(), headers=JSON_HEADERS)
        )
        assert reply.refusal is Reason.UNKNOWN_SCHEMA and reply.route is Route.HOLD
        reply = _scoring_reply(
            client.post("/v1/score", content=b" " * (BODY_LIMIT + 1), headers=JSON_HEADERS)
        )
        assert reply.refusal is Reason.BODY_TOO_LARGE and reply.route is Route.HOLD


@pytest.mark.parametrize("raw", [1.7, -0.01, float("nan"), float("inf"), "0.1", True])
@pytest.mark.parametrize("mode", [Mode.SHADOW, Mode.ACTIVE])
def test_invalid_prediction_becomes_typed_refusal(
    config: RiskConfig,
    sample: ScoreRequest,
    monkeypatch: pytest.MonkeyPatch,
    raw: object,
    mode: Mode,
) -> None:
    with TestClient(
        risk_app(config.model_copy(update={"mode": mode}), audit=list[str]().append)
    ) as client:
        monkeypatch.setattr(Scorer, "predict_raw", lambda *_: [raw])
        response = client.post("/v1/score", content=sample.model_dump_json(), headers=JSON_HEADERS)
    _assert_model_refusal(response, mode, ModelRefusal(reason=Reason.INVALID_SCORE), 502)


@pytest.mark.parametrize("mode", [Mode.SHADOW, Mode.ACTIVE])
def test_raising_predictor_becomes_typed_refusal(
    config: RiskConfig,
    sample: ScoreRequest,
    monkeypatch: pytest.MonkeyPatch,
    mode: Mode,
) -> None:
    def broken(*_: object) -> list[float]:
        raise RuntimeError("prediction failed")

    with TestClient(
        risk_app(config.model_copy(update={"mode": mode}), audit=list[str]().append)
    ) as client:
        monkeypatch.setattr(Scorer, "predict_raw", broken)
        response = client.post("/v1/score", content=sample.model_dump_json(), headers=JSON_HEADERS)
    _assert_model_refusal(response, mode, ModelRefusal(reason=Reason.MODEL_NOT_READY), 503)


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
        metrics = client.get("/metrics")
        assert metrics.status_code == 200 and metrics.headers["content-type"].startswith(
            "text/plain"
        )
        assert 'gateway_routes_total{reason="iam_denied",route="deny"} 1.0' in metrics.text
        assert 'gateway_latency_seconds_count{stage="handler"} 1.0' in metrics.text
        assert 'gateway_latency_seconds_count{stage="sidecar"}' not in metrics.text
        assert _gateway_reply(client, _tool_request(sample)).route is Route.ALLOW
        assert len(calls) == 1
        assert json.loads(logs[1])["request_id"] == sample.request_id
        metrics = client.get("/metrics")
        assert 'gateway_routes_total{reason="none",route="allow"} 1.0' in metrics.text
        assert 'gateway_latency_seconds_count{stage="handler"} 2.0' in metrics.text
        assert 'gateway_latency_seconds_count{stage="sidecar"} 1.0' in metrics.text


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
        ("active_without_model", Reason.INVALID_RESPONSE),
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
            case "active_without_model":
                body["versions"] = config.versions(Mode.ACTIVE).model_dump(mode="json")
                body["catboost"] = {"status": "refused", "reason": "invalid_score"}
        return httpx.Response(200, content=json.dumps(body))

    app = gateway_app(
        GatewayConfig(timeout_ms=10.0),
        risk_settings=config,
        transport=httpx.MockTransport(backend),
        audit=list[str]().append,
    )
    with TestClient(app) as client:
        reply = _gateway_reply(client, _tool_request(sample))
        metrics = client.get("/metrics").text
        assert f'gateway_routes_total{{reason="{reason}",route="hold"}} 1.0' in metrics
        assert 'gateway_latency_seconds_count{stage="sidecar"} 1.0' in metrics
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


@pytest.mark.parametrize("mode", [Mode.ACTIVE, Mode.RULES_ONLY])
def test_shadow_gateway_rejects_a_reply_from_another_mode(
    sample: ScoreRequest,
    config: RiskConfig,
    mode: Mode,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def backend(_: httpx.Request) -> httpx.Response:
        model = _low_score(sample, config).catboost
        if mode is Mode.RULES_ONLY:
            model = NoModelDecision(status=ModelStatus.DISABLED)
        reply = ScoreReply(
            request_id=sample.request_id,
            status="scored",
            versions=config.versions(mode),
            route=Route.ALLOW if mode is Mode.ACTIVE else Route.CONFIRM,
            b1=RulesDecision(
                score=1, decision=Decision.HIGH, reason_codes=("effect_outside_task",)
            ),
            catboost=model,
            timing=Timing(validation_ms=0, inference_ms=0),
        )
        return httpx.Response(200, content=reply.model_dump_json())

    monkeypatch.setenv("RISK_MODE", "shadow")
    app = gateway_app(transport=httpx.MockTransport(backend), audit=list[str]().append)
    changed = sample.model_copy(update={"features": replace(sample.features, effect_in_task=False)})
    with TestClient(app) as client:
        reply = _gateway_reply(client, _tool_request(changed))
    assert reply.route is Route.HOLD and reply.reason is Reason.UNKNOWN_RESPONSE_VERSION


def test_gateway_reads_the_shared_mode_override(
    sample: ScoreRequest,
    config: RiskConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RISK_MODE", "rules_only")
    sidecar = risk_app(audit=list[str]().append)
    gate = gateway_app(transport=httpx.ASGITransport(app=sidecar), audit=list[str]().append)
    with TestClient(sidecar), TestClient(gate) as client:
        reply = _gateway_reply(client, _tool_request(sample))
    assert reply.route is Route.ALLOW and reply.score is not None
    assert reply.score.versions == config.versions(Mode.RULES_ONLY)
    assert reply.score.catboost.status is ModelStatus.DISABLED


@pytest.mark.parametrize("mode", [Mode.SHADOW, Mode.ACTIVE])
def test_gateway_uses_b1_for_shadow_model_refusal(
    sample: ScoreRequest,
    config: RiskConfig,
    mode: Mode,
) -> None:
    config = config.model_copy(update={"mode": mode})
    sidecar = risk_app(config, audit=list[str]().append)
    logs: list[str] = []
    gate = gateway_app(
        GatewayConfig(failure_limit=1),
        risk_settings=config,
        transport=httpx.ASGITransport(app=sidecar),
        audit=logs.append,
    )
    request = _tool_request(
        sample.model_copy(update={"features": replace(sample.features, target_class="public")})
    )
    with TestClient(sidecar), TestClient(gate) as client:
        for _ in range(2):
            result = _gateway_reply(client, request)
            assert result.score is not None and isinstance(result.score.catboost, ModelRefusal)
            expected = (
                (Route.ALLOW, None) if mode is Mode.SHADOW else (Route.HOLD, Reason.UNSEEN_CATEGORY)
            )
            assert (result.route, result.reason) == expected
    assert json.loads(logs[-1])["model_refusal"] == "unseen_category"


@pytest.mark.parametrize(("limit", "cancel"), [(0, False), (1, False), (1, True)])
def test_admission_bounds_inference_and_recovers_slots(
    config: RiskConfig,
    sample: ScoreRequest,
    monkeypatch: pytest.MonkeyPatch,
    limit: int,
    cancel: bool,
) -> None:
    started, release = Event(), Event()

    def predict(_: Scorer, calls: list[CallFeatures]) -> list[float]:
        if calls[0].call_id == "blocked-C1":
            started.set()
            assert release.wait(5)
        return [0.01]

    logs: list[str] = []
    app = risk_app(config.model_copy(update={"max_concurrent_requests": limit}), audit=logs.append)

    async def exercise() -> None:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://risk"
        ) as client:
            blocked = sample.model_copy(
                update={
                    "request_id": "first",
                    "features": replace(sample.features, call_id="blocked-C1"),
                }
            )
            first = asyncio.create_task(
                client.post("/v1/score", content=blocked.model_dump_json(), headers=JSON_HEADERS)
            )
            try:
                assert await asyncio.to_thread(started.wait, 2)
                if cancel:
                    first.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await first
                assert (await client.get("/readyz")).status_code == 200
                # Omit the correlation header to check recovery from the bounded body.
                result = await client.post("/v1/score", json=sample.model_dump(mode="json"))
                if limit:
                    assert result.status_code == 503
                    reply = _scoring_reply(result)
                    assert reply.refusal is Reason.OVERLOADED and reply.route is Route.HOLD
                    assert reply.request_id == sample.request_id and reply.timing.inference_ms == 0
                    assert json.loads(logs[-1])["refusal"] == "overloaded"
                else:
                    assert result.status_code == 200
            finally:
                release.set()
            if not cancel:
                assert (await first).status_code == 200
            async with asyncio.timeout(2):
                while (
                    await client.post("/v1/score", json=sample.model_dump(mode="json"))
                ).status_code != 200:
                    await asyncio.sleep(0.01)
            if limit:
                assert (
                    'risk_refusals_total{reason="overloaded"}'
                    in (await client.get("/metrics")).text
                )

    with TestClient(app):
        monkeypatch.setattr(Scorer, "predict_raw", predict)
        asyncio.run(exercise())


def test_gateway_counts_overload_toward_breaker(sample: ScoreRequest, config: RiskConfig) -> None:
    calls = 0

    def backend(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        reply = ScoreReply(
            request_id=sample.request_id,
            status="refused",
            route=Route.HOLD,
            versions=config.versions(Mode.SHADOW),
            refusal=Reason.OVERLOADED,
            catboost=NoModelDecision(status=ModelStatus.NOT_RUN),
            timing=Timing(validation_ms=0, inference_ms=0),
        )
        return httpx.Response(503, content=reply.model_dump_json())

    app = gateway_app(
        GatewayConfig(failure_limit=2),
        risk_settings=config,
        transport=httpx.MockTransport(backend),
        audit=list[str]().append,
    )
    with TestClient(app) as client:
        for _ in range(2):
            reply = _gateway_reply(client, _tool_request(sample))
            assert reply.reason is Reason.OVERLOADED and reply.route is Route.HOLD
        reply = _gateway_reply(client, _tool_request(sample))
        assert reply.reason is Reason.CIRCUIT_OPEN and reply.route is Route.HOLD and calls == 2
        metrics = client.get("/metrics").text
        assert 'gateway_routes_total{reason="overloaded",route="hold"} 2.0' in metrics
        assert 'gateway_routes_total{reason="circuit_open",route="hold"} 1.0' in metrics
        assert 'gateway_latency_seconds_count{stage="handler"} 3.0' in metrics
        assert 'gateway_latency_seconds_count{stage="sidecar"} 2.0' in metrics


def test_gateway_readiness_tracks_client_lifespan(sample: ScoreRequest, config: RiskConfig) -> None:
    calls = 0

    def unavailable(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ConnectError("sidecar unavailable", request=request)

    app = gateway_app(
        risk_settings=config, transport=httpx.MockTransport(unavailable), audit=list[str]().append
    )
    client = TestClient(app)
    assert client.get("/healthz").status_code == 200
    assert client.get("/readyz").status_code == 503
    with client:
        ready = client.get("/readyz")
        assert ready.status_code == 200 and ready.json() == {"ready": True}
        assert calls == 0
        assert _gateway_reply(client, _tool_request(sample)).reason is Reason.NETWORK_ERROR
        assert client.get("/readyz").status_code == 200 and calls == 1
    assert client.get("/readyz").status_code == 503


def test_gateway_pilot_window_counts_eligible_calls_and_evicts_oldest(
    sample: ScoreRequest,
    config: RiskConfig,
) -> None:
    fail_write = True

    def backend(request: httpx.Request) -> httpx.Response:
        scored = ScoreRequest.model_validate_json(request.content)
        if fail_write or scored.features.effect == "read":
            return httpx.Response(500)
        return httpx.Response(200, content=_low_score(scored, config).model_dump_json())

    app = gateway_app(
        risk_settings=config, transport=httpx.MockTransport(backend), audit=list[str]().append
    )
    write = _tool_request(sample)
    read = _tool_request(
        sample.model_copy(
            update={"features": replace(sample.features, tool="read_document", effect="read")}
        )
    )
    send = _tool_request(
        sample.model_copy(
            update={"features": replace(sample.features, tool="send_email", effect="send")}
        )
    )
    with TestClient(app) as client:
        assert _gateway_reply(client, write).route is Route.HOLD
        fail_write = False
        assert _gateway_reply(client, read).route is Route.HOLD
        assert _gateway_reply(client, _tool_request(sample, ())).route is Route.DENY
        assert client.post("/v1/tool-calls", json={}).status_code == 422
        metrics = client.get("/metrics").text
        assert "gateway_pilot_window_calls 1.0\n" in metrics
        assert "gateway_pilot_window_holds 1.0\n" in metrics
        for _ in range(199):
            assert _gateway_reply(client, write).route is Route.ALLOW
        metrics = client.get("/metrics").text
        assert "gateway_pilot_window_calls 200.0\n" in metrics
        assert "gateway_pilot_window_holds 1.0\n" in metrics
        assert _gateway_reply(client, send).route is Route.ALLOW
        metrics = client.get("/metrics").text
        assert "gateway_pilot_window_calls 200.0\n" in metrics
        assert "gateway_pilot_window_holds 0.0\n" in metrics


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
        assert "gateway_circuit_breaker_state 0.0\n" in client.get("/metrics").text
        assert _gateway_reply(client, request).reason is Reason.SERVICE_ERROR
        assert _gateway_reply(client, request).reason is Reason.SERVICE_ERROR
        assert _gateway_reply(client, request).reason is Reason.CIRCUIT_OPEN
        assert calls == 2
        assert "gateway_circuit_breaker_state 1.0\n" in client.get("/metrics").text
        now += 3.0
        assert "gateway_circuit_breaker_state 2.0\n" in client.get("/metrics").text
        assert _gateway_reply(client, request).route is Route.ALLOW
        assert "gateway_circuit_breaker_state 0.0\n" in client.get("/metrics").text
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
