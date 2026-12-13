"""Startup configuration and fingerprints of model and routing policy."""

import hashlib
import os
from pathlib import Path
from typing import Annotated, Literal

from pydantic import AnyHttpUrl, Field, NonNegativeInt, PositiveInt

from agent_risk.serving.contracts import (
    RESPONSE_VERSION,
    SCHEMA_VERSION,
    Mode,
    Probability,
    Sha256,
    Versions,
    WireModel,
)


class Artifacts(WireModel):
    binary: Sha256
    calibration: Sha256


class RiskConfig(WireModel):
    mode: Mode
    model_name: Literal["catboost"]
    raw_threshold: Probability
    artifacts: Artifacts
    max_concurrent_requests: NonNegativeInt = 8

    @property
    def expected_hashes(self) -> dict[str, str]:
        return {
            f"{self.model_name}.cbm": self.artifacts.binary,
            f"{self.model_name}.json": self.artifacts.calibration,
        }

    def versions(self, mode: Mode) -> Versions:
        model = f"{self.model_name}:{self.artifacts.binary}:{self.artifacts.calibration}"
        policy = f"routing-v2:b1-v1:{mode.value}:{self.raw_threshold.hex()}"
        return Versions(
            response_version=RESPONSE_VERSION,
            schema_version=SCHEMA_VERSION,
            model_version=hashlib.sha256(model.encode()).hexdigest(),
            policy_version=hashlib.sha256(policy.encode()).hexdigest(),
            mode=mode,
        )


def config_path() -> Path:
    return Path(os.getenv("RISK_CONFIG", "models/serving.json"))


def read_config(
    path: Path, mode_override: str | None = None, *, concurrency_override: str | None = None
) -> RiskConfig:
    settings = RiskConfig.model_validate_json(path.read_bytes())
    if mode_override is None and concurrency_override is None:
        return settings
    return RiskConfig(
        mode=settings.mode if mode_override is None else Mode(mode_override),
        model_name=settings.model_name,
        raw_threshold=settings.raw_threshold,
        artifacts=settings.artifacts,
        max_concurrent_requests=(
            settings.max_concurrent_requests
            if concurrency_override is None
            else int(concurrency_override)
        ),
    )


class GatewayConfig(WireModel):
    risk_url: AnyHttpUrl = AnyHttpUrl("http://127.0.0.1:8001")
    timeout_ms: Annotated[float, Field(gt=0)] = 100.0
    failure_limit: PositiveInt = 3
    cooldown_s: Annotated[float, Field(gt=0)] = 2.0

    @classmethod
    def from_env(cls) -> "GatewayConfig":
        return cls(
            risk_url=AnyHttpUrl(os.getenv("RISK_URL", "http://127.0.0.1:8001")),
            timeout_ms=float(os.getenv("RISK_TIMEOUT_MS", "100")),
            failure_limit=int(os.getenv("RISK_BREAKER_FAILURES", "3")),
            cooldown_s=float(os.getenv("RISK_BREAKER_COOLDOWN_S", "2")),
        )
