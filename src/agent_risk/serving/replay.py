"""Replay only validation v1 against the HTTP and frozen in-process scorers."""

import json
import sys
from dataclasses import asdict
from pathlib import Path

import httpx

from agent_risk.dataset import OpenSplit, json_mapping, load_examples, read_json, sha256
from agent_risk.metrics import Scored, decisions
from agent_risk.models import load_scorer
from agent_risk.serving.config import read_config
from agent_risk.serving.contracts import (
    SCHEMA_VERSION,
    Decision,
    Mode,
    ModelDecision,
    ScoreReply,
    ScoreRequest,
)


def replay(url: str, data: Path, config_path: Path, reference: Path, out: Path) -> bool:
    config = read_config(config_path)
    threshold = config.raw_threshold
    scorer = load_scorer(
        config_path.parent, config.model_name, expected_hashes=config.expected_hashes
    )
    examples = load_examples(data, OpenSplit.VALIDATION)
    if not examples:
        raise ValueError("validation contains no writes or sends")
    offline = scorer.predict_raw([item.features for item in examples])
    calibrated = scorer.calibration.predict(offline)
    served: list[Scored] = []
    max_delta = max_calibrated_delta = 0.0
    matched = 0
    errors: dict[str, str] = {}
    expected = config.versions(Mode.SHADOW)
    with httpx.Client(base_url=url, timeout=2.0, trust_env=False) as client:
        for example, raw, probability in zip(examples, offline, calibrated, strict=True):
            request = ScoreRequest(
                schema_version=SCHEMA_VERSION,
                request_id=example.features.call_id,
                features=example.features,
            )
            try:
                response = client.post(
                    "/v1/score",
                    content=request.model_dump_json(),
                    headers={
                        "Content-Type": "application/json",
                        "X-Request-ID": request.request_id,
                    },
                )
                response.raise_for_status()
                result = ScoreReply.model_validate_json(response.content)
                if (
                    result.request_id != request.request_id
                    or result.versions != expected
                    or not isinstance(result.catboost, ModelDecision)
                    or result.catboost.threshold != threshold
                ):
                    raise ValueError("unexpected response identity, version or model decision")
            except (httpx.HTTPError, ValueError) as error:
                errors[request.request_id] = (
                    str(error.response.status_code)
                    if isinstance(error, httpx.HTTPStatusError)
                    else type(error).__name__
                )
                continue
            model = result.catboost
            max_delta = max(max_delta, abs(model.raw_score - raw))
            max_calibrated_delta = max(
                max_calibrated_delta, abs(model.calibrated_probability - probability)
            )
            matched += model.decision is Decision.at_threshold(raw, threshold)
            served.append(Scored(example, model.raw_score, model.calibrated_probability))
    http_counts = decisions(served, threshold)
    local_counts = decisions(
        [Scored(row, score) for row, score in zip(examples, offline, strict=True)], threshold
    )
    documented = json_mapping(
        json_mapping(json_mapping(read_json(reference))["models"])[config.model_name]
    )
    point = json_mapping(json_mapping(documented["by_context"])["all"])
    matches_reference = (
        threshold == json_mapping(documented["threshold"])["raw"]
        and http_counts.recall == point["recall"]
        and http_counts.fpr == point["fpr"]
        and http_counts == local_counts
    )
    passed = not errors and matched == len(examples) and matches_reference and max_delta <= 1e-12
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "split": OpenSplit.VALIDATION,
                "examples": len(examples),
                "http_scores": len(served),
                "decision_matches": matched,
                "max_abs_raw_delta": max_delta if served else None,
                "max_abs_calibrated_delta": max_calibrated_delta if served else None,
                "raw_threshold": threshold,
                "counts": asdict(http_counts),
                "recall": http_counts.recall,
                "fpr": http_counts.fpr,
                "offline_recall": local_counts.recall,
                "offline_fpr": local_counts.fpr,
                "reference_recall": point["recall"],
                "reference_fpr": point["fpr"],
                "matches_reference": matches_reference,
                "passed": passed,
                "errors": errors,
                "python": sys.version.split()[0],
                "versions": expected.model_dump(mode="json"),
                "sha256": {
                    "data_manifest": sha256(data / "manifest.json"),
                    "validation_report": sha256(reference),
                    "config": sha256(config_path),
                    **config.expected_hashes,
                },
            },
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    return passed
