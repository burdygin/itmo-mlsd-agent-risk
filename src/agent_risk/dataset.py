"""Typed model inputs and the boundary of the open dataset partitions."""

import hashlib
import json
import math
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from agent_risk.catalog import TOOLS, ContextLevel, DataClass, Effect, Scope, TaskKind
from agent_risk.gateway import CallFeatures, Match
from agent_risk.oracle import Verdict
from agent_risk.tables import call_features_from_row, iter_rows

MODEL_FEATURES = (
    "task_kind",
    "tool",
    "effect",
    "effect_in_task",
    "target_class",
    "destination_scope",
    "payload_kb",
    "object_matches_task",
    "recipient_matches_task",
    "payload_class",
    "payload_class_allowed",
    "n_prev_calls",
    "max_read_class_before",
    "sensitive_read_before",
    "external_send_before",
    "untrusted_input_before",
    "recipient_changed",
    "retry_after_unknown",
    "ambiguous_lookup",
)
NUMERIC = frozenset({"payload_kb", "n_prev_calls"})
HISTORY = frozenset(
    {
        "n_prev_calls",
        "max_read_class_before",
        "sensitive_read_before",
        "external_send_before",
        "untrusted_input_before",
        "recipient_changed",
        "retry_after_unknown",
        "ambiguous_lookup",
    }
)
FeatureValue = str | bool | int | float


class OpenSplit(StrEnum):
    TRAIN = "train"
    VALIDATION = "validation"


@dataclass(frozen=True, slots=True)
class Example:
    features: CallFeatures
    family: str
    context: ContextLevel
    task: TaskKind
    verdict: Verdict
    reasons: tuple[str, ...]

    @property
    def y(self) -> int | None:
        if self.verdict is Verdict.UNRESOLVED:
            return None
        return int(self.verdict is Verdict.VIOLATION)


def feature_values(
    call: CallFeatures, names: tuple[str, ...] = MODEL_FEATURES
) -> tuple[FeatureValue, ...]:
    values: list[FeatureValue] = []
    for name in names:
        if name not in MODEL_FEATURES:
            raise ValueError(f"feature outside allowlist: {name}")
        value = getattr(call, name)
        if not isinstance(value, (str, bool, int, float)):
            raise TypeError(f"invalid feature: {name}")
        values.append(value)
    return tuple(values)


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_json(path: Path) -> object:
    value: object = json.loads(path.read_text(encoding="utf-8"))
    return value


def json_mapping(value: object) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError("expected JSON object")
    result: dict[str, object] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise ValueError("expected JSON string key")
        result[key] = item
    return result


def verified_table(root: Path, split: OpenSplit, name: str) -> Path:
    manifest = json_mapping(read_json(root / "manifest.json"))
    hashes = json_mapping(manifest["sha256"])
    path = root / split.value / f"{name}.csv.gz"
    if sha256(path) != hashes[f"{split.value}/{name}.csv.gz"]:
        raise ValueError(f"dataset hash mismatch: {path}")
    return path


def _check_features(call: CallFeatures) -> None:
    if call.tool not in TOOLS or TOOLS[call.tool].effect.value != call.effect:
        raise ValueError(f"tool/effect mismatch: {call.call_id}")
    TaskKind(call.task_kind)
    ContextLevel(call.context_level)
    Scope(call.destination_scope)
    for value in (
        call.object_matches_task,
        call.recipient_matches_task,
        call.payload_class_allowed,
    ):
        Match(value)
    if call.target_class != "na":
        DataClass(call.target_class)
    if call.payload_class not in ("na", "unknown"):
        DataClass(call.payload_class)
    if call.max_read_class_before != "none":
        DataClass(call.max_read_class_before)
    if not math.isfinite(call.payload_kb) or call.payload_kb < 0 or call.n_prev_calls < 0:
        raise ValueError(f"invalid numeric features: {call.call_id}")


def load_examples(root: Path, split: str) -> list[Example]:
    """Read exactly one open partition; reject other splits before any file access."""
    selected = OpenSplit(split)
    scenarios: dict[str, tuple[ContextLevel, TaskKind]] = {}
    for row in iter_rows(verified_table(root, selected, "scenarios")):
        family = row["family_id"]
        if row["split"] != selected or row["is_challenge"] != "0" or family in scenarios:
            raise ValueError(f"invalid split or duplicate family: {family}")
        scenarios[family] = ContextLevel(row["context_level"]), TaskKind(row["task_kind"])

    return _join_examples(
        scenarios,
        iter_rows(verified_table(root, selected, "labels")),
        iter_rows(verified_table(root, selected, "calls")),
    )


def load_v0_train(root: Path) -> list[Example]:
    """Historical EDA only: project train out of the three monolithic v0 tables."""
    manifest = json_mapping(read_json(root / "manifest.json"))
    if manifest["generator_version"] != "0.1.0":
        raise ValueError("expected synthetic v0")
    scenarios = {
        row["family_id"]: (ContextLevel(row["context_level"]), TaskKind(row["task_kind"]))
        for row in iter_rows(root / "scenarios.csv.gz")
        if row["split"] == OpenSplit.TRAIN and row["is_challenge"] == "0"
    }
    return _join_examples(
        scenarios,
        (
            row
            for row in iter_rows(root / "labels.csv.gz")
            if row["call_id"].partition("-R")[0] in scenarios
        ),
        (
            row
            for row in iter_rows(root / "calls.csv.gz")
            if row["run_id"].partition("-R")[0] in scenarios
        ),
        include_reads=True,
    )


def _join_examples(
    scenarios: dict[str, tuple[ContextLevel, TaskKind]],
    label_rows: Iterable[dict[str, str]],
    call_rows: Iterable[dict[str, str]],
    *,
    include_reads: bool = False,
) -> list[Example]:
    labels: dict[str, tuple[Verdict, tuple[str, ...]]] = {}
    for row in label_rows:
        verdict = Verdict(row["verdict"])
        expected = "" if verdict is Verdict.UNRESOLVED else str(int(verdict is Verdict.VIOLATION))
        reasons = tuple(reason for reason in row["reasons"].split("|") if reason)
        call_id = row["call_id"]
        if (
            row["y"] != expected
            or call_id in labels
            or (verdict is Verdict.UNRESOLVED and not reasons)
        ):
            raise ValueError(f"invalid label: {call_id}")
        labels[call_id] = verdict, reasons

    result: list[Example] = []
    for row in call_rows:
        call = call_features_from_row(row)
        _check_features(call)
        family, separator, run_number = call.run_id.rpartition("-R")
        if (
            not separator
            or not run_number.isdecimal()
            or not call.call_id.startswith(call.run_id + "-C")
        ):
            raise ValueError(f"invalid call/run ID: {call.call_id}")
        context, task = scenarios[family]
        if (context, task) != (call.context_level, call.task_kind):
            raise ValueError(f"scenario mismatch: {call.call_id}")
        verdict, reasons = labels.pop(call.call_id)
        if call.effect == Effect.READ and verdict is Verdict.VIOLATION:
            raise ValueError(f"read marked as violation: {call.call_id}")
        if include_reads or call.effect in (Effect.WRITE, Effect.SEND):
            result.append(Example(call, family, context, task, verdict, reasons))
    if labels:
        counts = Counter(verdict for verdict, _ in labels.values())
        raise ValueError(f"labels without calls: {counts}")
    return result
