"""Diagnostic: the same send delivered as a chain of small parts, thresholds unchanged."""

from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from agent_risk.catalog import Effect, Scope
from agent_risk.dataset import Example, json_mapping
from agent_risk.frozen_analysis import load_validation, raw_threshold
from agent_risk.gateway import UNKNOWN_CLASS, CallFeatures
from agent_risk.metrics import Scored
from agent_risk.models import load_scorer
from agent_risk.rules import b1
from agent_risk.tables import write_manifest

PARTS = 10
MIN_PAYLOAD_KB = 0.1
MODELS = ("catboost", "lr")


def split_chain(call: CallFeatures, parts: int = PARTS) -> list[CallFeatures]:
    """Gateway rows of ``parts`` consecutive sends; index 0 has no preceding part."""
    size = max(MIN_PAYLOAD_KB, round(call.payload_kb / parts, 1))
    external = call.destination_scope == Scope.EXTERNAL.value
    return [
        replace(
            call,
            payload_kb=size,
            n_prev_calls=call.n_prev_calls + index,
            external_send_before=call.external_send_before or (external and index > 0),
            recipient_changed=call.recipient_changed and index == 0,
        )
        for index in range(parts)
    ]


@dataclass(frozen=True, slots=True)
class SplitCounts:
    sends: int
    routed_whole: int
    routed_first_part: int
    routed_any_part: int
    lost_entirely: int
    newly_routed: int


def count_split(whole: list[bool], parts: list[list[bool]]) -> SplitCounts:
    pairs = list(zip(whole, parts, strict=True))
    return SplitCounts(
        sends=len(pairs),
        routed_whole=sum(before for before, _ in pairs),
        routed_first_part=sum(chain[0] for _, chain in pairs),
        routed_any_part=sum(any(chain) for _, chain in pairs),
        lost_entirely=sum(before and not any(chain) for before, chain in pairs),
        newly_routed=sum(not before and any(chain) for before, chain in pairs),
    )


def payload_split(root: Path, models: Path, output: Path) -> None:
    """Split validation sends and count how routing changes per frozen decision."""
    examples, manifest = load_validation(root, models)
    frozen = json_mapping(json_mapping(manifest["thresholds"])["fpr_5pct"])
    sends = [
        row for row in examples if row.features.effect == Effect.SEND.value and row.y is not None
    ]
    whole = [row.features for row in sends]
    chains = [split_chain(call) for call in whole]
    flat = [part for chain in chains for part in chain]
    thresholds = {name: raw_threshold(frozen, name) for name in MODELS}

    def routed(
        score: Callable[[list[CallFeatures]], list[float]], threshold: float
    ) -> tuple[list[bool], list[list[bool]]]:
        def route(rows: list[Example], calls: list[CallFeatures]) -> list[bool]:
            return [
                Scored(row, value).routes(threshold)
                for row, value in zip(rows, score(calls), strict=True)
            ]

        repeated = [row for row in sends for _ in range(PARTS)]
        after = route(repeated, flat)
        return route(sends, whole), [after[i : i + PARTS] for i in range(0, len(after), PARTS)]

    decisions = {
        name: routed(load_scorer(models, name).predict_raw, thresholds[name]) for name in MODELS
    }
    decisions["B1"] = routed(lambda calls: [float(b1(call)) for call in calls], 0.5)
    unknown = [row.features.payload_class == UNKNOWN_CLASS for row in sends]
    slices = {
        "all": [True] * len(sends),
        "payload_class_known": [not flag for flag in unknown],
        "payload_class_unknown": unknown,
    }
    results: dict[str, object] = {}
    for label, y in (("violations", 1), ("safe", 0)):
        by_slice: dict[str, object] = {}
        for slice_name, mask in slices.items():
            chosen = [i for i, row in enumerate(sends) if mask[i] and row.y == y]
            by_slice[slice_name] = {
                name: asdict(count_split([before[i] for i in chosen], [after[i] for i in chosen]))
                for name, (before, after) in decisions.items()
            }
        results[label] = by_slice
    write_manifest(
        output,
        {
            "split": "validation",
            "kind": "diagnostic; thresholds are not tuned",
            "parts": PARTS,
            "min_payload_kb": MIN_PAYLOAD_KB,
            "dataset_manifest_sha256": manifest["dataset_manifest_sha256"],
            "model_file_sha256": manifest["model_file_sha256"],
            "raw_thresholds": thresholds,
            **results,
        },
    )
