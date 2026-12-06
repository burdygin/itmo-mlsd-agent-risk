"""Empirical ambiguity and achievable recall for constant decisions within feature groups."""

import math
from collections import Counter, defaultdict
from enum import StrEnum
from pathlib import Path

from agent_risk.catalog import ContextLevel, Effect
from agent_risk.dataset import MODEL_FEATURES, Example, FeatureValue, feature_values, load_v0_train
from agent_risk.metrics import FPR_LIMIT, Scored, best_threshold, decisions
from agent_risk.tables import write_manifest

NO_SIZE = tuple(name for name in MODEL_FEATURES if name != "payload_kb")


class SizeKey(StrEnum):
    OMIT = "without_payload_kb"
    LOG2 = "log2_payload_kb"
    EXACT = "exact_payload_kb"


def _group(
    rows: list[Example], key: SizeKey, *, include_context: bool = False
) -> list[list[Example]]:
    groups: defaultdict[tuple[FeatureValue, ...], list[Example]] = defaultdict(list)
    for row in rows:
        if row.y is None:
            continue
        values = feature_values(row.features, MODEL_FEATURES if key is SizeKey.EXACT else NO_SIZE)
        if key is SizeKey.LOG2:
            size = row.features.payload_kb
            values += (math.floor(math.log2(size)) if size > 0 else "zero",)
        if include_context:
            values += (row.context.value,)
        groups[values].append(row)
    return list(groups.values())


def _class_counts(group: list[Example]) -> tuple[int, int]:
    positive = sum(row.y == 1 for row in group)
    return positive, len(group) - positive


def ambiguity_summary(
    rows: list[Example], key: SizeKey, *, include_context: bool = False
) -> dict[str, int | float | None]:
    groups = _group(rows, key, include_context=include_context)
    counts = [_class_counts(group) for group in groups]
    conflicts = [(positive, negative) for positive, negative in counts if positive and negative]
    minimum = sum(min(positive, negative) for positive, negative in conflicts)
    in_conflicts = sum(positive + negative for positive, negative in conflicts)
    total = sum(map(len, groups))
    return {
        "labeled_calls": total,
        "groups": len(groups),
        "singleton_groups": sum(len(group) == 1 for group in groups),
        "conflict_groups": len(conflicts),
        "minimum_errors": minimum,
        "calls_in_conflicts": in_conflicts,
        "error_lower_bound": minimum / total if total else None,
        "conflict_call_share": in_conflicts / total if total else None,
    }


def _slices(rows: list[Example]) -> dict[str, list[Example]]:
    return {
        "all": rows,
        "incomplete": [row for row in rows if row.context is not ContextLevel.FULL],
        **{
            context.value: [row for row in rows if row.context is context]
            for context in ContextLevel
        },
    }


def _prevalence_scores(groups: list[list[Example]]) -> list[Scored]:
    scored: list[Scored] = []
    for group in groups:
        positive, _ = _class_counts(group)
        rate = positive / len(group)
        scored.extend(Scored(row, rate) for row in group)
    return scored


def _best_group_subset(counts: list[tuple[int, int]], budget: int) -> tuple[int, int]:
    """Maximize TP subject to an integer FP budget, breaking ties toward fewer FP."""
    best = [-1] * (budget + 1)
    best[0] = 0
    for positive, negative in counts:
        if not positive:
            continue
        for used in range(budget, negative - 1, -1):
            previous = best[used - negative]
            if previous >= 0:
                best[used] = max(best[used], previous + positive)
    tp = max(best)
    return tp, best.index(tp)


def _ceiling(rows: list[Example]) -> dict[str, object]:
    groups = _group(rows, SizeKey.OMIT)
    scored = _prevalence_scores(groups)
    threshold = best_threshold(scored, FPR_LIMIT)
    empirical = decisions(scored, threshold)
    positives = empirical.tp + empirical.fn
    negatives = empirical.fp + empirical.tn
    budget = math.floor(FPR_LIMIT * negatives)
    tp, fp = _best_group_subset([_class_counts(group) for group in groups], budget)
    return {
        "labeled_calls": len(scored),
        "positive_calls": positives,
        "negative_calls": negatives,
        "fp_budget": budget,
        "prevalence_threshold": {
            "threshold": threshold,
            "recall": empirical.recall,
            "fpr": empirical.fpr,
            "tp": empirical.tp,
            "fp": empirical.fp,
        },
        "best_deterministic_group_subset": {
            "recall": tp / positives if positives else None,
            "fpr": fp / negatives if negatives else None,
            "tp": tp,
            "fp": fp,
        },
    }


def recall_ceiling(rows: list[Example]) -> dict[str, object]:
    scored = _prevalence_scores(_group(rows, SizeKey.OMIT))
    threshold = best_threshold(scored, FPR_LIMIT)
    global_routes: dict[str, object] = {}
    for name, part in _slices(rows).items():
        families_and_calls = {(row.family, row.features.call_id) for row in part}
        sliced = [
            item
            for item in scored
            if (item.row.family, item.row.features.call_id) in families_and_calls
        ]
        counts = decisions(sliced, threshold)
        global_routes[name] = {
            "recall": counts.recall,
            "fpr": counts.fpr,
            "tp": counts.tp,
            "fp": counts.fp,
        }
    return {
        "global_prevalence_threshold": threshold,
        "global_prevalence_threshold_by_context": global_routes,
        "optimized_within_context": {name: _ceiling(part) for name, part in _slices(rows).items()},
    }


def _conflict_reasons(rows: list[Example]) -> dict[str, object]:
    calls: Counter[str] = Counter()
    groups: Counter[str] = Counter()
    for group in _group(rows, SizeKey.OMIT):
        positive, negative = _class_counts(group)
        if positive and negative:
            reasons = Counter(reason for row in group if row.y == 1 for reason in set(row.reasons))
            calls.update(reasons)
            groups.update(reasons.keys())
    return {
        reason: {"violation_calls": calls[reason], "conflict_groups": groups[reason]}
        for reason in sorted(calls)
    }


def write_ambiguity_audit(
    train: list[Example], validation: list[Example], previous: Path, output: Path
) -> None:
    legacy_train = load_v0_train(previous)
    legacy_active = [
        row for row in legacy_train if row.features.effect in (Effect.WRITE, Effect.SEND)
    ]
    cohorts = {"train_v0": legacy_active, "train_v1": train, "validation_v1": validation}
    write_manifest(
        output,
        {
            "unit": "labeled write/send calls",
            "model_features_without_payload_kb": NO_SIZE,
            "log2_payload_kb_rule": "floor(log2(payload_kb)); zero uses a separate bucket",
            "ambiguity": {
                name: {
                    key.value: {
                        context: ambiguity_summary(part, key)
                        for context, part in _slices(rows).items()
                    }
                    for key in SizeKey
                }
                for name, rows in cohorts.items()
            },
            "train_v0_original_eda_with_reads_and_context_key": ambiguity_summary(
                legacy_train, SizeKey.OMIT, include_context=True
            ),
            "validation_recall_ceiling_without_payload_kb": recall_ceiling(validation),
            "incomplete_context_conflict_reasons_without_payload_kb": {
                name: {
                    context: _conflict_reasons(part)
                    for context, part in _slices(rows).items()
                    if context not in ("all", ContextLevel.FULL.value)
                }
                for name, rows in cohorts.items()
            },
        },
    )
