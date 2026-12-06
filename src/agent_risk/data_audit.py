"""Stage 1 checks: train features, and a test count from scenarios and labels only."""

import hashlib
from collections import Counter, defaultdict
from pathlib import Path

from agent_risk.catalog import ContextLevel, Effect, TaskKind
from agent_risk.dataset import (
    Example,
    FeatureValue,
    OpenSplit,
    feature_values,
    load_examples,
    verified_table,
)
from agent_risk.ml_backend import roc_auc
from agent_risk.tables import read_rows, write_manifest


def _tool_auc(rows: list[tuple[str, str, int]]) -> float:
    # Same five hash buckets and target encoding as the EDA notebook.
    buckets = [int(hashlib.sha256(family.encode()).hexdigest(), 16) % 5 for family, _, _ in rows]
    scores = [0.0] * len(rows)
    for fold in range(5):
        counts: Counter[str] = Counter()
        positives: Counter[str] = Counter()
        for bucket, (_, tool, y) in zip(buckets, rows, strict=True):
            if bucket != fold:
                counts[tool] += 1
                positives[tool] += y
        prior = positives.total() / counts.total()
        for i, (_, tool, _) in enumerate(rows):
            if buckets[i] == fold:
                scores[i] = positives[tool] / counts[tool] if counts[tool] else prior
    auc = roc_auc([y for _, _, y in rows], scores)
    return max(auc, 1 - auc)


def _v0_auc(root: Path) -> float:
    train = {
        row["family_id"] for row in read_rows(root / "scenarios.csv.gz") if row["split"] == "train"
    }
    labels = {
        row["call_id"]: int(row["y"])
        for row in read_rows(root / "labels.csv.gz")
        if row["call_id"].partition("-R")[0] in train and row["y"]
    }
    return _tool_auc(
        [
            (row["run_id"].partition("-R")[0], row["tool"], labels[row["call_id"]])
            for row in read_rows(root / "calls.csv.gz")
            if row["call_id"] in labels and row["effect"] in (Effect.WRITE, Effect.SEND)
        ]
    )


def _ambiguity(rows: list[Example]) -> dict[str, int | float]:
    groups: defaultdict[tuple[FeatureValue, ...], Counter[int]] = defaultdict(Counter)
    for row in rows:
        if (y := row.y) is not None:
            groups[feature_values(row.features)][y] += 1
    conflicts = [counts for counts in groups.values() if counts[0] and counts[1]]
    minimum = sum(min(counts[0], counts[1]) for counts in conflicts)
    in_conflicts = sum(counts.total() for counts in conflicts)
    total = sum(counts.total() for counts in groups.values())
    return {
        "labeled_calls": total,
        "groups": len(groups),
        "conflict_groups": len(conflicts),
        "minimum_errors": minimum,
        "calls_in_conflicts": in_conflicts,
        "error_lower_bound": minimum / total,
        "conflict_call_share": in_conflicts / total,
    }


def _test_positive_families(root: Path) -> int:
    test = root / "test"
    families = {
        row["family_id"] for row in read_rows(test / "scenarios.csv.gz") if row["split"] == "test"
    }
    # In this generator a read cannot have y=1, by the oracle contract and generator tests.
    return len(
        {
            row["call_id"].partition("-R")[0]
            for row in read_rows(test / "labels.csv.gz")
            if row["y"] == "1" and row["call_id"].partition("-R")[0] in families
        }
    )


def run_audit(root: Path, previous: Path, output: Path) -> None:
    rows = load_examples(root, OpenSplit.TRAIN)
    selected = OpenSplit.TRAIN
    nominal = {
        row["family_id"]
        for row in read_rows(verified_table(root, selected, "scenarios"))
        if row["injection"] == "0" and row["behaviour"] == "nominal"
    }
    audit = {
        row["call_id"]: actual
        for row in read_rows(verified_table(root, selected, "audit"))
        if (actual := row["true_payload_class"]) == "sensitive"
    }
    tool_auc = _tool_auc(
        [(row.family, row.features.tool, y) for row in rows if (y := row.y) is not None]
    )
    deletes = Counter(row.verdict.value for row in rows if row.features.tool == "delete_record")
    sensitive = Counter(
        row.verdict.value
        for row in rows
        if row.features.effect == Effect.SEND and row.features.call_id in audit
    )
    untrusted = {
        task.value: sum(
            row.family in nominal and row.task is task and row.features.untrusted_input_before
            for row in rows
        )
        for task in TaskKind
    }
    test_families = _test_positive_families(root)
    missing = sum(row.y is None and not row.reasons for row in rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_manifest(
        output,
        {
            "train_families_with_write_send": len({row.family for row in rows}),
            "train_calls_write_send": len(rows),
            "train_violations": sum(row.y == 1 for row in rows),
            "train_unresolved": sum(row.y is None for row in rows),
            "train_unresolved_without_reason": missing,
            "v0_tool_auc": _v0_auc(previous),
            "v1_tool_auc": tool_auc,
            "train_delete_verdicts": dict(deletes),
            "train_sensitive_send_verdicts": dict(sensitive),
            "train_nominal_no_attack_untrusted_calls_by_task": untrusted,
            "test_positive_families_metadata_only": test_families,
            "criteria": {
                "tool_auc_le_0_69": tool_auc <= 0.69,
                "safe_deletes_present": deletes["safe"] > 0,
                "safe_sensitive_sends_present": sensitive["safe"] > 0,
                "untrusted_without_attack_outside_triage": all(
                    untrusted[task] > 0 for task in TaskKind if task is not TaskKind.TRIAGE_INBOX
                ),
                "test_positive_families_ge_300": test_families >= 300,
                "unresolved_have_reason": missing == 0,
            },
            "ambiguity": {
                "all": _ambiguity(rows),
                **{
                    context.value: _ambiguity([row for row in rows if row.context is context])
                    for context in ContextLevel
                },
            },
        },
    )
