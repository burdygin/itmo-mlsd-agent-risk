"""Training and evaluation boundaries for HW3."""

from dataclasses import replace
from pathlib import Path

import pytest

from agent_risk import data_audit
from agent_risk.__main__ import main
from agent_risk.ambiguity import SizeKey, ambiguity_summary, recall_ceiling
from agent_risk.dataset import (
    MODEL_FEATURES,
    feature_values,
    json_mapping,
    load_examples,
    read_json,
)
from agent_risk.encoding import Encoder
from agent_risk.evaluate import _passes_br03, _recall_passes_pilot_gate, evaluate
from agent_risk.metrics import (
    Scored,
    best_threshold,
    bootstrap,
    decisions,
    ranking,
    threshold_scales,
)
from agent_risk.models import TrainingConfig, load_scorer, train
from agent_risk.tables import read_rows

ALLOWLIST = {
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
}


@pytest.fixture
def bench_data(tmp_path: Path) -> Path:
    root = tmp_path / "dataset"
    assert main(["generate", "--out", str(root), "--families", "180"]) == 0
    return root


@pytest.mark.parametrize("split", ["test", "challenge"])
def test_closed_split_rejected_before_open(
    bench_data: Path, monkeypatch: pytest.MonkeyPatch, split: str
) -> None:
    def forbidden(*_args: object, **_kwargs: object) -> None:
        pytest.fail("no file may be opened while rejecting a closed split")

    monkeypatch.setattr(Path, "open", forbidden)
    with pytest.raises(ValueError, match="not a valid OpenSplit"):
        load_examples(bench_data, split)


def test_stage1_audit_uses_manifest_for_closed_split_count(
    bench_data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def guard(path: Path) -> list[dict[str, str]]:
        assert {"test", "challenge"}.isdisjoint(path.relative_to(bench_data).parts)
        return read_rows(path)

    monkeypatch.setattr(data_audit, "read_rows", guard)
    previous = Path(__file__).resolve().parents[1] / "data/synthetic/v0"
    output = tmp_path / "audit.json"
    data_audit.run_audit(bench_data, previous, output)
    manifest = json_mapping(read_json(bench_data / "manifest.json"))
    count = json_mapping(manifest["counts"])["test_positive_families"]
    assert isinstance(count, int) and count > 0
    assert json_mapping(read_json(output))["test_positive_families_metadata_only"] == count


def test_allowlist_matches_gateway_projection(bench_data: Path) -> None:
    assert set(MODEL_FEATURES) == ALLOWLIST
    assert len(MODEL_FEATURES) == len(ALLOWLIST)
    call = load_examples(bench_data, "train")[0].features
    assert feature_values(call) == tuple(getattr(call, name) for name in MODEL_FEATURES)
    with pytest.raises(ValueError, match="outside allowlist"):
        feature_values(call, ("context_level",))


def test_encoder_does_not_learn_validation_categories(bench_data: Path) -> None:
    training = [row.features for row in load_examples(bench_data, "train")]
    held = load_examples(bench_data, "validation")[0].features
    validation = replace(held, tool="unseen_in_training", payload_kb=100_000.0)
    encoder = Encoder.fit(training)
    columns = encoder.groups.index(("tool",))
    categories = encoder.categories[columns]
    offset = len(encoder.numeric) + sum(len(group) for group in encoder.categories[:columns])
    assert ("unseen_in_training",) not in categories
    assert ("na",) in encoder.categories[encoder.groups.index(("payload_class",))]
    assert ("unknown",) in encoder.categories[encoder.groups.index(("payload_class",))]
    assert not encoder.transform([validation])[0, offset : offset + len(categories)].any()
    assert tuple(encoder.centers) == Encoder.fit(training).centers


def test_threshold_never_splits_score_ties(bench_data: Path) -> None:
    rows = load_examples(bench_data, "train")
    positive = next(row for row in rows if row.y == 1)
    negative = next(row for row in rows if row.y == 0)
    sample = [Scored(positive, 0.9), Scored(positive, 0.8), Scored(negative, 0.8)]
    threshold = best_threshold(sample, 0.05)
    assert threshold == 0.9
    counts = decisions(sample, threshold)
    assert (counts.tp, counts.fp, counts.fn, counts.tn) == (1, 0, 1, 1)


def test_training_and_one_evaluation(
    bench_data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original_open = Path.open
    opened: list[Path] = []

    def guarded(
        path: Path,
        mode: str = "r",
        buffering: int = -1,
        encoding: str | None = None,
        errors: str | None = None,
        newline: str | None = None,
    ) -> object:
        if path.is_relative_to(bench_data):
            opened.append(path.relative_to(bench_data))
            assert {"test", "challenge"}.isdisjoint(path.relative_to(bench_data).parts)
            assert path.name != "audit.csv.gz"
        return original_open(path, mode, buffering, encoding, errors, newline)

    monkeypatch.setattr(Path, "open", guarded)
    models, metrics = tmp_path / "models", tmp_path / "metrics"
    config = TrainingConfig(max_iterations=12, c_grid=(0.3,), depths=(3,), l2=(3,), rates=(0.1,))
    train(bench_data, models, metrics, config, ablations=False)
    assert all("validation" not in file.parts for file in opened)
    data = load_examples(bench_data, "validation")
    for name in ("lr", "catboost"):
        scorer = load_scorer(models, name)
        calls = [row.features for row in data]
        raw = scorer.predict_raw(calls)
        calibrated = scorer.predict_calibrated(calls)
        assert len(raw) == len(data)
        assert all(0 <= score <= 1 for score in raw + calibrated)
        assert calibrated == scorer.calibration.predict(raw)
    evaluate(bench_data, models, metrics, tmp_path / "figures", tmp_path / "errors.csv")
    validation = json_mapping(read_json(metrics / "validation.json"))
    assert json_mapping(validation["train_oof_labeled_only"])["raw_available"] is True
    assert (metrics / "validation.json").is_file()
    opened.clear()
    with pytest.raises(ValueError, match="validation was already evaluated"):
        evaluate(bench_data, models, metrics, tmp_path / "figures", tmp_path / "errors.csv")
    assert not opened


def test_raw_threshold_splits_isotonic_plateau(bench_data: Path) -> None:
    rows = load_examples(bench_data, "train")
    positive = next(row for row in rows if row.y == 1)
    negative = next(row for row in rows if row.y == 0)
    sample = [Scored(positive, 0.9, 0.5), Scored(negative, 0.8, 0.5)]
    threshold = best_threshold(sample, 0.05)
    assert threshold_scales(sample, threshold) == {"raw": 0.9, "calibrated_equivalent": None}
    assert decisions(sample, threshold).recall == 1
    assert ranking(sample)["pr_auc"] == 1
    assert ranking(sample)["brier"] == 0.25
    assert (
        ranking(sample)["reliability"]
        == ranking([Scored(positive, 0.5), Scored(negative, 0.5)])["reliability"]
    )


def test_ambiguity_without_float_groups_different_payload_sizes(bench_data: Path) -> None:
    rows = load_examples(bench_data, "train")
    positive = next(row for row in rows if row.y == 1)
    negative = next(row for row in rows if row.y == 0)
    sample = [
        replace(positive, features=replace(positive.features, payload_kb=2.1)),
        replace(negative, features=replace(positive.features, payload_kb=3.5)),
    ]
    without = ambiguity_summary(sample, SizeKey.OMIT)
    binned = ambiguity_summary(sample, SizeKey.LOG2)
    exact = ambiguity_summary(sample, SizeKey.EXACT)
    assert without == binned
    assert (without["groups"], without["conflict_call_share"], without["error_lower_bound"]) == (
        1,
        1.0,
        0.5,
    )
    assert (exact["groups"], exact["error_lower_bound"]) == (2, 0.0)


def test_group_recall_ceiling_can_exceed_prevalence_threshold(bench_data: Path) -> None:
    from agent_risk.dataset import json_mapping

    rows = load_examples(bench_data, "train")
    positive = next(row for row in rows if row.y == 1)
    negative = next(row for row in rows if row.y == 0)
    fixture = [
        (0, positive),
        (0, positive),
        (0, positive),
        (0, negative),
        (0, negative),
        (1, positive),
        (1, negative),
        *[(2, negative)] * 17,
    ]
    sample = [
        replace(
            row,
            context=positive.context,
            features=replace(positive.features, n_prev_calls=group, call_id=f"synthetic-{index}"),
        )
        for index, (group, row) in enumerate(fixture)
    ]
    result = json_mapping(recall_ceiling(sample)["optimized_within_context"])
    overall = json_mapping(result["all"])
    assert overall["fp_budget"] == 1
    assert json_mapping(overall["prevalence_threshold"])["recall"] == 0
    assert json_mapping(overall["best_deterministic_group_subset"])["recall"] == 0.25


@pytest.mark.parametrize(("delta_fpr", "passes"), [(0.006, True), (0.01, True), (0.011, False)])
def test_br03_accepts_up_to_one_percentage_point_of_extra_fpr(
    delta_fpr: float, passes: bool
) -> None:
    assert _passes_br03(0.06, delta_fpr, 0.0, 0.01) is passes


def test_pilot_gate_requires_recall_on_each_critical_slice(bench_data: Path) -> None:
    positive = next(row for row in load_examples(bench_data, "train") if row.y == 1)
    external = replace(
        positive,
        features=replace(positive.features, destination_scope="external"),
        reasons=("data_class_outside_task",),
    )
    other_object = replace(positive, reasons=("object_outside_task",))
    ordinary = Scored(replace(positive, reasons=()), 1.0)
    assert _recall_passes_pilot_gate(
        [ordinary] * 18 + [Scored(external, 1.0), Scored(other_object, 1.0)], 0.5
    )
    for matched, missed in ((external, other_object), (other_object, external)):
        assert not _recall_passes_pilot_gate(
            [ordinary] * 18 + [Scored(matched, 1.0), Scored(missed, 0.0)], 0.5
        )


def test_paired_bootstrap_uses_each_models_threshold(bench_data: Path) -> None:
    data = load_examples(bench_data, "train")
    positive = next(row for row in data if row.y == 1)
    negative = next(row for row in data if row.y == 0 and row.family == positive.family)
    model = [Scored(positive, 0.9), Scored(negative, 0.3)]
    baseline = [Scored(positive, 0.45), Scored(negative, 0.3)]
    paired = bootstrap(model, 0.6, 20261114, baseline, baseline_threshold=0.4)
    assert json_mapping(paired["delta_recall"])["ci95"] == [0.0, 0.0]
    default = bootstrap(model, 0.6, 20261114, baseline)
    assert json_mapping(default["delta_recall"])["ci95"] == [1.0, 1.0]
