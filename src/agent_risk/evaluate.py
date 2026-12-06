"""One preliminary validation pass over frozen model files; no closed-partition scoring."""

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from agent_risk.catalog import ContextLevel, TaskKind
from agent_risk.dataset import Example, OpenSplit, json_mapping, load_examples, read_json, sha256
from agent_risk.gateway import CallFeatures
from agent_risk.metrics import (
    BOOTSTRAP_REPEATS,
    FPR_LIMIT,
    Q_LIMIT,
    Scored,
    best_threshold,
    bootstrap,
    context_slices,
    critical_kind,
    decisions,
    point,
    ranking,
    reliability,
)
from agent_risk.model_analysis import (
    behavioral,
    inference_time,
    reliability_figure,
    shap_analysis,
    write_errors,
)
from agent_risk.models import load_scorer, number_tuple, string_tuple
from agent_risk.rules import b0, b1, b1_plus
from agent_risk.tables import write_manifest

RULES: dict[str, Callable[[CallFeatures], bool]] = {"B0": b0, "B1": b1, "B1+": b1_plus}
LEARNED = ("lr", "catboost")


def _scored(rows: list[Example], scores: list[float] | tuple[float, ...]) -> list[Scored]:
    return [Scored(row, score) for row, score in zip(rows, scores, strict=True)]


def _context_points(rows: list[Scored], threshold: float, seed: int) -> dict[str, object]:
    return {
        name: point(part, threshold, seed) for name, part in context_slices(rows).items() if part
    }


def _report_model(rows: list[Scored], threshold: float, seed: int) -> dict[str, object]:
    kinds = {kind.value: [item for item in rows if item.row.task is kind] for kind in TaskKind}
    critical = {
        kind: [item for item in rows if item.row.y == 1 and critical_kind(item.row) == kind]
        for kind in ("external_send", "other_object_write")
    }
    return {
        "threshold": threshold,
        **ranking(rows),
        "by_context": _context_points(rows, threshold, seed),
        "by_task": {kind: point(part, threshold, seed) for kind, part in kinds.items()},
        "critical": {kind: point(part, threshold, seed) for kind, part in critical.items()},
        "critical_fn": sum(
            not item.routes(threshold) for part in critical.values() for item in part
        ),
    }


def _paired_result(
    rows: list[Scored], baseline: list[Scored], threshold: float, seed: int
) -> dict[str, object]:
    model = decisions(rows, threshold)
    rule = decisions(baseline, 0.5)
    recall = (
        model.recall - rule.recall if model.recall is not None and rule.recall is not None else None
    )
    fpr = model.fpr - rule.fpr if model.fpr is not None and rule.fpr is not None else None
    return {
        "threshold": threshold,
        "n_families": len({item.row.family for item in rows}),
        "n_calls": len(rows),
        "model_recall": model.recall,
        "rule_recall": rule.recall,
        "model_fpr": model.fpr,
        "rule_fpr": rule.fpr,
        "delta_recall": recall,
        "delta_fpr": fpr,
        "paired_bootstrap": bootstrap(rows, threshold, seed, baseline),
    }


def _compare(
    rows: list[Scored], baseline: list[Scored], seed: int
) -> tuple[float, dict[str, object], bool]:
    groups, base_groups = context_slices(rows), context_slices(baseline)
    threshold = best_threshold(rows, decisions(baseline, 0.5).fpr or 0.0)
    global_threshold_slices = {
        name: _paired_result(part, base_groups[name], threshold, seed)
        for name, part in groups.items()
        if part
    }
    matched_threshold_slices: dict[str, dict[str, object]] = {}
    for name, part in groups.items():
        if part:
            base_part = base_groups[name]
            local = (
                threshold
                if name == "all"
                else best_threshold(part, decisions(base_part, 0.5).fpr or 0.0)
            )
            matched_threshold_slices[name] = (
                global_threshold_slices[name]
                if local == threshold
                else _paired_result(part, base_part, local, seed)
            )
    incomplete = global_threshold_slices.get("incomplete", {})
    full = global_threshold_slices.get(ContextLevel.FULL.value, {})
    paired = incomplete.get("paired_bootstrap")
    ci = json_mapping(json_mapping(paired)["delta_recall"])["ci95"] if paired else None
    deltas = (
        incomplete.get("delta_recall"),
        incomplete.get("delta_fpr"),
        full.get("delta_recall"),
    )
    inc_recall, inc_fpr, full_recall = deltas
    passed = (
        isinstance(inc_recall, float)
        and inc_recall >= 0.05
        and isinstance(inc_fpr, float)
        and inc_fpr <= 1e-12
        and isinstance(full_recall, float)
        and full_recall >= 0
        and isinstance(ci, list)
        and bool(ci)
        and ci[0] > 0
    )
    return (
        threshold,
        {
            "global_threshold": threshold,
            "global_threshold_by_context": global_threshold_slices,
            "context_matched_diagnostics": matched_threshold_slices,
            "screen_passed": passed,
        },
        passed,
    )


def _robustness(
    alternative: list[Scored], original: list[Scored], frozen: float
) -> dict[str, object]:
    reference = decisions(original, best_threshold(original, FPR_LIMIT))
    other = decisions(alternative, best_threshold(alternative, FPR_LIMIT))
    reference_pr = ranking(original)["pr_auc"]
    other_pr = ranking(alternative)["pr_auc"]
    if not isinstance(reference_pr, float) or not isinstance(other_pr, float):
        raise ValueError("validation PR-AUC must be numeric")
    return {
        "recall_at_fpr_5pct": other.recall,
        "fpr_at_fpr_5pct": other.fpr,
        "pr_auc": other_pr,
        "delta_recall_at_fpr_5pct": (other.recall or 0.0) - (reference.recall or 0.0),
        "delta_pr_auc": other_pr - reference_pr,
        "original_threshold_recall": decisions(alternative, frozen).recall,
        "original_threshold_fpr": decisions(alternative, frozen).fpr,
    }


def _oof(root: Path, path: Path, expected_hash: object, seed: int) -> dict[str, object]:
    if sha256(path) != expected_hash:
        raise ValueError("train OOF scores hash mismatch")
    state = json_mapping(read_json(path))
    train = [row for row in load_examples(root, OpenSplit.TRAIN) if row.y is not None]
    if tuple(row.features.call_id for row in train) != string_tuple(state["call_ids"]):
        raise ValueError("train OOF call IDs do not match the dataset")
    result: dict[str, object] = {}
    for name in LEARNED:
        rows = _scored(train, number_tuple(state[name]))
        threshold = best_threshold(rows, FPR_LIMIT)
        result[name] = {
            "threshold": threshold,
            **ranking(rows),
            "by_context": _context_points(rows, threshold, seed),
        }
    return result


def evaluate(root: Path, models: Path, metrics: Path, figures: Path, errors: Path) -> None:
    manifest_path = models / "manifest.json"
    manifest = json_mapping(read_json(manifest_path))
    if manifest["thresholds"] is not None:
        raise ValueError("validation was already evaluated for this training run")
    if manifest["dataset_manifest_sha256"] != sha256(root / "manifest.json"):
        raise ValueError("dataset differs from the training manifest")
    seed = manifest["seed"]
    if not isinstance(seed, int):
        raise ValueError("invalid training seed")
    oof = _oof(root, metrics / "train_oof.json", manifest["train_oof_sha256"], seed)
    scorers = {name: load_scorer(models, name) for name in LEARNED}
    hashes = json_mapping(manifest["model_file_sha256"])
    ablations = {
        name: load_scorer(models, name)
        for name in ("cat_no_tool", "cat_no_history")
        if f"{name}.cbm" in hashes
    }

    rows = load_examples(root, OpenSplit.VALIDATION)
    calls = [row.features for row in rows]
    scored = {
        **{
            name: _scored(rows, [float(rule(call)) for call in calls])
            for name, rule in RULES.items()
        },
        **{name: _scored(rows, scorer.predict(calls)) for name, scorer in scorers.items()},
    }
    thresholds = {
        name: 0.5 if name in RULES else best_threshold(values, FPR_LIMIT)
        for name, values in scored.items()
    }
    operating = {name: best_threshold(scored[name], FPR_LIMIT, Q_LIMIT) for name in LEARNED}
    results = {
        name: _report_model(values, thresholds[name], seed) for name, values in scored.items()
    }
    comparisons: dict[str, dict[str, object]] = {}
    refs: dict[str, dict[str, float]] = {}
    eligible: list[str] = []
    for name in LEARNED:
        comparisons[name] = {}
        refs[name] = {}
        checks = []
        work = decisions(scored[name], operating[name])
        for baseline in ("B1", "B1+"):
            reference, comparison, passed = _compare(scored[name], scored[baseline], seed)
            comparisons[name][baseline] = comparison
            refs[name][baseline] = reference
            checks.append(passed)
        if (work.recall or 0.0) >= 0.90 and all(checks):
            eligible.append(name)

    cat = scorers["catboost"]
    cat_threshold = thresholds["catboost"]
    renamed = [replace(call, tool=f"unseen_{call.tool}") for call in calls]
    alternatives = {
        "renamed_tools": _scored(rows, cat.predict(renamed)),
        **{name: _scored(rows, model.predict(calls)) for name, model in ablations.items()},
    }
    figures.mkdir(parents=True, exist_ok=True)
    errors.parent.mkdir(parents=True, exist_ok=True)
    reliability_figure(
        {name: reliability(values) for name, values in scored.items()},
        figures / "m_reliability.png",
    )
    analysis = {
        "error_export": write_errors(scored["catboost"], cat_threshold, errors),
        "shap": shap_analysis(cat, scored["catboost"], cat_threshold, figures / "m_shap.png"),
        "robustness": {
            name: _robustness(values, scored["catboost"], cat_threshold)
            for name, values in alternatives.items()
        },
        "behavioral": behavioral(cat, scored["catboost"], cat_threshold),
        "inference_ms": {name: inference_time(scorer, calls) for name, scorer in scorers.items()},
    }
    validation = {
        "stage3_closed": False,
        "preliminary": True,
        "seed": seed,
        "family_bootstrap_repeats": BOOTSTRAP_REPEATS,
        "n_families": len({row.family for row in rows}),
        "n_calls": len(rows),
        "n_unresolved": sum(row.y is None for row in rows),
        "n_violations": sum(row.y == 1 for row in rows),
        "models": results,
        "br03": comparisons,
        "br02_fpr_and_q_points": {
            name: {"threshold": threshold, **point(scored[name], threshold, seed)}
            for name, threshold in operating.items()
        },
        "eligible_ml_candidates_preliminary": eligible,
        "train_oof_labeled_only": oof,
    }
    write_manifest(metrics / "validation.json", validation)
    write_manifest(metrics / "diagnostics.json", analysis)
    manifest["thresholds"] = {
        "preliminary": True,
        "fpr_5pct": thresholds,
        "br02_fpr_and_q": operating,
        "br03_global": refs,
    }
    manifest["validation_metrics_sha256"] = sha256(metrics / "validation.json")
    write_manifest(manifest_path, manifest)
