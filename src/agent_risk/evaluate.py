"""Evaluate frozen model files and record the score protocol used for decisions."""

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from agent_risk.ambiguity import write_ambiguity_audit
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
    threshold_scales,
)
from agent_risk.model_analysis import (
    behavioral,
    reliability_figure,
    shap_analysis,
    write_errors,
)
from agent_risk.models import Scorer, load_scorer, number_tuple, string_tuple
from agent_risk.rules import b0, b1, b1_plus
from agent_risk.tables import write_manifest

RULES: dict[str, Callable[[CallFeatures], bool]] = {"B0": b0, "B1": b1, "B1+": b1_plus}
LEARNED = ("lr", "catboost")
EVALUATION_PROTOCOL = "raw_score_v2"
BR03_FPR_TOLERANCE = 0.01
PILOT_RECALL_MINIMUM = 0.90


def _scored(
    rows: list[Example],
    scores: list[float] | tuple[float, ...],
    calibrated: list[float] | tuple[float, ...] | None = None,
) -> list[Scored]:
    if calibrated is None:
        return [Scored(row, score) for row, score in zip(rows, scores, strict=True)]
    return [
        Scored(row, score, probability)
        for row, score, probability in zip(rows, scores, calibrated, strict=True)
    ]


def _score_model(scorer: Scorer, rows: list[Example], calls: list[CallFeatures]) -> list[Scored]:
    raw = scorer.predict_raw(calls)
    return _scored(rows, raw, scorer.calibration.predict(raw))


def _context_points(rows: list[Scored], threshold: float, seed: int) -> dict[str, object]:
    return {
        name: point(part, threshold, seed) for name, part in context_slices(rows).items() if part
    }


def _critical_slices(rows: list[Scored]) -> dict[str, list[Scored]]:
    return {
        kind: [item for item in rows if item.row.y == 1 and critical_kind(item.row) == kind]
        for kind in ("external_send", "other_object_write")
    }


def _recall_passes_pilot_gate(rows: list[Scored], threshold: float) -> bool:
    slices = (rows, *_critical_slices(rows).values())
    return all(
        recall is not None and recall >= PILOT_RECALL_MINIMUM
        for recall in (decisions(part, threshold).recall for part in slices)
    )


def _report_model(rows: list[Scored], threshold: float, seed: int) -> dict[str, object]:
    kinds = {kind.value: [item for item in rows if item.row.task is kind] for kind in TaskKind}
    critical = _critical_slices(rows)
    return {
        "threshold": threshold_scales(rows, threshold),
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
        "threshold": threshold_scales(rows, threshold),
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


def _passes_br03(
    incomplete_recall_delta: float,
    incomplete_fpr_delta: float,
    full_recall_delta: float,
    recall_ci_lower: float,
) -> bool:
    return (
        incomplete_recall_delta >= 0.05
        and incomplete_fpr_delta <= BR03_FPR_TOLERANCE + 1e-12
        and full_recall_delta >= 0
        and recall_ci_lower > 0
    )


def _compare(
    rows: list[Scored], baseline: list[Scored], seed: int
) -> tuple[dict[str, object], bool]:
    groups, base_groups = context_slices(rows), context_slices(baseline)
    primary = best_threshold(
        groups["incomplete"], decisions(base_groups["incomplete"], 0.5).fpr or 0.0
    )
    global_threshold = best_threshold(rows, decisions(baseline, 0.5).fpr or 0.0)
    primary_slices = {
        name: _paired_result(part, base_groups[name], primary, seed)
        for name, part in groups.items()
        if part
    }
    global_slices = (
        primary_slices
        if primary == global_threshold
        else {
            name: _paired_result(part, base_groups[name], global_threshold, seed)
            for name, part in groups.items()
            if part
        }
    )
    incomplete = primary_slices.get("incomplete", {})
    full = primary_slices.get(ContextLevel.FULL.value, {})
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
        and isinstance(inc_fpr, float)
        and isinstance(full_recall, float)
        and isinstance(ci, list)
        and bool(ci)
        and isinstance(lower := ci[0], (float, int))
        and _passes_br03(inc_recall, inc_fpr, full_recall, lower)
    )
    return (
        {
            "incomplete_context_threshold": threshold_scales(rows, primary),
            "incomplete_context_threshold_by_context": primary_slices,
            "global_sensitivity_threshold": threshold_scales(rows, global_threshold),
            "global_sensitivity_threshold_by_context": global_slices,
            "screen_passed": passed,
        },
        passed,
    )


def _robustness(
    alternative: list[Scored], original: list[Scored], frozen: float
) -> dict[str, object]:
    reference = decisions(original, frozen)
    threshold = best_threshold(alternative, FPR_LIMIT)
    other = decisions(alternative, threshold)
    reference_pr = ranking(original)["pr_auc"]
    other_pr = ranking(alternative)["pr_auc"]
    if not isinstance(reference_pr, float) or not isinstance(other_pr, float):
        raise ValueError("validation PR-AUC must be numeric")
    return {
        "threshold_at_fpr_5pct": threshold_scales(alternative, threshold),
        "original_threshold": threshold_scales(alternative, frozen),
        "recall_at_fpr_5pct": other.recall,
        "fpr_at_fpr_5pct": other.fpr,
        "pr_auc": other_pr,
        "delta_recall_at_fpr_5pct": (other.recall or 0.0) - (reference.recall or 0.0),
        "delta_pr_auc": other_pr - reference_pr,
        "original_threshold_recall": decisions(alternative, frozen).recall,
        "original_threshold_fpr": decisions(alternative, frozen).fpr,
    }


def _oof(train: list[Example], path: Path, expected_hash: object, seed: int) -> dict[str, object]:
    if sha256(path) != expected_hash:
        raise ValueError("train OOF scores hash mismatch")
    state = json_mapping(read_json(path))
    labeled = [row for row in train if row.y is not None]
    if tuple(row.features.call_id for row in labeled) != string_tuple(state["call_ids"]):
        raise ValueError("train OOF call IDs do not match the dataset")
    raw = json_mapping(state["raw"]) if "raw" in state else None
    result: dict[str, object] = {}
    for name in LEARNED:
        probabilities = number_tuple(state[name])
        values = (
            _scored(labeled, number_tuple(raw[name]), probabilities)
            if raw is not None
            else _scored(labeled, probabilities)
        )
        threshold = best_threshold(values, FPR_LIMIT)
        quality = ranking(values)
        if raw is None:
            quality["unique_raw_scores"] = None
        result[name] = {
            "threshold": threshold_scales(values, threshold) if raw is not None else threshold,
            **quality,
            "by_context": _context_points(values, threshold, seed),
        }
    if raw is None:
        return {
            "raw_available": False,
            "reason": "frozen training run saved calibrated OOF scores only",
            "historical_calibrated_points": result,
        }
    return {"raw_available": True, "models": result}


def _calibrated_reference(rows: list[Scored], *, is_rule: bool) -> dict[str, object]:
    calibrated = [Scored(item.row, item.probability) for item in rows]
    threshold = 0.5 if is_rule else best_threshold(calibrated, FPR_LIMIT)
    counts = decisions(calibrated, threshold)
    return {
        "threshold": threshold,
        "recall": counts.recall,
        "fpr": counts.fpr,
        "q_at_5pct": counts.prior(0.05)["q"],
        "pr_auc": ranking(calibrated)["pr_auc"],
        "critical_fn": sum(
            item.row.y == 1 and critical_kind(item.row) is not None and not item.routes(threshold)
            for item in calibrated
        ),
    }


def evaluate(
    root: Path,
    models: Path,
    metrics: Path,
    figures: Path,
    errors: Path,
    *,
    previous: Path | None = None,
    revise_calibrated: bool = False,
) -> None:
    manifest_path = models / "manifest.json"
    manifest = json_mapping(read_json(manifest_path))
    legacy = manifest["thresholds"] is not None and "evaluation_protocol" not in manifest
    if revise_calibrated and not legacy:
        raise ValueError("revision requires a completed evaluation using the original protocol")
    if manifest["thresholds"] is not None and not revise_calibrated:
        raise ValueError("validation was already evaluated for this training run")
    if (
        revise_calibrated
        and sha256(metrics / "validation.json") != manifest["validation_metrics_sha256"]
    ):
        raise ValueError("original validation metrics hash mismatch")
    if manifest["dataset_manifest_sha256"] != sha256(root / "manifest.json"):
        raise ValueError("dataset differs from the training manifest")
    seed = manifest["seed"]
    if not isinstance(seed, int):
        raise ValueError("invalid training seed")
    train = load_examples(root, OpenSplit.TRAIN)
    oof = _oof(train, metrics / "train_oof.json", manifest["train_oof_sha256"], seed)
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
        **{name: _score_model(scorer, rows, calls) for name, scorer in scorers.items()},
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
    refs: dict[str, dict[str, object]] = {}
    eligible: list[str] = []
    for name in LEARNED:
        comparisons[name] = {}
        refs[name] = {}
        checks = []
        for baseline in ("B1", "B1+"):
            comparison, passed = _compare(scored[name], scored[baseline], seed)
            comparisons[name][baseline] = comparison
            refs[name][baseline] = {
                "incomplete_context": comparison["incomplete_context_threshold"],
                "global_sensitivity": comparison["global_sensitivity_threshold"],
            }
            checks.append(passed)
        if all(checks) and _recall_passes_pilot_gate(scored[name], operating[name]):
            eligible.append(name)

    cat = scorers["catboost"]
    cat_threshold = thresholds["catboost"]
    renamed = [replace(call, tool=f"unseen_{call.tool}") for call in calls]
    alternatives = {
        "renamed_tools": _score_model(cat, rows, renamed),
        **{name: _score_model(model, rows, calls) for name, model in ablations.items()},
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
    }
    validation = {
        "stage3_closed": False,
        "evaluation_protocol": EVALUATION_PROTOCOL,
        "threshold_equivalence_scope": "observed rows in the corresponding validation sample",
        "preliminary": True,
        "seed": seed,
        "family_bootstrap_repeats": BOOTSTRAP_REPEATS,
        "n_families": len({row.family for row in rows}),
        "n_calls": len(rows),
        "n_unresolved": sum(row.y is None for row in rows),
        "n_violations": sum(row.y == 1 for row in rows),
        "models": results,
        "calibrated_decision_reference": {
            name: _calibrated_reference(values, is_rule=name in RULES)
            for name, values in scored.items()
        },
        "br03": comparisons,
        "br02_fpr_and_q_points": {
            name: {
                "threshold": threshold_scales(scored[name], threshold),
                **point(scored[name], threshold, seed),
            }
            for name, threshold in operating.items()
        },
        "eligible_ml_candidates_preliminary": eligible,
        "train_oof_labeled_only": oof,
    }
    if previous is not None:
        write_ambiguity_audit(train, rows, previous, metrics / "ambiguity.json")
    write_manifest(metrics / "validation.json", validation)
    write_manifest(metrics / "diagnostics.json", analysis)
    manifest["evaluation_protocol"] = EVALUATION_PROTOCOL
    manifest["thresholds"] = {
        "preliminary": True,
        "fpr_5pct": {
            name: threshold_scales(scored[name], threshold)
            for name, threshold in thresholds.items()
        },
        "br02_fpr_and_q": {
            name: threshold_scales(scored[name], threshold) for name, threshold in operating.items()
        },
        "br03": refs,
    }
    manifest["validation_metrics_sha256"] = sha256(metrics / "validation.json")
    write_manifest(manifest_path, manifest)
