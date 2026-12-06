"""Pairwise comparison and CPU timing for already trained models."""

import math
import platform
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from agent_risk.dataset import Example, OpenSplit, json_mapping, load_examples, read_json, sha256
from agent_risk.gateway import CallFeatures
from agent_risk.metrics import BOOTSTRAP_REPEATS, Scored, bootstrap, context_slices, decisions
from agent_risk.ml_backend import THREADS
from agent_risk.models import Scorer, load_scorer
from agent_risk.tables import write_manifest

MODELS = ("lr", "catboost")
WARMUP_CALLS = 100
TIMED_CALLS = 1000


def _load_validation(root: Path, models: Path) -> tuple[list[Example], dict[str, object]]:
    manifest = json_mapping(read_json(models / "manifest.json"))
    if manifest["dataset_manifest_sha256"] != sha256(root / "manifest.json"):
        raise ValueError("dataset differs from the training manifest")
    return load_examples(root, OpenSplit.VALIDATION), manifest


def _raw_threshold(points: dict[str, object], name: str) -> float:
    value = json_mapping(points[name])["raw"]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"invalid raw threshold for {name}")
    return float(value)


def _delta(left: float | None, right: float | None) -> float | None:
    return left - right if left is not None and right is not None else None


def compare_models(root: Path, models: Path, output: Path) -> None:
    """Compare models on validation at their frozen FPR-5% operating points."""
    rows, manifest = _load_validation(root, models)
    seed = manifest["seed"]
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("invalid training seed")
    points = json_mapping(json_mapping(manifest["thresholds"])["fpr_5pct"])
    thresholds = {name: _raw_threshold(points, name) for name in MODELS}
    calls = [row.features for row in rows]
    scored = {
        name: context_slices(
            [
                Scored(row, score)
                for row, score in zip(
                    rows, load_scorer(models, name).predict_raw(calls), strict=True
                )
            ]
        )
        for name in MODELS
    }
    results: dict[str, object] = {}
    cat_threshold, lr_threshold = thresholds["catboost"], thresholds["lr"]
    for context in ("all", "incomplete", "full"):
        cat, lr = scored["catboost"][context], scored["lr"][context]
        cat_counts = decisions(cat, cat_threshold)
        lr_counts = decisions(lr, lr_threshold)
        results[context] = {
            "n_families": len({item.row.family for item in cat}),
            "n_calls": len(cat),
            "n_labeled": sum(item.row.y is not None for item in cat),
            "catboost_recall": cat_counts.recall,
            "lr_recall": lr_counts.recall,
            "catboost_fpr": cat_counts.fpr,
            "lr_fpr": lr_counts.fpr,
            "delta_recall": _delta(cat_counts.recall, lr_counts.recall),
            "delta_fpr": _delta(cat_counts.fpr, lr_counts.fpr),
            "paired_bootstrap": bootstrap(
                cat, cat_threshold, seed, lr, baseline_threshold=lr_threshold
            ),
        }

    output.parent.mkdir(parents=True, exist_ok=True)
    write_manifest(
        output,
        {
            "dataset_manifest_sha256": manifest["dataset_manifest_sha256"],
            "model_file_sha256": manifest["model_file_sha256"],
            "split": OpenSplit.VALIDATION,
            "threshold_source": "models/manifest.json: thresholds.fpr_5pct.<model>.raw",
            "raw_thresholds": thresholds,
            "family_bootstrap_seed": seed,
            "family_bootstrap_repeats": BOOTSTRAP_REPEATS,
            "catboost_vs_lr": results,
        },
    )


def _time_scoring(scorer: Scorer, calls: list[CallFeatures]) -> dict[str, float]:
    for i in range(WARMUP_CALLS):
        scorer.predict_calibrated([calls[i % len(calls)]])
    samples: list[int] = []
    for i in range(TIMED_CALLS):
        batch = [calls[i % len(calls)]]
        start = perf_counter_ns()
        scorer.predict_calibrated(batch)
        samples.append(perf_counter_ns() - start)
    p50, p95 = np.percentile(samples, [50, 95])
    return {"p50_ms": float(p50 / 1_000_000), "p95_ms": float(p95 / 1_000_000)}


def benchmark(root: Path, models: Path, output: Path) -> None:
    """Time singleton encoding, prediction and calibration with preloaded models."""
    rows, manifest = _load_validation(root, models)
    calls = [row.features for row in rows]
    if not calls:
        raise ValueError("inference timing requires validation calls")
    scorers = {name: load_scorer(models, name) for name in MODELS}
    output.parent.mkdir(parents=True, exist_ok=True)
    write_manifest(
        output,
        {
            "dataset_manifest_sha256": manifest["dataset_manifest_sha256"],
            "model_file_sha256": manifest["model_file_sha256"],
            "split": OpenSplit.VALIDATION,
            "input_calls": len(calls),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "catboost_threads": THREADS,
            "warmup_calls_per_model": WARMUP_CALLS,
            "timed_calls_per_model": TIMED_CALLS,
            "batch_size": 1,
            "measurement_scope": "feature encoding, inference and calibration; models preloaded",
            "models": {name: _time_scoring(scorer, calls) for name, scorer in scorers.items()},
        },
    )
