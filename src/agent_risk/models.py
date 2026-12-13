"""Fold-local fitting, OOF calibration and portable model artifacts."""

import hashlib
import json
import math
import platform
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from statistics import median
from typing import TypeVar

import numpy as np

from agent_risk.dataset import (
    HISTORY,
    MODEL_FEATURES,
    NUMERIC,
    Example,
    OpenSplit,
    feature_values,
    json_mapping,
    load_examples,
    read_json,
    sha256,
)
from agent_risk.encoding import INTERACTIONS, Encoder, LinearModel, sigmoid
from agent_risk.gateway import CallFeatures
from agent_risk.ml_backend import (
    THREADS,
    CatModel,
    FloatArray,
    Fold,
    Sample,
    cat_scores,
    cat_shap,
    fit_cat,
    fit_isotonic,
    fit_linear,
    folds,
    load_cat,
    probability_loss,
    save_cat,
)
from agent_risk.tables import write_manifest

SEED = 20261114
CAT_VARIANTS = ("catboost", "cat_no_tool", "cat_no_history")
T = TypeVar("T")


def _take(values: Sequence[T], indices: list[int]) -> list[T]:
    return [values[i] for i in indices]


def brier(y: list[int], scores: list[float]) -> float:
    return sum((actual - score) ** 2 for actual, score in zip(y, scores, strict=True)) / len(y)


def _logit(score: float) -> float:
    score = max(1e-12, min(1 - 1e-12, score))
    return math.log(score / (1 - score))


@dataclass(frozen=True, slots=True)
class Calibration:
    method: str
    x: tuple[float, ...]
    y: tuple[float, ...]

    @classmethod
    def fit(cls, method: str, scores: list[float], y: list[int]) -> "Calibration":
        if method == "isotonic":
            x, thresholds = fit_isotonic(scores, y)
            return cls(method, x, thresholds)
        if method == "platt":
            coefficients, intercept = fit_linear(
                np.asarray([[_logit(score)] for score in scores]), y, 1e6
            )
            return cls(method, coefficients, (intercept,))
        raise ValueError(method)

    def predict(self, scores: list[float]) -> list[float]:
        if self.method == "isotonic":
            return list(map(float, np.interp(scores, self.x, self.y)))
        return [sigmoid(self.x[0] * _logit(score) + self.y[0]) for score in scores]


@dataclass(frozen=True, slots=True)
class BoostModel:
    model: CatModel
    features: tuple[str, ...]

    @property
    def categories(self) -> list[int]:
        return _category_indices(self.features)

    def predict(self, calls: list[CallFeatures]) -> list[float]:
        return cat_scores(self.model, _cat_rows(calls, self.features), self.categories)

    def shap(self, calls: list[CallFeatures]) -> FloatArray:
        return cat_shap(self.model, _cat_rows(calls, self.features), self.categories)


@dataclass(frozen=True, slots=True)
class Scorer:
    predictor: LinearModel | BoostModel
    calibration: Calibration

    def predict_raw(self, calls: list[CallFeatures]) -> list[float]:
        """Return the scores to compare with the manifest's raw thresholds."""
        return self.predictor.predict(calls)

    def predict_calibrated(self, calls: list[CallFeatures]) -> list[float]:
        """Return calibrated probabilities for probability reporting."""
        return self.calibration.predict(self.predict_raw(calls))


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    seed: int = SEED
    k: int = 5
    max_iterations: int = 350
    c_grid: tuple[float, ...] = (0.03, 0.3, 3.0, 30.0)
    depths: tuple[int, ...] = (4, 6)
    l2: tuple[int, ...] = (3, 12)
    rates: tuple[float, ...] = (0.05, 0.12)


@dataclass(frozen=True, slots=True)
class FitData:
    calls: list[CallFeatures]
    y: list[int]
    strata: list[str]
    groups: list[str]


def labeled(rows: list[Example]) -> FitData:
    calls, labels, strata, groups = [], [], [], []
    for row in rows:
        if (y := row.y) is not None:
            calls.append(row.features)
            labels.append(y)
            strata.append(f"{y}:{row.context}")
            groups.append(row.family)
    return FitData(calls, labels, strata, groups)


def _category_indices(names: tuple[str, ...]) -> list[int]:
    return [i for i, name in enumerate(names) if name not in NUMERIC]


def _cat_rows(calls: list[CallFeatures], names: tuple[str, ...]) -> list[Sample]:
    return [
        [
            float(value) if name in NUMERIC else str(value)
            for name, value in zip(names, feature_values(call, names), strict=True)
        ]
        for call in calls
    ]


def _calibrated(
    raw: list[float], labels: list[int], partitions: list[Fold]
) -> tuple[Calibration, list[float], dict[str, object]]:
    predictions: dict[str, list[float]] = {}
    losses: dict[str, float] = {}
    for method in ("isotonic", "platt"):
        scores = [0.0] * len(raw)
        for fit, held in partitions:
            cal = Calibration.fit(method, _take(raw, fit), _take(labels, fit))
            for i, score in zip(held, cal.predict(_take(raw, held)), strict=True):
                scores[i] = score
        predictions[method] = scores
        losses[method] = brier(labels, scores)
    chosen = min(losses, key=losses.__getitem__)
    return (
        Calibration.fit(chosen, raw, labels),
        predictions[chosen],
        {"method": chosen, "cross_fitted_brier": losses, "raw_oof_brier": brier(labels, raw)},
    )


def _linear(
    data: FitData, partitions: list[Fold], config: TrainingConfig
) -> tuple[LinearModel, list[float], dict[str, object]]:
    candidates = {c: [0.0] * len(data.y) for c in config.c_grid}
    for fit, held in partitions:
        train, valid = _take(data.calls, fit), _take(data.calls, held)
        encoder = Encoder.fit(train)
        train_matrix = encoder.transform(train)
        for c, scores in candidates.items():
            coefs, intercept = fit_linear(train_matrix, _take(data.y, fit), c)
            model = LinearModel(encoder, coefs, intercept)
            for i, score in zip(held, model.predict(valid), strict=True):
                scores[i] = score
    loss = {c: probability_loss(data.y, scores) for c, scores in candidates.items()}
    c = min(loss, key=loss.__getitem__)
    encoder = Encoder.fit(data.calls)
    coefs, intercept = fit_linear(encoder.transform(data.calls), data.y, c)
    return (
        LinearModel(encoder, coefs, intercept),
        candidates[c],
        {
            "C": c,
            "oof_log_loss": loss[c],
            "grid_oof_log_loss": {str(k): v for k, v in loss.items()},
        },
    )


def _early_stops(data: FitData, partitions: list[Fold], config: TrainingConfig) -> list[Fold]:
    result = []
    for index, (outer_fit, _) in enumerate(partitions):
        inner_fit, inner_stop = folds(
            _take(data.strata, outer_fit), _take(data.groups, outer_fit), config.seed + index, k=3
        )[0]
        result.append((_take(outer_fit, inner_fit), _take(outer_fit, inner_stop)))
    return result


def _boost(
    data: FitData,
    partitions: list[Fold],
    config: TrainingConfig,
    features: tuple[str, ...],
    candidates: list[dict[str, int | float]],
) -> tuple[BoostModel, list[float], dict[str, int | float], dict[str, object]]:
    rows = _cat_rows(data.calls, features)
    categories = _category_indices(features)
    early_stops = _early_stops(data, partitions, config)
    results: list[tuple[float, list[int], list[float], dict[str, int | float]]] = []
    for params in candidates:
        scores = [0.0] * len(data.y)
        sizes = []
        for (fit, held), (inner_fit, stop) in zip(partitions, early_stops, strict=True):
            early = fit_cat(
                _take(rows, inner_fit),
                _take(data.y, inner_fit),
                categories,
                params,
                config.max_iterations,
                config.seed,
                (_take(rows, stop), _take(data.y, stop)),
            )
            size = early.tree_count_
            sizes.append(size)
            model = fit_cat(
                _take(rows, fit), _take(data.y, fit), categories, params, size, config.seed
            )
            held_scores = cat_scores(model, _take(rows, held), categories)
            for i, score in zip(held, held_scores, strict=True):
                scores[i] = score
        results.append((probability_loss(data.y, scores), sizes, scores, params))
    loss, sizes, scores, best = min(results, key=lambda item: item[0])
    iterations = int(median(sizes))
    final = fit_cat(rows, data.y, categories, best, iterations, config.seed)
    return (
        BoostModel(final, features),
        scores,
        best,
        {
            **best,
            "iterations": iterations,
            "fold_iterations": sizes,
            "oof_log_loss": loss,
            "grid": [
                {**params, "oof_log_loss": candidate_loss, "fold_iterations": counts}
                for candidate_loss, counts, _, params in results
            ],
        },
    )


def train(
    root: Path,
    output: Path,
    metrics: Path,
    config: TrainingConfig,
    *,
    ablations: bool = True,
) -> None:
    data = labeled(load_examples(root, OpenSplit.TRAIN))
    partitions = folds(data.strata, data.groups, config.seed, config.k)
    fold_ids = [-1] * len(data.y)
    for index, (_, held) in enumerate(partitions):
        for i in held:
            fold_ids[i] = index
    output.mkdir(parents=True, exist_ok=True)
    metrics.mkdir(parents=True, exist_ok=True)
    metadata: dict[str, object] = {}
    oof: dict[str, object] = {
        "call_ids": [call.call_id for call in data.calls],
        "folds": fold_ids,
    }
    files: dict[str, str] = {}
    linear, raw, params = _linear(data, partitions, config)
    raw_oof = {"lr": raw}
    cal, oof["lr"], cal_info = _calibrated(raw, data.y, partitions)
    write_manifest(output / "lr.json", {**asdict(linear), "calibration": asdict(cal)})
    files["lr.json"] = sha256(output / "lr.json")
    metadata["lr"] = {**params, "calibration": cal_info}

    grid: list[dict[str, int | float]] = [
        {"depth": depth, "l2_leaf_reg": l2, "learning_rate": rate}
        for depth in config.depths
        for l2 in config.l2
        for rate in config.rates
    ]
    if not 1 <= len(grid) <= 30:
        raise ValueError("CatBoost grid must contain 1 to 30 configurations")
    variants = {
        "catboost": MODEL_FEATURES,
        "cat_no_tool": tuple(name for name in MODEL_FEATURES if name != "tool"),
        "cat_no_history": tuple(name for name in MODEL_FEATURES if name not in HISTORY),
    }
    for name, features in variants.items():
        if name != "catboost" and not ablations:
            continue
        boost, raw, best, params = _boost(data, partitions, config, features, grid)
        grid = [best]
        cal, scores, cal_info = _calibrated(raw, data.y, partitions)
        if name == "catboost":
            oof[name] = scores
            raw_oof[name] = raw
        save_cat(boost.model, output / f"{name}.cbm")
        write_manifest(output / f"{name}.json", {"features": features, "calibration": asdict(cal)})
        for suffix in ("cbm", "json"):
            filename = f"{name}.{suffix}"
            files[filename] = sha256(output / filename)
        metadata[name] = {**params, "calibration": cal_info}

    oof["raw"] = raw_oof
    write_manifest(metrics / "train_oof.json", oof)
    write_manifest(
        output / "manifest.json",
        {
            "schema_version": 1,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "packages": {
                package: version(package)
                for package in (
                    "agent-risk",
                    "catboost",
                    "scikit-learn",
                    "numpy",
                    "scipy",
                    "matplotlib",
                    "threadpoolctl",
                )
            },
            "seed": config.seed,
            "catboost_threads": THREADS,
            "logistic_regression_fit_threads": 1,
            "dataset_manifest_sha256": sha256(root / "manifest.json"),
            "train_oof_sha256": sha256(metrics / "train_oof.json"),
            "model_file_sha256": files,
            "features": MODEL_FEATURES,
            "lr_interactions": INTERACTIONS,
            "hyperparameters": metadata,
            "thresholds": None,
        },
    )


def _tuple(value: object) -> tuple[object, ...]:
    if not isinstance(value, list):
        raise ValueError("expected JSON array")
    return tuple(value)


def _str(value: object) -> str:
    if not isinstance(value, str):
        raise ValueError("expected JSON string")
    return value


def _float(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("expected finite number")
    return float(value)


def number_tuple(value: object) -> tuple[float, ...]:
    return tuple(map(_float, _tuple(value)))


def string_tuple(value: object) -> tuple[str, ...]:
    return tuple(map(_str, _tuple(value)))


def load_scorer(
    output: Path, name: str, *, expected_hashes: Mapping[str, str] | None = None
) -> Scorer:
    if name not in ("lr", *CAT_VARIANTS):
        raise ValueError(f"unknown model: {name}")
    manifest = json_mapping(read_json(output / "manifest.json"))
    hashes = json_mapping(manifest["model_file_sha256"])
    files: dict[str, bytes] = {}
    for suffix in ("json",) if name == "lr" else ("json", "cbm"):
        filename = f"{name}.{suffix}"
        content = (output / filename).read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        if digest != hashes[filename] or (
            expected_hashes is not None and digest != expected_hashes.get(filename)
        ):
            raise ValueError(f"model hash mismatch: {filename}")
        files[suffix] = content
    state = json_mapping(json.loads(files["json"]))
    calibration = json_mapping(state["calibration"])
    cal = Calibration(
        _str(calibration["method"]), number_tuple(calibration["x"]), number_tuple(calibration["y"])
    )
    if name != "lr":
        return Scorer(BoostModel(load_cat(files["cbm"]), string_tuple(state["features"])), cal)
    enc = json_mapping(state["encoder"])
    encoder = Encoder(
        string_tuple(enc["numeric"]),
        tuple(map(string_tuple, _tuple(enc["groups"]))),
        tuple(tuple(map(string_tuple, _tuple(group))) for group in _tuple(enc["categories"])),
        number_tuple(enc["centers"]),
        number_tuple(enc["scales"]),
    )
    return Scorer(
        LinearModel(encoder, number_tuple(state["coefficients"]), _float(state["intercept"])), cal
    )
