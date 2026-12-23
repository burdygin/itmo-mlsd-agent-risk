"""Train-fold preprocessing and a portable logistic regression predictor."""

import math
from dataclasses import dataclass

import numpy as np

from agent_risk.dataset import MODEL_FEATURES, NUMERIC, feature_values
from agent_risk.gateway import CallFeatures
from agent_risk.ml_backend import FloatArray

INTERACTIONS = (
    ("sensitive_read_before", "destination_scope"),
    ("destination_scope", "payload_class"),
    ("sensitive_read_before", "payload_class"),
    ("sensitive_read_before", "destination_scope", "payload_class"),
    ("ambiguous_lookup", "object_matches_task"),
    ("effect", "retry_after_unknown"),
    ("task_kind", "payload_class_allowed"),
)


def sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    small = math.exp(value)
    return small / (1.0 + small)


def _category_values(
    row: CallFeatures, groups: tuple[tuple[str, ...], ...]
) -> tuple[tuple[str, ...], ...]:
    return tuple(tuple(map(str, feature_values(row, group))) for group in groups)


def _numeric_values(row: CallFeatures, names: tuple[str, ...]) -> tuple[float, ...]:
    return tuple(
        math.log1p(float(value)) if name == "payload_kb" else float(value)
        for name, value in zip(names, feature_values(row, names), strict=True)
    )


@dataclass(frozen=True, slots=True)
class Encoder:
    numeric: tuple[str, ...]
    groups: tuple[tuple[str, ...], ...]
    categories: tuple[tuple[tuple[str, ...], ...], ...]
    centers: tuple[float, ...]
    scales: tuple[float, ...]

    @classmethod
    def fit(cls, rows: list[CallFeatures], names: tuple[str, ...] = MODEL_FEATURES) -> "Encoder":
        numeric = tuple(name for name in names if name in NUMERIC)
        groups = tuple((name,) for name in names if name not in NUMERIC) + tuple(
            group for group in INTERACTIONS if all(name in names for name in group)
        )
        categories = tuple(
            tuple(sorted(set(column)))
            for column in zip(*(_category_values(row, groups) for row in rows), strict=True)
        )
        matrix = np.asarray([_numeric_values(row, numeric) for row in rows], dtype=np.float64)
        centers = tuple(map(float, matrix.mean(axis=0)))
        scales = tuple(float(scale) or 1.0 for scale in matrix.std(axis=0))
        return cls(numeric, groups, categories, centers, scales)

    def transform(self, rows: list[CallFeatures]) -> FloatArray:
        width = len(self.numeric) + sum(map(len, self.categories))
        result = np.zeros((len(rows), width), dtype=np.float64)
        dictionaries = [{value: i for i, value in enumerate(group)} for group in self.categories]
        for i, row in enumerate(rows):
            values = _numeric_values(row, self.numeric)
            result[i, : len(values)] = [
                (value - center) / scale
                for value, center, scale in zip(values, self.centers, self.scales, strict=True)
            ]
            offset = len(values)
            for column, value in zip(dictionaries, _category_values(row, self.groups), strict=True):
                index = column.get(value)
                if index is not None:
                    result[i, offset + index] = 1.0
                offset += len(column)
        return result


@dataclass(frozen=True, slots=True)
class LinearModel:
    encoder: Encoder
    coefficients: tuple[float, ...]
    intercept: float

    def predict(self, rows: list[CallFeatures]) -> list[float]:
        margins = self.encoder.transform(rows) @ np.asarray(self.coefficients) + self.intercept
        return [sigmoid(float(margin)) for margin in margins]
