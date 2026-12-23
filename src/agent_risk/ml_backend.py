"""Typed operations at the NumPy, scikit-learn and CatBoost boundary."""

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol, cast

import numpy as np
from catboost import CatBoostClassifier, Pool
from numpy.typing import NDArray
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import auc, log_loss, precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

FloatArray = NDArray[np.float64]
Sample = list[str | float]
Fold = tuple[list[int], list[int]]
THREADS = 2


class CatModel(Protocol):
    """Operations used by training and by the saved-model reader."""

    @property
    def tree_count_(self) -> int: ...

    def fit(
        self,
        train: object,
        *,
        eval_set: object = None,
        early_stopping_rounds: int | None = None,
    ) -> object: ...

    def predict_proba(self, data: object, *, thread_count: int) -> object: ...

    def save_model(self, fname: str, *, format: str) -> None: ...

    def load_model(self, *, blob: bytes, format: str) -> object: ...

    def get_feature_importance(self, data: object, *, type: str, thread_count: int) -> object: ...


def _array(value: object) -> FloatArray:
    return np.asarray(value, dtype=np.float64)


def folds(strata: Sequence[str], groups: Sequence[str], seed: int, k: int = 5) -> list[Fold]:
    splitter = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    split = cast(
        "Sequence[tuple[NDArray[np.intp], NDArray[np.intp]]]",
        splitter.split(np.zeros(len(strata)), strata, groups),
    )
    return [([int(i) for i in fit], [int(i) for i in held]) for fit, held in split]


def fit_linear(x: FloatArray, y: list[int], c: float) -> tuple[tuple[float, ...], float]:
    with threadpool_limits(limits=1):
        fit = LogisticRegression(C=c, solver="lbfgs", max_iter=1000).fit(x, y)
    return tuple(map(float, _array(fit.coef_)[0])), float(_array(fit.intercept_)[0])


def fit_isotonic(scores: list[float], y: list[int]) -> tuple[tuple[float, ...], tuple[float, ...]]:
    fit = IsotonicRegression(out_of_bounds="clip").fit(scores, y)
    return tuple(map(float, _array(fit.X_thresholds_))), tuple(
        map(float, _array(fit.y_thresholds_))
    )


def probability_loss(y: list[int], scores: list[float]) -> float:
    return float(log_loss(y, scores, labels=[0, 1]))


def pr_auc(y: list[int], scores: list[float]) -> float:
    precision, recall, _ = precision_recall_curve(y, scores)
    return float(auc(recall, precision))


def roc_auc(y: list[int], scores: list[float]) -> float:
    return float(roc_auc_score(y, scores))


def _pool(
    rows: list[Sample],
    categories: list[int],
    y: list[int] | None = None,
    *,
    thread_count: int = THREADS,
) -> object:
    pool: object = Pool(rows, label=y, cat_features=categories, thread_count=thread_count)
    return pool


def fit_cat(
    rows: list[Sample],
    y: list[int],
    categories: list[int],
    params: dict[str, int | float],
    iterations: int,
    seed: int,
    evaluation: tuple[list[Sample], list[int]] | None = None,
) -> CatModel:
    model = cast(
        CatModel,
        CatBoostClassifier(
            **params,
            iterations=iterations,
            random_seed=seed,
            thread_count=THREADS,
            loss_function="Logloss",
            verbose=False,
            allow_writing_files=False,
        ),
    )
    train = _pool(rows, categories, y)
    if evaluation is None:
        model.fit(train)
    else:
        valid_rows, valid_y = evaluation
        model.fit(train, eval_set=_pool(valid_rows, categories, valid_y), early_stopping_rounds=25)
    return model


def cat_scores(model: CatModel, rows: list[Sample], categories: list[int]) -> list[float]:
    if not rows:
        return []
    threads = 1 if len(rows) == 1 else THREADS
    pool = _pool(rows, categories, thread_count=threads)
    return list(map(float, _array(model.predict_proba(pool, thread_count=threads))[:, 1]))


def cat_shap(model: CatModel, rows: list[Sample], categories: list[int]) -> FloatArray:
    return _array(
        model.get_feature_importance(
            _pool(rows, categories), type="ShapValues", thread_count=THREADS
        )
    )


def save_cat(model: CatModel, path: Path) -> None:
    model.save_model(str(path), format="cbm")


def load_cat(binary: bytes) -> CatModel:
    model = cast(CatModel, CatBoostClassifier())
    model.load_model(blob=binary, format="cbm")
    return model
