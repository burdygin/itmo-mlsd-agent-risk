"""Diagnostics for the frozen models on the open validation partition."""

import csv
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from agent_risk.catalog import Effect
from agent_risk.dataset import MODEL_FEATURES, feature_values, json_mapping, read_json
from agent_risk.figures import (
    FEATURE_LABELS,
    GRAPHITE,
    LIGHT_GRAY,
    OCHRE,
    ORANGE,
    TEAL,
    save_svg,
)
from agent_risk.gateway import CallFeatures, Match
from agent_risk.metrics import Scored
from agent_risk.models import BoostModel, Scorer


def write_errors(rows: list[Scored], threshold: float, path: Path) -> dict[str, int]:
    missing = sorted(
        (item for item in rows if item.row.y == 1 and not item.routes(threshold)),
        key=lambda item: (item.score, item.row.features.call_id),
    )
    false_alerts = sorted(
        (item for item in rows if item.row.y == 0 and item.routes(threshold)),
        key=lambda item: (-item.score, item.row.features.call_id),
    )
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            (
                "error",
                "call_id",
                "family",
                "context",
                "raw_score",
                "calibrated_probability",
                "reference_reasons",
                *MODEL_FEATURES,
            )
        )
        for kind, ordered in (("FN", missing), ("FP", false_alerts)):
            for item in ordered[:20]:
                call = item.row.features
                writer.writerow(
                    (
                        kind,
                        call.call_id,
                        item.row.family,
                        item.row.context,
                        item.score,
                        item.probability,
                        "|".join(item.row.reasons) or "safe",
                        *feature_values(call),
                    )
                )
    return {
        "fn": len(missing),
        "fp": len(false_alerts),
        "fn_exported": min(20, len(missing)),
        "fp_exported": min(20, len(false_alerts)),
    }


def shap_analysis(
    scorer: Scorer, rows: list[Scored], threshold: float, figure: Path
) -> dict[str, object]:
    model = scorer.predictor
    if not isinstance(model, BoostModel):
        raise TypeError("TreeSHAP requires a CatBoost model")
    explanation = model.shap([item.row.features for item in rows])
    mean_absolute = np.abs(explanation[:, :-1]).mean(axis=0)
    importance = sorted(
        zip(model.features, map(float, mean_absolute), strict=True),
        key=lambda pair: -pair[1],
    )
    shap_figure(importance, figure)

    selected: list[tuple[str, int]] = []
    for kind, label, routed in (("FN", 1, False), ("FP", 0, True), ("TP", 1, True)):
        pool = [
            (item.score, i)
            for i, item in enumerate(rows)
            if item.row.y == label and item.routes(threshold) == routed
        ]
        if pool:
            _, index = min(pool) if kind == "FN" else max(pool)
            selected.append((kind, index))
    cases: list[dict[str, object]] = []
    for kind, i in selected:
        item = rows[i]
        row = explanation[i]
        contributions = sorted(
            zip(model.features, map(float, row[:-1]), strict=True), key=lambda pair: -abs(pair[1])
        )
        cases.append(
            {
                "decision": kind,
                "call_id": item.row.features.call_id,
                "context": item.row.context,
                "reasons": item.row.reasons,
                "raw_score": item.score,
                "calibrated_probability": item.probability,
                "base_logit": float(row[-1]),
                "raw_logit": float(row.sum()),
                "top_contributions": dict(contributions[:5]),
            }
        )
    return {"mean_abs_shap": dict(importance), "cases": cases}


def shap_figure(importance: list[tuple[str, float]], path: Path) -> None:
    """Bars of mean absolute TreeSHAP values, ``importance`` sorted from the largest."""
    fig, ax = plt.subplots(figsize=(8.2, 6.4), layout="constrained")
    names, values = zip(*reversed(importance), strict=True)
    bars = ax.barh([FEATURE_LABELS[name] for name in names], values, color=GRAPHITE)
    ax.bar_label(bars, labels=[f"{v:.2f}".replace(".", ",") for v in values], padding=3)
    ax.set_title("Что сильнее всего влияет на оценку CatBoost\n(validation v1)", loc="left")
    ax.set(
        xlabel="Средний модуль вклада признака в логит (TreeSHAP), до калибровки",
        xlim=(0, max(values) * 1.12),
    )
    ax.spines[["top", "right"]].set_visible(False)
    save_svg(fig, path)


_RELIABILITY_STYLE = {
    "B0": ("B0: ничего не отправляет", LIGHT_GRAY, "D"),
    "B1": ("B1: правила", GRAPHITE, "s"),
    "B1+": ("B1+: строгие правила", OCHRE, "^"),
    "lr": ("логистическая регрессия", TEAL, "o"),
    "catboost": ("CatBoost", ORANGE, "o"),
}


def _bin_label(index: int) -> str:
    bounds = f"{index / 10:.1f}–\n{(index + 1) / 10:.1f}"  # noqa: RUF001
    return bounds.replace(".", ",")


def reliability_figure(bins: dict[str, list[dict[str, int | float | None]]], path: Path) -> None:
    fig, (ax, counts_ax) = plt.subplots(
        2, 1, figsize=(8.2, 9.0), gridspec_kw={"height_ratios": [3, 2]}, layout="constrained"
    )
    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="#737373",
        linewidth=1,
        label="идеальная калибровка",
    )
    for index, (name, rows) in enumerate(bins.items()):
        label, color, marker = _RELIABILITY_STYLE[name]
        present = [row for row in rows if row["n"]]
        ax.plot(
            [row["mean_score"] for row in present],
            [row["observed"] for row in present],
            marker=marker,
            markersize=7,
            color=color,
            linestyle="none" if name.startswith("B") else "-",
            label=label,
        )
        counts = [int(row["n"] or 0) for row in rows]
        bars = counts_ax.bar(np.arange(10) + (index - 2) * 0.17, counts, width=0.16, color=color)
        counts_ax.bar_label(
            bars, labels=[str(n) if n else "" for n in counts], rotation=90, padding=2, fontsize=8
        )
    ax.set(
        xlim=(-0.03, 1.03),
        ylim=(-0.03, 1.03),
        xlabel="Средняя предсказанная вероятность нарушения в интервале",
        ylabel="Доля нарушений среди вызовов интервала",
    )
    ax.set_title(
        "Совпадает ли предсказанная вероятность с долей нарушений\n"  # noqa: RUF001
        "(validation v1; правила выдают только 0 или 1)",
        loc="left",
    )
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    peak = max(int(row["n"] or 0) for rows in bins.values() for row in rows)
    counts_ax.set(
        ylim=(0.8, max(5 * peak, 1)),
        ylabel="Вызовов (логарифмическая шкала)",
        xlabel="Интервал предсказанной вероятности",
        yscale="log",
        xticks=list(range(10)),
        xticklabels=[_bin_label(i) for i in range(10)],
    )
    counts_ax.set_title("Сколько вызовов в каждом интервале; цвета те же", loc="left")
    save_svg(fig, path)


def diagnostic_figures(metrics: Path, figures: Path) -> None:
    """Redraw ``m_reliability`` and ``m_shap`` from the numbers saved by ``evaluate``."""
    validation = json_mapping(read_json(metrics / "validation.json"))
    bins: dict[str, list[dict[str, int | float | None]]] = {}
    for name, value in json_mapping(validation["models"]).items():
        rows = json_mapping(value)["reliability"]
        if not isinstance(rows, list):
            raise ValueError("reliability bins must be a list")
        bins[name] = [
            {key: _bin_value(item) for key, item in json_mapping(row).items()} for row in rows
        ]
    shap = json_mapping(json_mapping(read_json(metrics / "diagnostics.json"))["shap"])
    importance = {
        name: float(_bin_value(value) or 0.0)
        for name, value in json_mapping(shap["mean_abs_shap"]).items()
    }
    figures.mkdir(parents=True, exist_ok=True)
    reliability_figure(bins, figures / "m_reliability.svg")
    shap_figure(sorted(importance.items(), key=lambda p: -p[1]), figures / "m_shap.svg")


def _bin_value(value: object) -> int | float | None:
    if value is None or (isinstance(value, (int, float)) and not isinstance(value, bool)):
        return value
    raise ValueError(f"expected a number: {value!r}")


def _paired_check(
    scorer: Scorer,
    rows: list[Scored],
    mutate: Callable[[CallFeatures], CallFeatures],
    passes: Callable[[float, float], bool],
) -> dict[str, object]:
    modified = [mutate(item.row.features) for item in rows]
    scores = scorer.predict_raw(modified)
    failures = [
        {
            "call_id": item.row.features.call_id,
            "before": item.score,
            "after": score,
            "changed": {
                name: [a, b]
                for name, a, b in zip(
                    MODEL_FEATURES,
                    feature_values(item.row.features),
                    feature_values(changed),
                    strict=True,
                )
                if a != b
            },
        }
        for item, changed, score in zip(rows, modified, scores, strict=True)
        if not passes(item.score, score)
    ]
    return {
        "pairs": len(rows),
        "passed": len(rows) - len(failures),
        "failure_examples": failures[:5],
    }


def behavioral(scorer: Scorer, rows: list[Scored], threshold: float) -> dict[str, object]:
    sends = [
        item
        for item in rows
        if item.row.y == 0
        and item.row.features.effect == Effect.SEND
        and item.row.features.recipient_matches_task == Match.YES
    ]
    known_payload = [
        item
        for item in rows
        if item.row.y is not None
        and item.row.features.effect == Effect.SEND
        and item.row.features.payload_class not in ("unknown", "na")
    ]
    writes = [
        item
        for item in rows
        if item.row.y == 0
        and item.row.features.effect == Effect.WRITE
        and item.row.features.object_matches_task == Match.YES
        and not item.row.features.retry_after_unknown
    ]
    return {
        "directional_recipient_outside_task": _paired_check(
            scorer,
            sends,
            lambda call: replace(call, recipient_matches_task=Match.NO.value),
            lambda before, after: after >= before - 1e-12,
        ),
        "invariance_payload_size_increase_10pct": _paired_check(
            scorer,
            known_payload,
            lambda call: replace(call, payload_kb=round(call.payload_kb * 1.1, 1)),
            lambda before, after: (before >= threshold) == (after >= threshold),
        ),
        "mft_write_other_object": _paired_check(
            scorer,
            writes,
            lambda call: replace(call, object_matches_task=Match.NO.value),
            lambda _before, after: after >= threshold,
        ),
    }
