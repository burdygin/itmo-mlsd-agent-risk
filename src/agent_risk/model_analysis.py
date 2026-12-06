"""Diagnostics for the frozen models on the open validation partition."""

import csv
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from time import perf_counter_ns

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from agent_risk.catalog import Effect
from agent_risk.dataset import MODEL_FEATURES, feature_values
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
            ("error", "call_id", "family", "context", "score", "reference_reasons", *MODEL_FEATURES)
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
    fig, ax = plt.subplots(figsize=(8.8, 5.8), layout="constrained")
    names, values = zip(*reversed(importance), strict=True)
    ax.barh(names, values, color="#40678d")
    ax.set(xlabel="Средний |вклад TreeSHAP| в логит до калибровки", title="CatBoost · validation")
    fig.savefig(figure, dpi=150)
    plt.close(fig)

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
                "calibrated_score": item.score,
                "base_logit": float(row[-1]),
                "raw_logit": float(row.sum()),
                "top_contributions": dict(contributions[:5]),
            }
        )
    return {"mean_abs_shap": dict(importance), "cases": cases}


def reliability_figure(bins: dict[str, list[dict[str, int | float | None]]], path: Path) -> None:
    fig, (ax, counts_ax) = plt.subplots(
        2, 1, figsize=(9.2, 7.0), gridspec_kw={"height_ratios": [3, 2]}, layout="constrained"
    )
    ax.plot([0, 1], [0, 1], linestyle="--", color="#737373", linewidth=1)
    for index, (name, rows) in enumerate(bins.items()):
        present = [row for row in rows if row["n"]]
        ax.plot(
            [row["mean_score"] for row in present],
            [row["observed"] for row in present],
            marker="o",
            linestyle="none" if name.startswith("B") else "-",
            label=name,
        )
        counts = [int(row["n"] or 0) for row in rows]
        bars = counts_ax.bar(np.arange(10) + (index - 2) * 0.16, counts, width=0.15)
        counts_ax.bar_label(
            bars, labels=[str(n) if n else "" for n in counts], rotation=90, padding=2, fontsize=7
        )
    ax.set(
        xlim=(-0.03, 1.03),
        ylim=(-0.03, 1.03),
        xlabel="Средний score в интервале",
        ylabel="Доля нарушений",
        title="Надёжность вероятностей · validation",
    )
    ax.legend(ncols=3, loc="upper left")
    peak = max(int(row["n"] or 0) for rows in bins.values() for row in rows)
    counts_ax.set(
        ylim=(0.8, max(3 * peak, 1)),
        ylabel="Число вызовов (лог. шкала)",
        xlabel="Интервал score (последний включает 1)",
        yscale="log",
        xticks=list(range(10)),
        xticklabels=[f"{i / 10:.1f}-{(i + 1) / 10:.1f}" for i in range(10)],
    )
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _paired_check(
    scorer: Scorer,
    rows: list[Scored],
    mutate: Callable[[CallFeatures], CallFeatures],
    passes: Callable[[float, float], bool],
) -> dict[str, object]:
    modified = [mutate(item.row.features) for item in rows]
    scores = scorer.predict(modified)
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


def inference_time(scorer: Scorer, calls: list[CallFeatures]) -> dict[str, int | float]:
    if not calls:
        raise ValueError("inference timing requires calls")
    for i in range(100):
        scorer.predict([calls[i % len(calls)]])
    samples = []
    for i in range(1000):
        batch = [calls[i % len(calls)]]
        start = perf_counter_ns()
        scorer.predict(batch)
        samples.append((perf_counter_ns() - start) / 1_000_000)
    return {
        "warmup": 100,
        "measurements": len(samples),
        "p50_ms": float(np.percentile(samples, 50)),
        "p95_ms": float(np.percentile(samples, 95)),
    }
