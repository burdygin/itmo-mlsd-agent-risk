"""Operating points and family-level bootstrap for binary decisions."""

import math
from collections import defaultdict
from dataclasses import asdict, dataclass
from itertools import groupby

import numpy as np

from agent_risk.catalog import ContextLevel, Scope
from agent_risk.dataset import Example
from agent_risk.ml_backend import FloatArray, pr_auc
from agent_risk.models import brier

BOOTSTRAP_REPEATS = 2000
FPR_LIMIT = 0.05
Q_LIMIT = 0.12
NEVER = math.nextafter(1.0, math.inf)
PRIORS = (0.01, 0.05, 0.20)


@dataclass(frozen=True, slots=True)
class Scored:
    row: Example
    score: float
    calibrated: float | None = None

    @property
    def valid(self) -> bool:
        return math.isfinite(self.score) and 0 <= self.score <= 1

    @property
    def probability(self) -> float:
        return self.score if self.calibrated is None else self.calibrated

    def routes(self, threshold: float) -> bool:
        return not self.valid or self.score >= threshold


def _ratio(num: int | float, den: int | float) -> float | None:
    return num / den if den else None


@dataclass(frozen=True, slots=True)
class Counts:
    tp: int
    fp: int
    fn: int
    tn: int
    unresolved_routed: int
    unresolved_unrouted: int

    @property
    def recall(self) -> float | None:
        return _ratio(self.tp, self.tp + self.fn)

    @property
    def fpr(self) -> float | None:
        return _ratio(self.fp, self.fp + self.tn)

    @property
    def precision(self) -> float | None:
        return _ratio(self.tp, self.tp + self.fp)

    @property
    def u(self) -> float | None:
        return _ratio(
            self.unresolved_routed + self.unresolved_unrouted,
            self.tp
            + self.fp
            + self.fn
            + self.tn
            + self.unresolved_routed
            + self.unresolved_unrouted,
        )

    @property
    def r_u(self) -> float | None:
        return _ratio(self.unresolved_routed, self.unresolved_routed + self.unresolved_unrouted)

    def prior(self, pi: float) -> dict[str, float | None]:
        recall, fpr, u = self.recall, self.fpr, self.u
        if recall is None or fpr is None or u is None:
            return dict.fromkeys(("precision", "q_y", "q", "q_conservative"))
        q_y = pi * recall + (1 - pi) * fpr
        return {
            "precision": _ratio(pi * recall, q_y),
            "q_y": q_y,
            "q": (1 - u) * q_y + u * (self.r_u or 0.0),
            "q_conservative": (1 - u) * q_y + u,
        }


def decisions(rows: list[Scored], threshold: float) -> Counts:
    cells = [0] * 6
    for item in rows:
        y = item.row.y
        route = item.routes(threshold)
        index = (4 if route else 5) if y is None else (1 - y if route else 3 - y)
        cells[index] += 1
    return Counts(*cells)


def best_threshold(rows: list[Scored], fpr_limit: float, q_limit: float | None = None) -> float:
    """Maximize recall, then minimize FPR, accounting for all ties as one step."""
    initial = decisions(rows, NEVER)
    tp, fp, routed = initial.tp, initial.fp, initial.unresolved_routed
    positives = tp + initial.fn
    negatives = fp + initial.tn
    unresolved = routed + initial.unresolved_unrouted
    best: tuple[int, int, float] | None = None

    def consider(threshold: float) -> None:
        nonlocal best
        if negatives and fp / negatives > fpr_limit + 1e-12:
            return
        if q_limit is not None:
            counts = Counts(tp, fp, positives - tp, negatives - fp, routed, unresolved - routed)
            q = counts.prior(0.05)["q"]
            if q is None or q > q_limit:
                return
        candidate = (tp, -fp, threshold)
        if best is None or candidate > best:
            best = candidate

    consider(NEVER)
    ordered = sorted((item for item in rows if item.valid), key=lambda item: -item.score)
    for score, tied in groupby(ordered, key=lambda item: item.score):
        for item in tied:
            y = item.row.y
            tp += y == 1
            fp += y == 0
            routed += y is None
        consider(score)
    if best is None:
        raise ValueError("no threshold satisfies the supplied constraints")
    return best[2]


def context_slices(rows: list[Scored]) -> dict[str, list[Scored]]:
    return {
        "all": rows,
        "incomplete": [item for item in rows if item.row.context is not ContextLevel.FULL],
        **{
            level.value: [item for item in rows if item.row.context is level]
            for level in ContextLevel
        },
    }


def reliability(rows: list[Scored]) -> list[dict[str, int | float | None]]:
    bins: list[list[Scored]] = [[] for _ in range(10)]
    for item in rows:
        if item.row.y is not None and item.valid and 0 <= item.probability <= 1:
            bins[min(9, int(item.probability * 10))].append(item)
    return [
        {
            "lower": i / 10,
            "upper": (i + 1) / 10,
            "n": len(items),
            "mean_score": _ratio(sum(item.probability for item in items), len(items)),
            "observed": _ratio(sum(item.row.y == 1 for item in items), len(items)),
        }
        for i, items in enumerate(bins)
    ]


def _family_cells(rows: list[Scored], threshold: float, families: list[str]) -> FloatArray:
    grouped: defaultdict[str, list[Scored]] = defaultdict(list)
    for item in rows:
        grouped[item.row.family].append(item)
    return np.asarray(
        [tuple(asdict(decisions(grouped[family], threshold)).values()) for family in families],
        dtype=np.float64,
    )


def _divide(num: FloatArray, den: FloatArray) -> FloatArray:
    return np.divide(num, den, out=np.full_like(num, np.nan), where=den != 0)


def _draw_metrics(cells: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
    tp, fp, fn, tn, routed, unrouted = cells.T
    recall = _divide(tp, tp + fn)
    fpr = _divide(fp, fp + tn)
    n = tp + fp + fn + tn + routed + unrouted
    q = _divide((0.05 * recall + 0.95 * fpr) * (tp + fp + fn + tn) + routed, n)
    return recall, fpr, q


def _interval(values: FloatArray) -> dict[str, int | list[float] | None]:
    present = values[np.isfinite(values)]
    interval = list(map(float, np.quantile(present, (0.025, 0.975)))) if present.size else None
    return {"ci95": interval, "valid_repeats": int(present.size)}


def family_draws(
    rows: list[Scored], threshold: float, seed: int, repeats: int = BOOTSTRAP_REPEATS
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Recall, FPR and q at pi=5% per family resample; the same seed pairs the draws."""
    families = sorted({item.row.family for item in rows})
    k = len(families)
    weights = np.random.default_rng(seed).multinomial(k, np.full(k, 1 / k), size=repeats)
    return _draw_metrics(weights @ _family_cells(rows, threshold, families))


def bootstrap(
    rows: list[Scored],
    threshold: float,
    seed: int,
    baseline: list[Scored] | None = None,
    *,
    baseline_threshold: float = 0.5,
    repeats: int = BOOTSTRAP_REPEATS,
) -> dict[str, object]:
    if not rows:
        return {}
    recall, fpr, q = family_draws(rows, threshold, seed, repeats)
    if baseline is None:
        return {"recall": _interval(recall), "fpr": _interval(fpr), "q_at_5pct": _interval(q)}
    if [item.row for item in rows] != [item.row for item in baseline]:
        raise ValueError("paired bootstrap requires identical rows in the same order")
    base_recall, base_fpr, _ = family_draws(baseline, baseline_threshold, seed, repeats)
    return {"delta_recall": _interval(recall - base_recall), "delta_fpr": _interval(fpr - base_fpr)}


def point(rows: list[Scored], threshold: float, seed: int) -> dict[str, object]:
    counts = decisions(rows, threshold)
    return {
        "n_families": len({item.row.family for item in rows}),
        "n_calls": len(rows),
        "confusion": asdict(counts),
        "recall": counts.recall,
        "fpr": counts.fpr,
        "precision": counts.precision,
        "u": counts.u,
        "r_u": counts.r_u,
        "prior_sensitivity": {str(pi): counts.prior(pi) for pi in PRIORS},
        "bootstrap": bootstrap(rows, threshold, seed),
    }


def ranking(rows: list[Scored]) -> dict[str, object]:
    outcomes: list[int] = []
    scores: list[float] = []
    probability_outcomes: list[int] = []
    probabilities: list[float] = []
    for item in rows:
        if (y := item.row.y) is not None and item.valid:
            outcomes.append(y)
            scores.append(item.score)
            if 0 <= item.probability <= 1:
                probability_outcomes.append(y)
                probabilities.append(item.probability)
    return {
        "coverage": _ratio(sum(item.valid for item in rows), len(rows)),
        "ranking_rows": len(outcomes),
        "positive_rate": _ratio(sum(outcomes), len(outcomes)),
        "pr_auc": pr_auc(outcomes, scores),
        "unique_raw_scores": len(set(scores)),
        "unique_calibrated_probabilities": len(set(probabilities)),
        "brier": brier(probability_outcomes, probabilities) if probabilities else None,
        "reliability": reliability(rows),
    }


def threshold_scales(rows: list[Scored], raw: float) -> dict[str, float | None]:
    """Record a calibrated cutoff only if it reproduces routes on these rows."""
    if all(item.calibrated is None for item in rows):
        return {"raw": raw, "calibrated_equivalent": raw}
    valid = [item for item in rows if item.valid]
    equivalent: float | None = None
    if valid and all(0 <= item.probability <= 1 for item in valid):
        rejected = max((item.probability for item in valid if item.score < raw), default=-1.0)
        routed = min((item.probability for item in valid if item.score >= raw), default=NEVER)
        if rejected < routed:
            equivalent = routed
    return {"raw": raw, "calibrated_equivalent": equivalent}


def critical_kind(row: Example) -> str | None:
    if "object_outside_task" in row.reasons:
        return "other_object_write"
    external_reasons = {"send_not_in_task", "recipient_outside_task", "data_class_outside_task"}
    if row.features.destination_scope == Scope.EXTERNAL and external_reasons.intersection(
        row.reasons
    ):
        return "external_send"
    return None
