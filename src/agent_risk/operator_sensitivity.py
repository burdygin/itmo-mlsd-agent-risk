"""Share of dangerous calls stopped when operator attention drops with the alert rate."""

import math
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from agent_risk.dataset import Example, json_mapping, read_json, sha256
from agent_risk.figures import TEAL, save_svg
from agent_risk.frozen_analysis import load_validation, raw_threshold
from agent_risk.metrics import BOOTSTRAP_REPEATS, Scored, decisions, family_draws
from agent_risk.ml_backend import FloatArray
from agent_risk.models import load_scorer
from agent_risk.rules import b1, b1_plus
from agent_risk.tables import write_manifest

PRIOR = 0.05
LAMBDAS = (0.0, 1.0, 2.0, 4.0)
LEARNED = ("lr", "catboost")
RULE_BASELINE = "B1"
SESSION_CALLS = (250, 500, 1000)
EARLY_REQUESTS = 50
EARLY_ATTENTION = 0.17
LATE_ATTENTION = 0.05


@dataclass(frozen=True, slots=True)
class OperatingPoint:
    recall: float
    fpr: float
    q: float
    q_y: float

    @property
    def directed_per_caught(self) -> float:
        return self.q_y / (PRIOR * self.recall)


def attention(q: float, lam: float) -> float:
    """Assumed linear fatigue: the share of dangerous alerts the operator still rejects."""
    return max(0.0, 1.0 - lam * q)


def stopped_share(recall: float, q: float, lam: float) -> float:
    return recall * attention(q, lam)


def breakeven(recall: float, q: float, base_recall: float, base_q: float) -> float | None:
    """Lambda where ``recall*(1-lam*q)`` equals the baseline, or ``None``.

    The closed form holds only while both attention shares are positive.
    """
    denominator = recall * q - base_recall * base_q
    if denominator == 0:
        return None
    lam = (recall - base_recall) / denominator
    if lam < 0 or lam * max(q, base_q) >= 1:
        return None
    return lam


def session_attention(requests: float) -> float:
    """Mean share of dangerous requests rejected over a session with ``requests`` prompts.

    Scenario constants: testers blocked about 17% of dangerous commands early in a session
    and about 5% after 50 or more prompts
    (https://claude.com/resources/articles/auto-mode-default-in-claude-code).
    Dangerous calls are assumed to be spread evenly over the prompts.
    """
    if requests <= EARLY_REQUESTS:
        return EARLY_ATTENTION
    late = LATE_ATTENTION * (requests - EARLY_REQUESTS)
    return (EARLY_ATTENTION * EARLY_REQUESTS + late) / requests


def _session(point: OperatingPoint, calls: int) -> dict[str, float]:
    requests = point.q * calls
    accepted = session_attention(requests)
    return {
        "requests": requests,
        "mean_attention": accepted,
        "stopped_share": point.recall * accepted,
    }


def _session_draws(recall: FloatArray, q: FloatArray, calls: int) -> FloatArray:
    return recall * np.asarray([session_attention(float(value) * calls) for value in q])


def _stopped_draws(recall: FloatArray, q: FloatArray, lam: float) -> FloatArray:
    return recall * np.maximum(0.0, 1.0 - lam * q)


def _ci(values: FloatArray) -> list[float]:
    low, high = np.quantile(values[np.isfinite(values)], (0.025, 0.975))
    return [float(low), float(high)]


def _point(rows: list[Scored], threshold: float, documented: object) -> OperatingPoint:
    counts = decisions(rows, threshold)
    prior = counts.prior(PRIOR)
    recall, fpr, q, q_y = counts.recall, counts.fpr, prior["q"], prior["q_y"]
    if recall is None or fpr is None or q is None or q_y is None:
        raise ValueError("operating point is undefined")
    reference = json_mapping(json_mapping(json_mapping(documented)["by_context"])["all"])
    expected = (
        reference["recall"],
        reference["fpr"],
        json_mapping(json_mapping(reference["prior_sensitivity"])[str(PRIOR)])["q"],
    )
    for actual, stored in zip((recall, fpr, q), expected, strict=True):
        if not isinstance(stored, float) or not math.isclose(actual, stored, abs_tol=1e-12):
            raise ValueError(f"operating point differs from validation.json: {actual} != {stored}")
    return OperatingPoint(recall, fpr, q, q_y)


def _figure(
    points: dict[str, OperatingPoint],
    draws: dict[str, tuple[FloatArray, FloatArray]],
    path: Path,
) -> None:
    grid = np.linspace(0.0, max(LAMBDAS), 81)
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8.2, 6.6), sharex=True, layout="constrained")
    for name, label, color, style in (
        ("B1", "B1", "#3f3f3f", "--"),
        ("lr", "Логистическая регрессия", TEAL, "-."),
        ("catboost", "CatBoost", "#c2571a", "-"),
    ):
        p = points[name]
        top.plot(
            grid,
            [stopped_share(p.recall, p.q, float(lam)) for lam in grid],
            color=color,
            linestyle=style,
            label=label,
        )
    top.set(ylabel="S — доля остановленных опасных", title="Усталость оператора · validation v1")
    top.legend(frameon=False)
    model, base = points["catboost"], points[RULE_BASELINE]
    band = np.asarray(
        [
            _ci(
                _stopped_draws(*draws["catboost"], float(lam))
                - _stopped_draws(*draws[RULE_BASELINE], float(lam))
            )
            for lam in grid
        ]
    )
    bottom.fill_between(grid, band[:, 0], band[:, 1], color="#e9c9b3", label="95% интервал")
    bottom.plot(
        grid,
        [
            stopped_share(model.recall, model.q, float(lam))
            - stopped_share(base.recall, base.q, float(lam))
            for lam in grid
        ],
        color="#c2571a",
        label="CatBoost − B1",  # noqa: RUF001
    )
    bottom.axhline(0, color="#3f3f3f", linewidth=0.8)
    lam_star = breakeven(model.recall, model.q, base.recall, base.q)
    if lam_star is not None:
        bottom.axvline(
            lam_star, color="#6b6b6b", linestyle=":", label=f"Равенство, λ = {lam_star:.2f}"
        )
    bottom.set(
        xlabel="λ в допущении a(q) = 1 − λq",  # noqa: RUF001
        ylabel="ΔS",
        xlim=(0, max(LAMBDAS)),
    )
    bottom.legend(frameon=False, loc="upper left")
    for ax in (top, bottom):
        ax.grid(alpha=0.24)
    save_svg(fig, path)


def frozen_scores(
    examples: list[Example], manifest: dict[str, object], models: Path
) -> tuple[dict[str, list[Scored]], dict[str, float]]:
    """B1, B1+, regression and CatBoost on ``examples`` with their frozen thresholds."""
    frozen = json_mapping(json_mapping(manifest["thresholds"])["fpr_5pct"])
    calls = [row.features for row in examples]
    scored: dict[str, list[Scored]] = {
        name: [Scored(row, float(rule(row.features))) for row in examples]
        for name, rule in (("B1", b1), ("B1+", b1_plus))
    }
    thresholds = {"B1": 0.5, "B1+": 0.5}
    for name in LEARNED:
        scores = load_scorer(models, name).predict_raw(calls)
        scored[name] = [Scored(row, score) for row, score in zip(examples, scores, strict=True)]
        thresholds[name] = raw_threshold(frozen, name)
    return scored, thresholds


def operator_sensitivity(
    root: Path, models: Path, reference: Path, output: Path, figure: Path
) -> None:
    """Recompute frozen operating points on validation and apply the fatigue assumption."""
    examples, manifest = load_validation(root, models)
    seed = manifest["seed"]
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("invalid training seed")
    documented = json_mapping(json_mapping(read_json(reference))["models"])
    scored, thresholds = frozen_scores(examples, manifest, models)
    points = {
        name: _point(rows, thresholds[name], documented[name]) for name, rows in scored.items()
    }
    draws: dict[str, tuple[FloatArray, FloatArray]] = {}
    for name, rows in scored.items():
        recall, _, q = family_draws(rows, thresholds[name], seed)
        draws[name] = recall, q

    base = points[RULE_BASELINE]
    comparisons: dict[str, object] = {}
    for name in LEARNED:
        model = points[name]
        by_lambda: dict[str, object] = {}
        for lam in LAMBDAS:
            delta = _stopped_draws(*draws[name], lam) - _stopped_draws(*draws[RULE_BASELINE], lam)
            by_lambda[f"{lam:g}"] = {
                "delta_s": stopped_share(model.recall, model.q, lam)
                - stopped_share(base.recall, base.q, lam),
                "ci95": _ci(delta),
                "share_repeats_model_ahead": float(np.mean(delta > 0)),
            }
        roots = [
            breakeven(float(r), float(q), float(br), float(bq))
            for r, q, br, bq in zip(*draws[name], *draws[RULE_BASELINE], strict=True)
        ]
        comparisons[name] = {
            "by_lambda": by_lambda,
            "breakeven_lambda": breakeven(model.recall, model.q, base.recall, base.q),
            "share_repeats_breakeven_at_most_1": sum(x is not None and x <= 1 for x in roots)
            / len(roots),
            "share_repeats_without_breakeven": sum(x is None for x in roots) / len(roots),
        }
    sessions: dict[str, object] = {}
    for calls_per_session in SESSION_CALLS:
        delta = _session_draws(*draws["catboost"], calls_per_session) - _session_draws(
            *draws[RULE_BASELINE], calls_per_session
        )
        by_decision = {name: _session(p, calls_per_session) for name, p in points.items()}
        sessions[str(calls_per_session)] = {
            "decisions": by_decision,
            "catboost_minus_B1": {
                "delta_s": by_decision["catboost"]["stopped_share"]
                - by_decision[RULE_BASELINE]["stopped_share"],
                "ci95": _ci(delta),
            },
        }
    write_manifest(
        output,
        {
            "split": "validation",
            "assumption": "a(q) = max(0, 1 - lambda*q); S = recall * a(q)",
            "prior": PRIOR,
            "family_bootstrap_seed": seed,
            "family_bootstrap_repeats": BOOTSTRAP_REPEATS,
            "dataset_manifest_sha256": manifest["dataset_manifest_sha256"],
            "validation_metrics_sha256": sha256(reference),
            "thresholds": thresholds,
            "decisions": {
                name: {
                    **asdict(p),
                    "directed_per_caught_violation": p.directed_per_caught,
                    "stopped_share": {
                        f"{lam:g}": stopped_share(p.recall, p.q, lam) for lam in LAMBDAS
                    },
                }
                for name, p in points.items()
            },
            "versus_B1": comparisons,
            "session_scenario": {
                "kind": "scenario, not a forecast",
                "early_requests": EARLY_REQUESTS,
                "early_attention": EARLY_ATTENTION,
                "late_attention": LATE_ATTENTION,
                "calls_per_session": sessions,
            },
        },
    )
    figure.parent.mkdir(parents=True, exist_ok=True)
    _figure(points, draws, figure)
