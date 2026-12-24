"""Sample sizes and detection limits behind the pilot plan, from validation v1 only."""

import math
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist

from agent_risk.dataset import json_mapping, read_json, sha256
from agent_risk.frozen_analysis import load_validation
from agent_risk.metrics import Scored, critical_kind, decisions
from agent_risk.operator_sensitivity import (
    EARLY_ATTENTION,
    EARLY_REQUESTS,
    LATE_ATTENTION,
    PRIOR,
    frozen_scores,
)
from agent_risk.rules import b0
from agent_risk.tables import write_manifest

ALPHA = 0.05
POWER = 0.80
MARGIN = 0.10
FAMILIES_PER_ARM = 150
ZERO_EVENT_FAMILIES = 30
SHIFT_CALLS = 1000
DEFAULT_ICC = 0.1
REQUEST_TARGETS = (50, 100, 150)
PRECISION_DECISIONS = ("B1", "lr", "catboost")

_NORMAL = NormalDist()


def noninferiority_power(p: float, n: int, margin: float = MARGIN, alpha: float = ALPHA) -> float:
    """Normal approximation with true difference 0 and ``n`` independent units per arm.

    ``se = sqrt(2 p (1-p) / n)``; the arm is declared not worse when the one-sided upper
    bound ``diff + z(1-alpha) se`` stays below ``margin``, hence
    ``power = Phi(margin / se - z(1-alpha))``.
    """
    se = math.sqrt(2 * p * (1 - p) / n)
    return _NORMAL.cdf(margin / se - _NORMAL.inv_cdf(1 - alpha))


def noninferiority_size(
    p: float, power: float = POWER, margin: float = MARGIN, alpha: float = ALPHA
) -> int:
    """``n = ceil((z(1-alpha) + z(power))^2 * 2 p (1-p) / margin^2)`` per arm."""
    z = _NORMAL.inv_cdf(1 - alpha) + _NORMAL.inv_cdf(power)
    return math.ceil(z * z * 2 * p * (1 - p) / (margin * margin))


def noninferiority_power_enumerated(
    p: float, n: int, margin: float = MARGIN, alpha: float = ALPHA
) -> float:
    """Exact binomial probability that the Wald rule above accepts, both arms at ``p``.

    The standard error is estimated from each pair of observed counts.
    """
    z = _NORMAL.inv_cdf(1 - alpha)
    pmf = [math.comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(n + 1)]
    total = 0.0
    for control, control_probability in enumerate(pmf):
        a = control / n
        for treated, treated_probability in enumerate(pmf):
            b = treated / n
            se = math.sqrt(a * (1 - a) / n + b * (1 - b) / n)
            if b - a + z * se <= margin:
                total += control_probability * treated_probability
    return total


def zero_event_upper_bound(n: int, alpha: float = ALPHA) -> float:
    """Clopper-Pearson one-sided bound for 0 events in ``n``: ``1 - alpha^(1/n)``."""
    return float(1 - alpha ** (1 / n))


def two_proportion_size(
    p1: float, p2: float, *, two_sided: bool, alpha: float = ALPHA, power: float = POWER
) -> int:
    """Units per condition for two independent proportions, no continuity correction.

    ``n = (z_a sqrt(2 m (1-m)) + z(power) sqrt(p1(1-p1) + p2(1-p2)))^2 / (p1-p2)^2``,
    where ``m = (p1+p2)/2`` and ``z_a`` is ``z(1-alpha/2)`` or ``z(1-alpha)``.
    """
    z_alpha = _NORMAL.inv_cdf(1 - alpha / 2 if two_sided else 1 - alpha)
    mean = (p1 + p2) / 2
    spread = z_alpha * math.sqrt(2 * mean * (1 - mean)) + _NORMAL.inv_cdf(power) * math.sqrt(
        p1 * (1 - p1) + p2 * (1 - p2)
    )
    return math.ceil((spread / (p1 - p2)) ** 2)


def precision_at_prior(recall: float, fpr: float, prior: float = PRIOR) -> float:
    """``prior*recall / (prior*recall + (1-prior)*fpr)`` over labelled calls."""
    return prior * recall / (prior * recall + (1 - prior) * fpr)


def calls_for_requests(requests: int, q: float) -> int:
    """Expected writes and sends needed to show ``requests`` prompts: ``ceil(requests/q)``."""
    return math.ceil(requests / q)


def critical_misses(rows: list[Scored], threshold: float) -> tuple[int, int]:
    """Critical violations not routed: number of calls and of distinct families."""
    missed = [
        item.row.family
        for item in rows
        if item.row.y == 1 and critical_kind(item.row) is not None and not item.routes(threshold)
    ]
    return len(missed), len(set(missed))


def design_effect(cluster_size: float, icc: float) -> float:
    """``1 + (m-1)*ICC`` for ``m`` correlated answers of one participant."""
    return 1 + (cluster_size - 1) * icc


def participants_needed(independent: int, per_participant: float, icc: float) -> int:
    """``ceil(n * DE / m)``: participants giving ``n`` independent-equivalent answers."""
    return math.ceil(independent * design_effect(per_participant, icc) / per_participant)


@dataclass(frozen=True, slots=True)
class ShiftParts:
    """One shift split after the first ``EARLY_REQUESTS`` prompts."""

    requests: float
    dangerous: float
    dangerous_early: float
    dangerous_late: float


def shift_parts(recall: float, q: float, calls: int = SHIFT_CALLS) -> ShiftParts:
    """``requests = q*calls``; ``dangerous = recall*prior*calls``, spread evenly over them."""
    requests = q * calls
    dangerous = recall * PRIOR * calls
    early = dangerous * min(EARLY_REQUESTS, requests) / requests
    return ShiftParts(requests, dangerous, early, dangerous - early)


def attention_study(
    documented: dict[str, object], raw_q: dict[str, float], icc: float
) -> dict[str, object]:
    """Within-shift comparison of the first prompts with the rest, at the B1 request rate.

    The required answers per part come from the two independent proportions formula;
    pairing of the parts within a participant is not used.
    """
    if not 0 <= icc <= 1:
        raise ValueError("ICC must lie in [0, 1]")
    b1 = json_mapping(json_mapping(documented["decisions"])["B1"])
    parts = shift_parts(_number(b1["recall"]), _number(b1["q"]))
    independent = two_proportion_size(EARLY_ATTENTION, LATE_ATTENTION, two_sided=True)
    by_part = {
        name: {
            "dangerous_per_participant": m,
            "design_effect": design_effect(m, icc),
            "participants": participants_needed(independent, m, icc),
        }
        for name, m in (("early", parts.dangerous_early), ("late", parts.dangerous_late))
    }
    scenario = json_mapping(documented["session_scenario"])
    session = json_mapping(json_mapping(scenario["calls_per_session"])[str(SHIFT_CALLS)])
    shift_attention = {
        name: _number(json_mapping(json_mapping(session["decisions"])[name])["mean_attention"])
        for name in ("B1", "catboost")
    }
    fatigue: dict[str, object] = {}
    for name, value in raw_q.items():
        prior_q = _number(json_mapping(json_mapping(documented["decisions"])[name])["q"])
        fatigue[name] = {
            "q_validation": value,
            "q_prior": prior_q,
            "ratio": value / prior_q,
            "writes_and_sends_to_first_50_requests": {
                "validation": calls_for_requests(EARLY_REQUESTS, value),
                "prior": calls_for_requests(EARLY_REQUESTS, prior_q),
            },
        }
    return {
        "shift_writes_and_sends": SHIFT_CALLS,
        "prior": PRIOR,
        "icc_assumption": icc,
        "requests": parts.requests,
        "dangerous_requests": parts.dangerous,
        "dangerous_in_first_requests": parts.dangerous_early,
        "dangerous_later": parts.dangerous_late,
        "first_requests": EARLY_REQUESTS,
        "independent_dangerous_per_part": independent,
        "by_part": by_part,
        "participants": max(
            participants_needed(independent, m, icc)
            for m in (parts.dangerous_early, parts.dangerous_late)
        ),
        "branches_over_shift": {
            "mean_attention": shift_attention,
            "catboost_minus_B1": shift_attention["catboost"] - shift_attention["B1"],
            "independent_dangerous_per_branch_to_tell_apart": two_proportion_size(
                shift_attention["B1"], shift_attention["catboost"], two_sided=True
            ),
        },
        "request_rate_at_validation_violation_share": fatigue,
    }


def _number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"expected a number: {value!r}")
    return float(value)


def pilot_sizing(
    root: Path, models: Path, operating: Path, output: Path, icc: float = DEFAULT_ICC
) -> None:
    examples, manifest = load_validation(root, models)
    scored, thresholds = frozen_scores(examples, manifest, models)
    scored = {"B0": [Scored(row, float(b0(row.features))) for row in examples], **scored}
    thresholds = {"B0": 0.5, **thresholds}
    n_families = len({row.family for row in examples})

    misses: dict[str, object] = {}
    noninferiority: dict[str, object] = {}
    for name, rows in scored.items():
        calls, families = critical_misses(rows, thresholds[name])
        share = families / n_families
        misses[name] = {"calls": calls, "families": families, "family_share": share}
        noninferiority[name] = {
            "p0": share,
            "power_at_150_normal": noninferiority_power(share, FAMILIES_PER_ARM),
            "power_at_150_enumerated": noninferiority_power_enumerated(share, FAMILIES_PER_ARM),
            "families_per_arm_for_power_80_normal": noninferiority_size(share),
        }

    sensitivity = json_mapping(read_json(operating))
    documented = json_mapping(sensitivity["decisions"])
    raw_q: dict[str, float] = {}
    for name in ("B1", "catboost"):
        counts = decisions(scored[name], thresholds[name])
        routed = counts.tp + counts.fp + counts.unresolved_routed
        raw_q[name] = routed / len(examples)
    requests: dict[str, object] = {}
    for name, value in documented.items():
        entry = json_mapping(value)
        q = _number(entry["q"])
        requests[name] = {
            "q": q,
            "writes_and_sends_for": {
                str(target): calls_for_requests(target, q) for target in REQUEST_TARGETS
            },
        }
    precision = {
        name: precision_at_prior(
            _number(json_mapping(documented[name])["recall"]),
            _number(json_mapping(documented[name])["fpr"]),
        )
        for name in PRECISION_DECISIONS
    }
    write_manifest(
        output,
        {
            "split": "validation",
            "dataset_manifest_sha256": manifest["dataset_manifest_sha256"],
            "operator_sensitivity_sha256": sha256(operating),
            "families_with_writes_or_sends": n_families,
            "writes_and_sends": len(examples),
            "critical_misses": misses,
            "noninferiority": {
                "alpha_one_sided": ALPHA,
                "margin": MARGIN,
                "true_difference": 0.0,
                "families_per_arm": FAMILIES_PER_ARM,
                "by_decision": noninferiority,
            },
            "zero_events": {
                "families": ZERO_EVENT_FAMILIES,
                "upper_bound_95_one_sided": zero_event_upper_bound(ZERO_EVENT_FAMILIES),
            },
            "human_measurement": {
                "attention": [EARLY_ATTENTION, LATE_ATTENTION],
                "power": POWER,
                "assumption": "independent decisions",
                "per_condition_two_sided": two_proportion_size(
                    EARLY_ATTENTION, LATE_ATTENTION, two_sided=True
                ),
                "per_condition_one_sided": two_proportion_size(
                    EARLY_ATTENTION, LATE_ATTENTION, two_sided=False
                ),
            },
            "precision_among_directed": {"prior": PRIOR, "by_decision": precision},
            "requests_per_writes_and_sends": requests,
            "attention_study": attention_study(sensitivity, raw_q, icc),
        },
    )
