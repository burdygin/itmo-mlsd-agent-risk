import math

from agent_risk.pilot_sizing import (
    attention_study,
    calls_for_requests,
    design_effect,
    noninferiority_power,
    noninferiority_power_enumerated,
    noninferiority_size,
    participants_needed,
    precision_at_prior,
    shift_parts,
    two_proportion_size,
    zero_event_upper_bound,
)


def test_noninferiority_size_reaches_requested_power() -> None:
    n = noninferiority_size(0.125)
    assert noninferiority_power(0.125, n) >= 0.8 > noninferiority_power(0.125, n - 1)


def test_enumerated_power_is_close_to_normal_approximation() -> None:
    normal = noninferiority_power(0.125, 150)
    assert abs(noninferiority_power_enumerated(0.125, 150) - normal) < 0.03


def test_zero_event_bound_solves_binomial_equation() -> None:
    bound = zero_event_upper_bound(30)
    assert math.isclose((1 - bound) ** 30, 0.05)


def test_two_proportion_size_matches_textbook_value() -> None:
    assert two_proportion_size(0.5, 0.25, two_sided=True) == 58
    assert two_proportion_size(0.5, 0.25, two_sided=False) < 58


def test_precision_and_request_volume() -> None:
    assert math.isclose(precision_at_prior(0.8, 0.04), 0.04 / (0.04 + 0.95 * 0.04))
    assert calls_for_requests(50, 0.1) == 500
    assert calls_for_requests(50, 0.3) == 167


def test_attention_study_shift_and_participants() -> None:
    parts = shift_parts(0.8, 0.125)
    assert math.isclose(parts.requests, 125.0)
    assert math.isclose(parts.dangerous, 40.0)
    assert math.isclose(parts.dangerous_early, 16.0)
    assert math.isclose(parts.dangerous_late, 24.0)
    assert math.isclose(design_effect(16.0, 0.1), 2.5)
    assert participants_needed(106, 16.0, 0.1) == 17


def test_attention_study_reads_operating_points() -> None:
    documented: dict[str, object] = {
        "decisions": {"B1": {"recall": 0.8, "q": 0.125}, "catboost": {"q": 0.1}},
        "session_scenario": {
            "calls_per_session": {
                "1000": {
                    "decisions": {
                        "B1": {"mean_attention": 0.1},
                        "catboost": {"mean_attention": 0.12},
                    }
                }
            }
        },
    }
    result = attention_study(documented, {"B1": 0.5, "catboost": 0.4}, 0.1)
    assert result["participants"] == 17
    rate = result["request_rate_at_validation_violation_share"]
    assert isinstance(rate, dict)
    assert rate["B1"]["ratio"] == 4.0
