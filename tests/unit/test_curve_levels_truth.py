"""Independent population risks and level efficiency bounds for the held Wave A plans.

Propagate uncensored survivor mass forward. Recover the cost of censoring by conditioning
the final event indicator on each prefix, without the owner's backwards regressions or
enumeration of observed influence curves.
"""

from __future__ import annotations

from itertools import product
from math import exp, sqrt

import numpy as np
import pytest

from tests.studies import point_survival_common as common
from tests.studies import point_survival_curve_properties as curve
from tests.studies import point_survival_properties as mean
from tests.studies.curve_levels import WAVE_A
from tests.studies.evidence.inference import standardized_bias_verdict

_STRATA = tuple(product(range(2), range(4)))
_OWNERS = {
    "survival": mean.TRUTHS["weighted_t5"],
    "three_arm": mean.TRUTHS["three_arm_t3"],
    "three_arm_s3": curve.THREE_ARM_TRUTH,
}


def _hazard(t: int, a: int, x: int, y: int, current: int) -> float:
    logit = -2.3 + 0.08 * (t - 1) + (0, -0.45, -0.2)[a] + 0.35 * x + 0.15 * y + 0.5 * current
    return 1 / (1 + exp(-logit))


def _conditional(
    x: int, y: int, a: int, k: int, evolving: bool, *, forget_previous: bool = False
) -> tuple[float, float]:
    """Risk and residual variance given W and held A. Each key contains L through t."""
    survivors = {(): 1.0}
    retention = {(): 1.0}
    at_risk: dict[tuple[int, ...], float] = {}
    risk = 0.0
    for t in range(1, k + 1):
        following = {}
        for history, mass in survivors.items():
            if evolving and t > 1:
                lag = 0 if forget_previous else history[-1]
                p = 1 / (1 + exp(0.5 - 0.6 * x + 0.5 * (a > 0) - 0.8 * lag))
                branches = ((0, 1 - p), (1, p))
            else:
                branches = ((0, 1.0),)
            for current, share in branches:
                prefix = (*history, current)
                at_risk[prefix] = mass * share
                drop = 0.03 + 0.02 * (a > 0) + 0.02 * x + 0.01 * y + 0.02 * current
                retention[prefix] = retention[history] * (1 - drop if t > 1 else 1)
                events = mass * share * _hazard(t, a, x, y, current)
                assert 0 < events < at_risk[prefix]
                risk += events
                following[prefix] = at_risk[prefix] - events
        survivors = following
        assert risk + sum(survivors.values()) == pytest.approx(1, abs=1e-14)

    # Without dropout the residual variance is Bernoulli. Each rise in inverse retention
    # inflates the sum of all remaining orthogonal innovation variances, i.e. the variance
    # of the endpoint given that prefix, just before the current event.
    inflation = 0.0
    for prefix, mass in at_risk.items():
        live = sum(s for path, s in survivors.items() if path[: len(prefix)] == prefix)
        survival = live / mass
        delta = 1 / retention[prefix] - 1 / retention[prefix[:-1]]
        inflation += mass * survival * (1 - survival) * delta
    assert (inflation > 0) == (k > 1)
    return risk, risk * (1 - risk) + inflation


def _level(law: str, plan: str, k: int, *, forget_previous: bool = False) -> tuple[float, float]:
    """Mix held arms within stratum before centering. Square the normalized EIF weights."""
    components = []
    for x, y in _STRATA:
        if law == "survival":
            g1 = 0.3 + 0.15 * x + 0.075 * y
            g = (1 - g1, g1)
            weight = (1 + x / 2) / 1.25
        else:
            g = (0.5 - 0.1 * x - 0.04 * y, 0.25 + 0.1 * x, 0.25 + 0.04 * y)
            weight = 1.0
        if plan == "policy":
            pi = (0.25, 0.25 + x / 4, 0.5 - x / 4)
        else:
            arm = x if plan == "rule" else int(plan.removeprefix("arm"))
            pi = tuple(float(a == arm) for a in range(len(g)))
        assert sum(pi) == 1
        risk = variance = 0.0
        for a, prob in enumerate(pi):
            if prob:
                q, v = _conditional(x, y, a, k, law == "three_arm", forget_previous=forget_previous)
                risk += prob * q
                variance += prob**2 / g[a] * v
        components.append((weight, risk, variance))
    truth = sum(w * q for w, q, _ in components) / 8
    bound = sum(w**2 * ((q - truth) ** 2 + v) for w, q, v in components) / 8
    return truth, sqrt(bound)


@pytest.mark.parametrize(
    ("law", "plans", "last"),
    [
        ("survival", ("arm0", "arm1"), 5),
        ("three_arm", ("arm0", "arm1", "arm2"), 3),
        ("three_arm_s3", ("arm0", "rule", "policy"), 3),
    ],
)
def test_forward_mass_matches_owner_at_each_visit(law, plans, last):
    for plan in plans:
        previous = 0.0
        for k in range(1, last + 1):
            truth, _ = _level(law, plan, k)
            assert previous < truth < 1
            assert truth == pytest.approx(_OWNERS[law][f"risk_regimen[{plan} @ t={k}]"], abs=1e-13)
            previous = truth


@pytest.mark.parametrize("arm", [0, 1])
def test_normalized_weight_and_rescaling(arm):
    assign = common.static(arm, (0, 1))
    scaled = common.SURVIVAL.truth_curve(assign, weight=lambda x, y: 7 * (1 + x / 2))
    for k in range(1, 6):
        risk, _ = _level("survival", f"arm{arm}", k)
        assert scaled[k - 1, 0] == pytest.approx(risk, abs=1e-13)
        strata = [(x, _conditional(x, y, arm, k, False)[0]) for x, y in _STRATA]
        plain = sum(q for _, q in strata) / 8
        unnormalized = sum((1 + x / 2) * q for x, q in strata) / 8
        assert plain < risk < unnormalized


def test_evolving_history_and_held_policy_matter():
    for plan in ("arm0", "arm1", "arm2"):
        for k in (1, 2, 3):
            full, _ = _level("three_arm", plan, k)
            forgotten, _ = _level("three_arm", plan, k, forget_previous=True)
            if k < 3:
                assert full == forgotten
            else:
                assert full > forgotten
            without_l, _ = _level("three_arm_s3", plan, k)
            assert (full > without_l) == (k > 1)

    # Redrawing the arm averages the hazards separately at every visit.
    live = dict.fromkeys(_STRATA, 1 / 8)
    for t in (1, 2, 3):
        for x, y in _STRATA:
            pi = (0.25, 0.25 + x / 4, 0.5 - x / 4)
            live[x, y] *= 1 - sum(p * _hazard(t, a, x, y, 0) for a, p in enumerate(pi))
        held, _ = _level("three_arm_s3", "policy", t)
        redrawn = 1 - sum(live.values())
        if t == 1:
            assert redrawn == pytest.approx(held, abs=1e-14)
        else:
            assert redrawn > held


def test_rule_reversal_and_late_risk_set():
    # W1 and hazard are associated, so flipping the rule changes the marginal risk even
    # though the arm frequencies stay the same. Counting only survivors also loses events.
    rule, _ = _level("three_arm_s3", "rule", 1)
    reversed_rule = sum(_hazard(1, 1 - x, x, y, 0) for x, y in _STRATA) / 8
    hazards = [_hazard(1, x, x, y, 0) for x, y in _STRATA]
    late = sum((1 - h) * h for h in hazards) / 8
    assert late < rule < reversed_rule


def test_common_bias_is_invisible_to_the_difference():
    risks = np.array([_level("survival", plan, 5)[0] for plan in ("arm0", "arm1")])
    assert risks[1] < risks[0]
    # Balanced deterministic errors with nondegenerate spread on each level and difference.
    estimates = risks + 0.01 * np.tile(list(product((-1, 1), repeat=2)), (64, 1))
    shifted = estimates + 0.01
    np.testing.assert_allclose(shifted[:, 1] - shifted[:, 0], estimates[:, 1] - estimates[:, 0])
    for errors in (estimates - risks, shifted - risks):
        difference = errors[:, 1] - errors[:, 0]
        assert standardized_bias_verdict(difference, margin=0.25, confidence_level=0.99).equivalent
    for error in (shifted - risks).T:
        verdict = standardized_bias_verdict(error, margin=0.25, confidence_level=0.99)
        assert not verdict.equivalent
        assert verdict.interval.low > verdict.margin


@pytest.mark.parametrize("design", WAVE_A, ids=lambda design: design.slug)
def test_level_truth_and_root_n_sd(design):
    for level in design.levels:
        truth, sd = _level(design.law, level.plan, level.visit)
        assert level.truth == pytest.approx(truth, abs=1e-13), level.name
        assert level.efficiency_sd == pytest.approx(sd, abs=1e-12), level.name
