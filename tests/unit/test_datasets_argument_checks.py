"""Argument checks of the dataset generators and truth functions (audit row X183).

Each bad input refuses with a ``ValueError`` that names the argument, before any draw; the
exact-truth fixes of finding F7 are pinned against independent quadrature.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import norm

import cleverly.datasets as datasets
from cleverly.datasets import (
    ShiftDGP,
    competing_rule_truth,
    competing_truth,
    longitudinal_rule_truth,
    longitudinal_truth,
    make_biased_sample,
    make_point_survival,
    make_shift_dose,
    make_two_decision_rules,
    offers_truth,
    point_survival_truth,
    pricing_truth,
    survival_truth,
    synthetic,
    team_readmission_truth,
)
from cleverly.datasets.synthetic import shift_dgp

# Generators whose first argument is the sample size ``n``.
_SIZED = [
    *sorted(
        name
        for name in dir(datasets)
        if name.startswith("make_") and name not in {"make_team_readmission", "make_biased_sample"}
    ),
    "navigation_data",
]


@pytest.mark.parametrize("name", _SIZED)
@pytest.mark.parametrize("bad", [0, -5, 2.5, True, "100"])
def test_generators_refuse_a_bad_size(name: str, bad: object) -> None:
    with pytest.raises(ValueError, match="n must be a positive integer"):
        getattr(datasets, name)(bad, seed=1)


@pytest.mark.parametrize(
    ("call", "argument"),
    [
        (lambda: datasets.make_team_readmission(0, 10, seed=1), "n_teams"),
        (lambda: datasets.make_team_readmission(10, 0, seed=1), "team_size"),
        (lambda: make_biased_sample(0, seed=1), "n_population"),
    ],
)
def test_other_size_arguments_refuse(call, argument: str) -> None:
    with pytest.raises(ValueError, match=f"{argument} must be a positive integer"):
        call()


@pytest.mark.parametrize(
    "name",
    ["make_clustered", "make_longitudinal", "make_longitudinal_survival", "make_point_survival"],
)
@pytest.mark.parametrize("bad", [1, 0, 2.5, True])
def test_generators_refuse_a_bad_cluster_size(name: str, bad: object) -> None:
    with pytest.raises(ValueError, match="cluster_size must be an integer >= 2"):
        getattr(datasets, name)(100, seed=1, cluster_size=bad)


@pytest.mark.parametrize(
    ("name", "argument"),
    [
        ("make_linear_ate", "effect"),
        ("make_heterogeneous", "slope"),
        ("make_weak_overlap", "strength"),
        ("make_instrument", "instrument_strength"),
        ("make_missing_outcome", "strength"),
        ("make_cde", "intermediate_value"),
    ],
)
@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_generators_refuse_a_non_finite_parameter(name: str, argument: str, bad: float) -> None:
    with pytest.raises(ValueError, match=f"{argument} must be a finite number"):
        getattr(datasets, name)(100, seed=1, **{argument: bad})


@pytest.mark.parametrize(
    ("options", "argument"),
    [
        ({"arms": 4}, "arms"),
        ({"causes": 3}, "causes"),
        ({"n_times": 0}, "n_times"),
        ({"dose": "continuous"}, "dose"),
        ({"grid": (1.0, 2.0)}, "grid"),
        ({"grid": (1.0, 1.0, 2.0, 3.0), "n_times": 4}, "grid"),
        ({"grid": (0.0, 1.0, 2.0, 3.0), "n_times": 4}, "grid"),
    ],
)
def test_point_survival_refuses_an_option_outside_its_set(options: dict, argument: str) -> None:
    with pytest.raises(ValueError, match=f"^{argument} must"):
        make_point_survival(100, seed=1, **options)
    with pytest.raises(ValueError, match=f"^{argument} must"):
        point_survival_truth(lambda arm, time: (1.0, 0.0), **options)


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda: longitudinal_truth(1.5, 0.0), "a1 must be a probability"),
        (lambda: longitudinal_truth(0.0, -0.1), "a2 must be a probability"),
        (lambda: longitudinal_truth(1.0, 1.0, nodes=0), "nodes must be an integer >= 1"),
        (lambda: survival_truth(0.5, 2.0, 2), "a2 must be a probability"),
        (lambda: competing_truth(math.nan, 0.0, "relapse", 2), "a1 must be a probability"),
        (lambda: longitudinal_rule_truth(2.0, lambda h: 1), "a1 must be a probability"),
        (lambda: longitudinal_rule_truth(1.0, lambda h: 1, panel=0), "panel must be an integer"),
        (lambda: competing_rule_truth(1.0, lambda h: 1, "relapse", 2, nodes=0), "nodes must be"),
        (lambda: team_readmission_truth(1.2, 0.0), "offer must be a probability"),
        (lambda: team_readmission_truth(0.0, 0.0, nodes=0), "nodes must be an integer"),
        (lambda: offers_truth(nodes=0), "nodes must be an integer >= 1"),
        (lambda: pricing_truth(nodes=(0, 24)), r"nodes\[0\] must be an integer"),
        (lambda: pricing_truth(factors=(0.9,)), "factor above 1"),
    ],
)
def test_truth_functions_refuse_bad_arguments(call, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        call()


def test_shift_truth_refuses_empty_or_repeated_policy_names() -> None:
    law = shift_dgp()
    assert isinstance(law, ShiftDGP)
    with pytest.raises(ValueError, match="policies"):
        law.truth(())
    with pytest.raises(ValueError, match="distinct names"):
        law.truth(((0.5, None, "up"), (1.0, None, "up")))


def test_biased_sample_keys_describe_the_returned_rows() -> None:
    frame, truth = make_biased_sample(2000, seed=1)
    assert truth["sample_ate"] == truth["ate_selected"]
    assert truth["n_selected"] == len(frame)
    assert truth["sample_ate"] != pytest.approx(truth["ate"], abs=1e-3)


def test_two_decision_navigation_cutoffs_match_independent_quadrature() -> None:
    # References: brentq on the gap integrated by scipy quad (audit probe p65).
    _, truth = make_two_decision_rules(50, seed=1)
    assert truth["navigation_cutoff_with_others"] == pytest.approx(0.23430305, abs=2e-8)
    assert truth["navigation_cutoff_alone"] == pytest.approx(0.32500161, abs=2e-8)


def test_capped_shift_truth_matches_the_closed_form() -> None:
    # The default law: the natural dose is N(2, 1.58) at the marginal, and the outcome's
    # dose part makes Q(a + 0.5) - Q(a) = 0.25 (a + 1.25); a capped unit (a > 4.5) stays.
    _, truth = make_shift_dose(50, seed=1)
    scale = math.sqrt(1.58)
    gain = lambda a: norm.pdf(a, 2.0, scale) * 0.25 * (a + 1.25)  # noqa: E731
    capped, _ = quad(gain, -np.inf, 4.5, epsabs=1e-13, epsrel=1e-13)
    assert truth["ate_policy[+0.5 vs natural course]"] == pytest.approx(capped, abs=2e-5)


def test_the_clustered_law_refuses_no_clusters() -> None:
    with pytest.raises(ValueError, match="cluster_size must be an integer >= 2; got None"):
        datasets.make_clustered(100, seed=1, cluster_size=None)


@pytest.mark.parametrize("bad", [math.nan, math.inf])
@pytest.mark.parametrize(
    ("call", "argument"),
    [
        (lambda bad: synthetic.multi_arm_dgp(effect=bad), "effect"),
        (lambda bad: synthetic.nonlinear_bounded_dgp(concentration=bad), "concentration"),
        (lambda bad: synthetic.missing_outcome_bounded_dgp(concentration=bad), "concentration"),
        (lambda bad: synthetic.biased_sampling_dgp(heterogeneity=bad), "heterogeneity"),
        (lambda bad: shift_dgp(curvature=bad), "curvature"),
        (
            lambda bad: make_shift_dose(100, seed=1, policies=((bad, None, "up"),)),
            "delta of policy",
        ),
        (lambda bad: make_shift_dose(100, seed=1, policies=((0.5, bad, "up"),)), "cap of policy"),
    ],
)
def test_more_parameters_refuse_non_finite_values(call, argument: str, bad: float) -> None:
    with pytest.raises(ValueError, match=f"{argument}.* must be a finite number"):
        call(bad)


@pytest.mark.parametrize("bad", [math.nan, math.inf, 0.0])
def test_contact_schedule_tilts_refuse_non_finite_factors(bad: float) -> None:
    with pytest.raises(ValueError, match="every odds factor must be finite and positive"):
        datasets.make_contact_schedules(100, seed=1, tilts={"high": {"high": bad}})
