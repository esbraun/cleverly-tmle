"""Registered evidence for the standard error of the omitted-variable bound.

The subject is not an estimator of a causal parameter but the one-sided limits of the
bias-adjusted bounds of Chernozhukov, Cinelli, Newey, Sharma and Syrgkanis (2026), Theorem 4.
Each bound is read as an estimate of a known population value, with the standard error of its
own influence curve, checked against the reported limit, so the shared schema and the shared
verdicts apply unchanged.

The law is :func:`cleverly.datasets.make_linear_ate`: four standard normal covariates, a
treatment mechanism ``expit(0.3 W1 - 0.2 W2 + 0.1 W3)``, a standard normal outcome noise and a
constant effect of 1.5.  Both nuisances are correctly specified main-effects GLMs.  Every truth
is a closed form: ``E[g / (1 - g)] = E[exp(eta)] = exp(0.07)`` for the linear index ``eta`` with
variance 0.14, and ``P(A = 1) = 1/2`` by symmetry, so ``nu^2`` is ``4 exp(0.07)`` for the ATT and
the ATC and ``2 + 2 exp(0.07)`` for the ATE, and ``sigma^2 = 1``.

The RM22 plan in ``docs/roadmap.md`` at ``4ce96cda`` declared this study, its margins, its budget and its
red-cell route before any run.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly.datasets import make_linear_ate
from cleverly.estimators import TMLE
from cleverly.inference import interval_reference
from cleverly.inference.cluster import influence_variance
from cleverly.sensitivity import omitted_variable as omitted_variable_module
from tests.parallel import STUDY_JOBS
from tests.studies.evidence import replication
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS
from tests.studies.evidence.seeds import draw_replicate, replicate_seed

PRIMARY_REPLICATES = 10_000
PRIMARY_N = 1_000
SEED = 20262201
RESAMPLING_SEED = 20262202

#: The large strength of the RM22 contract.  At the default 0.03 the share term moves no
#: standard-error ratio by 0.001, so the default strength could not show the correction.
CF_Y = 0.5
CF_D = 0.3
RHO = 1.0

#: The estimands the fit reports, and the two ends of each bound.
FITTED = ("att", "atc", "ate")
ENDS = ("lower", "upper")

#: The primary estimands, one per bound end: ``att_lower`` ... ``ate_upper``.
BOUNDS = tuple(f"{name}_{end}" for name in FITTED for end in ENDS)

SCENARIOS = {"linear": BOUNDS}

#: The two-sided 95% multiplier of each row's interval.
TWO_SIDED = float(stats.norm.ppf(0.975))

#: The variance of the linear index of the treatment mechanism, ``0.3^2 + 0.2^2 + 0.1^2``.
INDEX_VARIANCE = 0.14

PROPERTY_CELLS = {
    "interval_calibration": (
        *(f"{bound}__correctly_specified" for bound in BOUNDS),
        "att_lower__inflated_se_control",
        "att_upper__inflated_se_control",
    ),
}

STUDY = StudyRecord(
    name="omitted-variable bound standard error",
    slug="omitted-variable-bound-se",
    artifacts=ROOT / "tests" / "canonical" / "omitted_variable_bound",
    document="docs/technical-reference/method-evidence/omitted-variable-bound-standard-error.md",
    anchor="omitted-variable-bound-standard-error",
    scenarios=SCENARIOS,
    replicates=PRIMARY_REPLICATES,
    n=PRIMARY_N,
    seed=SEED,
    resampling_seed=RESAMPLING_SEED,
    margins=Margins(),
    implementation="cleverly-omitted-variable-bound",
    reference=None,
    failure_bound={"cleverly-omitted-variable-bound": 0.01},
    modules=(
        "tests/studies/omitted_variable_bound.py",
        "tests/studies/omitted_variable_bound_properties.py",
        "tests/studies/evidence/properties.py",
        "tests/studies/evidence/property_verdicts.py",
        "tests/studies/evidence/schema.py",
        "tests/studies/evidence/seeds.py",
    ),
    runner_module="tests.studies.omitted_variable_bound",
    properties_module="tests.studies.omitted_variable_bound_properties",
    property_cells=PROPERTY_CELLS,
    publication_policy="reporting",
)

CONFIGURATION = {
    "law": "make_linear_ate(n=1000): W ~ N(0, I_4), g = expit(0.3 W1 - 0.2 W2 + 0.1 W3), "
    "Y = 1.5 A + linear(W) + N(0, 1)",
    "fit": "in-sample TMLE, LinearRegression outcome, unpenalized main-effects "
    "LogisticRegression treatment, simultaneous=False, estimands ate, att and atc",
    "nu2_estimator": "auto, which resolves to doubly_robust",
    "strength": {"cf_y": CF_Y, "cf_d": CF_D, "rho": RHO},
    "primary_row": "estimate = the bound; std_error = the influence standard error of the "
    "bound's own curve, which reproduces the reported one-sided limit under the estimate's "
    "interval rule; interval = estimate +/- 1.959964 std_error",
    "control": "the same fits, with the standard error from the curve of nu^2 without the "
    "conditioning-share term, which is the curve before RM22",
    "truth": "closed form: nu2 = 4 exp(0.07) for att and atc, 2 + 2 exp(0.07) for ate, "
    "sigma2 = 1, effect 1.5",
}


def truths() -> dict[str, float]:
    """The six population bounds, in closed form."""
    strength = math.sqrt(CF_Y * CF_D / (1.0 - CF_D)) * abs(RHO)
    odds = math.exp(INDEX_VARIANCE / 2.0)
    nu2 = {"att": 4.0 * odds, "atc": 4.0 * odds, "ate": 2.0 + 2.0 * odds}
    effect = 1.5
    values: dict[str, float] = {}
    for name in FITTED:
        bias = strength * math.sqrt(1.0 * nu2[name])
        values[f"{name}_lower"] = effect - bias
        values[f"{name}_upper"] = effect + bias
    return values


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """Draw one sample from an explicit seed for the published-seed audit."""
    if scenario != "linear":
        raise KeyError(f"{STUDY.slug} has no scenario {scenario!r}")
    frame, _ = make_linear_ate(n=n, seed=seed)
    return frame, truths()


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """Draw one replication from this study's declared seed."""
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def _unpenalized_logistic() -> LogisticRegression:
    return LogisticRegression(C=1e6, max_iter=2000, solver="lbfgs")


def fit(frame: pd.DataFrame) -> Any:
    """The declared in-sample TMLE with correctly specified GLMs.

    No warning is suppressed.  The declared fit raises none on this law, so a warning that a
    later package raises reaches the regeneration log instead of vanishing.
    """
    return (
        TMLE(
            outcome_learner=LinearRegression(),
            treatment_learner=_unpenalized_logistic(),
            cross_fit=False,
            simultaneous=False,
            estimands=FITTED,
            random_state=0,
        )
        .fit(frame, outcome="Y", treatment="A")
        .single()
    )


#: How closely the rebuilt curve must reproduce the package's own curve.
REBUILD_TOLERANCE = 1e-10
#: How closely the limit read at the rebuilt standard error must reproduce the reported one.
LIMIT_TOLERANCE = 1e-12


def _bias_curve(elements: Any, psi_nu2: Any) -> Any:
    """Theorem 4's curve of the maximal bias, from a curve of ``nu^2``."""
    return (elements.sigma2 * psi_nu2 + elements.nu2 * np.asarray(elements.psi_sigma2)) / (
        2.0 * elements.max_bias
    )


def bound_standard_errors(result: Any, name: str) -> dict[str, tuple[float, float]]:
    """The bound and its standard error at each end, with and without the share term.

    ``"reported"`` is the influence standard error of each end's own curve, the package's
    curve plus the signed strength times its curve of the maximal bias.  The limit reads the
    estimate's interval rule about the end after scaling that error for arm leverage
    (:func:`~cleverly.inference.interval_reference`), the skew-widened t on this continuous
    outcome, so the read must reproduce the reported one-sided limit.  ``"without_share_term"``
    rebuilds the same curve after removing
    :func:`~cleverly.sensitivity.omitted_variable._conditioning_share_influence`, which is the
    curve the package reported before RM22.  For an unconditional parameter the two agree.
    """
    ov = omitted_variable_module
    bounds = ov.omitted_variable_bounds(result, name, cf_y=CF_Y, cf_d=CF_D, rho=RHO)
    if len(result.repeats) != 1:
        raise RuntimeError(f"the bound of {name!r} reads {len(result.repeats)} draws, not one")
    elements = ov.sensitivity_elements(result, name)
    assert elements.psi_nu2 is not None
    psi_nu2 = np.asarray(elements.psi_nu2, dtype=float)
    conditioning = ov.resolve_parameter(result, name).conditions_on
    term = np.zeros_like(psi_nu2)
    if conditioning is not None:
        data = result.data
        arms = list(result.repeats[0].nuisance.arms)
        indicator = np.asarray(data.treatment == conditioning, dtype=float)
        share = float(data.arm_fractions[arms.index(conditioning)])
        term = ov._conditioning_share_influence(elements.nu2, indicator, share, data.weights)
    psi_nu2 = psi_nu2 - term
    psi_bias = _bias_curve(elements, psi_nu2)
    curve = np.asarray(result[name].influence_curve, dtype=float)
    cluster = result.data.cluster
    strength = bounds.confounding_strength
    # The control is this rebuild minus the term, so the rebuild with the term has to be the
    # package's own curve and standard error.  A later package change that moved either one
    # would otherwise change what the control measures without a word.  For the ATE the term
    # is zero and the control is the package's curve outright.
    rebuilt = _bias_curve(elements, psi_nu2 + term)
    assert elements.psi_max_bias is not None
    if not np.allclose(rebuilt, elements.psi_max_bias, rtol=0.0, atol=REBUILD_TOLERANCE):
        raise RuntimeError(f"the rebuilt bias curve of {name!r} is not the package's")
    if conditioning is None and not np.array_equal(psi_bias, elements.psi_max_bias):
        raise RuntimeError(f"the control curve of {name!r} is not the package's curve")
    estimate = result[name]
    # The study records the unscaled influence SE. The package applies arm leverage
    # to the variance when it constructs a limit (X151-F5).
    leverage = estimate.leverage
    factor = 1.0 if leverage is None or not leverage.scales_variance else leverage.multiplier
    reported: dict[str, tuple[float, float]] = {}
    for end, sign, point, limit in (
        ("lower", -1.0, bounds.lower, bounds.ci_lower),
        ("upper", 1.0, bounds.upper, bounds.ci_upper),
    ):
        end_curve = curve + sign * strength * np.asarray(elements.psi_max_bias, dtype=float)
        rebuilt_se = float(np.sqrt(influence_variance(end_curve, cluster)))
        read = interval_reference(
            estimate,
            level=bounds.level,
            sided="one",
            psi=point,
            std_error=rebuilt_se * np.sqrt(factor),
            influence_curve=end_curve,
        )
        got = read.lower if sign < 0 else read.upper
        if abs(got - limit) > LIMIT_TOLERANCE * max(1.0, abs(limit)):
            raise RuntimeError(f"the rebuilt {end} standard error of {name!r} is not reported")
        reported[end] = (point, rebuilt_se)
    without = {
        "lower": (
            bounds.lower,
            float(np.sqrt(influence_variance(curve - strength * psi_bias, cluster))),
        ),
        "upper": (
            bounds.upper,
            float(np.sqrt(influence_variance(curve + strength * psi_bias, cluster))),
        ),
    }
    return {
        **{f"reported_{end}": value for end, value in reported.items()},
        **{f"without_share_term_{end}": value for end, value in without.items()},
    }


def cleverly_rows(
    frame: pd.DataFrame, truth: Mapping[str, float], scenario: str, replicate: int
) -> list[dict[str, Any]]:
    """Convert one fit to the shared replication schema, one row per bound end."""
    result = fit(frame)
    rows: list[dict[str, Any]] = []
    for name in FITTED:
        values = bound_standard_errors(result, name)
        for end in ENDS:
            estimate, std_error = values[f"reported_{end}"]
            bound = f"{name}_{end}"
            reference = float(truth[bound])
            low = estimate - TWO_SIDED * std_error
            high = estimate + TWO_SIDED * std_error
            rows.append(
                {
                    "implementation": STUDY.implementation,
                    "scenario": scenario,
                    "replicate": replicate,
                    "n": result.n,
                    "estimand": bound,
                    "truth": reference,
                    "estimate": float(estimate),
                    "inference_estimate": float(estimate),
                    "std_error": float(std_error),
                    "ci_lower": float(low),
                    "ci_upper": float(high),
                    "inference_scale": "identity",
                    "covered": int(low <= reference <= high),
                    "initial_estimate": math.nan,
                }
            )
    return rows


def _draw(key: tuple[str, int, int]) -> tuple[pd.DataFrame, dict[str, float]]:
    scenario, index, n = key
    return draw_scenario(scenario, n, index)


def _replicate(
    key: tuple[str, int, int], drawn: tuple[pd.DataFrame, dict[str, float]]
) -> list[dict[str, Any]]:
    scenario, index, _ = key
    frame, truth = drawn
    return cleverly_rows(frame, truth, scenario, index)


def draw_and_fit(*, replicates: int, n: int, n_jobs: int = STUDY_JOBS) -> replication.PhaseResult:
    """Draw and fit every declared primary replication."""
    outcomes = replication.fit_primary(
        [(scenario, index, n) for scenario in STUDY.scenarios for index in range(replicates)],
        _replicate,
        draw=_draw,
        rows_at=None,
        n_jobs=n_jobs,
        implementation=STUDY.implementation,
        seed_of=lambda key: replicate_seed(STUDY, key[0], key[1]),
    )
    built = pd.DataFrame([row for records in outcomes.kept for row in records])
    return replication.result(outcomes, built.loc[:, list(REPLICATE_COLUMNS)])
