"""The sensitivity analyses whose summaries the contract test checks (X89 T4).

Each fixture is a :class:`Case` with a fidelity reader from :mod:`._sensitivity_readers`,
because no sensitivity object carries an estimates frame. The fits are compact, use linear
learners and skip cross-fitting where the analysis allows it, so every fixture runs in the
fast tier. Each fixture names the one note code it is there to fire.
"""

from __future__ import annotations

import functools
from typing import Any

from sklearn.linear_model import LinearRegression, LogisticRegression

from tests.unit.summary_fixtures import Case
from tests.unit.summary_fixtures import _sensitivity_readers as read

#: The covariate names the fits print.
NAMES = ("Y", "A", "W1", "W2", "W3", "W4", "Delta")


def _learners(**changes: Any) -> dict[str, Any]:
    return {
        "outcome_learner": LinearRegression(),
        "treatment_learner": LogisticRegression(max_iter=1000),
        "cross_fit": False,
        "random_state": 0,
        **changes,
    }


@functools.cache
def _linear() -> Any:
    from cleverly.datasets import make_linear_ate
    from cleverly.estimators import TMLE

    frame = make_linear_ate(n=300, seed=1)[0]
    return TMLE(**_learners()).fit(frame, outcome="Y", treatment="A").single()


@functools.cache
def _learned_rule() -> Any:
    """A fold-evaluated fit of the value of a learned treatment rule."""
    from tests.unit import _learned_rule_support as support

    return support.fit(support.law_frame(400, 1))


@functools.cache
def _optimal_rule() -> Any:
    """The value of the optimal rule, by its study spelling with a known treatment mechanism.

    The study records the identification that ``simulated_confounding`` reads.
    """
    from scipy.special import expit

    from cleverly import CausalStudy, OptimalRuleValue, PointTreatment
    from tests.unit import _learned_rule_support as support

    frame = support.law_frame(403, 1)
    g1 = expit(0.3 * frame["W1"].to_numpy() - 0.2 * frame["W2"].to_numpy())
    frame = frame.assign(p0=1.0 - g1, p1=g1)
    study = CausalStudy(
        frame,
        design=PointTreatment(
            outcome="Y",
            treatment="A",
            adjustment=support.COVARIATES,
            treatment_probabilities={0: "p0", 1: "p1"},
        ),
    )
    return study.identify(OptimalRuleValue()).estimate(
        outcome_learner=support.outcome_learner(),
        treatment_learner=support.treatment_learner(),
        n_folds=5,
        cv_evaluation=True,
        simultaneous=False,
        random_state=0,
    )


@functools.cache
def _optimal_rule_estimated() -> Any:
    """The value of the optimal rule, by its study spelling with an estimated treatment mechanism.

    ``benchmark`` refuses a known mechanism, since dropping a covariate cannot change it, so the
    benchmark fixture needs this fit rather than :func:`_optimal_rule`.
    """
    from cleverly import CausalStudy, OptimalRuleValue, PointTreatment
    from tests.unit import _learned_rule_support as support

    study = CausalStudy(
        support.law_frame(403, 1),
        design=PointTreatment(outcome="Y", treatment="A", adjustment=support.COVARIATES),
    )
    return study.identify(OptimalRuleValue()).estimate(
        outcome_learner=support.outcome_learner(),
        treatment_learner=support.treatment_learner(),
        n_folds=5,
        cv_evaluation=True,
        simultaneous=False,
        random_state=0,
    )


@functools.cache
def _forest() -> Any:
    """A fit whose treatment learner the plug-in limits do not admit."""
    from sklearn.ensemble import RandomForestClassifier

    from cleverly.datasets import make_linear_ate
    from cleverly.estimators import TMLE

    frame = make_linear_ate(n=300, seed=1)[0]
    learner = RandomForestClassifier(n_estimators=10, random_state=0)
    return (
        TMLE(**_learners(treatment_learner=learner)).fit(frame, outcome="Y", treatment="A").single()
    )


@functools.cache
def _collaborative() -> Any:
    from cleverly.datasets import make_linear_ate
    from cleverly.estimators import CTMLE

    frame = make_linear_ate(n=300, seed=1)[0]
    return (
        CTMLE(**_learners(), estimands=("ate",), selection_folds=3)
        .fit(frame, outcome="Y", treatment="A")
        .single()
    )


@functools.cache
def _missing() -> Any:
    from cleverly.datasets import make_missing_outcome
    from cleverly.estimators import TMLE

    frame = make_missing_outcome(n=300, seed=4)[0]
    return (
        TMLE(**_learners(), estimands=("ate", "ey1", "ey0"))
        .fit(frame, outcome="Y", treatment="A", delta="Delta")
        .single()
    )


@functools.cache
def _missing_collaborative() -> Any:
    """A selector-path collaborative fit with missing outcomes, which claims no interval."""
    from cleverly.datasets import make_missing_outcome
    from cleverly.estimators import CTMLE

    frame = make_missing_outcome(n=300, seed=4)[0]
    return (
        CTMLE(**_learners(), estimands=("ate",), selection_folds=3)
        .fit(frame, outcome="Y", treatment="A", delta="Delta")
        .single()
    )


@functools.cache
def _binary() -> Any:
    from cleverly.datasets import make_binary_outcome
    from cleverly.estimators import TMLE

    frame = make_binary_outcome(n=300, seed=2)[0]
    learners = _learners(outcome_learner=LogisticRegression(max_iter=1000))
    return TMLE(**learners, estimands=("ate", "rr")).fit(frame, outcome="Y", treatment="A").single()


@functools.cache
def _studied(target: str) -> Any:
    """A study fit, which carries what the simulated-confounding refit needs."""
    from cleverly import ATE, ATT, CausalStudy, PointTreatment
    from cleverly.datasets import make_linear_ate

    frame = make_linear_ate(n=300, seed=1)[0]
    design = PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2", "W3", "W4"))
    estimand = ATE() if target == "ate" else ATT()
    return CausalStudy(frame, design=design).identify(estimand).estimate(**_learners())


def _quantile(tau: float) -> Any:
    from sklearn.linear_model import QuantileRegressor

    return QuantileRegressor(quantile=tau, alpha=0.0, solver="highs")


@functools.cache
def _missing_binary() -> Any:
    from cleverly.datasets import make_missing_outcome_binary
    from cleverly.estimators import TMLE

    frame = make_missing_outcome_binary(n=300, seed=4)[0]
    learners = _learners(outcome_learner=LogisticRegression(max_iter=1000))
    return (
        TMLE(**learners, estimands=("ate", "rr"))
        .fit(frame, outcome="Y", treatment="A", delta="Delta")
        .single()
    )


@functools.cache
def _missing_eighty() -> Any:
    """A fit the tilt study covers apart from its 80% level, with experimental estimates."""
    from cleverly.datasets import make_missing_outcome_binary
    from cleverly.estimators import TMLE

    frame = make_missing_outcome_binary(n=1000, seed=4)[0]
    learners = _learners(outcome_learner=LogisticRegression(max_iter=1000))
    return (
        TMLE(**learners, estimands=("ey1", "ey0", "ate", "rr"), alpha_sig=0.2)
        .fit(frame, outcome="Y", treatment="A", delta="Delta")
        .single()
    )


@functools.cache
def _missing_wide() -> Any:
    """An in-sample fit the tilt study covers apart from its outcome model's 83 columns."""
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler

    from tests.studies import missingness_tilt_inference as study

    frame, _ = study.draw_scenario(study.IN_SAMPLE, 1000, 0)
    learner = make_pipeline(
        PolynomialFeatures(6, include_bias=False),
        StandardScaler(),
        LogisticRegression(max_iter=2000),
    )
    return study.fit(frame, study.IN_SAMPLE, estimands=("ate",), outcome_learner=learner)


@functools.cache
def _missing_studied() -> Any:
    """The declared fit of a cell that the bound's limits are licensed on."""
    from tests.studies import ovb_limit_coverage as study

    frame, _ = study.draw_scenario("O1", study.PRIMARY_N, 3)
    return study.parameter_result("O1", study.fit("O1", frame), "ate")[0]


@functools.cache
def _missing_regime() -> Any:
    """A regime mean with missing outcomes, whose tilt keeps the diagnostic off MAR."""
    import numpy as np

    from cleverly.datasets import make_missing_outcome
    from cleverly.estimators import TMLE
    from cleverly.interventions import Rule, Static

    frame = make_missing_outcome(n=300, seed=4)[0]
    rule = Rule(lambda w: np.where(w["W1"] >= 0, 1, 0), name="rule", rule_kind="known")
    return (
        TMLE(**_learners(), interventions=[Static(0, name="ref"), rule], estimands=("ey_regime",))
        .fit(frame, outcome="Y", treatment="A", delta="Delta")
        .single()
    )


def _grid() -> Any:
    from cleverly.sensitivity import ConfounderStrengthGrid

    return ConfounderStrengthGrid(treatment=(0.0, 0.1), outcome=(0.0, 0.5))


FIXTURES = {
    # sensitivity_assumption, rv_limit: the doubly robust bound with its limits.
    "bounds": Case(
        lambda: _linear().sensitivity.omitted_confounding(cf_y=0.05, cf_d=0.05),
        names=NAMES,
        fidelity=read.bounds,
    ),
    # alignment_stated: an alignment below the worst case.
    "bounds_aligned": Case(
        lambda: _linear().sensitivity.omitted_confounding(cf_y=0.05, cf_d=0.05, rho=0.5),
        names=NAMES,
        fidelity=read.bounds,
    ),
    # limits_withheld: a treatment learner the plug-in standard error does not admit.
    "bounds_plugin": Case(
        lambda: _forest().sensitivity.omitted_confounding(
            cf_y=0.05, cf_d=0.05, nu2_estimator="plugin"
        ),
        names=NAMES,
        fidelity=read.bounds,
    ),
    # learned_rule_bound: a learned-rule value's bound and limits, over its frozen fold rules.
    "bounds_learned_rule": Case(
        lambda: _learned_rule().sensitivity.omitted_confounding(
            "ey_learned_rule[learned rule]", cf_y=0.05, cf_d=0.05
        ),
        names=NAMES,
        fidelity=read.bounds,
    ),
    # optimal_rule_bound: the asymmetric point bound of the value of the optimal rule.
    "bounds_optimal_rule": Case(
        lambda: _optimal_rule().sensitivity.omitted_confounding(
            "ey_optimal_rule[learned rule]", cf_y=0.05, cf_d=0.05
        ),
        names=NAMES,
        fidelity=read.bounds,
    ),
    # consistent_mechanism: a collaborative point bound.
    "bounds_consistent": Case(
        lambda: _collaborative().sensitivity.omitted_confounding(
            cf_y=0.05, cf_d=0.05, assume_consistent_mechanism=True
        ),
        names=NAMES,
        fidelity=read.bounds,
    ),
    # joint_strength, limits_descriptive: a weight that also reads the response model.
    "bounds_missing": Case(
        lambda: _missing().sensitivity.omitted_confounding(cf_y=0.05, cf_d=0.05),
        names=NAMES,
        fidelity=read.bounds,
    ),
    # limits_descriptive_strength: a studied fit, with a confounder stronger than the study's.
    "bounds_strong": Case(
        lambda: _missing_studied().sensitivity.omitted_confounding("ate", cf_y=0.5, cf_d=0.5),
        names=NAMES,
        fidelity=read.bounds,
    ),
    # limits_descriptive_width: an outcome model past the width limit.
    "bounds_wide": Case(
        lambda: _missing_wide().sensitivity.omitted_confounding("ate", cf_y=0.03, cf_d=0.03),
        names=NAMES,
        fidelity=read.bounds,
    ),
    "robustness": Case(
        lambda: _linear().sensitivity.robustness_value(),
        names=NAMES,
        fidelity=read.robustness,
    ),
    # The unreached verdict: at zero alignment no strength moves the estimate.
    "robustness_unreachable": Case(
        lambda: _linear().sensitivity.robustness_value(rho=0.0),
        names=NAMES,
        fidelity=read.robustness,
    ),
    "elements": Case(
        lambda: _linear().sensitivity.elements(estimand="ate"),
        names=NAMES,
        fidelity=read.elements,
    ),
    "benchmark": Case(
        lambda: _linear().sensitivity.benchmark(covariates=("W1",)),
        names=NAMES,
        fidelity=read.benchmark,
    ),
    # uniform_benchmark: a benchmark of the optimal rule's value.
    "benchmark_optimal_rule": Case(
        lambda: _optimal_rule_estimated().sensitivity.benchmark(
            covariates=("W2",),
            estimand="ey_optimal_rule[learned rule]",
            nu_regressor=LinearRegression(),
        ),
        names=NAMES,
        fidelity=read.benchmark,
    ),
    # grid_thinned: a 20 by 20 grid prints 6 rows and 5 columns.
    "contour": Case(
        lambda: _linear().sensitivity.contour(grid_size=20),
        names=NAMES,
        fidelity=read.contour,
    ),
    # approximate_scale: a mean difference converted to a risk ratio.
    "evalue_converted": Case(
        lambda: _linear().sensitivity.evalue(),
        names=NAMES,
        fidelity=read.evalue,
    ),
    # An exact risk ratio, with no conversion note.
    "evalue_ratio": Case(
        lambda: _binary().sensitivity.evalue(estimand="rr"),
        names=NAMES,
        fidelity=read.evalue,
    ),
    "marginal": Case(
        lambda: _linear().sensitivity.marginal_bounds(
            gamma=(1.0, 1.5, 2.0),
            quantile_learner=_quantile,
            pseudo_outcome_learner=LinearRegression(),
        ),
        names=NAMES,
        fidelity=read.marginal,
    ),
    "tilt": Case(
        lambda: _missing().sensitivity.missingness(gamma=(-1.0, 0.0, 1.0)),
        names=NAMES,
        fidelity=read.tilt,
    ),
    # no_inference, tilt_diagnostic: a fit that claims no interval.
    "tilt_withheld": Case(
        lambda: _missing_collaborative().sensitivity.missingness(gamma=(0.0, 1.0)),
        names=NAMES,
        fidelity=read.tilt,
    ),
    # Off a gamma of zero a ratio carries its targeted interval, on the log scale.
    "tilt_ratio": Case(
        lambda: _missing_binary().sensitivity.missingness(gamma=(0.0, 1.0)),
        names=NAMES,
        fidelity=read.tilt,
    ),
    # limits_descriptive_level, tilt_descriptive_gamma, tilt_descriptive_between: an 80% tilt at
    # an unmeasured gamma inside the studied range, a measured one, and one outside the range.
    "tilt_beyond_study": Case(
        lambda: _missing_eighty().sensitivity.missingness(gamma=(0.5, 1.0, 5.0)),
        names=NAMES,
        fidelity=read.tilt,
    ),
    # tilt_descriptive_width: an outcome model past the width limit, at a gamma between the
    # measured ones and at a measured one.
    "tilt_wide": Case(
        lambda: _missing_wide().sensitivity.missingness(gamma=(0.0, 0.5, 1.0)),
        names=NAMES,
        fidelity=read.tilt,
    ),
    # tilt_diagnostic: off a gamma of zero a regime mean reports a diagnostic spread.
    "tilt_regime": Case(
        lambda: _missing_regime().sensitivity.missingness(gamma=(0.0, 1.0)),
        names=NAMES,
        fidelity=read.tilt,
    ),
    "surface": Case(
        lambda: _studied("ate").sensitivity.simulated_confounding(
            grid=_grid(), benchmark_covariates=("W1",), random_state=0
        ),
        names=NAMES,
        fidelity=read.surface,
    ),
    # optimal_rule_reading: the replay relearns the optimal rule in every cell.
    "surface_optimal_rule": Case(
        lambda: _optimal_rule().sensitivity.simulated_confounding(
            "ey_optimal_rule[learned rule]", grid=_grid(), random_state=0
        ),
        names=NAMES,
        fidelity=read.surface,
    ),
    # population_moves: an ATT cell rebuilds its own population.
    "surface_att": Case(
        lambda: _studied("att").sensitivity.simulated_confounding(grid=_grid(), random_state=0),
        names=NAMES,
        fidelity=read.surface,
    ),
}
