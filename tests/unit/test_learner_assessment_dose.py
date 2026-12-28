"""The learner checks on a continuous dose, X130 Part B.

The numbers T1 to T10 refer to the tests of the X130 Part B plan (``plan-B.md``, section 4,
plans repository). Each test of a term that vanishes at the truth carries a nonzero witness or a
deliberate-mutation control that fails when the term is wrong.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import math
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.special import expit
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline

from cleverly.data import CausalData
from cleverly.estimators import TMLE
from cleverly.exceptions import CapabilityError
from cleverly.interventions import JointPolicy, Shift
from cleverly.learners import _training_share
from cleverly.learners._fitting import fit_learner
from cleverly.learners._training_share import FORWARDED_DECLARATIONS, _TrainingShare
from cleverly.validation import _density_checks as dc
from cleverly.validation import _learner_assessment as la
from cleverly.validation import planned_refits, refute
from cleverly.validation._learner_assessment import (
    _fit_seed,
    _frozen_options,
    _predictions,
    _refit,
    _shared_estimator,
    learner_assessment,
)

pytestmark = [
    pytest.mark.filterwarnings("ignore"),
    pytest.mark.xdist_group("learner_assessment_dose"),
]

ROOT = Path(__file__).resolve().parents[2]
COVARIATES = ["W1", "W2", "W3", "W4", "B1"]


# ---------------------------------------------------------------------- laws and fits


def d1_frame(n: int, seed: int, *, clusters: int | None = None, missing: bool = False) -> Any:
    """Law D1 of the plan (sec. 5.1), optionally clustered (D1-C) or with missing outcomes."""
    r = np.random.default_rng(seed)
    if clusters is None:
        cluster, w5, u, v = None, np.zeros(n), 0.0, 0.0
    else:
        cluster = np.repeat(np.arange(clusters), n // clusters)
        w5 = r.standard_normal(clusters)[cluster]
        u = r.normal(0.0, 0.5, clusters)[cluster]
        v = r.normal(0.0, 0.7, clusters)[cluster]
    w = r.standard_normal((n, 4))
    b = r.integers(0, 2, n).astype(float)
    mu = 0.6 * w[:, 0] - 0.5 * w[:, 1] + 0.4 * b + 0.5 * w[:, 2] * b + 0.4 * w5
    a = mu + u + r.standard_normal(n)
    y = (
        a * (1 + 0.4 * w[:, 0])
        - 0.15 * a**2
        + 0.5 * w[:, 0] ** 2
        + 0.8 * w[:, 1] * w[:, 2]
        + b
        + 0.5 * w5
        + v
        + (0.6 + 0.4 * np.abs(w[:, 0])) * r.standard_normal(n)
    )
    frame = pd.DataFrame(w, columns=COVARIATES[:4])
    frame["B1"] = b
    frame["A"] = a
    frame["Y"] = y
    if clusters is not None:
        frame["W5"] = w5
        frame["c"] = cluster
    if missing:
        p = expit(1.5 + 0.5 * w[:, 0] - 0.4 * a)
        frame["d"] = (r.random(n) < p).astype(int)
        frame.loc[frame["d"] == 0, "Y"] = np.nan
    return frame


def dose_data(frame: Any, **declared: Any) -> CausalData:
    covariates = COVARIATES + (["W5"] if "W5" in frame else [])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return CausalData.from_frame(
            frame,
            outcome="Y",
            treatment="A",
            covariates=covariates,
            treatment_kind="continuous",
            **declared,
        )


def dose_fit(
    frame: Any,
    *,
    data: CausalData | None = None,
    policies: Any = None,
    treatment: Any = None,
    dose_atoms: Any = (),
    **options: Any,
) -> Any:
    """A TMLE fit of ``Shift(0.5, cap=None)`` on a dose, cross-fitted on the density route."""
    data = dose_data(frame) if data is None else data
    settings: dict[str, Any] = {
        "outcome_learner": LinearRegression(),
        "treatment_learner": LogisticRegression(max_iter=2000) if treatment is None else treatment,
        "ratio": "density",
        "cross_fit": True,
        "n_folds": 3,
        "random_state": 2,
        "q_bounds": (-60.0, 60.0),
    }
    settings.update(options)
    if policies is None and "msm" not in settings:
        policies = [Shift(0.5, cap=None)]
    if policies is not None:
        settings["policies"] = policies
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return TMLE(**settings).fit(data, dose_atoms=dose_atoms).single()


def intermediate_dose_fit(*, cross_fit: bool = True, ratio: Any = "density") -> Any:
    """A ``Shift(0.5)`` fit on a dose with a binary intermediate ``Z``: a result per level."""
    frame = d1_frame(300, 61)
    r = np.random.default_rng(62)
    frame["Z"] = (r.random(len(frame)) < expit(0.5 * frame["A"] + 0.3 * frame["W1"])).astype(float)
    frame["Y"] = frame["Y"] + frame["Z"]
    settings: dict[str, Any] = {
        "outcome_learner": LinearRegression(),
        "treatment_learner": LogisticRegression(max_iter=2000),
        "intermediate_learner": LogisticRegression(max_iter=2000),
        "ratio": ratio,
        "cross_fit": cross_fit,
        "n_folds": 3,
        "random_state": 2,
        "q_bounds": (-60.0, 60.0),
        "policies": [Shift(0.5, cap=None)],
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return TMLE(**settings).fit(dose_data(frame, intermediate="Z"))


def kind(name: str) -> Any:
    from tests.unit._capability_sweep_support import KINDS

    return KINDS[name].build()


def set_flag(a: Any, h: Any) -> np.ndarray:
    """Set the flag to one (a module-level function, so a fit pickles)."""
    return np.ones(len(a))


def vector_frame(n: int, seed: int) -> Any:
    """A flag ``F`` and a dose ``D`` with ``D | F, W`` normal."""
    r = np.random.default_rng(seed)
    w = r.standard_normal(n)
    f = (r.random(n) < expit(0.8 * w)).astype(float)
    d = 0.5 * w + 0.4 * f + r.standard_normal(n)
    y = d + 0.5 * f + w + r.standard_normal(n)
    return pd.DataFrame({"W": w, "F": f, "D": d, "Y": y})


def vector_fit(n: int = 400, seed: int = 0, *, ratio: str = "density", **options: Any) -> Any:
    frame = vector_frame(n, seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        data = CausalData.from_frame(
            frame, outcome="Y", treatment=["D", "F"], covariates=["W"], continuous_treatment=["D"]
        )
        settings: dict[str, Any] = {
            "outcome_learner": LinearRegression(),
            "treatment_learner": LogisticRegression(max_iter=2000),
            "ratio": ratio,
            "cross_fit": True,
            "n_folds": 3,
            "random_state": 1,
            "q_bounds": (-40.0, 40.0),
            "policies": [
                JointPolicy("up", components={"D": Shift(0.5, cap=None)}, policy_kind="known")
            ],
        }
        settings.update(options)
        return TMLE(**settings).fit(data).single()


class _BinIndexLogit(LogisticRegression):  # type: ignore[misc]
    """A hazard classifier that reads the bin index only."""

    bin_design = "index"


class _NoStepsLogit(LogisticRegression):  # type: ignore[misc]
    """A classifier that takes the stacked design without policy steps."""

    policy_steps = "omit"


# ---------------------------------------------------------------------- T1. refusal lifted


@pytest.mark.parametrize(
    "name", ["shift", "mtp/band/density", "mtp/atoms/density", "policy_means", "vector_policy"]
)
def test_t1_the_dose_refusal_is_lifted(name: str) -> None:
    fit = kind(name)
    assessment = fit.diagnostics.learners(checks=("calibration",))
    assert assessment["calibration"].status == "ran"
    row = fit.diagnostics.capability("learners")
    assert row.available, row


def test_t1_all_adds_only_the_dose_checks_that_apply() -> None:
    arms = learner_assessment(kind("multi_arm"), checks="all", plan_only=True)
    assert [check.name for check in arms.checks] == [
        *la.DEFAULT_CHECKS,
        "subsample",
        "reassignment",
    ]
    dose = learner_assessment(dose_fit(d1_frame(300, 7)), checks="all", plan_only=True)
    # The history test is a longitudinal check; a point dose fit's "all" leaves it out.
    expected = [name for name in la.ALL_CHECKS if name != la.HISTORY_CHECK]
    assert [check.name for check in dose.checks] == expected
    classifier = dose_fit(d1_frame(300, 7), ratio="classifier")
    names = [c.name for c in learner_assessment(classifier, checks="all", plan_only=True).checks]
    assert names == [*la.DEFAULT_CHECKS, "ratio_balance", "subsample", "reassignment"]


def test_t1_plan_only_plans_the_dose_checks_without_reading_them() -> None:
    planned = learner_assessment(dose_fit(d1_frame(300, 7)), checks=None, plan_only=True)
    assert planned.plan_only
    assert [check.name for check in planned.checks] == [*la.DEFAULT_CHECKS, *la.DOSE_CHECKS]
    for name in la.DOSE_CHECKS:
        assert planned[name].status == "planned", (name, planned[name].reading)
        assert planned[name].flagged is None


def test_t1_every_check_reads_a_dose_with_an_intermediate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(la, "DRIFT_START_DRAWS", 2)
    monkeypatch.setattr(la, "DRIFT_MAX_DRAWS", 2)
    fit = intermediate_dose_fit()[1.0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assessment = fit.diagnostics.learners(checks=None)
    for name in ("calibration", "density", "ratio_balance", "drift"):
        assert assessment[name].status == "ran", (name, assessment[name].reason)


@pytest.mark.parametrize("name", ["shift", "vector_policy"])
def test_t1_the_ladder_runs_on_a_dose(name: str) -> None:
    fit = kind(name)
    report = refute(
        fit,
        estimand=next(iter(fit.estimates)),
        tests=("subset",),
        subset_fraction=(0.7, 0.3),
        n_replicates=3,
    )
    assert report.tests[0].passed is None


@pytest.mark.parametrize("name", ["tmle_two_phase", "tmle_case_control"])
def test_t1_a_sampling_design_runs_the_learner_tools(name: str) -> None:
    # X130 Part D (1.2.7) lifts R-B2: the row is available and the tuple ladder redirects to
    # learners(), which thins within the design strata (test_learner_assessment_families.py).
    fit = kind(name)
    assert fit.diagnostics.capability("learners").available
    report = fit.diagnostics.learners(checks=("calibration",))
    assert report.checks[0].name == "calibration"
    estimand = next(iter(fit.estimates))
    request = {"estimand": estimand, "tests": ("subset",), "subset_fraction": (0.7, 0.3)}
    with pytest.raises(CapabilityError, match="sampling design"):
        refute(fit, n_replicates=3, **request)
    with pytest.raises(CapabilityError, match="sampling design"):
        planned_refits(fit, n_replicates=3, **request)
    # The scalar subset keeps running: a reading that predates X130.
    scalar = refute(fit, estimand=estimand, tests=("subset",), n_replicates=3)
    assert scalar.tests[0].passed is None


def test_t1_rb3_an_in_sample_density_draws_the_histogram_untested() -> None:
    fit = dose_fit(d1_frame(300, 1), cross_fit=False)
    check = learner_assessment(fit, checks=("density",))["density"]
    assert check.status == "refused"
    assert check.reading == la.COVERAGE_IN_SAMPLE
    assert sum(v for k, v in check.values.items() if k.startswith("pit_bin_")) == pytest.approx(1)


def test_t1_rb4_a_classifier_route_fits_no_density() -> None:
    fit = dose_fit(d1_frame(300, 1), ratio="classifier")
    assessment = learner_assessment(fit, checks=("density", "ratio_balance"))
    assert assessment["density"].status == "refused"
    assert assessment["density"].reading == la.COVERAGE_CLASSIFIER
    assert assessment["ratio_balance"].status == "ran"
    # checks=None adds only the check that applies.
    planned = learner_assessment(fit, plan_only=True)
    assert [c.name for c in planned.checks if c.name in la.DOSE_CHECKS] == ["ratio_balance"]


def test_t1_rb5_a_dose_msm_has_no_ratio_to_balance() -> None:
    from cleverly.msm import MSM

    fit = dose_fit(d1_frame(300, 1), msm=MSM.linear(doses=[-0.5, 0.0, 0.5]))
    assessment = learner_assessment(fit, checks=("density", "ratio_balance"))
    assert assessment["ratio_balance"].status == "refused"
    assert assessment["ratio_balance"].reading == la.BALANCE_NO_POLICY
    assert assessment["density"].status in ("ran", "refused")
    planned = learner_assessment(fit, plan_only=True)
    assert [c.name for c in planned.checks if c.name in la.DOSE_CHECKS] == ["density"]


def test_t1_rb6_too_few_clusters_refuse_the_coverage_test() -> None:
    frame = d1_frame(300, 3, clusters=60)
    fit = dose_fit(frame, data=dose_data(frame, id="c"))
    check = learner_assessment(fit, checks=("density",))["density"]
    assert check.status == "refused"
    assert check.reading == la.COVERAGE_FEW_CLUSTERS.format(clusters=60)


def test_t1_rb7_a_weighted_fit_refuses_the_coverage_test_and_runs_balance() -> None:
    frame = d1_frame(300, 4)
    frame["wt"] = np.random.default_rng(0).uniform(0.5, 1.5, len(frame))
    fit = dose_fit(frame, data=dose_data(frame, weights="wt"))
    assessment = learner_assessment(fit, checks=("density", "ratio_balance"))
    assert assessment["density"].status == "refused"
    assert assessment["density"].reading == la.COVERAGE_WEIGHTED
    assert assessment["ratio_balance"].status == "ran"


def test_t1_rb8_dose_checks_by_name_on_an_arm_coded_fit() -> None:
    fit = kind("multi_arm")
    assessment = learner_assessment(fit, checks=("density", "ratio_balance"))
    for name in la.DOSE_CHECKS:
        assert assessment[name].status == "refused"
        assert assessment[name].reading == la.DOSE_CHECK_ARMS
    # The default does not request them on an arm-coded fit.
    planned = learner_assessment(fit, plan_only=True)
    assert not [c for c in planned.checks if c.name in la.DOSE_CHECKS]


def test_t1_rb10_a_vector_factor_with_atoms_is_refused_and_the_others_tested() -> None:
    frame = vector_frame(400, 5)
    frame["D"] = np.minimum(frame["D"], 1.5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        data = CausalData.from_frame(
            frame, outcome="Y", treatment=["D", "F"], covariates=["W"], continuous_treatment=["D"]
        )
        fit = (
            TMLE(
                outcome_learner=LinearRegression(),
                treatment_learner=LogisticRegression(max_iter=2000),
                ratio="density",
                cross_fit=True,
                n_folds=3,
                random_state=1,
                q_bounds=(-40.0, 40.0),
                policies=[
                    JointPolicy("up", components={"D": Shift(0.5, cap=1.5)}, policy_kind="known")
                ],
            )
            .fit(data, dose_atoms={"D": [1.5]})
            .single()
        )
    check = learner_assessment(fit, checks=("density",))["density"]
    assert la.COVERAGE_VECTOR_ATOMS in check.reading
    assert check.status == "refused"


def test_t1_the_new_keywords_need_their_check() -> None:
    fit = dose_fit(d1_frame(300, 1), ratio="classifier")
    with pytest.raises(ValueError, match="density_points applies to the 'density' check"):
        learner_assessment(fit, checks=("calibration",), density_points=np.zeros((1, 5)))
    with pytest.raises(ValueError, match="coverage_basis applies"):
        learner_assessment(fit, checks=("ratio_balance",), coverage_basis=lambda x: x)
    with pytest.raises(ValueError, match="balance_functions applies"):
        learner_assessment(fit, checks=("density",), balance_functions={"f": np.tanh})


# ---------------------------------------------------------------------- T2. share 1 and the route


def _share_one_cases() -> dict[str, Any]:
    from sklearn.preprocessing import StandardScaler

    frame = d1_frame(300, 7)
    clustered = d1_frame(300, 8, clusters=60)
    missing = d1_frame(300, 9, missing=True)
    atoms = d1_frame(300, 10)
    atoms["A"] = np.minimum(atoms["A"], 1.5)
    return {
        "scalar density": lambda: dose_fit(frame),
        "mixed density": lambda: dose_fit(atoms, dose_atoms=[1.5], policies=[Shift(0.5, cap=1.5)]),
        "scalar classifier": lambda: dose_fit(frame, ratio="classifier"),
        "vector density": lambda: vector_fit(),
        "vector classifier": lambda: vector_fit(ratio="classifier"),
        "screened learner": lambda: dose_fit(frame, screen_treatment=True),
        "pipeline learner": lambda: dose_fit(
            frame,
            treatment=Pipeline(
                [("scale", StandardScaler()), ("logit", LogisticRegression(max_iter=2000))]
            ),
        ),
        "policy steps omitted": lambda: dose_fit(
            frame, ratio="classifier", policies=[Shift(0.5, cap=2.0)], treatment=_NoStepsLogit()
        ),
        "bin design": lambda: dose_fit(frame, ratio=None, treatment=_BinIndexLogit()),
        "clustered dose": lambda: dose_fit(clustered, data=dose_data(clustered, id="c")),
        "in-sample missing outcomes": lambda: dose_fit(
            missing, data=dose_data(missing, delta="d"), cross_fit=False
        ),
        "arm-coded missing outcome": lambda: kind("missing"),
        "arm-coded missing treatment": lambda: kind("missing_treatment"),
        "dose missing outcome kind": lambda: kind("shift+missing"),
        "intermediate level": lambda: kind("cde"),
    }


def _same_estimates(left: Any, right: Any, tolerance: float = 1e-12) -> None:
    for alias, estimate in left.estimates.items():
        other = right[alias]
        assert float(other.psi) == pytest.approx(float(estimate.psi), abs=tolerance), alias
        assert float(other.std_error) == pytest.approx(float(estimate.std_error), abs=tolerance)


def _share_one_refit(result: Any) -> Any:
    seed = _fit_seed(result)
    estimator = _shared_estimator(result, 1.0, 11)
    refitted = _refit(
        result,
        estimator,
        seed=11 if seed is None else seed,
        options=_frozen_options(result),
        replicate=0,
    )
    assert not hasattr(refitted, "error_type"), getattr(refitted, "message", "")
    return refitted


@pytest.mark.parametrize("case", list(_share_one_cases()))
def test_t2_a_share_one_refit_reproduces_the_fit(case: str) -> None:
    result = _share_one_cases()[case]()
    _same_estimates(result, _share_one_refit(result))


@pytest.mark.parametrize("case", ["policy steps omitted", "bin design"])
def test_t2_mutation_without_forwarding_the_declarations_differ(
    case: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = _share_one_cases()[case]()
    monkeypatch.setattr(_training_share, "FORWARDED_DECLARATIONS", ())
    refitted = _share_one_refit(result)
    alias = next(iter(result.estimates))
    assert abs(float(refitted[alias].psi) - float(result[alias].psi)) > 1e-8


@pytest.mark.parametrize("cross_fit", [True, False])
@pytest.mark.parametrize("level", [0.0, 1.0])
def test_t2_a_share_one_refit_reproduces_a_dose_fit_at_each_intermediate_level(
    cross_fit: bool, level: float
) -> None:
    result = intermediate_dose_fit(cross_fit=cross_fit)[level]
    _same_estimates(result, _share_one_refit(result))


def _recorded_routes(result: Any, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The route of every refit the learner checks and the ladder make of ``result``."""
    routes: list[str] = []
    original = TMLE.refit

    def recording(self: Any, *args: Any, **kwargs: Any) -> Any:
        refitted = original(self, *args, **kwargs)
        routes.append(refitted.config.ratio_route.route)
        return refitted

    monkeypatch.setattr(TMLE, "refit", recording)
    monkeypatch.setattr(la, "DRIFT_START_DRAWS", 2)
    monkeypatch.setattr(la, "DRIFT_MAX_DRAWS", 2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        learner_assessment(result, checks=("overfit_gap", "drift", "swaps"))
        refute(
            result,
            estimand=next(iter(result.estimates)),
            tests=("subset",),
            subset_fraction=(0.7,),
            n_replicates=3,
        )
    monkeypatch.undo()
    return routes


@pytest.mark.parametrize("level", [0.0, 1.0])
def test_t2_every_refit_of_a_dose_with_an_intermediate_keeps_the_route(
    level: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = intermediate_dose_fit(ratio=None)[level]
    assert result.config.ratio_route.route == "classifier"
    routes = _recorded_routes(result, monkeypatch)
    assert routes and set(routes) == {"classifier"}


def test_t2_every_refit_keeps_the_fits_route(monkeypatch: pytest.MonkeyPatch) -> None:
    result = dose_fit(d1_frame(300, 7), ratio=None)
    assert result.config.ratio_route.route == "classifier"
    routes: list[str] = []
    original = TMLE.refit

    def recording(self: Any, *args: Any, **kwargs: Any) -> Any:
        refitted = original(self, *args, **kwargs)
        routes.append(refitted.config.ratio_route.route)
        return refitted

    monkeypatch.setattr(TMLE, "refit", recording)
    monkeypatch.setattr(la, "DRIFT_START_DRAWS", 2)
    monkeypatch.setattr(la, "DRIFT_MAX_DRAWS", 2)
    learner_assessment(result, checks=("overfit_gap", "drift", "swaps"))
    refute(
        result,
        estimand=next(iter(result.estimates)),
        tests=("subset",),
        subset_fraction=(0.7,),
        n_replicates=3,
    )
    assert routes and set(routes) == {"classifier"}


def test_t2_a_bin_design_swap_runs_on_the_fits_route_and_names_the_unread_setting() -> None:
    result = dose_fit(d1_frame(300, 7), ratio=None)
    check = learner_assessment(
        result, checks=("swaps",), alternatives={"binned": {"treatment": _BinIndexLogit()}}
    )["swaps"]
    assert "The swaps refit on the fit's policy-ratio route, classifier" in check.reading
    assert "binned declares bin_design='index', which the classifier route does not read" in (
        check.reading
    )
    assert "binned_shift_se" in check.values
    # Mutation: a swapped estimator whose ratio is unset resolves the density route.
    swapped = la._swapped_estimator(result, {"treatment": _BinIndexLogit()})
    assert swapped.ratio == "classifier"
    unpinned = copy.copy(swapped)
    unpinned.ratio = None
    refitted = unpinned.refit(result.data, random_state=2)
    assert refitted.config.ratio_route.route == "density"


def test_t2_on_a_requested_classifier_route_the_swap_is_refused_with_the_estimators_text() -> None:
    result = dose_fit(d1_frame(300, 7), ratio="classifier")
    check = learner_assessment(
        result,
        checks=("swaps",),
        # A bare classifier would also take the continuous outcome's slot, which the engine
        # refuses (X156-F6), so the alternative that runs names its roles.
        alternatives={
            "binned": {"treatment": _BinIndexLogit()},
            "glm": {"outcome": LinearRegression(), "treatment": LogisticRegression()},
        },
    )["swaps"]
    assert "binned: refused by the estimator: ratio='classifier' estimates the policy ratio" in (
        check.reading
    )
    assert "binned_shift_se" not in check.values
    assert check.refits == 3 * 2  # the baseline and the one alternative that ran


# ---------------------------------------------------------------------- T3. declarations


#: The ``getattr`` reads of a learner in the dose code that are not declarations the share
#: wrapper must forward: sklearn fitted attributes and methods, the wrapper's own reads, and
#: the class-level support markers, read through ``type(learner)``, which feed support keys no
#: learner check reads.
NOT_DECLARATIONS = frozenset(
    {
        "classes_",
        "diagnostics_",
        "fitted_learners_",
        # A fitted flag the share sets itself in ``fit_hazards`` (a table-free hazard fit).
        "hazards_fitted_",
        "one_vs_rest_",
        "get_params",
        "set_params",
        # scikit-learn's own clone hook, read when a fit copies its learners (``_settled.py``).
        "__sklearn_clone__",
        "fit",
        "steps",
        "_estimator_type",
        # A SuperLearner's own task, read by the outcome-classifier refusal on the learner as
        # passed, before any fit (``learners._fitting.only_classifies``), never through a share.
        "task",
        # Read by the sparse route after ``type(learner) is LogisticRegression``.
        "solver",
        # Estimator settings and result members, not learner attributes.
        "cross_fit",
        "n_folds",
        "estimands",
        "interventions",
        "learned_rule",
        "policies",
        "msm",
        "incremental",
        "reference",
        "natural_course",
        "_assessment_method",
        # The class-level markers (``_support.py``), passed by constant name.
        "LEARNER_FAMILY_MARKER",
        "DENSITY_MARKER",
    }
)
_LEARNER_NAMES = frozenset({"learner", "model", "target", "inner", "final", "classifier"})


def _getattr_reads(path: Path) -> set[str]:
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if not (isinstance(node, ast.Call) and getattr(node.func, "id", None) == "getattr"):
            continue
        if len(node.args) < 2:
            continue
        subject, name = node.args[0], node.args[1]
        subject_name = (
            subject.id
            if isinstance(subject, ast.Name)
            else subject.attr
            if isinstance(subject, ast.Attribute)
            else "type"
            if isinstance(subject, ast.Call) and getattr(subject.func, "id", None) == "type"
            else ""
        )
        if not (
            subject_name in ("type", "cls") or any(part in subject_name for part in _LEARNER_NAMES)
        ):
            continue
        if isinstance(name, ast.Constant) and isinstance(name.value, str):
            found.add(name.value)
        elif isinstance(name, ast.Name):
            found.add(name.id)
    return found


def test_t3_the_forwarded_declarations_are_complete() -> None:
    source = ROOT / "src" / "cleverly"
    paths = [
        *sorted((source / "learners").glob("*.py")),
        *sorted((source / "interventions").glob("*.py")),
        source / "_ratio_route.py",
        source / "_support.py",
    ]
    reads: set[str] = set()
    for path in paths:
        if path.name == "_training_share.py":
            continue
        reads |= _getattr_reads(path)
    unlisted = reads - set(FORWARDED_DECLARATIONS) - NOT_DECLARATIONS
    assert not unlisted, f"classify these learner reads: {sorted(unlisted)}"
    assert {"policy_steps", "bin_design"} <= reads


def test_t3_the_wrapper_forwards_and_hides_nothing_else() -> None:
    wrapped = _TrainingShare(_BinIndexLogit(), share=0.5)
    assert wrapped.bin_design == "index"
    assert getattr(_TrainingShare(_NoStepsLogit()), "policy_steps", None) == "omit"
    assert getattr(_TrainingShare(LogisticRegression()), "policy_steps", None) is None
    with pytest.raises(AttributeError):
        _ = wrapped.not_a_declaration  # type: ignore[attr-defined]


# ---------------------------------------------------------------------- T4. unit thinning


def _keys(seed: int, size: int) -> np.ndarray:
    return np.random.default_rng(seed).random(size)


def test_t4_unit_thinning_keeps_whole_units() -> None:
    rng = np.random.default_rng(0)
    units = np.repeat(np.arange(200), rng.integers(1, 9, 200))
    y = (rng.random(units.size) < 0.3).astype(float)
    share = _TrainingShare(LogisticRegression(), share=0.5, seed=17)
    rows = share._rows(y, None, units)
    assert rows is not None
    kept = set(units[rows])
    expected = set(np.flatnonzero(_keys(17, 200) < 0.5))
    assert kept == expected
    for unit in range(200):
        members = np.flatnonzero(units == unit)
        assert np.isin(members, rows).all() or not np.isin(members, rows).any()
    # Mutation: Part A's label-stratified record draw splits units.
    record_draw = share._rows(y, None, None)
    assert record_draw is not None
    partial = [
        unit
        for unit in range(200)
        if 0 < np.isin(np.flatnonzero(units == unit), record_draw).sum() < (units == unit).sum()
    ]
    assert partial


def test_t4_a_clustered_dose_fit_thins_whole_clusters_by_their_keys() -> None:
    rng = np.random.default_rng(1)
    clusters = np.repeat(np.arange(60), 5)
    units = np.arange(clusters.size)
    y = rng.standard_normal(clusters.size)
    share = _TrainingShare(LinearRegression(), share=0.5, seed=23)
    expected = set(np.flatnonzero(_keys(23, 60) < 0.5))
    rows = share._rows(y, clusters, units)
    assert rows is not None and set(clusters[rows]) == expected
    # Another fit of the same refit (a fold's hazard part) sees a subset of the clusters and
    # keeps the same ones among them.
    part = clusters >= 20
    rows = share._rows(y[part], clusters[part], units[part])
    assert rows is not None
    assert set(clusters[part][rows]) == {g for g in expected if g >= 20}
    # Mutation: Part A's grouped draw, ceil(share G) clusters of each fit's own set, keeps
    # different clusters in the two fits.
    whole = set(clusters[share._rows(y, clusters, None)])
    sub = set(clusters[part][share._rows(y[part], clusters[part], None)])
    assert {g for g in whole if g >= 20} != sub


def test_t4_the_share_density_is_the_density_of_the_kept_units() -> None:
    from cleverly.learners.crossfit import make_folds
    from cleverly.learners.density import fit_conditional_density

    frame = d1_frame(400, 12)
    w = frame[COVARIATES].to_numpy()
    a = frame["A"].to_numpy()
    folds = make_folds(len(a), 3, random_state=0)
    weights = np.ones(len(a))
    shared, _ = fit_conditional_density(
        _TrainingShare(LogisticRegression(max_iter=2000), share=0.5, seed=5),
        w,
        a,
        weights,
        folds,
        n_bins=12,
    )
    kept = _keys(5, len(a)) < 0.5
    direct, _ = fit_conditional_density(
        LogisticRegression(max_iter=2000),
        w,
        a,
        weights,
        folds,
        edges=shared.edges,
        occupied=shared.occupied,
        fit_mask=kept,
    )
    np.testing.assert_allclose(shared.bin_probabilities, direct.bin_probabilities, atol=1e-10)


def _recorded_units(monkeypatch: pytest.MonkeyPatch) -> list[tuple[set[int], set[int]]]:
    """Each unit-thinned fit's (units seen, units kept)."""
    seen: list[tuple[set[int], set[int]]] = []
    original = _TrainingShare._rows

    def recording(self: Any, y: Any, groups: Any, units: Any = None) -> Any:
        rows = original(self, y, groups, units)
        if units is not None:
            codes = np.asarray(units)
            kept = codes if rows is None else codes[rows]
            seen.append((set(codes.tolist()), set(kept.tolist())))
        return rows

    monkeypatch.setattr(_TrainingShare, "_rows", recording)
    return seen


def _mixed_fit(learner: Any, n: int = 300, atom_rows: int = 60, seed: int = 13) -> Any:
    from cleverly.estimators._nuisance import fit_mixed_density
    from cleverly.learners.crossfit import make_folds

    frame = d1_frame(n, seed)
    a = frame["A"].to_numpy().copy()
    a[:atom_rows] = 0.0
    return fit_mixed_density(
        learner,
        frame[COVARIATES].to_numpy(),
        a,
        np.ones(n),
        make_folds(n, 2, random_state=0),
        atoms=[0.0],
        n_bins=10,
    )


def test_t4_atom_and_hazard_fits_keep_the_same_units(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _recorded_units(monkeypatch)
    _mixed_fit(_TrainingShare(LogisticRegression(max_iter=2000), share=0.5, seed=21))
    keys = _keys(21, 300)
    # The share fits run fold-major by target: the atom fit of each fold, then the hazard fit of
    # each fold, so fold k's atom fit is seen[k] and its hazard fit seen[k + 2].
    assert len(seen) == 4
    for units, kept in seen:
        assert kept == {u for u in units if keys[u] < 0.5}

    def smallest(units: set[int]) -> set[int]:
        ordered = sorted(units, key=lambda u: keys[u])
        return set(ordered[: math.ceil(0.5 * len(ordered))])

    for fold in range(2):
        atom_units, hazard_units = seen[fold][0], seen[fold + 2][0]
        # The hazard fit sees the fold's units off the atom, a strict subset of the atom fit's.
        assert hazard_units < atom_units
        atom_kept, hazard_kept = seen[fold][1], seen[fold + 2][1]
        assert atom_kept & hazard_units == hazard_kept
        # Mutation: the "ceil(share m) smallest keys" rule keeps different units in the two.
        assert smallest(atom_units) & hazard_units != smallest(hazard_units)


def test_t4_a_screened_pipeline_receives_units_at_its_final_step() -> None:
    received: dict[str, Any] = {}

    class _Recording(_TrainingShare):
        def fit(
            self, X: Any, y: Any, sample_weight: Any = None, groups: Any = None, units: Any = None
        ) -> Any:
            received["units"] = units
            return super().fit(X, y, sample_weight, groups, units)

    from sklearn.preprocessing import StandardScaler

    pipeline = Pipeline([("scale", StandardScaler()), ("share", _Recording(LogisticRegression()))])
    x = np.random.default_rng(0).standard_normal((40, 2))
    y = (x[:, 0] > 0).astype(float)
    fit_learner(pipeline, x, y, units=np.arange(40) // 2)
    np.testing.assert_array_equal(received["units"], np.arange(40) // 2)


def _rows_digest() -> str:
    rng = np.random.default_rng(3)
    y_continuous = rng.standard_normal(50)
    y_binary = (rng.random(50) < 0.3).astype(float)
    groups = np.repeat(np.arange(10), 5)
    parts = [
        _TrainingShare(LinearRegression(), 0.5, 7)._rows(y_continuous, None),
        _TrainingShare(LogisticRegression(), 0.5, 7)._rows(y_binary, None),
        _TrainingShare(LogisticRegression(), 0.25, 7)._rows(y_binary, groups),
    ]
    return hashlib.sha256(b"".join(np.asarray(p).tobytes() for p in parts)).hexdigest()


def test_t4_part_a_draws_are_unchanged() -> None:
    # Pinned from main d816db67's _rows (regression, classification and grouped draws).
    assert _rows_digest() == RECORDED_ROWS_DIGEST


RECORDED_ROWS_DIGEST = "574bf2e1ad78c54f6788ef3f7366c52a1ffa61c1d316012a18ca0be3e8868fc8"


def _seed_dropping(units: np.ndarray, share: float) -> int:
    for seed in range(10_000):
        if not (_keys(seed, int(units.max()) + 1)[units] < share).any():
            return seed
    raise AssertionError("no seed drops every unit")


def test_t4_an_atom_fit_with_no_kept_atom_unit_is_padded(monkeypatch: pytest.MonkeyPatch) -> None:
    atom_units = np.arange(3)
    seed = _seed_dropping(atom_units, 0.2)
    keys = _keys(seed, 200)
    padded: list[tuple[set[int], tuple[int, ...]]] = []
    original = _TrainingShare.fit

    def recording(
        self: Any, X: Any, y: Any, sample_weight: Any = None, groups: Any = None, units: Any = None
    ) -> Any:
        fitted = original(self, X, y, sample_weight, groups, units)
        padded.append((set(np.asarray(units).tolist()), fitted.padded_units_))
        return fitted

    monkeypatch.setattr(_TrainingShare, "fit", recording)
    _mixed_fit(
        _TrainingShare(LogisticRegression(max_iter=2000), share=0.2, seed=seed),
        n=200,
        atom_rows=3,
    )
    # The atom fits run first, one per fold; each pads the smallest-key atom unit it sees.
    assert len(padded) == 4
    for seen, units in padded[:2]:
        held = [u for u in atom_units.tolist() if u in seen]
        assert held, "each fold's atom fit sees an atom unit"
        assert units == (min(held, key=lambda u: keys[u]),)
    # An empty kept set keeps the smallest-key unit.
    few = np.array([0, 0, 1, 1, 2])
    seed = _seed_dropping(np.unique(few), 0.1)
    share = _TrainingShare(LinearRegression(), share=0.1, seed=seed, classification=False)
    rows = share._rows(np.zeros(5), None, few)
    unit = int(np.argmin(_keys(seed, 3)))
    np.testing.assert_array_equal(rows, np.flatnonzero(few == unit))
    assert share.padded_units_ == (unit,)


def test_t4_mutation_without_padding_the_atom_fit_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    atom_units = np.arange(3)
    seed = _seed_dropping(atom_units, 0.2)

    def unpadded(
        self: Any, y: Any, units: Any, carriers: Any = None
    ) -> tuple[np.ndarray, tuple[int, ...]]:
        codes = np.asarray(units)
        keys = _keys(int(self.seed), int(codes.max()) + 1)
        return np.flatnonzero(keys[codes] < float(self.share)), ()

    monkeypatch.setattr(_TrainingShare, "_unit_rows", unpadded)
    with pytest.raises(ValueError):
        _mixed_fit(
            _TrainingShare(LogisticRegression(max_iter=2000), share=0.2, seed=seed),
            n=200,
            atom_rows=3,
        )


# ---------------------------------------------------------------------- T6. coverage test


def _upper_99(count: int, level: float = 0.05) -> int:
    return int(stats.binom.ppf(0.99, count, level))


def test_t6a_b_the_level_is_exact_and_the_pvalue_uniform_on_its_grid() -> None:
    rejected = 0
    pvalues = []
    for seed in range(2000):
        rng = np.random.default_rng(seed)
        # 300 rows hold the 13 spline columns of three covariates (260 needed), so the level
        # is read on the default basis, not on its linear fallback.
        x = rng.standard_normal((300, 3))
        test = dc.coverage_test(rng.random(300), x, [False] * 3, rng)
        assert test.basis == "additive cubic splines"
        rejected += test.rejected
        pvalues.append(test.pvalue)
    low, high = stats.binom.ppf([0.005, 0.995], 2000, 0.05)
    assert low <= rejected <= high, rejected
    assert 76 <= rejected <= 126
    p = np.asarray(pvalues)
    assert p.min() >= 1 / 200 - 1e-12 and p.max() <= 1.0
    # On a continuous basis no two statistics tie, so p sits on the grid k / 200, uniformly.
    grid = np.round(p * 200)
    np.testing.assert_allclose(p * 200, grid, atol=1e-9)
    cdf = np.array([(grid <= k).mean() for k in range(1, 201)])
    assert np.max(np.abs(cdf - np.arange(1, 201) / 200)) < 1.63 / math.sqrt(2000)


def _intercept_null(n: int, seeds: int, draws: int = 199) -> tuple[np.ndarray, np.ndarray]:
    """The intercept-only statistic and its null, vectorized over seeds (ties occur)."""
    rng = np.random.default_rng(99)
    alphas = np.asarray(dc.ALPHAS)

    def statistic(u: np.ndarray) -> np.ndarray:
        shares = (u[..., None] < alphas).mean(axis=-2)
        return np.mean((shares - alphas) ** 2, axis=-1)

    observed = statistic(rng.random((seeds, n)))
    null = statistic(rng.random((seeds, draws, n)))
    return observed, null


def test_t6a_ties_on_an_indicator_basis_keep_the_level_with_the_tie_break() -> None:
    rejected = 0
    for seed in range(2000):
        rng = np.random.default_rng(seed)
        test = dc.coverage_test(
            rng.random(40), np.zeros((40, 1)), [True], rng, basis=lambda x: np.ones((len(x), 1))
        )
        rejected += test.rejected
    assert 76 <= rejected <= 126, rejected
    # Mutation: ">=" without the tie break is conservative where ties occur. With two rows the
    # statistic takes few values, so the 5% point falls on a tied value.
    observed, null = _intercept_null(2, 20_000)
    uniforms = np.random.default_rng(5).random(observed.size)
    broken = np.array(
        [
            dc.tie_broken_pvalue(s, row, v)
            for s, row, v in zip(observed, null, uniforms, strict=True)
        ]
    )
    ge = (1 + (null >= observed[:, None]).sum(axis=1)) / 200
    assert abs((broken <= 0.05).mean() - 0.05) < 3 * math.sqrt(0.05 * 0.95 / 20_000)
    assert (ge <= 0.05).mean() < 0.05 - 3 * math.sqrt(0.05 * 0.95 / 20_000)


def _intercept(x: np.ndarray) -> np.ndarray:
    return np.ones((len(x), 1))


def _pairwise_covariates(x: np.ndarray, covariates: int = 4) -> np.ndarray:
    """The pooled hazard design ``[W, bins]`` with the pairwise ``W`` terms appended."""
    x = np.asarray(x, dtype=float)
    pairs = [x[:, i] * x[:, j] for i in range(covariates) for j in range(i + 1, covariates)]
    return np.column_stack([x, *pairs])


def _pairwise_hazard() -> Any:
    """Q-drop's hazard learner: a logistic hazard with pairwise terms in the four ``W_g``."""
    from sklearn.preprocessing import FunctionTransformer, StandardScaler

    return Pipeline(
        [
            ("pairs", FunctionTransformer(_pairwise_covariates)),
            ("scale", StandardScaler()),
            ("logit", LogisticRegression(C=100.0, max_iter=5000)),
        ]
    )


def _reduced_pit(n: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """D1's dose, its regressor set, and the exact PIT of the law given ``W_g`` (no ``W2``).

    ``A | W ~ N(mu, 1)`` with ``-0.5 W2`` in ``mu``, and ``W2`` is standard normal and
    independent of ``W_g``, so ``A | W_g ~ N(mu_g, 1.25)``: the density a learner on ``W_g``
    converges to, with no learning error.
    """
    r = np.random.default_rng(seed)
    w = r.standard_normal((n, 4))
    b = r.integers(0, 2, n).astype(float)
    mu_g = 0.6 * w[:, 0] + 0.4 * b + 0.5 * w[:, 2] * b
    a = mu_g - 0.5 * w[:, 1] + r.standard_normal(n)
    u = stats.norm.cdf((a - mu_g) / math.sqrt(1.25))
    return u, np.column_stack([w, b]), a


def _within_99(count: int, seeds: int, level: float = 0.05) -> bool:
    low, high = stats.binom.ppf([0.005, 0.995], seeds, level)
    return bool(low <= count <= high)


def test_t6c_the_coverage_test_sees_the_exact_law_given_a_reduction() -> None:
    """Theorem 1 with no learning error: the PIT of ``A | W_g`` against ``B(W)`` and ``B(W_g)``.

    The PIT is uniform given ``W_g`` and not given ``W``, so the full default basis rejects and
    the default basis on ``W_g`` alone, the study's C2, and the intercept basis, C1, hold the
    exact 5% level.
    """
    indicator = [False, False, False, False, True]
    kept = [0, 2, 3, 4]
    full = narrow = intercept = 0
    seeds = 80
    for seed in range(seeds):
        u, x, _ = _reduced_pit(1000, 500 + seed)
        reduced = dc.coverage_basis(x[:, kept], [indicator[j] for j in kept])

        def on_w_g(rows: np.ndarray, basis: Any = reduced) -> np.ndarray:
            return np.asarray(basis.transform(np.asarray(rows, dtype=float)[:, kept]))

        rng = np.random.default_rng(seed)
        full += dc.coverage_test(u, x, indicator, rng).rejected
        narrow += dc.coverage_test(u, x, indicator, rng, basis=on_w_g).rejected
        intercept += dc.coverage_test(u, x, indicator, rng, basis=_intercept).rejected
    assert full >= 0.9 * seeds, full
    assert _within_99(narrow, seeds), narrow
    assert _within_99(intercept, seeds), intercept


def test_t6c_a_learned_density_on_a_reduction_is_flagged() -> None:
    """Q-drop's hazard learner on ``W_g``: the full basis flags it (the learned case)."""
    full = 0
    seeds = 40
    for seed in range(seeds):
        frame = d1_frame(1000, 500 + seed)
        data = dose_data(frame, treatment_covariates=["W1", "W3", "W4", "B1"])
        fit = dose_fit(
            frame, data=data, n_folds=5, random_state=seed, treatment_learner=_pairwise_hazard()
        )
        full += bool(learner_assessment(fit, checks=("density",))["density"].flagged)
    assert full >= 0.9 * seeds, full


def _uniform_mixed(n: int, seed: int) -> tuple[Any, np.ndarray]:
    """A mixed law with an atom at 0 of probability ``expit(x)`` near 0.3 and a uniform rest.

    Its continuous part is uniform on the bins, which the reading represents exactly, so the
    density is the law's own (an oracle density).
    """
    from cleverly.learners.density import ConditionalDensity, MixedDensity

    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n)
    p_atom = expit(-0.85 + 0.5 * x)
    on_atom = rng.random(n) < p_atom
    dose = np.where(on_atom, 0.0, 1.0 + rng.random(n))
    edges = np.linspace(1.0, 2.0, 11)
    bins = np.full((n, 10), 0.1)
    continuous = ConditionalDensity(bins, edges, np.ones(10, dtype=bool))
    return MixedDensity((0.0,), p_atom[:, None], continuous), dose


def test_t6d_the_randomized_pit_at_an_atom_is_uniform() -> None:
    density, dose = _uniform_mixed(100_000, 3)
    assert 0.25 < (dose == 0).mean() < 0.35
    v = np.random.default_rng(4).random(dose.size)
    u = dc.mixed_pit(density, dose, v)
    assert stats.kstest(u, "uniform").pvalue > 0.001
    # Mutations: V = 1/2, and the CDF without the atom masses.
    half = dc.mixed_pit(density, dose, np.full(dose.size, 0.5))
    assert stats.kstest(half, "uniform").pvalue < 1e-6
    lowest = float(density.continuous.edges[0])
    no_atoms = np.asarray(density.mass_between(np.full(dose.size, lowest), dose))
    assert stats.kstest(no_atoms, "uniform").pvalue < 1e-6


def _capped_frame(n: int, seed: int) -> Any:
    """A dose at the cap 2 with probability ``expit(-0.85 + 0.5 W1)`` (about 30%), else uniform on
    ``(1, 2)``: a law the default hazard and atom learners represent, with the atom at the top
    edge of the continuous support."""
    frame = d1_frame(n, seed)
    r = np.random.default_rng(seed + 1)
    on_atom = r.random(n) < expit(-0.85 + 0.5 * frame["W1"].to_numpy())
    frame["A"] = np.where(on_atom, 2.0, 1.0 + r.random(n))
    return frame


def _pooled_pit_counts(fits: list[Any]) -> tuple[np.ndarray, int]:
    """The density check's recorded PIT histograms of ``fits``, pooled to counts, and its flags."""
    counts = np.zeros(dc.PIT_BINS)
    flags = 0
    for fit in fits:
        check = learner_assessment(fit, checks=("density",))["density"]
        assert check.status == "ran", check.reading
        flags += bool(check.flagged)
        shares = [check.values[f"pit_bin_{k}[A]"] for k in range(dc.PIT_BINS)]
        counts += np.asarray(shares) * fit.data.n
    return counts, flags


def test_t6d_a_fitted_mixed_density_reads_a_uniform_randomized_pit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fits = []
    for seed in range(10):
        frame = _capped_frame(1000, 400 + seed)
        fits.append(dose_fit(frame, dose_atoms=[2.0], policies=[Shift(0.5, cap=2.0)], n_folds=5))
    assert 0.25 < np.mean([(fit.data.treatment == 2.0).mean() for fit in fits]) < 0.35
    counts, flags = _pooled_pit_counts(fits)
    assert stats.chisquare(counts).pvalue > 0.001, counts
    assert flags <= _upper_99(len(fits)), flags
    original = dc.mixed_pit
    # Mutation: V = 1/2 puts every atom row at the middle of its atom's interval.
    monkeypatch.setattr(
        dc, "mixed_pit", lambda density, dose, v: original(density, dose, np.full(len(v), 0.5))
    )
    half, _ = _pooled_pit_counts(fits)
    assert stats.chisquare(half).pvalue < 1e-6, half

    # Mutation: the CDF without the atom masses.
    def no_atoms(density: Any, dose: Any, v: Any) -> np.ndarray:
        lowest = float(density.continuous.edges[0])
        return np.asarray(density.mass_between(np.full(len(dose), lowest), dose))

    monkeypatch.setattr(dc, "mixed_pit", no_atoms)
    massless, _ = _pooled_pit_counts(fits)
    assert stats.chisquare(massless).pvalue < 1e-6, massless


def test_t6f_the_basis_falls_back_at_n_over_20() -> None:
    rng = np.random.default_rng(0)
    x = rng.standard_normal((420, 5))
    # 1 + 4 * 5 = 21 spline columns need 420 rows; at 419 the basis falls back.
    assert dc.coverage_basis(x, [False] * 5).form == "additive cubic splines"
    assert dc.coverage_basis(x[:419], [False] * 5).form.startswith("linear terms")
    assert dc.coverage_basis(x[:200], [False] * 5).form.startswith("linear terms")
    small = dc.coverage_basis(x[:100], [False] * 5)
    assert small.form.startswith("the leading 4 principal components")
    assert small.columns == 5 and small.transform(x[:100]).shape == (100, 5)
    assert dc.basis_width(x[:100], [False] * 5) == 5


def test_t6_the_density_reading_on_a_cross_fitted_fit() -> None:
    frame = d1_frame(600, 21)
    fit = dose_fit(frame, n_folds=5)
    check = learner_assessment(fit, checks=("density",), random_state=4)["density"]
    assert check.status == "ran"
    assert check.cannot_show == la.COVERAGE_CANNOT_SHOW
    assert "coverage_pvalue[A]" in check.values
    assert sum(1 for key in check.values if key.startswith("local_pvalue_")) == 3
    again = learner_assessment(fit, checks=("density",), random_state=4)["density"]
    assert again.values == check.values
    points = pd.DataFrame(np.zeros((2, 5)), columns=COVARIATES)
    with_points = learner_assessment(fit, checks=("density",), density_points=points)["density"]
    assert sum(1 for key in with_points.values if key.startswith("local_pvalue_")) == 2


def test_t6_the_clustered_coverage_test_reads_one_row_per_cluster() -> None:
    frame = d1_frame(1000, 22, clusters=200)
    fit = dose_fit(frame, data=dose_data(frame, id="c"), n_folds=5)
    check = learner_assessment(fit, checks=("density",))["density"]
    assert check.status == "ran"
    assert "on 200 rows (one per cluster)" in check.reading
    rows = dc.one_row_per_cluster(np.asarray(frame["c"]), np.random.default_rng(0))
    assert len(rows) == 200 and len(set(np.asarray(frame["c"])[rows])) == 200


# ---------------------------------------------------------------------- T7. balance identity


def _shift_law(n: int, seed: int, delta: float = 0.5) -> dict[str, Any]:
    """``A ~ N(0.5 W1, 1)`` with three covariates, and the true ratio of ``a + delta``."""
    r = np.random.default_rng(seed)
    w = r.standard_normal((n, 3))
    mu = 0.5 * w[:, 0]
    a = mu + r.standard_normal(n)
    ratio = np.exp(delta * (a - mu) - delta**2 / 2)
    return {"w": w, "a": a, "d": a + delta, "ratio": ratio}


def _columns(law: dict[str, Any], *, right: str = "d") -> Any:
    names = ["W1", "W2", "W3"]
    return dc.balance_columns({"A": (law["a"], law[right])}, law["w"], names, [False] * 3)


def test_t7a_b_the_true_ratio_balances_every_default_function() -> None:
    law = _shift_law(100_000, 1)
    test = dc.balance_test([("shift", law["ratio"], _columns(law), None)])
    assert np.all(np.abs(test.z) < 4.0), dict(zip(test.names, test.z, strict=True))
    assert not test.flagged
    # (a) Mutation: h(A, W) on the right side; the t(A) moment moves far.
    mutated = dc.balance_test([("shift", law["ratio"], _columns(law, right="a"), None)])
    index = mutated.names.index("shift: t(A)")
    assert abs(mutated.z[index]) > 20
    # ... and the same mutation at delta = 0 changes nothing, so the witness is the shift.
    still = _shift_law(20_000, 2, delta=0.0)
    np.testing.assert_allclose(
        dc.balance_test([("s", still["ratio"], _columns(still), None)]).z,
        dc.balance_test([("s", still["ratio"], _columns(still, right="a"), None)]).z,
    )
    # (b) Mutation: the ratio replaced by one.
    assert dc.balance_test([("shift", np.ones(100_000), _columns(law), None)]).flagged


def test_t7_an_exactly_balanced_moment_reads_zero_rather_than_a_rounding_z() -> None:
    """A ratio of one at ``delta = 0`` balances every moment exactly; what is left is rounding.

    Its mean and SE are both rounding, and their ratio once flagged a natural course on one
    platform and not another. The test reads such a moment as zero.
    """
    still = _shift_law(2_000, 3, delta=0.0)
    columns = _columns(still)
    # Rounding in the ratio, as a fitted natural-course ratio carries it.
    ratio = 1.0 + np.random.default_rng(4).choice([-1.0, 1.0], 2_000) * np.finfo(float).eps
    test = dc.balance_test([("still", ratio, columns, None)])
    assert np.all(test.means == 0.0) and np.all(test.std_errors == 0.0)
    assert np.all(test.z == 0.0) and not test.flagged
    # Mutation: an imbalance far below sampling noise yet above rounding keeps its own z.
    nudged = dc.balance_test([("still", 1.0 + 1e-9 * still["w"][:, 0], columns, None)])
    assert np.all(nudged.std_errors > 0.0)
    assert np.abs(nudged.z[nudged.names.index("still: W1")]) > 10


def test_t7_two_doses_share_one_cross_moment() -> None:
    r = np.random.default_rng(0)
    a1, a2, w = r.standard_normal(200), r.standard_normal(200), r.standard_normal((200, 1))
    columns = dc.balance_columns({"A1": (a1, a1 + 0.5), "A2": (a2, a2)}, w, ["W1"], [False])
    crosses = [name for name in columns.names if "t(A1)" in name and "t(A2)" in name]
    assert crosses == ["t(A1)*t(A2)"]
    assert len(set(columns.names)) == len(columns.names)
    # No two columns are the same function.
    assert np.linalg.matrix_rank(columns.left) == columns.left.shape[1]


def test_t7c_a_ratio_fitted_on_a_reduction_fails_only_on_the_dropped_column() -> None:
    n = 40_000
    r = np.random.default_rng(3)
    w = r.standard_normal((n, 3))
    a = 0.6 * w[:, 0] - 0.5 * w[:, 1] + r.standard_normal(n)
    reduced = w[:, [0, 2]]
    train = np.arange(n) < n // 2
    stacked = np.vstack(
        [
            np.column_stack([a[train], reduced[train]]),
            np.column_stack([a[train] + 0.5, reduced[train]]),
        ]
    )
    label = np.r_[np.zeros(train.sum()), np.ones(train.sum())]
    model = LogisticRegression(C=1e4, max_iter=2000).fit(stacked, label)
    test_rows = ~train
    odds = model.predict_proba(np.column_stack([a[test_rows], reduced[test_rows]]))[:, 1]
    ratio = odds / (1 - odds)
    columns = dc.balance_columns(
        {"A": (a[test_rows], a[test_rows] + 0.5)}, w[test_rows], ["W1", "W2", "W3"], [False] * 3
    )
    test = dc.balance_test([("shift", ratio, columns, None)])
    beyond = {name for name, z in zip(test.names, test.z, strict=True) if abs(z) > test.critical}
    assert beyond and all("W2" in name for name in beyond), beyond
    reduced_only = [i for i, name in enumerate(test.names) if "W2" not in name]
    assert np.all(np.abs(test.z[reduced_only]) <= test.critical)


def _d1_oracle(n: int, seed: int) -> tuple[np.ndarray, np.ndarray, Any]:
    r = np.random.default_rng(seed)
    w = r.standard_normal((n, 4))
    b = r.integers(0, 2, n).astype(float)
    mu = 0.6 * w[:, 0] - 0.5 * w[:, 1] + 0.4 * b + 0.5 * w[:, 2] * b
    a = mu + r.standard_normal(n)
    x = np.column_stack([w, b])
    columns = dc.balance_columns(
        {"A": (a, a + 0.5)}, x, COVARIATES, [False, False, False, False, True]
    )
    return np.exp(0.5 * (a - mu) - 0.125), a, columns


def test_t7d_the_level_at_the_studys_size() -> None:
    rejected = 0
    for seed in range(2000):
        ratio, _, columns = _d1_oracle(1000, 70_000 + seed)
        rejected += dc.balance_test([("shift", ratio, columns, None)]).flagged
    assert rejected <= 125, rejected


def test_t7e_a_fold_average_component_reads_its_own_rows() -> None:
    law = _shift_law(20_000, 5)
    fold = np.arange(20_000) % 5
    components = []
    for k in range(5):
        rows = fold == k
        components.append((f"fold {k}", np.where(rows, law["ratio"], 0.0), _columns(law), rows))
    assert not dc.balance_test(components).flagged
    # Mutation: every row read, so the 1 moment has mean -(1 - 1/K).
    everywhere = dc.balance_test([(name, r, c, None) for name, r, c, _ in components])
    assert everywhere.flagged
    one = [i for i, name in enumerate(everywhere.names) if name.endswith(": 1")]
    assert np.all(np.abs(everywhere.z[one]) > 20)


def test_t7f_the_weighted_identity_holds_and_unweighted_means_fail() -> None:
    weighted = unweighted = 0
    seeds = 300
    for seed in range(seeds):
        r = np.random.default_rng(seed)
        w = r.standard_normal((5000, 3))
        mu = 0.5 * w[:, 0]
        # The sample's dose has SD 1.5; the weights reweight it to the law with SD 1.
        a = mu + 1.5 * r.standard_normal(5000)
        weights = stats.norm.pdf(a, mu, 1.0) / stats.norm.pdf(a, mu, 1.5)
        ratio = np.exp(0.5 * (a - mu) - 0.125)
        columns = dc.balance_columns({"A": (a, a + 0.5)}, w, ["W1", "W2", "W3"], [False] * 3)
        weighted += dc.balance_test([("shift", ratio, columns, None)], weights=weights).flagged
        unweighted += dc.balance_test([("shift", ratio, columns, None)]).flagged
    assert weighted <= _upper_99(seeds), weighted
    assert unweighted == seeds


def test_t7g_the_cluster_sandwich_carries_the_design_effect() -> None:
    means, cluster_se, row_se = [], [], []
    for seed in range(400):
        r = np.random.default_rng(seed)
        g = np.repeat(np.arange(200), 5)
        w = r.standard_normal((1000, 2))
        u = r.normal(0.0, 0.5, 200)[g]
        mu = 0.5 * w[:, 0]
        a = mu + u + r.standard_normal(1000)
        ratio = np.exp(0.5 * (a - mu) / 1.25 - 0.125 / 1.25)
        columns = dc.balance_columns({"A": (a, a + 0.5)}, w, ["W1", "W2"], [False] * 2)
        phi = ratio[:, None] * columns.left - columns.right
        # The ratio carries the cluster effect u, so the 1 moment r - 1 is correlated within
        # clusters and shows the design effect most.
        index = columns.names.index("1")
        clustered = dc.moment_means(phi, None, g)
        rows = dc.moment_means(phi, None, None)
        means.append(clustered[0][index])
        cluster_se.append(clustered[1][index])
        row_se.append(rows[1][index])
    spread = float(np.std(means, ddof=1))
    assert abs(float(np.mean(cluster_se)) / spread - 1.0) < 0.10
    assert float(np.mean(row_se)) / spread < 0.85


def _scale_ratio(n: int, seed: int, scale: float = 1.5) -> np.ndarray:
    r = np.random.default_rng(seed)
    mu = 0.5 * r.standard_normal(n)
    a = mu + r.standard_normal(n)
    return np.exp(-0.5 * (a / scale - mu) ** 2 + 0.5 * (a - mu) ** 2) / scale


def test_t7h_the_tail_index_warning_fires_on_an_infinite_second_moment() -> None:
    def fires(ratio: np.ndarray) -> bool:
        index = dc.hill_tail_index(ratio)
        return index is not None and index < dc.BALANCE_TAIL_INDEX

    heavy = sum(fires(_scale_ratio(1000, seed)) for seed in range(200))
    light = sum(fires(_d1_oracle(1000, 90_000 + seed)[0]) for seed in range(200))
    assert heavy >= 150, heavy
    assert light <= 2, light

    # Mutation: rev B2's largest-row share at 0.05 misses most of the heavy tails.
    def top_share(ratio: np.ndarray) -> bool:
        return float(ratio.max() / ratio.sum()) > 0.05

    assert sum(top_share(_scale_ratio(1000, seed)) for seed in range(200)) < 150
    # Edge cases: too few positive values, or a tie at the threshold, leave it uncomputed.
    assert dc.hill_tail_index(np.r_[np.zeros(97), 1.0, 2.0, 3.0]) is None
    assert dc.hill_tail_index(np.ones(100)) is None


def test_t7i_a_vector_components_columns_are_read_at_the_policys_value() -> None:
    n = 100_000
    r = np.random.default_rng(8)
    w = r.standard_normal((n, 2))
    p = expit(0.8 * w[:, 0])
    f = (r.random(n) < p).astype(float)
    d = 0.5 * w[:, 0] + r.standard_normal(n)
    # The policy sets F = 1 and leaves D; with D independent of F given W the ratio is
    # 1{F = 1} / P(F = 1 | W).
    ratio = f / p

    def columns(assigned_f: np.ndarray) -> Any:
        return dc.balance_columns(
            {"D": (d, d)}, w, ["W1", "W2"], [False, False], {"F=1": (f, assigned_f, True)}
        )

    test = dc.balance_test([("set flag", ratio, columns(np.ones(n)), None)])
    assert not test.flagged, dict(zip(test.names, test.z, strict=True))
    mutated = dc.balance_test([("set flag", ratio, columns(f), None)])
    flag_moments = [i for i, name in enumerate(mutated.names) if "F=1" in name]
    assert np.max(np.abs(mutated.z[flag_moments])) > 20


def test_t7_the_balance_reading_through_learners() -> None:
    frame = d1_frame(600, 31)
    fit = dose_fit(frame, ratio="classifier")
    check = learner_assessment(fit, checks=("ratio_balance",))["ratio_balance"]
    assert check.status == "ran"
    assert check.cannot_show == la.BALANCE_CANNOT_SHOW
    assert check.values["moments"] == 13
    extra = learner_assessment(
        fit,
        checks=("ratio_balance",),
        balance_functions={"tanh(W1 W3)": lambda dose, x, comp: np.tanh(x[:, 0] * x[:, 2])},
    )["ratio_balance"]
    assert extra.values["moments"] == 14
    restricted = dose_fit(
        frame,
        data=dose_data(frame, treatment_covariates=["W1", "W3", "W4", "B1"]),
        ratio="classifier",
    )
    read = learner_assessment(restricted, checks=("ratio_balance",))["ratio_balance"]
    assert read.flagged
    assert "declared restriction fails" in read.cannot_show


def test_t7_a_fold_average_fit_reads_component_rows() -> None:
    fit = kind("shift+fitted")
    check = learner_assessment(fit, checks=("ratio_balance",))["ratio_balance"]
    assert check.status == "ran"
    assert getattr(fit.nuisance.policies, "component_rows", None) is not None


# ---------------------------------------------------------------------- T8. observation processes


def _shift_missing_bounded() -> Any:
    frame = d1_frame(300, 41, missing=True)
    return dose_fit(frame, data=dose_data(frame, delta="d"), cross_fit=False)


def _missing_treatment_bounded() -> Any:
    """The sweep's missing-treatment fit with a declared q_bounds, so the cross-fitted refit
    meets the missing-treatment refusal rather than the outcome-scale one."""
    from tests.unit import _capability_sweep_support as sweep

    frame = sweep._with_missing_treatment(sweep._linear_frame())
    settings = sweep.linear_in_sample(missingness_learner=LogisticRegression(max_iter=1000))
    settings["q_bounds"] = (float(frame["Y"].min()) - 1.0, float(frame["Y"].max()) + 1.0)
    return (
        TMLE(**settings)
        .fit(
            frame,
            outcome="Y",
            treatment="A",
            covariates=["W1", "W2", "W3", "W4"],
            treatment_delta="DeltaA",
        )
        .single()
    )


@pytest.mark.parametrize("which", ["dose missing outcome", "missing treatment"])
def test_t8_rb9_the_overfit_gap_reports_the_estimators_refusal(
    which: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    fit = (
        _shift_missing_bounded()
        if which == "dose missing outcome"
        else _missing_treatment_bounded()
    )
    switched = copy.copy(la._base_estimator(fit))
    switched.cross_fit = True
    if getattr(switched, "n_folds", None) is None:
        switched.n_folds = 5
    refusal = switched._refit_configuration_refusal(fit.data)
    assert refusal is not None
    calls: list[Any] = []
    original = la._refit

    def counting(*args: Any, **options: Any) -> Any:
        calls.append(1)
        return original(*args, **options)

    monkeypatch.setattr(la, "_refit", counting)
    check = learner_assessment(fit, checks=("overfit_gap",))["overfit_gap"]
    assert check.status == "refused"
    assert check.reading == (
        "Refused before any refit: the cross-fitted refit is refused by the estimator: "
        f"{refusal.message()}"
    )
    assert check.refits == 0 and not calls
    # Mutation: without the estimator's refusal the refit runs and fails.
    monkeypatch.setattr(type(switched), "_refit_configuration_refusal", lambda self, data: None)
    assert learner_assessment(fit, checks=("overfit_gap",))["overfit_gap"].status == "failed"


def test_t8_the_in_sample_refit_of_a_clustered_fit_caps_its_folds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = d1_frame(300, 42, clusters=3)
    fit = dose_fit(frame, data=dose_data(frame, id="c"), cross_fit=False, n_folds=None)
    seen: list[Any] = []
    original = la._refit

    def recording(result: Any, estimator: Any, **options: Any) -> Any:
        seen.append(estimator.n_folds)
        return original(result, estimator, **options)

    monkeypatch.setattr(la, "_refit", recording)
    check = learner_assessment(fit, checks=("overfit_gap",))["overfit_gap"]
    assert seen == [3]
    assert check.status == "ran", check.reading


def _movement(result: Any, share: float) -> dict[str, float]:
    seed = _fit_seed(result)
    base = _predictions(result)
    refitted = _refit(
        result,
        _shared_estimator(result, share, 3),
        seed=3 if seed is None else seed,
        options=_frozen_options(result),
        replicate=0,
    )
    moved = {}
    for name, values in _predictions(refitted).items():
        both = np.isfinite(values) & np.isfinite(base[name])
        moved[name] = float(np.sqrt(np.mean((values[both] - base[name][both]) ** 2)))
    return moved


@pytest.mark.parametrize(
    ("which", "names"),
    [
        ("dose", ("log density", "log ratio[+0.5]")),
        ("missing treatment", ("treatment_observation",)),
        ("intermediate", ("intermediate",)),
        ("dose with an intermediate", ("intermediate", "log density")),
    ],
)
def test_t8_drift_movement_is_zero_at_share_one_and_moves_below(
    which: str, names: tuple[str, ...]
) -> None:
    fit = {
        "dose": lambda: dose_fit(d1_frame(300, 43)),
        "missing treatment": lambda: kind("missing_treatment"),
        "intermediate": lambda: kind("cde"),
        "dose with an intermediate": lambda: intermediate_dose_fit()[1.0],
    }[which]()
    full, half = _movement(fit, 1.0), _movement(fit, 0.5)
    for name in names:
        assert full[name] == 0.0, name
        assert half[name] > 0.0, name


def test_t8_drift_counts_the_unit_thinned_fits() -> None:
    fit = dose_fit(d1_frame(300, 44))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(la, "DRIFT_START_DRAWS", 2)
        patch.setattr(la, "DRIFT_MAX_DRAWS", 2)
        check = learner_assessment(fit, checks=("drift",))["drift"]
    assert check.values["unit_thinned_share_fits"] > 0
    assert any("drew whole units" in line for line in check.detail)


# ---------------------------------------------------------------------- T9. the cell model


class _Flattened(LogisticRegression):
    """A logistic classifier whose probabilities are pulled halfway to uniform."""

    def predict_proba(self, X: Any) -> Any:
        p = super().predict_proba(X)
        return 0.5 * p + 0.5 / p.shape[1]


def test_t9_a_two_level_factor_reports_one_cell_model() -> None:
    models = [m.name for m in vector_fit().diagnostics.nuisance_models().models]
    cells = [name for name in models if name.startswith("density[cells: ")]
    # The first level's model is the complement of the second's, with the same slope.
    assert cells == ["density[cells: F=1]"], models


def test_t9_a_miscalibrated_cell_model_is_flagged_by_its_cell_slope() -> None:
    def slopes(learner: Any) -> tuple[bool | None, dict[str, float]]:
        fit = vector_fit(1500, 9, treatment_learner=learner)
        check = learner_assessment(fit, checks=("calibration",))["calibration"]
        return check.flagged, {k: v for k, v in check.values.items() if "density[cells: " in k}

    flagged, values = slopes(_Flattened(max_iter=2000))
    assert flagged
    assert any(k.endswith("_slope") and v > 1.5 for k, v in values.items()), values
    _, values = slopes(LogisticRegression(max_iter=2000))
    # A correctly specified cell model's slope is 1 up to its sampling error, about 0.15 per
    # cell at n = 1,500; 0.5 keeps that slope far from the flattened model's, above 1.5.
    assert all(abs(v - 1.0) < 0.5 for k, v in values.items() if k.endswith("_slope")), values


# ---------------------------------------------------------------------- T10. plot and summary


def test_t10_the_pit_panel_draws_and_the_summary_carries_each_cannot_show() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fit = dose_fit(d1_frame(400, 51), n_folds=5)
    assessment = learner_assessment(fit, checks=("density", "ratio_balance"))
    figure = assessment.plot()
    titles = [ax.get_title() for ax in figure.axes]
    assert titles == ["PIT of A"]
    assert len(figure.axes[0].patches) == 10
    plt.close(figure)
    text = " ".join(str(assessment.summary()).split())
    assert " ".join(la.COVERAGE_CANNOT_SHOW.split()) in text
    assert " ".join(la.BALANCE_CANNOT_SHOW.split()) in text


def test_t7_the_tail_warning_names_the_density_route(monkeypatch: pytest.MonkeyPatch) -> None:
    # Review B3 S5: on the density route the estimated ratio's tail follows the fitted bins,
    # so the warning there does not read on the interval; the classifier route keeps the
    # interval clause. The threshold is raised here only so that the warning fires.
    monkeypatch.setattr(dc, "BALANCE_TAIL_INDEX", 1e9)
    frame = d1_frame(600, 31)
    density = learner_assessment(dose_fit(frame), checks=("ratio_balance",))["ratio_balance"]
    classifier = learner_assessment(dose_fit(frame, ratio="classifier"), checks=("ratio_balance",))[
        "ratio_balance"
    ]
    head = la.BALANCE_TAIL_WARNING.split("{index}")[1].split(".")[0]
    assert head in density.reading and head in classifier.reading
    assert "follows the fitted bins" in density.reading
    assert "interval may be unreliable" not in density.reading
    assert "interval may be unreliable" in classifier.reading
    assert "follows the fitted bins" not in classifier.reading
    for reading in (density.reading, classifier.reading):
        assert "passes" not in reading
