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
from cleverly.exceptions import CapabilityError, RefusalReason
from cleverly.interventions import JointPolicy, ModifiedPolicy, Shift
from cleverly.learners import _training_share
from cleverly.learners._fitting import fit_learner
from cleverly.learners._training_share import FORWARDED_DECLARATIONS, _TrainingShare
from cleverly.validation import _learner_assessment as la
from cleverly.validation import planned_refits, refute
from cleverly.validation import _density_checks as dc
from cleverly.validation._learner_assessment import (
    _fit_seed,
    _frozen_options,
    _predictions,
    _refit,
    _shared_estimator,
    learner_assessment,
)
from cleverly.validation._learner_refusals import SAMPLING_DESIGN_CONDITION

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
def test_t1_a_sampling_design_is_refused_with_rb2(name: str) -> None:
    fit = kind(name)
    with pytest.raises(CapabilityError) as caught:
        fit.diagnostics.learners()
    refusal = caught.value.refusal
    assert refusal.reason is RefusalReason.IMPLEMENTATION_GAP
    assert refusal.roadmap == "X130"
    assert SAMPLING_DESIGN_CONDITION.format(what="learners()") in str(caught.value)
    assert refusal.alternative == (
        "Read the out-of-fold nuisance fits with diagnostics.nuisance_models()."
    )
    row = fit.diagnostics.capability("learners")
    assert not row.available and row.refusal.roadmap == "X130"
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
        alternatives={"binned": {"treatment": _BinIndexLogit()}, "glm": LogisticRegression()},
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
        "one_vs_rest_",
        "get_params",
        "set_params",
        "fit",
        "steps",
        "_estimator_type",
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
    assert len(seen) == 4  # an atom fit and a hazard fit per fold
    for units, kept in seen:
        assert kept == {u for u in units if keys[u] < 0.5}
    # Mutation: the "ceil(share m) smallest keys" rule keeps different units in the atom fit
    # (which sees every unit of its fold) and the hazard fit (the units off the atom).
    atom_units, hazard_units = seen[0][0], seen[1][0]

    def smallest(units: set[int]) -> set[int]:
        ordered = sorted(units, key=lambda u: keys[u])
        return set(ordered[: math.ceil(0.5 * len(ordered))])

    assert smallest(atom_units) & hazard_units != smallest(hazard_units)


def test_t4_a_screened_pipeline_receives_units_at_its_final_step() -> None:
    received: dict[str, Any] = {}

    class _Recording(_TrainingShare):
        def fit(
            self, X: Any, y: Any, sample_weight: Any = None, groups: Any = None, units: Any = None
        ) -> Any:  # noqa: E501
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
    # Each atom fit (the first fit of a fold) pads the smallest-key atom unit it sees.
    atom_fits = [entry for entry in padded[::2] if entry[0] & set(atom_units.tolist())]
    assert atom_fits
    for seen, units in atom_fits:
        held = [u for u in atom_units.tolist() if u in seen]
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

    def unpadded(self: Any, y: Any, units: Any) -> tuple[np.ndarray, tuple[int, ...]]:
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
