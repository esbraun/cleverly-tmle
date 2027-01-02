"""A policy fitted on each fold's training rows, ``FittedPolicy`` (X75 part (e), plan 2.5).

The fit calls ``fit`` once per outer fold on that fold's training rows and evaluates fold
``v``'s held-out rows under fold ``v``'s returned policy, as a fold-average tuned map does.
T75-e1 checks the point estimate on two copies of the exact grid law against the average
of the exact fold functionals, with the curve of each fold its own Gateaux derivative.
M75-e1 hands ``fit`` every row and M75-e2 one fold's policy in both folds; T75-e1 catches
each.  T75-e2 checks that each fold plan of a longitudinal fitted node reads its training
rows, and M75-e3 (every fold reads every row) fails it.  T75-e3 pins the refusals R75-1,
R75-2, R75-5 and R75-6 before any learner, the one-target rule of a regimen, and the
previews, which never call ``fit``.
"""

from __future__ import annotations

import importlib
import warnings
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression

import tests.discrete_law_policy_point as grid_law
from cleverly import CausalStudy, LongitudinalTreatment, RegimeMean
from cleverly.data.causal_data import CausalData
from cleverly.estimators import TMLE
from cleverly.estimators import _tuned_policies as tuned_module
from cleverly.estimators.serialize import dumps, loads
from cleverly.exceptions import CapabilityError, ConvergenceWarning, DataError, RefusalReason
from cleverly.interventions import (
    DoseQuantile,
    FittedPolicy,
    Incremental,
    JointPolicy,
    ModifiedPolicy,
    Piece,
    Randomizer,
    Shift,
    Stochastic,
)
from cleverly.learners.crossfit import Folds
from cleverly.longitudinal import LTMLE, SDR, DynamicRegimen, LongitudinalError
from cleverly.longitudinal import regimen as regimen_module
from cleverly.longitudinal.data import LongitudinalData
from tests.discrete_law_longitudinal import CellMeans
from tests.discrete_law_longitudinal_multivalue import CellProbabilities

from .. import law_q_point as lawp
from .. import law_q_tuned as lawq
from .. import longitudinal_mtp as mtp
from .test_cluster_jackknife_fitted import (
    ARMS,
    check_replay,
    check_reports,
    known_policy,
    scripted_regimens,
    tilt_frame,
    tilt_pair,
)
from .test_point_tuned_caps import COLUMNS, FOLD_CAPS, _check_fold_average

refute_module = importlib.import_module("cleverly.validation.refute")
LONG_COLUMNS: dict[str, Any] = {
    "outcome": "Y",
    "treatment": ["A1", "A2"],
    "baseline": ["W"],
    "time_varying": [[], ["L2"]],
    "continuous_treatment": ["A1", "A2"],
}


class _Raises(BaseEstimator, RegressorMixin):
    """A learner that fails if a fit reaches it."""

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> _Raises:
        raise AssertionError("a learner was fitted before the refusal")

    def predict(self, X: Any) -> Any:  # pragma: no cover - never reached
        raise AssertionError("unreachable")


def _never(frame: Any) -> Any:
    raise AssertionError("fit was called before the refusal")


def _median_shift(frame: Any) -> Shift:
    """A module-level fit, so that a fit holding it pickles: the shift capped at the median."""
    return Shift(1.0, cap=float(np.median(frame["A"])))


class _Recorder:
    """A fit that records each frame it is handed and returns the next policy in turn."""

    def __init__(self, policies: Any) -> None:
        self.policies = list(policies)
        self.frames: list[Any] = []

    def __call__(self, frame: Any) -> Any:
        self.frames.append(frame)
        return self.policies[len(self.frames) - 1]


def _point_settings(**overrides: Any) -> dict[str, Any]:
    return {
        "q_bounds": (0.0, 1.0),
        "outcome_learner": LinearRegression(),
        "treatment_learner": LogisticRegression(max_iter=500),
        "density_bins": 20,
        "random_state": 1,
        "simultaneous": False,
        "n_folds": 3,
        **overrides,
    }


def _point_fit(policies: Any, frame: pd.DataFrame, **overrides: Any) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return TMLE(policies=policies, **_point_settings(**overrides)).fit(frame, **COLUMNS)


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return lawp.sample(1500, 11)


# ------------------------------------------------------------------ the exact law (T75-e1)


def _on_two_copies(monkeypatch: pytest.MonkeyPatch, fit: Any) -> Any:
    """The fold average on two copies of the exact unit grid law, each copy one fold."""
    one = grid_law.UNIT.frame()
    data = pd.concat([one, one], ignore_index=True)
    owner = np.repeat([0, 1], len(one))
    monkeypatch.setattr(
        TMLE, "_folds", lambda self, prepared, seed=None: Folds(assignment=owner, n_folds=2)
    )
    settings = {
        "outcome_learner": CellMeans(),
        "treatment_learner": CellProbabilities(),
        "n_folds": 2,
        "g_bounds": (1e-8, 1.0 - 1e-8),
        "simultaneous": False,
        "policies": [FittedPolicy("tuned", fit=fit, target="fold_average")],
    }
    with warnings.catch_warnings(), mtp.exact_bins():
        warnings.simplefilter("ignore")
        return TMLE(**settings).fit(data, **COLUMNS).single()


def _grid_fit() -> _Recorder:
    """Fold k's policy is the shift capped at ``FOLD_CAPS[k]``, a choice from a grid of two."""
    return _Recorder([Shift(1.0, cap=cap) for cap in FOLD_CAPS])


def _check_training_frames(recorder: _Recorder) -> None:
    """Each call read one copy: the training rows only, with the outcome."""
    assert len(recorder.frames) == 2
    for frame in recorder.frames:
        assert len(frame) == grid_law.N
        assert {"Y", "A", "W"} <= set(frame.columns)


@pytest.mark.usefixtures("exact_grid_law")
def test_t75_e1_the_fitted_fold_average_is_the_average_of_exact_fold_functionals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder = _grid_fit()
    result = _on_two_copies(monkeypatch, recorder)
    _check_fold_average(result)
    _check_training_frames(recorder)
    maps = result.nuisance.policies.fold_policies
    assert [policy.cap for policy in maps[0]] == list(FOLD_CAPS)
    assert [policy.name for policy in maps[0]] == ["tuned [fold 1]", "tuned [fold 2]"]


@pytest.mark.usefixtures("exact_grid_law")
def test_m75_e1_a_fit_on_every_row_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """M75-e1: ``fit`` is handed every row, and T75-e1's frame check catches it."""
    to_frame = CausalData.to_frame
    monkeypatch.setattr(CausalData, "to_frame", lambda self, rows=None: to_frame(self))
    recorder = _grid_fit()
    _on_two_copies(monkeypatch, recorder)
    with pytest.raises(AssertionError):
        _check_training_frames(recorder)


@pytest.mark.usefixtures("exact_grid_law")
def test_m75_e2_one_fold_policy_everywhere_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """M75-e2: fold 1's policy in both folds, and T75-e1 catches it."""
    fit_policy = tuned_module.fit_policy
    first: list[Any] = []

    def frozen(fitted: Any, frame: Any, fold: int) -> Any:
        first.append(fit_policy(fitted, frame, fold))
        return replace(first[0], name=first[-1].name)

    monkeypatch.setattr(tuned_module, "fit_policy", frozen)
    result = _on_two_copies(monkeypatch, _grid_fit())
    with pytest.raises(AssertionError):
        _check_fold_average(result)


def test_a_point_fit_reads_each_fold_training_rows(frame: pd.DataFrame) -> None:
    """On a sample: each call reads one fold's training rows, as the data frame holds them."""
    recorder = _Recorder([Shift(1.0, cap=None), Shift(0.5, cap=None), Shift(0.25, cap=None)])
    result = _point_fit(
        [FittedPolicy("fitted", fit=recorder, target="fold_average"), Shift(0.0, cap=None)],
        frame,
    ).single()
    assert "ey_policy[fitted, fold average]" in result.estimates
    folds = result.nuisance.folds
    for k, (train, _) in enumerate(folds):
        seen = recorder.frames[k]
        np.testing.assert_allclose(seen["Y"].to_numpy(), frame["Y"].to_numpy()[train])
        np.testing.assert_allclose(seen["A"].to_numpy(), frame["A"].to_numpy()[train])
    maps = result.nuisance.policies.fold_policies
    assert [policy.delta for policy in maps[0]] == [1.0, 0.5, 0.25]
    assert maps[1] is None
    rows = np.asarray(result.nuisance.policies.component_rows)
    owner = np.asarray(folds.assignment)
    for k in range(3):
        np.testing.assert_array_equal(rows[:, k], owner == k)


def test_a_fitted_fit_round_trips_its_fold_maps(frame: pd.DataFrame) -> None:
    """``dumps`` and ``loads`` keep the fold maps, and the band check reads them after."""
    policies = [
        FittedPolicy("fitted", fit=_median_shift, target="fold_average"),
        Shift(1.0, cap=DoseQuantile(0.5), target="fold_average", name="tuned"),
        Shift(0.0, cap=None),
    ]
    result = _point_fit(policies, frame).single()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        loaded = loads(dumps(result))
    stored = result.nuisance.policies.fold_policies
    again = loaded.nuisance.policies.fold_policies
    assert again == stored
    maps = refute_module._evaluated_maps(loaded, tuple(policies))
    assert len(maps) == 3 + 3 + 1
    train = next(iter(result.nuisance.folds))[0]
    assert maps[0].cap == pytest.approx(float(np.median(frame["A"].to_numpy()[train])))


# ------------------------------------------------------------------ refusals (T75-e3)


def test_r75_1_the_population_target_is_refused_at_construction() -> None:
    with pytest.raises(CapabilityError, match="declares no pathwise derivative") as caught:
        FittedPolicy("p", fit=_never, target="population")
    assert caught.value.refusal.reason is RefusalReason.INFERENCE_GAP


def test_a_fitted_policy_declares_its_target() -> None:
    with pytest.raises(CapabilityError, match="which parameter it estimates is a declaration"):
        TMLE(policies=[FittedPolicy("p", fit=_never)])


def test_r75_2_an_estimated_policy_is_redirected_to_a_fitted_policy() -> None:
    policy = ModifiedPolicy("m", apply=lambda a, h: a, policy_kind="estimated")
    with pytest.raises(CapabilityError, match=r"FittedPolicy\(name, fit=") as caught:
        TMLE(policies=[policy])
    assert caught.value.refusal.reason is RefusalReason.API_REDIRECTION


R75_5 = [
    ({"cv_evaluation": True}, "cv_evaluation=True"),
    ({"targeting_scheme": "fold"}, "targeting_scheme='fold'"),
    ({"n_bootstrap": 50}, "the bootstrap on the fold-average target"),
    ({"repeats": 2}, "repeated splits on the fold-average target"),
    ({"n_folds": 1, "cross_fit": False}, "needs a cross-fitted fit"),
]


@pytest.mark.parametrize(("settings", "text"), R75_5)
def test_r75_5_a_point_fitted_policy_meets_the_fold_average_refusals(
    frame: pd.DataFrame, settings: dict[str, Any], text: str
) -> None:
    with pytest.raises(CapabilityError, match=text.replace("(", r"\(").replace(")", r"\)")) as err:
        _point_fit(
            [FittedPolicy("p", fit=_never, target="fold_average")],
            frame,
            outcome_learner=_Raises(),
            treatment_learner=_Raises(),
            **settings,
        )
    assert "fitted policy" in str(err.value) or "FittedPolicy" in str(err.value)


RETURNED = [
    Shift(1.0, cap=DoseQuantile(0.5), target="fold_average"),
    ModifiedPolicy("m", apply=lambda a, h: a, policy_kind="estimated"),
    FittedPolicy("inner", fit=_never, target="fold_average"),
    "not a policy",
]


@pytest.mark.parametrize("returned", RETURNED, ids=["tuned", "estimated", "fitted", "string"])
def test_r75_6_a_fit_returns_a_fixed_known_policy(frame: pd.DataFrame, returned: Any) -> None:
    with pytest.raises(CapabilityError, match="which is not a known policy") as caught:
        _point_fit(
            [FittedPolicy("p", fit=lambda _: returned, target="fold_average")],
            frame,
            outcome_learner=_Raises(),
            treatment_learner=_Raises(),
        )
    assert caught.value.refusal.reason is RefusalReason.INVALID_DECLARATION
    assert "the fit of fold 1 returned" in str(caught.value)


def test_a_point_preview_never_calls_fit(frame: pd.DataFrame) -> None:
    policies = [FittedPolicy("p", fit=_never, target="fold_average"), Shift(0.0, cap=None)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plan = TMLE(policies=policies, **_point_settings())._planned_fits(frame, **COLUMNS)
    (row,) = [row for row in plan.rows if row.role == "fitted policy"]
    assert row.fits == 3
    assert "fit_policy" in plan.unpreviewed


def test_the_classifier_route_counts_each_fold_policy_branch(
    frame: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The classifier preview is unpreviewed; the fit stacks ``V`` returned policies."""
    tmle_module = importlib.import_module("cleverly.estimators.tmle")
    fit_nuisances = tmle_module.fit_nuisances
    stacked: list[Any] = []

    def spy(*args: Any, **kwargs: Any) -> Any:
        stacked.append(tuple(kwargs["policies"]))
        return fit_nuisances(*args, **kwargs)

    monkeypatch.setattr(tmle_module, "fit_nuisances", spy)
    policies = [
        FittedPolicy("p", fit=_median_shift, target="fold_average"),
        Shift(0.0, cap=None),
    ]
    settings = _point_settings(ratio="classifier")
    del settings["density_bins"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        engine = TMLE(policies=policies, **settings)
        plan = engine._planned_fits(frame, **COLUMNS)
        result = engine.fit(frame, **COLUMNS).single()
    assert "fit_policy" in plan.unpreviewed
    assert len(result.nuisance.policies.fold_policies[0]) == 3
    (expanded,) = stacked
    assert [policy.name for policy in expanded[:3]] == [f"p [fold {k}]" for k in (1, 2, 3)]
    assert len(expanded) == 3 + 1


# ------------------------------------------------------------------ longitudinal (T75-e2)


def _long_settings(**overrides: Any) -> dict[str, Any]:
    return {
        "q_bounds": (0.0, 1.0),
        "outcome_learner": LinearRegression(),
        "pseudo_learner": LinearRegression(),
        "treatment_learner": LogisticRegression(max_iter=500),
        "density_bins": 20,
        "random_state": 1,
        "simultaneous": False,
        "n_folds": 3,
        **overrides,
    }


def _long_fit(regimens: Any, frame: pd.DataFrame, estimator: type = LTMLE, **overrides: Any) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return estimator(regimens, **_long_settings(**overrides)).fit(frame, **LONG_COLUMNS)


def _median_node(column: str, seen: list[Any]) -> Any:
    def fit(frame: Any) -> Shift:
        seen.append(frame)
        return Shift(1.0, cap=float(np.median(frame[column])))

    return fit


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    return lawq.sample(1500, 11)


class _Plans:
    """The plans each longitudinal fit resolves, recorded by monkeypatch."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from cleverly.longitudinal import estimator as estimator_module

        self.plans: list[Any] = []
        self.folds: Any = None
        resolve = estimator_module.resolve_tuned_plans

        def resolved(regimens: Any, data: Any, folds: Any, held: Any = None) -> Any:
            plans = resolve(regimens, data, folds, held)
            self.plans.append(plans)
            self.folds = folds
            return plans

        monkeypatch.setattr(estimator_module, "resolve_tuned_plans", resolved)


def _fitted_regimen(seen: tuple[list[Any], list[Any]]) -> DynamicRegimen:
    return DynamicRegimen(
        "fitted",
        (
            FittedPolicy("n1", fit=_median_node("A1", seen[0]), target="fold_average"),
            FittedPolicy("n2", fit=_median_node("A2", seen[1]), target="fold_average"),
        ),
    )


def _check_fold_plans(log: _Plans, panel: pd.DataFrame) -> None:
    """T75-e2: fold k's plan caps each node at its training rows' median dose."""
    (plan,) = log.plans[-1]
    assert plan.fold_average
    for k, (train, _) in enumerate(log.folds):
        for time in (1, 2):
            cap = float(plan.fold_plans[k].regimen.plan[time - 1].cap)
            assert cap == pytest.approx(float(np.median(panel[f"A{time}"].to_numpy()[train])))


@pytest.mark.parametrize("estimator", [LTMLE, SDR])
def test_t75_e2_each_fitted_node_reads_its_training_rows(
    panel: pd.DataFrame, monkeypatch: pytest.MonkeyPatch, estimator: type
) -> None:
    log = _Plans(monkeypatch)
    seen: tuple[list[Any], list[Any]] = ([], [])
    result = _long_fit([_fitted_regimen(seen)], panel, estimator)
    _check_fold_plans(log, panel)
    assert "ey_regimen[fitted, fold average]" in result.estimates
    assert [len(frame) for frame in seen[0]] == [len(train) for train, _ in log.folds]
    assert {"W", "A1", "Y"} <= set(seen[0][0].columns)
    assert {"W", "L2", "A1", "A2", "Y"} <= set(seen[1][0].columns)


def test_m75_e3_every_fold_reading_every_row_fails(
    panel: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M75-e3: each fold's fit reads every row, and T75-e2 catches it."""
    fitted_frame = regimen_module._fitted_frame
    monkeypatch.setattr(
        regimen_module,
        "_fitted_frame",
        lambda data, time, rows: fitted_frame(data, time, np.ones_like(rows, dtype=bool)),
    )
    log = _Plans(monkeypatch)
    _long_fit([_fitted_regimen(([], []))], panel)
    with pytest.raises(AssertionError):
        _check_fold_plans(log, panel)


def _never_regimen() -> DynamicRegimen:
    return DynamicRegimen(
        "fitted", (FittedPolicy("n1", fit=_never, target="fold_average"), Shift(0.0, cap=None))
    )


LONG_R75_5 = [
    ({"n_bootstrap": 2}, "refuses the full-refit bootstrap"),
    ({"repeats": 2}, "repeats above 1 is not combined with target='fold_average'"),
    ({"n_folds": 1}, "needs a cross-fitted fit"),
]


@pytest.mark.parametrize(("settings", "text"), LONG_R75_5)
def test_r75_5_a_fitted_node_meets_the_fold_average_refusals(
    panel: pd.DataFrame, settings: dict[str, Any], text: str
) -> None:
    regimen = _never_regimen()
    if "n_bootstrap" in settings:
        # A valid callback leaves the bootstrap as the only fault.
        regimen = DynamicRegimen(
            "fitted",
            (
                FittedPolicy("n1", fit=_median_node("A1", []), target="fold_average"),
                Shift(0.0, cap=None),
            ),
        )
    with pytest.raises(CapabilityError, match=text) as caught:
        _long_fit(
            [regimen],
            panel,
            outcome_learner=_Raises(),
            pseudo_learner=_Raises(),
            treatment_learner=_Raises(),
            **settings,
        )
    # R75-1 refuses the population target of a fitted policy, so no alternative offers it.
    assert "target='population'" not in str(caught.value)


def test_r75_5_a_fitted_node_refuses_a_working_model(panel: pd.DataFrame) -> None:
    """A working model would project targets that depend on the split; the alternative offers
    no population target, which R75-1 refuses for a fitted policy."""
    from cleverly.msm import MSM

    model = MSM(
        design=lambda label, horizon, w: np.ones((len(w), 1)),
        terms=("intercept",),
        design_kind="known",
    )
    regimen = DynamicRegimen(
        "fitted",
        (
            FittedPolicy("n1", fit=_median_node("A1", []), target="fold_average"),
            Shift(0.0, cap=None),
        ),
    )
    with pytest.raises(CapabilityError, match="is not combined with msm=") as caught:
        _long_fit(
            [regimen],
            panel,
            msm=model,
            outcome_learner=_Raises(),
            pseudo_learner=_Raises(),
            treatment_learner=_Raises(),
        )
    assert caught.value.refusal.reason is RefusalReason.DIFFERENT_ESTIMAND
    assert "target='population'" not in (caught.value.refusal.alternative or "")


def test_r75_6_a_fitted_node_returns_a_fixed_known_policy(panel: pd.DataFrame) -> None:
    regimen = DynamicRegimen(
        "fitted",
        (
            FittedPolicy(
                "n1",
                fit=lambda _: Shift(1.0, cap=DoseQuantile(0.5), target="population"),
                target="fold_average",
            ),
            Shift(0.0, cap=None),
        ),
    )
    with pytest.raises(CapabilityError, match="the fit of fold 1 returned"):
        _long_fit([regimen], panel, outcome_learner=_Raises(), treatment_learner=_Raises())


def test_a_regimen_mixing_a_fitted_and_a_population_node_declares_two_targets(
    panel: pd.DataFrame,
) -> None:
    regimen = DynamicRegimen(
        "mixed",
        (
            FittedPolicy("n1", fit=_never, target="fold_average"),
            Shift(1.0, cap=DoseQuantile(0.5), target="population"),
        ),
    )
    with pytest.raises(CapabilityError, match="declares the targets"):
        _long_fit([regimen], panel, outcome_learner=_Raises(), treatment_learner=_Raises())


def test_a_longitudinal_preview_never_calls_fit(panel: pd.DataFrame) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plan = LTMLE([_never_regimen()], **_long_settings())._planned_fits(panel, **LONG_COLUMNS)
    (row,) = [row for row in plan.rows if row.role == "fitted policy"]
    assert row.fits == 3
    assert "fit_policy" in plan.unpreviewed


_KEEP = ModifiedPolicy("keep", apply=lambda a, h: np.asarray(a), policy_kind="known")
_ZERO = ModifiedPolicy("zero", apply=lambda a, h: np.zeros(len(a)), policy_kind="known")


def _alternating(*policies: Any) -> FittedPolicy:
    choices = iter(policies)
    return FittedPolicy("alternate", fit=lambda frame: next(choices), target="fold_average")


@pytest.fixture
def balanced(monkeypatch: pytest.MonkeyPatch) -> pd.DataFrame:
    """Each fold contains whole copies of the uniform law, with unequal fold sizes."""
    from cleverly.longitudinal import estimator

    grid = pd.MultiIndex.from_product(
        [range(2), range(3), range(2), range(4)], names=["A", "B", "C", "U"]
    ).to_frame(index=False)
    owner = np.repeat(np.arange(4), len(grid) * np.array([2, 3, 4, 5]))
    folds = Folds(assignment=owner, n_folds=4)
    monkeypatch.setattr(
        estimator._SequentialEstimator, "_folds", lambda self, data, seed=None: folds
    )
    frame = pd.concat([grid] * 14, ignore_index=True)
    frame["Y"] = frame.B.astype(float)
    frame["W"] = frame.U % 2
    frame["fold"] = owner
    return frame


def _balanced_fit(
    frame: pd.DataFrame,
    estimator: type,
    node: Any,
    *,
    constant: bool = False,
    survival: bool = False,
) -> Any:
    treatments = ["A", "B", "C"] if survival else ["A", "B"]
    plan = (_KEEP, node, _KEEP) if survival else (_KEEP, node)
    g = {
        name: {a: np.full(len(frame), 1 / k) for a in range(k)}
        for name, k in zip(treatments, [2, 3, 2][: len(treatments)], strict=True)
    }
    learner = DummyRegressor() if constant else CellMeans()
    options = _long_settings(
        n_folds=4,
        outcome_learner=learner,
        pseudo_learner=learner,
        q_bounds=None if survival or frame.Y.isin([0, 1]).all() else (-1.0, 3.0),
        horizons=[3] if survival else None,
    )
    return estimator([DynamicRegimen("q", plan)], **options).fit(
        frame,
        treatment=treatments,
        baseline=["W"],
        outcome=("Y1", "Y2", "Y3") if survival else "Y",
        treatment_probabilities=g,
    )


@pytest.mark.parametrize("estimator", [LTMLE, SDR])
@pytest.mark.parametrize("reverse", [False, True])
def test_categorical_fold_means(balanced: pd.DataFrame, estimator: type, reverse: bool) -> None:
    order = (_ZERO, _KEEP) if reverse else (_KEEP, _ZERO)
    result = _balanced_fit(balanced, estimator, _alternating(*order, *order))
    expected = [float(k % 2 == int(reverse)) for k in range(4)]
    # Uniform B has mean one. Exact cell averages need only floating-point slack.
    assert next(iter(result.estimates.values())).psi == pytest.approx(np.mean(expected), abs=1e-12)
    fit = next(iter(loads(dumps(result)).fits.values()))
    # The fit stores fold means scaled from [-1, 3] to [0, 1].
    np.testing.assert_allclose(4 * np.asarray(fit.fold_estimates) - 1, expected, rtol=0, atol=1e-12)
    assigned = np.where(balanced.fold % 2 == int(reverse), balanced.B, 0)
    np.testing.assert_array_equal(fit.policy[1], np.eye(3)[assigned])


@pytest.mark.parametrize("estimator", [LTMLE, SDR])
@pytest.mark.parametrize("equal", [True, False])
def test_categorical_fold_numerators(balanced: pd.DataFrame, estimator: type, equal: bool) -> None:
    mixed = ModifiedPolicy(
        "mix",
        apply=lambda a, h, e: np.asarray(a) * e,
        randomizer=Randomizer((0, 1), (0.75, 0.25)),
        policy_kind="known",
    )
    result = _balanced_fit(
        balanced,
        estimator,
        _alternating(*((mixed,) * 4 if equal else (_KEEP, mixed, _ZERO, mixed))),
        constant=True,
    )
    fit = next(iter(result.fits.values()))
    # A constant regression leaves the entire shift to the ratio. Allow for the
    # logistic solver (1e-10 on a scaled score), undoing the outcome range
    # of four and the smallest fold share of 1/7 at each of two visits.
    keep = np.full(4, 0.25) if equal else np.array([1.0, 0.25, 0.0, 0.25])
    assert next(iter(result.estimates.values())).psi == pytest.approx(keep.mean(), abs=6e-9)
    p = keep[balanced.fold]
    from cleverly.validation._learner_longitudinal import balance_components
    from cleverly.validation._weight_longitudinal import _mtp_probabilities, _plans

    repeat = result
    assert balance_components(repeat) == []
    masses = _mtp_probabilities(_plans(repeat)[0], 2, np.full((len(p), 3), 1 / 3))
    np.testing.assert_allclose(masses, np.column_stack([1 - p + p / 3, p / 3, p / 3]))
    ratio = p + (1 - p) * 3 * (balanced.B == 0)
    np.testing.assert_allclose(fit.node_ratio[:, 1], ratio, rtol=0, atol=1e-14)
    np.testing.assert_allclose(fit.cumulative_numerator[:, 1], ratio / 6, rtol=0, atol=1e-14)


def test_categorical_fold_record(balanced: pd.DataFrame) -> None:
    """The record of a contrast gives each held-out row the probabilities of its own fold."""
    mixed = ModifiedPolicy(
        "mix",
        apply=lambda a, h, e: np.asarray(a) * e,
        randomizer=Randomizer((0, 1), (0.75, 0.25)),
        policy_kind="known",
    )
    frame = balanced.assign(Y=(balanced.U <= balanced.B).astype(int))
    result = _balanced_fit(frame, LTMLE, _alternating(_KEEP, mixed, _ZERO, mixed), constant=True)
    record = next(iter(result.estimates.values()))._record
    keep = np.array([1.0, 0.25, 0.0, 0.25])[frame.fold][:, None]
    # B is uniform on three levels. The rest of the mass goes to level 0.
    expected = keep / 3 + (1 - keep) * np.array([1.0, 0.0, 0.0])
    np.testing.assert_allclose(record.chances[1], expected, rtol=0, atol=1e-14)


def test_categorical_fold_survival(balanced: pd.DataFrame) -> None:
    frame = balanced.assign(Y1=0, Y2=0, Y3=(balanced.U <= balanced.B).astype(int))
    result = _balanced_fit(frame, LTMLE, _alternating(_KEEP, _ZERO, _KEEP, _KEEP), survival=True)
    fit = next(f for f in result.fits.values() if f.horizon == 3)
    # The event risk is (1+B)/4. Three folds keep B, one sets it to zero.
    # Allow one solver tolerance (1e-10) per visit on this unit scale.
    assert next(iter(result.estimates.values())).psi == pytest.approx(
        (3 * 0.5 + 0.25) / 4, abs=3e-10
    )
    ratio = np.where(frame.fold == 1, 3 * (frame.B == 0), 1)
    np.testing.assert_allclose(fit.steps[2].clever, ratio, rtol=0, atol=1e-14)


@pytest.mark.parametrize("estimator", [LTMLE, SDR])
@pytest.mark.parametrize(
    ("route", "randomized"), [("classifier", False), ("classifier", True), ("density", True)]
)
def test_categorical_fold_mixed(
    balanced: pd.DataFrame, estimator: type, randomized: bool, route: str
) -> None:
    frame = balanced.assign(D=balanced.U + 4.0 * balanced.A + 8.0 * balanced.C)
    keep, off = [JointPolicy(p.name, {"B": p}, policy_kind="known") for p in (_KEEP, _ZERO)]

    def mix(p: float) -> JointPolicy:
        return JointPolicy(
            "mix",
            {"keep": keep.components, "off": off.components},
            randomizer=Randomizer(("keep", "off"), (p, 1 - p)),
            policy_kind="known",
        )

    policies = (keep, mix(0.75), mix(0.25), off) if randomized else (keep, off, keep, off)
    regimen = DynamicRegimen("q", (_KEEP, _alternating(*policies)))
    result = estimator(
        [regimen],
        **_long_settings(
            n_folds=4,
            q_bounds=(-1.0, 3.0),
            ratio=route,
            density_bins=4 if route == "density" else None,
            treatment_learner=CellProbabilities(),
        ),
    ).fit(
        frame, treatment=["A", ["B", "D"]], continuous_treatment=["D"], baseline=["W"], outcome="Y"
    )
    # The categorical component is uniform at every dose. The off policy triples mass at zero.
    fit = next(iter(result.fits.values()))
    keep_rates = [1.0, 0.75, 0.25, 0.0] if randomized else [1.0, 0.0, 1.0, 0.0]
    p = np.asarray(keep_rates)[frame.fold]
    ratio = p + (1 - p) * 3 * (frame.B == 0)
    np.testing.assert_allclose(fit.node_ratio[:, 1], ratio, rtol=0, atol=1e-12)
    if randomized:
        second = np.choose(frame.fold, [0.0, 0.25, 0.75, 0.0])
        np.testing.assert_array_equal(fit.policy[1], np.column_stack([1 - second, second]))
    assert next(iter(result.estimates.values())).psi == pytest.approx(
        np.mean(keep_rates), abs=1e-12
    )


def test_categorical_fold_collapsed_rule(balanced: pd.DataFrame) -> None:
    """Only Stochastic enters the rule collapse, so exercise the resolver directly."""
    from cleverly.longitudinal import LongitudinalData

    data = LongitudinalData.from_frame(balanced, treatment=["A"], baseline=["W"], outcome="Y")
    folds = Folds(assignment=balanced.fold.to_numpy(), n_folds=4)

    def resolve(p: float) -> Any:
        node = Stochastic(lambda h: np.tile([1 - p, p], (len(h), 1)), "draw", density_kind="known")
        return regimen_module._resolve_plan(DynamicRegimen("q", (node,)), data, collapse=True)

    rule, draw = resolve(0.0), resolve(0.5)
    plan = regimen_module._stitched_plan(rule.regimen, (rule, draw, draw, draw), folds, ())
    p = np.where(balanced.fold == 0, 0.0, 0.5)
    np.testing.assert_array_equal(plan.policy_at(1), np.column_stack([1 - p, p]))
    np.testing.assert_array_equal(plan.values, draw.values)
    assert not plan.point_mass_nodes


def test_categorical_fold_after_tuned_dose(balanced: pd.DataFrame) -> None:
    # Give each dose all three B levels, so the shift cannot change their mean.
    dose = np.random.default_rng(5).normal(size=(len(balanced) // 24, 1, 8))
    frame = balanced.assign(D=np.tile(dose, (1, 3, 1)).ravel())
    cap = Shift(0.1, cap=DoseQuantile(0.5), target="fold_average")

    def fit(node: Any) -> Any:
        return LTMLE(
            [DynamicRegimen("q", (cap, node))], **_long_settings(n_folds=4, q_bounds=(-1.0, 3.0))
        ).fit(frame, treatment=["D", "B"], continuous_treatment=["D"], baseline=["W"], outcome="Y")

    fixed = fit(_KEEP)
    same = fit(_alternating(*([_KEEP] * 4)))
    a, b = (next(iter(r.estimates.values())) for r in (fixed, same))
    assert a.psi == b.psi
    assert a.plugin_std_error == b.plugin_std_error
    np.testing.assert_array_equal(
        next(iter(fixed.fits.values())).node_ratio, next(iter(same.fits.values())).node_ratio
    )
    # B is independent of the dose in the law. The second visit's regression
    # is exactly B and the first carries the fold mean to solver precision.
    changed = fit(_alternating(_KEEP, _ZERO, _KEEP, _ZERO))
    assert next(iter(changed.estimates.values())).psi == pytest.approx(0.5, abs=1e-8)


def _reflect(p: float) -> ModifiedPolicy:
    identity = (Piece(-np.inf, np.inf),)
    if p == 0:
        return ModifiedPolicy("keep", pieces=identity, policy_kind="known")
    reflect = (
        Piece(-np.inf, 0.0, lambda a, h: -a, lambda b, h: -b, lambda b, h: -np.ones_like(b)),
        Piece(0.0, np.inf),
    )
    return ModifiedPolicy(
        "reflect",
        pieces={0: identity, 1: reflect},
        randomizer=Randomizer((0, 1), (1 - p, p)),
        policy_kind="known",
    )


@pytest.mark.parametrize("estimator", [LTMLE, SDR])
@pytest.mark.parametrize("route", ["classifier", "density"])
@pytest.mark.parametrize(
    "rates", [(0.5, 0.5), (0.75, 0.25), (0.25, 0.75), (0.0, 0.75), (0.75, 0.0)]
)
@pytest.mark.parametrize("constant", [False, True])
def test_dose_fold_law(
    balanced: pd.DataFrame, estimator: type, route: str, rates: tuple[float, float], constant: bool
) -> None:
    """Reflect negative doses with probability p. The induced ratio is 1 +/- p."""
    index = 4 * balanced.B + balanced.U
    dose = np.sign(index - 5.5) * (4 * (index % 6) + 2 * balanced.A + balanced.C + 0.5) / 24
    frame = balanced.assign(D=dose, Y=dose, W=balanced.C)
    node = _alternating(*(_reflect(p) for p in rates * 2))
    learner = DummyRegressor() if constant else LinearRegression()
    result = estimator(
        [DynamicRegimen("q", (_KEEP, node))],
        **_long_settings(
            n_folds=4,
            q_bounds=(-2.0, 2.0),
            ratio=route,
            density_bins=4 if route == "density" else None,
            treatment_learner=CellMeans(),
            outcome_learner=learner,
            pseudo_learner=learner,
        ),
    ).fit(frame, treatment=["A", "D"], continuous_treatment=["D"], baseline=["W"], outcome="Y")
    fit = next(iter(result.fits.values()))
    # The 48 symmetric midpoints have mean absolute dose 1/2.
    # Allow for the solver on the four-unit outcome range and unequal folds.
    expected = np.asarray(rates * 2) / 2
    assert next(iter(result.estimates.values())).psi == pytest.approx(expected.mean(), abs=6e-9)
    np.testing.assert_allclose(4 * np.asarray(fit.fold_estimates) - 2, expected, rtol=0, atol=6e-9)
    p = np.asarray(rates * 2)[frame.fold]
    np.testing.assert_allclose(fit.node_ratio[:, 1], 1 + p * np.sign(dose), rtol=0, atol=1e-12)
    np.testing.assert_array_equal(fit.policy[1], np.column_stack([1 - p, p]))
    plan = result.repeats[0].replay_recipe.plans[0]
    from cleverly.validation._learner_longitudinal import balance_components

    ((_, ratio, columns, rows),) = balance_components(
        result, {"dose": lambda a, h, t: a, "square": lambda a, h, t: a**2}
    )
    assert rows.all()
    np.testing.assert_allclose(ratio, fit.node_ratio[:, 1], atol=1e-12)
    for j, values in enumerate([dose, dose**2], start=-2):
        expected_column = (1 - p) * values + p * abs(values)
        np.testing.assert_allclose(columns.right[:, j], expected_column, atol=1e-15)
        assert np.mean(ratio * columns.left[:, j]) == pytest.approx(
            np.mean(expected_column), abs=1e-12
        )
    scaled = np.tanh(dose / dose.std(ddof=0))
    np.testing.assert_allclose(columns.right[:, 1], (1 - p) * scaled + p * abs(scaled), atol=1e-14)
    stay, moved = plan.carry_targets(2)
    np.testing.assert_array_equal(stay, dose)
    np.testing.assert_array_equal(moved, np.where(p > 0, np.abs(dose), dose))


@pytest.mark.parametrize("estimator", [LTMLE, SDR])
@pytest.mark.parametrize("supported", [True, False])
def test_categorical_fold_level_support(
    monkeypatch: pytest.MonkeyPatch, estimator: type, supported: bool
) -> None:
    """Each fold's training rows need the levels of that fold's policy, and no others.

    Only the rows fold 1 holds out have level 2, so fold 1 trains on none.
    """
    from cleverly.longitudinal import estimator as module

    grid = pd.MultiIndex.from_product([range(2), range(6)], names=["A", "U"]).to_frame(index=False)
    frame = pd.concat([grid] * 20, ignore_index=True)
    owner = np.repeat([0, 1], len(frame) // 2)
    frame["B"] = np.where(owner == 0, frame.U % 3, frame.U % 2)
    frame["Z"] = owner * (frame.U // 3)
    frame["Y"] = frame.B.astype(float)
    folds = Folds(assignment=owner, n_folds=2)
    monkeypatch.setattr(module._SequentialEstimator, "_folds", lambda self, data, seed=None: folds)
    capped = ModifiedPolicy("cap", apply=lambda a, h: np.minimum(a, 1), policy_kind="known")
    two = ModifiedPolicy("two", apply=lambda a, h: np.full(len(a), 2.0), policy_kind="known")
    # Only training rows of fold 1 have Z = 1, so no held-out row shows the missing level.
    reach = ModifiedPolicy(
        "reach",
        apply=lambda a, h: np.where(np.asarray(h["Z"]) == 1, 2, np.minimum(a, 1)),
        policy_kind="known",
    )
    node = _alternating(capped, two) if supported else _alternating(reach, capped)
    g = {
        "A": {a: np.full(len(frame), 0.5) for a in range(2)},
        "B": {b: np.full(len(frame), 1 / 3) for b in range(3)},
    }

    def fit() -> Any:
        return estimator(
            [DynamicRegimen("q", (_KEEP, node))], **_long_settings(n_folds=2, q_bounds=(-1.0, 3.0))
        ).fit(frame, treatment=["A", "B"], baseline=["Z"], outcome="Y", treatment_probabilities=g)

    if not supported:
        with pytest.raises(LongitudinalError, match="puts probability on 2 at time 2"):
            fit()
        return
    # Fold 1 holds out B uniform on 0, 1, 2, capped at 1: mean 2/3. Fold 2 sets B to 2.
    assert next(iter(fit().estimates.values())).psi == pytest.approx((2 / 3 + 2) / 2, abs=1e-8)


@pytest.mark.parametrize("estimator", [LTMLE, SDR])
def test_balance_shift(balanced: pd.DataFrame, estimator: type) -> None:
    from cleverly.validation._learner_longitudinal import balance_components

    shifts = (0.1, 0.2, 0.3, 0.4)
    frame = balanced.assign(D=np.random.default_rng(5).normal(size=len(balanced)))
    node = _alternating(*(Shift(x, cap=None) for x in shifts))
    result = estimator(
        [DynamicRegimen("q", (_KEEP, node))], **_long_settings(n_folds=4, q_bounds=(-1.0, 3.0))
    ).fit(frame, treatment=["A", "D"], baseline=["W"], continuous_treatment=["D"], outcome="Y")
    ((_, _, columns, _),) = balance_components(result, {"dose": lambda a, h, t: a})
    np.testing.assert_allclose(columns.right[:, -1], frame.D + np.asarray(shifts)[frame.fold])


@pytest.mark.parametrize("estimator", [TMLE, LTMLE, SDR])
@pytest.mark.parametrize("case", ["fitted", "cap", "population", "underflow", "tiny"])
@pytest.mark.parametrize("operation", ["_planned_fits", "fit"])
def test_weightless_fold(
    monkeypatch: pytest.MonkeyPatch, estimator: type, case: str, operation: str
) -> None:
    from cleverly.exceptions import DataError

    n = 180
    rng = np.random.default_rng(0)
    owner = np.arange(n) % 3
    frame = pd.DataFrame(
        {
            "W": rng.normal(size=n),
            "A": rng.normal(size=n),
            "Y": rng.uniform(size=n),
            "w": (owner != 1).astype(float),
            "id": np.arange(n) % 30,
        }
    )
    folds = Folds(assignment=owner, n_folds=3)
    monkeypatch.setattr(estimator, "_folds", lambda self, data, seed=None: folds)
    if case in ("underflow", "tiny"):
        small = 1e-30 if case == "tiny" and operation == "fit" else np.nextafter(0.0, 1.0)
        frame["w"] = np.where(owner == 1, small, 4 if case == "underflow" else 1)
    population = case == "population"
    policy: Any = (
        FittedPolicy("p", fit=_never, target="fold_average")
        if case == "fitted"
        else Shift(
            0.2, cap=DoseQuantile(0.9), target="population" if population else "fold_average"
        )
    )
    options = (
        {}
        if population or case == "tiny"
        else {"outcome_learner": _Raises(), "treatment_learner": _Raises()}
    )
    columns: dict[str, Any] = {"outcome": "Y", "weights": "w"}
    if estimator is TMLE:
        model = estimator(policies=[policy], **_point_settings(**options))
        columns.update(treatment="A", covariates=["W"], treatment_kind="continuous")
    else:
        model = estimator([DynamicRegimen("q", (policy,))], **_long_settings(**options))
        columns.update(treatment=["A"], baseline=["W"], continuous_treatment=["A"])
        if case == "fitted":
            columns["id"] = "id"
    if population or case == "tiny":
        getattr(model, operation)(frame, **columns)
    else:
        with pytest.raises(DataError, match=r"\[1\]") as caught:
            getattr(model, operation)(frame, **columns)
        assert caught.value.refusal.alternative
        if case == "underflow":
            assert "after scaling to the sample size" in str(caught.value)


@pytest.mark.parametrize("estimator", [LTMLE, SDR])
@pytest.mark.parametrize("operation", ["_planned_fits", "fit"])
@pytest.mark.parametrize("invalid", ["outcome", "mixed", "none"])
def test_weightless_later_regimen(
    panel: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
    estimator: type,
    operation: str,
    invalid: str,
) -> None:
    from cleverly.exceptions import DataError
    from cleverly.interventions import LinearQuantileRegression, SupportBoundary

    owner = np.arange(len(panel)) % 3
    folds = Folds(assignment=owner, n_folds=3)
    monkeypatch.setattr(estimator, "_folds", lambda self, data, seed=None: folds)
    first = FittedPolicy("p", fit=_never, target="fold_average")
    fixed = Shift(0.0, cap=None)
    cap = (
        SupportBoundary(LinearQuantileRegression(["W", "Y"]), 0.5)
        if invalid == "outcome"
        else DoseQuantile(0.9)
    )
    later = Shift(0.2, cap=cap, target="population" if invalid == "mixed" else "fold_average")
    plans = [
        DynamicRegimen("early", (fixed, fixed) if invalid == "none" else (first, fixed)),
        DynamicRegimen("late", (first if invalid == "mixed" else fixed, later)),
    ]
    model = estimator(plans, **_long_settings(outcome_learner=_Raises()))
    with pytest.raises(DataError if invalid == "none" else CapabilityError) as caught:
        getattr(model, operation)(
            panel.assign(w=(owner != 1).astype(float)), weights="w", **LONG_COLUMNS
        )
    assert caught.value.refusal.reason == (
        RefusalReason.IMPLEMENTATION_GAP
        if invalid == "outcome"
        else RefusalReason.INVALID_DECLARATION
    )


@pytest.mark.parametrize("estimator", [LTMLE, SDR])
@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ("source", "not one continuous dose"),
        ("bootstrap", "full-refit bootstrap"),
        ("msm", "combined with msm"),
        ("callback", "with the outcome"),
        ("learner", "with the outcome"),
    ],
)
def test_declarations_before_fold_mass_or_training(
    panel: pd.DataFrame, estimator: type, fault: str, reason: str
) -> None:
    from cleverly.interventions import LinearQuantileRegression, SupportBoundary
    from cleverly.msm import MSM

    early: Any = Shift(0.2, cap=DoseQuantile(0.9), target="fold_average")
    if fault == "callback":
        early = FittedPolicy("p", fit=_never, target="fold_average")
    if fault == "learner":
        early = Shift(
            0.2, cap=SupportBoundary(_Raises(), 0.5, features=("W",)), target="fold_average"
        )
    fixed = Shift(0.0, cap=None)
    outcome = Shift(
        0.2, cap=SupportBoundary(LinearQuantileRegression(["Y"]), 0.5), target="population"
    )
    plans = [DynamicRegimen("first", (early, fixed) if fault == "source" else (0, early))]
    if fault in ("source", "callback", "learner"):
        plans.append(DynamicRegimen("later", (0, outcome)))
    options: dict[str, Any] = {}
    if fault == "bootstrap":
        options["n_bootstrap"] = 5
    if fault == "msm":
        options["msm"] = MSM(design=_never, terms=("intercept",), design_kind="known")
    model = estimator(plans, **_long_settings(**options))
    data = panel.assign(A1=(panel.A1 > 0).astype(int), group=np.arange(len(panel)) % 3)
    columns = {**LONG_COLUMNS, "continuous_treatment": ["A2"]}
    for call in (model._planned_fits, model.fit):
        for w in (1.0, (data.group == 0).astype(float)):
            with pytest.raises(CapabilityError, match=reason):
                call(data.assign(w=w), id="group", weights="w", **columns)


@pytest.mark.parametrize("estimator", [TMLE, LTMLE, SDR])
def test_generated_cluster_folds_report_both_empty_folds(estimator: type) -> None:
    from cleverly.exceptions import DataError

    frame = lawq.sample(180, 11)
    frame["id"] = np.arange(len(frame)) % 3
    frame["w"] = (frame.id == 0).astype(float)
    policy = FittedPolicy("p", fit=_never, target="fold_average")
    if estimator is TMLE:
        model = estimator(policies=[policy], **_point_settings())
        columns: dict[str, Any] = {
            "treatment": "A1",
            "outcome": "Y",
            "covariates": ["W"],
            "treatment_kind": "continuous",
        }
    else:
        model = estimator([DynamicRegimen("p", (policy, Shift(0.0, cap=None)))], **_long_settings())
        columns = LONG_COLUMNS
    for call in (model._planned_fits, model.fit):
        with pytest.raises(DataError, match=r"validation folds \[[012], [012]\]"):
            call(frame, id="id", weights="w", **columns)


@pytest.mark.parametrize("fitted", [True, False])
@pytest.mark.parametrize("empty", [True, False])
def test_weightless_fold_in_one_stratum(
    monkeypatch: pytest.MonkeyPatch, fitted: bool, empty: bool
) -> None:
    from cleverly.exceptions import DataError

    n = 240
    rng = np.random.default_rng(0)
    owner = np.arange(n) % 3
    # Fold 1 keeps weight, but none of it is in stratum V = 1.
    stratum = np.where(empty & (owner == 1), 0, np.arange(n) // 3 % 2)
    bare = (owner == 1) & (np.arange(n) // 3 % 2 == 1)
    frame = pd.DataFrame(
        {
            "V": stratum,
            "W": rng.normal(size=n),
            "A": rng.normal(size=n),
            "Y": rng.uniform(size=n),
            "w": 1.0 if empty else (~bare).astype(float),
        }
    )
    folds = Folds(assignment=owner, n_folds=3)
    monkeypatch.setattr(TMLE, "_folds", lambda self, data, seed=None: folds)
    policy: Any = (
        FittedPolicy("p", fit=_never, target="fold_average")
        if fitted
        else Shift(0.2, cap=DoseQuantile(0.9), target="fold_average")
    )
    settings = _point_settings(outcome_learner=_Raises(), treatment_learner=_Raises())
    model = TMLE(policies=[policy], **settings)
    columns = {**COLUMNS, "covariates": ["V", "W"], "strata": "V", "weights": "w"}
    for call in (model._planned_fits, model.fit):
        with pytest.raises(DataError, match=r"validation folds \[1\] of stratum V=1") as caught:
            call(frame, **columns)
        assert "merge strata" in caught.value.refusal.alternative


@pytest.mark.parametrize("estimator", [LTMLE, SDR])
@pytest.mark.parametrize("operation", ["_planned_fits", "fit"])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("kind", ["fitted", "quantile", "learner", "joint", "static", "population"])
def test_final_regimen_labels_are_unique_before_training(
    panel: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
    estimator: type,
    operation: str,
    reverse: bool,
    kind: str,
) -> None:
    from cleverly.exceptions import DataError
    from cleverly.interventions import SupportBoundary
    from cleverly.longitudinal import Regimen

    def unexpected(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("training preceded the label check")

    monkeypatch.setattr(regimen_module, "fit_policy", unexpected)
    monkeypatch.setattr(regimen_module, "fit_tuner", unexpected)
    fixed = Shift(0.0, cap=None)
    fitted = FittedPolicy("learn", fit=unexpected, target="fold_average")
    columns = dict(LONG_COLUMNS)
    final = "raise, fold average"
    ordinary: Any = DynamicRegimen(final, (fixed, fixed))
    if kind == "static":
        panel = panel.assign(A1=(panel.A1 > 0).astype(int), A2=(panel.A2 > 0).astype(int))
        columns.pop("continuous_treatment")
        ordinary = Regimen(final, (0, 0))
        plan = DynamicRegimen("raise", (fitted, 0))
    elif kind in ("fitted", "population"):
        plan = DynamicRegimen("raise", (fixed, fitted))
        if kind == "population":
            population = Shift(0.2, cap=DoseQuantile(0.5), target="population")
            ordinary = DynamicRegimen(final, (population, fixed))
    else:
        cap = (
            SupportBoundary(_Raises(), 0.5, features=("W",))
            if kind == "learner"
            else DoseQuantile(0.5)
        )
        node: Any = Shift(0.2, cap=cap, target="fold_average")
        if kind == "joint":
            panel = panel.assign(F2=(panel.L2 > 0).astype(int))
            columns["treatment"] = ["A1", ["F2", "A2"]]
            node = JointPolicy("joint", components={"A2": node}, policy_kind="known")
            ordinary = DynamicRegimen(
                final, (fixed, JointPolicy("keep", components={}, policy_kind="known"))
            )
        plan = DynamicRegimen("raise", (fixed, node))
    plans = [ordinary, plan] if reverse else [plan, ordinary]
    model = estimator(
        plans,
        **_long_settings(
            outcome_learner=_Raises(), pseudo_learner=_Raises(), treatment_learner=_Raises()
        ),
    )
    index = np.arange(len(panel))
    with pytest.raises(DataError) as caught:
        getattr(model, operation)(
            panel.assign(w=1.0 + (index % 2) / 2, group=index % 30),
            weights="w",
            id="group",
            **columns,
        )
    for position, declaration in enumerate(plans, 1):
        assert f"{position} ({declaration.label!r})" in str(caught.value)
    assert f"both report as {final!r}" in str(caught.value)


@pytest.mark.parametrize("estimator", [LTMLE, SDR])
def test_fold_refusals_precede_a_report_name_collision(
    panel: pd.DataFrame, estimator: type
) -> None:
    from cleverly.exceptions import DataError
    from cleverly.longitudinal import LongitudinalData
    from cleverly.msm import MSM

    fixed = Shift(0.0, cap=None)
    plans = [_never_regimen(), DynamicRegimen("fitted, fold average", (fixed, fixed))]
    msm = MSM(design=_never, terms=("intercept",), design_kind="known")
    group = np.arange(len(panel)) % 3
    empty = panel.assign(group=group, w=(group == 0).astype(float))
    for options, message in [*LONG_R75_5, ({"msm": msm}, "combined with msm")]:
        model = estimator(plans, **_long_settings(**options))
        for call in (model._planned_fits, model.fit):
            with pytest.raises(CapabilityError, match=message):
                call(panel, **LONG_COLUMNS)
    model = estimator(plans, **_long_settings())
    for call in (model._planned_fits, model.fit):
        with pytest.raises(DataError, match="validation folds"):
            call(empty, weights="w", id="group", **LONG_COLUMNS)
    with pytest.raises(DataError, match="validation folds"):
        model._preflight_policies(
            LongitudinalData.from_frame(empty, weights="w", id="group", **LONG_COLUMNS)
        )
    with pytest.raises(DataError, match="both report as"):
        model._preflight_policies(LongitudinalData.from_frame(panel, **LONG_COLUMNS))


@pytest.mark.parametrize("estimator", [LTMLE, SDR])
def test_collision_preserves_the_preview_scale_check(panel: pd.DataFrame, estimator: type) -> None:
    from cleverly.exceptions import DataError

    fixed = DynamicRegimen("fitted, fold average", (Shift(0.0, cap=None),) * 2)
    model = estimator([_never_regimen(), fixed], **_long_settings(q_bounds=None))
    # Preview can check the scale without resolving the plans. Fit would call
    # the fitted policy first, so the collision must stop it there.
    with pytest.raises(LongitudinalError, match="q_bounds"):
        model._planned_fits(panel, **LONG_COLUMNS)
    with pytest.raises(DataError, match="both report as"):
        model.fit(panel, **LONG_COLUMNS)


@pytest.mark.parametrize("estimator", [LTMLE, SDR])
def test_distinct_fold_labels_with_a_censored_reference(
    panel: pd.DataFrame, estimator: type
) -> None:
    from cleverly.validation._learner_longitudinal import balance_components

    seen: tuple[list[Any], list[Any]] = ([], [])
    name = "fitted, fold average (fixed)"
    fixed = DynamicRegimen(name, (Shift(0.0, cap=None),) * 2)
    model = estimator(
        [_fitted_regimen(seen), fixed],
        **_long_settings(reference=name, censoring_learner=LogisticRegression(max_iter=500)),
    )
    frame = panel.assign(C1=(np.arange(len(panel)) % 9 != 0).astype(float), C2=1.0)
    frame.loc[frame.C1 == 0, ["L2", "A2", "C2", "Y"]] = np.nan
    columns = dict(LONG_COLUMNS, censoring=["C1", "C2"])
    model._planned_fits(frame, **columns)
    assert not any(seen)
    result = model.fit(frame, **columns)
    assert all(len(calls) == 3 for calls in seen)
    for fit in (result, loads(dumps(result))):
        labels = {"fitted, fold average", name}
        assert set(fit.mechanism.policy_numerators) == labels
        assert all(f"ey_regimen[{label}]" in fit.estimates for label in labels)
        assert {row[0] for row in balance_components(fit)} == {
            f"{label} t={time}" for label in labels for time in (1, 2)
        }
    assert all(len(calls) == 3 for calls in seen)


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("training", [False, True])
def test_observed_course_uses_each_fitted_policy_on_its_held_out_rows(
    mixed: bool, training: bool
) -> None:
    """An untouched dose leaves the categorical policy's interval decision unchanged."""

    def learn(frame: Any) -> Any:
        seen = np.asarray(frame["W"])

        def apply(a: Any, h: Any) -> Any:
            return np.where(np.isin(h["W"], seen) == training, 0, a)

        p = ModifiedPolicy("p", apply=apply, policy_kind="known")
        return JointPolicy("j", {"B": p}, policy_kind="known") if mixed else p

    g = np.random.default_rng(385)
    a, b = g.integers(2, size=(2, 400))
    d = pd.DataFrame(
        {
            "A": a,
            "B": b,
            "W": g.random(400),
            "D": g.normal(size=400),
            "Y": np.where(a, 0.0, g.normal(size=400)),
        }
    )
    node = FittedPolicy("f", fit=learn, target="fold_average")
    rule = DynamicRegimen("r", (Shift(0.0, cap=None), node))
    result = LTMLE(
        {"r": rule},
        n_folds=5,
        random_state=0,
        q_bounds=(-10, 10),
        outcome_learner=LinearRegression(),
        treatment_learner=LogisticRegression(),
    ).fit(
        d,
        outcome="Y",
        treatment=["A", ["B", "D"] if mixed else "B"],
        continuous_treatment=["D"] if mixed else [],
        baseline=["W"],
        time_varying=[[], []],
    )
    expected = "influence_curve" if training else "constant_node_plugin"
    assert result.estimate.inference == expected


TILT_COLUMNS = {"outcome": "Y", "baseline": ["W"], "treatment": ["A1", "A2"]}
HALF = {0: "P", 1: "P"}


@pytest.mark.parametrize("route", ["fit", "_planned_fits", "_preflight_policies", "public"])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("sample", [False, True])
@pytest.mark.parametrize("kind", ["separate", "fitted", "tuned"])
def test_tilt_refuses_before_any_policy(
    monkeypatch: pytest.MonkeyPatch, route: str, reverse: bool, sample: bool, kind: str
) -> None:
    from cleverly.methods import LTMLE_TILT_REFUSAL

    def never_tune(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("fitted a tuner")

    monkeypatch.setattr(regimen_module, "fit_tuner", never_tune)
    frame = tilt_frame()
    f = FittedPolicy("rule", fit=_never, target="fold_average")
    t = Incremental(2.0)
    visit, other = ("A2", "A1") if reverse else ("A1", "A2")
    cols = dict(TILT_COLUMNS)
    node = f
    if kind == "separate":
        node = 1
    if kind == "tuned":
        node = Shift(0.25, cap=DoseQuantile(0.75), target="fold_average")
        cols["continuous_treatment"] = [other]
        frame[other] = np.random.default_rng(41).normal(size=len(frame))
    if sample:
        frame["wt"] = 1.0 + frame.id % 3
        cols.update(weights="wt", mechanism_law="sample", treatment_probabilities={visit: HALF})
    regimens = [
        DynamicRegimen("first", (f, f)),
        DynamicRegimen("p", (node, t) if reverse else (t, node)),
    ]
    options = {
        "n_folds": 5,
        "outcome_learner": _Raises(),
        "pseudo_learner": _Raises(),
        "treatment_learner": _Raises(),
        "q_bounds": (-9.0, 9.0),
        "random_state": 0,
    }
    model = LTMLE(regimens, **options)
    with pytest.raises(CapabilityError) as error:
        if route == "public":
            study = CausalStudy(frame, design=LongitudinalTreatment(**cols))
            study.identify(RegimeMean(regimens)).estimate(method="tmle", **options)
        elif route == "_preflight_policies":
            model._preflight_policies(LongitudinalData.from_frame(frame, **cols))
        else:
            getattr(model, route)(frame, **cols)
    refusal = error.value.refusal
    assert refusal.reason is RefusalReason.API_REDIRECTION
    if kind == "separate":
        assert refusal.alternative == LTMLE_TILT_REFUSAL.alternative
    else:
        assert all(repr(name) in str(error.value) for name in ("p", visit, other))
        assert repr(visit) in refusal.alternative and "Stochastic" in refusal.alternative


def test_public_tilt_and_preview() -> None:
    frame = tilt_frame()
    cols = dict(TILT_COLUMNS, treatment_probabilities={"A1": HALF})
    options = {
        "outcome_learner": LinearRegression(),
        "pseudo_learner": LinearRegression(),
        "treatment_learner": LogisticRegression(),
        "q_bounds": (-9.0, 9.0),
        "random_state": 0,
        "n_folds": 5,
    }
    study = CausalStudy(frame, design=LongitudinalTreatment(**cols))
    reports = []
    for t in (Incremental(2.0), known_policy(1 / 3, 2 / 3)):
        plans = scripted_regimens({"p": (t, ARMS)})
        LTMLE(plans, **options)._planned_fits(frame, **cols)
        reports.append(study.identify(RegimeMean(plans)).estimate(method="tmle", **options))
    check_reports(*reports)


@pytest.mark.parametrize(("settings", "text"), LONG_R75_5)
def test_tilt_fold_average_limits(settings: Any, text: str) -> None:
    plan = DynamicRegimen(
        "p", (Incremental(2.0), FittedPolicy("f", fit=_never, target="fold_average"))
    )
    with pytest.raises(CapabilityError, match=text):
        LTMLE([plan], **settings).fit(
            tilt_frame(), **TILT_COLUMNS, treatment_probabilities={"A1": HALF}
        )


def test_tilt_zero_mass(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = tilt_frame()
    owner = np.arange(len(frame)) % 5
    frame["wt"] = (owner != 0).astype(float)
    monkeypatch.setattr(LTMLE, "_folds", lambda self, data, seed=None: Folds(owner, 5))
    plan = DynamicRegimen(
        "p", (Incremental(2.0), FittedPolicy("f", fit=_never, target="fold_average"))
    )
    with pytest.raises(DataError, match=r"\[0\]"):
        LTMLE([plan], n_folds=5).fit(
            frame,
            **TILT_COLUMNS,
            weights="wt",
            mechanism_law="target",
            treatment_probabilities={"A1": HALF},
        )


@pytest.mark.parametrize("case", ["varying", "partial", "exact", "three", "two"])
def test_tilt_densities(case: str) -> None:
    frame = tilt_frame()
    cols = {}
    if case == "three":
        frame["A1"] = np.random.default_rng(49).integers(0, 3, len(frame))
        frame["Y"] = (
            frame.W + frame.A1 + frame.A2 + np.random.default_rng(11).normal(size=len(frame))
        )
        frame["P"] = 1 / 3
        cols["treatment_probabilities"] = {"A1": {0: "P", 1: "P", 2: "P"}}
        factor = {0: 1.0, 1: 3.0, 2: 2.0}
        known = known_policy(1 / 6, 1 / 2, 1 / 3)
    elif case == "two":
        frame["A3"] = np.random.default_rng(71).integers(0, 2, len(frame))
        frame["Y"] += frame.A3
        cols.update(treatment=["A1", "A2", "A3"], treatment_probabilities={"A1": HALF, "A3": HALF})
        factor = 2.0
        known = known_policy(1 / 3, 2 / 3)
    else:
        lo, hi, ql, qh = {
            "varying": (0.2, 0.8, 1 / 3, 8 / 9),
            "partial": (0.0, 0.7, 0.0, 14 / 17),
            "exact": (0.0, 1.0, 0.0, 1.0),
        }[case]
        p = np.where(frame.W > 0, hi, lo)
        a = np.random.default_rng(71 if case == "varying" else 18).binomial(1, p)
        frame = frame.assign(A1=a, Y=frame.Y - frame.A1 + a, G=p, B=1 - p)
        cols["treatment_probabilities"] = {"A1": {0: "B", 1: "G"}}
        factor = 2.0

        def density(h: Any) -> Any:
            q = np.where(h["W"] > 0, qh, ql)
            return np.column_stack([1 - q, q])

        known = Stochastic(density, "q", density_kind="known")

    def nodes(tilt: bool) -> Any:
        t = Incremental(factor) if tilt else known
        if case == "two":
            last = Incremental(0.4) if tilt else known_policy(5 / 7, 2 / 7)
            return scripted_regimens({"p": (t, ARMS, last), "single": (t, 1, 1)})
        return scripted_regimens({"p": (t, ARMS)})

    fit, oracle, _ = tilt_pair(frame, nodes, columns=cols)
    assert next(iter(fit.estimates.values())).supplies_inference
    check_replay(fit, oracle)


@pytest.mark.parametrize("case", [0.001, 1.0, 1000.0, "units", "constant", "step"])
def test_tilt_limits(case: Any) -> None:
    frame = tilt_frame()
    delta = case if isinstance(case, float) else 2.0
    options = {}
    if case == "units":
        frame["Y"] = 100 * frame.Y + 30
        options.update(q_bounds=(-870.0, 930.0))
    if case == "constant":
        frame["Y"] = 1.0
        options.update(q_bounds=None)
    if case == "step":
        options.update(max_iter=1, tol=1e-14, step_bound=1e-8)

    def nodes(tilt: bool) -> Any:
        q = delta / (1 + delta)
        return scripted_regimens(
            {"p": (Incremental(delta) if tilt else known_policy(1 - q, q), ARMS)}
        )

    fit, _, categories = tilt_pair(frame, nodes, **options)
    estimate = next(iter(fit.estimates.values()))
    if case == "constant":
        assert estimate.psi == 1 and estimate.inference == "constant_node_plugin"
        assert not estimate.supplies_inference
    else:
        assert estimate.supplies_inference
    if case == "step":
        assert ConvergenceWarning in categories


@pytest.mark.parametrize(
    ("code", "folds", "variance"),
    [
        ("TD", 5, None),
        ("DT", 5, None),
        ("TP", 5, None),
        ("PT", 5, None),
        ("TP", 1, None),
        ("TP", 5, "influence_curve"),
        ("TP", 5, "jackknife"),
        ("TP", 5, "bootstrap"),
    ],
)
def test_tilt_cap(code: str, folds: int, variance: Any) -> None:
    frame = tilt_frame()
    dose = 1 if code.startswith("T") else 0
    name = f"A{dose + 1}"
    frame[name] = np.random.default_rng(41 + dose).normal(size=len(frame))
    frame["Y"] = frame.A1 + frame.A2 + frame.W + np.random.default_rng(8).normal(size=len(frame))
    cols = {"continuous_treatment": [name], "treatment_probabilities": {f"A{2 - dose}": HALF}}
    population = "P" in code

    def nodes(tilt: bool) -> Any:
        t = Incremental(2.0) if tilt else known_policy(1 / 3, 2 / 3)
        cap = Shift(
            0.25, cap=DoseQuantile(0.75), target="population" if population else "fold_average"
        )
        return [DynamicRegimen("p", (t, cap) if dose else (cap, t))]

    options = {
        "columns": cols,
        "variance": variance,
        "n_folds": folds,
        "density_bins": 10,
        "repeats": 2 if population and folds > 1 and not variance else 1,
    }
    if variance == "bootstrap":
        options.update(variance=None, n_bootstrap=2)
    if variance == "jackknife":
        with pytest.raises(CapabilityError, match="continuous"):
            tilt_pair(frame, nodes, **options)
        return
    result, oracle, _ = tilt_pair(frame, nodes, **options)
    assert next(iter(result.estimates.values())).supplies_inference
    if variance == "bootstrap":
        for name in result.estimates:
            draws = result.bootstrap.draws[name]
            assert len(draws) == 2 and np.isfinite(draws).all()
            np.testing.assert_allclose(draws, oracle.bootstrap.draws[name], rtol=1e-10, atol=1e-11)
    for a, b in zip(result._repeats, oracle._repeats, strict=True):
        if folds > 1:
            left, right = (draw.replay_recipe.plans[0] for draw in (a, b))
            caps = [child.regimen.plan[dose].cap for child in left.fold_plans]
            assert len(set(caps)) > 1
            assert caps == [child.regimen.plan[dose].cap for child in right.fold_plans]
        if population:
            term = a.fits["p"].tuning_term
            assert np.any(term)
            np.testing.assert_allclose(term, b.fits["p"].tuning_term, rtol=1e-10, atol=1e-11)
    check_replay(result, oracle)


def test_tilt_balanced_mean(monkeypatch: pytest.MonkeyPatch) -> None:
    from itertools import product

    frame = pd.DataFrame(
        list(product(range(5), (-1, 1), (0, 1), (0, 1))), columns=["fold", "W", "A1", "A2"]
    )
    frame["Y"] = frame.W + frame.A1 + frame.A2
    frame["P"] = 0.5
    split = Folds(frame.fold.to_numpy(), 5)
    monkeypatch.setattr(LTMLE, "_folds", lambda self, data, seed=None: split)
    means = []
    for delta in (2.0, 1.0):

        def nodes(tilt: bool, d: float = delta) -> Any:
            t = Incremental(d) if tilt else known_policy(1 / (1 + d), d / (1 + d))
            return scripted_regimens({"p": (t, ARMS)})

        fit, _, _ = tilt_pair(frame, nodes)
        means.append(next(iter(fit.estimates.values())).psi)
    assert means[0] == pytest.approx(19 / 15, abs=1e-11)
    assert means[0] - means[1] == pytest.approx(1 / 6, abs=1e-11)


@pytest.mark.parametrize("case", ["weighted", "cluster", "missing", "degenerate"])
def test_tilt_preflight_and_replay(case: str) -> None:
    frame = tilt_frame()
    cols = dict(TILT_COLUMNS, treatment_probabilities={"A2": HALF})
    options = {
        "n_folds": 5,
        "random_state": 0,
        "keep_learners": True,
        "outcome_learner": LinearRegression(),
        "pseudo_learner": LinearRegression(),
        "treatment_learner": LogisticRegression(),
        "censoring_learner": LogisticRegression(),
        "q_bounds": (-9.0, 9.0),
    }
    known = known_policy(1 / 3, 2 / 3)
    if case != "weighted":
        cols.update(id="id")
    if case != "cluster":
        frame["wt"] = np.where(frame.id == 3, 0.0, 1.0 + frame.id % 3)
        cols.update(weights="wt", mechanism_law="target")
    if case in ("missing", "degenerate"):
        rng = np.random.default_rng(5)
        frame["C1"] = rng.binomial(1, 0.95, len(frame))
        frame["C2"] = frame.C1 * rng.binomial(1, 0.95, len(frame))
        frame["A2"] = frame.A2.where(frame.C1 == 1)
        frame["Y"] = frame.Y.where(frame.C2 == 1)
        cols.update(censoring=["C1", "C2"])
    if case == "degenerate":
        frame["G"] = (frame.W > 0).astype(float)
        frame["B"] = 1 - frame.G
        frame["Y"] += frame.G - frame.A2
        frame["A2"] = frame.G.where(frame.C1 == 1)
        cols.update(mechanism_law="sample", treatment_probabilities={"A2": {0: "B", 1: "G"}})
        known = Stochastic(
            lambda h: np.column_stack([h["W"] <= 0, h["W"] > 0]).astype(float),
            "q",
            density_kind="known",
        )
    t = Incremental(2.0)
    bad = LTMLE(
        [DynamicRegimen("p", (FittedPolicy("f", fit=_never, target="fold_average"), t))], **options
    )
    missing = LongitudinalData.from_frame(
        frame, **(cols | {"treatment_probabilities": None, "mechanism_law": None})
    )
    for run in (bad.fit, bad._planned_fits, bad._preflight_policies, bad.refit):
        with pytest.raises(CapabilityError) as error:
            run(missing)
        assert error.value.refusal.reason is RefusalReason.API_REDIRECTION
    data = LongitudinalData.from_frame(frame, **cols)
    for node in (t, known):
        LTMLE(scripted_regimens({"p": (ARMS, node)}), **options)._preflight_policies(data)
    fit, oracle, _ = tilt_pair(
        frame,
        lambda tilt: scripted_regimens({"p": (ARMS, t if tilt else known)}),
        columns=cols,
        **options,
    )
    assert fit.fitted_learners is not None
    check_replay(fit, oracle)


def test_tilt_jackknife_needs_two_positive_clusters_per_fold() -> None:
    frame = tilt_frame()
    frame["wt"] = (frame.id != 3).astype(float)
    with pytest.raises(CapabilityError, match="positive-mass cluster"):
        tilt_pair(
            frame,
            lambda tilt: scripted_regimens(
                {"p": (ARMS, Incremental(2.0) if tilt else known_policy(1 / 3, 2 / 3))}
            ),
            variance="jackknife",
            columns={"weights": "wt", "mechanism_law": "target"},
        )


def test_tilt_incompatible_targets_and_msm() -> None:
    from cleverly.msm import MSM

    f = FittedPolicy("f", fit=_never, target="fold_average")
    t = Incremental(2.0)
    cap = Shift(0.25, cap=DoseQuantile(0.75), target="population")
    model = MSM(
        design=lambda label, horizon, w: np.ones((len(w), 1)),
        terms=("intercept",),
        design_kind="known",
    )
    frame = tilt_frame()
    with pytest.raises(CapabilityError, match="declares the targets"):
        LTMLE([DynamicRegimen("p", (t, f, cap))], n_folds=5).fit(
            frame.assign(D=frame.W + 1),
            outcome="Y",
            baseline=["W"],
            treatment=["A1", "A2", "D"],
            continuous_treatment=["D"],
            treatment_probabilities={"A1": HALF},
        )
    with pytest.raises(CapabilityError, match="msm="):
        LTMLE([DynamicRegimen("p", (t, f))], msm=model, n_folds=5).fit(
            frame, **TILT_COLUMNS, treatment_probabilities={"A1": HALF}
        )


def test_held_tilt_refuses_before_a_separate_policy() -> None:
    """One baseline decision can span several event times."""
    from cleverly.methods import LTMLE_TILT_REFUSAL

    f = FittedPolicy("rule", fit=_never, target="fold_average")
    regimens = [DynamicRegimen("tilt", (Incremental(2.0),)), DynamicRegimen("other", (f,))]
    frame = tilt_frame()
    rng = np.random.default_rng(369)
    frame["E1"] = rng.binomial(1, 0.25, len(frame))
    frame["E2"] = np.maximum(frame.E1, rng.binomial(1, 0.4, len(frame)))
    with pytest.raises(CapabilityError) as error:
        LTMLE(regimens, n_folds=5, random_state=0).fit(
            frame, outcome=["E1", "E2"], treatment="A1", baseline=["W"]
        )
    assert error.value.refusal == LTMLE_TILT_REFUSAL
