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
from sklearn.linear_model import LinearRegression, LogisticRegression

import tests.discrete_law_policy_point as grid_law
from cleverly.data.causal_data import CausalData
from cleverly.estimators import TMLE
from cleverly.estimators import _tuned_policies as tuned_module
from cleverly.estimators.serialize import dumps, loads
from cleverly.exceptions import CapabilityError, RefusalReason
from cleverly.interventions import (
    DoseQuantile,
    FittedPolicy,
    ModifiedPolicy,
    Shift,
)
from cleverly.learners.crossfit import Folds
from cleverly.longitudinal import LTMLE, SDR, DynamicRegimen
from cleverly.longitudinal import regimen as regimen_module
from tests.discrete_law_longitudinal import CellMeans
from tests.discrete_law_longitudinal_multivalue import CellProbabilities

from .. import law_q_point as lawp
from .. import law_q_tuned as lawq
from .. import longitudinal_mtp as mtp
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

        def resolved(regimens: Any, data: Any, folds: Any) -> Any:
            plans = resolve(regimens, data, folds)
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
        # The bootstrap refusal reads the resolved plans, after the per-fold fit calls.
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
