"""Every hazard and isotonic refusal, by type, reason and what it names, before any learner.

X14 shipped H1 to H13, and X70 added H14 to H31.  X70 also closed H1, H2, H7 and H11, so those
designs fit: ``test_hazard_multinode.py``, ``test_hazard_time_varying_multinode.py`` and
``test_hazard_mtp.py`` compare the fits with exact laws, and the uncapped shift of H11 is fitted
here.  H17 is checked in ``tests/unit/test_hazard_multinode.py``, H28 to H31 in
``tests/unit/test_hazard_time_varying.py``, and H27 with the check order and the narrowed H23 and
H26 in ``tests/unit/test_hazard_time_varying_multinode.py``.

Each fit passes learners that raise on ``fit``, so a refusal that reached a learner would
fail with ``AssertionError`` rather than the refusal under test.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from cleverly import CausalStudy, RegimeContrast, TimeToEvent
from cleverly._inference_status import TRIMMED_RATIO_STATUS
from cleverly.assessment import assessment_capabilities
from cleverly.datasets import make_point_survival
from cleverly.exceptions import CapabilityError, MethodConfigurationError, RefusalReason
from cleverly.interventions import DoseQuantile, ModifiedPolicy, Shift
from cleverly.longitudinal import (
    LTMLE,
    Separable,
)
from cleverly.longitudinal.estimator import longitudinal_truncation_curve
from cleverly.methods import (
    GComputationMethod,
    IPSIMethod,
    IPWMethod,
    ParametricGFormulaMethod,
    SDRMethod,
    TMLEMethod,
)
from cleverly.msm import MSM
from tests.discrete_law_point_survival import (
    CellMeans,
    CellProbabilities,
    end_of_study_law,
    survival_law,
)


class _Refuse(CellMeans):
    def fit(self, *args: object, **kwargs: object) -> object:
        raise AssertionError("a learner ran")


def _refusing() -> dict[str, object]:
    return {
        "outcome_learner": _Refuse(),
        "treatment_learner": _Refuse(),
        "censoring_learner": _Refuse(),
    }


@contextmanager
def _refused(error: type[Exception], *named: str) -> Iterator[pytest.ExceptionInfo[Any]]:
    """The block raises ``error``, and its text names each setting, regimen and remedy."""
    with pytest.raises(error) as raised:
        yield raised
    missing = [text for text in named if text not in str(raised.value)]
    assert not missing, f"{missing} not in {raised.value}"


def _msm() -> MSM:
    def design(label: object, horizon: int, frame: object) -> np.ndarray:
        return np.ones((len(frame), 1))  # type: ignore[arg-type]

    return MSM(design=design, terms=("intercept",), design_kind="known")


LAW = survival_law()


@pytest.mark.parametrize(
    ("settings", "named"),
    [
        ({"survival_model": "hazard"}, ("survival_model='hazard'", "end-of-study outcome")),
        ({"isotonic": True, "pseudo_learner": _Refuse()}, ("isotonic=True", "end-of-study")),
    ],
)
def test_h3_an_end_of_study_outcome_is_refused(
    settings: dict[str, Any], named: tuple[str, ...]
) -> None:
    law = end_of_study_law()
    with _refused(CapabilityError, *named) as raised:
        LTMLE({"a1": 1}, n_folds=1, **settings, **_refusing()).fit(law.frame(), **law.fit_columns())
    assert raised.value.refusal.reason is RefusalReason.INVALID_DECLARATION


def test_h4_a_one_step_iterated_mean_fit_is_refused() -> None:
    named = ("targeting='one_step'", "survival_model='hazard'", "isotonic=True")
    with _refused(ValueError, *named):
        LTMLE({"a1": 1}, targeting="one_step", **_refusing())


@pytest.mark.parametrize("survival_model", ["iterated_mean", "hazard"])
def test_h5_a_working_model_with_the_isotonic_projection_is_refused(survival_model: str) -> None:
    named = ("msm=", "isotonic=True", "Set isotonic=False")
    with _refused(CapabilityError, *named) as raised:
        LTMLE(
            {"a1": 1},
            msm=_msm(),
            isotonic=True,
            survival_model=survival_model,
            targeting="one_step" if survival_model == "hazard" else "iterative",
            **_refusing(),
        )
    assert raised.value.refusal.reason is RefusalReason.API_REDIRECTION
    assert raised.value.refusal.roadmap is None


def test_h14_a_working_model_on_the_per_horizon_algorithm_is_refused() -> None:
    named = ("msm=", "survival_model='hazard'", "Set targeting='one_step'")
    with _refused(MethodConfigurationError, *named) as raised:
        LTMLE({"a1": 1}, msm=_msm(), survival_model="hazard", **_refusing())
    assert raised.value.refusal.reason is RefusalReason.API_REDIRECTION


@pytest.mark.parametrize("targeting", ["iterative", "one_step"])
def test_r_d1_a_ratio_trim_on_a_hazard_fit_trims_the_curve(targeting: str) -> None:
    """X80 closed R-d1: the hazard targeting now trims its clever covariates.

    Before the refusal, ``ratio_trim=0.5`` on ``make_point_survival(n=300, seed=3)`` gave a
    curve bit-identical to ``ratio_trim=None`` and still stamped the trimmed-ratio status.  The
    same fit now moves the curve, and only the trimmed fit carries that status.
    """
    frame, _ = make_point_survival(n=300, seed=3)
    study = CausalStudy(
        frame,
        design=TimeToEvent(time="time", event="event", treatment="A", baseline=["W1", "W2"]),
    )
    question = study.identify(RegimeContrast(regimens={"a1": 1, "a0": 0}, reference="a0"))
    settings: dict[str, Any] = {
        "outcome_learner": LogisticRegression(max_iter=1000),
        "treatment_learner": LogisticRegression(max_iter=1000),
        "censoring_learner": LogisticRegression(max_iter=1000),
        "survival_model": "hazard",
        "targeting": targeting,
        "cross_fit": False,
        "simultaneous": False,
    }
    trimmed = question.estimate(ratio_trim=0.5, **settings)
    plain = question.estimate(**settings)
    assert trimmed.estimates.keys() == plain.estimates.keys()
    moved = [trimmed.estimates[key].psi - plain.estimates[key].psi for key in plain.estimates]
    assert np.max(np.abs(moved)) > 1e-4
    assert trimmed.inference_status == TRIMMED_RATIO_STATUS
    assert plain.inference_status != TRIMMED_RATIO_STATUS


def test_h6_a_pseudo_learner_on_a_hazard_fit_without_later_covariates_is_refused() -> None:
    """X70 part (b1) moved H6 to the fit: with covariates after baseline it fits the continuation."""
    named = ("pseudo_learner=", "survival_model='hazard'", "outcome_learner=")
    estimator = LTMLE(
        {"a1": 1}, n_folds=1, survival_model="hazard", pseudo_learner=_Refuse(), **_refusing()
    )
    with _refused(ValueError, *named):
        estimator.fit(LAW.frame(), **LAW.fit_columns())


def _up() -> ModifiedPolicy:
    def up(a: Any, h: Any) -> Any:
        return np.minimum(np.asarray(a, dtype=float) + 1.0, 2.0)

    return ModifiedPolicy("up", apply=up, policy_kind="known")


def test_h16_a_tuned_cap_on_a_hazard_fit_is_refused() -> None:
    frame, columns = _dose_frame()
    named = ("regimen 'up'", "tunes its cap", "survival_model='iterated_mean'")
    with _refused(CapabilityError, *named) as raised:
        LTMLE(
            {"up": Shift(0.5, cap=DoseQuantile(0.9), target="population")},
            n_folds=1,
            survival_model="hazard",
            **_refusing(),
        ).fit(frame, **columns)
    assert raised.value.refusal.reason is RefusalReason.API_REDIRECTION
    assert raised.value.refusal.roadmap is None


def test_h16_a_fitted_policy_on_a_hazard_fit_is_refused() -> None:
    """X75 R75-5: a fitted policy meets H16 with its own text, before any learner."""
    from cleverly.interventions import FittedPolicy

    frame, columns = _dose_frame()
    named = ("regimen 'up'", "fitted policy", "survival_model='iterated_mean'")
    fitted = FittedPolicy("up", fit=lambda _: Shift(0.5, cap=None), target="fold_average")
    with _refused(CapabilityError, *named) as raised:
        LTMLE({"up": fitted}, n_folds=2, survival_model="hazard", **_refusing()).fit(
            frame, **columns
        )
    assert raised.value.refusal.reason is RefusalReason.API_REDIRECTION


def test_h19_a_working_model_beside_a_policy_on_a_hazard_fit_is_refused() -> None:
    named = ("msm=", "'up'", "survival_model='iterated_mean'")
    with _refused(CapabilityError, *named) as raised:
        LTMLE(
            {"a0": 0, "up": _up()},
            n_folds=1,
            msm=_msm(),
            survival_model="hazard",
            targeting="one_step",
            **_refusing(),
        ).fit(LAW.frame(), **LAW.fit_columns())
    assert raised.value.refusal.reason is RefusalReason.API_REDIRECTION


def test_h20_a_separable_regimen_beside_a_policy_is_refused() -> None:
    law = survival_law(causes=2)
    named = ("Separable", "'up'", "two LTMLE calls")
    with _refused(CapabilityError, *named) as raised:
        LTMLE(
            {"up": _up(), "sep": Separable(arms={"death": 0, "relapse": 1}, first="death")},
            n_folds=1,
            survival_model="hazard",
            targeting="one_step",
            **_refusing(),
        ).fit(law.frame(), **law.fit_columns())
    assert raised.value.refusal.reason is RefusalReason.API_REDIRECTION


def test_h24_pooled_hazards_beside_a_policy_are_refused() -> None:
    named = ("hazard_pooling='pooled'", "'up'", "hazard_pooling='node'")
    with _refused(CapabilityError, *named) as raised:
        LTMLE(
            {"a0": 0, "up": _up()},
            n_folds=1,
            survival_model="hazard",
            hazard_pooling="pooled",
            **_refusing(),
        ).fit(LAW.frame(), **LAW.fit_columns())
    assert raised.value.refusal.reason is RefusalReason.API_REDIRECTION
    # An iterated-mean fit pools its censoring regressions beside a policy and reaches them.
    with pytest.raises(AssertionError, match="a learner ran"):
        LTMLE({"up": _up()}, n_folds=1, hazard_pooling="pooled", **_refusing()).fit(
            LAW.frame(), **LAW.fit_columns()
        )


def test_h25_a_truncation_replay_of_a_policy_walk_is_refused() -> None:
    result = LTMLE(
        {"a0": 0, "up": _up()},
        n_folds=1,
        survival_model="hazard",
        targeting="one_step",
        outcome_learner=CellMeans(),
        treatment_learner=CellProbabilities(),
        censoring_learner=CellMeans(),
    ).fit(LAW.frame(), **LAW.fit_columns())
    named = ("truncation replay", "regimen 'up'", "g_bounds=")
    with _refused(CapabilityError, *named) as raised:
        result.diagnostics.truncation_curve(bounds=[0.05])
    assert raised.value.refusal.reason is RefusalReason.API_REDIRECTION
    # The row reads unavailable before any call, with the record the replay raises.
    (row,) = (
        item for item in assessment_capabilities(result) if item.operation == "truncation_curve"
    )
    assert not row.available
    with _refused(CapabilityError, *named) as replayed:
        longitudinal_truncation_curve(result, [0.05])
    assert row.refusal == replayed.value.refusal
    # The witness: the same fit without the policy replays, and its row reads available.
    static = LTMLE(
        {"a0": 0, "a1": 1},
        n_folds=1,
        survival_model="hazard",
        targeting="one_step",
        outcome_learner=CellMeans(),
        treatment_learner=CellProbabilities(),
        censoring_learner=CellMeans(),
    ).fit(LAW.frame(), **LAW.fit_columns())
    (row,) = (
        item for item in assessment_capabilities(static) if item.operation == "truncation_curve"
    )
    assert row.available
    assert len(static.diagnostics.truncation_curve(bounds=[0.05]).to_frame())


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"targeting": "newton"}, "targeting must be 'iterative' or 'one_step'; got 'newton'"),
        ({"step_size": 0.0}, "step_size must be a positive finite number; got 0.0"),
        ({"step_size": float("inf")}, "step_size must be a positive finite number; got inf"),
        ({"step_size": True}, "step_size must be a positive finite number; got True"),
        (
            {"survival_model": "cox"},
            "survival_model must be 'iterated_mean' or 'hazard'; got 'cox'",
        ),
        ({"isotonic": 1}, "isotonic must be True or False; got 1"),
    ],
)
def test_h8_an_unknown_setting_is_refused(settings: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=re.escape(message)):
        LTMLE({"a1": 1}, **settings, **_refusing())


def test_h8_a_step_size_under_iterative_targeting_is_accepted() -> None:
    LTMLE({"a1": 1}, step_size=0.5, **_refusing())


def test_h9_q_bounds_on_a_hazard_fit_is_the_binary_outcome_refusal() -> None:
    with pytest.raises(ValueError, match="q_bounds does not apply to a binary outcome"):
        LTMLE(
            {"a1": 1}, n_folds=1, survival_model="hazard", q_bounds=(0.01, 0.99), **_refusing()
        ).fit(LAW.frame(), **LAW.fit_columns())


@pytest.mark.parametrize("option", [{"survival_model": "hazard"}, {"isotonic": True}])
def test_h10_a_point_treatment_functional_refuses_the_curve_options(
    option: dict[str, object],
) -> None:
    named = ("survival_model=", "isotonic=", "TimeToEvent")
    with _refused(MethodConfigurationError, *named):
        TMLEMethod().with_overrides(**option).estimator_kwargs()


@pytest.mark.parametrize(
    ("method", "name"),
    [
        (SDRMethod, "SDR"),
        (IPSIMethod, "IPSI"),
        (GComputationMethod, "SequentialGComputation"),
        (IPWMethod, "SequentialIPW"),
        (ParametricGFormulaMethod, "ParametricGFormula"),
    ],
)
@pytest.mark.parametrize(
    "option",
    [
        {"survival_model": "hazard"},
        {"targeting": "one_step"},
        {"step_size": 0.01},
        {"isotonic": True},
    ],
)
def test_h12_an_untargeted_longitudinal_method_refuses_the_curve_options(
    method: type[TMLEMethod], name: str, option: dict[str, object]
) -> None:
    (setting,) = option
    with _refused(MethodConfigurationError, f"{setting}=", name, "method='tmle'"):
        method().with_overrides(**option).estimator_kwargs(longitudinal=True)


def _dose_frame() -> tuple[pd.DataFrame, dict[str, Any]]:
    rng = np.random.default_rng(0)
    n = 1_000
    frame = pd.DataFrame({"W": rng.integers(0, 2, n).astype(float), "D": rng.uniform(0, 2, n)})
    for k in (1, 2):
        frame[f"C{k}"] = 1.0
        frame[f"Y{k}"] = (rng.uniform(size=n) < 0.2).astype(float)
    first = frame["Y1"] == 1.0
    frame.loc[first, ["C2", "Y2"]] = np.nan
    columns: dict[str, Any] = {
        "treatment": "D",
        "continuous_treatment": ["D"],
        "outcome": ["Y1", "Y2"],
        "baseline": ["W"],
        "censoring": ["C1", "C2"],
    }
    return frame, columns


def test_h11_a_continuous_baseline_treatment_now_fits() -> None:
    """X70 part (c) closed H11: a policy on a continuous baseline dose is fitted."""
    frame, columns = _dose_frame()
    result = LTMLE(
        {"up": Shift(0.5, cap=None)},
        n_folds=1,
        survival_model="hazard",
        outcome_learner=LogisticRegression(),
        treatment_learner=LogisticRegression(),
        censoring_learner=CellMeans(),
    ).fit(frame, **columns)
    estimates = [result.estimates[f"risk_regimen[up @ t={t}]"].psi for t in (1, 2)]
    assert 0.0 < estimates[0] <= estimates[1] < 1.0


# ------------------------------------------------- a treatment at several nodes (X70 (a))


def _assert_redirection(error: CapabilityError) -> None:
    assert error.refusal.reason is RefusalReason.API_REDIRECTION
    assert error.refusal.roadmap is None


def _multinode(regimens: dict[str, Any], **settings: Any) -> LTMLE:
    return LTMLE(regimens, n_folds=1, survival_model="hazard", **settings, **_refusing())


H15 = ("regimen 'up'", "at node 2, after the first decision", "survival_model='iterated_mean'")
H21 = ("regimen 'up'", "first of 3 decisions", "survival_model='iterated_mean'")
H22 = ("node 2 ('A2') is continuous", "survival_model='iterated_mean'")


def test_h15_a_policy_after_the_first_node_is_refused() -> None:
    with _refused(CapabilityError, *H15) as raised:
        _multinode({"up": (0, _up(), 0)}).fit(LAW.frame(), **LAW.fit_columns(held=False))
    _assert_redirection(raised.value)


def test_h21_a_policy_at_the_first_of_several_nodes_is_refused() -> None:
    with _refused(CapabilityError, *H21) as raised:
        _multinode({"up": (_up(), 0, 0)}).fit(LAW.frame(), **LAW.fit_columns(held=False))
    _assert_redirection(raised.value)


@pytest.mark.parametrize("first", ["categorical", "policy"])
def test_h22_a_continuous_later_node_is_refused_first(first: str) -> None:
    """H22 comes before H21 and H15: a continuous later node can only hold a policy."""
    node_1: Any = 0 if first == "categorical" else _up()
    with _refused(CapabilityError, *H22) as raised:
        _multinode({"up": (node_1, Shift(0.5, cap=None), 0)}).fit(
            LAW.frame(), **LAW.fit_columns(held=False), continuous_treatment=["A2"]
        )
    _assert_redirection(raised.value)


def test_h23_a_markov_order_on_several_nodes_is_refused() -> None:
    from cleverly.longitudinal import LongitudinalData

    data = LongitudinalData.from_frame(LAW.frame(), **LAW.fit_columns(held=False))
    named = (
        "markov_order=",
        "survival_model='hazard'",
        "survival_model='iterated_mean'",
        "drop markov_order=",
    )
    with _refused(CapabilityError, *named) as raised:
        _multinode({"a1": (1, 1, 1)}).fit(data.with_markov_order(1))
    _assert_redirection(raised.value)


def test_h26_a_known_tilt_after_the_first_node_is_refused() -> None:
    """A tilt after node 1 needs a declared mechanism there, which H26 refuses first."""
    from cleverly.interventions import Incremental
    from cleverly.longitudinal import DynamicRegimen

    frame = LAW.frame()
    for level in range(3):
        frame[f"p2_{level}"] = 1.0 / 3.0
    known = {"A2": {level: f"p2_{level}" for level in range(3)}}
    named = (
        "treatment_probabilities=",
        "'A2' at node 2",
        "survival_model='iterated_mean'",
        "treatment_probabilities={'A1'",
    )
    tilt = DynamicRegimen("tilt", (1, Incremental({0: 1.0, 1: 2.0, 2: 1.0}), 1))
    for regimens in ({"tilt": tilt}, {"always": (1, 1, 1)}):
        with _refused(CapabilityError, *named) as raised:
            _multinode(regimens).fit(
                frame, **LAW.fit_columns(held=False), treatment_probabilities=known
            )
        _assert_redirection(raised.value)


def test_h26_declared_retention_at_the_first_node_is_refused() -> None:
    frame = LAW.frame()
    columns = LAW.fit_columns(held=False)
    first = columns["censoring"][0]
    retention = {first: np.full(len(frame), 0.9)}
    message = (
        f"censoring_probabilities= declares the retention probabilities of {first!r} at node 1"
    )
    with pytest.raises(CapabilityError, match=re.escape(message)) as raised:
        _multinode({"always": (1, 1, 1)}).fit(frame, **columns, censoring_probabilities=retention)
    _assert_redirection(raised.value)


def test_h18_a_separable_regimen_on_several_nodes_is_refused() -> None:
    law = survival_law(causes=2)
    named = ("Separable", "at 3 nodes", "treatment='A'")
    with _refused(CapabilityError, *named) as raised:
        _multinode(
            {"a0": (0, 0, 0), "sep": Separable(arms={"death": 0, "relapse": 1}, first="death")},
            targeting="one_step",
        ).fit(law.frame(), **law.fit_columns(held=False))
    _assert_redirection(raised.value)


def test_h18_pooled_hazards_on_several_nodes_are_refused() -> None:
    named = ("hazard_pooling='pooled'", "3 nodes", "hazard_pooling='node'")
    with _refused(CapabilityError, *named) as raised:
        _multinode({"a0": (0, 0, 0)}, hazard_pooling="pooled").fit(
            LAW.frame(), **LAW.fit_columns(held=False)
        )
    assert raised.value.refusal.reason is RefusalReason.INVALID_DECLARATION


@pytest.mark.parametrize("estimator", ["ctmle", "drtmle"])
def test_h18_the_collaborative_and_drift_survival_fits_refuse_several_nodes(
    estimator: str,
) -> None:
    from cleverly.longitudinal.collaborative import SurvivalCTMLE
    from cleverly.longitudinal.drift import SurvivalDRTMLE

    cls = SurvivalCTMLE if estimator == "ctmle" else SurvivalDRTMLE
    name = cls.__name__
    with pytest.raises(CapabilityError, match=re.escape(f"{name} fits one baseline treatment")):
        settings = {"outcome_learner": _Refuse()}
        if estimator == "drtmle":
            settings = _refusing()
        cls({"a0": (0, 0, 0), "a1": (1, 1, 1)}, n_folds=1, **settings).fit(
            LAW.frame(), **LAW.fit_columns(held=False)
        )
