"""Policy requests that name too few or clashing items are refused before any learner fits.

Audit findings X156-F1 to F4 and X157-F1: a one-item contrast ran every nuisance model and
returned an empty result whose ``summary()`` raised ``IndexError``; an empty request, two
policies with one name, and a dose policy on a binary treatment were refused late or not at all.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest

from cleverly import (
    CausalStudy,
    IncrementalEffect,
    IncrementalMean,
    LongitudinalTreatment,
    ModifiedTreatmentPolicy,
    ModifiedTreatmentPolicyEffect,
    PointTreatment,
    RegimeContrast,
    RegimeMean,
)
from cleverly.datasets import make_longitudinal
from cleverly.exceptions import CapabilityError, DataError
from cleverly.interventions import Incremental, Shift


class NeverFit:
    """A learner that fails the test if any fit reaches it."""

    def fit(self, *args: Any, **kwargs: Any) -> NeverFit:
        raise AssertionError("a learner ran before the refusal")

    def predict(self, x: Any) -> Any:
        raise AssertionError("a learner ran before the refusal")

    def predict_proba(self, x: Any) -> Any:
        raise AssertionError("a learner ran before the refusal")

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        return {}


class NeverFitRegressor:
    """:class:`NeverFit` without ``predict_proba``, for a continuous outcome's slot.

    A learner with ``predict_proba`` reads as a classifier, which a continuous outcome
    refuses on its own (X150-F6) before the request is checked.
    """

    def fit(self, *args: Any, **kwargs: Any) -> NeverFitRegressor:
        raise AssertionError("a learner ran before the refusal")

    def predict(self, x: Any) -> Any:
        raise AssertionError("a learner ran before the refusal")

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        return {}


def _point_frame(binary: bool) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"W": rng.standard_normal(300)})
    dose = 0.5 * frame["W"] + rng.standard_normal(300)
    frame["A"] = (dose > 0).astype(int) if binary else dose
    frame["Y"] = frame["A"] + frame["W"] + rng.standard_normal(300)
    return frame


@pytest.mark.parametrize(
    "build",
    [
        lambda: ModifiedTreatmentPolicyEffect([Shift(0.5, cap=None)]),
        lambda: IncrementalEffect([Incremental(2.0)]),
        lambda: IncrementalEffect([Incremental(2.0)], horizons=(1,)),
        lambda: RegimeContrast(regimens=(1,)),
        lambda: RegimeContrast(regimens={"treat": 1}),
    ],
    ids=["mtp-effect", "incremental-effect", "incremental-effect-horizons", "regimes", "dict"],
)
def test_a_one_item_contrast_is_refused_when_built(build: Any) -> None:
    with pytest.raises(CapabilityError, match="needs at least two; got 1") as raised:
        build()
    assert raised.value.refusal.alternative


def test_the_refusal_names_the_natural_course_as_the_missing_comparison() -> None:
    with pytest.raises(CapabilityError) as raised:
        ModifiedTreatmentPolicyEffect([Shift(0.5, cap=None)])
    assert "Shift(0.0, cap=None)" in str(raised.value.refusal.alternative)
    with pytest.raises(CapabilityError) as raised:
        IncrementalEffect([Incremental(2.0)])
    assert "Incremental(1.0)" in str(raised.value.refusal.alternative)


def test_a_one_tilt_incremental_effect_never_reaches_a_longitudinal_fit() -> None:
    # X157-F1, longitudinal route: method="ipsi" returned no estimate and summary() raised.
    panel, _ = make_longitudinal(n=200, seed=0)
    study = CausalStudy(
        panel,
        design=LongitudinalTreatment(
            outcome="Y",
            treatment=("A1", "A2"),
            baseline=("W1", "W2"),
            time_varying=((), ("L2",)),
            censoring=("C1", "C2"),
        ),
    )
    with pytest.raises(CapabilityError, match="needs at least two"):
        study.estimate(
            IncrementalEffect([Incremental(2.0)]),
            method="ipsi",
            outcome_learner=NeverFit(),
            treatment_learner=NeverFit(),
            censoring_learner=NeverFit(),
        )


@pytest.mark.parametrize(
    "build",
    [
        lambda: ModifiedTreatmentPolicy([]),
        lambda: ModifiedTreatmentPolicyEffect([]),
        lambda: IncrementalMean([]),
        lambda: IncrementalEffect([]),
        lambda: RegimeMean(regimens=()),
    ],
    ids=["mtp", "mtp-effect", "incremental-mean", "incremental-effect", "regime-mean"],
)
def test_an_empty_request_is_refused_when_built(build: Any) -> None:
    with pytest.raises(CapabilityError, match=r"is empty|needs at least two; got 0"):
        build()


@pytest.mark.parametrize(
    "holder", [ModifiedTreatmentPolicy, ModifiedTreatmentPolicyEffect], ids=["mean", "effect"]
)
def test_two_policies_with_one_name_are_refused(holder: Any) -> None:
    # X156-F3: the default name omits the cap, so these two estimates would share a label.
    with pytest.raises(DataError, match="name="):
        holder([Shift(0.5, cap=None), Shift(0.5, cap=2.0)])


@pytest.mark.parametrize(
    "build",
    [
        lambda: ModifiedTreatmentPolicyEffect([Shift(0.0, cap=None), Shift(0.5, cap=None)]),
        lambda: ModifiedTreatmentPolicy([Shift(0.5, cap=None)]),
        lambda: ModifiedTreatmentPolicy(
            [Shift(0.5, cap=None, name="a"), Shift(0.5, cap=2.0, name="b")]
        ),
        lambda: IncrementalMean([Incremental(2.0)]),
        lambda: IncrementalEffect([Incremental(1.0), Incremental(2.0)]),
        lambda: RegimeMean(regimens=(1,)),
        lambda: RegimeContrast(regimens=(0, 1)),
    ],
)
def test_a_well_formed_request_still_builds(build: Any) -> None:
    build()


def test_a_dose_policy_on_a_binary_treatment_is_refused_before_any_learner() -> None:
    # X156-F2: the refusal used to come after the nuisance fits, and planned_fits missed it.
    study = CausalStudy(
        _point_frame(binary=True),
        design=PointTreatment(outcome="Y", treatment="A", adjustment=("W",)),
    )
    request = ModifiedTreatmentPolicy([Shift(0.5, cap=None)])
    learners = {"outcome_learner": NeverFitRegressor(), "treatment_learner": NeverFit()}
    with pytest.raises(DataError, match="not levels of the node") as planned:
        study.planned_fits(request, **learners)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(type(planned.value)) as estimated:
            study.estimate(request, **learners)
    assert str(estimated.value) == str(planned.value)
