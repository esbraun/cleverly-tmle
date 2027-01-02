"""The support label of an in-sample density-route shift reads whether its density is learned.

The shift studies behind T21 and T22 give the method the exact density of their law. A density
learned from the data adds error that the influence-curve standard error omits (X121: on the
interventions page's law, a regularized booster at n = 3,000 gave SE over SD 0.76 to 0.85), so a
learned density matches no row and reads experimental, with T21 named as the nearest row.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly._support import density_learner_family
from cleverly.datasets import make_shift_dose, shift_dgp
from cleverly.estimators import TMLE
from cleverly.interventions import Shift
from cleverly.learners.density import bin_edges
from tests.studies.canonical_shift_policies import OracleShiftDensity


class _KnownDensity(LogisticRegression):
    """A density that declares itself the law's exact density."""

    cleverly_density = "known"


class _OtherMarker(LogisticRegression):
    """A marker with another value is not a declaration of a known density."""

    cleverly_density = "approximate"


def _fit(treatment_learner: Any = None, bins: int = 5) -> Any:
    frame, _ = make_shift_dose(n=400, seed=0)
    if treatment_learner is None:
        treatment_learner = OracleShiftDensity(
            shift_dgp(), tuple(bin_edges(np.asarray(frame["A"]), bins))
        )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return TMLE(
            policies=[Shift(0.0, cap=None), Shift(0.25, cap=None)],
            cross_fit=False,
            ratio="density",
            density_bins=bins,
            outcome_learner=LinearRegression(),
            treatment_learner=treatment_learner,
        ).fit(
            frame,
            outcome="Y",
            treatment="A",
            covariates=["W1", "W2", "W3"],
            treatment_kind="continuous",
        )


@pytest.mark.parametrize(
    ("learner", "family"),
    [
        (None, "adaptive"),
        (HistGradientBoostingClassifier(), "adaptive"),
        (LogisticRegression(), "donsker"),
        (_KnownDensity(), "known"),
        (_OtherMarker(), "adaptive"),
    ],
)
def test_the_density_family_reads_the_marker_then_the_learner_family(
    learner: Any, family: str
) -> None:
    assert density_learner_family(learner) == family


def test_a_known_density_reads_supported() -> None:
    result = _fit(bins=320).single()
    assert {e.support.label for e in result.estimates.values()} == {"supported"}
    assert "support" not in result.to_frame()


def test_a_coarse_known_density_stays_on_t21() -> None:
    result = _fit(bins=5).single()
    for estimate in result.estimates.values():
        assert estimate.support.row == "T21"
        assert estimate.support.label == "experimental"
        assert "5 core bins" in estimate.support.reason


@pytest.mark.parametrize(
    ("learner", "family"),
    [
        (HistGradientBoostingClassifier(max_depth=2, max_iter=50, random_state=0), "adaptive"),
        (LogisticRegression(max_iter=1000), "donsker"),
    ],
)
def test_a_learned_density_reads_experimental_beside_t21(learner: Any, family: str) -> None:
    result = _fit(learner).single()
    assert {e.support.label for e in result.estimates.values()} == {"experimental"}
    reasons = {e.support.reason for e in result.estimates.values()}
    assert len(reasons) == 1
    (reason,) = reasons
    assert "Nearest row: T21" in reason
    assert f"density_learner_family={family!r}" in reason
