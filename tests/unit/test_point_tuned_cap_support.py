"""A point fit with a cap tuned on the data reads ``experimental`` outside its study's rows.

Row ``T21`` (``shift-policies``) covers a shift with a declared cap on the density route, on an
unbounded continuous outcome. Its study never fits a tuned cap. The point tuned-cap rows
(``T-point-mtp-tuning*``, study ``point-mtp-tuning``) cover a bounded outcome only, so no row
covers ``Shift(cap=DoseQuantile(...))`` on this unbounded outcome.

- Witness: the same shift with a declared cap reads ``supported``, so the tuned fit differs from
  a covered fit only in its cap.
- The tuned fit's key differs from the declared fit's key on the ``options`` axis alone, by
  ``tuned_cap``.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression

import cleverly._support as support
from cleverly.datasets import make_shift_dose, shift_dgp
from cleverly.estimators import TMLE
from cleverly.interventions import DoseQuantile, Shift
from cleverly.learners.density import bin_edges
from tests.studies.canonical_shift_policies import OracleShiftDensity

DECLARED = Shift(0.5, cap=3.0)
TUNED = Shift(0.5, cap=DoseQuantile(0.9), target="population")


def _fit(policy: Any, keys: list[Any]) -> Any:
    """Fit one shift, and record each point key the classifier reads."""
    frame, _ = make_shift_dose(n=400, seed=0)
    real = support.point_key

    def spy(*args: Any, **kwargs: Any) -> Any:
        found = real(*args, **kwargs)
        keys.append(found[0])
        return found

    with pytest.MonkeyPatch.context() as patch, warnings.catch_warnings():
        patch.setattr(support, "point_key", spy)
        warnings.simplefilter("ignore")
        return TMLE(
            policies=[policy],
            cross_fit=False,
            ratio="density",
            outcome_learner=LinearRegression(),
            density_bins=320,
            treatment_learner=OracleShiftDensity(
                shift_dgp(), tuple(bin_edges(np.asarray(frame["A"]), 320))
            ),
        ).fit(
            frame,
            outcome="Y",
            treatment="A",
            covariates=["W1", "W2", "W3"],
            treatment_kind="continuous",
        )


@pytest.fixture(scope="module")
def fits() -> dict[str, tuple[Any, list[Any]]]:
    found: dict[str, tuple[Any, list[Any]]] = {}
    for name, policy in (("declared", DECLARED), ("tuned", TUNED)):
        keys: list[Any] = []
        found[name] = (_fit(policy, keys), keys)
    return found


def test_a_declared_cap_reads_supported(fits: dict[str, Any]) -> None:
    assert {e.support.row for e in fits["declared"][0].single().estimates.values()} == {"T21"}
    assert {e.support.label for e in fits["declared"][0].single().estimates.values()} == {
        "supported"
    }


def test_a_tuned_cap_reads_experimental(fits: dict[str, Any]) -> None:
    assert {e.support.label for e in fits["tuned"][0].single().estimates.values()} == {
        "experimental"
    }


def test_the_keys_differ_only_by_the_tuned_cap_option(fits: dict[str, Any]) -> None:
    declared, tuned = fits["declared"][1][0], fits["tuned"][1][0]
    assert tuned.differing_axes(declared) == ("options",)
    assert ("tuned_cap", True) in tuned.options
    assert all(name != "tuned_cap" for name, _ in declared.options)
