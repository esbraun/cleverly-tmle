"""``simulated_confounding`` on tuned and fitted point policies (X75 T75-s1, plan section 6).

The metadata check re-derives the stored assignment from the maps the fit resolved
(``PolicySet.fold_policies``), under the labels the fit reports, and never refits a tuner
or calls a fitted policy's ``fit``.  Each cell's replay refits the declared estimator on the
cell's perturbed data, so the tuner or ``fit`` is refitted there: every cell equals an
independent complete refit.  M75-s1 reads the declared tuned policy at the full-sample cap
for a fold-average fit, which the check must refuse.
"""

from __future__ import annotations

import importlib
import warnings
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from cleverly import CausalStudy, ModifiedTreatmentPolicy, PointTreatment
from cleverly.datasets import make_shift_dose
from cleverly.estimators.serialize import dumps, loads
from cleverly.exceptions import CapabilityError
from cleverly.interventions import DoseQuantile, FittedPolicy, Shift
from cleverly.sensitivity import simulated_confounding
from tests.unit._confounding_support import replacement as _replacement
from tests.unit._simulated_confounding_support import _GRID

request_module = importlib.import_module("cleverly.sensitivity._simulated_confounding_request")
tuned_module = importlib.import_module("cleverly.estimators._tuned_policies")


def _fitted_half(frame: Any) -> Shift:
    """A fit that reads the outcome: a larger shift where the training outcome is common."""
    return Shift(0.5 if float(np.mean(frame["Y"])) > 0.5 else 0.25, cap=None)


def _policy(kind: str) -> Any:
    if kind == "fitted":
        return FittedPolicy("tuned", fit=_fitted_half, target="fold_average")
    return Shift(0.5, cap=DoseQuantile(0.6), target=kind, name="tuned")


def _fit(kind: str) -> Any:
    frame, _ = make_shift_dose(n=240, seed=7)
    frame["Y"] = (frame["Y"] > frame["Y"].median()).astype(float)
    study = CausalStudy(
        frame,
        design=PointTreatment(
            outcome="Y", treatment="A", adjustment=("W1", "W2", "W3"), treatment_kind="continuous"
        ),
    )
    policies = (Shift(0.0, cap=None, name="natural course"), _policy(kind))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return study.identify(ModifiedTreatmentPolicy(policies=policies)).estimate(
            method="tmle",
            outcome_learner=LogisticRegression(max_iter=1000),
            treatment_learner=LogisticRegression(max_iter=1000),
            n_folds=2,
            learner_folds=2,
            random_state=7,
            simultaneous=False,
        )


def _alias(kind: str) -> str:
    return "ey_policy[tuned]" if kind == "population" else "ey_policy[tuned, fold average]"


KINDS = ["population", "fold_average", "fitted"]


@pytest.mark.parametrize("kind", KINDS)
def test_t75_s1_each_cell_equals_an_independent_complete_refit(kind: str) -> None:
    result = _fit(kind)
    alias = _alias(kind)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        surface = simulated_confounding(result, estimand=alias, grid=_GRID, random_state=31)
        assert surface.cells[0].estimate == result[alias].psi
        for cell in surface.cells[1:]:
            manual = result.estimator.refit(
                _replacement(result, surface, cell.treatment_strength, cell.outcome_strength),
                random_state=31,
            )
            assert cell.estimate == pytest.approx(manual[alias].psi, abs=1e-12)
    assert max(abs(cell.displacement) for cell in surface.cells) > 1e-3


@pytest.mark.parametrize("kind", KINDS)
def test_the_metadata_check_runs_on_a_loaded_result(kind: str) -> None:
    result = _fit(kind)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        loaded = loads(dumps(result))
        surface = simulated_confounding(loaded, estimand=_alias(kind), grid=_GRID, random_state=31)
    assert surface.cells[0].estimate == result[_alias(kind)].psi


def test_m75_s1_the_declared_map_at_the_full_sample_cap_is_refused() -> None:
    """M75-s1: the check reads the fold-average tuned policy at the full-sample cap."""
    result = _fit("fold_average")
    declared = result.estimator.policies
    in_sample = tuned_module.in_sample_policies(declared, result.data)
    stored = result.nuisance.policies
    full = tuple(
        None if entry is None else (in_sample[index],) * len(entry)
        for index, entry in enumerate(stored.fold_policies)
    )
    assert full != stored.fold_policies
    object.__setattr__(result.nuisance, "policies", replace(stored, fold_policies=full))
    with pytest.raises(CapabilityError, match="inconsistent structured policy metadata"):
        simulated_confounding(result, estimand=_alias("fold_average"), grid=_GRID, random_state=31)
