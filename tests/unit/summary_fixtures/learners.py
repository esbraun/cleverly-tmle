"""The learner assessment of X130 Part A: ``result.diagnostics.learners()``.

One small GLM fit runs every check, so each check's note fires: calibration, the overfit gap,
the training-size drift, the swaps, the subsample ladder, and the reassignment plasmode at the
fewest draws it accepts. A second fixture plans the default checks without running them.
A third runs Part B's dose checks, the density coverage test and the ratio balance check, on a
density-route shift fit of a continuous dose, so their notes fire too. A fourth runs Part C's
history test on a cross-fitted longitudinal fit, so its note fires. A fifth reads an effect curve,
which routes the checks to the fit whose nuisances it read, so the route note fires (Part D).
"""

from __future__ import annotations

import functools
import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly import ATE, CausalStudy, PointTreatment
from cleverly._summary import vocabulary
from cleverly.data import CausalData
from cleverly.estimators import TMLE
from cleverly.interventions import Shift
from cleverly.learners import GLM
from cleverly.validation import ReassignmentLaw

from . import Case
from ._check_fidelity import close, header_values, text_tables

__all__ = ["FIXTURES"]

_COVARIATES = ("W1", "W2")


@functools.cache
def _fit() -> Any:
    """A linear fit at 900 rows, enough units for the subsample ladder's small rung."""
    rng = np.random.default_rng(0)
    w = rng.normal(size=(900, 2))
    a = (rng.random(900) < 1.0 / (1.0 + np.exp(-0.7 * w[:, 0]))).astype(int)
    y = 1.0 + a + w[:, 0] + 0.5 * w[:, 1] + rng.normal(size=900)
    frame = pd.DataFrame({"W1": w[:, 0], "W2": w[:, 1], "A": a, "Y": y})
    design = PointTreatment(outcome="Y", treatment="A", adjustment=_COVARIATES)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return (
            CausalStudy(frame, design=design)
            .identify(ATE())
            .estimate(
                outcome_learner=LinearRegression(),
                treatment_learner=LogisticRegression(),
                cross_fit=False,
                random_state=1,
                q_bounds=(-30.0, 30.0),
            )
        )


@functools.cache
def every_check() -> Any:
    """Every check run, so every check's note prints."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _fit().diagnostics.learners(
            checks="all",
            alternatives={"main terms": GLM()},
            n_replicates=10,
            # One candidate and linear learners keep the reassignment law cheap to build.
            reassignment=ReassignmentLaw(
                library=(("main terms", LogisticRegression()),),
                folds=3,
                reference_learner=LinearRegression(),
            ),
            random_state=0,
        )


@functools.cache
def dose_checks() -> Any:
    """The density coverage test and the ratio balance check on a density-route dose fit."""
    rng = np.random.default_rng(3)
    w = rng.normal(size=(600, 2))
    a = 0.6 * w[:, 0] + rng.normal(size=600)
    y = a + w[:, 0] + 0.5 * w[:, 1] + rng.normal(size=600)
    frame = pd.DataFrame({"W1": w[:, 0], "W2": w[:, 1], "A": a, "Y": y})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        data = CausalData.from_frame(
            frame,
            outcome="Y",
            treatment="A",
            covariates=list(_COVARIATES),
            treatment_kind="continuous",
        )
        fit = (
            TMLE(
                outcome_learner=LinearRegression(),
                treatment_learner=LogisticRegression(max_iter=2000),
                ratio="density",
                cross_fit=True,
                n_folds=3,
                random_state=2,
                q_bounds=(-60.0, 60.0),
                policies=[Shift(0.5, cap=None)],
            )
            .fit(data)
            .single()
        )
        return fit.diagnostics.learners(checks=("density", "ratio_balance"), random_state=0)


@functools.cache
def history_check() -> Any:
    """Part C's history test on the longitudinal summary fixtures' cross-fitted LTMLE fit."""
    from .longitudinal import means

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return means().diagnostics.learners(checks=("history",), random_state=0)


@functools.cache
def routed_curve() -> Any:
    """Calibration on a projection effect curve, read through its producing fit (Part D)."""
    from .conditional import curve_plain

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return curve_plain().diagnostics.learners(checks=("calibration",), random_state=0)


@functools.cache
def planned() -> Any:
    """The default checks counted, not run."""
    return _fit().diagnostics.learners(plan_only=True)


def read_learners(report: Any, text: str) -> None:
    """Assert that every number a learner assessment prints equals the report's.

    Parameters
    ----------
    report : LearnerAssessment
        The report.
    text : str
        Its short summary.
    """
    facts = header_values(text)
    assert facts["Estimand"] == report.estimand, facts
    assert close(facts["Estimate"], report.estimate), facts
    error = next(value for key, value in facts.items() if key.startswith("Standard error"))
    assert close(error, report.std_error), facts
    refits = facts["Refits"].removesuffix(" planned")
    assert int(refits.replace(",", "")) == report.planned_refits, facts
    tables = text_tables(text)
    assert tables, "the summary printed no table"
    _, labels, rows = tables[0]
    assert labels == ["check", "status", "flagged", "refits"], labels
    names = [vocabulary.LEARNER_CHECK_NAMES.get(c.name, c.name) for c in report.checks]
    assert [row[0] for row in rows] == names, rows
    # An empty flagged cell drops out of the parsed row, so the refits are read from its end.
    for row, check in zip(rows, report.checks, strict=True):
        assert row[1] == check.status, (row, check.status)
        assert int(row[-1].replace(",", "")) == check.refits, (row, check.refits)


def _case(build: Any) -> Case:
    return Case(build, names=_COVARIATES, fidelity=read_learners)


FIXTURES = {
    "learners_every_check": _case(every_check),
    # Planned checks carry no detail, so the full summary adds no section.
    "learners_planned": Case(planned, names=_COVARIATES, fidelity=read_learners, sectioned=False),
    "learners_dose_checks": _case(dose_checks),
    "learners_history": Case(
        history_check, names=("W1", "W2", "L2", "A1", "A2"), fidelity=read_learners
    ),
    # Calibration alone prints its reading as a note, so the full summary adds no section.
    "learners_routed_curve": Case(
        routed_curve, names=("age", "W2"), fidelity=read_learners, sectioned=False
    ),
}
