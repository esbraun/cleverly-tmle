"""Covariate-balance summaries the contract test checks (X92 V11).

A two-arm fit prints one table, a three-arm fit one per arm against the others. Fits are
compact and in sample with linear and logistic learners, so their tables carry no null band;
the declared pilot's fixed score gets bands from treatment redraws (X132), and a declaration of
a constant half for a treatment that follows a covariate leaves that covariate a finding.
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
from cleverly.datasets import make_linear_ate, make_multi_arm, make_randomized_pilot
from cleverly.sensitivity import CovariateBalance, covariate_balance

from . import Case
from ._check_fidelity import close, header_values, text_tables

__all__ = ["FIXTURES"]


def _balance(frame: Any, adjustment: tuple[str, ...]) -> CovariateBalance:
    # A treatment named in lower case, because the contract's header reader takes a capital
    # letter followed by a colon later in the line for the next label.
    frame = frame.rename(columns={"A": "arm"})
    study = CausalStudy(
        frame, design=PointTreatment(outcome="Y", treatment="arm", adjustment=adjustment)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = study.identify(ATE()).estimate(
            outcome_learner=LinearRegression(),
            treatment_learner=LogisticRegression(max_iter=1000),
            cross_fit=False,
            random_state=0,
        )
    return covariate_balance(result)


@functools.cache
def two_arms() -> CovariateBalance:
    """A two-arm fit with a confounded treatment."""
    return _balance(make_linear_ate(n=400, seed=71)[0], ("W1", "W2", "W3", "W4"))


@functools.cache
def three_arms() -> CovariateBalance:
    """Three arms: each against the others."""
    return _balance(make_multi_arm(n=400, seed=5)[0], ("W1", "W2", "W3"))


@functools.cache
def declared() -> CovariateBalance:
    """A pilot whose data declare the offer chances: the weights read those, not a model."""
    frame, _ = make_randomized_pilot(n=400, seed=3)
    study = CausalStudy(
        frame,
        design=PointTreatment(
            outcome="transition_success",
            treatment="transition_navigation",
            adjustment=("discharge_risk", "prior_utilization"),
            treatment_probabilities={0: "chance_no_offer", 1: "chance_offer"},
        ),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = study.identify(ATE(reference=0)).estimate(
            outcome_learner=LogisticRegression(max_iter=1000), cross_fit=False, random_state=0
        )
    return covariate_balance(result)


@functools.cache
def wrong_declaration() -> CovariateBalance:
    """A declared constant half while the treatment follows ``W1``: ``W1`` is a finding."""
    rng = np.random.default_rng(11)
    n = 500
    w1, w2 = rng.normal(size=n), rng.normal(size=n)
    chance = 1.0 / (1.0 + np.exp(-(0.5 * w1 - 0.4 * w2)))
    frame = pd.DataFrame(
        {
            "W1": w1,
            "W2": w2,
            "arm": (rng.random(n) < chance).astype(float),
            "p0": 0.5,
            "p1": 0.5,
        }
    )
    frame["Y"] = (rng.random(n) < 0.3 + 0.2 * frame["arm"]).astype(float)
    study = CausalStudy(
        frame,
        design=PointTreatment(
            outcome="Y",
            treatment="arm",
            adjustment=("W1", "W2"),
            treatment_probabilities={0: "p0", 1: "p1"},
        ),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = study.identify(ATE()).estimate(
            outcome_learner=LogisticRegression(max_iter=1000), cross_fit=False, random_state=0
        )
    balance = covariate_balance(result)
    assert balance.findings, "the wrong declaration must leave a finding"
    return balance


def read_balance(balance: CovariateBalance, text: str) -> None:
    """Assert that every number a balance summary prints equals the object's.

    Parameters
    ----------
    balance : CovariateBalance
        The balance.
    text : str
        Its short summary.
    """
    facts = header_values(text)
    assert facts[vocabulary.BALANCE_TREATMENT] == balance.treatment
    assert int(facts[vocabulary.ROWS].replace(",", "")) == balance.n
    covariates = {row.covariate for row in balance.rows}
    assert int(facts[vocabulary.BALANCE_COVARIATES]) == len(covariates)
    tables = text_tables(text)
    assert len(tables) == len(balance.contrasts)
    tested = balance.reference is not None
    if tested:
        assert facts[vocabulary.FAMILY_LEVEL] == balance.band_level
        found, family = facts[vocabulary.BALANCE_FINDINGS].split(" of ")
        assert (int(found), int(family)) == (len(balance.findings), balance.family_size)
    for contrast, (title, labels, rows) in zip(balance.contrasts, tables, strict=True):
        assert title == (contrast if len(balance.contrasts) > 1 else "")
        columns = vocabulary.BALANCE_BAND_COLUMNS if tested else vocabulary.BALANCE_COLUMNS
        assert labels == list(columns)
        expected = sorted(balance.rows_of(contrast), key=lambda row: -abs(row.smd_unweighted))
        assert [cells[0] for cells in rows] == [row.covariate for row in expected]
        for cells, row in zip(rows, expected, strict=True):
            assert close(cells[1], row.smd_unweighted), (cells, row)
            assert close(cells[2], row.smd_weighted), (cells, row)
            if tested:
                low, high = (part.strip() for part in cells[3].strip("[]").split(","))
                assert close(low, row.smd_null_low), (cells, row)
                assert close(high, row.smd_null_high), (cells, row)
                shown = cells[4]
                if shown.startswith("<"):
                    assert row.smd_weighted_p < float(shown[1:]), (cells, row)
                else:
                    assert close(shown, row.smd_weighted_p), (cells, row)


def _case(build: Any) -> Case:
    return Case(build, fidelity=read_balance)


FIXTURES = {
    "balance_two_arms": _case(two_arms),
    "balance_three_arms": _case(three_arms),
    "balance_declared": _case(declared),
    "balance_wrong_declaration": _case(wrong_declaration),
}
