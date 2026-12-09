"""A support reason names which missing-data structure, or the intermediate, keeps a row out.

The key's ``missing`` axis holds a declared intermediate beside the missing-data structures. A
controlled direct effect fitted on complete data once read "differs in missing data" (X182-F9).
"""

from __future__ import annotations

import warnings
from dataclasses import replace

import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly import ATE, CausalStudy, ControlledDirectEffect, PointTreatment
from cleverly._summary import vocabulary
from cleverly._summary._estimates import plain_support_reason
from cleverly._support import _named_axis, registered_rows
from cleverly.datasets import make_cde


def _row_key(row_id: str):
    return next(row.key for row in registered_rows() if row.id == row_id)


@pytest.fixture(scope="module")
def cde_reason() -> str:
    visits, _ = make_cde(n=400, seed=2)
    study = CausalStudy(
        visits,
        design=PointTreatment(
            outcome="Y", treatment="A", adjustment=("W1", "W2", "W3"), intermediate="Z"
        ),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = study.estimate(
            ControlledDirectEffect(intermediate=0.0, contrast=ATE()),
            outcome_learner=LinearRegression(),
            treatment_learner=LogisticRegression(max_iter=1000),
            intermediate_learner=LogisticRegression(max_iter=1000),
            cross_fit=False,
            random_state=0,
        )
    (estimate,) = result.estimates.values()
    assert estimate.support.label == "experimental"
    return estimate.support.reason


def test_a_complete_data_cde_names_its_intermediate_not_missing_data(cde_reason: str) -> None:
    assert "differing on missing (intermediate)." in cde_reason
    plain = plain_support_reason(cde_reason)
    assert vocabulary.SUPPORT_MISSING["intermediate"] in plain
    assert "missing data" not in plain


def test_each_differing_structure_is_named_and_a_shared_one_is_not() -> None:
    complete = _row_key("T01.continuous")
    both = replace(complete, missing=("outcome", "intermediate"))
    assert _named_axis("missing", both, complete) == "missing (intermediate and outcome)"
    # Against a row that has the intermediate too, only the missing outcome differs.
    with_intermediate = replace(complete, missing=("intermediate",))
    assert _named_axis("missing", both, with_intermediate) == "missing (outcome)"
    # Mutation control: a missing axis whose difference is only "complete" keeps the bare name.
    assert _named_axis("missing", complete, replace(complete, missing=())) == "missing"


@pytest.mark.parametrize(
    ("names", "words"),
    [
        ("outcome", "missing outcomes"),
        ("intermediate and outcome", "a declared intermediate variable and missing outcomes"),
        ("censoring and eliminated", "censoring and an eliminated competing event"),
    ],
)
def test_the_plain_reason_reads_each_structure(names: str, words: str) -> None:
    reason = (
        "No registered study covers this configuration. "
        f"Nearest row: T01.continuous (canonical-tmle), differing on missing ({names}), engine."
    )
    assert f"differs in {words}, the estimation method." in plain_support_reason(reason)


def test_every_key_missing_name_has_plain_words() -> None:
    names = {name for row in registered_rows() for name in row.key.missing} - {"complete"}
    assert names <= set(vocabulary.SUPPORT_MISSING)
