"""Audit row X157's minor findings on incremental and risk-ratio tilts (F4, F5, F8, F9).

- F4: a risk-ratio tilt at a string-coded treatment is refused with the ``DataError`` that
  names the levels, not a raw float cast.
- F5: a boolean is not a factor, and distinct factors get distinct default names.
- F8: an incremental fit reads the untruncated mechanism, so it does not warn that bounded
  mechanism values were used.
- F9: a fitted mechanism at 0 or 1 makes every tilt the identity; the fit warns and the
  support report says so.
"""

from __future__ import annotations

import dataclasses
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

import cleverly as cv
from cleverly.estimators import TMLE
from cleverly.exceptions import DataError, PositivityWarning
from cleverly.interventions import Incremental, RiskRatioTilt
from cleverly.interventions.incremental import _degenerate_share

LEARNERS = {
    "outcome_learner": LogisticRegression(C=1e6, max_iter=1000),
    "treatment_learner": LogisticRegression(C=1e6, max_iter=1000),
    "random_state": 0,
}


def _frame(n: int = 600, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    w = rng.normal(size=(n, 2))
    a = rng.binomial(1, 1 / (1 + np.exp(-0.5 * w[:, 0])))
    y = rng.binomial(1, 1 / (1 + np.exp(-(0.3 * a + 0.4 * w[:, 1]))))
    return pd.DataFrame({"W1": w[:, 0], "W2": w[:, 1], "A": a, "Y": y})


def _positivity_messages(record: list[warnings.WarningMessage]) -> list[str]:
    return [str(item.message) for item in record if issubclass(item.category, PositivityWarning)]


def _incremental_fit(frame: pd.DataFrame) -> tuple[object, list[str]]:
    study = cv.CausalStudy(
        frame, design=cv.PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2"))
    )
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        result = study.estimate(
            cv.IncrementalMean([Incremental(1.0), Incremental(2.0)]), cross_fit=False, **LEARNERS
        )
    return result, _positivity_messages(record)


@pytest.mark.parametrize("labels", [("no", "yes"), ("0", "1")])
def test_f4_a_string_coded_treatment_is_refused_by_its_levels(labels: tuple[str, str]) -> None:
    frame = _frame()
    frame["A"] = np.where(frame["A"] == 1, labels[1], labels[0])
    with pytest.raises(DataError, match=r"coded 0 and 1, but A has levels"):
        TMLE(policies=[RiskRatioTilt(0.5)], **LEARNERS).fit(
            frame, outcome="Y", treatment="A", covariates=["W1", "W2"]
        )


@pytest.mark.parametrize("value", [True, False, np.bool_(True)])
def test_f5_a_boolean_is_not_a_factor(value: object) -> None:
    with pytest.raises(DataError, match="must be a number"):
        Incremental(value)  # type: ignore[arg-type]


def test_f5_distinct_factors_get_distinct_default_names() -> None:
    assert Incremental(2.0).name == "odds x2"
    assert Incremental(0.5).name == "odds x0.5"
    close = Incremental(2.0000001)
    assert close.name != "odds x2"
    assert float(close.name.removeprefix("odds x")) == 2.0000001


def test_f8_an_incremental_fit_does_not_claim_truncation() -> None:
    frame = _frame(seed=1)
    rng = np.random.default_rng(1)
    frame["A"] = rng.binomial(1, 0.01, len(frame))
    frame.loc[frame.index[:3], "A"] = 1  # at least a few treated
    _, messages = _incremental_fit(frame)
    assert not any("truncation bounds" in message for message in messages)


def test_f8_an_arm_fit_still_warns_on_truncation() -> None:
    """The control: the same law fitted for the ATE still warns."""
    frame = _frame(seed=1)
    rng = np.random.default_rng(1)
    frame["A"] = rng.binomial(1, 0.01, len(frame))
    frame.loc[frame.index[:3], "A"] = 1
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        TMLE(cross_fit=False, **LEARNERS).fit(
            frame, outcome="Y", treatment="A", covariates=["W1", "W2"]
        )
    assert any("truncation bounds" in message for message in _positivity_messages(record))


def test_f9_a_separated_mechanism_warns_and_the_support_report_says_so() -> None:
    frame = _frame(seed=2)
    frame["A"] = (frame["W1"] > 0).astype(int)
    result, messages = _incremental_fit(frame)
    assert any("of its probability on one level" in message for message in messages)
    assert not any("truncation bounds" in message for message in messages)
    row = result.diagnostics.support()["odds x2"]  # type: ignore[attr-defined]
    assert row.degenerate_share > 0.9
    assert "degenerate_mechanism" in row.summary().note_codes
    below = dataclasses.replace(row, degenerate_share=0.01)
    assert "degenerate_mechanism" not in below.summary().note_codes


def test_f9_an_overlapping_mechanism_is_not_degenerate() -> None:
    result, messages = _incremental_fit(_frame(seed=3))
    assert not any("of its probability on one level" in message for message in messages)
    row = result.diagnostics.support()["odds x2"]  # type: ignore[attr-defined]
    assert row.degenerate_share == 0.0
    assert "degenerate_mechanism" not in row.summary().note_codes


def test_f9_the_share_counts_rows_with_one_level_at_one() -> None:
    g = np.array([[1.0, 0.0], [1e-9, 1 - 1e-9], [0.4, 0.6], [0.3, 0.7]])
    assert _degenerate_share(g) == 0.5
    # Three levels: a zero level alone is not degenerate; all mass on one level is.
    three = np.array([[0.5, 0.5, 0.0], [0.0, 1.0, 0.0], [0.2, 0.3, 0.5], [1e-8, 1e-8, 1 - 2e-8]])
    assert _degenerate_share(three) == 0.5
    assert _degenerate_share(np.empty((0, 2))) == 0.0


def test_f9_a_declared_mechanism_is_not_called_overfit() -> None:
    """A declared known mechanism at 0 or 1 is not a fitted artefact: no overfit warning."""
    frame = _frame(seed=4)
    frame["A"] = (frame["W1"] > 0).astype(int)
    treated = frame["A"].to_numpy() == 1
    g1 = np.where(treated, 1 - 1e-7, 1e-7)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        TMLE(
            incremental=[Incremental(1.0), Incremental(2.0)],
            outcome_learner=LogisticRegression(C=1e6, max_iter=1000),
            cross_fit=False,
            random_state=0,
        ).fit(
            frame,
            outcome="Y",
            treatment="A",
            covariates=["W1", "W2"],
            treatment_probabilities={0: 1 - g1, 1: g1},
        )
    assert not any("estimated treatment mechanism" in m for m in _positivity_messages(record))
