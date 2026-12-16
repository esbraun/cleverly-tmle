"""C-TMLE's ``candidates=``, ``ordering=`` and ``selection_split=`` checks (X153-F3, F4, F5).

Each bad declaration is refused with a ``MethodConfigurationError`` that names what is wrong,
before any learner fits.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from cleverly.estimators import CTMLE
from cleverly.exceptions import MethodConfigurationError
from cleverly.learners import GLM

COVARIATES = ["W1", "W2", "W3", "W4"]


def _frame(n: int = 400, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    w = rng.normal(size=(n, len(COVARIATES)))
    a = rng.binomial(1, expit(0.6 * w[:, 0] - 0.5 * w[:, 1]))
    y = rng.binomial(1, expit(0.3 * w[:, 0] + 0.4 * a))
    frame = pd.DataFrame(w, columns=COVARIATES)
    frame["A"] = a
    frame["Y"] = y
    return frame


class _Counting(LogisticRegression):
    fits = 0

    def fit(self, *args: Any, **kwargs: Any) -> Any:
        type(self).fits += 1
        return super().fit(*args, **kwargs)


def _refused(match: str, **settings: Any) -> None:
    _Counting.fits = 0
    estimator = CTMLE(
        outcome_learner=GLM(family="binomial"),
        treatment_learner=_Counting(max_iter=1000),
        n_folds=2,
        random_state=5,
        estimands=("ate",),
        **settings,
    )
    with pytest.raises(MethodConfigurationError, match=match):
        estimator.fit(_frame(), outcome="Y", treatment="A")
    assert _Counting.fits == 0


def test_an_unknown_candidate_name_is_named() -> None:
    _refused(
        r"candidates names unknown covariate\(s\) \['Z9'\]; available",
        strategy="discrete",
        candidates=(("W1",), ("Z9",)),
    )


def test_an_unknown_ordering_name_is_named() -> None:
    _refused(
        r"ordering names unknown covariate\(s\) \['Z9'\]",
        strategy="ordered",
        ordering=("W1", "W2", "W3", "W4", "Z9"),
    )


def test_a_repeated_ordering_name_is_refused() -> None:
    _refused(
        r"ordering names \['W1'\] more than once",
        strategy="ordered",
        ordering=("W1", "W1", "W2", "W3", "W4"),
    )


@pytest.mark.parametrize("second", [("W1", "W2"), ("W2", "W1")])
def test_a_repeated_candidate_set_is_refused(second: tuple[str, ...]) -> None:
    _refused(
        r"candidates entries 0 and 1 are the same covariate set",
        strategy="discrete",
        candidates=(("W1", "W2"), second),
    )


def test_a_name_repeated_inside_a_candidate_is_refused() -> None:
    _refused(
        r"candidates entry 0 names a covariate more than once",
        strategy="discrete",
        candidates=(("W1", "W1"),),
    )


def test_split_labels_from_one_name_the_labels() -> None:
    """Refused when the settings are declared: no data is read and nothing fits."""
    labels = tuple(int(i) for i in np.arange(400) % 3 + 1)
    with pytest.raises(
        MethodConfigurationError,
        match=r"selection_split= labels must run 0 to V-1 with every label used; got labels "
        r"\[1, 2, 3\]",
    ):
        CTMLE(selection_split=labels, selection_folds=3)
