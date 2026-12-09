"""A held intermediate level is a value of the intermediate column, on any two-level coding.

The data codes a two-level intermediate to 0/1 by sorted value. A controlled direct effect
names the level in the column's own values, so ``intermediate=1`` on a 1/2 column holds the
column at 1 (code 0), never at its upper value. Each fit on a recoded column must equal the
0/1 fit at the matching level exactly, since both run on the same coded data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from cleverly import ATE, CausalStudy, ControlledDirectEffect, PointTreatment
from cleverly.data.causal_data import CausalData
from cleverly.exceptions import DataError

COVARIATES = ("w0", "w1", "w2")


def _frame(n: int = 600, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    w = rng.normal(size=(n, 3))
    a = rng.binomial(1, 1 / (1 + np.exp(-0.5 * w[:, 0])))
    z = rng.binomial(1, 1 / (1 + np.exp(-(0.9 * a - 0.2 + 0.4 * w[:, 1]))))
    # A direct effect that differs between the two levels, so the wrong level shows.
    eta = -0.3 + 0.9 * a + 0.6 * z - 1.8 * a * z + 0.5 * w[:, 2]
    y = rng.binomial(1, 1 / (1 + np.exp(-eta)))
    frame = pd.DataFrame(w, columns=list(COVARIATES))
    frame["A"], frame["Z"], frame["Y"] = a, z, y
    return frame


def _fit(frame: pd.DataFrame, level: object) -> pd.Series:
    learner = LogisticRegression(max_iter=500)
    study = CausalStudy(
        frame,
        design=PointTreatment(outcome="Y", treatment="A", adjustment=COVARIATES, intermediate="Z"),
    )
    result = study.identify(ControlledDirectEffect(intermediate=level, contrast=ATE())).estimate(
        outcome_learner=learner,
        treatment_learner=learner,
        intermediate_learner=learner,
        cross_fit=False,
        random_state=0,
    )
    return result


CODINGS = {
    "one-two": (lambda z: z + 1, (1, 2)),
    "strings": (lambda z: np.where(z == 1, "yes", "no"), ("no", "yes")),
    "booleans": (lambda z: z.astype(bool), (False, True)),
}


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return _frame()


@pytest.fixture(scope="module")
def coded_fits(frame: pd.DataFrame) -> dict[float, float]:
    return {code: float(_fit(frame, code).to_frame()["psi"].iloc[0]) for code in (0.0, 1.0)}


@pytest.mark.parametrize("coding", sorted(CODINGS))
def test_each_level_holds_its_own_value(
    frame: pd.DataFrame, coded_fits: dict[float, float], coding: str
) -> None:
    recode, levels = CODINGS[coding]
    recoded = frame.assign(Z=recode(frame["Z"].to_numpy()))
    for code, level in enumerate(levels):
        result = _fit(recoded, level)
        assert result.to_frame()["psi"].iloc[0] == coded_fits[float(code)]
        assert result.intermediate_value == float(code)
        assert result.to_frame()["intermediate"].iloc[0] == level


def test_the_two_levels_differ(coded_fits: dict[float, float]) -> None:
    # The nonzero witness: the law's direct effect differs between the levels, so a fit that
    # held the wrong level could not pass the equality above.
    assert abs(coded_fits[0.0] - coded_fits[1.0]) > 0.1


@pytest.mark.parametrize(
    ("coding", "level"), [("one-two", 0), ("one-two", 3.0), ("strings", 1.0), ("strings", "maybe")]
)
def test_a_value_the_column_does_not_take_is_refused(
    frame: pd.DataFrame, coding: str, level: object
) -> None:
    recode, levels = CODINGS[coding]
    recoded = frame.assign(Z=recode(frame["Z"].to_numpy()))
    with pytest.raises(DataError, match="takes the values") as raised:
        _fit(recoded, level)
    for value in levels:
        assert str(value) in str(raised.value)


def test_summary_names_the_column_value(frame: pd.DataFrame) -> None:
    text = str(_fit(frame.assign(Z=frame["Z"] + 1), 2).summary(detail="full"))
    assert "Z = 2" in text or "at 2" in text
    assert "Z = 1 " not in text


def test_identity_map_mutation_fails(
    frame: pd.DataFrame, coded_fits: dict[float, float], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Deliberate mutation: read the requested value as the code, the behaviour before the
    # level map. The 1/2 fit at 1 then holds the upper value and leaves the 0/1 fit at 0.
    monkeypatch.setattr(CausalData, "intermediate_code", lambda self, level: float(level))
    mutated = float(_fit(frame.assign(Z=frame["Z"] + 1), 1).to_frame()["psi"].iloc[0])
    assert mutated != coded_fits[0.0]
    assert mutated == coded_fits[1.0]
