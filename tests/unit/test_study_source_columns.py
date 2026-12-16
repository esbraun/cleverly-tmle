"""A study keeps only the caller's columns that its design does not read (X136 C).

``CausalStudy`` once kept the caller's whole frame beside the prepared data, so a saved result
stored the data twice.  It now keeps the unused columns alone, the only ones an external score
(:meth:`~cleverly.study.IdentifiedEffect.assess_score`) can name that the prepared data does not
hold.  A score that names an adjustment column is read from the prepared covariates.

The size check carries a deliberate-mutation control: with the whole frame kept, as before, the
saved file breaks the bound.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

import cleverly.study as study_module
from cleverly import (
    ATE,
    CausalStudy,
    ConditionalContrast,
    LongitudinalTreatment,
    PointTreatment,
    TrialWithExternalData,
)
from cleverly.bases import Linear, Modifiers
from cleverly.datasets import make_longitudinal
from cleverly.exceptions import DataError
from tests.unit.test_score_assessment_tmle import law_frame, law_oracle

polars = pytest.importorskip("polars")

#: A saved point result stays under this multiple of its frame's bytes; it was about 2 when the
#: study kept the whole frame.
SIZE_BOUND = 1.3


def _score_effect(frame: Any, adjustment: tuple[str, ...] = ("W",)) -> Any:
    study = CausalStudy(
        frame, design=PointTreatment(outcome="Y", treatment="A", adjustment=adjustment)
    )
    return study.identify(ConditionalContrast(Modifiers(["W"]), model=Linear(["W"])))


def _assess(effect: Any, column: str, computed_from: tuple[str, ...] = ("W",)) -> Any:
    """The assessment, with the law's oracle when ``W`` is the only adjustment column."""
    fit = (
        law_oracle()
        if tuple(effect._study.design.adjustment) == ("W",)
        else {
            "outcome_learner": LogisticRegression(),
            "treatment_learner": LogisticRegression(),
            "cross_fit": False,
            "random_state": 0,
        }
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return effect.assess_score(
            column, computed_from=list(computed_from), score_kind="external", **fit
        )


def _psi(assessment: Any) -> np.ndarray:
    return np.array([estimate.psi for _, _, estimate in assessment.rows()])


# ------------------------------------------------------------------------- the saved size


def _numeric_frame(n: int = 20_000, p: int = 50) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    w = rng.normal(size=(n, p - 2))
    a = rng.binomial(1, 0.5, n).astype(float)
    y = rng.binomial(1, 1.0 / (1.0 + np.exp(-(w[:, 0] + a - 0.5)))).astype(float)
    return pd.DataFrame({"Y": y, "A": a, **{f"W{j}": w[:, j] for j in range(p - 2)}})


def _saved_ratio(tmp_path: Path) -> tuple[float, Any]:
    """The saved file's bytes over the frame's, on a frame with one unused column."""
    frame = _numeric_frame()
    adjustment = tuple(f"W{j}" for j in range(frame.shape[1] - 3))
    study = CausalStudy(
        frame, design=PointTreatment(outcome="Y", treatment="A", adjustment=adjustment)
    )
    result = study.identify(ATE()).estimate(
        outcome_learner=LogisticRegression(max_iter=200),
        treatment_learner=LogisticRegression(max_iter=200),
        cross_fit=False,
        random_state=0,
    )
    path = tmp_path / "result.joblib"
    result.save(path)
    frame_bytes = int(frame.memory_usage(index=True, deep=True).sum())
    return path.stat().st_size / frame_bytes, study


def test_a_saved_point_result_stores_the_data_once(tmp_path: Path) -> None:
    ratio, study = _saved_ratio(tmp_path)
    assert list(study._source.columns) == ["W47"]
    assert ratio < SIZE_BOUND, ratio


def test_the_size_bound_fails_when_the_study_keeps_the_whole_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Deliberate mutation: keeping the caller's frame, as before, breaks the bound."""
    monkeypatch.setattr(study_module, "_unused_columns", lambda data, design, prepared: data)
    ratio, study = _saved_ratio(tmp_path)
    assert study._source.shape[1] == 50
    assert ratio > SIZE_BOUND, ratio


# -------------------------------------------------------------------- which columns stay


def test_every_declared_role_is_left_out_and_every_other_column_kept() -> None:
    frame = law_frame()
    frame["R"] = 1.0
    frame["K"] = np.arange(len(frame)) // 10
    frame["D"] = 1.0
    frame["Z"] = frame["SB"]
    design = PointTreatment(
        outcome="Y",
        treatment="A",
        adjustment=("W",),
        missingness="D",
        weights="R",
        cluster="K",
    )
    study = CausalStudy(frame, design=design)
    assert list(study._source.columns) == ["S", "SB", "Z"]
    trial = law_frame().assign(T=lambda f: (np.arange(len(f)) % 2).astype(float))
    pooled = CausalStudy(
        trial,
        design=TrialWithExternalData(outcome="Y", treatment="A", adjustment=("W",), source="T"),
    )
    assert list(pooled._source.columns) == ["S", "SB"]


def test_a_design_whose_data_is_not_causal_data_keeps_nothing() -> None:
    frame, _ = make_longitudinal(n=100, seed=0)
    study = CausalStudy(
        frame,
        design=LongitudinalTreatment(
            outcome="Y",
            treatment=("A1", "A2"),
            baseline=("W1",),
            time_varying=((), ("L2",)),
            censoring=("C1", "C2"),
        ),
    )
    assert "W2" in frame.columns and study._source is None


# ---------------------------------------------------------------------- the external score


def test_a_polars_frame_keeps_polars_columns_and_scores_the_same() -> None:
    frame = law_frame()
    effect = _score_effect(polars.from_pandas(frame))
    source = effect._study._source
    assert isinstance(source, polars.DataFrame) and source.columns == ["S", "SB"]
    np.testing.assert_allclose(_psi(_assess(effect, "S")), _psi(_assess(_score_effect(frame), "S")))


def test_a_frame_with_no_unused_column_keeps_none_and_says_the_score_is_missing() -> None:
    frame = law_frame()[["W", "A", "Y"]]
    effect = _score_effect(frame)
    assert effect._study._source is None
    with pytest.raises(DataError, match="the score column 'S' is not in the study's data"):
        _assess(effect, "S")


def test_an_adjustment_column_as_the_score_is_read_from_the_prepared_data() -> None:
    frame = law_frame()
    frame["V"] = frame["S"]
    # Witness: the score differs from W, so reading the wrong covariate would move the estimate.
    assert not np.allclose(frame["S"], frame["W"])
    copy = _psi(_assess(_score_effect(frame, ("W", "S")), "V", ("W", "S")))
    as_adjustment = _psi(_assess(_score_effect(frame, ("W", "S")), "S", ("W", "S")))
    np.testing.assert_allclose(as_adjustment, copy, rtol=0, atol=1e-12)
    # A duplicate dropped from the covariates reads its retained twin.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        twin = _score_effect(frame.drop(columns="V").assign(T=frame["S"]), ("W", "S", "T"))
    np.testing.assert_allclose(_psi(_assess(twin, "T", ("W", "S", "T"))), copy, atol=1e-12)


def test_a_score_naming_another_role_is_refused_by_name() -> None:
    effect = _score_effect(law_frame())
    with pytest.raises(DataError, match="the score column 'Y' has a role in the design"):
        _assess(effect, "Y")
