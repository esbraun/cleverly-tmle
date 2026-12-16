"""A study keeps only the caller's columns that its design does not read (X136 C).

``CausalStudy`` once kept the caller's whole frame beside the prepared data, so a saved result
stored the data twice.  It now keeps the unused columns alone, the only ones an external score
(:meth:`~cleverly.study.IdentifiedEffect.assess_score`) can name that the prepared data does not
hold.  A score that names an adjustment column is read from the prepared covariates.

The size check carries a deliberate-mutation control: with the whole frame kept, as before, the
saved file breaks the bound.
"""

from __future__ import annotations

import dataclasses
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
    CaseControl,
    CausalStudy,
    ConditionalContrast,
    LongitudinalTreatment,
    MediatedTreatment,
    PointTreatment,
    ReplicateDesign,
    TrialWithExternalData,
)
from cleverly.bases import Linear, Modifiers
from cleverly.datasets import make_binary_outcome, make_longitudinal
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
    monkeypatch.setattr(study_module, "_unused_columns", lambda data, design: data)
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
    # A pandas selection is a copy: it shares no memory with the caller's frame.
    assert not np.shares_memory(study._source["S"].to_numpy(), frame["S"].to_numpy())


#: Each ``PointTreatment`` field that names columns, with a declaration that puts the new
#: column ``N`` in that role.  ``phase_one`` and ``treatment_probabilities`` are left out of
#: the role list on purpose (each can be an external score); every other field names no column.
ROLE_FIELDS: dict[str, dict[str, Any]] = {
    "outcome": {"outcome": "N"},
    "treatment": {"treatment": "N"},
    "adjustment": {"adjustment": ("W", "N")},
    "missingness": {"missingness": "N"},
    "intermediate": {"intermediate": "N"},
    "weights": {"weights": "N"},
    "cluster": {"cluster": "N"},
    "strata": {"adjustment": ("W", "N"), "strata": ("N",)},
    "treatment_missingness": {"treatment_missingness": "N"},
    "treatment_adjustment": {"adjustment": ("W", "N"), "treatment_adjustment": ("N",)},
    "continuous_treatment": {"treatment": ("A", "N"), "continuous_treatment": ("N",)},
    "phase_two": {"phase_two": "N"},
    "sampling_probability": {"phase_two": "C", "sampling_probability": "N"},
    "certain": {"phase_two": "C", "certain": "N"},
    "replicates": {
        "weights": "R",
        "replicates": ReplicateDesign(columns=("N", "r2"), type="JKn", strata="N"),
    },
    "case_control": {
        "case_control": CaseControl(
            matched_set="N", matched_on="N", prevalence_given_match={0: 0.1, 1: 0.2}
        )
    },
}
SCORE_FIELDS = {"phase_one": {"phase_two": "C", "phase_one": ("N",)}}
NO_COLUMN_FIELDS = {
    "randomized",
    "weights_type",
    "weights_estimated",
    "treatment_kind",
    "outcome_family",
    "mechanism_law",
    "treatment_support",
    "dose_atoms",
    "treatment_probabilities",
}


def test_every_point_treatment_field_that_names_a_column_is_classified() -> None:
    """A new column-naming field fails here until it joins the role list or the exemptions."""
    names = {item.name for item in dataclasses.fields(PointTreatment)}
    assert names == set(ROLE_FIELDS) | set(SCORE_FIELDS) | NO_COLUMN_FIELDS
    base = {"outcome": "Y", "treatment": "A", "adjustment": ("W",)}
    for name, declared in {**ROLE_FIELDS, **SCORE_FIELDS}.items():
        design = PointTreatment(**{**base, **declared})
        assert ("N" in design._role_columns) is (name in ROLE_FIELDS), name


def test_a_trial_or_mediation_study_keeps_nothing() -> None:
    """Neither design can assess an external score, so neither keeps an unused column."""
    trial = law_frame().assign(T=lambda f: (np.arange(len(f)) % 2).astype(float))
    pooled = CausalStudy(
        trial,
        design=TrialWithExternalData(outcome="Y", treatment="A", adjustment=("W",), source="T"),
    )
    frame = law_frame()
    mediated = CausalStudy(
        frame,
        design=MediatedTreatment(outcome="Y", treatment="A", mediators=("SB",), adjustment=("W",)),
    )
    assert "S" in frame.columns and pooled._source is None and mediated._source is None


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


def test_int_and_bool_adjustment_columns_score_as_their_float_copies() -> None:
    frame = law_frame()
    cell = frame["W"].astype(int)
    frame["K"] = (3 * cell + 1).astype("int64")
    frame["B"] = cell == 2
    frame["KF"], frame["BF"] = frame["K"].astype(float), frame["B"].astype(float)
    adjustment = ("W", "K", "B")
    effect = _score_effect(frame, adjustment)
    for column, copy in (("K", "KF"), ("B", "BF")):
        np.testing.assert_allclose(
            _psi(_assess(effect, column, adjustment)),
            _psi(_assess(effect, copy, adjustment)),
            rtol=0,
            atol=1e-12,
        )


def test_a_known_treatment_probability_column_stays_a_score() -> None:
    frame = law_frame()
    frame["P1"] = 0.3 + 0.2 * frame["W"]
    frame["P0"] = 1.0 - frame["P1"]
    design = PointTreatment(
        outcome="Y", treatment="A", adjustment=("W",), treatment_probabilities={1: "P1", 0: "P0"}
    )
    assert {"P1", "P0"} <= set(CausalStudy(frame, design=design)._source.columns)


def _two_phase(adjustment: tuple[str, ...] = ("W1", "W2", "W3")) -> tuple[pd.DataFrame, Any]:
    frame, _ = make_binary_outcome(n=600, seed=3)
    rng = np.random.default_rng(3)
    frame["C"] = (rng.random(600) < np.where(frame["Y"] == 1, 0.8, 0.3)).astype(float)
    frame["Aux"] = 1.0 + frame["W1"]
    frame["S"] = frame["Aux"]
    design = PointTreatment(
        outcome="Y",
        treatment="A",
        adjustment=adjustment,
        phase_two="C",
        phase_one=("W1", "W2", "Y", "A", "Aux"),
    )
    study = CausalStudy(frame, design=design)
    return frame, study.identify(ConditionalContrast(Modifiers(["W1"]), model=Linear(["W1"])))


def test_a_phase_one_auxiliary_column_stays_a_score() -> None:
    """The witness that a column outside the role list stays: main read it as a score."""
    _, effect = _two_phase()
    assert {"Aux", "S"} <= set(effect._study._source.columns)
    aux = _psi(_assess(effect, "Aux", ("W1",)))
    np.testing.assert_allclose(aux, _psi(_assess(effect, "S", ("W1",))), rtol=0, atol=1e-12)


def test_a_phase_two_adjustment_column_is_refused_with_how_to_declare_it() -> None:
    _, effect = _two_phase()
    with pytest.raises(DataError, match=r"recorded in phase two only.*name it in phase_one="):
        _assess(effect, "W3", ("W3",))


def test_a_score_naming_another_role_is_refused_by_name() -> None:
    effect = _score_effect(law_frame())
    with pytest.raises(DataError, match="the score column 'Y' has a role in the design"):
        _assess(effect, "Y")
