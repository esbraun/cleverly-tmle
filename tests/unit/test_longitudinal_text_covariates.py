"""Text and category covariates in the longitudinal containers (X163-F1).

The containers used to read every covariate with a ``Float64`` cast: a text column raised a
raw narwhals error, and a ``Categorical`` of numbers was read as its category values, a label
read as a magnitude.  They now encode a non-numeric covariate as the point container does:
sorted levels, the first dropped, one 0/1 indicator per other level, a null ``nan`` in each.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly import CausalStudy, LongitudinalTreatment, LongPanel, RegimeContrast
from cleverly.datasets import make_longitudinal
from cleverly.exceptions import CapabilityError, DataError
from cleverly.longitudinal import LTMLE, LongitudinalData, ParametricGFormula

CONTRAST = "ate_regimen[always vs never]"
SPEC = {"outcome": "Y", "treatment": ["A1", "A2"], "censoring": ["C1", "C2"]}


def _learners() -> dict[str, Any]:
    return {
        "outcome_learner": LogisticRegression(max_iter=1000),
        "pseudo_learner": LinearRegression(),
        "treatment_learner": LogisticRegression(max_iter=1000),
        "censoring_learner": LogisticRegression(max_iter=1000),
    }


@pytest.fixture(scope="module")
def law() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    frame, _ = make_longitudinal(n=2000, seed=3)
    rng = np.random.default_rng(0)
    region = rng.integers(1, 6, len(frame)) * 10  # codes 10..50: labels, not magnitudes
    segment = np.array(["a", "b", "c"], dtype=object)[rng.integers(0, 3, len(frame))]
    # A segment that pushes treatment, so dropping or mis-reading it moves the estimate.
    frame["A1"] = np.where(segment == "c", 1.0, frame["A1"])
    return frame, region, segment


def _fit(frame: pd.DataFrame, baseline: list[str], later: list[str], **options: Any) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return LTMLE(
            {"always": 1, "never": 0}, reference="never", random_state=0, **_learners(), **options
        ).fit(frame, baseline=baseline, time_varying=[[], later], **SPEC)


def _hand(frame: pd.DataFrame, region: np.ndarray, segment: np.ndarray) -> pd.DataFrame:
    """The indicators the container should build, made by hand."""
    regions = pd.get_dummies(
        pd.Series(region, index=frame.index), prefix="R", prefix_sep="__", drop_first=True
    ).astype(float)
    segments = pd.get_dummies(
        pd.Series(segment, index=frame.index), prefix="seg", prefix_sep="__", drop_first=True
    ).astype(float)
    segments.loc[frame["C1"] == 0] = np.nan
    return pd.concat([frame, regions, segments], axis=1)


@pytest.mark.parametrize("n_folds", [1, 2])
@pytest.mark.parametrize(
    "spelling", ["object", "string", "pyarrow", "category"], ids=lambda value: value
)
def test_a_text_covariate_equals_its_hand_made_indicators(
    law: Any, spelling: str, n_folds: int
) -> None:
    frame, region, segment = law
    hand = _hand(frame, region, segment)
    expected = _fit(
        hand,
        ["W1", "W2", "R__20", "R__30", "R__40", "R__50"],
        ["L2", "seg__b", "seg__c"],
        n_folds=n_folds,
    )
    text = frame.copy()
    later = pd.Series(segment, index=frame.index).where(frame["C1"] == 1)
    dtype = {"object": object, "string": "string", "pyarrow": "string[pyarrow]"}.get(spelling)
    text["R"] = pd.Categorical(region) if spelling == "category" else region.astype(str)
    text["seg"] = later.astype("category") if spelling == "category" else later.astype(dtype)
    if spelling != "category":
        text["R"] = pd.Series([f"{value:02d}" for value in region], index=frame.index).astype(
            dtype
        )
    result = _fit(text, ["W1", "W2", "R"], ["L2", "seg"], n_folds=n_folds)
    assert result[CONTRAST].psi == pytest.approx(expected[CONTRAST].psi, abs=1e-12)
    assert [encoding.column for encoding in result.data.encodings] == ["R", "seg"]
    assert result.data.encodings[1].generated == ("seg__b", "seg__c")


def test_an_integer_category_is_read_as_labels_not_values(law: Any) -> None:
    frame, region, segment = law
    hand = _hand(frame, region, segment)
    expected = _fit(hand, ["W1", "W2", "R__20", "R__30", "R__40", "R__50"], ["L2"], n_folds=1)
    encoded = frame.assign(R=pd.Categorical(region))
    result = _fit(encoded, ["W1", "W2", "R"], ["L2"], n_folds=1)
    assert result[CONTRAST].psi == pytest.approx(expected[CONTRAST].psi, abs=1e-12)
    assert result.data.encodings[0].levels == (10, 20, 30, 40, 50)
    # The mutation control: the old silent path read the category values as a number.
    as_values = _fit(frame.assign(R=region.astype(float)), ["W1", "W2", "R"], ["L2"], n_folds=1)
    assert abs(as_values[CONTRAST].psi - result[CONTRAST].psi) > 1e-6


def test_a_null_while_in_study_names_the_source_column(law: Any) -> None:
    frame, _, segment = law
    text = frame.assign(seg=pd.Series(segment, index=frame.index).where(frame["C1"] == 1))
    text.loc[text.index[(text["C1"] == 1).to_numpy()][:5], "seg"] = None
    with pytest.raises(DataError, match=r"column 'seg' \(indicator 'seg__b'\) is missing"):
        _fit(text, ["W1", "W2"], ["L2", "seg"], n_folds=1)


def test_a_value_after_leaving_is_refused(law: Any) -> None:
    frame, _, segment = law
    text = frame.assign(seg=segment)
    with pytest.raises(DataError, match=r"column 'seg' .* had already left"):
        _fit(text, ["W1", "W2"], ["L2", "seg"], n_folds=1)


def test_a_one_level_column_is_screened_as_a_constant(law: Any) -> None:
    frame, _, _ = law
    text = frame.assign(site="north")
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        data = LongitudinalData.from_frame(text, baseline=["W1", "W2", "site"], **SPEC)
    assert "site__north" in data.dropped_covariates
    one = frame.assign(site=pd.Series("north", index=frame.index).where(frame["C1"] == 1))
    one.loc[one.index[(one["C1"] == 1).to_numpy()][:3], "site"] = None
    with pytest.raises(DataError, match="column 'site'"):
        LongitudinalData.from_frame(
            one, baseline=["W1", "W2"], time_varying=[[], ["L2", "site"]], **SPEC
        )


@pytest.mark.parametrize(
    ("values", "match"),
    [
        ([f"level {i}" for i in range(51)], "51 levels"),
        (["a@1", "b"], "containing '@'"),
    ],
)
def test_refusals(law: Any, values: list[str], match: str) -> None:
    frame, _, _ = law
    text = frame.assign(code=[values[i % len(values)] for i in range(len(frame))])
    with pytest.raises(DataError, match=match):
        LongitudinalData.from_frame(text, baseline=["W1", "code"], **SPEC)


def test_a_generated_name_may_not_take_a_column(law: Any) -> None:
    frame, _, segment = law
    text = frame.assign(seg=segment, seg__b=1.0)
    with pytest.raises(DataError, match="already columns"):
        LongitudinalData.from_frame(text, baseline=["W1", "seg"], **SPEC)


def test_polars_text_and_categorical(law: Any) -> None:
    polars = pytest.importorskip("polars")
    frame, region, segment = law
    hand = _hand(frame, region, segment)
    expected = _fit(hand, ["W1", "W2", "R__20", "R__30", "R__40", "R__50"], ["L2"], n_folds=1)
    text = polars.from_pandas(frame).with_columns(
        polars.Series("R", [f"{value:02d}" for value in region]).cast(polars.Categorical)
    )
    result = _fit(text, ["W1", "W2", "R"], ["L2"], n_folds=1)
    assert result[CONTRAST].psi == pytest.approx(expected[CONTRAST].psi, abs=1e-12)


def test_the_study_design_names_the_source_columns(law: Any) -> None:
    frame, _, segment = law
    text = frame.assign(seg=pd.Series(segment, index=frame.index).where(frame["C1"] == 1))
    design = LongitudinalTreatment(
        outcome="Y",
        treatment=("A1", "A2"),
        baseline=("W1", "W2"),
        time_varying=((), ("L2", "seg")),
        censoring=("C1", "C2"),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = CausalStudy(text, design=design).estimate(
            RegimeContrast({"always": 1, "never": 0}, reference="never"),
            n_folds=2,
            random_state=0,
            **_learners(),
        )
    assert np.isfinite(result[CONTRAST].psi)
    assert "seg__b" not in str(result.summary())


def _long(n: int = 600, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for unit in range(n):
        w = rng.normal()
        group = ["x", "y", "z"][unit % 3]
        for time in (1, 2):
            segment = None if time == 1 and unit % 4 == 0 else ("p" if rng.random() < 0.5 else "q")
            rows.append(
                {
                    "id": unit,
                    "t": time,
                    "W": w,
                    "G": group,
                    "seg": segment,
                    "A": int(rng.random() < 0.5),
                    "Y": float(rng.random() < 0.4) if time == 2 else np.nan,
                }
            )
    return pd.DataFrame(rows)


def test_a_long_panel_encodes_once_and_equals_the_wide_fit() -> None:
    long = _long()
    long.loc[long["t"] == 1, "seg"] = None  # first recorded at node 2: omitted at node 1
    data = LongitudinalData.from_long_panel(
        long, unit="id", time="t", treatment="A", baseline=["W", "G"], time_varying=["seg"],
        outcome="Y",
    )
    assert data.baseline_names == ("W", "G__y", "G__z")
    assert data.time_varying_names == ((), ("seg__q@2",))
    assert data.panel is not None and ("seg__q", 1) in data.panel.omitted
    hand = long.assign(
        G__y=(long["G"] == "y").astype(float),
        G__z=(long["G"] == "z").astype(float),
        seg__q=np.where(long["seg"].isna(), np.nan, (long["seg"] == "q").astype(float)),
    )
    built = LongitudinalData.from_long_panel(
        hand, unit="id", time="t", treatment="A", baseline=["W", "G__y", "G__z"],
        time_varying=["seg__q"], outcome="Y",
    )
    np.testing.assert_array_equal(data.baseline, built.baseline)
    np.testing.assert_array_equal(data.time_varying[1], built.time_varying[1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = CausalStudy(
            long,
            design=LongPanel(
                unit="id", time="t", treatment="A", baseline=("W", "G"),
                time_varying=("seg",), outcome="Y",
            ),
        ).estimate(
            RegimeContrast({"always": 1, "never": 0}, reference="never"),
            n_folds=2,
            random_state=0,
            outcome_learner=LogisticRegression(max_iter=1000),
            pseudo_learner=LinearRegression(),
            treatment_learner=LogisticRegression(max_iter=1000),
        )
    assert np.isfinite(result[CONTRAST].psi)


def test_the_g_formula_refuses_a_multilevel_column_after_baseline(law: Any) -> None:
    frame, _, segment = law
    text = frame.assign(seg=pd.Series(segment, index=frame.index).where(frame["C1"] == 1))
    with pytest.raises(CapabilityError, match="'seg' has 3 levels"):
        ParametricGFormula(
            {"always": 1, "never": 0},
            reference="never",
            outcome_learner=LogisticRegression(max_iter=1000),
            treatment_learner=LogisticRegression(max_iter=1000),
            censoring_learner=LogisticRegression(max_iter=1000),
            covariate_types={"L2": "normal"},
        ).fit(text, baseline=["W1", "W2"], time_varying=[[], ["L2", "seg"]], **SPEC)


def test_numeric_frames_build_the_same_arrays(law: Any) -> None:
    frame, _, _ = law
    data = LongitudinalData.from_frame(
        frame, baseline=["W1", "W2"], time_varying=[[], ["L2"]], **SPEC
    )
    assert data.encodings == ()
    assert data.baseline_names == ("W1", "W2")


def test_continuous_time_containers_refuse_a_text_covariate() -> None:
    from cleverly.survival.data import ContinuousSurvivalData

    frame = pd.DataFrame(
        {"T": [1.0, 2.0, 3.0, 4.0], "D": [1, 0, 1, 1], "A": [0, 1, 0, 1], "W": list("abab")}
    )
    with pytest.raises(DataError, match="covariate 'W'"):
        ContinuousSurvivalData.from_frame(frame, time="T", event="D", treatment="A", baseline=["W"])
