"""Text and category covariates in the longitudinal containers (X163-F1).

The containers used to read every covariate with a ``Float64`` cast: a text column raised a
raw narwhals error, and a ``Categorical`` of numbers was read as its category values, a label
read as a magnitude.  They now encode a non-numeric covariate as the point container does:
sorted levels, the first dropped, one 0/1 indicator per other level, a null ``nan`` in each.
"""

from __future__ import annotations

import warnings
from decimal import Decimal
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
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
        text["R"] = pd.Series([f"{value:02d}" for value in region], index=frame.index).astype(dtype)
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
        long,
        unit="id",
        time="t",
        treatment="A",
        baseline=["W", "G"],
        time_varying=["seg"],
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
        hand,
        unit="id",
        time="t",
        treatment="A",
        baseline=["W", "G__y", "G__z"],
        time_varying=["seg__q"],
        outcome="Y",
    )
    np.testing.assert_array_equal(data.baseline, built.baseline)
    np.testing.assert_array_equal(data.time_varying[1], built.time_varying[1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = CausalStudy(
            long,
            design=LongPanel(
                unit="id",
                time="t",
                treatment="A",
                baseline=("W", "G"),
                time_varying=("seg",),
                outcome="Y",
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


def _survival_frame() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    n = 200
    x1, a = rng.normal(size=n), rng.integers(2, size=n)
    t = rng.exponential(np.exp(-0.3 * x1), n) + 0.01
    event = (rng.random(n) < 0.7).astype(int)
    return pd.DataFrame({"time": t, "event": event, "A": a, "x1": x1})


_SURVIVAL_ROLES: dict[str, Any] = {"time": "time", "event": "event", "treatment": "A"}


def _survival_routes(frame: Any, baseline: list[str]) -> dict[str, Any]:
    """The direct fit, its plan and the study route, each as a call."""
    from cleverly import TimeToEvent
    from cleverly.survival import ContinuousSurvivalTMLE, CoxHazard

    estimator = ContinuousSurvivalTMLE(
        (0.5,),
        cross_fit=False,
        random_state=0,
        hazard_library=[CoxHazard("main")],
        censoring_library=[CoxHazard("main")],
    )
    call = {**_SURVIVAL_ROLES, "baseline": baseline}
    return {
        "fit": lambda: estimator.fit(frame, **call),
        "plan": lambda: estimator._planned_fits(frame, **call),
        "study": lambda: CausalStudy(frame, design=TimeToEvent(**call, grid="continuous")),
    }


@pytest.mark.parametrize("route", ["fit", "plan", "study"])
@pytest.mark.parametrize(
    "kind", ["text", "numeric-text", "category", "polars-text", "date", "complex", "huge", "signal"]
)
def test_every_continuous_time_route_names_a_text_baseline(route: str, kind: str) -> None:
    frame = _survival_frame()
    high = frame["x1"] > 0
    column: Any = {
        "text": np.where(high, "hi", "lo").astype(object),
        "numeric-text": np.where(high, "2", "1").astype(object),
        "category": pd.Categorical(np.where(high, 2, 1)),
        "polars-text": np.where(high, "hi", "lo").astype(object),
        "signal": np.array([Decimal("sNaN")] * 200, dtype=object),
        "huge": np.array([10**400] * 200, dtype=object),
        "complex": np.array([complex(i, 1) for i in range(200)], dtype=object),
        "date": pd.Timestamp("2020-01-01") + pd.to_timedelta(np.arange(200), unit="D"),
    }[kind]
    frame["x3"] = column
    native: Any = pl.from_pandas(frame) if kind == "polars-text" else frame
    with pytest.raises(DataError, match=r"covariate 'x3' is .*0/1 indicator columns"):
        _survival_routes(native, ["x1", "x3"])[route]()


def test_an_arrow_decimal256_baseline_is_read_as_numbers() -> None:
    from cleverly.survival import ContinuousSurvivalTMLE

    pa = pytest.importorskip("pyarrow")
    table = pa.Table.from_pandas(_survival_frame())
    values = [Decimal(i) / 8 for i in range(200)]
    table = table.append_column("x3", pa.array(values, type=pa.decimal256(50, 3)))
    data = ContinuousSurvivalTMLE._container(table, **_SURVIVAL_ROLES, baseline=["x1", "x3"])
    np.testing.assert_array_equal(data.baseline[:, 1], np.arange(200) / 8)


def test_the_indicator_remedy_fits_in_continuous_time() -> None:
    frame = _survival_frame().assign(x3=lambda f: (f["x1"] > 0).astype(int))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for call in _survival_routes(frame, ["x1", "x3"]).values():
            assert call() is not None


def _numeric_baselines() -> dict[str, Any]:
    x = np.random.default_rng(0).normal(size=200)
    return {
        "float": x,
        "float32": x.astype(np.float32),
        "integer": np.arange(200),
        "boolean": x > 0,
        "object-float": x.astype(object),
        "object-boolean": (x > 0).astype(object),
        "sparse-float": pd.arrays.SparseArray(np.where(x > 0, x, 0.0), fill_value=0.0),
        "sparse-boolean": pd.arrays.SparseArray(x > 0, fill_value=False),
        "sparse-object": pd.arrays.SparseArray(x.astype(object)),
        "decimal": np.array([Decimal(i) / 8 for i in range(200)], dtype=object),
    }


@pytest.mark.parametrize("kind", list(_numeric_baselines()))
def test_numeric_baselines_keep_their_values(kind: str) -> None:
    from cleverly.survival import ContinuousSurvivalTMLE
    from cleverly.survival.data import ContinuousSurvivalData

    values = _numeric_baselines()[kind]
    expected = np.asarray(values).astype(float)
    frame = _survival_frame().assign(x3=values)
    natives: list[Any] = [frame]
    if kind in ("object-float", "object-boolean"):
        object_column = pl.Series("x3", list(values), dtype=pl.Object)
        natives.append(pl.from_pandas(frame.drop(columns="x3")).with_columns(object_column))
    roles = {**_SURVIVAL_ROLES, "baseline": ["x1", "x3"]}
    for native in natives:
        for build in (ContinuousSurvivalTMLE._container, ContinuousSurvivalData.from_frame):
            np.testing.assert_array_equal(build(native, **roles).baseline[:, 1], expected)


@pytest.mark.parametrize("dtype", ["float64", "Float64", "Int64", "boolean", "object"])
def test_a_missing_baseline_is_named_in_continuous_time(dtype: str) -> None:
    from cleverly.survival import ContinuousSurvivalTMLE
    from cleverly.survival.data import ContinuousSurvivalData

    values = pd.Series([1, 0] * 100, dtype=dtype)
    values[3] = np.nan if dtype == "float64" else pd.NA
    frame = _survival_frame().assign(x3=values)
    roles = {**_SURVIVAL_ROLES, "baseline": ["x1", "x3"]}
    for build in (ContinuousSurvivalTMLE._container, ContinuousSurvivalData.from_frame):
        with pytest.raises(DataError, match=r"finite numbers, and \['x3'\] hold missing"):
            build(frame, **roles)


def _three_level_long(n: int = 600, seed: int = 1) -> pd.DataFrame:
    long = _long(n, seed)
    rng = np.random.default_rng(seed)
    long["seg"] = np.array(["p", "q", "r"], dtype=object)[rng.integers(0, 3, len(long))]
    return long


def _long_fit(estimator: Any, long: pd.DataFrame) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return estimator.fit(
            long,
            unit="id",
            time="t",
            treatment="A",
            baseline=["W", "G"],
            time_varying=["seg"],
            outcome="Y",
        )


@pytest.mark.parametrize("declare", [False, True])
def test_the_g_formula_refuses_a_multilevel_column_on_a_long_panel(declare: bool) -> None:
    long = _three_level_long()
    # Declaring the indicators binary would draw them independently: still refused.
    types = {"seg__q@2": "binary", "seg__r@2": "binary"} if declare else None
    data = LongitudinalData.from_long_panel(
        long,
        unit="id",
        time="t",
        treatment="A",
        baseline=["W", "G"],
        time_varying=["seg"],
        outcome="Y",
    )
    with pytest.raises(CapabilityError, match=r"'seg' has 3 levels.*'seg@2': 'categorical'"):
        ParametricGFormula(
            {"always": 1, "never": 0},
            reference="never",
            outcome_learner=LogisticRegression(max_iter=1000),
            treatment_learner=LogisticRegression(max_iter=1000),
            covariate_learner=LogisticRegression(max_iter=1000),
            covariate_types=types,
        ).fit(data)


def test_the_plasmode_law_refuses_a_multilevel_column_on_a_long_panel() -> None:
    from cleverly.validation._longitudinal_plasmode import LongitudinalPlasmodeLaw

    data = LongitudinalData.from_long_panel(
        _three_level_long(),
        unit="id",
        time="t",
        treatment="A",
        baseline=["W", "G"],
        time_varying=["seg"],
        outcome="Y",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = LTMLE(
            {"always": 1, "never": 0},
            reference="never",
            n_folds=1,
            outcome_learner=LogisticRegression(max_iter=1000),
            pseudo_learner=LinearRegression(),
            treatment_learner=LogisticRegression(max_iter=1000),
        ).fit(data)
    with pytest.raises(CapabilityError, match="'seg' has 3 levels"):
        LongitudinalPlasmodeLaw.fit(result)


def test_the_long_panel_checks_name_the_source_column() -> None:
    long = _long()
    long.loc[(long["id"] == 3) & (long["t"] == 2), "G"] = (
        "z" if long.loc[3 * 2, "G"] != "z" else "y"
    )
    with pytest.raises(DataError, match=r"column 'G' \(indicator 'G__[yz]'\)") as caught:
        LongitudinalData.from_long_panel(
            long,
            unit="id",
            time="t",
            treatment="A",
            baseline=["W", "G"],
            time_varying=["seg"],
            outcome="Y",
        )
    assert "column column" not in str(caught.value)


def test_the_time_to_event_container_keeps_its_encodings() -> None:
    from cleverly import TimeToEvent

    rng = np.random.default_rng(2)
    n = 400
    frame = pd.DataFrame(
        {
            "T": rng.integers(1, 4, n).astype(float),
            "D": rng.integers(0, 2, n),
            "A": rng.integers(0, 2, n),
            "W": rng.normal(size=n),
            "G": np.array(["x", "y", "z"], dtype=object)[rng.integers(0, 3, n)],
        }
    )
    design = TimeToEvent(time="T", event="D", treatment="A", baseline=("W", "G"))
    data = design.prepare(frame)
    assert data.baseline_names == ("W", "G__y", "G__z")
    assert data.source_names(data.baseline_names) == ("W", "G")
    # The prepared container passes the design check, which compares source names.
    assert CausalStudy(data, design=design).data is data


def test_a_prepared_container_passes_the_design_check(law: Any) -> None:
    frame, _, segment = law
    text = frame.assign(
        seg=pd.Series(segment, index=frame.index).where(frame["C1"] == 1), site="north"
    )
    design = LongitudinalTreatment(
        outcome="Y",
        treatment=("A1", "A2"),
        baseline=("W1", "W2", "site"),  # one level: screened as a constant
        time_varying=((), ("L2", "seg")),
        censoring=("C1", "C2"),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        data = design.prepare(text)
        study = CausalStudy(data, design=design)
    assert data.time_varying_names[1] == ("L2", "seg__b", "seg__c")
    # The design tables list the columns the user named; the reader's own warning about the
    # screened indicator is quoted as it was raised.
    tables = str(study.summary()).split("Warnings:")[0]
    assert "measured before A2   L2, seg\n" in tables
    assert "seg__" not in tables and "site" not in tables


def test_an_integer_category_with_nulls_keeps_integer_levels(law: Any) -> None:
    frame, region, _ = law
    codes = pd.Series(pd.Categorical(region), index=frame.index).where(frame["C1"] == 1)
    data = LongitudinalData.from_frame(
        frame.assign(R=codes), baseline=["W1"], time_varying=[[], ["L2", "R"]], **SPEC
    )
    encoding = data.encodings[0]
    assert encoding.levels == (10, 20, 30, 40, 50)
    assert encoding.generated == ("R__20", "R__30", "R__40", "R__50")


def test_an_all_null_category_column_is_refused_as_missing(law: Any) -> None:
    frame, _, _ = law
    empty = pd.Series(pd.Categorical([None] * len(frame), categories=["a", "b"]), index=frame.index)
    with pytest.raises(DataError, match="'gone'"):
        LongitudinalData.from_frame(frame.assign(gone=empty), baseline=["W1", "gone"], **SPEC)


def test_pyarrow_and_polars_with_nulls_equal_pandas(law: Any) -> None:
    pa = pytest.importorskip("pyarrow")
    polars = pytest.importorskip("polars")
    frame, _, segment = law
    text = frame.assign(seg=pd.Series(segment, index=frame.index).where(frame["C1"] == 1))
    expected = LongitudinalData.from_frame(
        text, baseline=["W1", "W2"], time_varying=[[], ["L2", "seg"]], **SPEC
    )
    for other in (pa.Table.from_pandas(text, preserve_index=False), polars.from_pandas(text)):
        built = LongitudinalData.from_frame(
            other, baseline=["W1", "W2"], time_varying=[[], ["L2", "seg"]], **SPEC
        )
        assert built.time_varying_names == expected.time_varying_names
        np.testing.assert_array_equal(built.time_varying[1], expected.time_varying[1])
