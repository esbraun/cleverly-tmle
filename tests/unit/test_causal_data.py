"""The ``CausalData`` container: validation, encoding, and backend round-trips."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import polars as pl
import pytest

from cleverly.data import CausalData
from cleverly.data.validate import encode_binary, encode_treatment
from cleverly.exceptions import DataError, DataWarning, WeightingWarning


def _frame(n: int = 200, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "W1": rng.normal(size=n),
            "W2": rng.integers(0, 5, n).astype(float),
            "A": rng.binomial(1, 0.5, n).astype(float),
            "Y": rng.normal(size=n),
        }
    )


class TestConstruction:
    def test_unclaimed_columns_become_covariates(self) -> None:
        data = CausalData.from_frame(_frame(), outcome="Y", treatment="A")
        assert data.covariate_names == ("W1", "W2")

    def test_explicit_covariates_are_respected(self) -> None:
        data = CausalData.from_frame(_frame(), outcome="Y", treatment="A", covariates=["W1"])
        assert data.covariate_names == ("W1",)

    def test_from_arrays_names_covariates(self) -> None:
        frame = _frame()
        data = CausalData.from_arrays(
            frame["Y"].to_numpy(), frame["A"].to_numpy(), frame[["W1", "W2"]].to_numpy()
        )
        assert data.covariate_names == ("W1", "W2")
        assert data.n == len(frame)

    def test_rejects_a_role_used_as_a_covariate(self) -> None:
        with pytest.raises(DataError, match="both as a role and a covariate"):
            CausalData.from_frame(_frame(), outcome="Y", treatment="A", covariates=["W1", "A"])

    def test_rejects_missing_columns(self) -> None:
        with pytest.raises(DataError, match="columns not found"):
            CausalData.from_frame(_frame(), outcome="Y", treatment="nope")

    def test_rejects_numpy_input(self) -> None:
        with pytest.raises(DataError, match="from_arrays"):
            CausalData.from_frame(np.zeros((20, 3)), outcome="Y", treatment="A")

    def test_rejects_too_few_observations(self) -> None:
        with pytest.raises(DataError, match="at least 10 observations"):
            CausalData.from_frame(_frame(n=5), outcome="Y", treatment="A")


class TestTreatmentEncoding:
    def test_two_level_strings_are_encoded_with_a_recorded_order(self) -> None:
        frame = _frame()
        frame["A"] = np.where(frame["A"] == 1.0, "treated", "control")
        data = CausalData.from_frame(frame, outcome="Y", treatment="A")
        # Sorted levels: "control" -> 0, "treated" -> 1. Recorded, not guessed.
        assert data.treatment_levels == ("control", "treated")
        assert set(np.unique(data.treatment)) == {0.0, 1.0}

    def test_two_level_numeric_maps_the_larger_value_to_one(self) -> None:
        frame = _frame()
        frame["A"] = np.where(frame["A"] == 1.0, 5.0, 2.0)
        data = CausalData.from_frame(frame, outcome="Y", treatment="A")
        assert data.treatment_levels == (2.0, 5.0)

    def test_a_multi_valued_treatment_records_every_level(self) -> None:
        frame = _frame()
        frame["A"] = np.repeat([0.0, 1.0, 2.0, 3.0], len(frame) // 4)
        data = CausalData.from_frame(frame, outcome="Y", treatment="A")
        assert data.treatment_levels == (0.0, 1.0, 2.0, 3.0)
        assert data.n_arms == 4
        assert data.arm_codes == (0.0, 1.0, 2.0, 3.0)
        assert not data.is_binary_treatment

    def test_multi_valued_labels_survive_encoding(self) -> None:
        frame = _frame()
        frame["A"] = np.resize(["low", "med", "high"], len(frame))
        data = CausalData.from_frame(frame, outcome="Y", treatment="A")
        # Levels sort in their natural order, which for strings is alphabetical -- the
        # codes are an implementation detail and the labels are what gets reported.
        assert data.treatment_levels == ("high", "low", "med")
        assert [data.arm_label(c) for c in data.arm_codes] == ["high", "low", "med"]

    def test_rejects_a_single_armed_treatment(self) -> None:
        frame = _frame()
        frame["A"] = 1.0
        with pytest.raises(DataError, match="takes only one value"):
            CausalData.from_frame(frame, outcome="Y", treatment="A")

    def test_rejects_more_arms_than_the_limit(self) -> None:
        frame = _frame(n=200)
        frame["A"] = np.repeat(np.arange(25.0), len(frame) // 25)
        with pytest.raises(DataError, match="above the limit of 20"):
            CausalData.from_frame(frame, outcome="Y", treatment="A")

    def test_encode_treatment_reproduces_encode_binary_exactly(self) -> None:
        """The two-arm path must be byte-identical, not merely equivalent.

        Every regression fixture in the suite depends on a binary fit producing the
        numbers it always did, and the encoder is the first place that could drift.
        """
        for values in (
            np.array([0.0, 1.0] * 10),
            np.array([0, 1] * 10),
            np.array([2.0, 5.0] * 10),
            np.array([-1.0, 1.0] * 10),
            np.array(["ctl", "trt"] * 10),
        ):
            binary_codes, binary_levels = encode_binary(values, "A")
            multi_codes, multi_levels = encode_treatment(values, "A")
            assert binary_codes.tobytes() == multi_codes.tobytes()
            assert tuple(binary_levels) == tuple(multi_levels)

    def test_a_thin_arm_is_refused_when_a_minimum_is_asked_for(self) -> None:
        values = np.array([0.0] * 20 + [1.0] * 20 + [2.0])
        with pytest.raises(DataError, match="too few observations"):
            encode_treatment(values, "A", min_per_arm=5)


class TestCovariateHandling:
    def test_categorical_columns_are_one_hot_with_a_dropped_level(self) -> None:
        frame = _frame()
        frame["G"] = np.resize(["a", "b", "c"], len(frame))
        data = CausalData.from_frame(frame, outcome="Y", treatment="A")
        assert data.covariate_names == ("W1", "W2", "G__b", "G__c")
        encoding = data.encodings[0]
        # Dropping one level keeps a linear design matrix full rank.
        assert encoding.dropped_level == "a"
        assert encoding.generated == ("G__b", "G__c")

    def test_boolean_columns_pass_through_as_indicators(self) -> None:
        frame = _frame()
        frame["flag"] = frame["W1"] > 0
        data = CausalData.from_frame(frame, outcome="Y", treatment="A")
        assert "flag" in data.covariate_names

    def test_a_boolean_column_records_a_one_column_categorical_encoding(self) -> None:
        # The single indicator is still a drop-first block over two levels, and callers
        # that replay an encoding read the levels off this record rather than the column.
        frame = _frame()
        frame["flag"] = frame["W1"] > 0
        data = CausalData.from_frame(frame, outcome="Y", treatment="A")
        encoding = next(item for item in data.encodings if item.column == "flag")
        assert encoding.levels == (False, True)
        assert encoding.dropped_level is False
        assert encoding.generated == ("flag",)
        column = data.covariates[:, data.covariate_names.index("flag")]
        assert set(np.unique(column)) == {0.0, 1.0}
        assert np.array_equal(column == 1.0, frame["flag"].to_numpy())

    def test_constant_covariates_are_dropped_with_a_warning(self) -> None:
        frame = _frame()
        frame["const"] = 3.0
        with pytest.warns(DataWarning, match="constant or duplicated"):
            data = CausalData.from_frame(frame, outcome="Y", treatment="A")
        assert "const" not in data.covariate_names
        assert data.dropped_covariates == ("const",)

    @pytest.mark.parametrize("constant", ["a", True], ids=["string", "boolean"])
    def test_a_constant_categorical_is_dropped_as_a_constant_number_is(
        self, constant: object
    ) -> None:
        frame = _frame()
        frame["const"] = constant
        with pytest.warns(DataWarning, match="constant or duplicated"):
            data = CausalData.from_frame(frame, outcome="Y", treatment="A")
        assert data.dropped_covariates == ("const",)
        assert not any(name.startswith("const") for name in data.covariate_names)

    def test_duplicated_covariates_are_dropped(self) -> None:
        frame = _frame()
        frame["copy"] = frame["W1"]
        with pytest.warns(UserWarning, match="constant or duplicated"):
            data = CausalData.from_frame(frame, outcome="Y", treatment="A")
        assert "copy" not in data.covariate_names

    def test_missing_covariates_are_an_error_not_an_imputation(self) -> None:
        frame = _frame()
        frame.loc[frame.index[:5], "W1"] = np.nan
        with pytest.raises(DataError, match="missing or non-finite"):
            CausalData.from_frame(frame, outcome="Y", treatment="A")

    def test_high_cardinality_categoricals_are_refused(self) -> None:
        frame = _frame(n=200)
        frame["id_like"] = [f"v{i}" for i in range(len(frame))]
        with pytest.raises(DataError, match="200 levels") as caught:
            CausalData.from_frame(frame, outcome="Y", treatment="A")
        # Target encoding reads the outcome; the advice must not suggest it.
        assert "target" not in str(caught.value)

    @pytest.mark.parametrize(
        "values",
        [lambda n: np.arange(n).astype(object), lambda n: np.arange(n).astype(str)],
        ids=["numbers-as-object", "numbers-as-strings"],
    )
    def test_a_number_stored_as_text_is_told_to_become_numeric(self, values) -> None:
        frame = _frame(n=200)
        frame["W9"] = values(len(frame))
        with pytest.raises(DataError, match="convert it to a numeric dtype"):
            CausalData.from_frame(frame, outcome="Y", treatment="A")

    def test_a_column_mixing_numbers_and_strings_is_refused_by_name(self) -> None:
        frame = _frame(n=200)
        frame["W9"] = pd.Series([1, "x"] * 100, dtype=object)
        with pytest.raises(DataError, match="'W9' holds values of more than one type"):
            CausalData.from_frame(frame, outcome="Y", treatment="A")

    @pytest.mark.parametrize("backend", ["pandas", "polars", "pandas-category"])
    def test_the_categorical_encoding_matches_the_level_by_level_one(self, backend) -> None:
        """Codes from ``searchsorted`` give the indicators ``values == level`` gives."""
        rng = np.random.default_rng(3)
        frame = _frame(n=300)
        frame["C"] = rng.choice(["b", "a", "d", "c"], size=len(frame))
        expected_levels = ("a", "b", "c", "d")
        native: object = frame
        if backend == "polars":
            native = pl.from_pandas(frame)
        elif backend == "pandas-category":
            native = frame.assign(C=frame["C"].astype("category"))
        data = CausalData.from_frame(native, outcome="Y", treatment="A")
        encoding = next(item for item in data.encodings if item.column == "C")
        assert encoding.levels == expected_levels
        assert encoding.dropped_level == "a"
        for level in expected_levels[1:]:
            column = data.covariates[:, data.covariate_names.index(f"C__{level}")]
            assert np.array_equal(column, (frame["C"] == level).to_numpy(dtype=float))

    def test_a_generated_name_that_meets_a_user_column_is_refused(self) -> None:
        frame = _frame(n=200)
        frame["C"] = np.where(np.arange(len(frame)) % 2 == 0, "a", "b")
        frame["C__b"] = np.linspace(0.0, 1.0, len(frame))
        with pytest.raises(DataError, match=r"\['C__b'\] occur twice"):
            CausalData.from_frame(frame, outcome="Y", treatment="A")

    def test_integer_column_labels_are_refused_with_the_rename(self) -> None:
        frame = _frame(n=200).rename(columns={"W1": 0})
        with pytest.raises(DataError, match="astype\\(str\\)"):
            CausalData.from_frame(frame, outcome="Y", treatment="A")
        with pytest.raises(DataError, match="not strings"):
            CausalData.from_frame(frame, outcome="Y", treatment="A", covariates=[0, "W2"])

    def test_a_bare_string_names_one_column_in_every_list_role(self) -> None:
        frame = _frame(n=200)
        data = CausalData.from_frame(
            frame, outcome="Y", treatment="A", covariates="W1", strata="W1"
        )
        assert data.covariate_names == ("W1",)
        assert data.strata_names == ("W1",)
        restricted = CausalData.from_frame(
            frame, outcome="Y", treatment="A", covariates=["W1", "W2"], treatment_covariates="W1"
        )
        assert restricted.treatment_covariate_names == ("W1",)

    def test_requires_at_least_one_covariate(self) -> None:
        frame = _frame()[["A", "Y"]]
        with pytest.raises(DataError, match="no covariate columns"):
            CausalData.from_frame(frame, outcome="Y", treatment="A")


class TestOutcomeAndFamily:
    def test_binary_outcome_is_detected(self) -> None:
        frame = _frame()
        frame["Y"] = (frame["Y"] > 0).astype(float)
        assert CausalData.from_frame(frame, outcome="Y", treatment="A").family == "binomial"

    def test_continuous_outcome_is_detected(self) -> None:
        assert CausalData.from_frame(_frame(), outcome="Y", treatment="A").family == "gaussian"

    def test_declared_binomial_family_is_checked(self) -> None:
        with pytest.raises(DataError, match="requires a 0/1 outcome"):
            CausalData.from_frame(_frame(), outcome="Y", treatment="A", family="binomial")

    def test_missing_outcomes_without_delta_are_refused_with_guidance(self) -> None:
        frame = _frame()
        frame.loc[frame.index[:5], "Y"] = np.nan
        with pytest.raises(DataError, match=r"delta=<column> on fit\(\) or CausalData"):
            CausalData.from_frame(frame, outcome="Y", treatment="A")

    def test_delta_permits_missing_outcomes(self) -> None:
        frame = _frame()
        observed = np.ones(len(frame))
        observed[:20] = 0.0
        frame["Y"] = np.where(observed == 1.0, frame["Y"], np.nan)
        frame["D"] = observed
        data = CausalData.from_frame(frame, outcome="Y", treatment="A", delta="D")
        assert data.has_missing_outcome
        assert int(data.observed.sum()) == len(frame) - 20
        # Unobserved outcomes are neutralised so they cannot propagate NaN.
        assert np.all(np.isfinite(data.outcome))

    def test_delta_must_agree_with_the_outcome(self) -> None:
        frame = _frame()
        frame.loc[frame.index[:5], "Y"] = np.nan
        frame["D"] = 1.0
        with pytest.raises(DataError, match="flagged as observed"):
            CausalData.from_frame(frame, outcome="Y", treatment="A", delta="D")


class TestWeightsAndClusters:
    def test_weights_are_normalised_to_mean_one(self) -> None:
        frame = _frame()
        frame["w"] = np.linspace(0.5, 2.0, len(frame))
        data = CausalData.from_frame(frame, outcome="Y", treatment="A", weights="w")
        assert float(data.weights.mean()) == pytest.approx(1.0)
        assert data.is_weighted

    def test_negative_weights_are_refused(self) -> None:
        frame = _frame()
        frame["w"] = -1.0
        with pytest.raises(DataError, match="negative values"):
            CausalData.from_frame(frame, outcome="Y", treatment="A", weights="w")

    def test_the_weight_spec_records_how_to_read_the_column(self) -> None:
        frame = _frame()
        frame["w"] = np.linspace(0.5, 2.0, len(frame))
        data = CausalData.from_frame(
            frame, outcome="Y", treatment="A", weights="w", weights_estimated=True
        )
        assert data.weight_spec.kind == "probability"
        assert data.weight_spec.estimated
        assert data.weight_spec.name == "w"
        # The supplied weights are recoverable from the normalised ones and the scale.
        assert data.weight_spec.scale == pytest.approx(float(frame["w"].mean()))
        np.testing.assert_allclose(data.weights * data.weight_spec.scale, frame["w"])

    def test_unweighted_data_still_has_a_spec(self) -> None:
        data = CausalData.from_frame(_frame(), outcome="Y", treatment="A")
        assert data.weight_spec.name is None
        assert data.effective_n == pytest.approx(data.n)
        assert not data.weight_report().is_weighted

    @pytest.mark.parametrize("alias", ["frequency", "count", "fweight"])
    def test_frequency_weights_are_refused_by_any_name(self, alias: str) -> None:
        frame = _frame()
        frame["w"] = 2.0
        with pytest.raises(DataError, match="not supported"):
            CausalData.from_frame(
                frame, outcome="Y", treatment="A", weights="w", weights_type=alias
            )

    @pytest.mark.parametrize("alias", ["probability", "sampling", "survey", "design", "pweight"])
    def test_probability_synonyms_are_accepted(self, alias: str) -> None:
        frame = _frame()
        frame["w"] = np.linspace(0.5, 2.0, len(frame))
        data = CausalData.from_frame(
            frame, outcome="Y", treatment="A", weights="w", weights_type=alias
        )
        assert data.weight_spec.kind == "probability"

    def test_an_unknown_weights_type_is_refused(self) -> None:
        with pytest.raises(DataError, match="unknown weights_type"):
            CausalData.from_frame(_frame(), outcome="Y", treatment="A", weights_type="aweight")

    def test_count_looking_weights_warn_but_are_accepted(self) -> None:
        frame = _frame()
        frame["w"] = np.repeat([1.0, 2.0, 3.0, 4.0], len(frame) // 4)
        with pytest.warns(WeightingWarning, match="counts"):
            data = CausalData.from_frame(frame, outcome="Y", treatment="A", weights="w")
        assert data.is_weighted

    def test_non_integer_weights_do_not_warn(self) -> None:
        frame = _frame()
        frame["w"] = np.linspace(0.5, 3.0, len(frame))
        with warnings.catch_warnings():
            warnings.simplefilter("error", WeightingWarning)
            CausalData.from_frame(frame, outcome="Y", treatment="A", weights="w")

    def test_clusters_are_recoded_contiguously(self) -> None:
        frame = _frame(n=100)
        frame["cl"] = np.repeat([10, 20, 30, 40], 25)
        data = CausalData.from_frame(frame, outcome="Y", treatment="A", id="cl")
        assert data.n_clusters == 4
        assert set(np.unique(data.cluster)) == {0, 1, 2, 3}

    def test_a_single_cluster_is_refused(self) -> None:
        frame = _frame()
        frame["cl"] = 1
        with pytest.raises(DataError, match="single cluster"):
            CausalData.from_frame(frame, outcome="Y", treatment="A", id="cl")

    @pytest.mark.parametrize(
        "spell",
        [
            lambda col: col.astype(float).where(col.index != 3, np.nan),
            lambda col: col.astype("Int64").where(col.index != 3, pd.NA),
            lambda col: pl.Series(col.to_numpy()).scatter(3, None),
        ],
        ids=["float NaN", "Int64 NA", "polars null"],
    )
    def test_a_missing_numeric_cluster_id_is_refused(self, spell: object) -> None:
        # np.unique folds every NaN into one level, so without the check the rows whose
        # cluster is unknown became one more cluster (X147-F3): 4 clusters read as 5.
        frame = _frame(n=100)
        frame["cl"] = np.repeat([10, 20, 30, 40], 25)
        ids = spell(frame["cl"])  # type: ignore[operator]
        if isinstance(ids, pl.Series):
            source: object = pl.from_pandas(frame.drop(columns="cl")).with_columns(ids.alias("cl"))
        else:
            frame["cl"] = ids
            source = frame
        with pytest.raises(
            DataError, match="cluster column 'cl' has 1 missing or non-finite value"
        ):
            CausalData.from_frame(source, outcome="Y", treatment="A", id="cl")

    def test_a_missing_cluster_id_in_arrays_is_refused(self) -> None:
        rng = np.random.default_rng(0)
        ids = np.repeat([0.0, 1.0, 2.0, 3.0], 25)
        ids[:2] = np.nan
        with pytest.raises(DataError, match="has 2 missing or non-finite value"):
            CausalData.from_arrays(
                rng.normal(size=100), rng.integers(0, 2, 100), rng.normal(size=(100, 2)), id=ids
            )

    def test_a_missing_datetime_cluster_id_in_arrays_is_refused(self) -> None:
        rng = np.random.default_rng(0)
        ids = np.repeat(
            np.array(
                ["2020-01-01", "2020-02-01", "2020-03-01", "2020-04-01"], dtype="datetime64[D]"
            ),
            25,
        )
        ids[0] = np.datetime64("NaT")
        with pytest.raises(DataError, match="has 1 missing or non-finite value"):
            CausalData.from_arrays(
                rng.normal(size=100), rng.integers(0, 2, 100), rng.normal(size=(100, 2)), id=ids
            )

    def test_a_missing_cluster_id_is_refused_over_time(self) -> None:
        from cleverly import CausalStudy, LongitudinalTreatment
        from cleverly.datasets import make_longitudinal

        frame, _ = make_longitudinal(n=200, seed=11)
        frame["cl"] = (np.arange(200) % 20).astype(float)
        frame.loc[:2, "cl"] = np.nan
        design = LongitudinalTreatment(
            outcome="Y",
            treatment=("A1", "A2"),
            baseline=("W1", "W2"),
            time_varying=((), ("L2",)),
            censoring=("C1", "C2"),
            cluster="cl",
        )
        with pytest.raises(DataError, match="cluster column 'cl' has 3 missing or non-finite"):
            CausalStudy(frame, design=design)

    def test_n_clusters_defaults_to_n(self) -> None:
        data = CausalData.from_frame(_frame(), outcome="Y", treatment="A")
        assert data.n_clusters == data.n


class TestTextInNumericRoles:
    """A role read as a number refuses text and categories before the cast (X151-F7).

    Each case's values all parse as numbers, so without the check the fit reads them as
    numbers silently: that is the mutation the parsable cases catch.
    """

    @pytest.mark.parametrize("backend", ["pandas", "polars"])
    @pytest.mark.parametrize("role", ["weights", "outcome", "delta"])
    def test_a_parsable_text_column_is_refused_by_name(self, role: str, backend: str) -> None:
        frame = _frame().assign(w="1", d="1")
        column = {"weights": "w", "outcome": "Y", "delta": "d"}[role]
        if role == "outcome":
            frame["Y"] = (frame["Y"] > 0).astype(int).astype(str)
        native: object = pl.from_pandas(frame) if backend == "polars" else frame
        options = {"weights": {"weights": "w"}, "outcome": {}, "delta": {"delta": "d"}}[role]
        with pytest.raises(DataError, match=rf"column '{column}' is read as numbers"):
            CausalData.from_frame(
                native, outcome="Y", treatment="A", covariates=["W1", "W2"], **options
            )

    def test_a_thousands_separator_is_named_not_a_backend_error(self) -> None:
        frame = _frame().assign(w=lambda f: np.where(f["W1"] > 0, "1,200", "800"))
        with pytest.raises(DataError, match=r"column 'w'.*thousands separators"):
            CausalData.from_frame(frame, outcome="Y", treatment="A", weights="w")

    def test_a_category_weight_is_refused(self) -> None:
        frame = _frame().assign(w=pd.Categorical(["1", "2"] * 100))
        with pytest.raises(DataError, match="stored as Categorical"):
            CausalData.from_frame(frame, outcome="Y", treatment="A", weights="w")

    def test_an_object_column_of_numbers_is_still_read(self) -> None:
        """The check reads the values of an ``object`` column, not its dtype alone."""
        frame = _frame().assign(w=pd.Series([0.5, 1.5] * 100, dtype=object))
        data = CausalData.from_frame(frame, outcome="Y", treatment="A", weights="w")
        assert data.is_weighted


class TestReshaping:
    def test_subset_renormalises_weights_and_recodes_clusters(self) -> None:
        frame = _frame(n=100)
        frame["cl"] = np.repeat(np.arange(10), 10)
        frame["w"] = np.linspace(0.5, 1.5, 100)
        data = CausalData.from_frame(frame, outcome="Y", treatment="A", id="cl", weights="w")
        subset = data.subset(np.arange(40))
        assert subset.n == 40
        assert float(subset.weights.mean()) == pytest.approx(1.0)
        assert subset.n_clusters == 4
        # Renormalising rescales; the spec keeps enough to recover the supplied weights.
        np.testing.assert_allclose(
            subset.weights * subset.weight_spec.scale, frame["w"].to_numpy()[:40]
        )

    def test_subset_accepts_a_boolean_mask(self) -> None:
        data = CausalData.from_frame(_frame(), outcome="Y", treatment="A")
        mask = np.zeros(data.n, dtype=bool)
        mask[:50] = True
        assert data.subset(mask).n == 50

    def test_with_treatment_replaces_the_arm(self) -> None:
        data = CausalData.from_frame(_frame(), outcome="Y", treatment="A")
        rng = np.random.default_rng(0)
        permuted = rng.permutation(data.treatment)
        replaced = data.with_treatment(permuted)
        assert np.array_equal(replaced.treatment, permuted)
        assert np.array_equal(replaced.outcome, data.outcome)

    def test_with_extra_covariate_appends_a_column(self) -> None:
        data = CausalData.from_frame(_frame(), outcome="Y", treatment="A")
        extended = data.with_extra_covariate(np.arange(data.n, dtype=float), "noise")
        assert extended.covariate_names[-1] == "noise"
        assert extended.n_covariates == data.n_covariates + 1

    def test_with_extra_covariate_rejects_a_duplicate_name(self) -> None:
        data = CausalData.from_frame(_frame(), outcome="Y", treatment="A")
        with pytest.raises(DataError, match="already exists"):
            data.with_extra_covariate(np.zeros(data.n), "W1")

    def test_without_covariates_drops_by_name(self) -> None:
        data = CausalData.from_frame(_frame(), outcome="Y", treatment="A")
        assert data.without_covariates(["W1"]).covariate_names == ("W2",)

    def test_without_covariates_refuses_to_empty_the_set(self) -> None:
        data = CausalData.from_frame(_frame(), outcome="Y", treatment="A")
        with pytest.raises(DataError, match="cannot drop every covariate"):
            data.without_covariates(["W1", "W2"])


def _encoded_data() -> CausalData:
    """Study data whose design carries a boolean and a three-level categorical block."""
    frame = _frame(n=60)
    frame["flag"] = frame["W1"] > 0
    frame["G"] = np.resize(["a", "b", "c"], len(frame))
    return CausalData.from_frame(frame, outcome="Y", treatment="A")


def _design_frame(data: CausalData) -> pd.DataFrame:
    return pd.DataFrame(data.covariates, columns=list(data.covariate_names))


class TestCompleteCovariateReplacement:
    def test_a_dataframe_is_realigned_by_column_name(self) -> None:
        data = _encoded_data()
        assert data.covariate_names == ("W1", "W2", "flag", "G__b", "G__c")
        shuffled = _design_frame(data)[["G__c", "flag", "W2", "G__b", "W1"]]
        replaced = data.with_covariates(shuffled)
        assert np.array_equal(replaced.covariates, data.covariates)
        assert replaced.covariate_names == data.covariate_names
        assert replaced.encodings == data.encodings

    def test_a_polars_dataframe_is_realigned_the_same_way(self) -> None:
        data = _encoded_data()
        frame = _design_frame(data)
        shuffled = pl.DataFrame(
            {name: frame[name].to_numpy() for name in ["G__c", "flag", "W2", "G__b", "W1"]}
        )
        assert np.array_equal(data.with_covariates(shuffled).covariates, data.covariates)

    @pytest.mark.parametrize(
        ("drop", "add", "match"),
        [
            (["flag"], None, r"Missing \['flag'\]; unexpected \[\]"),
            (None, "extra", r"Missing \[\]; unexpected \['extra'\]"),
            (["G__c"], "G__d", r"Missing \['G__c'\]; unexpected \['G__d'\]"),
        ],
    )
    def test_a_dataframe_that_names_another_design_is_refused(
        self, drop: list[str] | None, add: str | None, match: str
    ) -> None:
        # A frame is matched on names, so a set mismatch is refused rather than read
        # positionally: a positional read would move every estimate with no error.
        data = _encoded_data()
        frame = _design_frame(data)
        if drop is not None:
            frame = frame.drop(columns=drop)
        if add is not None:
            frame[add] = 0.0
        with pytest.raises(DataError, match=match):
            data.with_covariates(frame)

    def test_a_row_index_that_is_not_positional_is_refused(self) -> None:
        data = _encoded_data()
        frame = _design_frame(data)
        frame.index = np.arange(1, data.n + 1)
        with pytest.raises(DataError, match=r"row index that is not 0\.\.n-1"):
            data.with_covariates(frame)
        assert np.array_equal(
            data.with_covariates(frame.reset_index(drop=True)).covariates, data.covariates
        )

    def test_an_array_is_still_read_positionally(self) -> None:
        data = _encoded_data()
        values = data.covariates.copy()
        values[:, 0] = values[:, 0] + 1.0
        replaced = data.with_covariates(values)
        assert np.array_equal(replaced.covariates[:, 0], data.covariates[:, 0] + 1.0)
        assert np.array_equal(replaced.covariates[:, 1:], data.covariates[:, 1:])

    @pytest.mark.parametrize("variable", ["flag", "G"])
    def test_a_block_that_is_not_zero_or_one_is_refused_by_its_logical_name(
        self, variable: str
    ) -> None:
        data = _encoded_data()
        encoding = next(item for item in data.encodings if item.column == variable)
        values = data.covariates.copy()
        values[0, data.covariate_names.index(encoding.generated[0])] = 0.5
        with pytest.raises(
            DataError, match=rf"does not encode covariate '{variable}' as indicators"
        ):
            data.with_covariates(values)

    def test_two_active_indicators_in_one_block_are_refused(self) -> None:
        data = _encoded_data()
        values = data.covariates.copy()
        values[:3, data.covariate_names.index("G__b")] = 1.0
        values[:3, data.covariate_names.index("G__c")] = 1.0
        with pytest.raises(
            DataError,
            match=r"sets more than one indicator of covariate 'G' on 3 of 60 rows",
        ):
            data.with_covariates(values)

    def test_the_replacement_is_copied_rather_than_held(self) -> None:
        data = _encoded_data()
        values = data.covariates.copy()
        replaced = data.with_covariates(values)
        assert replaced.covariates is not values
        values[0, 0] = 999.0
        assert replaced.covariates[0, 0] == data.covariates[0, 0]

    def test_a_design_that_repeats_a_name_refuses_the_dataframe_form(self) -> None:
        # ``from_arrays`` takes the names it is given, so a design can repeat one. A name
        # then identifies no single column, and only the array form stays well defined.
        n = 60
        covariates = np.column_stack([np.arange(n, dtype=float), np.arange(n, dtype=float) * 2.0])
        data = CausalData.from_arrays(
            np.linspace(-1.0, 1.0, n),
            np.tile([0, 1], n // 2),
            covariates,
            covariate_names=("W1", "W1"),
        )
        assert data.covariate_names == ("W1", "W1")
        frame = pd.DataFrame(data.covariates, columns=["W1", "W2"])
        with pytest.raises(DataError, match="this design repeats a covariate name"):
            data.with_covariates(frame)
        assert np.array_equal(data.with_covariates(data.covariates).covariates, data.covariates)


class TestDesignMatrices:
    def test_treatment_design_puts_treatment_first(self) -> None:
        data = CausalData.from_frame(_frame(), outcome="Y", treatment="A")
        design = data.treatment_design()
        assert design.shape == (data.n, data.n_covariates + 1)
        assert np.array_equal(design[:, 0], data.treatment)

    def test_counterfactual_design_pins_the_treatment(self) -> None:
        data = CausalData.from_frame(_frame(), outcome="Y", treatment="A")
        assert np.all(data.counterfactual_design(1.0)[:, 0] == 1.0)
        assert np.all(data.counterfactual_design(0.0)[:, 0] == 0.0)

    def test_intermediate_is_appended_when_requested(self) -> None:
        frame = _frame()
        frame["Z"] = (frame["W1"] > 0).astype(float)
        data = CausalData.from_frame(
            frame, outcome="Y", treatment="A", intermediate="Z", covariates=["W1", "W2"]
        )
        design = data.treatment_design(include_intermediate=True)
        assert design.shape[1] == 4
        assert np.array_equal(design[:, -1], data.intermediate)

    def test_intermediate_design_requires_an_intermediate(self) -> None:
        data = CausalData.from_frame(_frame(), outcome="Y", treatment="A")
        with pytest.raises(DataError, match="no intermediate"):
            data.treatment_design(include_intermediate=True)

    def test_a_binary_design_is_byte_identical_to_the_single_column_form(self) -> None:
        """The K-1 indicator block must not perturb the two-arm design at all.

        With two arms the block is one column holding the 0/1 code, so this is the
        assertion that lets every binary regression fixture stand unchanged.
        """
        data = CausalData.from_frame(_frame(), outcome="Y", treatment="A")
        legacy = np.hstack([data.treatment.reshape(-1, 1), data.covariates])
        assert data.treatment_design().tobytes() == legacy.tobytes()
        for arm in (0.0, 1.0):
            legacy_arm = np.hstack([np.full((data.n, 1), arm), data.covariates])
            assert data.counterfactual_design(arm).tobytes() == legacy_arm.tobytes()

    def test_a_three_arm_design_uses_drop_first_indicators(self) -> None:
        frame = _frame(n=300)
        frame["A"] = np.resize([0.0, 1.0, 2.0], len(frame))
        data = CausalData.from_frame(frame, outcome="Y", treatment="A")
        design = data.treatment_design()
        assert design.shape == (data.n, data.n_covariates + 2)
        # The dropped first arm is the all-zero row of the indicator block, and each
        # counterfactual design pins exactly one pattern.
        assert np.array_equal(data.counterfactual_design(0.0)[:, :2], np.zeros((data.n, 2)))
        assert np.array_equal(data.counterfactual_design(1.0)[:, 0], np.ones(data.n))
        assert np.array_equal(data.counterfactual_design(1.0)[:, 1], np.zeros(data.n))
        assert np.array_equal(data.counterfactual_design(2.0)[:, 1], np.ones(data.n))
        # An indicator design leaves the arms unconstrained: no two counterfactual
        # designs coincide, which a single numeric column could not guarantee.
        blocks = {data.counterfactual_design(a)[:, :2].tobytes() for a in data.arm_codes}
        assert len(blocks) == data.n_arms

    def test_counterfactual_design_rejects_an_arm_outside_the_support(self) -> None:
        data = CausalData.from_frame(_frame(), outcome="Y", treatment="A")
        with pytest.raises(DataError, match="is not an arm of A"):
            data.counterfactual_design(2.0)


class TestBackends:
    def test_polars_and_pandas_produce_identical_arrays(self) -> None:
        frame = _frame()
        from_pandas = CausalData.from_frame(frame, outcome="Y", treatment="A")
        from_polars = CausalData.from_frame(pl.from_pandas(frame), outcome="Y", treatment="A")
        assert np.array_equal(from_pandas.covariates, from_polars.covariates)
        assert np.array_equal(from_pandas.outcome, from_polars.outcome)
        assert from_pandas.covariate_names == from_polars.covariate_names

    def test_results_come_back_in_the_input_backend(self) -> None:
        frame = _frame()
        assert isinstance(
            CausalData.from_frame(frame, outcome="Y", treatment="A").to_frame(),
            pd.DataFrame,
        )
        assert isinstance(
            CausalData.from_frame(pl.from_pandas(frame), outcome="Y", treatment="A").to_frame(),
            pl.DataFrame,
        )

    def test_numpy_input_defaults_to_pandas_output(self) -> None:
        frame = _frame()
        data = CausalData.from_arrays(
            frame["Y"].to_numpy(), frame["A"].to_numpy(), frame[["W1"]].to_numpy()
        )
        assert data.backend is None
        assert isinstance(data.to_frame(), pd.DataFrame)

    def test_round_trip_preserves_every_role(self) -> None:
        frame = _frame(n=100)
        frame["cl"] = np.repeat(np.arange(10), 10)
        frame["w"] = 1.5
        data = CausalData.from_frame(
            frame, outcome="Y", treatment="A", id="cl", weights="w", covariates=["W1"]
        )
        out = data.to_frame()
        assert {"Y", "A", "W1", "w", "cl"} <= set(out.columns)


class TestArrowBackedDtypes:
    """``dtype_backend="pyarrow"``, on the dtypes where it is not merely float64.

    The all-float parity test above cannot see any of this: ingestion casts numeric
    columns inside narwhals, and everything interesting happens where a column is *not*
    numeric, or where a null makes ``to_numpy`` hand back ``object``.
    """

    @staticmethod
    def _arrow(frame: pd.DataFrame) -> pd.DataFrame:
        return frame.convert_dtypes(dtype_backend="pyarrow")

    def test_arrow_and_numpy_dtypes_produce_identical_arrays(self) -> None:
        frame = _frame()
        # Left as integers rather than cast to float, so `convert_dtypes` produces
        # `int64[pyarrow]` and the cast in `column_array` has something to do.
        frame["W2"] = frame["W2"].astype(int)
        numpy_backed = CausalData.from_frame(frame, outcome="Y", treatment="A")
        arrow = CausalData.from_frame(self._arrow(frame), outcome="Y", treatment="A")
        assert np.array_equal(numpy_backed.covariates, arrow.covariates)
        assert np.array_equal(numpy_backed.outcome, arrow.outcome)
        assert np.array_equal(numpy_backed.treatment, arrow.treatment)
        assert numpy_backed.covariate_names == arrow.covariate_names
        assert arrow.backend == "pandas"

    @pytest.mark.parametrize("dtype", ["bool", "boolean", "bool[pyarrow]"])
    def test_a_boolean_covariate_stays_one_column_under_every_spelling(self, dtype: str) -> None:
        """A characterisation, and deliberately not claimed as a guard.

        All three spellings already came out the same before ``_encode_covariates`` read
        ``nw.Boolean`` off the schema instead of the materialised numpy dtype -- checked by
        mutating the branch back and watching this pass.  Narwhals hands back a numpy
        ``bool`` array for each of them *when there are no nulls*, which is the only case
        that reaches here now that the null guard runs first.

        It is worth pinning anyway: what it says is that a boolean covariate is one column
        under its own name rather than an indicator named ``flag__True``, which is what the
        categorical path below would produce if the branch were dropped rather than
        respelled.
        """
        frame = _frame()
        frame["flag"] = pd.Series(np.resize([True, False], len(frame))).astype(dtype)
        data = CausalData.from_frame(frame, outcome="Y", treatment="A")
        baseline = CausalData.from_frame(
            frame.assign(flag=frame["flag"].astype(bool)), outcome="Y", treatment="A"
        )
        assert "flag" in data.covariate_names
        assert data.covariate_names == baseline.covariate_names
        assert np.array_equal(data.covariates, baseline.covariates)

    def test_a_null_boolean_covariate_is_refused_and_not_a_numpy_traceback(self) -> None:
        """It used to raise ``TypeError: boolean value of NA is ambiguous`` from numpy.

        Both spellings of the same data reach the same refusal, which is the point: the
        guard reads the column's logical type through narwhals rather than asking which
        library produced it.
        """
        frame = _frame()
        frame["flag"] = np.resize([True, False], len(frame)).astype(object)
        frame.loc[3, "flag"] = None
        for variant in (frame, self._arrow(frame)):
            with pytest.raises(DataError, match="contains missing values and is not numeric"):
                CausalData.from_frame(variant, outcome="Y", treatment="A")

    def test_a_null_numeric_covariate_still_gets_the_impute_message(self) -> None:
        """A cast turns the null into ``nan``, so the existing refusal is what fires."""
        frame = _frame()
        frame.loc[3, "W1"] = np.nan
        for variant in (frame, self._arrow(frame)):
            with pytest.raises(DataError, match="missing or non-finite"):
                CausalData.from_frame(variant, outcome="Y", treatment="A")

    def test_a_missing_outcome_with_delta_survives_the_cast(self) -> None:
        """The one role a null is *allowed* in, and the case arrow makes fragile.

        ``float64[pyarrow]`` with a null gives an ``object`` array from a bare
        ``to_numpy``; the cast is what makes it ``nan`` and so readable against ``delta``.
        """
        frame = _frame()
        frame["Delta"] = 1.0
        frame.loc[:9, "Y"] = np.nan
        frame.loc[:9, "Delta"] = 0.0
        numpy_backed = CausalData.from_frame(
            frame, outcome="Y", treatment="A", delta="Delta", covariates=["W1", "W2"]
        )
        arrow = CausalData.from_frame(
            self._arrow(frame), outcome="Y", treatment="A", delta="Delta", covariates=["W1", "W2"]
        )
        assert int(numpy_backed.observed.sum()) == len(frame) - 10
        assert np.array_equal(numpy_backed.observed, arrow.observed)
        assert np.array_equal(numpy_backed.outcome, arrow.outcome)

    def test_a_string_treatment_keeps_its_labels(self) -> None:
        frame = _frame()
        frame["A"] = np.where(frame["A"] > 0, "high", "low")
        numpy_backed = CausalData.from_frame(frame, outcome="Y", treatment="A")
        arrow = CausalData.from_frame(self._arrow(frame), outcome="Y", treatment="A")
        assert numpy_backed.treatment_levels == ("high", "low")
        assert arrow.treatment_levels == numpy_backed.treatment_levels
        assert np.array_equal(arrow.treatment, numpy_backed.treatment)

    def test_a_null_treatment_is_refused_rather_than_becoming_an_arm(self) -> None:
        frame = _frame()
        frame["A"] = np.where(frame["A"] > 0, "high", "low").astype(object)
        frame.loc[5, "A"] = None
        with pytest.raises(DataError, match="contains missing values and is not numeric") as info:
            CausalData.from_frame(self._arrow(frame), outcome="Y", treatment="A")
        assert "treatment_delta=" in str(info.value)


def _continuous_frame(n: int = 200, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    w1 = rng.normal(size=n)
    return pd.DataFrame(
        {
            "W1": w1,
            "W2": rng.normal(size=n),
            "A": w1 * 0.7 + rng.normal(size=n),
            "Y": rng.normal(size=n),
        }
    )


class TestContinuousTreatment:
    """A treatment declared continuous has no arms, and says so rather than pretending.

    The point of ``n_arms == 0`` is that every arm loop becomes *empty* rather than
    *wrong*; the accessors that name an arm raise instead of answering, so a caller that
    reaches for one gets an error rather than a silently degenerate fit.
    """

    def _data(self, **kwargs: object) -> CausalData:
        return CausalData.from_frame(
            _continuous_frame(), outcome="Y", treatment="A", treatment_kind="continuous", **kwargs
        )

    def test_a_continuous_treatment_has_no_arms(self) -> None:
        data = self._data()
        assert data.is_continuous_treatment
        assert data.n_arms == 0
        assert data.arm_codes == ()
        assert data.treatment_levels == ()
        assert not data.is_binary_treatment

    def test_the_treatment_keeps_its_own_values(self) -> None:
        frame = _continuous_frame()
        data = CausalData.from_frame(frame, outcome="Y", treatment="A", treatment_kind="continuous")
        # Not codes: the numbers a shift moves along have to survive encoding.
        np.testing.assert_array_equal(data.treatment, frame["A"].to_numpy())

    def test_the_design_carries_the_dose_as_one_column(self) -> None:
        data = self._data()
        block = data.treatment_block(data.treatment)
        assert block.shape == (data.n, 1)
        np.testing.assert_array_equal(block[:, 0], data.treatment)

    def test_the_counterfactual_design_takes_a_value_per_row(self) -> None:
        data = self._data()
        shifted = data.treatment + 0.5
        design = data.counterfactual_design(shifted)
        assert design.shape == data.treatment_design().shape
        np.testing.assert_allclose(design[:, 0], shifted)
        # A scalar still broadcasts, so the constant-dose question is still askable.
        np.testing.assert_allclose(data.counterfactual_design(2.0)[:, 0], 2.0)

    def test_a_mis_sized_counterfactual_vector_is_refused(self) -> None:
        data = self._data()
        with pytest.raises(DataError, match="one value for everybody or one per row"):
            data.counterfactual_design(np.zeros(7))

    @pytest.mark.parametrize(
        ("accessor", "match"),
        [
            (lambda d: d.arm_label(0.0), "has no arms"),
            (lambda d: d.treated_fraction, "names no quantity"),
        ],
    )
    def test_the_arm_accessors_refuse_rather_than_answer(self, accessor, match: str) -> None:  # type: ignore[no-untyped-def]
        with pytest.raises(DataError, match=match):
            accessor(self._data())

    def test_a_permutation_replaces_the_treatment(self) -> None:
        data = self._data()
        rng = np.random.default_rng(3)
        replaced = data.with_treatment(rng.permutation(data.treatment))
        assert replaced.treatment_kind == "continuous"
        np.testing.assert_allclose(np.sort(replaced.treatment), np.sort(data.treatment))

    def test_the_kind_survives_a_subset(self) -> None:
        data = self._data()
        assert data.subset(np.arange(50)).treatment_kind == "continuous"

    def test_a_non_numeric_column_cannot_be_continuous(self) -> None:
        frame = _continuous_frame()
        frame["A"] = np.where(frame["A"] > 0, "high", "low")
        with pytest.raises(DataError, match="cannot be treated as continuous"):
            CausalData.from_frame(frame, outcome="Y", treatment="A", treatment_kind="continuous")

    def test_too_few_distinct_values_warns_rather_than_refusing(self) -> None:
        # A coarse support is estimable -- the density is a probability mass function and a
        # shift moves along the ordered values, which is exactly what the discrete oracle
        # law relies on. It is usually a mistake, so it warns; it is not an error.
        frame = _continuous_frame()
        frame["A"] = np.round(frame["A"] * 0.4)
        with pytest.warns(DataWarning, match="declared continuous but takes only"):
            data = CausalData.from_frame(
                frame, outcome="Y", treatment="A", treatment_kind="continuous"
            )
        assert data.is_continuous_treatment

    @pytest.mark.parametrize("role", ["delta", "weights", "intermediate"])
    def test_the_roles_a_dose_used_to_refuse_are_accepted(self, role: str) -> None:
        """All three were refused together, on a reason that was wrong for all three.

        ``P(Delta = 1 | A, W)`` and ``P(Z = z | A, W)`` are conditional *probabilities* of
        binary events -- an ordinary classifier with the dose as a numeric feature -- and
        do not become densities because ``A`` is continuous; a weight tilts the population
        and is not in the clever covariate at all.  What was genuinely missing was the
        mechanisms evaluated at the *shifted* dose, and an oracle law to check the
        composition against; the shift-composition regression test records
        both.
        """
        frame = _continuous_frame()
        # Both levels present, and a positive weight: the refusal used to fire before any
        # of these columns was validated, so a constant 1.0 passed for all three roles.
        frame["extra"] = np.tile([0.0, 1.0], len(frame) // 2) if role != "weights" else 1.0
        data = CausalData.from_frame(
            frame,
            outcome="Y",
            treatment="A",
            treatment_kind="continuous",
            covariates=["W1", "W2"],
            **{role: "extra"},
        )
        assert data.is_continuous_treatment

    def test_an_unknown_kind_is_refused(self) -> None:
        with pytest.raises(DataError, match="treatment_kind must be"):
            CausalData.from_frame(
                _continuous_frame(),
                outcome="Y",
                treatment="A",
                treatment_kind="ordinal",  # type: ignore[arg-type]
            )


class TestTheDiscretePathDidNotMove:
    """``treatment_kind`` defaults to the arm-coded path, byte for byte.

    The arm path is a regression surface.  The continuous branch is new code on the same
    methods, so these assert the old answers directly rather than trusting
    that a default argument left them alone.
    """

    def test_the_default_is_the_arm_coded_path(self) -> None:
        data = CausalData.from_frame(_frame(), outcome="Y", treatment="A")
        assert data.treatment_kind == "discrete"
        assert not data.is_continuous_treatment
        assert data.arm_codes == (0.0, 1.0)

    def test_a_binary_design_is_still_the_code_itself(self) -> None:
        data = CausalData.from_frame(_frame(), outcome="Y", treatment="A")
        np.testing.assert_array_equal(data.treatment_block(data.treatment)[:, 0], data.treatment)

    def test_a_counterfactual_arm_is_still_validated(self) -> None:
        data = CausalData.from_frame(_frame(), outcome="Y", treatment="A")
        with pytest.raises(DataError, match="is not an arm of"):
            data.counterfactual_design(2.0)

    def test_a_multi_arm_design_is_still_indicators(self) -> None:
        frame = _frame()
        rng = np.random.default_rng(1)
        frame["A"] = rng.integers(0, 3, len(frame)).astype(float)
        data = CausalData.from_frame(frame, outcome="Y", treatment="A")
        assert data.treatment_block(data.treatment).shape == (data.n, 2)


def _recorded_frame(treatment: object, recorded: list[float], n: int = 12) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    return pd.DataFrame(
        {"Y": rng.normal(size=n), "A": treatment, "W": rng.normal(size=n), "DeltaA": recorded}
    )


#: Twelve rows, two unrecorded, so every arm keeps rows on the recorded ones.
_RECORDED = [1.0] * 5 + [0.0] + [1.0] * 5 + [0.0]


class TestMissingTreatment:
    """``treatment_delta=``: the declaration, its rules, and what the container stores."""

    def test_an_undeclared_missing_treatment_names_the_declaration(self) -> None:
        a = np.array([0.0, 1.0] * 6)
        a[3] = np.nan
        with pytest.raises(DataError, match="no treatment observation indicator") as caught:
            CausalData.from_arrays(np.zeros(12), a, np.arange(12.0))
        message = str(caught.value)
        assert "treatment_delta=<column>" in message
        assert "treatment_missingness=<column> on PointTreatment" in message

    def test_a_label_column_with_a_null_keeps_the_label_refusal(self) -> None:
        labels = np.array(["c", "t"] * 6, dtype=object)
        labels[3] = None
        frame = _recorded_frame(labels, _RECORDED)
        with pytest.raises(DataError, match="contains missing values and is not numeric"):
            CausalData.from_frame(frame, outcome="Y", treatment="A", covariates=["W"])

    @pytest.mark.parametrize(
        ("indicator", "match"),
        [
            ([np.nan] + [1.0] * 11, "contains missing values"),
            ([2.0] + [1.0] * 11, "must be coded 0/1"),
            ([0.0] * 12, "no treatments are observed"),
        ],
    )
    def test_a_malformed_indicator_takes_the_outcome_indicator_rules(
        self, indicator: list[float], match: str
    ) -> None:
        a = np.array([0.0, 1.0] * 6)
        with pytest.raises(DataError, match=match):
            CausalData.from_arrays(np.zeros(12), a, np.arange(12.0), treatment_delta=indicator)
        if "treatments" not in match:
            with pytest.raises(DataError, match=match):
                CausalData.from_arrays(np.zeros(12), a, np.arange(12.0), delta=indicator)

    def test_a_missing_treatment_on_a_recorded_row_is_refused(self) -> None:
        a = np.array([0.0, 1.0] * 6)
        a[2] = np.nan
        with pytest.raises(DataError, match=r"missing for 1 row\(s\) flagged as recorded"):
            CausalData.from_arrays(np.zeros(12), a, np.arange(12.0), treatment_delta=_RECORDED)

    def test_a_coded_treatment_on_an_unrecorded_row_is_ignored(self) -> None:
        a = np.array([0.0, 1.0] * 6)
        data = CausalData.from_arrays(np.zeros(12), a, np.arange(12.0), treatment_delta=_RECORDED)
        unrecorded = np.asarray(_RECORDED) == 0.0
        assert np.all(np.isnan(data.treatment[unrecorded]))
        np.testing.assert_array_equal(data.treatment[~unrecorded], a[~unrecorded])
        assert data.has_missing_treatment
        np.testing.assert_array_equal(data.treatment_recorded, ~unrecorded)
        assert data.treatment_delta_name == "DeltaA"

    def test_levels_and_the_per_arm_minimum_read_the_recorded_rows(self) -> None:
        labels = np.array(
            ["c", "t", "c", "t", "c", "u", "c", "t", "c", "t", "c", "t"], dtype=object
        )
        data = CausalData.from_arrays(
            np.zeros(12), labels, np.arange(12.0), treatment_delta=_RECORDED
        )
        assert data.treatment_levels == ("c", "t")
        recorded = np.array(_RECORDED) == 1.0
        recorded[3] = False
        with pytest.raises(DataError, match="takes only one value"):
            CausalData.from_arrays(
                np.zeros(12),
                np.array(["c"] * 11 + ["t"], dtype=object),
                np.arange(12.0),
                treatment_delta=_RECORDED,
            )

    def test_a_continuous_treatment_cannot_be_declared_missing(self) -> None:
        with pytest.raises(DataError, match="continuous-treatment target reads the law"):
            CausalData.from_arrays(
                np.zeros(12),
                np.linspace(0.0, 1.0, 12),
                np.arange(12.0),
                treatment_delta=_RECORDED,
                treatment_kind="continuous",
            )

    @pytest.mark.parametrize(
        "column",
        [
            pytest.param(
                lambda: np.where(np.array(_RECORDED) == 1.0, [0.0, 1.0] * 6, np.nan), id="numeric"
            ),
            pytest.param(
                lambda: np.array(
                    [
                        None if r == 0.0 else v
                        for r, v in zip(_RECORDED, ["c", "t"] * 6, strict=True)
                    ],
                    dtype=object,
                ),
                id="object",
            ),
            pytest.param(
                lambda: pd.array(
                    [pd.NA if r == 0.0 else v for r, v in zip(_RECORDED, [0, 1] * 6, strict=True)],
                    dtype="Int64",
                ),
                id="nullable-int",
            ),
            pytest.param(
                lambda: pd.array(
                    [
                        pd.NA if r == 0.0 else v
                        for r, v in zip(_RECORDED, ["c", "t"] * 6, strict=True)
                    ],
                    dtype="string",
                ),
                id="nullable-string",
            ),
            pytest.param(
                lambda: pd.array(
                    [
                        None if r == 0.0 else v
                        for r, v in zip(_RECORDED, [False, True] * 6, strict=True)
                    ],
                    dtype="boolean[pyarrow]",
                ),
                id="pyarrow-boolean",
            ),
        ],
    )
    def test_every_column_spelling_reads_the_same_codes(self, column: object) -> None:
        frame = _recorded_frame(column(), _RECORDED)  # type: ignore[operator]
        data = CausalData.from_frame(
            frame, outcome="Y", treatment="A", covariates=["W"], treatment_delta="DeltaA"
        )
        unrecorded = np.array(_RECORDED) == 0.0
        assert np.all(np.isnan(data.treatment[unrecorded]))
        np.testing.assert_array_equal(
            data.treatment[~unrecorded], np.array([0.0, 1.0] * 6)[~unrecorded]
        )
        assert len(data.treatment_levels) == 2

    def test_a_polars_frame_reads_the_same_codes(self) -> None:
        frame = pl.DataFrame(
            {
                "Y": np.arange(12.0),
                "A": [
                    None if r == 0.0 else v for r, v in zip(_RECORDED, ["c", "t"] * 6, strict=True)
                ],
                "W": np.linspace(-1.0, 1.0, 12),
                "DeltaA": _RECORDED,
            }
        )
        data = CausalData.from_frame(
            frame, outcome="Y", treatment="A", covariates=["W"], treatment_delta="DeltaA"
        )
        assert data.treatment_levels == ("c", "t")
        assert int(np.isnan(data.treatment).sum()) == 2

    def test_an_unrecorded_row_has_a_nan_indicator_row(self) -> None:
        labels = np.array(["a", "b", "c"] * 4, dtype=object)
        data = CausalData.from_arrays(
            np.zeros(12), labels, np.arange(12.0), treatment_delta=_RECORDED
        )
        block = data.treatment_block(data.treatment)
        unrecorded = np.array(_RECORDED) == 0.0
        assert block.shape == (12, 2)
        assert np.all(np.isnan(block[unrecorded]))
        assert np.all(np.isfinite(block[~unrecorded]))
        filled = data.treatment_design(missing_as=0.0)
        assert np.all(np.isfinite(filled))
        np.testing.assert_array_equal(filled[unrecorded, :2], 0.0)

    def test_subset_and_frame_carry_the_indicator(self) -> None:
        a = np.array([0.0, 1.0] * 6)
        data = CausalData.from_arrays(np.zeros(12), a, np.arange(12.0), treatment_delta=_RECORDED)
        index = np.array([5, 0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11])
        subset = data.subset(index)
        np.testing.assert_array_equal(subset.treatment_observed, data.treatment_observed[index])
        assert "DeltaA" in data.to_frame().columns

    def test_the_shares_read_the_recorded_rows(self) -> None:
        a = np.array([0.0, 1.0, 1.0, 1.0] * 3)
        data = CausalData.from_arrays(np.zeros(12), a, np.arange(12.0), treatment_delta=_RECORDED)
        recorded = np.array(_RECORDED) == 1.0
        assert data.treated_fraction == pytest.approx(float(np.mean(a[recorded])))
        three = CausalData.from_arrays(
            np.zeros(12), np.array([0.0, 1.0, 2.0] * 4), np.arange(12.0), treatment_delta=_RECORDED
        )
        assert three.arm_fractions.sum() == pytest.approx(1.0)

    def test_a_replacement_treatment_keeps_the_unrecorded_rows(self) -> None:
        """The placebo refuter's replacement: the recorded codes, permuted among themselves."""
        from cleverly.validation.refute import _permuted_treatment

        a = np.array([0.0, 1.0] * 6)
        data = CausalData.from_arrays(np.zeros(12), a, np.arange(12.0), treatment_delta=_RECORDED)
        permuted = _permuted_treatment(data, np.random.default_rng(0))
        unrecorded = np.array(_RECORDED) == 0.0
        assert np.all(np.isnan(permuted[unrecorded]))
        assert sorted(permuted[~unrecorded]) == sorted(data.treatment[~unrecorded])
        replaced = data.with_treatment(permuted)
        assert np.all(np.isnan(replaced.treatment[unrecorded]))
        broken = permuted.copy()
        broken[0] = np.nan
        with pytest.raises(DataError, match="missing on a row whose treatment is recorded"):
            data.with_treatment(broken)

    def test_the_longitudinal_container_keeps_its_message(self) -> None:
        """A missing treatment node is not declarable there; its message is unchanged."""
        from cleverly.longitudinal import LongitudinalData

        rng = np.random.default_rng(1)
        frame = pd.DataFrame(
            {
                "W": rng.normal(size=20),
                "A1": rng.integers(0, 2, 20).astype(float),
                "Y": rng.integers(0, 2, 20).astype(float),
            }
        )
        frame.loc[2, "A1"] = np.nan
        with pytest.raises(DataError, match="'A1' is missing for 1 unit") as caught:
            LongitudinalData.from_frame(frame, baseline=["W"], treatment=["A1"], outcome="Y")
        assert "treatment_delta" not in str(caught.value)


class TestIngestionRefusalsNameTheProblem:
    """Likely inputs refuse with a :class:`DataError` that names the fix (X147-F6)."""

    def test_a_repeated_column_label_is_named(self) -> None:
        frame = _frame()
        frame.columns = ["W1", "W1", "A", "Y"]
        with pytest.raises(DataError, match="repeats a column label"):
            CausalData.from_frame(frame, outcome="Y", treatment="A")

    def test_a_lazy_frame_is_told_to_collect(self) -> None:
        with pytest.raises(DataError, match=r"\.collect\(\)"):
            CausalData.from_frame(pl.from_pandas(_frame()).lazy(), outcome="Y", treatment="A")

    @pytest.mark.parametrize("backend", ["pandas", "polars"])
    def test_a_yes_no_outcome_is_told_to_be_coded(self, backend: str) -> None:
        frame = _frame().assign(Y=lambda f: np.where(f["W1"] > 0, "yes", "no"))
        native: object = pl.from_pandas(frame) if backend == "polars" else frame
        with pytest.raises(DataError, match=r"column 'Y' is read as numbers.*1/0"):
            CausalData.from_frame(native, outcome="Y", treatment="A")

    def test_an_outcome_outside_q_bounds_is_a_data_error(self) -> None:
        from cleverly.utils.bounds import OutcomeScaler

        with pytest.raises(DataError, match="observed outcomes fall outside q_bounds"):
            OutcomeScaler.from_outcome(np.array([0.0, 2.0]), bounds=(0.0, 1.0))

    def test_an_effective_sample_below_three_names_the_weights(self) -> None:
        from cleverly.utils.bounds import resolve_g_bounds

        with pytest.raises(DataError, match="effective sample size"):
            resolve_g_bounds("auto", 1.0)

    @pytest.mark.parametrize("indicator", [False, True])
    @pytest.mark.parametrize("value", [np.nan, np.inf])
    def test_an_indicator_is_not_offered_for_a_missing_adjustment(
        self, value: float, indicator: bool
    ) -> None:
        frame = _frame()
        CausalData.from_frame(frame, outcome="Y", treatment="A", covariates=["W1", "W2"])
        frame.loc[0, "W1"] = value
        covariates = ["W1", "W2"]
        if indicator:
            frame["W1_missing"] = (~np.isfinite(frame["W1"])).astype(float)
            covariates.append("W1_missing")
        before = frame.copy(deep=True)
        with pytest.raises(DataError, match=r"covariates \['W1'\] contain") as caught:
            CausalData.from_frame(frame, outcome="Y", treatment="A", covariates=covariates)
        message = str(caught.value)
        assert "does not impute" in message
        assert "indicator column leaves their values as they are" in message
        assert "W1_missing" not in message
        pd.testing.assert_frame_equal(frame, before)


class TestInvalidAssignmentProbabilitiesAreNamed:
    """The refusal names each invalid column and its arm (EFA-069)."""

    @staticmethod
    def _build(frame: pd.DataFrame, probabilities: object, treatment: str = "A") -> CausalData:
        return CausalData.from_frame(
            frame,
            outcome="Y",
            treatment=treatment,
            covariates=["W1", "W2"],
            treatment_probabilities=probabilities,  # type: ignore[arg-type]
        )

    def _refusal(self, frame: pd.DataFrame, probabilities: object, treatment: str = "A") -> str:
        before = frame.copy(deep=True)
        with pytest.raises(DataError, match="finite and strictly between 0 and 1") as caught:
            self._build(frame, probabilities, treatment)
        pd.testing.assert_frame_equal(frame, before)
        return str(caught.value).split("strictly between 0 and 1. Invalid: ")[1]

    @pytest.mark.parametrize("mapping", [{0: "p0", 1: "p1"}, {1: "p1", 0: "p0"}])
    @pytest.mark.parametrize("value", [np.nan, 0.0, 1.0, np.inf])
    def test_each_column_is_named_with_its_arm(self, mapping: dict[int, str], value: float) -> None:
        clean = _frame().assign(p0=0.4, p1=0.6)
        assert self._build(clean, mapping).known_treatment is not None
        named = {
            "p0": "column 'p0' for P(A = 0) on 1 row(s)",
            "p1": "column 'p1' for P(A = 1) on 2 row(s)",
        }
        gaps = {"p0": [3], "p1": [5, 8]}
        for columns in (["p0"], ["p1"], ["p0", "p1"]):
            bad = clean.copy()
            for column in columns:
                bad.loc[gaps[column], column] = value
            assert self._refusal(bad, mapping) == "; ".join(named[c] for c in columns)

    def test_three_arms_map_through_the_level_order(self) -> None:
        frame = _frame().assign(A=np.array(["c", "a", "b", "a"] * 50), pa=0.2, pb=0.3, pc=0.5)
        frame.loc[0, "pb"] = np.nan
        text = self._refusal(frame, {"c": "pc", "b": "pb", "a": "pa"})
        assert text == "column 'pb' for P(A = 'b') on 1 row(s)"

    def test_unnamed_forms_name_the_arm(self) -> None:
        frame, p = _frame(), np.full(200, 0.6)
        p[:2] = np.nan
        q = np.full(200, 0.4)
        assert self._refusal(frame, {0: q, 1: p}) == "P(A = 1) on 2 row(s)"
        assert self._refusal(frame, np.column_stack([p, q])) == "P(A = 0) on 2 row(s)"
        # The caller wrote the second arm alone, so its complement is not blamed. The
        # complement of 1e-17 rounds to 1, which is what refuses that row.
        p[2] = 1e-17
        assert self._refusal(frame, p) == "P(A = 1) on 3 row(s)"

    def test_the_row_sum_keeps_its_own_refusal(self) -> None:
        with pytest.raises(DataError, match="must sum to one"):
            self._build(_frame().assign(p0=0.4, p1=0.5), {0: "p0", 1: "p1"})


class TestInvalidNodeProbabilitiesAreNamed:
    """The longitudinal check names the arms too."""

    @staticmethod
    def _refusal(probabilities: object, columns: object = None) -> str:
        from cleverly.data.known_mechanism import known_node_mechanisms

        def build(value: object) -> object:
            return known_node_mechanisms(
                treatment_probabilities=value,
                censoring_probabilities=None,
                n=4,
                treatment_names=["A1"],
                treatment_levels=[(0, 1)],
                continuous_nodes=[False],
                censoring_names=[],
                treatment_columns=columns,  # type: ignore[arg-type]
            )

        with pytest.raises(DataError) as caught:
            build(probabilities)
        return str(caught.value)

    def test_a_partial_gap_names_the_arm_and_skips_rows_not_at_risk(self) -> None:
        off = np.array([np.nan, np.nan, 0.5, 0.5])
        on = np.array([np.nan, 0.5, 0.5, 0.5])
        text = self._refusal({"A1": {1: on, 0: off}}, {"A1": ((1, "q1"), (0, "q0"))})
        assert "some but not all arms on 1 row(s)" in text
        assert text.endswith("Missing: column 'q0' for P(A1 = 0) on 1 row(s)")
        text = self._refusal({"A1": {1: on, 0: off}})
        assert text.endswith("Missing: P(A1 = 0) on 1 row(s)")

    def test_a_value_out_of_range_names_the_arm_the_caller_wrote(self) -> None:
        wrong = np.array([np.nan, 1.5, 0.5, 0.5])
        text = self._refusal(wrong[:, None])
        assert text.endswith("must lie in [0, 1] where it is given. Invalid: P(A1 = 1) on 1 row(s)")
        cube = np.stack([wrong, np.where(np.isnan(wrong), wrong, 0.5)], axis=1)[:, None, :]
        assert self._refusal(cube).endswith("Invalid: P(A1 = 0) on 1 row(s)")
