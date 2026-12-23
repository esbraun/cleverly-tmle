"""The design of ``composite-tmle-targets`` (X239 plan section 5), recomputed.

Every declared number of :mod:`tests.studies.canonical_composite_tmle_targets` and
:mod:`tests.studies.composite_tmle_targets_properties` is checked here: the cells and their
roles, the seed streams, the exact controls, the pre-read of the committed pilot
(``tests/studies/composite_tmle_targets_pilot.csv``), and the probability that every gated cell
passes together.
"""

from __future__ import annotations

import functools
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from tests.canonical import regenerate
from tests.studies import _composite_targets_law as law
from tests.studies import canonical_composite_tmle_targets as study
from tests.studies import composite_drtmle_properties as parent
from tests.studies import composite_tmle_targets_pilot as pilot
from tests.studies import composite_tmle_targets_properties as properties
from tests.studies import mar_arm_indexed_laws as laws
from tests.studies import repeated_sizing as sizing
from tests.studies.evidence.property_verdicts import DIAGNOSTIC_ROLE
from tests.studies.evidence.registry import Margins, registered

MARGINS = Margins()
#: The least probability that every gated cell of the study passes when the method is right.
STUDY_PASS = 0.90
#: How far targeting must move the median estimate, in reported SEs, for a cell to say that the
#: fluctuation ran.
LEAST_MOVE = {"tables": 0.3, "drift": 1.0}
TARGETS = [(scenario, name) for scenario in law.SCENARIOS for name in law.FUNCTIONALS[scenario]]


@functools.cache
def summary() -> pd.DataFrame:
    return pd.read_csv(pilot.SUMMARY)


def rows_of(family: str, *, role: str = "positive") -> pd.DataFrame:
    table = summary()
    return table.loc[(table["property"] == family) & (table["role"] == role)]


def se_ratio_misses(ratio: float, kurtosis: float, replicates: int, side: str) -> float:
    """P(the 99% interval of an SE ratio does not lie where its cell needs it).

    The empirical SD of ``R`` estimates of kurtosis ``k`` has relative SD
    ``sqrt((k - 1) / (4 R))``.  ``side`` is ``inside``, ``below`` or ``above`` the band.
    """
    low, high = MARGINS.calibration_se_ratio
    z = float(norm.ppf(0.5 + MARGINS.confidence_level / 2.0))
    spread = ratio * np.sqrt((kurtosis - 1.0) / (4.0 * replicates))
    below = float(norm.sf((low - ratio) / spread - z))
    above = float(norm.sf((ratio - high) / spread - z))
    if side == "below":
        return below
    if side == "above":
        return above
    return float(norm.sf((ratio - low) / spread - z) + norm.sf((high - ratio) / spread - z))


def coverage_misses(coverage: float, replicates: int) -> float:
    accepted = sizing.accepted_counts(MARGINS, replicates)
    assert accepted is not None
    from scipy.stats import binom

    return float(
        binom.cdf(accepted[0] - 1, replicates, coverage)
        + binom.sf(accepted[1], replicates, coverage)
    )


def misses(*, calibrated: bool) -> dict[str, float]:
    """The probability that each group of gated checks misses, by the union bound.

    The targets of one fit share draws, so the bound adds the cells' misses, which holds under any
    dependence.  ``calibrated`` reads an unbiased method with SE ratio 1 and nominal coverage;
    otherwise each cell keeps its pilot values.  Kurtoses and controls are always the pilot's.
    """
    r = properties.CALIBRATION_REPLICATES
    c = properties.CORRECTED_REPLICATES
    p = study.PRIMARY_REPLICATES
    out = dict.fromkeys(
        ("calibration", "bias", "calibration_controls", "bias_controls", "corrected", "primary"),
        0.0,
    )
    for _, row in rows_of(properties.CALIBRATION).iterrows():
        ratio = 1.0 if calibrated else row["se_ratio"]
        coverage = 0.95 if calibrated else row["coverage"]
        bias = 0.0 if calibrated else row["bias_over_sd"]
        out["calibration"] += se_ratio_misses(ratio, row["kurtosis"], r, "inside")
        out["calibration"] += coverage_misses(coverage, r)
        out["bias"] += 1.0 - float(sizing.bias_equivalent_probability(MARGINS, bias, r))
        if str(row["cell"]).startswith(("tables__", "guarded__")):
            out["primary"] += 1.0 - float(sizing.bias_equivalent_probability(MARGINS, bias, p))
            out["primary"] += 1.0 - sizing.coverage_floor_pass_probability(MARGINS, p, coverage)
    for _, row in rows_of(properties.CALIBRATION, role="control").iterrows():
        out["calibration_controls"] += se_ratio_misses(row["se_ratio"], row["kurtosis"], r, "above")
    for label in study.CONTROLLED_LABELS:
        for ratio in (properties.SHRUNKEN_SE_FACTOR, 1.0 / np.sqrt(2.0)):
            assert label in properties.EFFICIENCY_SD
            out["calibration_controls"] += se_ratio_misses(ratio, 3.0, r, "below")
    for scenario, name in TARGETS:
        gap = untargeted_gap(scenario, name)
        out["bias_controls"] += 1.0 - sizing.bias_discriminated_probability(MARGINS, gap, r)
    for _, row in rows_of(properties.CORRECTED).iterrows():
        bias = 0.0 if calibrated else row["bias_over_sd"]
        coverage = 0.95 if calibrated else row["coverage"]
        out["corrected"] += 1.0 - float(sizing.bias_equivalent_probability(MARGINS, bias, c))
        out["corrected"] += 1.0 - sizing.coverage_floor_pass_probability(MARGINS, c, coverage)
        spread = row["se_ratio"] * np.sqrt((row["kurtosis"] - 1.0) / (4.0 * c))
        low, high = MARGINS.se_ratio_sanity
        out["corrected"] += float(
            norm.sf((row["se_ratio"] - low) / spread) + norm.sf((high - row["se_ratio"]) / spread)
        )
    for _, row in rows_of(properties.CORRECTED, role="control").iterrows():
        out["corrected"] += 1.0 - sizing.bias_discriminated_probability(
            MARGINS, row["bias_over_sd"], c
        )
    return out


def untargeted_gap(scenario: str, name: str) -> float:
    """The exact bias of the ``drift`` plug-in over the pilot SD of the targeted estimate."""
    arms = dict.fromkeys(law.LAWS[scenario].labels, law.DRIFT_MU)
    truth = law.truths(scenario)[name]
    constant = law.values(scenario, arms)[name]
    if law.FUNCTIONALS[scenario][name].is_ratio:
        truth, constant = np.log(truth), np.log(constant)
    cell = f"{study.label('drift', scenario, name)}__outcome_drift"
    table = rows_of(properties.BIAS)
    return float((constant - truth) / table.loc[table["cell"] == cell, "sd"].iloc[0])


class TestTheDeclaration:
    def test_the_constants(self) -> None:
        assert (study.SEED, study.RESAMPLING_SEED, pilot.PILOT_SEED) == (
            20267851,
            20267852,
            20267853,
        )
        assert study.STUDY.publication_policy == "reporting"
        assert (study.PRIMARY_N, study.PRIMARY_REPLICATES) == (3_000, 2_000)
        assert properties.CALIBRATION_REPLICATES == 10_000
        assert properties.CORRECTED_REPLICATES == 1_600
        assert study.STUDY.margins == MARGINS

    def test_the_driver_reads_its_sizes(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The run form passes no size, so the driver takes both from the study module."""
        monkeypatch.setattr("sys.argv", ["regenerate"])
        arguments = regenerate._arguments(study, Path(__file__).parent, None)
        assert (arguments.n, arguments.replicates) == (3_000, 2_000)

    def test_the_seeds_are_the_study_s_own(self) -> None:
        seeds = {
            seed
            for record in registered()
            if record.slug != study.SLUG
            for seed in (record.seed, record.resampling_seed)
        }
        assert not {study.SEED, study.RESAMPLING_SEED, pilot.PILOT_SEED} & seeds

    def test_the_record_declares_the_cells_the_module_builds(self) -> None:
        built: dict[str, set[str]] = {}
        cells = properties.declared_cells()
        for cell in cells:
            built.setdefault(cell.property, set()).add(cell.cell)
        assert built == {family: set(names) for family, names in study.PROPERTY_CELLS.items()}
        assert len(cells) == sum(len(names) for names in study.PROPERTY_CELLS.values())

    def test_every_functional_has_a_cell_in_every_setting(self) -> None:
        for family in (properties.CALIBRATION, properties.BIAS):
            positives = {
                cell.cell
                for cell in properties.declared_cells()
                if (cell.property, cell.role) == (family, "positive")
            }
            assert len(positives) == 3 * 17 + 3
            for scenario, name in TARGETS:
                for setting in ("tables", "drift", "saturated"):
                    suffix = study.POSITIVE_SUFFIXES[setting]
                    assert f"{study.label(setting, scenario, name)}__{suffix}" in positives

    def test_the_roles(self) -> None:
        for cell in properties.declared_cells():
            kind = cell.cell.rsplit("__", 1)[-1]
            if cell.property == properties.COMMON_ERROR:
                assert cell.role == DIAGNOSTIC_ROLE
            elif kind.endswith("_control") or kind == "both_wrong":
                assert cell.role == "control"
            else:
                assert cell.role == "positive"

    def test_each_group_draws_its_own_stream(self) -> None:
        seeds = [key[0][5] for key in properties.payloads(budget=50)]
        assert len(properties.specs()) == 10
        assert len(set(seeds)) == len(seeds) == 500

    def test_the_wrong_nuisances_are_the_parent_study_s(self) -> None:
        for configuration, tables in properties.TABLES.items():
            shared = parent._tables(law.THREE_ARM, configuration)
            assert set(tables) == set(shared)
            for role, table in tables.items():
                np.testing.assert_array_equal(table, shared[role])


class TestTheLaws:
    @pytest.mark.parametrize(("scenario", "name"), TARGETS)
    def test_the_efficiency_sd_agrees_with_the_law_module(self, scenario: str, name: str) -> None:
        keyed = parent._keyed(scenario)
        if name in laws.ESTIMANDS[keyed.key]:
            assert law.efficiency_sd(scenario, name) == pytest.approx(
                laws.efficiency_sd(keyed, name), rel=1e-12
            )
        else:
            assert "low vs mid" in name

    @pytest.mark.parametrize(("scenario", "name"), TARGETS)
    def test_the_tables_fit_attains_the_bound(self, scenario: str, name: str) -> None:
        """The pilot SD of the correctly specified fit is the efficiency bound's."""
        cell = f"{study.label('tables', scenario, name)}__correctly_specified"
        table = rows_of(properties.CALIBRATION)
        sd = float(table.loc[table["cell"] == cell, "sd"].iloc[0])
        assert sd == pytest.approx(
            law.efficiency_sd(scenario, name) / np.sqrt(study.PRIMARY_N),
            rel=5.0 / np.sqrt(2 * pilot.CALIBRATION_DRAWS),
        )


class TestTheInstrumentsHaveSomethingToMeasure:
    @pytest.mark.parametrize("setting", LEAST_MOVE)
    def test_targeting_moves_every_estimate(self, setting: str) -> None:
        """A study in which targeting did nothing would pass with the fluctuation deleted."""
        table = summary()
        moved = table.loc[
            table["cell"].str.startswith(f"{setting}__") & table["median_move"].notna()
        ]
        assert moved["cell"].nunique() == 17
        assert moved["median_move"].min() > LEAST_MOVE[setting]

    @pytest.mark.parametrize(("scenario", "name"), TARGETS)
    def test_every_untargeted_constant_is_biased_beyond_the_margin(
        self, scenario: str, name: str
    ) -> None:
        assert abs(untargeted_gap(scenario, name)) > 1.0

    def test_a_small_constant_bias_does_not_pass_as_a_control(self) -> None:
        """A constant plug-in 0.1 targeted SD from the truth must not read as detected.

        Read against its own SD, which is zero, any bias would exceed the margin.
        """
        label = study.label("drift", law.BINARY, "ate")
        rng = np.random.default_rng(3)
        draws = 2_000
        base = {
            "property": properties.BIAS,
            "replicate": np.arange(draws),
            "n": study.PRIMARY_N,
            "requested_replicates": draws,
            "failed_replicates": 0,
            "truth": 0.2,
            "std_error": 0.04,
            "covered": 1,
            "rejected": 1,
        }
        targeted = pd.DataFrame(
            base
            | {
                "cell": f"{label}__outcome_drift",
                "role": "positive",
                "estimate": rng.normal(0.2, 0.04, draws),
            }
        )
        for shift, detected in ((0.1, False), (1.0, True)):
            constant = pd.DataFrame(
                base
                | {
                    "cell": f"{label}__{properties.UNTARGETED}",
                    "role": "control",
                    "estimate": 0.2 + shift * 0.04,
                }
            )
            table = properties.summarize_properties(pd.concat([targeted, constant]))
            row = table.loc[table["role"] == "control"].iloc[0]
            assert bool(row["passed"]) is detected
            assert row["bias_margin"] == pytest.approx(0.25 * targeted["estimate"].std(), rel=1e-9)

    def test_the_common_error_moves_the_means_and_not_the_difference(self) -> None:
        rows = pd.concat(
            [
                pd.DataFrame(
                    {
                        "property": properties.CALIBRATION,
                        "cell": f"{study.label('tables', law.BINARY, name)}__correctly_specified",
                        "role": "positive",
                        "replicate": [0],
                        "truth": [0.5],
                        "estimate": [0.5],
                        "std_error": [0.1 * properties.COMMON_SHIFT],
                        "covered": [1],
                        "rejected": [1],
                    }
                )
                for name in study.COMMON_ERROR_TARGETS
            ]
        )
        shifted = properties.common_error_rows(rows).set_index("cell")
        covered = [
            int(shifted.loc[f"{study.label('tables', law.BINARY, name)}__one_sd_shift", "covered"])
            for name in ("ey0", "ey1", "ate")
        ]
        assert covered == [0, 0, 1]


class TestThePassProbability:
    def test_the_pilot_ran_every_fitted_cell(self) -> None:
        derived = {name for names in properties.DERIVED_CELLS.values() for name in names}
        fitted = {f"{cell.property}/{cell.cell}" for cell in properties.declared_cells()} - derived
        table = summary()
        assert set(table["property"] + "/" + table["cell"]) == fitted
        corrected = table["property"] == properties.CORRECTED
        assert set(table.loc[corrected, "draws"]) == {pilot.CORRECTED_DRAWS}
        assert set(table.loc[~corrected, "draws"]) == {pilot.CALIBRATION_DRAWS}

    @pytest.mark.parametrize("calibrated", [True, False], ids=["calibrated", "pilot"])
    def test_every_gated_cell_passes_together(self, calibrated: bool) -> None:
        total = sum(misses(calibrated=calibrated).values())
        assert 1.0 - total >= STUDY_PASS

    def test_the_sizing_function_agrees_with_the_shared_one(self) -> None:
        r = properties.CALIBRATION_REPLICATES
        for ratio in (0.96, 1.0, 1.05):
            shared = float(sizing.calibration_pass(MARGINS, r, np.array([ratio]), coverage=0.95)[0])
            own = (1.0 - se_ratio_misses(ratio, 3.0, r, "inside")) * (
                1.0 - coverage_misses(0.95, r)
            )
            assert own == pytest.approx(shared, abs=1e-3)

    @pytest.mark.parametrize("ratio", [0.80, 1.20])
    def test_a_wrong_standard_error_fails(self, ratio: float) -> None:
        """The band rejects an SE off by 20% with near certainty at the declared size."""
        assert se_ratio_misses(ratio, 3.0, properties.CALIBRATION_REPLICATES, "inside") > 0.9999
