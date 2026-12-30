"""The design of ``in-sample-design-width-clusters`` (X342), recomputed.

Checked here: the truths, that each design sits on the edge of ``T12`` with 3 columns, that the
conditioning reads no outcome and agrees with the row the library selects, the declared reading of
every red pattern, and the probability that every gated cell passes when the estimator behaves as
the committed pilot read it.
"""

from __future__ import annotations

import dataclasses
import json
import math
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.stats import betabinom, norm

from cleverly import _support, _support_rows
from cleverly._design_width import DesignWidth, StudiedDesign, design_width
from cleverly._inference_status import FEW_CLUSTER_THRESHOLD
from cleverly._support_rows import DESIGN_WIDTH_LIMIT, STUDIED_DESIGNS
from cleverly.inference.cluster import effective_clusters
from tests.studies import _design_width_clusters_law as law
from tests.studies import _design_width_law as point
from tests.studies import canonical_in_sample_design_width_clusters as study
from tests.studies import in_sample_design_width_clusters_pilot as pilot
from tests.studies import in_sample_design_width_clusters_properties as properties
from tests.studies import repeated_sizing as sizing
from tests.studies.evidence import property_failures
from tests.studies.evidence.manifest import RECORD_CONFIGURATION_KEYS
from tests.studies.evidence.properties import REPLICATE_COLUMNS
from tests.studies.evidence.registry import Margins, registered
from tests.unit.test_study_provenance import _required_from

MARGINS = Margins()
#: The least probability that every gated cell of the study passes together.
STUDY_PASS = 0.90
CONDITIONED = tuple(name for name, design in law.DESIGNS.items() if design.conditioned)


@pytest.fixture(scope="module")
def summary() -> pd.DataFrame:
    return pd.read_csv(pilot.SUMMARY).set_index(["design", "target"])


class TestTheDeclaration:
    def test_the_constants(self) -> None:
        seeds = (study.SEED, study.RESAMPLING_SEED, pilot.PILOT_SEED)
        assert seeds == (20277941, 20277942, 20277943)
        assert (properties.REPLICATES, properties.CONTROL_REPLICATES) == (28_000, 8_000)
        assert (study.PRIMARY_N, study.PRIMARY_REPLICATES) == (1_000, 2_800)
        assert study.STUDY.publication_policy == "gated"
        assert not RECORD_CONFIGURATION_KEYS & set(study.CONFIGURATION)
        json.dumps(study.CONFIGURATION)

    def test_the_seeds_are_the_studys_own(self) -> None:
        seeds = {
            seed
            for record in registered()
            if record.slug != study.SLUG
            for seed in (record.seed, record.resampling_seed)
        }
        assert not {study.SEED, study.RESAMPLING_SEED, pilot.PILOT_SEED} & seeds
        streams = [properties.sample_seed(name, index) for name in law.DESIGNS for index in (0, 1)]
        assert len(set(streams)) == 2 * len(law.DESIGNS)

    def test_the_record_declares_the_cells_the_module_builds(self) -> None:
        built: dict[str, set[str]] = {}
        for cell in properties.declared_cells():
            built.setdefault(cell.property, set()).add(cell.cell)
        assert built == {family: set(cells) for family, cells in study.PROPERTY_CELLS.items()}

    def test_the_record_lists_every_module_its_entry_points_reach(self) -> None:
        record = study.STUDY
        required = _required_from(record.runner_module, record.properties_module)
        assert required <= set(record.modules)

    def test_one_fit_fills_its_declared_cells(self) -> None:
        for name in ("j50", "j68_wide"):
            key = (name, 0, 8)
            rows = properties._fit_replication(key, properties._draw(key))
            assert [f"{row['property']}/{row['cell']}" for row in rows] == properties._cells_of(key)

    def test_each_row_records_the_declared_truth(self) -> None:
        declared = {(cell.property, cell.cell): cell for cell in properties.declared_cells()}
        for name in law.DESIGNS:
            key = (name, 0, 8)
            for row in properties._fit_replication(key, properties._draw(key)):
                cell = declared[row["property"], row["cell"]]
                assert row["truth"] == pytest.approx(cell.dgp.truth()[cell.estimand], abs=1e-15)
        assert properties.DeclaredLaw("j50").truth()["rr"] == pytest.approx(math.log(1.25))

    def test_every_narrow_cell_has_a_ceiling(self) -> None:
        assert properties.NARROW_CEILING == {"j68_wide": 0.95}
        assert set(properties.NARROW_CEILING) == set(study.PROPERTY_CELLS["narrow_past_limit"])


class TestTheLaws:
    @pytest.mark.parametrize("name", list(law.EDGE))
    def test_the_draws_have_the_laws_means(self, name: str) -> None:
        """The mean outcome of each arm's rows, each cluster weighted equally within the arm.

        Every cluster risk of an arm has the arm's mean, so its cluster means are unbiased for it.
        """
        design = law.EDGE[name]
        means = []
        for seed in range(150):
            frame = law.draw(design, seed)
            table = frame.groupby(["A", "cluster"])["Y"].mean()
            means.append([table[0].mean(), table[1].mean()])
        values = np.asarray(means)
        error = values.std(axis=0, ddof=1) / math.sqrt(len(values))
        assert (
            np.abs(values.mean(axis=0) - [law.TRUTH["ey0"], law.TRUTH["ey1"]]) < 4 * error
        ).all()

    def test_the_contrasts_follow_from_the_arm_means(self) -> None:
        zero, one = law.TRUTH["ey0"], law.TRUTH["ey1"]
        assert law.TRUTH["ate"] == pytest.approx(one - zero)
        assert law.TRUTH["rr"] == pytest.approx(one / zero)
        assert law.TRUTH["or"] == pytest.approx(one / (1 - one) / (zero / (1 - zero)))

    @pytest.mark.parametrize("name", list(law.DESIGNS))
    def test_the_clusters(self, name: str) -> None:
        design = law.DESIGNS[name]
        frame = law.draw(design, 3)
        clusters = frame.groupby("cluster")
        assert (clusters.size() == design.cluster_rows).all()
        assert len(clusters) == design.clusters
        assert (clusters["W0"].nunique() == 1).all()
        if design.law == "whole":
            assert (clusters["A"].nunique() == 1).all()
            assert int(clusters["A"].first().sum()) == design.treatment[1]


class TestTheEdge:
    @pytest.mark.parametrize("name", list(law.EDGE))
    def test_a_draw_rests_on_the_pair(self, name: str, monkeypatch: pytest.MonkeyPatch) -> None:
        """3 columns on this many clusters are past .02, on about 40 effective clusters."""
        seen: list[DesignWidth] = []

        def logged(*args: Any, **kwargs: Any) -> DesignWidth | None:
            width = design_width(*args, **kwargs)
            if width is not None:
                seen.append(width)
            return width

        monkeypatch.setattr(_support, "design_width", logged)
        design = law.EDGE[name]
        frame = law.draw(design, 5)
        result = law.fit(design, frame)
        assert {result[target].support.row for target in law.TARGETS} == {"T12"}
        assert {width.columns for width in seen} == {design.columns} == {3}
        assert design.columns / design.clusters > DESIGN_WIDTH_LIMIT
        a = frame["A"].to_numpy()
        effective = effective_clusters(frame["cluster"].to_numpy(), arms=[a == 0, a == 1])
        assert FEW_CLUSTER_THRESHOLD <= effective.rounded <= FEW_CLUSTER_THRESHOLD + 12

    def test_the_row_holds_the_pair_that_the_run_measured(self) -> None:
        """The declared reading of the committed verdicts is the pair of ``T12``."""
        summary = pd.read_csv(study.STUDY.artifacts / "properties.csv")
        clusters = study.studied_clusters(properties.design_verdicts(summary))
        assert clusters is not None
        assert STUDIED_DESIGNS["T12"] == (StudiedDesign(3, clusters, "clusters"),)

    def test_the_pair_decides_the_label(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """With 50 in place of 40, a fit on 44 clusters loses its label and one on 50 keeps it."""
        frames = {}
        for clusters in (44, 50):
            design = dataclasses.replace(law.EDGE["j40"], clusters=clusters)
            frames[clusters] = (design, law.draw(design, 7))
        assert all(law.is_supported(law.fit(*item)) for item in frames.values())
        pairs = {**STUDIED_DESIGNS, "T12": (StudiedDesign(3, 50, "clusters"),)}
        monkeypatch.setattr(_support_rows, "STUDIED_DESIGNS", pairs)
        assert law.is_supported(law.fit(*frames[50]))
        narrow = law.fit(*frames[44])
        for target in law.TARGETS:
            assert narrow[target].support.label == "experimental"
            assert "3 columns" in narrow[target].support.reason

    @pytest.mark.parametrize(("name", "treated"), [("j80", 40), ("j110", 41)])
    def test_the_fixed_designs_qualify(self, name: str, treated: int) -> None:
        design = law.EDGE[name]
        assert design.treatment == ("fixed", treated)
        codes = law.cluster_codes(design)
        for count, held in ((treated, True), (39, False)):
            fewer = dataclasses.replace(design, treatment=("fixed", count))
            a, _ = law.draw_treatment(fewer, np.random.default_rng(1))
            assert law.qualifies(a, codes) is held

    @pytest.mark.parametrize("name", CONDITIONED)
    def test_the_conditioning_is_the_librarys_own(self, name: str) -> None:
        """``qualifies`` holds where the shares vary and the fit reads ``T12``, for any outcome.

        A draw whose shares do not vary reads ``T12`` too, and the limit for equal shares.
        """
        design = law.EDGE[name]
        free = dataclasses.replace(design, conditioned=False)
        codes = law.cluster_codes(design)
        read = set()
        for seed in range(12):
            frame = law.draw(free, seed)
            held = law.qualifies(frame["A"].to_numpy(), codes)
            read.add(held)
            permuted = frame.assign(
                Y=np.random.default_rng(seed).permutation(frame["Y"].to_numpy())
            )
            vary = point.shares_vary(frame)
            for sample in (frame, permuted):
                row = law.fit(design, sample)["ate"].support.row
                assert (vary and row == "T12") is held
        assert True in read
        if name != "j40":
            assert read == {True, False}

    def test_a_conditioned_draw_qualifies(self) -> None:
        for name in CONDITIONED:
            design = law.EDGE[name]
            for seed in range(20):
                frame = law.draw(design, seed)
                assert law.qualifies(frame["A"].to_numpy(), law.cluster_codes(design))

    def test_equal_shares_do_not_qualify(self) -> None:
        """The conditioning also asks that the shares differ, as the row's arm count does."""
        codes = np.repeat(np.arange(60), 20)
        assert not law.qualifies(np.tile([0, 1], 600), codes)

    def test_the_wide_control_is_the_clusters_of_j68(self) -> None:
        wide, edge = law.WIDE["j68_wide"], law.EDGE["j68"]
        same = ("law", "clusters", "cluster_rows", "treatment")
        assert all(getattr(wide, field) == getattr(edge, field) for field in same)
        assert (wide.columns, wide.mechanism, wide.conditioned) == (21, "prior", False)
        assert not law.is_supported(law.fit(wide, law.draw(wide, 2)))


class TestTheReading:
    @pytest.mark.parametrize(
        ("red", "clusters"),
        [
            ((), 40),
            (("j40",), 50),
            (("j50",), 68),
            (("j68",), 80),
            (("j80",), 110),
            (("j110",), None),
            (("j40", "j68"), 80),
            (("j68_wide",), None),
        ],
    )
    def test_each_red_pattern_sets_the_pair(
        self, red: tuple[str, ...], clusters: int | None
    ) -> None:
        passed = {name: name not in red for name in law.DESIGNS}
        assert study.studied_clusters(passed) == clusters


# ------------------------------------------------------------------------------ pass probability


def ratio_miss(row: pd.Series, replicates: int, low: float, high: float) -> float:
    """The chance that the 99% interval of a cell's SE ratio leaves ``(low, high)``.

    The run's ratio is normal about the pilot's, with the error of both.
    """
    ratio, spread = float(row["se_ratio"]), float(row["ratio_spread"])
    run = spread / math.sqrt(replicates)
    error = ratio * math.hypot(run, spread / math.sqrt(row["draws"]))
    half = float(norm.ppf(0.5 + MARGINS.confidence_level / 2.0)) * run
    top = norm.cdf((high / (1.0 + half) - ratio) / error)
    bottom = norm.cdf((low / (1.0 - half) - ratio) / error)
    return float(1.0 - (top - bottom))


def coverage_miss(row: pd.Series, replicates: int) -> float:
    """The chance that a cell's exact coverage interval leaves the band, after the pilot."""
    accepted = sizing.accepted_counts(MARGINS, replicates)
    assert accepted is not None
    draws = int(row["draws"])
    covered = round(float(row["coverage"]) * draws)
    law_of_count = betabinom(replicates, covered + 0.5, draws - covered + 0.5)
    return float(1.0 - (law_of_count.cdf(accepted[1]) - law_of_count.cdf(accepted[0] - 1)))


def bias_miss(row: pd.Series, replicates: int) -> float:
    """The chance that the bias clause fails, two pilot standard errors past the pilot's bias."""
    bias = abs(float(row["bias_over_sd"])) + 2.0 / math.sqrt(row["draws"])
    return 1.0 - float(sizing.bias_equivalent_probability(MARGINS, bias, replicates))


def misses(summary: pd.DataFrame, replicates: int) -> dict[str, float]:
    """The chance that each gated reading of the study misses."""
    low, high = MARGINS.calibration_se_ratio
    out: dict[str, float] = {}
    for name in law.EDGE:
        for target in law.TARGETS:
            row = summary.loc[(name, target)]
            out[f"ratio/{name}/{target}"] = ratio_miss(row, replicates, low, high)
            out[f"coverage/{name}/{target}"] = coverage_miss(row, replicates)
            out[f"bias/{name}/{target}"] = bias_miss(row, replicates)
        shrunken = float(summary.loc[(name, "ate"), "se_ratio"]) * properties.SHRUNKEN_SE_FACTOR
        out[f"shrunken/{name}"] = 1.0 - sizing.calibration_control_probability(
            MARGINS, replicates, shrunken
        )
    for name in law.WIDE:
        out[f"narrow/{name}"] = ratio_miss(
            summary.loc[(name, "ate")],
            properties.CONTROL_REPLICATES,
            0.0,
            properties.NARROW_CEILING[name],
        )
    primary = study.PRIMARY_REPLICATES
    for target in law.TARGETS:
        row = summary.loc[(study.PRIMARY_SCENARIO, target)]
        floor = sizing.coverage_floor_pass_probability(MARGINS, primary, 0.93)
        sanity = ratio_miss(row, primary, *MARGINS.se_ratio_sanity)
        out[f"primary/{target}"] = 1.0 - floor + bias_miss(row, primary) + sanity
    return out


class TestThePilot:
    def test_it_read_every_design_and_target(self, summary: pd.DataFrame) -> None:
        assert list(summary.index) == [(d, t) for d in law.DESIGNS for t in law.TARGETS]
        assert (summary["draws"] == pilot.DRAWS).all()

    def test_no_gated_cell_departs_from_its_band(self, summary: pd.DataFrame) -> None:
        gated = summary.loc[list(law.EDGE)]
        assert gated["se_ratio"].between(0.95, 1.05).all()
        assert gated["coverage"].between(0.935, 0.965).all()
        assert (gated["bias_over_sd"].abs() < 0.1).all()
        assert (gated["supported"] > 0.98).all()
        assert (summary.loc[list(law.WIDE), "supported"] == 0.0).all()

    def test_the_whole_study_passes(self, summary: pd.DataFrame) -> None:
        """The misses sum to at most a tenth, whatever the dependence between the cells."""
        read = misses(summary, properties.REPLICATES)
        assert sum(read.values()) <= 1.0 - STUDY_PASS, read

    def test_a_design_at_the_edge_of_its_band_fails_the_sizing(self, summary: pd.DataFrame) -> None:
        """Control: a true ratio of .94 leaves the study short of its pass probability."""
        moved = summary.copy()
        moved.loc[("j40", "ate"), "se_ratio"] = 0.94
        assert sum(misses(moved, properties.REPLICATES).values()) > 1.0 - STUDY_PASS

    def test_the_ratio_spread_is_the_error_of_the_ratio(self) -> None:
        rng = np.random.default_rng(4)
        errors = rng.standard_t(9, size=(400, 1_000))
        scales = 1.0 + 0.1 * rng.normal(size=errors.shape)
        ratios = scales.mean(axis=1) / errors.std(axis=1, ddof=1)
        spread = properties.ratio_spread(errors.ravel(), scales.ravel())
        assert ratios.std(ddof=1) / ratios.mean() == pytest.approx(
            spread / math.sqrt(1_000), rel=0.12
        )


# ---------------------------------------------------------------------------- the verdicts


def synthetic_rows(ratio: dict[str, float], bias: dict[str, float]) -> pd.DataFrame:
    """Rows of every declared cell: normal errors, at each cell's SE ratio and bias."""
    replicates = 6_000
    frames = []
    for name in law.DESIGNS:
        error = np.random.default_rng([7, list(law.DESIGNS).index(name)]).normal(size=replicates)
        for family, cell, role, _ in properties.members(name):
            scale = ratio.get(
                cell, 0.7 if "shrunken" in cell else 0.78 if name in law.WIDE else 1.0
            )
            values = error + bias.get(cell, 0.0)
            covered = np.abs(values) <= properties.CRITICAL * scale
            frames.append(
                pd.DataFrame(
                    {
                        "property": family,
                        "cell": cell,
                        "role": role,
                        "replicate": np.arange(replicates),
                        "n": law.DESIGNS[name].rows,
                        "requested_replicates": replicates,
                        "failed_replicates": 0,
                        "truth": 0.0,
                        "estimate": values,
                        "std_error": scale,
                        "covered": covered.astype(int),
                        "rejected": (~covered).astype(int),
                    }
                )
            )
    return pd.concat(frames, ignore_index=True).loc[:, list(REPLICATE_COLUMNS)]


def judged(rows: pd.DataFrame) -> pd.DataFrame:
    """The verdict of every declared cell."""
    table = properties.summarize_properties(rows)
    assert len(table) == sum(len(cells) for cells in study.PROPERTY_CELLS.values())
    return table


def red(table: pd.DataFrame) -> set[str]:
    """The cells whose verdict is red."""
    return set(table.loc[~table["passed"].astype(bool), "cell"])


class TestTheVerdicts:
    def test_a_study_that_behaves_passes(self) -> None:
        table = judged(synthetic_rows({}, {}))
        assert red(table) == set()
        assert study.studied_clusters(properties.design_verdicts(table)) == 40

    def test_each_mutation_is_red_in_its_own_cell(self) -> None:
        ratio = {
            "j40__rr__correctly_specified": 0.9,
            "j68__ey1__correctly_specified": 1.1,
            "j50__ate__shrunken_se_control": 1.0,
            "j68_wide": 0.96,
        }
        bias = {"j110__or__correctly_specified": 0.3}
        table = judged(synthetic_rows(ratio, bias))
        assert red(table) == {*ratio, *bias}
        verdicts = properties.design_verdicts(table)
        assert {name for name, passed in verdicts.items() if passed} == {"j80"}

    def test_one_red_target_or_control_moves_the_pair(self) -> None:
        for cell, value in (
            ("j50__or__correctly_specified", 0.9),
            ("j50__ate__shrunken_se_control", 1.0),
        ):
            table = judged(synthetic_rows({cell: value}, {}))
            assert study.studied_clusters(properties.design_verdicts(table)) == 68

    def test_a_declared_rule_reads_every_gated_family(self) -> None:
        for family in ("interval_calibration", "narrow_past_limit"):
            assert property_failures.rule_for(family, properties) in properties.PROPERTY_RULES

    def test_the_failure_rule_reads_the_ceiling(self) -> None:
        (clause,) = property_failures.rule_for("narrow_past_limit", properties).clauses
        for high, held in ((0.94, True), (0.96, False)):
            row = pd.Series(
                {"cell": "j68_wide", "se_ratio_ci_lower": 0.7, "se_ratio_ci_upper": high}
            )
            assert clause.read(SimpleNamespace(), row).passed is held

    def test_the_shrunken_control_moves_only_the_standard_error(self) -> None:
        key = ("j50", 1, 8)
        rows = {row["cell"]: row for row in properties._fit_replication(key, properties._draw(key))}
        ate = rows["j50__ate__correctly_specified"]
        control = rows["j50__ate__shrunken_se_control"]
        assert control["estimate"] == ate["estimate"]
        assert control["std_error"] == pytest.approx(0.7 * ate["std_error"])

    def test_a_ratio_row_is_on_the_log_scale(self) -> None:
        """The recorded interval covers where the log-scale Wald interval does."""
        for replicate in range(6):
            key = ("j50", replicate, 8)
            for row in properties._fit_replication(key, properties._draw(key)):
                if row["cell"] in {"j50__rr__correctly_specified", "j50__or__correctly_specified"}:
                    reach = abs(row["estimate"] - row["truth"]) / row["std_error"]
                    assert (reach <= properties.CRITICAL) == bool(row["covered"])
                    assert row["truth"] == pytest.approx(
                        math.log(law.TRUTH[row["cell"].split("__")[1]])
                    )
