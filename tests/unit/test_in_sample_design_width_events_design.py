"""The design of ``in-sample-design-width-events``, recomputed.

Every declared number of the study's canonical, property and law modules is checked here: the
truths, the width of each design and that it is the widest its limit allows, the pilot's reading
of every design (``tests/studies/in_sample_design_width_events_pilot.csv``), and the probability
that every gated cell passes together when the estimator behaves as the pilot read it.
"""

from __future__ import annotations

import functools
import math
import re
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
from scipy.special import expit
from scipy.stats import betabinom, binom, multinomial, norm

from cleverly import _support
from cleverly._design_width import DesignWidth, design_width
from cleverly._support_rows import DESIGN_WIDTH_LIMIT
from cleverly.utils.quantiles import beta_quantile
from tests.studies import _design_width_events_law as law
from tests.studies import canonical_in_sample_design_width_events as study
from tests.studies import in_sample_design_width_events_pilot as pilot
from tests.studies import in_sample_design_width_events_properties as properties
from tests.studies import repeated_sizing as sizing
from tests.studies._design_width_law import fit
from tests.studies.evidence import descriptions, property_failures
from tests.studies.evidence.properties import REPLICATE_COLUMNS
from tests.studies.evidence.registry import Margins, registered

MARGINS = Margins()
#: The least probability that every gated cell of the study passes together.
STUDY_PASS = 0.90
#: The share of draws that must stay inside the limit.
INSIDE_SHARE = 0.995
#: The effective events that one column needs.
EVENTS_PER_COLUMN = 1.0 / (4.0 * DESIGN_WIDTH_LIMIT)


@pytest.fixture(scope="module")
def summary() -> pd.DataFrame:
    return pd.read_csv(pilot.SUMMARY).set_index("design")


class TestTheDeclaration:
    def test_the_constants(self) -> None:
        assert (study.SEED, study.RESAMPLING_SEED, pilot.PILOT_SEED) == (
            20267772,
            20267773,
            20267771,
        )
        assert study.STUDY.publication_policy == "gated"
        assert (study.PRIMARY_N, study.PRIMARY_REPLICATES) == (4_000, 2_800)
        assert EVENTS_PER_COLUMN == 12.5

    def test_the_seeds_are_the_studys_own(self) -> None:
        seeds = {
            seed
            for record in registered()
            if record.slug != study.SLUG
            for seed in (record.seed, record.resampling_seed)
        }
        assert not {study.SEED, study.RESAMPLING_SEED, pilot.PILOT_SEED} & seeds

    def test_the_record_declares_the_cells_the_module_builds(self) -> None:
        built: dict[str, set[str]] = {}
        for cell in properties.declared_cells():
            built.setdefault(cell.property, set()).add(cell.cell)
        assert built == {family: set(cells) for family, cells in study.PROPERTY_CELLS.items()}

    def test_every_cell_is_described(self) -> None:
        """The words of the evidence page, whose module cannot import the law."""
        described = {key[1:] for key in descriptions.STUDY_CELLS if key[0] == study.SLUG}
        assert described == {
            (family, cell) for family, cells in study.PROPERTY_CELLS.items() for cell in cells
        }
        for name, words in {**descriptions._EW_AT_LIMIT, **descriptions._EW_PAST}.items():
            design = law.DESIGNS[name]
            assert re.search(rf"\b{design.columns} columns", words), name
            assert f"{design.units:,} " in words, name
        assert set(properties.NARROW_CEILING.values()) == {1.0 - DESIGN_WIDTH_LIMIT}
        for name, ceiling in properties.NARROW_CEILING.items():
            holds = descriptions.STUDY_CELLS[study.SLUG, "narrow_past_limit", name][1]
            assert holds.endswith(f"{ceiling:.2f}")

    def test_every_design_has_its_own_stream(self) -> None:
        seeds = [properties.sample_seed(name, index) for name in law.DESIGNS for index in (0, 1)]
        assert len(set(seeds)) == 2 * len(law.DESIGNS)


class TestTheLaws:
    @pytest.mark.parametrize("name", ["uneven_4k", "rare_4k"])
    def test_the_truth_is_the_integral(self, name: str) -> None:
        design = law.AT_LIMIT[name]

        def arm(a: float) -> float:
            value, _ = quad(
                lambda z: (
                    expit(design.intercept + design.spread * z + law.EFFECT * a) * norm.pdf(z)
                ),
                -12,
                12,
                epsabs=1e-13,
            )
            return float(value)

        assert law.arm_means(design) == pytest.approx((arm(0.0), arm(1.0)), abs=1e-8)

    @pytest.mark.parametrize("name", list(law.DESIGNS))
    def test_the_draws_have_the_laws_means(self, name: str) -> None:
        design = law.DESIGNS[name]
        contrasts = []
        for seed in range(60):
            frame = law.draw(design, seed)
            arms = frame.groupby("A")["Y"].mean()
            contrasts.append(arms[1] - arms[0])
        error = np.std(contrasts, ddof=1) / math.sqrt(len(contrasts))
        assert abs(np.mean(contrasts) - law.truth(design)) < 4.0 * error

    def test_an_uneven_risk_holds_less_information_an_event(self) -> None:
        """The outcome's variance per event, which the count of events puts at one."""
        for name, share in (("uneven_4k", 0.65), ("rare_4k", 0.96)):
            design = law.AT_LIMIT[name]
            risk = expit(design.intercept + design.spread * law.point._NODES)
            information = law.point.gaussian_mean(risk * (1.0 - risk))
            assert information / law.point.gaussian_mean(risk) == pytest.approx(share, abs=0.01)


UNITS = {"by_arm_8k": "arm_events"}


class TestTheWidths:
    @pytest.mark.parametrize("name", list(law.DESIGNS))
    def test_the_library_reads_the_declared_columns(
        self, name: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        design = law.DESIGNS[name]
        seen: list[DesignWidth] = []

        def logged(*args: Any, **kwargs: Any) -> DesignWidth | None:
            width = design_width(*args, **kwargs)
            if width is not None:
                seen.append(width)
            return width

        monkeypatch.setattr(_support, "design_width", logged)
        frame = law.draw(design, 11)
        fit(design, frame)
        assert {width.past for width in seen} == {name in law.PAST_LIMIT}
        assert {width.columns for width in seen} == {design.columns}
        assert {width.unit for width in seen} == {UNITS.get(name, "events")}
        for width in seen:
            assert width.units == pytest.approx(4.0 * law.effective_events(design, frame))

    def test_the_rows_alone_would_label_every_control(self) -> None:
        for design in law.PAST_LIMIT.values():
            assert design.columns == design.units * DESIGN_WIDTH_LIMIT

    def test_each_design_is_the_widest_that_keeps_its_draws(self) -> None:
        assert min(inside_shares().values()) >= INSIDE_SHARE
        assert max(inside_shares(extra=1).values()) < INSIDE_SHARE


@functools.cache
def inside_shares(extra: int = 0) -> dict[str, float]:
    """The share of draws with 12.5 effective events a column, at ``extra`` more columns.

    The weighted share is a simulation of the Kish size of the events; the others are exact.
    """

    def least(name: str) -> int:
        return math.ceil((law.AT_LIMIT[name].columns + extra) * EVENTS_PER_COLUMN)

    out = {}
    for name in ("uneven_4k", "rare_4k"):
        design = law.AT_LIMIT[name]
        out[name] = float(binom.sf(least(name) - 1, design.units, sum(law.arm_means(design)) / 2))
    design = law.AT_LIMIT["by_arm_8k"]
    zero, one = (mean / 2.0 for mean in law.arm_means(design))
    need = least("by_arm_8k")
    short = np.arange(need)
    # Both arms short at once has a probability far below the two alone.
    pairs = np.stack(np.meshgrid(short, short, indexing="ij"), axis=-1).reshape(-1, 2)
    rest = design.units - pairs.sum(axis=1)
    both = multinomial.pmf(
        np.column_stack([pairs, rest]), design.units, [zero, one, 1 - zero - one]
    )
    out["by_arm_8k"] = float(
        1.0
        - binom.cdf(need - 1, design.units, zero)
        - binom.cdf(need - 1, design.units, one)
        + both.sum()
    )
    design = law.AT_LIMIT["weighted_4k"]
    rng = np.random.default_rng(8)
    counts = rng.binomial(design.units, sum(law.arm_means(design)) / 2, size=20_000)
    kish = [
        (w.sum() ** 2 / (w**2).sum())
        for w in (np.exp(law.point.LOG_WEIGHT_SD * rng.normal(size=count)) for count in counts)
    ]
    needed = (design.columns + extra) * EVENTS_PER_COLUMN
    out["weighted_4k"] = float((np.asarray(kish) >= needed).mean())
    return out


# ------------------------------------------------------------------------------ pass probability


def share_passes(floor: float, replicates: int) -> int:
    """The least event count whose exact lower limit reaches ``floor``."""
    counts = np.arange(1, replicates + 1)
    lower = beta_quantile(0.5 - MARGINS.confidence_level / 2.0, counts, replicates - counts + 1)
    return int(counts[np.nonzero(lower >= floor)[0][0]])


def gated_probabilities(summary: pd.DataFrame) -> dict[str, float]:
    """The pass probability of the calibration cells together, and of every other gated cell."""
    size = properties.REPLICATES
    least = share_passes(properties.SHARE_FLOOR, size)
    ratios = summary.loc[list(law.AT_LIMIT), "se_ratio"].to_numpy()
    draws = summary.loc[list(law.AT_LIMIT), "draws"].to_numpy()
    group = sizing.PilotGroup(ratios, np.diag(ratios**2 / (2.0 * draws)))
    out = {
        "interval_calibration": sizing.pooled_pass_probability(
            [group],
            sizing.heterogeneity_bound([group]),
            lambda values: sizing.calibration_pass(MARGINS, size, values),
        )
    }
    for name, share in inside_shares().items():
        n = int(summary.loc[name, "draws"])
        bias = abs(float(summary.loc[name, "bias_over_sd"])) + 2.0 / math.sqrt(n)
        out[f"bias/{name}"] = float(sizing.bias_equivalent_probability(MARGINS, bias, size))
        # The width alone moves the label, and its share is computed.
        out[f"inside/{name}"] = out[f"supported/{name}"] = float(binom.sf(least - 1, size, share))
    run = 1.0 / (2.0 * size)
    for name, ceiling in properties.NARROW_CEILING.items():
        ratio, n = float(summary.loc[name, "se_ratio"]), int(summary.loc[name, "draws"])
        half = float(norm.ppf(0.5 + MARGINS.confidence_level / 2.0)) * ratio * math.sqrt(run)
        spread = ratio * math.sqrt(run + 1.0 / (2.0 * n))
        out[f"narrow/{name}"] = float(norm.cdf((ceiling - half - ratio) / spread))
        # A lost fit is a miss in the worst case.  Another test holds every completed fit.
        lost = int(summary.loc[name, "failed"])
        out[f"names/{name}"] = float(betabinom.sf(least - 1, size, n + 0.5, lost + 0.5))
    return out


class TestThePilot:
    def test_it_read_every_design(self, summary: pd.DataFrame) -> None:
        assert list(summary.index) == list(law.DESIGNS)
        assert (summary["draws"] + summary["failed"] >= 4_000).all()
        lost = summary["failed"] / (summary["draws"] + summary["failed"])
        assert (lost < study.FAILURE_BOUND / 2.0).all()

    def test_no_gated_design_departs_from_its_band(self, summary: pd.DataFrame) -> None:
        gated = summary.loc[list(law.AT_LIMIT)]
        assert gated["se_ratio"].between(0.95, 1.05).all()
        assert gated["coverage"].between(0.935, 0.965).all()
        assert (gated["bias_over_sd"].abs() < 0.12).all()

    def test_the_width_alone_moves_a_label(self, summary: pd.DataFrame) -> None:
        for name, share in inside_shares().items():
            row = summary.loc[name]
            assert row["supported"] + row["names_width"] == pytest.approx(1.0, abs=5e-4), name
            misses = round(float(row["names_width"]) * int(row["draws"]))
            assert binom.sf(misses - 1, int(row["draws"]), 1.0 - share) > 0.001, name

    def test_every_control_names_the_width(self, summary: pd.DataFrame) -> None:
        assert (summary.loc[list(law.PAST_LIMIT), "names_width"] == 1.0).all()
        assert (summary.loc[list(law.PAST_LIMIT), "supported"] == 0.0).all()

    def test_the_whole_study_passes(self, summary: pd.DataFrame) -> None:
        """The misses sum to at most a tenth, whatever the dependence between the cells."""
        misses = {name: 1.0 - chance for name, chance in gated_probabilities(summary).items()}
        replicates = study.PRIMARY_REPLICATES
        # The primary at 93% coverage and a bias of a tenth of an SD.
        coverage = sizing.coverage_floor_pass_probability(MARGINS, replicates, 0.93)
        bias = float(sizing.bias_equivalent_probability(MARGINS, 0.1, replicates))
        primary = len(study.PRIMARY_ESTIMANDS) * (2.0 - coverage - bias)
        assert sum(misses.values()) + primary <= 1.0 - STUDY_PASS, misses


# ---------------------------------------------------------------------------- the verdicts


def synthetic_rows(ratio: dict[str, float], bias: dict[str, float]) -> pd.DataFrame:
    """Rows of every declared cell: normal errors, at each design's SE ratio and bias."""
    replicates = 4_000
    frames = []
    for position, name in enumerate(law.DESIGNS):
        error = np.random.default_rng([7, position]).normal(size=replicates)
        error = (error - error.mean()) / error.std(ddof=1) + bias.get(name, 0.0)
        scale = ratio.get(name, 0.88 if name in law.PAST_LIMIT else 1.0)
        half = float(norm.ppf(0.975)) * scale
        base = pd.DataFrame(
            {
                "replicate": np.arange(replicates),
                "n": law.DESIGNS[name].rows,
                "requested_replicates": replicates,
                "failed_replicates": 0,
                "truth": 0.0,
                "estimate": error,
                "std_error": scale,
                "covered": (np.abs(error) <= half).astype(int),
                "rejected": (np.abs(error) > half).astype(int),
            }
        )
        for family, cell, role, _ in properties._members(name):
            row = base.assign(property=family, cell=cell, role=role)
            if family in {"label_supported", "inside_limit", "names_width"}:
                row["covered"] = 1
            frames.append(row)
    return pd.concat(frames, ignore_index=True).loc[:, list(REPLICATE_COLUMNS)]


def red(
    *,
    ratio: dict[str, float] | None = None,
    bias: dict[str, float] | None = None,
    misses: dict[tuple[str, str], int] | None = None,
) -> set[tuple[str, str]]:
    """The red cells of synthetic rows, by a mutation of the rows or of the declared ratios."""
    rows = synthetic_rows(ratio or {}, bias or {})
    for (family, cell), count in (misses or {}).items():
        index = rows.index[(rows["property"] == family) & (rows["cell"] == cell)][:count]
        rows.loc[index, "covered"] = 0
    table = properties.summarize_properties(rows)
    assert len(table) == sum(len(cells) for cells in study.PROPERTY_CELLS.values())
    held = table["passed"].astype(bool)
    return set(table.loc[~held, ["property", "cell"]].itertuples(index=False, name=None))


class TestTheVerdicts:
    def test_a_study_that_behaves_passes(self) -> None:
        assert red() == set()

    def test_each_mutation_is_red_in_its_own_cell(self) -> None:
        assert red(
            ratio={"uneven_4k": 0.9, "uneven_wide": 0.98, "rare_wide": 0.97},
            bias={"rare_4k": 0.4},
            misses={
                ("inside_limit", "by_arm_8k"): 80,
                ("label_supported", "weighted_4k"): 80,
                ("names_width", "rare_wide"): 1,
            },
        ) == {
            ("interval_calibration", "uneven_4k__correctly_specified"),
            ("interval_calibration", "rare_4k__correctly_specified"),
            ("narrow_past_limit", "uneven_wide"),
            ("narrow_past_limit", "rare_wide"),
            ("inside_limit", "by_arm_8k"),
            ("label_supported", "weighted_4k"),
            ("names_width", "rare_wide"),
        }

    def test_a_declared_rule_reads_every_gated_family(self) -> None:
        for family in study.PROPERTY_CELLS:
            if family != "arm_means":
                assert property_failures.rule_for(family, properties) in properties.PROPERTY_RULES

    @pytest.mark.parametrize("name", ["by_arm_8k", "rare_wide"])
    def test_one_fit_fills_its_declared_cells(self, name: str) -> None:
        key = (name, 0, 8)
        rows = properties._fit_replication(key, properties._draw(key))
        assert [f"{row['property']}/{row['cell']}" for row in rows] == properties._cells_of(key)
        labels = {"label_supported", "inside_limit", "names_width"}
        assert all(row["covered"] == 1 for row in rows if row["property"] in labels)
