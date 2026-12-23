"""The design of ``in-sample-design-width-longitudinal``, recomputed.

Every declared number of the study's canonical, property and law modules is checked here: the
truths, the width of each design and that it is the widest its limit allows, the pilot's reading
of every design (``tests/studies/in_sample_design_width_longitudinal_pilot.csv``), the probability
that every gated cell passes together when the estimator behaves as the pilot read it, and the
power of the reading beside the twins.
"""

from __future__ import annotations

import functools
import math
import re
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.stats import betabinom, binom, norm

from cleverly._support_rows import CLUSTER_WIDTH_CAP, DESIGN_WIDTH_LIMIT
from cleverly.longitudinal import estimator
from cleverly.utils.quantiles import beta_quantile
from tests.studies import _design_width_longitudinal_law as law
from tests.studies import canonical_in_sample_design_width_longitudinal as study
from tests.studies import in_sample_design_width_longitudinal_pilot as pilot
from tests.studies import in_sample_design_width_longitudinal_properties as properties
from tests.studies import repeated_sizing as sizing
from tests.studies._design_width_law import is_inside, names_width
from tests.studies.evidence import descriptions, property_failures
from tests.studies.evidence.properties import REPLICATE_COLUMNS
from tests.studies.evidence.registry import Margins, registered

MARGINS = Margins()
#: The least probability that every gated cell of the study passes together.
STUDY_PASS = 0.90
#: The share of draws that must stay inside the limit where a design's units are random.
INSIDE_SHARE = 0.995


@pytest.fixture(scope="module")
def summary() -> pd.DataFrame:
    return pd.read_csv(pilot.SUMMARY).set_index("design")


def governing(name: str, seed: int, monkeypatch: pytest.MonkeyPatch) -> Any:
    """The ratio nearest its limit that a design's contrast reads, or its first horizon's."""
    seen: list[Any] = []
    build = estimator._FitWidths

    class Logged(build):  # type: ignore[misc, valid-type]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            seen.append(self)

    monkeypatch.setattr(estimator, "_FitWidths", Logged)
    design = law.DESIGNS[name]
    estimate = law.target(design, law.fit(design, law.draw(design, seed)))
    (widths,) = seen
    ratios = [
        item.ratio
        for fit in widths.contributors[estimate.name]
        for item in widths.widths.read((fit.regimen.label,), (fit.cause,), fit.horizon)
    ]
    return max(ratios, key=lambda ratio: ratio.columns / ratio.units / ratio.limit), estimate


class TestTheDeclaration:
    def test_the_constants(self) -> None:
        assert (study.SEED, study.RESAMPLING_SEED, pilot.PILOT_SEED) == (
            20267762,
            20267763,
            20267761,
        )
        assert study.STUDY.publication_policy == "gated"
        assert not study.STUDY.truth_varies_by_replicate
        assert (study.PRIMARY_N, study.PRIMARY_REPLICATES) == (4_000, 2_800)
        assert (DESIGN_WIDTH_LIMIT, CLUSTER_WIDTH_CAP) == (0.02, 0.20)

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
        past = descriptions._LW_PAST
        for name, words in {**descriptions._LW_AT_LIMIT, **past}.items():
            design = law.DESIGNS[name]
            assert re.search(rf"\b{design.columns} columns", words), name
            assert f"{design.units:,} " in words, name
        for name, columns in descriptions._LW_TWINS.items():
            assert law.TWINS[f"{name}_twin"].columns == columns
        for name in study.PROPERTY_CELLS["narrow_past_limit"]:
            holds = descriptions.STUDY_CELLS[study.SLUG, "narrow_past_limit", name][1]
            assert holds.endswith(f"{properties.NARROW_CEILING[name]:.2f}")

    def test_every_design_has_its_own_stream(self) -> None:
        seeds = [properties.sample_seed(name, index) for name in law.DESIGNS for index in (0, 1)]
        assert len(set(seeds)) == 2 * len(law.DESIGNS)

    def test_the_replications(self) -> None:
        sizes = {name: properties.replicates_of(name) for name in law.DESIGNS}
        assert {name for name, size in sizes.items() if size == 40_000} == {
            *law.PAIRED,
            *(f"{name}_twin" for name in law.PAIRED),
        }
        assert {name for name, size in sizes.items() if size == 8_000} == {
            *law.PAST_LIMIT,
            *law.EARLY,
        } - {*properties.EVENT_CONTROLS}
        assert {law.DESIGNS[name].unit for name in properties.EVENT_CONTROLS} == {"events"}

    def test_a_twin_differs_from_its_design_in_its_width_alone(self) -> None:
        for name in (*law.PAIRED, *law.REPORTED):
            wide, narrow = law.DESIGNS[name], law.TWINS[f"{name}_twin"]
            for field, value in vars(wide).items():
                same = getattr(narrow, field) == value
                assert same or field in {"baseline", "varying", "columns"}, (name, field)
            assert narrow.columns <= max(4, wide.columns // 3)
            assert law.levels(narrow) == pytest.approx(law.levels(wide), abs=1e-12)


class TestTheLaws:
    @pytest.mark.parametrize(
        "name",
        [
            "ltmle_4k",
            "confounded_4k",
            "censored_4k",
            "bounded_4k",
            "ipsi_2k",
            "policies_2k",
            "shift_2k",
            "weighted_5k",
            "by_row_100",
            "whole_1900",
            "closing_240",
            "stratum_16k",
            "persistent_8k",
            "gformula_marker_8k",
            "gformula_2k",
            "msm_4k",
            "products_8k",
        ],
    )
    def test_the_draws_have_the_laws_means(self, name: str) -> None:
        """The weighted mean of each plan, with the law's own treatment probability."""
        design = law.DESIGNS[name]
        contrasts = [inverse_weighted(design, law.draw(design, seed)) for seed in range(60)]
        error = np.std(contrasts, ddof=1) / math.sqrt(len(contrasts))
        assert abs(np.mean(contrasts) - law.truth(design)) < 4.0 * error

    @pytest.mark.parametrize(
        "name",
        ["means_held_4k", "hazard_each_4k", "competing_4k", "early_horizon_4k", "continuation_8k"],
    )
    def test_the_event_times_have_the_laws_risks(self, name: str) -> None:
        """The risk among the followers of each static plan, weighted for censoring."""
        design = law.DESIGNS[name]
        contrasts = [event_contrast(design, law.draw(design, seed)) for seed in range(60)]
        error = np.std(contrasts, ddof=1) / math.sqrt(len(contrasts))
        assert abs(np.mean(contrasts) - law.truth(design)) < 4.0 * error


def treatments(design: law.Design, frame: pd.DataFrame) -> np.ndarray:
    names = ["A1"] if design.held else [f"A{t}" for t in range(1, design.visits + 1)]
    return frame[names].to_numpy()


def inverse_weighted(design: law.Design, frame: pd.DataFrame) -> float:
    """The contrast of a law whose outcome follows the last visit."""
    arms = treatments(design, frame)
    n, visits = arms.shape
    index = np.empty((n, visits))
    base = frame[[f"W{j}" for j in range(design.baseline)]].to_numpy()
    index[:, 0] = base.sum(axis=1) / math.sqrt(design.baseline)
    for t in range(1, visits):
        index[:, t] = index[:, 0]
        if design.varying:
            later = frame[[f"L{t + 1}_{j}" for j in range(design.varying)]].to_numpy()
            index[:, t] += later.sum(axis=1) / math.sqrt(design.varying)
    chance = 1.0 / (1.0 + np.exp(-design.confounding * index))

    def ratio(share: float | None, moved: bool) -> np.ndarray:
        """The density ratio of one plan at each visit."""
        if design.plans == "shift":
            # Doses above SHIFT have two sources below 1 - SHIFT, itself above it.
            low = arms < law.SHIFT
            top = arms > 1.0 - law.SHIFT
            return np.where(low, 0.0, np.where(top, 2.0, 1.0)) if moved else np.ones_like(arms)
        assert share is not None
        return np.where(arms == 1.0, share / chance, (1.0 - share) / (1.0 - chance))

    shares = {
        "static": (1.0, 0.0),
        "policy": (law.POLICY_SHARES["often"], law.POLICY_SHARES["seldom"]),
        "tilt": (law.ODDS / (1.0 + law.ODDS), 0.5),
        "shift": (None, None),
        # The slope over 0, 1, 1 and 2 treated visits is half the contrast of its ends.
        "msm": (1.0, 0.0),
    }[design.plans]
    mass = np.asarray(frame["weight"], dtype=float) if "weight" in frame else np.ones(n)
    seen = frame["Y"].notna().to_numpy()
    y = frame["Y"].fillna(0.0).to_numpy()
    means = []
    for share, moved in zip(shares, (True, False), strict=True):
        weight = mass * np.nan_to_num(ratio(share, moved)).prod(axis=1) * seen
        means.append(float(weight @ y / weight.sum()))
    contrast = means[0] - means[1]
    return contrast / 2.0 if design.plans == "msm" else contrast


def event_contrast(design: law.Design, frame: pd.DataFrame) -> float:
    """The difference in risk, as a product-limit over each arm's own hazards."""
    arms = treatments(design, frame)
    risks = []
    for arm in (1.0, 0.0):
        follows = np.ones(len(frame), dtype=bool)
        free, risk = 1.0, 0.0
        for t in range(1, (1 if design.early else design.visits) + 1):
            if t == 1 or not design.held:
                follows = follows & (arms[:, t - 1] == arm)
            here = follows & (frame[f"C{t}"] == 1.0).to_numpy() & frame[f"Y{t}"].notna().to_numpy()
            first = float((frame[f"Y{t}"][here] == 1.0).mean())
            other = (
                float((frame[f"D{t}"][here] == 1.0).mean())
                if design.outcome == "competing"
                else 0.0
            )
            risk += free * first
            free *= 1.0 - first - other
        risks.append(risk)
    return risks[0] - risks[1]


#: The designs whose units are fixed, or follow a binomial law that the test evaluates.
FIXED = ("ipsi_2k", "policies_2k", "shift_2k", "gformula_2k")
#: The followers of each static plan, with their probability.
BINOMIAL = {
    "ltmle_4k": (0.25, 2),
    "ltmle_16k": (0.25, 2),
    "msm_4k": (0.25, 4),
    "gcomp_2k": (0.25, 2),
    "steep_2k": (0.25, 2),
}


class TestTheWidths:
    @pytest.mark.parametrize("name", list(law.DESIGNS))
    def test_the_library_reads_the_declared_columns(
        self, name: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        design = law.DESIGNS[name]
        ratio, estimate = governing(name, 11, monkeypatch)
        if name in law.PAST_LIMIT:
            assert names_width(estimate)
            assert ratio.columns == design.columns
            # The control of events is past the limit on rows too, so its unit is part of it.
            assert ratio.unit == design.unit
        else:
            assert is_inside(estimate)
            assert name in law.EARLY or ratio.columns == design.columns
            assert name in law.EARLY or ratio.unit == design.unit

    def test_the_early_fit_is_past_at_its_last_visit(self) -> None:
        (name,) = law.EARLY
        design = law.EARLY[name]
        result = law.fit(design, law.draw(design, 11))
        assert is_inside(law.target(design, result))
        assert names_width(law.last(design, result))

    @pytest.mark.parametrize("name", FIXED)
    def test_a_fixed_design_sits_on_the_limit(self, name: str) -> None:
        design = law.AT_LIMIT[name]
        assert design.columns == design.rows * DESIGN_WIDTH_LIMIT

    @pytest.mark.parametrize("name", list(BINOMIAL))
    def test_a_plans_followers_allow_no_wider_design(self, name: str) -> None:
        """Every plan keeps its columns in 99.5% of draws, and one more column would not."""
        design = law.AT_LIMIT[name]
        share, plans = BINOMIAL[name]

        def misses(columns: int) -> float:
            least = math.ceil(columns / DESIGN_WIDTH_LIMIT - 1e-9)
            return plans * float(binom.cdf(least - 1, design.rows, share))

        assert misses(design.columns) <= 1.0 - INSIDE_SHARE < misses(design.columns + 1)

    def test_the_products_are_the_widest(self) -> None:
        design = law.AT_LIMIT["products_8k"]
        p = design.baseline
        assert design.columns == p + p * (p - 1) // 2
        least = (p + 1 + (p + 1) * p // 2) / DESIGN_WIDTH_LIMIT
        assert 4 * binom.cdf(least - 1, design.rows, 0.25) > 1.0 - INSIDE_SHARE

    def test_the_draws_keep_the_other_designs_inside(self) -> None:
        """The units that a draw alone gives, over a few draws of every design at the limit."""
        for name, design in law.AT_LIMIT.items():
            if name in {"early_node_9k", "gformula_marker_8k", "continuation_8k"}:
                continue  # Their governing regression reads fitted values.
            for seed in range(4):
                units = law.fewest_units(design, law.draw(design, 100 + seed))
                key = {
                    "plan_rows": "rows",
                    "risk_rows": "rows",
                    "plan_clusters": "clusters",
                    "plan_equal_clusters": "clusters",
                }.get(design.unit, design.unit)
                limit = CLUSTER_WIDTH_CAP if "equal" in design.unit else DESIGN_WIDTH_LIMIT
                assert design.columns <= limit * units[key] * 1.02, (name, units)


# ------------------------------------------------------------------------------ pass probability


@functools.cache
def share_passes(floor: float, replicates: int) -> int:
    """The least event count whose exact lower limit reaches ``floor``."""
    counts = np.arange(1, replicates + 1)
    lower = beta_quantile(0.5 - MARGINS.confidence_level / 2.0, counts, replicates - counts + 1)
    return int(counts[np.nonzero(lower >= floor)[0][0]])


def share_pass_probability(name: str, events: int, draws: int) -> float:
    """The predictive probability that a share cell passes, after ``events`` in ``draws``.

    The prior is Jeffreys', so a pilot without a miss still allows for one.
    """
    size = properties.replicates_of(name)
    least = share_passes(properties.SHARE_FLOOR, size)
    return float(betabinom.sf(least - 1, size, events + 0.5, draws - events + 0.5))


def narrow_pass_probability(name: str, ratio: float, draws: int) -> float:
    """The predictive probability that a control's interval ends below its ceiling."""
    run = 1.0 / (2.0 * properties.replicates_of(name))
    half = float(norm.ppf(0.5 + MARGINS.confidence_level / 2.0)) * ratio * math.sqrt(run)
    spread = ratio * math.sqrt(run + 1.0 / (2.0 * draws))
    return float(norm.cdf((properties.NARROW_CEILING[name] - half - ratio) / spread))


def gated_probabilities(summary: pd.DataFrame) -> dict[str, float]:
    """The pass probability of the calibration cells together, and of every other gated cell."""
    ratios = summary.loc[list(law.AT_LIMIT), "se_ratio"].to_numpy()
    draws = summary.loc[list(law.AT_LIMIT), "draws"].to_numpy()
    group = sizing.PilotGroup(ratios, np.diag(ratios**2 / (2.0 * draws)))
    tau = sizing.heterogeneity_bound([group])
    out = {
        "interval_calibration": sizing.pooled_pass_probability(
            [group],
            tau,
            # The smaller of the two sizes, which every cell reaches.
            lambda values: sizing.calibration_pass(MARGINS, properties.REPLICATES, values),
        )
    }
    for name in law.AT_LIMIT:
        n = int(summary.loc[name, "draws"])
        bias = abs(float(summary.loc[name, "bias_over_sd"])) + 2.0 / math.sqrt(n)
        out[f"bias/{name}"] = float(
            sizing.bias_equivalent_probability(MARGINS, bias, properties.REPLICATES)
        )
        inside = round((1.0 - float(summary.loc[name, "names_width"])) * n)
        out[f"inside/{name}"] = share_pass_probability(name, inside, n)
        if name in study.SUPPORTED:
            held = round(float(summary.loc[name, "supported"]) * n)
            out[f"supported/{name}"] = share_pass_probability(name, held, n)
    for name in law.PAST_LIMIT:
        out[f"narrow/{name}"] = narrow_pass_probability(
            name, float(summary.loc[name, "se_ratio"]), int(summary.loc[name, "draws"])
        )
        # A lost fit is a miss in the worst case.  Another test holds every completed fit.
        draws, lost = (int(summary.loc[name, column]) for column in ("draws", "failed"))
        out[f"names/{name}"] = share_pass_probability(name, draws, draws + lost)
    for name in law.EARLY:
        draws, lost = (int(summary.loc[name, column]) for column in ("draws", "failed"))
        out[f"early/{name}"] = share_pass_probability(name, draws, draws + lost)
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

    def test_the_draws_stay_inside_and_every_control_does_not(self, summary: pd.DataFrame) -> None:
        inside = 1.0 - summary.loc[list(law.AT_LIMIT), "names_width"]
        draws = summary.loc[list(law.AT_LIMIT), "draws"]
        # The declared share, less three standard errors of the pilot.
        floor = INSIDE_SHARE - 3.0 * np.sqrt(INSIDE_SHARE * (1.0 - INSIDE_SHARE) / draws)
        assert (inside >= floor).all(), inside[inside < floor]
        assert (summary.loc[list(law.PAST_LIMIT), "names_width"] == 1.0).all()
        assert (summary.loc[list(law.PAST_LIMIT), "supported"] == 0.0).all()
        assert (summary.loc[list(law.EARLY), "names_width"] == 0.0).all()
        assert (summary.loc[list(law.EARLY), "last_names_width"] == 1.0).all()

    def test_the_whole_study_passes(self, summary: pd.DataFrame) -> None:
        """The misses sum to at most a tenth, whatever the dependence between the cells."""
        chances = gated_probabilities(summary)
        misses = {name: 1.0 - chance for name, chance in chances.items() if chance < 1.0 - 1e-6}
        assert sum(misses.values()) + self.primary_miss() <= 1.0 - STUDY_PASS, misses

    @staticmethod
    def primary_miss() -> float:
        """The primary's miss probability at 93% coverage and a bias of a tenth of an SD."""
        replicates = study.PRIMARY_REPLICATES
        coverage = sizing.coverage_floor_pass_probability(MARGINS, replicates, 0.93)
        bias = float(sizing.bias_equivalent_probability(MARGINS, 0.1, replicates))
        return len(study.PRIMARY_ESTIMANDS) * (2.0 - coverage - bias)


class TestTheToleranceReading:
    def test_its_power(self) -> None:
        """The chance that a pair reads past the tolerance, by its true ratio."""
        z = float(norm.ppf(1.0 - (1.0 - properties.TOLERANCE_LEVEL) / (2 * len(law.PAIRED))))
        assert z == pytest.approx(3.29, abs=0.005)
        error = math.sqrt(1.0 / properties.PAIRED_REPLICATES)

        def past(true: float, tolerance: float = properties.TOLERANCE) -> float:
            return float(norm.cdf((tolerance - true * (1.0 + z * error)) / (true * error)))

        assert past(0.955) > 0.95
        assert 0.7 < past(0.96) < 0.85
        assert past(0.97) < 0.15
        assert past(0.98) < 0.001
        assert past(0.935, 0.96) > 0.95


# ---------------------------------------------------------------------------- the verdicts


def synthetic_rows(ratio: dict[str, float], bias: dict[str, float]) -> pd.DataFrame:
    """Rows of every declared cell: normal errors, at each design's SE ratio and bias."""
    replicates = 4_000
    frames = []
    for position, name in enumerate(law.DESIGNS):
        rng = np.random.default_rng([7, position])
        error = rng.normal(size=replicates)
        error = (error - error.mean()) / error.std(ddof=1) + bias.get(name, 0.0)
        scale = ratio.get(name, 0.85 if name in law.PAST_LIMIT else 1.0)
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
        for family, cell, role in properties._members(name):
            row = base.assign(property=family, cell=cell, role=role)
            if family in properties.label_cells(name):
                row["covered"] = 1
            frames.append(row)
    return pd.concat(frames, ignore_index=True).loc[:, list(REPLICATE_COLUMNS)]


@pytest.fixture(scope="module")
def judge() -> Any:
    """The summary of synthetic rows, by a mutation of the rows or of the declared ratios."""

    def read(
        *,
        ratio: dict[str, float] | None = None,
        bias: dict[str, float] | None = None,
        misses: dict[tuple[str, str], int] | None = None,
    ) -> pd.DataFrame:
        rows = synthetic_rows({"ltmle_audit": 0.6, **(ratio or {})}, bias or {})
        for (family, cell), count in (misses or {}).items():
            index = rows.index[(rows["property"] == family) & (rows["cell"] == cell)][:count]
            rows.loc[index, "covered"] = 0
        return properties.summarize_properties(rows)

    return read


def red(table: pd.DataFrame) -> set[tuple[str, str]]:
    return {
        (str(row["property"]), str(row["cell"]))
        for _, row in table.iterrows()
        if not bool(row["passed"])
    }


class TestTheVerdicts:
    def test_a_study_that_behaves_passes(self, judge: Any) -> None:
        table = judge()
        assert len(table) == sum(len(cells) for cells in study.PROPERTY_CELLS.values())
        assert red(table) == set()
        assert not properties.tolerance_reading(table)["past_tolerance"].any()

    def test_each_mutation_is_red_in_its_own_cell(self, judge: Any) -> None:
        table = judge(
            ratio={"ltmle_4k": 0.9, "sdr_fifth": 0.98, "ltmle_audit": 0.85, "steep_2k": 0.94},
            bias={"gcomp_2k": 0.4},
            misses={
                ("inside_limit", "closing_240"): 80,
                ("label_supported", "censored_4k"): 80,
                ("names_width", "uneven_wide"): 1,
                ("early_horizon", "early_horizon_4k"): 1,
            },
        )
        assert red(table) == {
            ("interval_calibration", "ltmle_4k__correctly_specified"),
            ("interval_calibration", "gcomp_2k__correctly_specified"),
            ("interval_calibration", "steep_2k__correctly_specified"),
            ("narrow_past_limit", "sdr_fifth"),
            ("narrow_past_limit", "ltmle_audit"),
            ("inside_limit", "closing_240"),
            ("label_supported", "censored_4k"),
            ("names_width", "uneven_wide"),
            ("early_horizon", "early_horizon_4k"),
        }

    def test_the_tolerance_is_read_beside_the_twin(self, judge: Any) -> None:
        """A loss that the twin shares cancels, and one that it does not is past the tolerance."""
        shared = {name: 0.93 for pair in ("uneven_8k",) for name in (pair, f"{pair}_twin")}
        table = judge(ratio={**shared, "whole_1900": 0.92, "steep_2k": 0.93, "persistent_8k": 0.8})
        reading = properties.tolerance_reading(table).set_index("design")
        assert set(reading.index) == {*law.PAIRED, *law.REPORTED}
        assert reading.loc["uneven_8k", "ratio"] == pytest.approx(1.0, abs=1e-9)
        assert reading.loc["whole_1900", "ratio"] == pytest.approx(0.92, abs=1e-9)
        assert set(reading.index[reading["past_tolerance"]]) == {"whole_1900"}
        assert math.isnan(reading.loc["persistent_8k", "tolerance"])

    def test_a_declared_rule_reads_every_gated_family(self) -> None:
        for family, cells in study.PROPERTY_CELLS.items():
            if family not in {"twin_ratio", "levels"}:
                assert cells
                assert property_failures.rule_for(family, properties) in properties.PROPERTY_RULES

    @pytest.mark.parametrize(
        ("lost", "misses", "holds"), [(10, 0, True), (60, 0, False), (0, 1, False)]
    )
    def test_a_lost_fit_is_a_miss_against_the_floor_alone(
        self, judge: Any, lost: int, misses: int, holds: bool
    ) -> None:
        """A few lost fits leave the control green, and one completed fit without the label none."""
        cell = ("names_width", "hazard_held_quarter")
        table = judge(misses={cell: misses})
        row = table.set_index(["property", "cell"], drop=False).loc[cell].copy()
        row["failed_replicates"] = lost
        context = property_failures.Context(study.STUDY, table.iloc[:0], table)
        rule = property_failures.rule_for(cell[0], properties)
        legs = [property_failures._worst(clause, context, row)[0] for clause in rule.clauses]
        assert all(leg.passed for leg in legs) is holds

    @pytest.mark.parametrize("name", ["censored_4k", "whole_200", "early_horizon_4k", "msm_4k"])
    def test_one_fit_fills_its_declared_cells(self, name: str) -> None:
        key = (name, 0, 8)
        rows = properties._fit_replication(key, properties._draw(key))
        assert [f"{row['property']}/{row['cell']}" for row in rows] == properties._cells_of(key)
        assert all(
            row["covered"] == 1 for row in rows if row["property"] in properties.label_cells(name)
        )
