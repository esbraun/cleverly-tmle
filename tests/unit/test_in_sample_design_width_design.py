"""The design of ``in-sample-design-width``, recomputed.

Every declared number of :mod:`tests.studies.canonical_in_sample_design_width` and
:mod:`tests.studies.in_sample_design_width_properties` is checked here: the truths, the width of
each design and that it is the widest its limit allows, the pilot's reading of every design
(``tests/studies/in_sample_design_width_pilot.csv``), and the probability that every gated cell
passes together when the estimator behaves as the pilot read it.
"""

from __future__ import annotations

import functools
import math
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
from scipy.special import expit
from scipy.stats import betabinom, binom, norm

from cleverly import _design_width, _support
from cleverly._design_width import DesignWidth, StudiedDesign, design_width
from cleverly._support_rows import (
    CLUSTER_WIDTH_CAP,
    DESIGN_WIDTH_LIMIT,
    LEARNED_RULE_DESIGN,
    STUDIED_DESIGNS,
)
from cleverly.utils.quantiles import beta_quantile
from tests.studies import _design_width_law as law
from tests.studies import canonical_in_sample_design_width as study
from tests.studies import in_sample_design_width_pilot as pilot
from tests.studies import in_sample_design_width_properties as properties
from tests.studies import repeated_sizing as sizing
from tests.studies.evidence import property_failures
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


@pytest.fixture
def widths(monkeypatch: pytest.MonkeyPatch) -> list[DesignWidth]:
    """The widths that the library reads, in order."""
    seen: list[DesignWidth] = []

    def logged(*args: Any, **kwargs: Any) -> DesignWidth | None:
        width = design_width(*args, **kwargs)
        if width is not None:
            seen.append(width)
        return width

    monkeypatch.setattr(_support, "design_width", logged)
    return seen


class TestTheDeclaration:
    def test_the_constants(self) -> None:
        assert (study.SEED, study.RESAMPLING_SEED, pilot.PILOT_SEED) == (
            20267752,
            20267753,
            20267751,
        )
        assert study.STUDY.publication_policy == "gated"
        assert study.STUDY.truth_varies_by_replicate
        assert (study.PRIMARY_N, study.PRIMARY_REPLICATES) == (1_000, 2_800)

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

    def test_every_design_has_its_own_stream(self) -> None:
        seeds = [properties.sample_seed(name, index) for name in law.DESIGNS for index in (0, 1)]
        assert len(set(seeds)) == 2 * len(law.DESIGNS)

    def test_the_rows_name_every_design_past_or_inside(self) -> None:
        assert not set(study.SUPPORTED) & {*study.UNBOUNDED, *study.SHARE_REPORTED}
        assert {*study.SUPPORTED, *study.UNBOUNDED, *study.SHARE_REPORTED} == set(law.AT_LIMIT)
        assert set(properties.NARROW_CEILING) == set(study.NARROW)


class TestTheLaws:
    def test_the_logistic_truth_is_the_integral(self) -> None:
        def arm(a: float) -> float:
            value, _ = quad(lambda z: expit(-0.5 + z + 0.6 * a) * norm.pdf(z), -12, 12)
            return float(value)

        assert law.arm_means("logistic") == pytest.approx((arm(0.0), arm(1.0)), abs=1e-10)

    @pytest.mark.parametrize(
        "name", ["ols_1k", "skedastic_4k", "confounded_4k", "missing_2k", "mechanism_4k"]
    )
    def test_the_draws_have_the_laws_means(self, name: str) -> None:
        """The inverse-probability mean of each arm, with the law's own treatment probability."""
        design = law.DESIGNS[name]
        contrasts = []
        for seed in range(120):
            frame = law.draw(design, seed)
            w = frame[law.covariate_names(design)].to_numpy()
            chance: Any = design.treated
            if design.law == "confounded":
                chance = expit(0.5 * w.sum(axis=1) / math.sqrt(design.covariates))
            elif design.law == "skedastic":
                chance = np.where(w[:, 0] > 1.0, 0.2, 0.5)
            a, y = frame["A"].to_numpy(), frame["Y"].to_numpy()
            score = np.where(a == 1, 1.0 / chance, -1.0 / (1.0 - chance)) * y
            contrasts.append(np.nanmean(score))
        error = np.std(contrasts, ddof=1) / math.sqrt(len(contrasts))
        assert abs(np.mean(contrasts) - law.truth(design)) < 4.0 * error

    @pytest.mark.parametrize("name", ["whole_200", "by_row_100", "site_100"])
    def test_the_clustered_draws(self, name: str) -> None:
        design = law.DESIGNS[name]
        contrasts = []
        for seed in range(150):
            frame = law.draw(design, seed)
            arms = frame.groupby("A")["Y"].mean()
            contrasts.append(arms[1] - arms[0])
            assert law.shares_vary(frame) is (name == "whole_200") or name == "by_row_100"
            assert (frame.groupby("cluster")["W0"].nunique() == 1).all()
        error = np.std(contrasts, ddof=1) / math.sqrt(len(contrasts))
        assert abs(np.mean(contrasts) - law.truth(design)) < 4.0 * error

    def test_the_learned_rules_truth_is_the_fits_own_rule(self) -> None:
        design = law.DESIGNS["learned_rule"]
        frame = law.draw(design, 5)
        x = np.column_stack([frame["A"], frame[law.covariate_names(design)]])
        model = law.outcome_learner(design).fit(x, frame["Y"].to_numpy())
        w = np.random.default_rng(6).normal(size=(400_000, design.covariates))
        one = model.predict_proba(np.column_stack([np.ones(len(w)), w]))[:, 1]
        zero = model.predict_proba(np.column_stack([np.zeros(len(w)), w]))[:, 1]
        value = law.blip_mean((one > zero).astype(float), w[:, 0]).mean()
        assert law.replicate_truth(design, frame) == pytest.approx(value, abs=2e-3)


def at_least(name: str) -> float:
    """The least units at which a design's columns stay inside the limit of .02."""
    return law.DESIGNS[name].columns / DESIGN_WIDTH_LIMIT


#: The unit of the governing ratio, where it is not the rows of the regression. A registered cell
#: answers for the clusters of ``whole_40`` and ``whole_80``, so their events are the closest limit.
UNITS = {
    "by_arm_2k": "arm_rows",
    "quadratic_4k": "arm_rows",
    "products_4k": "arm_rows",
    "rare_products": "arm_rows",
    "whole_200": "clusters",
    "whole_80": "events",
    "whole_40": "events",
    "whole_60": "clusters",
    "by_row_100": "equal_clusters",
    "site_100": "equal_clusters",
    "learned_rule": "learned_rule",
}


class TestTheWidths:
    @pytest.mark.parametrize("name", list(law.DESIGNS))
    def test_the_library_reads_the_declared_columns(
        self, name: str, widths: list[DesignWidth]
    ) -> None:
        design = law.DESIGNS[name]
        law.fit(design, law.draw(design, 11))
        assert widths, name
        assert {width.past for width in widths} == {name not in law.AT_LIMIT}
        assert {width.columns for width in widths} == {design.columns}
        assert {width.unit for width in widths} == {UNITS.get(name, "rows")}

    @pytest.mark.parametrize(
        "name",
        [
            name
            for name, design in law.AT_LIMIT.items()
            if design.columns == design.units * DESIGN_WIDTH_LIMIT
        ],
    )
    def test_a_fixed_design_sits_on_the_limit(self, name: str) -> None:
        design = law.AT_LIMIT[name]
        assert design.columns == design.covariates + 1
        assert (design.columns + 1) / design.units > DESIGN_WIDTH_LIMIT

    def test_which_designs_sit_on_a_limit(self) -> None:
        """Every design is on its limit, or has random units, or is a named exception."""
        on_limit = {
            name
            for name, design in law.AT_LIMIT.items()
            if design.columns == design.units * DESIGN_WIDTH_LIMIT
        }
        clustered = {
            name
            for name in ("by_row_100", "site_100")
            if law.AT_LIMIT[name].columns == law.AT_LIMIT[name].units * CLUSTER_WIDTH_CAP
        }
        random = {"weighted_2k", "missing_2k", "by_arm_2k", "products_4k"}
        # Seven covariates give 35 columns within an arm of about 2,000 rows, and eight give 44.
        # The mechanism is not counted, the narrow designs are controls, and ``whole_40`` and
        # ``whole_80`` are the studied pair.
        named = {
            "quadratic_4k",
            "mechanism_4k",
            "narrow_ols_1k",
            "narrow_logistic_1k",
            "whole_40",
            "whole_80",
        }
        assert clustered == {"by_row_100", "site_100"}
        assert on_limit | clustered | random | named == set(law.AT_LIMIT)
        assert on_limit.isdisjoint(random | named)

    def test_the_quadratic_basis_is_the_widest(self) -> None:
        def inside(covariates: int) -> float:
            columns = covariates + covariates * (covariates + 1) // 2
            return smallest_arm_at_least(4_000, 0.5, columns / DESIGN_WIDTH_LIMIT)

        assert inside(7) > INSIDE_SHARE > inside(8)

    def test_a_random_design_is_the_widest_that_keeps_its_draws(self) -> None:
        assert min(random_inside_shares().values()) >= INSIDE_SHARE
        assert max(random_inside_shares(extra=1).values()) < INSIDE_SHARE

    def test_the_studied_pair_is_the_40_cluster_cell(self) -> None:
        design = law.AT_LIMIT["whole_40"]
        pair = StudiedDesign(design.columns, design.units, "clusters")
        assert pair in STUDIED_DESIGNS["T11.in_sample"]
        assert design.columns / design.units > DESIGN_WIDTH_LIMIT

    # ``T12`` takes its pair from ``in-sample-design-width-clusters``, whose design test checks it.
    @pytest.mark.parametrize(("name", "row"), [("whole_40", "T11.in_sample"), ("whole_80", "T12")])
    def test_each_row_with_the_pair_has_a_cell_that_reads_it(self, name: str, row: str) -> None:
        design = law.AT_LIMIT[name]
        for seed in range(6):
            assert law.fit(design, law.draw(design, seed))["ate"].support.row == row
        assert design.columns / design.units > DESIGN_WIDTH_LIMIT

    def test_an_unread_width_is_not_inside(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def unreadable(*args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("no width")

        monkeypatch.setattr(_design_width, "design_columns", unreadable)
        design = law.AT_LIMIT["narrow_ols_1k"]
        frame = law.draw(design, 1)
        estimate = law.fit(design, frame)["ate"]
        assert not law.names_width(estimate)
        assert not law.is_inside(estimate)
        rows = properties._fit_replication(("narrow_ols_1k", 0, properties.REPLICATES), frame)
        events = {row["property"]: row["covered"] for row in rows}
        assert events["inside_limit"] == 0

    def test_the_learned_rule_is_past_its_studies(self) -> None:
        design = law.PAST_LIMIT["learned_rule"]
        columns, rows = LEARNED_RULE_DESIGN
        assert design.columns > columns
        assert design.units == rows
        # The ordinary limit would let it through.
        assert design.columns / design.units < DESIGN_WIDTH_LIMIT


def smallest_arm_at_least(rows: int, treated: float, units: float) -> float:
    """The probability that both arms of a randomized draw hold at least ``units`` rows."""
    least = math.ceil(units - 1e-9)
    return float(binom.cdf(rows - least, rows, treated) - binom.cdf(least - 1, rows, treated))


@functools.cache
def random_inside_shares(extra: int = 0) -> dict[str, float]:
    """The share of draws inside the limit where a design's units are random.

    ``extra`` widens each design by that many columns.  The weighted share is a simulation of the
    Kish size; the others are exact.
    """

    def units(name: str) -> float:
        return at_least(name) + extra / DESIGN_WIDTH_LIMIT

    rng = np.random.default_rng(8)
    weights = np.exp(law.LOG_WEIGHT_SD * rng.normal(size=(20_000, 2_000)).astype(np.float32))
    kish = weights.sum(axis=1) ** 2 / (weights**2).sum(axis=1)
    return {
        "weighted_2k": float((kish >= units("weighted_2k")).mean()),
        "missing_2k": float(binom.sf(units("missing_2k") - 0.5, 2_000, law.OBSERVED)),
        "by_arm_2k": smallest_arm_at_least(2_000, 0.5, units("by_arm_2k")),
        "products_4k": smallest_arm_at_least(4_000, 0.1, units("products_4k")),
    }


# ------------------------------------------------------------------------------ pass probability


def share_passes(floor: float, replicates: int) -> int:
    """The least event count whose exact lower limit reaches ``floor``."""
    counts = np.arange(1, replicates + 1)
    lower = beta_quantile(0.5 - MARGINS.confidence_level / 2.0, counts, replicates - counts + 1)
    return int(counts[np.nonzero(lower >= floor)[0][0]])


def share_pass_probability(events: int, draws: int) -> float:
    """The predictive probability that a share cell passes, after ``events`` in ``draws``.

    The prior is Jeffreys', so a pilot without a miss still allows for one.
    """
    least = share_passes(properties.SHARE_FLOOR, properties.REPLICATES)
    return float(betabinom.sf(least - 1, properties.REPLICATES, events + 0.5, draws - events + 0.5))


def known_share_pass_probability(share: float) -> float:
    """The probability that a share cell passes when the true share is ``share``."""
    least = share_passes(properties.SHARE_FLOOR, properties.REPLICATES)
    return float(binom.sf(least - 1, properties.REPLICATES, share))


def predictive_spread(ratio: float, draws: int) -> tuple[float, float]:
    """The predictive SD of the declared run's SE ratio, and the half-width of its interval."""
    run = 1.0 / (2.0 * properties.CONTROL_REPLICATES)
    half = float(norm.ppf(0.5 + MARGINS.confidence_level / 2.0)) * ratio * math.sqrt(run)
    return ratio * math.sqrt(run + 1.0 / (2.0 * draws)), half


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
            lambda values: sizing.calibration_pass(MARGINS, properties.REPLICATES, values),
        )
    }
    for name in law.AT_LIMIT:
        bias = abs(float(summary.loc[name, "bias_over_sd"]))
        reach = 1.0 / math.sqrt(int(summary.loc[name, "draws"]))
        out[f"bias/{name}"] = float(
            sizing.bias_equivalent_probability(MARGINS, bias + 2.0 * reach, properties.REPLICATES)
        )
    for name, ceiling in properties.NARROW_CEILING.items():
        ratio = float(summary.loc[name, "se_ratio"])
        spread, half = predictive_spread(ratio, int(summary.loc[name, "draws"]))
        out[f"narrow/{name}"] = float(norm.cdf((ceiling - half - ratio) / spread))
    out["learned_rule_bias"] = sizing.bias_discriminated_probability(
        MARGINS,
        float(summary.loc["learned_rule", "bias_over_sd"])
        - 3.0 / math.sqrt(float(summary.loc["learned_rule", "draws"])),
        properties.CONTROL_REPLICATES,
    )
    # Where the units are random, the width alone moves the label, and its share is computed.
    shares = random_inside_shares()
    for name, share in shares.items():
        out[f"inside/{name}"] = known_share_pass_probability(share)
        out[f"supported/{name}"] = known_share_pass_probability(share)
    for name in law.AT_LIMIT:
        if name in shares:
            continue
        n = int(summary.loc[name, "draws"])
        inside = round((1.0 - float(summary.loc[name, "names_width"])) * n)
        out[f"inside/{name}"] = share_pass_probability(inside, n)
        if name in study.SUPPORTED:
            held = round(float(summary.loc[name, "supported"]) * n)
            out[f"supported/{name}"] = share_pass_probability(held, n)
    return out


class TestThePilot:
    def test_it_read_every_design(self, summary: pd.DataFrame) -> None:
        assert list(summary.index) == list(law.DESIGNS)
        assert (summary["draws"] >= 2_000).all()

    def test_no_gated_design_departs_from_its_band(self, summary: pd.DataFrame) -> None:
        gated = summary.loc[list(law.AT_LIMIT)]
        assert gated["se_ratio"].between(0.95, 1.05).all()
        assert gated["coverage"].between(0.935, 0.965).all()
        assert (gated["bias_over_sd"].abs() < 0.12).all()

    @pytest.mark.parametrize("name", ["weighted_2k", "missing_2k", "by_arm_2k", "products_4k"])
    def test_the_width_alone_moves_a_random_designs_label(
        self, summary: pd.DataFrame, name: str
    ) -> None:
        row = summary.loc[name]
        assert row["supported"] + row["names_width"] >= 0.9995
        misses = round(float(row["names_width"]) * int(row["draws"]))
        assert binom.sf(misses - 1, int(row["draws"]), 1 - random_inside_shares()[name]) > 0.001

    def test_every_control_names_the_width(self, summary: pd.DataFrame) -> None:
        past = [*law.PAST_LIMIT, *law.PENALTY]
        assert (summary.loc[past, "names_width"] == 1.0).all()
        assert (summary.loc[past, "supported"] == 0.0).all()

    def test_the_whole_study_passes(self, summary: pd.DataFrame) -> None:
        """The misses sum to at most a tenth, whatever the dependence between the cells."""
        chances = gated_probabilities(summary)
        misses = {name: 1.0 - chance for name, chance in chances.items()}
        assert sum(misses.values()) + self.primary_miss() <= 1.0 - STUDY_PASS, misses

    @staticmethod
    def primary_miss() -> float:
        """The primary's miss probability at 93% coverage and a bias of a tenth of an SD."""
        replicates = study.PRIMARY_REPLICATES
        coverage = sizing.coverage_floor_pass_probability(MARGINS, replicates, 0.93)
        bias = float(sizing.bias_equivalent_probability(MARGINS, 0.1, replicates))
        return len(study.PRIMARY_ESTIMANDS) * (2.0 - coverage - bias)

    def test_each_calibration_cell_passes_on_its_own_reading(self, summary: pd.DataFrame) -> None:
        """No cell borrows from another here: the joint of each cell's own predictive chance."""
        joint = 1.0
        for name in law.AT_LIMIT:
            ratio, draws = float(summary.loc[name, "se_ratio"]), int(summary.loc[name, "draws"])
            nodes, weights = np.polynomial.hermite_e.hermegauss(40)
            values = ratio * (1.0 + nodes / math.sqrt(2.0 * draws))
            passes = sizing.calibration_pass(MARGINS, properties.REPLICATES, values)
            joint *= float(weights @ passes / weights.sum())
        assert joint >= STUDY_PASS, joint

    def test_a_share_of_one_is_every_draw(self) -> None:
        size = properties.CONTROL_REPLICATES
        assert share_passes(properties.EVERY_DRAW, size) == size


# ---------------------------------------------------------------------------- the verdicts


def synthetic_rows(ratio: dict[str, float], bias: dict[str, float]) -> pd.DataFrame:
    """Rows of every declared cell: normal errors, at each design's SE ratio and bias."""
    replicates = 4_000
    frames = []
    for name in law.DESIGNS:
        rng = np.random.default_rng([7, list(law.DESIGNS).index(name)])
        error = rng.normal(size=replicates) + bias.get(name, 0.0)
        half = float(norm.ppf(0.975)) * ratio.get(name, 1.0)
        family, cell, role = properties.interval_cell(name)
        base = pd.DataFrame(
            {
                "property": family,
                "cell": cell,
                "role": role,
                "replicate": np.arange(replicates),
                "n": law.DESIGNS[name].rows,
                "requested_replicates": replicates,
                "failed_replicates": 0,
                "truth": 0.0,
                "estimate": error,
                "std_error": ratio.get(name, 1.0),
                "covered": (np.abs(error) <= half).astype(int),
                "rejected": (np.abs(error) > half).astype(int),
            }
        )
        frames.append(base)
        for kind, its_role in properties.label_cells(name):
            frames.append(base.assign(property=kind, cell=name, role=its_role, covered=1))
        for mean in properties.arm_mean_cells(name):
            frames.append(base.assign(property="arm_means", cell=mean, role="diagnostic"))
    return pd.concat(frames, ignore_index=True).loc[:, list(REPLICATE_COLUMNS)]


GOOD_RATIO = {
    "ols_tenth": 0.9,
    "logistic_tenth": 0.9,
    "ols_quarter": 0.75,
    "logistic_quarter": 0.75,
    "rare_products": 0.82,
    "whole_60": 0.82,
}


@pytest.fixture(scope="module")
def verdicts() -> Any:
    """The verdicts of synthetic rows, by a mutation of the rows or of the declared ratios."""
    # One miss is a red cell only at the declared size, so the synthetic size lowers the floor.
    patch = pytest.MonkeyPatch()
    patch.setattr(properties, "EVERY_DRAW", 0.998)

    def judge(
        *,
        ratio: dict[str, float] | None = None,
        bias: dict[str, float] | None = None,
        misses: dict[tuple[str, str], int] | None = None,
    ) -> dict[tuple[str, str], bool]:
        rows = synthetic_rows(
            {**GOOD_RATIO, **(ratio or {})}, {"learned_rule": 1.0, **(bias or {})}
        )
        for (family, cell), count in (misses or {}).items():
            index = rows.index[(rows["property"] == family) & (rows["cell"] == cell)][:count]
            rows.loc[index, "covered"] = 0
        table = properties.summarize_properties(rows)
        return {
            (str(row["property"]), str(row["cell"])): bool(row["passed"])
            for _, row in table.iterrows()
        }

    yield judge
    patch.undo()


class TestTheVerdicts:
    def test_a_study_that_behaves_passes(self, verdicts: Any) -> None:
        read = verdicts()
        assert len(read) == sum(len(cells) for cells in study.PROPERTY_CELLS.values())
        assert all(read.values()), [cell for cell, passed in read.items() if not passed]

    def test_each_mutation_is_red_in_its_own_cell(self, verdicts: Any) -> None:
        read = verdicts(
            ratio={"ols_1k": 0.9, "ols_tenth": 0.98, "whole_60": 0.96},
            bias={"logistic_4k": 0.4, "learned_rule": -1.0},
            misses={
                ("label_supported", "logistic_8k"): 80,
                ("label_supported", "whole_40"): 400,
                ("inside_limit", "missing_2k"): 80,
                ("names_width", "rare_products"): 12,
            },
        )
        assert {cell for cell, passed in read.items() if not passed} == {
            ("interval_calibration", "ols_1k__correctly_specified"),
            ("interval_calibration", "logistic_4k__correctly_specified"),
            ("narrow_past_limit", "ols_tenth"),
            ("narrow_past_limit", "whole_60"),
            ("learned_rule_bias", "learned_rule"),
            ("label_supported", "logistic_8k"),
            ("inside_limit", "missing_2k"),
            ("names_width", "rare_products"),
        }

    def test_a_declared_rule_reads_every_gated_family(self) -> None:
        for family, cells in study.PROPERTY_CELLS.items():
            if family not in {"arm_means", "penalty_contrast"}:
                assert cells
                assert property_failures.rule_for(family, properties) in properties.PROPERTY_RULES

    def test_one_fit_fills_its_declared_cells(self) -> None:
        for name in ("whole_40", "learned_rule", "narrow_ols_1k"):
            key = (name, 0, 8)
            rows = properties._fit_replication(key, properties._draw(key))
            assert [f"{row['property']}/{row['cell']}" for row in rows] == properties._cells_of(key)
