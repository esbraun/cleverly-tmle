"""The ``dose-response-near-floor`` declaration: pairs, truths, oracles, sizes and rules.

The heavy law's truths are recomputed by adaptive quadrature, the oracle hazards against the
law's bin masses, the pass probability of the gates against the committed pilot counts, and the
verdict, table and reading rules on built rows.  The last class reads the committed run.
"""

from __future__ import annotations

import io
import itertools
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import integrate
from scipy.special import expit
from scipy.stats import betabinom, norm

from cleverly.dose_response import DEFAULT_SUPPORT_FLOOR, equivalent_kernel
from cleverly.estimators import dose_response as engine
from tests.studies import dose_response_law as law
from tests.studies import dose_response_near_floor as study
from tests.studies import dose_response_near_floor_properties as properties
from tests.studies import repeated_sizing as sizing
from tests.studies.evidence.inference import clopper_pearson
from tests.studies.evidence.manifest import read_rows

pytestmark = pytest.mark.xdist_group("dose_response_near_floor_design")

MARGINS = study.STUDY.margins
#: The declared least probability that every gate and control passes.
JOINT_FLOOR = 0.90
#: Bounds on the absolute standardized bias and the SE ratio at the four binary pairs.  The pilot's
#: 60,000 draws read ratios of 0.970 to 0.999, and 8,000 draws of its simulation a bias of at most
#: 0.0094.
PILOT_BIAS = 0.02
PILOT_SE_RATIO = (0.96, 1.03)


def _limits(hits: int, trials: int) -> tuple[float, float]:
    interval = clopper_pearson(hits, trials, confidence_level=MARGINS.confidence_level)
    return interval.low, interval.high


def _least_hits(trials: int, floor: float) -> int:
    """The fewest hits whose exact interval has its lower end at or above ``floor``."""
    low, high = int(floor * trials), trials
    while low < high:
        middle = (low + high) // 2
        if _limits(middle, trials)[0] >= floor:
            high = middle
        else:
            low = middle + 1
    return low


def _most_hits(trials: int, ceiling: float) -> int:
    """The most hits whose exact interval has its upper end below ``ceiling``."""
    low, high = 0, int(ceiling * trials)
    while low < high:
        middle = (low + high + 1) // 2
        if _limits(middle, trials)[1] < ceiling:
            low = middle
        else:
            high = middle - 1
    return low


def _predictive(hits: int, draws: int, trials: int) -> object:
    """The predictive hit count of ``trials`` draws, over a Jeffreys posterior of the pilot."""
    return betabinom(trials, hits + 0.5, draws - hits + 0.5)


class TestTheDeclaration:
    def test_the_label_names_the_pairs_size_and_configurations_the_study_gates(self) -> None:
        assert study.STUDY.slug == engine.DOSE_RESPONSE_NEAR_FLOOR_STUDY
        assert study.PAIRS == engine.DOSE_RESPONSE_NEAR_FLOOR_PAIRS
        assert study.CURVE.kernel == engine.DOSE_RESPONSE_KERNEL
        gated = {name: arm for name, arm in study.ARMS.items() if arm.gated}
        assert {arm.n for arm in gated.values()} == {engine.DOSE_RESPONSE_NEAR_FLOOR_ROWS}
        measured = {
            (
                "continuous" if arm.gaussian else "binary",
                "linear" if arm.gaussian else "logistic",
                arm.stratum is not None,
            )
            for arm in gated.values()
        }
        assert measured == engine.DOSE_RESPONSE_NEAR_FLOOR_MEASURED

    def test_the_gated_pairs_sit_just_above_the_floor(self) -> None:
        for h, a0 in study.PAIRS:
            kish = law.expected_kish(h, a0, study.PRIMARY_N)
            assert DEFAULT_SUPPORT_FLOOR < kish == pytest.approx(73.5, abs=1.0)

    def test_the_cells_are_the_ones_a_fit_fills(self) -> None:
        filled = {
            full
            for name in study.ARMS
            for full in properties._cells_of((name, 0, 1))  # one key per arm
        }
        declared = {f"{f}/{cell}" for f, cells in study.PROPERTY_CELLS.items() for cell in cells}
        assert filled == declared
        assert len(study.GATED_CELLS) == 8
        assert len(study.CONTROL_CELLS) == 10
        assert len(study.REPORTED_CELLS) == 7
        assert len(properties.declared_truths()) == 25
        assert len(properties._keys(None)) == sum(arm.draws for arm in study.ARMS.values())

    def test_no_gaussian_outcome_leaves_its_declared_range(self) -> None:
        # P(|Y| > 15) by a tensor rule over W and the dose noise, times the run's Gaussian rows.
        w_nodes, w_mass = law._w_rule()
        e_nodes, e_mass = np.polynomial.hermite_e.hermegauss(40)
        e_mass = e_mass / e_mass.sum()
        dose = law.dose_mean(w_nodes)[:, None] + law.SIGMA * e_nodes[None, :]
        mean = law.f(dose) + law.c(dose) * law.index(w_nodes)[:, None]
        low, high = study.Q_BOUNDS
        outside = float(w_mass @ ((norm.sf(high - mean) + norm.cdf(low - mean)) @ e_mass))
        arm = study.ARMS[study.GAUSSIAN]
        assert outside * arm.n * arm.draws < 1e-9


class TestTheTruths:
    @pytest.mark.parametrize("pair", study.HEAVY_PAIRS)
    def test_the_heavy_truths_are_a_second_quadratures(self, pair: study.Pair) -> None:
        h, a0 = pair
        lower, upper = study.HEAVY_SUPPORT

        def integrand(a: float, z: float, w2: float) -> float:
            weight = float(equivalent_kernel(np.array([a]), a0, h, study.HEAVY_SUPPORT)[0])
            logit = -0.5 + 0.6 * np.sin(a) + 0.5 * z - 0.4 * w2
            return weight * float(expit(logit)) * float(norm.pdf(z))

        edges = sorted({lower, upper, *(x for x in (a0 - h, a0 + h) if lower < x < upper)})
        total = 0.0
        for w2, mass in ((0.0, 0.6), (1.0, 0.4)):
            for left, right in itertools.pairwise(edges):
                value = integrate.dblquad(
                    lambda a, z, w2=w2: integrand(a, z, w2),
                    -9.0,
                    9.0,
                    left,
                    right,
                    epsabs=1e-9,
                    epsrel=1e-9,
                )[0]
                total += mass * value
        assert study.heavy_smoothed(h, a0) == pytest.approx(total, abs=1e-7)

    def test_the_heavy_truth_is_the_samplers(self) -> None:
        # The truth and the sampler share no code with the check: a kernel-weighted mean of the
        # outcome over the known density, on 400,000 rows.
        h, a0 = study.HEAVY_PAIRS[1]
        frame = study.heavy_sample(400_000, 11)
        mean = 2.5 + 0.6 * frame["W1"] - 0.5 * frame["W2"]
        weight = equivalent_kernel(frame["A"].to_numpy(), a0, h, study.HEAVY_SUPPORT)
        residual = frame["Y"] - expit(
            -0.5 + 0.6 * np.sin(frame["A"]) + 0.5 * frame["W1"] - 0.4 * frame["W2"]
        )
        assert abs(float(residual.mean())) < 4.0 * float(residual.std()) / np.sqrt(len(frame))
        term = (weight / norm.pdf(frame["A"] - mean) * frame["Y"]).clip(-50, 50)
        # The tail makes the weighted mean noisy; the clip moves it by far less than this.
        assert float(term.mean()) == pytest.approx(study.heavy_smoothed(h, a0), abs=0.03)

    @pytest.mark.parametrize("arm", [study.BINARY, study.HEAVY])
    def test_the_oracle_hazards_multiply_to_the_laws_bin_masses(self, arm: str) -> None:
        declared = study.ARMS[arm]
        frame = declared.sample(5).head(40)
        w = frame[list(declared.covariates)].to_numpy(dtype=float)
        edges = np.linspace(-2.0, 7.0, 13)
        heavy = arm == study.HEAVY
        mean, sigma = (
            (2.5 + 0.6 * w[:, 0] - 0.5 * w[:, 1], 1.0) if heavy else (law.dose_mean(w), law.SIGMA)
        )
        oracle = study.OracleHazard(
            edges,
            w.shape[1],
            study.heavy_dose_mean if heavy else law.dose_mean,
            sigma,
        ).fit(None, None)
        survival = np.ones(len(w))
        for k in range(len(edges) - 1):
            hazard = oracle.predict_proba(np.column_stack([w, np.full(len(w), k)]))[:, 1]
            low = -np.inf if k == 0 else edges[k]
            mass = norm.cdf((edges[k + 1] - mean) / sigma) - norm.cdf((low - mean) / sigma)
            np.testing.assert_allclose(survival * hazard, mass, atol=1e-12)
            survival = survival * (1.0 - hazard)


class TestTheSize:
    def test_every_gate_and_control_passes_together_with_the_declared_probability(self) -> None:
        misses: dict[str, float] = {}
        for cell in study.GATED_CELLS:
            draws, shipped, wald = study.PILOT[cell]
            trials = study.ARMS[cell.split("__")[0]].draws
            need = _least_hits(trials, study.COVERAGE_FLOOR)
            misses[cell] = float(_predictive(shipped, draws, trials).cdf(need - 1))
            control = f"{cell}__{study.WALD_CONTROL}"
            if control in study.CONTROL_CELLS:
                most = _most_hits(trials, study.CONTROL_CEILING)
                misses[control] = float(_predictive(wald, draws, trials).sf(most))
        # The binding cell, and the size of the whole miss.
        assert max(misses, key=lambda cell: misses[cell]) == "binary__h1_a4_9"
        assert misses["binary__h1_a4_9"] == pytest.approx(0.0152, abs=1e-3)
        # The primary scenario: the default 0.90 floor, the bias margin and the SE screen.
        for pair in study.PAIRS:
            cell = study.cell_name(study.BINARY, pair)
            draws, shipped, _ = study.PILOT[cell]
            need = _least_hits(study.PRIMARY_REPLICATES, MARGINS.coverage_floor)
            floor = float(_predictive(shipped, draws, study.PRIMARY_REPLICATES).cdf(need - 1))
            bias = sizing.bias_equivalent_probability(MARGINS, PILOT_BIAS, study.PRIMARY_REPLICATES)
            misses[f"primary {cell}"] = floor + 1.0 - float(bias)
        low, high = MARGINS.se_ratio_sanity
        assert low + 0.1 < PILOT_SE_RATIO[0] < PILOT_SE_RATIO[1] < high - 0.1
        joint = 1.0 - sum(misses.values())
        assert joint >= JOINT_FLOOR
        assert joint == pytest.approx(0.985, abs=0.005)

    def test_the_gate_rejects_every_binary_wald_reading(self) -> None:
        # At the pilot's Wald coverage the shipped floor would pass with probability below 0.02.
        for pair in study.PAIRS:
            draws, _, wald = study.PILOT[study.cell_name(study.BINARY, pair)]
            trials = study.ARMS[study.BINARY].draws
            need = _least_hits(trials, study.COVERAGE_FLOOR)
            assert float(_predictive(wald, draws, trials).sf(need - 1)) < 0.02

    def test_a_control_below_its_ceiling_fails_the_floor(self) -> None:
        for arm in study.ARMS.values():
            if arm.gated:
                most = _most_hits(arm.draws, study.CONTROL_CEILING)
                assert _limits(most, arm.draws)[0] < study.COVERAGE_FLOOR


# ------------------------------------------------------------------------------- the row path


def _built(coverage: dict[str, float], trials: int = 32_000) -> pd.DataFrame:
    """Rows of every cell with the given share of hits, 0.952 when unnamed."""
    rows = []
    for family, cells in study.PROPERTY_CELLS.items():
        for cell in cells:
            control = cell in study.CONTROL_CELLS
            role = "control" if control else "positive"
            share = coverage.get(cell, 0.93 if control else 0.952)
            hits = round(share * trials)
            covered = (np.arange(trials) < hits).astype(int)
            rows.append(
                pd.DataFrame(
                    {
                        "property": family,
                        "cell": cell,
                        "role": role if family != study.REPORTED_FAMILY else "diagnostic",
                        "replicate": np.arange(trials),
                        "n": 2_000,
                        "requested_replicates": trials,
                        "failed_replicates": 0,
                        "truth": 0.3,
                        "estimate": 0.3
                        + 0.05
                        * np.where(covered == 1, 0.5, 5.0)
                        * np.where(np.arange(trials) % 2, 1.0, -1.0),
                        "std_error": 0.05,
                        "covered": covered,
                        "rejected": 1,
                        "df": 40.0,
                        "acceleration": 0.0,
                        "below_floor": (np.arange(trials) % 10 == 0).astype(int),
                        "past_band": 0,
                        "outcome_error": 0.02,
                        "log_density_error": 0.1,
                    }
                )
            )
    return pd.concat(rows, ignore_index=True)


class TestTheRules:
    def test_a_pair_below_the_floor_and_a_control_above_the_ceiling_are_red(self) -> None:
        pair = "binary__h1_a4_9"
        control = f"binary__h1_a0_1__{study.WALD_CONTROL}"
        summary = properties.summarize_properties(
            _built({pair: 0.9425, control: 0.9425}, trials=8_000)
        ).set_index("cell")
        assert not summary.loc[pair, "passed"]
        assert not summary.loc[control, "passed"]
        gated = [*study.GATED_CELLS, *study.CONTROL_CELLS]
        others = [cell for cell in gated if cell not in (pair, control)]
        assert summary.loc[others, "passed"].all()
        binary = [cell for cell in gated if cell.startswith("binary__")]
        assert not summary.loc[binary, "property_passed"].any()
        # The other gated arm keeps its own joint verdict.
        assert summary.loc[[cell for cell in gated if cell not in binary], "property_passed"].all()

    def test_a_descriptive_pair_is_never_red(self) -> None:
        rows = _built(dict.fromkeys(study.REPORTED_CELLS, 0.5), trials=8_000)
        summary = properties.summarize_properties(rows).set_index("cell")
        assert summary.loc[list(study.REPORTED_CELLS), "passed"].all()
        assert summary["property_passed"].all()

    def test_the_table_reads_the_gate_the_alarm_and_the_miss_sides(self) -> None:
        shares = {"binary__h1_a4_9": 0.9445, "binary__h0_5_a4_75": 0.93}
        table = properties.interval_table(_built(shares)).set_index(["arm", "bandwidth", "dose"])
        assert table.loc[("binary", 1.0, 0.1), "reading"] == "repaired"
        assert table.loc[("gaussian", 1.0, 0.1), "reading"] == "above the floor"
        improved = table.loc[("binary", 1.0, 4.9)]
        assert improved["reading"] == "above the floor, still below nominal"
        assert bool(improved["alarm"])
        assert table.loc[("binary", 0.5, 4.75), "reading"] == "not repaired"
        assert set(table.loc[["sieve", "strata", "heavy"], "reading"]) == {""}
        misses = table["truth_above"] + table["truth_below"]
        np.testing.assert_allclose(misses, 1.0 - table["coverage"], atol=1e-12)
        assert (table["supported_replicates"] == 28_800).all()

    def test_a_lost_fit_counts_as_a_miss(self) -> None:
        # 200 of 32,000 lost, inside the bound: 0.9467 of the rest covers, 0.9408 of all.
        cell = "binary__h1_a4_9"
        rows = _built({cell: 0.9467})
        assert self._read(rows)["reading"] != "not repaired"
        gone = rows.index[(rows["cell"] == cell) & (rows["covered"] == 1)][:200]
        lost = self._read(rows.drop(gone))
        assert (lost["lost"], lost["reading"]) == (200, "not repaired")
        # Past the bound no coverage passes.
        perfect = _built({cell: 1.0})
        gone = perfect.index[perfect["cell"] == cell][:321]
        past = self._read(perfect.drop(gone))
        assert (past["gate"], past["reading"]) == ("False", "too many lost fits")

    @pytest.mark.parametrize(
        ("suffix", "binary", "gaussian"),
        [
            (study.WALD_CONTROL, "not licensed", "above the floor"),
            (study.QUARTER_CONTROL, "void", "void"),
        ],
    )
    def test_a_red_control_licenses_no_pair(self, suffix: str, binary: str, gaussian: str) -> None:
        cell = f"binary__h1_a0_1__{suffix}"
        rows = _built({cell: 0.95})
        # A control without rows is no green control.
        for broken in (rows, rows.loc[rows["cell"] != cell]):
            table = properties.interval_table(broken)
            assert set(table.loc[table["arm"] == "binary", "reading"]) == {binary}
            assert set(table.loc[table["arm"] == "gaussian", "reading"]) == {gaussian}

    @staticmethod
    def _read(rows: pd.DataFrame) -> pd.Series:
        table = properties.interval_table(rows).set_index(["arm", "bandwidth", "dose"])
        return table.loc[("binary", 1.0, 4.9)]

    def test_the_sieve_arm_is_paired_with_the_binary_arm(self) -> None:
        for replicate in (0, 3_999):
            pd.testing.assert_frame_equal(
                properties._draw(("sieve", replicate, 4_000)),
                properties._draw(("binary", replicate, 32_000)),
            )
        rows = _built({"sieve__h1_a4_9": 0.90, "binary__h1_a4_9": 0.95}, trials=2_000)
        table = properties.interval_table(rows).set_index(["arm", "bandwidth", "dose"])
        own = table.loc[("sieve", 1.0, 4.9)]
        assert own["oracle_difference"] == pytest.approx(-0.05)
        assert own["oracle_difference_se"] == pytest.approx(np.sqrt(0.05 * 0.95 / 2_000), rel=1e-3)
        assert np.isnan(table.loc[("heavy", 0.8, 3.8), "oracle_difference"])

    def test_a_hit_the_stored_columns_do_not_give_stops_the_table(self) -> None:
        rows = _built({}, trials=50)
        rows.loc[rows["cell"] == study.GATED_CELLS[0], "acceleration"] = 5.0
        rows.loc[rows["cell"] == study.GATED_CELLS[0], "covered"] = 0
        with pytest.raises(ValueError, match="do not give its hits"):
            properties.interval_table(rows)


class TestTheFits:
    @pytest.mark.parametrize("arm", [study.BINARY, study.GAUSSIAN, study.HEAVY])
    def test_the_oracle_regression_is_the_fits_own(self, arm: str) -> None:
        """Near the truth, with the reported SE at the size the efficient curve gives.

        A Gaussian oracle on the outcome's own scale, where the learner sees the outcome scaled
        to ``q_bounds``, reads SEs over ten times too large and still covers.
        """
        declared = study.ARMS[arm]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = declared.fit(properties._draw((arm, 0, 2)))
        for pair in declared.pairs:
            estimate = result[declared.estimand(pair)]
            assert abs(estimate.psi - declared.truth(pair)) < 4.0 * estimate.std_error
            if arm != study.HEAVY:
                efficient = law.efficiency_sd(*pair, gaussian=declared.gaussian)
                efficient /= np.sqrt(declared.n)
                assert estimate.std_error == pytest.approx(efficient, rel=0.35)

    @pytest.mark.parametrize("arm", [study.BINARY, study.GAUSSIAN, study.HEAVY])
    def test_a_fit_gives_every_row_and_its_limits_come_back_from_them(self, arm: str) -> None:
        key = (arm, 0, 2)
        frame = properties._draw(key)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rows = pd.DataFrame(properties._fit_key(key, frame))
            result = study.ARMS[arm].fit(frame)
        assert set(rows["property"] + "/" + rows["cell"]) == set(properties._cells_of(key))
        # The true regression comes back exactly, and the density up to its bins.
        assert rows["outcome_error"].max() < 1e-6
        assert 0.0 < rows["log_density_error"].min() <= rows["log_density_error"].max() < 0.5
        for pair in study.ARMS[arm].pairs:
            row = rows.loc[rows["cell"] == study.cell_name(arm, pair)]
            low, high = properties.shipped_limits(row)
            estimate = result[study.ARMS[arm].estimand(pair)]
            assert estimate.interval_scale == "skew_t"
            assert (low[0], high[0]) == pytest.approx(estimate.ci, rel=1e-9)
            if study.ARMS[arm].gated:
                quarter = rows.loc[
                    rows["cell"] == f"{study.cell_name(arm, pair)}__{study.QUARTER_CONTROL}"
                ].iloc[0]
                truth = float(row["truth"].iloc[0])
                center = estimate.psi
                inside = (
                    center + (estimate.ci[0] - center) / 4
                    <= truth
                    <= center + (estimate.ci[1] - center) / 4
                )
                assert bool(quarter["covered"]) is inside

    def test_a_learned_fit_stores_its_nuisance_errors(self) -> None:
        key = (study.SIEVE, 0, 2)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rows = pd.DataFrame(properties._fit_key(key, properties._draw(key)))
        assert (rows["outcome_error"] > 1e-3).all() and (rows["outcome_error"] < 0.3).all()
        assert (rows["log_density_error"] > 1e-2).all()


class TestTheCommittedRun:
    """The committed files against the declaration, the labels and the page."""

    @staticmethod
    def _table() -> pd.DataFrame:
        return pd.read_csv(study.STUDY.artifact(study.INTERVALS), keep_default_na=False)

    def test_the_interval_table_is_the_one_its_rows_give(self) -> None:
        rows = read_rows(study.STUDY.artifact("property-replicates.parquet"))
        recomputed = properties.interval_table(rows)
        committed = pd.read_csv(study.STUDY.artifact(study.INTERVALS))
        published = pd.read_csv(io.StringIO(recomputed.to_csv(index=False)))
        pd.testing.assert_frame_equal(published, committed, check_dtype=False, rtol=1e-9)
        for family, cell, _, truth in properties.declared_truths():
            stored = rows.loc[(rows["property"] == family) & (rows["cell"] == cell), "truth"]
            assert stored.nunique() == 1, cell
            assert float(stored.iloc[0]) == pytest.approx(truth, rel=1e-12), cell

    def test_the_labels_quote_the_measured_coverage(self) -> None:
        table = self._table().set_index("arm")
        outcomes = {"binary": study.BINARY, "continuous": study.GAUSSIAN}
        assert set(engine.DOSE_RESPONSE_NEAR_FLOOR_COVERAGE) == set(outcomes)
        for outcome, quoted in engine.DOSE_RESPONSE_NEAR_FLOOR_COVERAGE.items():
            coverage = table.loc[outcomes[outcome], "coverage"]
            assert quoted == pytest.approx((coverage.min(), coverage.max()), abs=5.01e-4)
        columns = ["coverage", "coverage_ci_lower", "coverage_ci_upper"]
        stratum = table.loc[study.STRATA, columns].astype(float).tolist()
        assert stratum == pytest.approx(
            list(engine.DOSE_RESPONSE_NEAR_FLOOR_STRATUM_COVERAGE), abs=5.01e-4
        )

        arm = study.ARMS[study.STRATA]
        ((bandwidth, dose),) = arm.pairs
        limits = engine.dose_response_support(
            outcome="binary",
            fluctuation="logistic",
            strata=True,
            cross_fitted=True,
            weighted=False,
        )[0].limits
        cell = f"At bandwidth {bandwidth:g} and dose {dose:g} in one stratum, at n = {arm.n:,} "
        assert any(limit.startswith(cell) for limit in limits)

    def test_the_page_prints_the_interval_table(self) -> None:
        page = (study.ROOT / study.STUDY.document).read_text(encoding="utf-8")
        for row in self._table().itertuples():
            printed = [
                f"`{row.arm}`",
                f"({row.bandwidth:g}, {row.dose:g})",
                f"{row.coverage:.3f} ({row.coverage_ci_lower:.3f} to {row.coverage_ci_upper:.3f})",
                f"{row.wald_coverage:.3f}",
                f"{row.truth_above:.3f}",
                f"{row.truth_below:.3f}",
                row.reading or "reported",
            ]
            assert f"| {' | '.join(printed)} |" in page
            below = 1.0 - row.supported_replicates / row.replicates
            above_the_floor = (
                f"| `{row.arm}` | ({row.bandwidth:g}, {row.dose:g}) | {below:.1%} | "
                f"{row.supported_coverage:.3f} ({row.supported_coverage_ci_lower:.3f} to "
                f"{row.supported_coverage_ci_upper:.3f}) |"
            )
            assert (above_the_floor in page) == (below > 0.0)
