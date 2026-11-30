"""The declaration of ``replicate-weight-tmle`` (X2 S1): law, designs, cells, sizing and pilot.

Fast tier. Nothing here fits a learner of config B: the law is checked on its oracle curves,
the replicate constants on the package's own operator, the df of every arm on the resolved
designs, and the sizing from the declared formula (plan rev 6 section 5.1). The pilot's
decisions are recomputed from its committed files once :data:`PILOT_READ` is set; until then
the property phase must refuse a declared run.
"""

from __future__ import annotations

import math
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly.data import CausalData
from cleverly.estimators import TMLE
from cleverly.inference.cluster import influence_variance
from cleverly.inference.replicate import estimate_df, replicate_estimates, replicate_variance
from tests.studies import replicate_weight_designs as designs
from tests.studies import replicate_weight_laws as laws
from tests.studies import replicate_weight_tmle as study
from tests.studies import replicate_weight_tmle_pilot as pilot
from tests.studies import replicate_weight_tmle_properties as properties
from tests.studies.evidence.inference import Interval
from tests.studies.evidence.registry import registered

PILOT_DIR = study.STUDY.artifacts


def _oracle_ratios(strata: int, draws: int, seed: int) -> dict[str, float]:
    """IID, cluster and stratified (BRR) variances of the oracle curve, and the unweighted bias."""
    rng = np.random.default_rng(seed)
    iid, cluster, stratified, points, unweighted = [], [], [], [], []
    for _ in range(draws):
        frame = laws.draw_stratified(strata, 2, int(rng.integers(2**31)))
        psi, curve = laws.oracle_curve(frame)
        psu = frame["psu"].to_numpy()
        totals = np.bincount(psu, curve)
        n = len(curve)
        iid.append(influence_variance(curve))
        cluster.append(influence_variance(curve, psu))
        stratified.append(float(np.sum((totals[0::2] - totals[1::2]) ** 2) / n**2))
        points.append(psi)
        unweighted.append(laws.oracle_curve(frame, np.ones(n))[0])
    return {
        "iid_over_brr": math.sqrt(np.mean(iid) / np.mean(stratified)),
        "cluster_over_brr": math.sqrt(np.mean(cluster) / np.mean(stratified)),
        "weighted_bias_sd": (np.mean(points) - 1.0) / np.std(points, ddof=1),
        "weighted_se": float(np.std(points, ddof=1)),
        "unweighted_bias_sd": (np.mean(unweighted) - 1.0) / np.std(unweighted, ddof=1),
    }


# ---- the law --------------------------------------------------------------------------------


def test_the_truths_are_the_laws_exact_values() -> None:
    truths = laws.truths()
    assert truths == {"ey0": 0.25, "ey1": 1.25, "ate": laws.LEVERS.tau0}
    assert truths == study.TRUTHS
    # Z is symmetric on [-1.5, 1.5], so alpha moves no truth; tau0 alone sets the ATE.
    assert np.mean(laws.stratum_scores(31)) == pytest.approx(0.0, abs=1e-15)


def test_the_oracle_is_unbiased_weighted_and_biased_unweighted_at_the_declared_levers() -> None:
    """The weights carry the selection on W1: dropping them is the nonzero witness."""
    found = _oracle_ratios(31, 150, 20260201)
    assert abs(found["weighted_bias_sd"]) < 0.3
    assert found["unweighted_bias_sd"] >= laws.LEVER_TARGETS["unweighted_bias_sd_at_least"]


def test_the_lever_targets_hold_on_the_oracle_curves() -> None:
    """Plan-time grid (``rows/X2/checks/grid2.py``): IID/BRR 0.693, cluster/BRR 1.559 at L = 31."""
    found = _oracle_ratios(31, 150, 20260202)
    assert found["iid_over_brr"] <= laws.LEVER_TARGETS["iid_over_brr_at_most"]
    assert found["cluster_over_brr"] >= laws.LEVER_TARGETS["cluster_over_brr_at_least"]


def test_selection_reads_w1_alone() -> None:
    """A sampled W1 is tilted by gamma; W2, W3 and Z are not, so their means stay put."""
    frame = pd.concat([laws.draw_stratified(31, 2, seed) for seed in range(20)])
    assert frame["W1"].mean() == pytest.approx(laws.LEVERS.gamma, abs=0.15)
    assert frame["W2"].mean() == pytest.approx(0.0, abs=0.05)
    assert frame["W3"].mean() == pytest.approx(0.5, abs=0.03)


def test_the_declared_outcome_support_is_the_laws_bound() -> None:
    bound = laws.outcome_bound()
    assert bound <= laws.Q_BOUND < bound + 0.1


# ---- the designs ----------------------------------------------------------------------------


def _frame(strata: int = 15) -> pd.DataFrame:
    return laws.draw_stratified(strata, 2, 7)


def test_brr_is_fully_balanced_and_fay_shares_its_matrix() -> None:
    frame = _frame()
    psu, stratum = frame["psu"].to_numpy(), frame["st"].to_numpy()
    m = designs.brr(psu, stratum)
    assert m.shape == (len(psu), 16)
    first = frame.groupby("psu").head(1).index
    signs = m[first][0::2] - 1.0  # each stratum's first PSU: +1 or -1 per replicate
    assert np.allclose(signs @ signs.T, 16 * np.eye(15))
    assert np.allclose(designs.fay(psu, stratum), np.where(m > 1, 1.5, 0.5))


def test_the_linearized_brr_fay_and_jkn_equal_the_stratified_variance() -> None:
    """2.2's identity on uncalibrated weights, through the package's operator."""
    frame = _frame()
    built = study.build_designs(study.CELLS["A15"], frame, 1)
    curve = np.random.default_rng(3).normal(size=len(frame))
    curve -= curve.mean()
    totals = np.bincount(frame["psu"].to_numpy(), curve)
    expected = np.sum((totals[0::2] - totals[1::2]) ** 2) / len(curve) ** 2
    for kind in ("BRR", "Fay", "JKn"):
        rw = study.replicates_of(built, kind)
        assert replicate_variance(curve, rw) == pytest.approx(expected, rel=1e-10), kind


def test_each_mutation_moves_the_se_by_its_constant() -> None:
    """The mutations are nonzero witnesses: half the Fay SE, and sqrt(2(R-1)/R) the JKn SE."""
    cell = study.CELLS["A31"]
    frame = laws.draw_stratified(31, 2, 11)
    built = study.build_designs(cell, frame, 1)
    curve = np.random.default_rng(5).normal(size=len(frame))
    curve -= curve.mean()

    def se(key: str) -> float:
        return math.sqrt(replicate_variance(curve, study.replicates_of(built, key)))

    assert se("fay_with_brr_constants") / se("Fay") == pytest.approx(0.5, rel=1e-12)
    # Design review 2: the (1 - rho) for (1 - rho)^2 swap reads sqrt(1 - rho) of Fay.
    assert se("fay_with_one_minus_rho") / se("Fay") == pytest.approx(
        math.sqrt(1 - designs.FAY_RHO), rel=1e-12
    )
    r = 2 * cell.strata
    assert se("jkn_with_jk1_constants") / se("JKn") == pytest.approx(
        math.sqrt(2 * (r - 1) / r), rel=1e-12
    )


def test_cell_p_recalibrates_every_replicate_and_its_control_does_not() -> None:
    cell = study.CELLS["P"]
    frame = laws.draw_stratified(31, 2, 13)
    built = study.build_designs(cell, frame, 1)
    classes = study.tertile_classes(frame)
    shares = built.frame.groupby(classes)["wps"].sum() / built.frame["wps"].sum()
    assert np.allclose(shares, 1.0 / 3.0)
    recalibrated, _ = built.declared["BRR"]
    raw, _ = built.declared["p_not_recalibrated"]
    for column in recalibrated.columns[:4]:
        replicate = built.frame[column]
        assert np.allclose(replicate.groupby(classes).sum() / replicate.sum(), 1.0 / 3.0)
    moved = [
        not np.allclose(built.frame[a], built.frame[b])
        for a, b in zip(recalibrated.columns, raw.columns, strict=True)
    ]
    assert all(moved)


def test_rao_wu_draws_n_h_minus_one_psus_per_stratum() -> None:
    frame = laws.draw_stratified(10, 3, 2)
    psu, stratum = frame["psu"].to_numpy(), frame["st"].to_numpy()
    m = designs.rao_wu(psu, stratum, 5)
    first = frame.groupby("psu").head(1).index
    by_psu = m[first]  # (30, 200)
    per_stratum = by_psu.reshape(10, 3, -1).sum(axis=1)
    # m_h = 2 draws times n_h / m_h = 3/2 each: every stratum's multipliers sum to n_h.
    assert np.allclose(per_stratum, 3.0)


# ---- the cells and their df -----------------------------------------------------------------


def test_the_cells_are_the_plans() -> None:
    cells = study.CELLS
    assert set(cells) == {
        "A15",
        "A31",
        "A63",
        "A31m",
        "B15",
        "B31",
        "B63",
        "S3",
        "U",
        "P",
        "R0",
        "UW",
    }
    assert {name: cell.n for name, cell in cells.items()} == {
        "A15": 600,
        "A31": 1240,
        "A63": 2520,
        "A31m": 1240,
        "B15": 600,
        "B31": 1240,
        "B63": 2520,
        "S3": 600,
        "U": 620,
        "P": 1240,
        "R0": 1240,
        "UW": 1240,
    }
    assert {name: cell.design_df for name, cell in cells.items() if name != "UW"} == {
        "A15": 15,
        "A31": 31,
        "A63": 63,
        "A31m": 31,
        "B15": 15,
        "B31": 31,
        "B63": 63,
        "S3": 20,
        "U": 30,
        "P": 31,
        "R0": 31,
    }
    assert {cells[name].folds for name in ("B15", "B31", "B63")} == {2}
    assert (cells["S3"].folds, cells["U"].folds, cells["R0"].folds) == (3, 5, 5)
    assert len(study.GATED_CELLS) == 10
    assert {n: c.replicates for n, c in cells.items() if c.gated} == study.SIZED_REPLICATES
    assert (cells["R0"].replicates, cells["UW"].replicates) == (3_200, 2_000)
    for name in ("A31", "B31"):
        assert set(cells[name].arm_names(study.CONTROL)) == {
            "iid_control",
            "cluster_ic_witness",
            "fay_with_brr_constants",
            "fay_with_one_minus_rho",
            "jkn_with_jk1_constants",
        }
    assert cells["P"].arm_names(study.CONTROL) == ("p_not_recalibrated",)
    assert set(cells["A31m"].arm_names(study.POSITIVE)) == set(study.REFIT)
    assert cells["A31m"].arm_names(study.CONTROL) == ("linearized_under_misspecification",)
    assert cells["R0"].arm_names(study.POSITIVE) == ()


@pytest.mark.parametrize("name", [name for name in study.CELLS if name != "UW"])
def test_each_arm_reads_its_declared_df(name: str) -> None:
    """The package's df of each arm's design equals the declared df (nu_eff for a bootstrap)."""
    cell = study.CELLS[name]
    frame = study.draw(cell, study.draw_seed(name, 0, "design-test"))
    built = study.build_designs(cell, frame, 3)
    for arm in cell.arm_names():
        if arm in ("iid_control", "cluster_ic_witness"):
            continue
        key = arm if arm in built.declared else study.arm_type(arm)
        rw = study.replicates_of(built, key)
        assert estimate_df(rw) == pytest.approx(study.declared_df(cell, arm), rel=1e-12), arm


def _cheap(data: CausalData, *, cross_fit: bool) -> dict[str, object]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return dict(
            TMLE(
                outcome_learner=LinearRegression(),
                treatment_learner=LogisticRegression(max_iter=1000),
                outcome_by_arm=True,
                cross_fit=cross_fit,
                n_folds=5,
                q_bounds=(-laws.Q_BOUND, laws.Q_BOUND),
                random_state=3,
            )
            .fit(data)
            .single()
            .estimates
        )


@pytest.mark.parametrize("cross_fit", [False, True])
def test_each_linearized_arm_off_one_fit_is_that_types_own_fit(cross_fit: bool) -> None:
    """The ``linearized`` part fits once and stamps each type through the package's operator.

    In sample the folds play no part, so each type's own fit is the same fit. Cross-fitted,
    the derived PSU groups are labelled by each type's pattern, so the folds of two types'
    fits differ; declaring ``id=`` makes them one partition, and then the stamped arm equals
    the type's own fit as well.
    """
    cell = study.CELLS["A15"]
    frame = laws.draw_stratified(15, 2, 17)
    built = study.build_designs(cell, frame, 9)
    extra = {"id": "psu"} if cross_fit else {}

    def data(kind: str) -> CausalData:
        replicates, kwargs = built.declared[kind]
        return CausalData.from_frame(
            built.frame,
            outcome="Y",
            treatment="A",
            covariates=list(laws.COVARIATES),
            weights="wt",
            replicates=replicates,
            **{**kwargs, **extra},
        )

    base = _cheap(data("BRR"), cross_fit=cross_fit)
    for kind in ("Fay", "JKn", "bootstrap"):
        own = _cheap(data(kind), cross_fit=cross_fit)["ate"]
        stamped = replicate_estimates(base, study.replicates_of(built, kind))["ate"]
        assert stamped.psi == own.psi  # type: ignore[attr-defined]
        assert stamped.std_error == pytest.approx(own.std_error, rel=1e-12)  # type: ignore[attr-defined]
        assert stamped.reference_df == own.reference_df  # type: ignore[attr-defined]


# ---- sizing ---------------------------------------------------------------------------------


def test_the_cells_are_sized_at_the_planned_centres() -> None:
    """Review B1: each cell at its arms' centres, not at c4, and the family's false red."""
    ses = study.planned_centre_ses()
    sized = study.size_cells(study.PLANNED_CENTRES, centre_ses=ses)
    # Once the pilot is read, SIZED_REPLICATES holds the pilot's counts, which
    # _check_the_committed_pilot recomputes; the planned sizing stays a plan.
    if not study.PILOT_READ:
        assert sized == study.SIZED_REPLICATES
    assert study.unsized_cells(sized, study.PLANNED_CENTRES, centre_ses=ses) == ()
    gated = {name: cell.replicates for name, cell in study.CELLS.items() if cell.gated}
    assert gated == study.SIZED_REPLICATES
    for name in study.GATED_CELLS:
        cell = study.CELLS[name]
        assert study.PROPERTY_REPLICATES <= sized[name] <= study.R_CAP
        assert sized[name] % study.R_STEP == 0
        centres = study.PLANNED_CENTRES[name]
        assert set(study.sized_arms(cell)) <= set(centres)
        passing = study.cell_pass(cell, sized[name], centres, centre_ses=ses[name])
        assert passing >= study.CELL_TARGET, name
    false_red = study.family_false_red(sized, study.PLANNED_CENTRES, centre_ses=ses)
    assert study.FAMILY_FALSE_RED_CEILING == 0.10
    assert false_red <= study.FAMILY_FALSE_RED_CEILING
    # Ignoring the centres' SE (round 1's sizing) overstates every cell's pass.
    for name in ("A15", "A31m", "S3"):
        cell, centres = study.CELLS[name], study.PLANNED_CENTRES[name]
        assert study.cell_pass(cell, sized[name], centres) > study.cell_pass(
            cell, sized[name], centres, centre_ses=ses[name]
        )
    # Design review 3, S2: two declared shards, each within one runner's ceiling.
    assert study.SHARDS == 2
    assert set(study.SHARD_PLAN) == set(study.CELLS)
    assert set(study.SHARD_PLAN.values()) == set(range(1, study.SHARDS + 1))
    declared = study.SIZED_REPLICATES
    for index in range(1, study.SHARDS + 1):
        assert study.shard_work(declared, index) <= study.ONE_RUNNER_WORK_CEILING, index
    total = sum(study.shard_work(declared, index) for index in range(1, study.SHARDS + 1))
    primary = study.FIT_SECONDS["A31/linearized"] * study.PRIMARY_REPLICATES / 3600.0
    assert total + primary == pytest.approx(study.run_cpu_hours())
    assert study.R_CAP == 60_000


def test_the_predictive_pass_folds_the_centre_se_into_the_sd() -> None:
    """Design review 2, B1: Phi((1.07 - h - c)/tau) - Phi((0.93 + h - c)/tau), tau = hypot."""
    sd, se_c, centre = 0.005, 0.004, 0.955
    h = stats.norm.ppf(0.995) * sd
    tau = math.hypot(sd, se_c)
    expected = stats.norm.cdf((1.07 - h - centre) / tau) - stats.norm.cdf((0.93 + h - centre) / tau)
    assert study.g0_pass_at(centre, sd, se_c) == pytest.approx(expected)
    assert study.g0_pass_at(centre, sd, 0.0) > study.g0_pass_at(centre, sd, se_c)
    # At A31m's 400-draw centre SE of 0.019 no R reaches 0.90: the limit is about 0.88.
    assert study.g0_pass_at(0.952, 1e-9, 0.019) < study.CELL_TARGET


def test_a_centre_below_c4_fails_the_c4_sizing() -> None:
    """The witness of B1: A15's (L) bootstrap at 0.952 fails G0 at the old R; c4 would pass."""
    cell = study.CELLS["A15"]
    arm = "linearized_bootstrap"
    sd = study.arm_sd(cell, arm, 5_600, 3.5)
    assert study.g0_pass_at(study.c4(study.declared_df(cell, arm)), sd) > 0.98
    assert study.g0_pass_at(0.952, sd) < 0.35
    planned = study.size_cells(study.PLANNED_CENTRES, centre_ses=study.planned_centre_ses())
    sized_sd = study.arm_sd(cell, arm, planned["A15"], 3.5)
    assert study.g0_pass_at(0.952, sized_sd, study.PLANNED_CENTRE_SES["A15"]) > 0.9
    # The band is the declared one: a centre of 0.95 stays inside it and is read, not moved.
    assert study.Margins().calibration_se_ratio == (0.93, 1.07)


def test_a_cell_the_cap_cannot_size_is_flagged_not_spread() -> None:
    """A centre too near the band's edge holds its cell at the cap; no other cell is stepped."""
    centres = {**study.PLANNED_CENTRES, "A15": dict.fromkeys(study.PLANNED_CENTRES["A15"], 0.935)}
    sized = study.size_cells(centres)
    assert sized["A15"] == study.R_CAP
    assert study.cell_pass(study.CELLS["A15"], study.R_CAP, centres["A15"]) < study.CELL_TARGET
    assert sized["B15"] == study.PROPERTY_REPLICATES
    assert study.unsized_cells(sized, centres) == ("A15",)


def test_the_sizing_counts_each_measurement_once() -> None:
    """Review N1: on two PSUs per stratum (L) Fay and JKn are identities of (L) BRR."""
    for name in ("A15", "A31", "A63", "B15", "B31", "B63"):
        cell = study.CELLS[name]
        assert study.identical_to(cell, "linearized_fay") == "linearized_brr"
        assert study.identical_to(cell, "linearized_jkn") == "linearized_brr"
        assert "linearized_brr" in study.sized_arms(cell)
        assert not {"linearized_fay", "linearized_jkn"} & set(study.sized_arms(cell))
    assert study.sized_arms(study.CELLS["S3"]) == ("linearized_jkn", "linearized_bootstrap")
    assert study.identical_to(study.CELLS["R0"], "linearized_jkn") is None
    assert "refit_jkn" in study.sized_arms(study.CELLS["A15"])


def test_an_arm_sd_is_the_larger_of_the_formula_and_the_oracle() -> None:
    cell = study.CELLS["A31"]
    formula = study.se_ratio_sd(5_600, 31.0, 3.5, bootstrap=False)
    assert study.arm_sd(cell, "linearized_brr", 5_600, 3.5) == formula
    assert study.arm_sd(cell, "linearized_brr", 5_600, 3.5, 0.1) == formula
    assert study.arm_sd(cell, "linearized_brr", 5_600, 3.5, 2.0) == pytest.approx(2 / 5_600**0.5)


def test_the_oracle_fast_path_is_the_packages_own_design() -> None:
    """The oracle Monte Carlo's reused designs give the resolved designs' SEs on every type."""
    for layout in ("L15", "L31", "S3", "U"):
        cell = study.CELLS[study.LAYOUTS[layout][0]]
        types = study.layout_types(layout)
        templates = study._templates(cell, types)
        assert templates is not None
        for index in range(2):
            frame = study.draw(cell, 4_000 + index)
            fast = study.oracle_values(cell, frame, 77 + index, types, templates)
            exact = study.oracle_values(cell, frame, 77 + index, types)
            assert fast[0] == exact[0]
            for kind in types:
                assert fast[1][kind] == pytest.approx(exact[1][kind], rel=1e-12), (layout, kind)
            # A nonzero witness: another Rao-Wu seed moves the bootstrap SE.
            if "bootstrap" in types:
                other = study.oracle_values(cell, frame, 78 + index, types, templates)
                assert other[1]["bootstrap"] != fast[1]["bootstrap"]
    assert study._templates(study.CELLS["P"], ("BRR",)) is None
    assert set(study.LAYOUTS) == set(study.ORACLE_SECONDS)
    assert sorted(c for cells in study.LAYOUTS.values() for c in cells) == sorted(study.GATED_CELLS)


def test_the_ratio_influence_is_the_ratios_linearization() -> None:
    rng = np.random.default_rng(3)
    psi = rng.normal(size=4_000)
    se = 0.97 + 0.1 * rng.normal(size=4_000)
    ratio, influence = study.ratio_influence(se, psi)
    assert ratio == pytest.approx(se.mean() / psi.std(ddof=1))
    assert abs(influence.mean()) < 1e-3  # zero up to the (N - 1) / N of the sample variance
    # Perturb one draw's SE: the ratio moves by delta / (N sd), its influence derivative.
    bumped = se.copy()
    bumped[0] += 1e-3
    moved, _ = study.ratio_influence(bumped, psi)
    assert (moved - ratio) * 4_000 == pytest.approx(1e-3 / psi.std(ddof=1), rel=1e-6)


def test_the_oracle_summary_rebuilds_from_its_chunk_moments() -> None:
    """Design review 2, N2: the committed moments determine the summary the pilot reads."""
    chunks = [study.oracle_draws("L15", start, start + 150, "test-oracle") for start in (0, 150)]
    moments = pd.DataFrame(
        [
            study.oracle_moments(chunk, "L15", start)
            for chunk, start in zip(chunks, (0, 150), strict=True)
        ]
    )
    rebuilt = study.summary_from_moments(moments)
    direct = study.oracle_summary(pd.concat(chunks, ignore_index=True))
    columns = ["ratio", "ratio_se", "influence_sd", "kurtosis", "sd_psi", "mean_se"]
    assert np.allclose(rebuilt[columns].to_numpy(), direct[columns].to_numpy(), rtol=1e-9)
    again = study.oracle_moments(study.oracle_draws("L15", 0, 150, "test-oracle"), "L15", 0)
    assert again == moments.iloc[0].to_dict()


@pytest.mark.parametrize("name", ["A15", "A31m"])
def test_an_in_sample_cells_fits_share_their_point(name: str) -> None:
    """The A cells' variance factor reads the shared-point (L) draws: (R) has the same point."""
    cell = study.CELLS[name]
    frame = study.draw(cell, study.draw_seed(name, 0, "test"))
    point = study.fit_rows(name, 0, "linearized", frame, stream="test")
    refit = study.fit_rows(name, 0, "refit_jkn", frame, stream="test")
    anchor = pilot.point_arm(name)
    shared = next(r for r in point if r["cell"] == study.cell_name(name, str(anchor)))
    assert refit[0]["estimate"] == pytest.approx(shared["estimate"], abs=1e-10)
    assert pilot.point_arm("B15") is None


def _paired_rows(
    cell: str, arm: str, draws: int, factor: float, rng: np.random.Generator
) -> pd.DataFrame:
    psi_or = 1 + 0.2 * rng.normal(size=draws)
    se_or = 0.2 * (1 + 0.2 * rng.normal(size=draws)) ** 2
    return pd.DataFrame(
        {
            "cell": study.cell_name(cell, arm),
            "role": study.POSITIVE,
            "replicate": np.arange(draws),
            "estimate": psi_or,
            "std_error": factor * se_or,
            "oracle_estimate": psi_or,
            "oracle_std_error": se_or,
        }
    )


def test_the_centres_read_the_shared_point_and_flag_an_allowance_breach() -> None:
    rng = np.random.default_rng(9)
    point = _paired_rows("A15", "linearized_brr", 4_000, 0.98, rng)
    refit = point.iloc[:400].assign(
        cell=study.cell_name("A15", "refit_jkn"), std_error=lambda f: 0.90 * f["oracle_std_error"]
    )
    oracle = pd.DataFrame(
        [
            {"layout": "L15", "type": kind, "ratio": 0.972, "ratio_se": 0.0018, "influence_sd": 0.7}
            for kind in ("BRR", "JKn")
        ]
    )
    table = pilot.centres(pd.concat([point, refit], ignore_index=True), oracle, resamples=50)
    rows = table.set_index("arm")
    assert rows.loc["refit_jkn", "variance_draws"] == 4_000
    assert rows.loc["refit_jkn", "var_factor"] == pytest.approx(1.0)
    assert rows.loc["linearized_brr", "centre"] == pytest.approx(0.972 * 0.98)
    assert not bool(rows.loc["linearized_brr", "outside_allowance"])
    assert bool(rows.loc["refit_jkn", "outside_allowance"])  # 0.90 against 1 +- 0.025
    # A refit whose point differs from the cell's shared point is refused.
    moved = refit.assign(estimate=lambda f: f["estimate"] + 1e-3)
    with pytest.raises(ValueError, match="does not share its cell's point"):
        pilot.centres(pd.concat([point, moved], ignore_index=True), oracle, resamples=5)


def test_the_fit_factor_is_bootstrapped_jointly_over_the_shared_draws() -> None:
    """Design review 3, N3: when the arm's draws are the shared-point draws, the joint bootstrap
    is the one-frame bootstrap of the factor, resample for resample."""
    rng = np.random.default_rng(3)
    frame = pd.DataFrame(
        {
            "replicate": np.arange(300),
            "estimate": rng.normal(1.0, 0.1, 300),
            "oracle_estimate": rng.normal(1.0, 0.1, 300),
            "std_error": rng.uniform(0.08, 0.12, 300),
            "oracle_std_error": rng.uniform(0.08, 0.12, 300),
        }
    )

    def joint(part: pd.DataFrame) -> float:
        return pilot._se_factor(part) / math.sqrt(pilot._var_factor(part))

    together = pilot._joint_relative(frame, frame, np.random.default_rng(7), 40)
    alone = pilot._boot_sd(frame, joint, np.random.default_rng(7), 40) / joint(frame)
    assert together == pytest.approx(alone, rel=1e-10)
    # An arm on a tenth of the draws reads a wider factor than the full-frame one.
    tenth = pilot._joint_relative(frame.iloc[:30], frame, np.random.default_rng(7), 200)
    assert tenth > together


def test_the_route_extends_on_the_se_falls_back_on_power_and_diagnoses_a_factor() -> None:
    """Design reviews 2 and 3: ``extend`` reads the SE alone and has an exit (the cap); a miss
    on power alone runs at its count with its gate (``power_fallback``); only a fit factor
    outside its allowance stops the pilot (``diagnose``)."""
    centres = {name: dict(arms) for name, arms in study.PLANNED_CENTRES.items()}
    centres["A31m"] = dict.fromkeys(centres["A31m"], 0.945)
    ses = study.planned_centre_ses()
    sizing: pilot.Sizing = (
        study.size_cells(centres, centre_ses=ses),
        centres,
        ses,
        {},
        dict.fromkeys(study.GATED_CELLS, 3.5),
    )
    table = pd.DataFrame(
        [
            {"cell": name, "arm": arm, "outside_allowance": False}
            for name in centres
            for arm in centres[name]
        ]
    )
    assert sizing[0]["A31m"] == study.R_CAP
    below = pd.DataFrame(
        [
            {"cell": "A31m", "fitted": 2_000, "cap": 8_000},
            {"cell": "B15", "fitted": 1_600, "cap": 6_400},
        ]
    )
    at_cap = pd.DataFrame([{"cell": "A31m", "fitted": 8_000, "cap": 8_000}])
    wide = {**ses, "A31m": dict.fromkeys(ses["A31m"], 0.008)}
    widened: pilot.Sizing = (sizing[0], centres, wide, {}, sizing[4])
    assert pilot.statuses(widened, table, below)["A31m"][0] == "extend"
    # At the cap with its SE wide, the cell falls back, and its arms whose own designed pass is
    # under the floor report only (design review 5, S1).
    assert pilot.statuses(widened, table, at_cap)["A31m"][0] == "power_fallback"
    low = {**centres, "A31m": dict.fromkeys(centres["A31m"], 0.938)}
    lowered: pilot.Sizing = (sizing[0], low, wide, {}, sizing[4])
    status = pilot.statuses(lowered, table, at_cap)
    assert status["A31m"][0] == "power_fallback"
    reported = pilot.reporting_only(lowered, status)
    assert reported and set(reported) <= {f"A31m__{arm}" for arm in centres["A31m"]}
    assert all(value < study.POWER_FALLBACK_FLOOR for value in reported.values())
    # The centre SEs at their plan and every factor inside its allowance: a power shortfall.
    assert pilot.statuses(sizing, table, below)["A31m"][0] == "power_fallback"
    assert pilot.statuses(sizing, table, below)["B15"][0] == "sized"
    # Design review 3, N2: the extension trigger reads the SE, not whether the cell is sized.
    limit = study.EXTENSION_SE_TOLERANCE * study.PLANNED_CENTRE_SES["B15"]
    noisy = {**ses, "B15": dict.fromkeys(ses["B15"], limit + 1e-4)}
    assert (
        pilot.statuses((sizing[0], centres, noisy, {}, sizing[4]), table, below)["B15"][0]
        == "extend"
    )
    held = {**ses, "B15": dict.fromkeys(ses["B15"], limit - 1e-4)}
    assert (
        pilot.statuses((sizing[0], centres, held, {}, sizing[4]), table, below)["B15"][0] == "sized"
    )
    breach = table.assign(outside_allowance=lambda f: f["cell"].isin(["B15", "A31m"]))
    assert pilot.statuses(sizing, breach, below)["B15"][0] == "diagnose"
    assert pilot.statuses(sizing, breach, below)["A31m"][0] == "diagnose"
    for key in ("statuses", "extend", "diagnose", "power_fallback", "merge"):
        assert key in study.PILOT_ROUTE


def test_an_extension_continues_each_parts_draws_to_its_cap() -> None:
    arms = {
        "linearized": "linearized_under_misspecification",
        "refit_brr": "refit_brr",
        "refit_fay": "refit_fay",
        "refit_jkn": "refit_jkn",
    }
    full = pd.concat(
        [
            pd.DataFrame(
                {
                    "cell": study.cell_name("A31m", arm),
                    "replicate": [0, 1, 2],
                    "cpu_seconds": 1.0,
                    "part": part,
                }
            )
            for part, arm in arms.items()
        ],
        ignore_index=True,
    )
    plan = pilot.extension_plan(full, ["A31m"], 2, base=1)
    assert plan[("A31m", "refit_jkn")] == (3, 6)
    capped = study.EXTENSION_FACTOR_CAP * study.pilot_count("A31m", "refit_jkn", 1)
    assert pilot.extension_plan(full, ["A31m"], 1_000, base=1)[("A31m", "refit_jkn")] == (3, capped)
    with pytest.raises(ValueError, match="not 0 to"):
        pilot.fitted_counts(full.assign(replicate=lambda f: f["replicate"] + 1))


def test_the_pilot_plan_is_declared_and_budgeted() -> None:
    assert study.pilot_count("A15", "linearized") == 4_000
    assert study.pilot_count("A15", "refit_brr") == study.PILOT_DRAWS
    assert study.pilot_count("A31m", "linearized") == 40_000
    assert study.pilot_count("A31m", "refit_jkn") == 2_000
    assert study.pilot_count("A31m", "refit_jkn", base=2) == 10
    assert study.pilot_count("R0", "linearized") == study.PILOT_DRAWS
    assert study.ORACLE_DRAWS == 160_000
    assert set(study.PILOT_PLAN) == set(study.GATED_CELLS)


def test_the_plug_in_centre_is_the_oracle_ratio_times_the_fit_factors() -> None:
    rng = np.random.default_rng(5)
    draws = 400
    psi_or = 1 + 0.2 * rng.normal(size=draws)
    se_or = 0.2 * (1 + 0.2 * rng.normal(size=draws)) ** 2
    rows = pd.DataFrame(
        {
            "cell": "A15__linearized_brr",
            "role": study.POSITIVE,
            "replicate": np.arange(draws),
            "estimate": 1 + 1.1 * (psi_or - 1),
            "std_error": 0.95 * se_or,
            "oracle_estimate": psi_or,
            "oracle_std_error": se_or,
        }
    )
    oracle = pd.DataFrame(
        [{"layout": "L15", "type": "BRR", "ratio": 0.972, "ratio_se": 0.0035, "influence_sd": 0.7}]
    )
    table = pilot.centres(rows, oracle, resamples=50)
    row = table.iloc[0]
    assert row["se_factor"] == pytest.approx(0.95)
    assert row["var_factor"] == pytest.approx(1.21)
    assert row["centre"] == pytest.approx(0.972 * 0.95 / 1.1)
    assert 0.0 < row["centre_se"] < 0.01


def test_g1_passes_with_and_without_withheld_refits() -> None:
    """G1 counts a withheld refit as a miss, read on the exact two-sided 99% interval."""
    assert study.g1_pass(study.PROPERTY_REPLICATES, 0.93) > 0.9999
    assert study.g1_pass(study.PROPERTY_REPLICATES, 0.95, 0.035) >= 0.95
    assert study.g1_pass(study.PROPERTY_REPLICATES, 0.94, 0.025) >= 0.95
    # At coverage 0.93 the two-sided interval passes with 0.94 at the declared withheld rate.
    assert study.g1_pass(study.PROPERTY_REPLICATES, 0.93, study.WITHHELD_RATE) >= 0.93


def test_the_withheld_rule_tolerates_draws_at_the_declared_rate() -> None:
    """Review S3: the allowance is the one-sided 99% binomial quantile, not zero."""
    assert study.withheld_allowance(400) == 12
    assert stats.binom.sf(study.withheld_allowance(400), 400, study.WITHHELD_RATE) <= 0.01

    def frame(hits: int, draws: int = 400) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "cell": "A15__refit_brr",
                "withheld": [1] * hits + [0] * (draws - hits),
                "failed_refits": 0,
            }
        )

    assert bool(pilot.withheld(frame(1))["declared_positive"].iloc[0])
    assert bool(pilot.withheld(frame(12))["declared_positive"].iloc[0])
    assert not bool(pilot.withheld(frame(13))["declared_positive"].iloc[0])


def test_the_controls_have_power_at_the_plan_time_ratios() -> None:
    """``rows/X2/size.py``: the paired ratio's SD is about ratio * sqrt(1/(nu R))."""
    r, z = study.PROPERTY_REPLICATES, stats.norm.ppf(0.995)

    def power(ratio: float, threshold: float, side: str) -> float:
        sd = ratio * math.sqrt(2 / (2 * 31 * r))
        if side == "below":
            return float(stats.norm.cdf((threshold - z * sd - ratio) / sd))
        return float(stats.norm.sf((threshold + z * sd - ratio) / sd))

    planned = {
        "iid_control": 0.69,
        "cluster_ic_witness": 1.5,
        "fay_with_brr_constants": 0.5,
        "jkn_with_jk1_constants": math.sqrt(2 * 61 / 62),
        "p_not_recalibrated": 1.6,
        "fay_with_one_minus_rho": math.sqrt(1 - designs.FAY_RHO),
        # design review 1: A31m (L)/(R) BRR read 1.356 +- 0.019 on 840 draws
        "linearized_under_misspecification": 1.356,
    }
    for arm, ratio in planned.items():
        _, side, threshold = study.CONTROLS[arm]
        assert power(ratio, threshold, side) > 0.999, arm


def test_a_deterministic_mutation_has_power_zero_or_one() -> None:
    """A mutation with the same ratio on every pilot draw has no SD: it clears or it does not."""

    def row(arm: str, ratio: float) -> pd.Series:
        return pd.Series(
            {
                "cell": f"A31__{arm}",
                "paired_se_ratio": ratio,
                "paired_se_ratio_ci_lower": ratio,
                "paired_se_ratio_ci_upper": ratio,
            }
        )

    assert pilot._control_power(row("fay_with_brr_constants", 0.5), 400, 5600) == 1.0
    assert pilot._control_power(row("fay_with_brr_constants", 0.9), 400, 5600) == 0.0
    assert pilot._control_power(row("jkn_with_jk1_constants", 1.403), 400, 5600) == 1.0


def test_the_budget_is_the_measured_work_with_its_margin() -> None:
    hours = study.budget_cpu_hours()
    assert hours == pytest.approx(study.BUDGET_MARGIN * study.run_cpu_hours())
    if study.PILOT_READ:
        # The pilot's measured work, with the same margin, can set the budget instead.
        timing = pd.read_csv(PILOT_DIR / "pilot-timing.csv")
        primary = study.FIT_SECONDS["A31/linearized"] * study.PRIMARY_REPLICATES / 3600.0
        measured = float(timing["run_cpu_hours"].iloc[-1]) + primary
        hours = max(hours, study.BUDGET_MARGIN * measured)
    assert hours <= study.BUDGET_CPU_HOURS < hours + 1.0
    pilot_hours = study.pilot_cpu_hours()
    assert pilot_hours <= study.PILOT_CPU_HOURS < pilot_hours + 0.5
    assert set(study.FIT_SECONDS) == {
        f"{name}/{part}" for name, cell in study.CELLS.items() for part in study.parts(cell)
    }


# ---- the record, the reading and the pilot --------------------------------------------------


def test_the_record_declares_every_arm_and_its_own_seeds() -> None:
    record = study.STUDY
    assert record.publication_policy == "gated"
    assert record.failure_bound == {study.IMPLEMENTATION: 0.01}
    declared = {cell.cell for cell in properties.declared_cells()}
    assert declared == set(record.property_cells[study.FAMILY])
    assert record.replicates == study.PRIMARY_REPLICATES >= 1_000
    mine = {record.seed, record.resampling_seed}
    assert [other.slug for other in registered()].count(record.slug) == 1
    for other in registered():
        if other.slug != record.slug:
            assert not mine & {other.seed, other.resampling_seed}, other.slug


def test_every_control_pairs_with_a_positive_of_its_own_cell() -> None:
    for control, positive in properties.PROPERTY_GROUPS[study.FAMILY]:
        cell = control.split("__", 1)[0]
        assert positive.split("__", 1)[0] == cell
        roles = dict(study.CELLS[cell].arms)
        assert roles[properties.arm_of(control)] == study.CONTROL
        assert roles[properties.arm_of(positive)] == study.POSITIVE


def test_the_red_reading_reads_the_oracle_and_its_declared_allowance() -> None:
    """Design review 2, S1: the reference holds no fit of the arm, and the allowance is fixed."""
    oracle, allowance = 0.972, study.FIT_ALLOWANCES["in_sample"]
    inside = {"se_ratio_ci_lower": 0.925, "se_ratio_ci_upper": 0.952, "coverage_ci_upper": 0.951}
    assert study.finite_sample_red(inside, oracle, allowance)  # reaches 0.972 * 0.975 = 0.948
    assert not study.finite_sample_red({**inside, "se_ratio_ci_upper": 0.945}, oracle, allowance)
    assert not study.finite_sample_red({**inside, "coverage_ci_upper": 0.949}, oracle, allowance)
    assert study.FIT_ALLOWANCES == {
        "in_sample": 0.025,
        "misspecified_refit": 0.04,
        "cross_fit": 0.025,
    }
    assert study.arm_class(study.CELLS["A15"], "refit_jkn") == "in_sample"
    assert study.arm_class(study.CELLS["A31m"], "refit_jkn") == "misspecified_refit"
    assert study.arm_class(study.CELLS["S3"], "linearized_jkn") == "cross_fit"
    # Before the pilot the reference's oracle is not known; the allowance is.
    ratio, _, declared = study.reference_of("A15", "linearized_brr", {})
    assert math.isnan(ratio) and declared == 0.025


def test_a_stopped_pilot_resumes_from_its_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rerun into the same ``--output`` reuses its oracle chunks and refuses other arguments."""
    keep = tmp_path / pilot.ORACLE_CHUNKS
    first = pilot.oracle_monte_carlo(200, 1, "resume-smoke", chunk=100, keep=keep)
    assert len(list(keep.glob("*.pkl"))) == len(study.LAYOUTS) * 2

    def redrawn(*_: Any) -> pd.DataFrame:
        raise AssertionError("a kept oracle chunk was drawn again")

    monkeypatch.setattr(study, "oracle_draws", redrawn)
    again = pilot.oracle_monte_carlo(200, 1, "resume-smoke", chunk=100, keep=keep)
    pd.testing.assert_frame_equal(first, again)

    arguments = {"mode": "pilot", "draws": 2, "cells": ["A15"], "stream": "s", "oracle_draws": 0}
    pilot.resume_guard(tmp_path, arguments)
    pilot.resume_guard(tmp_path, arguments)
    with pytest.raises(SystemExit, match="refused"):
        pilot.resume_guard(tmp_path, {**arguments, "stream": "pilot"})


def test_the_df_floor_reads_only_a_red_calibration_failure() -> None:
    """Design review 2, B1: the reference's lower 99% bound, and red rows only."""
    oracle, allowance, se = 0.972, 0.025, 0.002
    bound = oracle * (1 - allowance) - stats.norm.ppf(0.995) * se
    red = {
        "passed": False,
        "se_ratio_ci_lower": 0.925,
        "se_ratio_ci_upper": bound + 1e-4,
        "coverage_ci_lower": 0.93,
    }
    assert not study.calibration_failure(red, oracle, allowance, se)
    assert study.calibration_failure(
        {**red, "se_ratio_ci_upper": bound - 1e-4}, oracle, allowance, se
    )
    assert study.calibration_failure({**red, "se_ratio_ci_upper": 0.929}, oracle, allowance, se)
    assert study.calibration_failure({**red, "coverage_ci_lower": 0.899}, oracle, allowance, se)
    # It reads the intervals, not the verdict (design review 5, S1): a row inside the band with
    # G1's coverage is never a failure, whatever its ``passed``.
    inside = {"se_ratio_ci_lower": 0.94, "se_ratio_ci_upper": 1.01, "coverage_ci_lower": 0.91}
    assert not study.calibration_failure({**inside, "passed": False}, oracle, allowance, se)
    # Design review 6, N1: the guard holds even for a narrow interval inside the band that lies
    # below the reference's lower bound, which a cap above about 73,000 draws could produce.
    narrow = {
        "se_ratio_ci_lower": 0.931,
        "se_ratio_ci_upper": bound - 1e-4,
        "coverage_ci_lower": 0.91,
    }
    assert not study.calibration_failure(narrow, oracle, allowance, se)
    reporting = {**red, "se_ratio_ci_upper": 0.929, "passed": True}  # a reporting-only row
    assert study.calibration_failure(reporting, oracle, allowance, se)
    # Design review 4, S1: a power_fallback cell's row is read as any other's here.
    assert "power_fallback" not in study.RED_READING["df_floor"]
    assert "refit_misspecified" in study.RED_READING
    assert "A31m" in study.RED_READING["refit_misspecified"]
    assert "lower 99% bound" in study.RED_READING["df_floor"]


def test_a_power_fallback_red_is_a_power_shortfall_not_a_defect_suspect() -> None:
    """Design reviews 3 and 4, S1: the gate stays a gate; its red reads as a power shortfall
    only inside the allowance band, and an interval wholly outside it stays a defect suspect."""
    oracle, allowance = 0.972, study.FIT_ALLOWANCES["in_sample"]
    red = {
        "passed": False,
        "se_ratio_ci_lower": 0.925,
        "se_ratio_ci_upper": 0.952,
        "coverage_ci_upper": 0.97,
    }
    assert study.power_shortfall_red(red, "power_fallback", oracle, allowance)
    assert not study.power_shortfall_red(red, "sized", oracle, allowance)
    assert not study.power_shortfall_red(
        {**red, "passed": True}, "power_fallback", oracle, allowance
    )
    low = {**red, "coverage_ci_upper": 0.949}
    assert not study.power_shortfall_red(low, "power_fallback", oracle, allowance)
    below = {**red, "se_ratio_ci_upper": 0.945}  # wholly below 0.972 * 0.975 = 0.948
    assert not study.power_shortfall_red(below, "power_fallback", oracle, allowance)
    above = {**red, "se_ratio_ci_lower": 1.071, "se_ratio_ci_upper": 1.09}
    assert not study.power_shortfall_red(above, "power_fallback", oracle, allowance)
    # The df floor reads a fallback row too: an interval wholly below 0.93 is a failure.
    failing = {**red, "se_ratio_ci_upper": 0.929, "coverage_ci_lower": 0.93}
    assert study.calibration_failure(failing, oracle, allowance, 0.002)
    clause = study.RED_READING["power_fallback"]
    assert "not a defect suspect" in clause and "stays a defect suspect" in clause
    assert "gate kept as a gate" in study.PILOT_ROUTE["power_fallback"]
    assert study.POWER_FALLBACK_FLOOR == 0.5
    assert "POWER_FALLBACK_FLOOR" in study.PILOT_ROUTE["power_fallback"]
    assert "rebalanced" in study.PILOT_ROUTE["shards"]
    # Before the pilot no cell falls back and the family meets its ceiling.
    assert study.POWER_FALLBACK_PASSES == {} and study.STATED_FAMILY_FALSE_RED is None
    assert study.G0_REPORTING_ONLY == {}


def _positive_rows(se: float, draws: int, seed: int) -> pd.DataFrame:
    cell = study.CELLS["A15"]
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        [
            study._row(
                cell,
                "linearized_brr",
                study.POSITIVE,
                replicate,
                draws,
                psi=study.TRUTHS[study.TARGET] + rng.normal(0.0, 0.05),
                se=se,
                df=15.0,
            )
            for replicate in range(draws)
        ]
    )


def test_a_reporting_only_arm_keeps_its_defect_clause_as_a_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Design reviews 4 and 5: below the floor an arm waives only G0's inside-the-band test.

    An interval wholly outside the allowance band or [0.93, 1.07] stays red, a defect suspect;
    one that crosses the band's edge inside the allowance band reads green while reporting-only.
    """
    oracle, allowance = 0.972, study.FIT_ALLOWANCES["in_sample"]
    monkeypatch.setattr(study, "committed_oracle", lambda: {("L15", "BRR"): (oracle, 0.002)})
    label = "A15__linearized_brr"

    def verdict(rows: pd.DataFrame) -> pd.Series:
        summary = properties.summarize_properties(rows)
        return summary.loc[summary["cell"] == label].iloc[0]

    high = _positive_rows(0.065, 400, 11)  # an SE ratio about 1.3
    edge = _positive_rows(0.047, 1_000, 12)  # about 0.94, crossing 0.93
    gated_high, gated_edge = verdict(high), verdict(edge)
    assert gated_high["se_ratio_ci_lower"] > 1.07 and gated_high["coverage_ci_lower"] >= 0.90
    assert gated_edge["se_ratio_ci_lower"] < 0.93 < gated_edge["se_ratio_ci_upper"]
    assert gated_edge["se_ratio_ci_upper"] >= oracle * (1 - allowance)
    assert gated_edge["coverage_ci_lower"] >= 0.90 and bool(gated_edge["bias_equivalent"])
    assert not bool(gated_high["passed"]) and not bool(gated_edge["passed"])
    assert gated_high["g0_gated"] == 1.0
    monkeypatch.setattr(study, "G0_REPORTING_ONLY", {label: 0.4})
    reported_high, reported_edge = verdict(high), verdict(edge)
    assert reported_high["g0_gated"] == 0.0
    # Wholly above 1.07 and the allowance band: still red, a defect suspect.
    assert not bool(reported_high["passed"])
    assert study.g0_defect(reported_high, oracle, allowance)
    # Inside the allowance band, across 0.93: green while reporting-only.
    assert bool(reported_edge["passed"])
    assert not study.g0_defect(reported_edge, oracle, allowance)
    # Wholly below the allowance band, though not below 0.93: a defect suspect.
    assert study.g0_defect(
        {"se_ratio_ci_lower": 0.931, "se_ratio_ci_upper": 0.946}, oracle, allowance
    )
    assert "defect suspect" in study.RED_READING["reporting_only"]
    # The floor is per arm: only the weak arm leaves the family's false red.
    ses = study.planned_centre_ses()
    sized = study.SIZED_REPLICATES
    whole = study.family_false_red(sized, study.PLANNED_CENTRES, centre_ses=ses)
    without = study.family_false_red(
        sized, study.PLANNED_CENTRES, centre_ses=ses, reporting_only=[label]
    )
    assert without < whole
    weak = {**study.PLANNED_CENTRES, "A15": {**study.PLANNED_CENTRES["A15"]}}
    # A centre of 0.935 implies a fit factor of about 0.962, outside the 0.025 allowance, so a
    # real pilot would usually route this arm to ``diagnose`` first; here it only exercises the
    # per-arm floor (design review 6, N2).
    weak["A15"]["linearized_bootstrap"] = 0.935
    arms = study.reporting_only_arms(["A15"], sized, weak, centre_ses=ses)
    assert set(arms) == {"A15__linearized_bootstrap"}  # (R) BRR at 0.978 keeps its gate


#: The frozen-nuisance mutation's state: ``record`` keeps each learner fit of a full-sample fit
#: in order, ``replay`` hands every later fit the recorded one in the same position.
_FROZEN: dict[str, Any] = {"mode": "off", "slots": [], "calls": 0}


def _frozen(base: type) -> type:
    """``base`` whose fits replay the full-sample fits under ``_FROZEN["mode"] == "replay"``."""

    class Frozen(base):
        cleverly_learner_family = "parametric"

        def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Any:
            if _FROZEN["mode"] == "replay":
                name, state = _FROZEN["slots"][_FROZEN["calls"] % len(_FROZEN["slots"])]
                _FROZEN["calls"] += 1
                assert name == type(self).__name__
                self.__dict__.update(state)
                return self
            fitted = super().fit(X, y, sample_weight=sample_weight)
            if _FROZEN["mode"] == "record":
                _FROZEN["slots"].append((type(self).__name__, dict(self.__dict__)))
            return fitted

    Frozen.__name__ = Frozen.__qualname__ = f"Frozen{base.__name__}"
    return Frozen


def test_a_refit_that_freezes_the_nuisances_turns_the_refit_path_control_red(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Design review 3, S3: the refit-path control's deliberate mutation.

    On A31m the (L) arm under the misspecified outcome reads about 1.36 of (R) BRR, because the
    refits re-estimate the misspecified nuisances under each replicate column. A refit that
    reused the full-sample nuisances would read like (L), and the control must turn red.
    """
    outcome, treatment = _frozen(study.ColumnSubsetLinear), _frozen(LogisticRegression)

    def frozen_estimator(config: study.Config, seed: int, *, refit: bool = False) -> TMLE:
        assert config == "A_mis"
        common: dict[str, Any] = {"outcome_by_arm": True, "random_state": seed}
        if refit:
            common["replicate_variance"] = "refit"
        return TMLE(
            outcome_learner=outcome(),
            treatment_learner=treatment(max_iter=1000),
            cross_fit=False,
            **common,
        )

    def ratio(mutate: bool) -> float:
        linearized, refitted = [], []
        for replicate in range(12):
            seed = study.draw_seed("A31m", replicate, "refit-mutation")
            frame = study.draw(study.CELLS["A31m"], seed)
            if mutate:
                _FROZEN.update(mode="record", slots=[], calls=0)
            rows = study.fit_rows("A31m", replicate, "linearized", frame, stream="refit-mutation")
            if mutate:
                _FROZEN.update(mode="replay", calls=0)
            refit = study.fit_rows("A31m", replicate, "refit_brr", frame, stream="refit-mutation")
            if mutate:
                # Every learner fit of the refit run, its full-sample fit and each replicate's,
                # replayed one of the three full-sample fits.
                assert len(_FROZEN["slots"]) == 3 and _FROZEN["calls"] % 3 == 0
                assert _FROZEN["calls"] > 3
                _FROZEN.update(mode="off")
            (mine,) = [
                row["std_error"]
                for row in rows
                if row["cell"].endswith("linearized_under_misspecification")
            ]
            linearized.append(mine)
            refitted.append(refit[0]["std_error"])
        return float(np.mean(linearized) / np.mean(refitted))

    assert ratio(mutate=False) > study.REFIT_PATH_FLOOR
    monkeypatch.setattr(study, "estimator", frozen_estimator)
    mutated = ratio(mutate=True)
    assert mutated < study.REFIT_PATH_FLOOR
    assert not properties.control_passes(
        "linearized_under_misspecification", Interval(mutated - 0.05, mutated + 0.05)
    )


def test_the_control_rules_read_their_side() -> None:
    assert properties.control_passes("iid_control", Interval(0.6, 0.79))
    assert not properties.control_passes("iid_control", Interval(0.6, 0.80))
    assert properties.control_passes("cluster_ic_witness", Interval(1.05, 1.2))
    assert not properties.control_passes("jkn_with_jk1_constants", Interval(1.20, 1.5))
    # Design review 2: a package Fay that used (1 - rho) would read 1.0 here, and red.
    assert properties.control_passes("fay_with_one_minus_rho", Interval(0.70, 0.72))
    assert not properties.control_passes("fay_with_one_minus_rho", Interval(0.99, 1.01))
    # A refit path that froze the nuisances would read like (L): about 1.0, and red.
    assert properties.control_passes("linearized_under_misspecification", Interval(1.3, 1.4))
    assert not properties.control_passes("linearized_under_misspecification", Interval(0.98, 1.02))


def test_a_declared_run_refuses_until_the_pilot_is_read() -> None:
    pilot_files = [PILOT_DIR / name for name in pilot.PILOT_FILES]
    if not study.PILOT_READ:
        assert not any(path.exists() for path in pilot_files)
        with pytest.raises(RuntimeError, match="declared and not sized"):
            properties.generate_property_rows(n_jobs=1)
        # Review N2: the declared primary refuses before it fits.
        with pytest.raises(RuntimeError, match="declared and not sized"):
            study.draw_and_fit(replicates=study.PRIMARY_REPLICATES, n=study.PRIMARY_N)
        return
    _check_the_committed_pilot()


def _check_the_committed_pilot() -> None:
    """Review S2 and design review 2: every pilot decision recomputed from the committed files."""
    rows = pd.read_csv(PILOT_DIR / "pilot-rows.csv.gz")
    moments = pd.read_csv(PILOT_DIR / "pilot-oracle-moments.csv")
    oracle = study.summary_from_moments(moments)
    committed_oracle = pd.read_csv(PILOT_DIR / "pilot-oracle.csv")
    assert np.allclose(oracle["ratio"], committed_oracle["ratio"], rtol=1e-12)
    assert (oracle["draws"] == study.ORACLE_DRAWS).all()
    assert set(oracle["layout"]) == set(study.LAYOUTS)
    # One chunk recomputed from its seeds: the moments are the draws', not a summary's.
    first = moments.loc[(moments["layout"] == "L15") & (moments["start"] == 0)].iloc[0]
    chunk = study.oracle_draws("L15", 0, int(first["draws"]), "pilot-oracle")
    # The committed table is the union of every layout's moments, so a chunk's row holds
    # another layout's columns as missing.
    recomputed = study.oracle_moments(chunk, "L15", 0)
    for key, value in recomputed.items():
        if isinstance(value, str):
            assert value == first[key], key
        else:
            assert value == pytest.approx(first[key], rel=1e-12), key
    assert first.drop(list(recomputed)).isna().all()
    base = int(pd.read_csv(PILOT_DIR / "pilot-plan.csv")["base"].iloc[0])
    assert base == study.PILOT_DRAWS
    plan = pilot.plan_table(rows, base)
    assert (plan["fitted"] >= plan["planned"]).all() and (plan["fitted"] <= plan["cap"]).all()
    summary = properties.summarize_properties(rows)
    withheld = pilot.withheld(rows)
    for _, row in withheld.iterrows():
        name, arm = str(row["cell"]).split("__", 1)
        declared = arm in study.CELLS[name].arm_names(study.POSITIVE)
        assert declared == bool(row["declared_positive"]), row["cell"]
    centres = pilot.centres(rows, oracle)
    committed = pd.read_csv(PILOT_DIR / "pilot-centres.csv")
    assert np.allclose(centres["centre"], committed["centre"], rtol=1e-9)
    result = pilot.sized_from(rows, centres, withheld)
    sized, centre_map, centre_ses, spread, kurt = result
    assert sized == study.SIZED_REPLICATES
    status = pilot.statuses(result, centres, plan)
    states = {name: state for name, (state, _) in status.items()}
    assert set(states.values()) <= {"sized", "power_fallback"}, states
    fallback = {name for name, state in states.items() if state == "power_fallback"}
    assert fallback == set(study.POWER_FALLBACK_PASSES)
    reporting = pilot.reporting_only(result, status)
    assert set(reporting) == set(study.G0_REPORTING_ONLY)
    for label, designed in reporting.items():
        assert designed == pytest.approx(study.G0_REPORTING_ONLY[label], abs=5e-4), label
        assert designed < study.POWER_FALLBACK_FLOOR, label
    for name in study.GATED_CELLS:
        cell = study.CELLS[name]
        passing = study.cell_pass(
            cell, sized[name], centre_map[name], kurt[name], spread.get(name), centre_ses[name]
        )
        if name in fallback:
            assert passing == pytest.approx(study.POWER_FALLBACK_PASSES[name], abs=5e-4), name
        else:
            assert passing >= study.CELL_TARGET, name
    false_red = study.family_false_red(
        sized, centre_map, kurt, spread, centre_ses, reporting_only=reporting
    )
    if fallback or reporting or false_red > study.FAMILY_FALSE_RED_CEILING:
        assert pytest.approx(false_red, abs=5e-4) == study.STATED_FAMILY_FALSE_RED
    else:
        assert study.STATED_FAMILY_FALSE_RED is None
    sizing = pilot.sizing(rows, summary, centres, withheld, plan)
    power = sizing.loc[sizing["kind"] == "control_power", "value"]
    assert len(power) and (power >= 0.95).all()
    assert bool(pilot.levers(summary)["met"].all())
    timing = pilot.timing(rows, sized)
    work = (
        float(timing["run_cpu_hours"].iloc[-1])
        + study.FIT_SECONDS["A31/linearized"] * study.PRIMARY_REPLICATES / 3600.0
    )
    assert study.BUDGET_MARGIN * work <= study.BUDGET_CPU_HOURS
    for index in range(1, study.SHARDS + 1):
        assert study.shard_work(sized, index) <= study.ONE_RUNNER_WORK_CEILING, index
    # Design review 3, N4: the manifest records every committed pilot file's hash.
    hashed = set(study.pilot_file_hashes())
    assert set(pilot.PILOT_FILES) - {"pilot-failures.csv"} <= hashed <= set(pilot.PILOT_FILES)
    assert study.CONFIGURATION["pilot_files"] == study.pilot_file_hashes()
