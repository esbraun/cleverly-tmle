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
    assert {cell.replicates for cell in cells.values() if cell.gated} == {study.PROPERTY_REPLICATES}
    assert (cells["R0"].replicates, cells["UW"].replicates) == (3_200, 2_000)
    for name in ("A31", "B31"):
        assert set(cells[name].arm_names(study.CONTROL)) == {
            "iid_control",
            "cluster_ic_witness",
            "fay_with_brr_constants",
            "jkn_with_jk1_constants",
        }
    assert cells["P"].arm_names(study.CONTROL) == ("p_not_recalibrated",)
    assert set(cells["A31m"].arm_names(study.POSITIVE)) == set(study.REFIT)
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


def test_the_family_of_ten_is_sized_as_the_plan_reads() -> None:
    assert study.family_pass(5_600) == pytest.approx(0.965, abs=5e-4)
    assert study.family_pass(5_200) < study.FAMILY_TARGET
    assert study.family_pass(5_600, 4.0) == pytest.approx(0.899, abs=5e-4)
    assert study.family_pass(6_000, 4.0) == pytest.approx(0.932, abs=5e-4)
    assert study.sized_replicates(3.5) == study.PROPERTY_REPLICATES
    assert study.sized_replicates(4.0) == 6_400
    for name in study.GATED_CELLS:
        assert (
            study.cell_pass(study.CELLS[name], study.PROPERTY_REPLICATES, 3.5) >= study.CELL_TARGET
        )
    # A bootstrap arm reads nu_eff: 13.9, 18.2, 26.1, 26.8 and 47.9 at df 15, 20, 30, 31, 63.
    assert [round(study.bootstrap_df(df), 1) for df in (15, 20, 30, 31, 63)] == [
        13.9,
        18.2,
        26.1,
        26.8,
        47.9,
    ]
    assert study.c4(15) == pytest.approx(0.9835, abs=5e-5)


def test_g1_passes_with_and_without_withheld_refits() -> None:
    """G1 counts a withheld refit as a miss, read on the exact two-sided 99% interval."""
    assert study.g1_pass(study.PROPERTY_REPLICATES, 0.93) > 0.9999
    assert study.g1_pass(study.PROPERTY_REPLICATES, 0.95, 0.035) >= 0.95
    assert study.g1_pass(study.PROPERTY_REPLICATES, 0.94, 0.025) >= 0.95
    # At coverage 0.93 the two-sided interval passes with 0.94 at a 0.015 share: the pilot's
    # withheld ceiling binds the arm before G1's own power does.
    assert study.g1_pass(study.PROPERTY_REPLICATES, 0.93, 0.015) >= 0.93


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
    assert hours <= study.BUDGET_CPU_HOURS < hours + 1.0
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
    for other in registered():
        assert other.slug != record.slug
        assert not mine & {other.seed, other.resampling_seed}, other.slug


def test_every_control_pairs_with_a_positive_of_its_own_cell() -> None:
    for control, positive in properties.PROPERTY_GROUPS[study.FAMILY]:
        cell = control.split("__", 1)[0]
        assert positive.split("__", 1)[0] == cell
        roles = dict(study.CELLS[cell].arms)
        assert roles[properties.arm_of(control)] == study.CONTROL
        assert roles[properties.arm_of(positive)] == study.POSITIVE


def test_the_red_reading_reads_c4_and_the_coverage_upper_end() -> None:
    nu = 15.0
    inside = {"se_ratio_ci_lower": 0.95, "se_ratio_ci_upper": 0.99, "coverage_ci_upper": 0.951}
    assert study.finite_sample_red(inside, nu)
    assert not study.finite_sample_red({**inside, "se_ratio_ci_lower": 0.99}, nu)
    assert not study.finite_sample_red({**inside, "coverage_ci_upper": 0.949}, nu)


def test_the_control_rules_read_their_side() -> None:
    from tests.studies.evidence.inference import Interval

    assert properties.control_passes("iid_control", Interval(0.6, 0.79))
    assert not properties.control_passes("iid_control", Interval(0.6, 0.80))
    assert properties.control_passes("cluster_ic_witness", Interval(1.05, 1.2))
    assert not properties.control_passes("jkn_with_jk1_constants", Interval(1.20, 1.5))


def test_a_declared_run_refuses_until_the_pilot_is_read() -> None:
    pilot_files = [PILOT_DIR / name for name in ("pilot-summary.csv", "pilot-sizing.csv")]
    if not study.PILOT_READ:
        assert not any(path.exists() for path in pilot_files)
        with pytest.raises(RuntimeError, match="declared and not sized"):
            properties.generate_property_rows(n_jobs=1)
        return
    sizing = pd.read_csv(PILOT_DIR / "pilot-sizing.csv")
    sized = int(sizing.loc[sizing["kind"] == "sized", "replicates"].iloc[0])
    assert sized == study.PROPERTY_REPLICATES
    assert bool(pd.read_csv(PILOT_DIR / "pilot-levers.csv")["met"].all())
    withheld = pd.read_csv(PILOT_DIR / "pilot-withheld.csv")
    for _, row in withheld.iterrows():
        name, arm = str(row["cell"]).split("__", 1)
        declared = arm in study.CELLS[name].arm_names(study.POSITIVE)
        assert declared == bool(row["declared_positive"]), row["cell"]
