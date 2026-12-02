"""The pre-run design of the ``riesz-point`` study (R1 plan 5.1, 5.2).

Recomputed here without a fit: law NA's truths by two quadrature routes and against the plan's
values, the plug-in-only SE ratio of C-invalid, C-additive's exact limit raw bias ``L_e``, the
controls' exact limit standardized bias at n = 4,000, the declared outcome of D-Qwrong (the
main-terms GLM, A-Qwrong's, whose limit misses ``Q_0``), the sizing primitives on synthetic
inputs, and the seeds. The pilot checks (calibration ``R``, the ``c1`` selections, the paired
gate's and the detection check's pass probabilities) read
:data:`tests.studies.riesz_point_pilot.DRAWS_CSV` and skip until the pilot is committed.
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from tests.studies import _riesz_laws as laws
from tests.studies import riesz_point as study
from tests.studies import riesz_point_pilot as pilot
from tests.studies import riesz_point_properties as properties
from tests.studies import riesz_sizing as sizing
from tests.studies import riesz_study_tools as tools
from tests.studies.evidence.registry import registered
from tests.studies.evidence.seeds import stream_seed

pytestmark = pytest.mark.xdist_group("riesz_point_design")

#: The plan's values are printed to four or five digits.
PLAN_TOLERANCE = 5e-4
#: Two quadrature routes of a smooth integrand agree far below this (plan 5.1).
ROUTE_TOLERANCE = 1e-5
#: The smallest limit error a misspecified outcome must keep to count as wrong.
MISS_FLOOR = 0.01


def _logistic_limit(design: np.ndarray, target: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """The population logistic fit: ``argmax E[w (y log p + (1 - y) log(1 - p))]``."""
    beta = np.zeros(design.shape[1])
    for _ in range(100):
        p = expit(design @ beta)
        hessian = (design * (weight * p * (1.0 - p))[:, None]).T @ design
        step = np.linalg.solve(hessian, design.T @ (weight * (target - p)))
        beta += step
        if np.max(np.abs(step)) < 1e-12:
            break
    return beta


def _limits() -> dict[str, dict[int, np.ndarray]]:
    """The main-terms outcome and treatment limits and each arm's representer limits on NA."""
    grid = laws.arm_grid(study.LAW)
    parts = laws.arm_parts(study.LAW, grid)
    history = grid.history

    def outcome(a: int) -> np.ndarray:
        return tools.OUTCOME_FEATURES["main"](np.column_stack([np.full(len(history), a), history]))

    stacked = np.vstack([outcome(1), outcome(0)])
    beta = _logistic_limit(
        stacked,
        np.r_[parts["q"][1], parts["q"][0]],
        np.r_[grid.weight * parts["fit"][1], grid.weight * parts["fit"][0]],
    )
    treatment = tools.TREATMENT_FEATURES["main"](history)
    g1 = expit(treatment @ _logistic_limit(treatment, parts["g"][1], grid.weight))
    span = {
        name: {
            a: tools.projection(
                tools.dictionary_on_grid(name, grid),
                parts["alpha"][a],
                grid.weight * parts["fit"][a],
            )
            for a in (1, 0)
        }
        for name in ("main", "additive")
    }
    return {
        "q_main": {a: expit(outcome(a) @ beta) for a in (1, 0)},
        "analytic_main": {1: 1.0 / g1, 0: 1.0 / (1.0 - g1)},
        "direct_main": span["main"],
        "direct_additive": span["additive"],
    }


def _limit_bias(representer: dict[int, np.ndarray]) -> dict[str, float]:
    """``E[1(A = a)(alpha-bar - alpha_0)(Q_0 - Q-bar)]`` per arm with the main-terms ``Q``."""
    grid = laws.arm_grid(study.LAW)
    parts = laws.arm_parts(study.LAW, grid)
    q_main = _limits()["q_main"]
    arm = {
        a: float(
            np.sum(
                grid.weight
                * parts["fit"][a]
                * (representer[a] - parts["alpha"][a])
                * (parts["q"][a] - q_main[a])
            )
        )
        for a in (1, 0)
    }
    return {"ey1": arm[1], "ey0": arm[0], "ate": arm[1] - arm[0]}


# ---------------------------------------------------------------------------- truths


def test_the_truths_agree_by_two_routes_and_match_the_plan() -> None:
    coarse = laws.arm_truths(study.LAW)
    dense = laws.arm_truths(study.LAW, laws.DENSE, dense=True)
    for key, value in coarse.items():
        assert dense[key] == pytest.approx(value, abs=ROUTE_TOLERANCE), key
    assert coarse["ate"] == pytest.approx(0.164005, abs=1e-6)
    assert coarse["var_ate"] == pytest.approx(1.052007, abs=1e-6)
    assert coarse == study.TRUTHS


def test_the_truth_reads_a_monte_carlo_of_the_law() -> None:
    frame = study.LAW.draw(400_000, 11)
    w = frame.loc[:, ["W1", "W2", "W3"]].to_numpy()
    q1 = study.LAW.q(1.0, w[:, 0], w[:, 1], w[:, 2])
    q0 = study.LAW.q(0.0, w[:, 0], w[:, 1], w[:, 2])
    se = float(np.std(q1 - q0) / np.sqrt(len(w)))
    assert abs(float(np.mean(q1 - q0)) - study.TRUTHS["ate"]) < 4.0 * se
    treated = frame["A"] == 1
    se_y = float(np.sqrt(0.25 / treated.sum()))
    ipw = float(np.mean(frame["Y"] * treated / study.LAW.g(w[:, 0], w[:, 1], w[:, 2])))
    assert abs(ipw - study.TRUTHS["ey1"]) < 8.0 * se_y


def test_c_invalid_plug_in_only_ratio_is_the_plans() -> None:
    ratio = float(np.sqrt(study.TRUTHS["var_plugin_ate"] / study.TRUTHS["var_ate"]))
    assert ratio == pytest.approx(study.PLUGIN_ONLY_RATIO, abs=PLAN_TOLERANCE)
    assert ratio < 0.5 * sizing.SE_BAND[0]


# ---------------------------------------------------------------------------- controls


def test_c_additive_limit_bias_is_the_declared_l_e() -> None:
    bias = _limit_bias(_limits()["direct_additive"])
    for estimand, value in study.ADDITIVE_LIMITS.items():
        assert abs(bias[estimand]) == pytest.approx(value, abs=PLAN_TOLERANCE), estimand
    assert bias["ey1"] > 0.0 > bias["ey0"]


@pytest.mark.parametrize("arm", study.CONTROL_ARMS)
def test_each_both_wrong_control_has_power(arm: str) -> None:
    limits = _limits()
    representer = limits["analytic_main" if arm.endswith("-A") else "direct_main"]
    bias = _limit_bias(representer)
    for estimand, declared in study.CONTROL_BIAS[arm].items():
        sd = float(np.sqrt(study.TRUTHS[f"var_{estimand}"] / study.CONTROL_N))
        standardized = abs(bias[estimand]) / sd
        assert standardized == pytest.approx(declared, abs=0.01), (arm, estimand)
        assert standardized >= study.CONTROL_POWER_FLOOR, (arm, estimand)


def test_the_controls_are_built_from_the_wrong_nuisances() -> None:
    for arm in study.CONTROL_ARMS:
        assert study.ARMS[arm].outcome == "main"
    assert study.ARMS["C-bothwrong-A"].treatment == "main"
    assert study.ARMS["C-bothwrong-D"].dictionary == "main"
    assert study.ARMS["C-additive"].dictionary == "additive"


def test_d_qwrong_reads_a_wrong_outcome_shared_with_a_qwrong() -> None:
    assert study.ARMS["D-Qwrong"].outcome == study.ARMS["A-Qwrong"].outcome == "main"
    assert study.ARMS["D-Qwrong"].representer == "direct"
    assert study.ARMS["D-Qwrong"].dictionary == "default"
    grid = laws.arm_grid(study.LAW)
    parts = laws.arm_parts(study.LAW, grid)
    q_main = _limits()["q_main"]
    for a in (1, 0):
        error = np.sqrt(np.sum(grid.weight * parts["fit"][a] * (q_main[a] - parts["q"][a]) ** 2))
        assert error > MISS_FLOOR, a
    # The correct outcome's features hold the truth: their limit is Q_0.
    history = grid.history
    design = {
        a: tools.OUTCOME_FEATURES["na_correct"](
            np.column_stack([np.full(len(history), a), history])
        )
        for a in (1, 0)
    }
    beta = _logistic_limit(
        np.vstack([design[1], design[0]]),
        np.r_[parts["q"][1], parts["q"][0]],
        np.r_[grid.weight * parts["fit"][1], grid.weight * parts["fit"][0]],
    )
    for a in (1, 0):
        assert np.max(np.abs(expit(design[a] @ beta) - parts["q"][a])) < 1e-8


def test_the_declared_cells_are_what_the_driver_writes() -> None:
    written = {
        (family, name)
        for group, n in properties.GROUPS
        for family, name, *_ in properties._cells(group, n)
    }
    declared = {(f, c) for f, cells in study.PROPERTY_CELLS.items() for c in cells}
    assert written == declared


# ---------------------------------------------------------------------------- sizing primitives


def test_the_calibration_rule_needs_more_draws_for_a_noisier_row() -> None:
    tight = sizing.CalibrationRow("tight", 1_200, 1.0, 0.020, 1_140)
    loose = sizing.CalibrationRow("loose", 1_200, 1.0, 0.030, 1_140)
    assert sizing.size_calibration([tight])["rule"] == "pooled"
    assert sizing.size_calibration([loose])["rule"] == "at_target"
    off = sizing.CalibrationRow("off", 1_200, 0.975, 0.020, 1_140)
    assert sizing.size_calibration([off])["R"] > sizing.size_calibration([tight])["R"]


def test_the_paired_gate_reads_a_separated_and_a_merged_pair() -> None:
    rng = np.random.default_rng(1)
    sd = np.sqrt(study.TRUTHS["var_ate"] / 2_000)
    control = rng.normal(study.ADDITIVE_LIMITS["ate"], sd, 1_200)
    good = sizing.paired_separation(
        {"ate": rng.normal(0.0, sd, 1_200)}, {"ate": control}, study.ADDITIVE_LIMITS, 3_200, seed=2
    )
    bad = sizing.paired_separation(
        {"ate": control.copy()}, {"ate": control}, study.ADDITIVE_LIMITS, 3_200, seed=2
    )
    assert good["gate"] > 0.95 and good["detection"] > 0.95
    assert bad["gate"] < 0.05


# ---------------------------------------------------------------------------- seeds


def test_the_seeds_are_the_study_s_own() -> None:
    """The study is registered once, and no other registered study shares its seed roots."""
    others = [r for r in registered() if r.slug != study.SLUG]
    roots = {r.seed for r in others} | {r.resampling_seed for r in others}
    assert study.SEED not in roots and study.RESAMPLING_SEED not in roots
    assert [r.slug for r in registered()].count(study.SLUG) == 1


# ---------------------------------------------------------------------------- pilot readings


def _pilot() -> pd.DataFrame:
    if not pilot.DRAWS_CSV.exists():
        pytest.skip("the riesz-point pilot is not committed yet")
    return pd.read_csv(pilot.DRAWS_CSV)


def _calibration_rows(table: pd.DataFrame) -> list[sizing.CalibrationDraws]:
    rows = []
    for arm in ("A-both", "D-both"):
        for estimand in study.CALIBRATION_ESTIMANDS:
            group = table.loc[
                (table["n"] == study.CALIBRATION_N)
                & (table["arm"] == arm)
                & (table["estimand"] == estimand)
            ].sort_values("replicate")
            rows.append(
                sizing.CalibrationDraws(
                    f"{arm}/{estimand}",
                    group["estimate"].to_numpy(float),
                    group["std_error"].to_numpy(float),
                    group["oracle"].to_numpy(float),
                    laws.inference_truth(study.TRUTHS, estimand),
                    study.TRUTHS[f"var_{estimand}"],
                    study.CALIBRATION_N,
                    group["covered"].to_numpy(bool),
                    group="n2000",
                )
            )
    return rows


#: The pilot's control-variate ratios (plan rev 8, 5.2).
CV_PILOT = {"A-both/ate": 1.0038, "A-both/rr": 1.0054, "D-both/ate": 0.9852, "D-both/rr": 0.9860}


def test_the_calibration_family_passes_on_the_control_variate_leg() -> None:
    rows = _calibration_rows(_pilot())
    boot = sizing.bootstrap_ratios(rows, seed=study.SEED)
    reading = sizing.family_probability(rows, study.PROPERTY_REPLICATES, seed=study.SEED, boot=boot)
    for row in rows:
        assert reading["ratios"][row.name] == pytest.approx(CV_PILOT[row.name], abs=5e-4)
        bias = sizing.standardized_bias(row)
        assert abs(bias) <= 0.05, (row.name, bias)
        assert sizing.coverage_centre_consistent(row, reading["ratios"][row.name], bias), row.name
    assert reading["family"] >= sizing.FAMILY_TARGET, reading
    # The rows share draws: the joint simulation, not a product (review 5, n4).
    assert sizing.size_family(rows, seed=study.SEED)["R"] <= 3_200


def test_c_invalid_fails_on_the_same_leg() -> None:
    """The plug-in-only SE reads far below the band on the control-variate leg too."""
    table = _pilot()
    group = table.loc[
        (table["n"] == study.CALIBRATION_N)
        & (table["arm"] == "A-both")
        & (table["estimand"] == "ate")
    ]
    plug_in = np.sqrt(study.TRUTHS["var_plugin_ate"] / study.CALIBRATION_N)
    ratio = sizing.cv_ratio(
        group["estimate"].to_numpy(),
        np.full(len(group), plug_in),
        group["oracle"].to_numpy(),
        study.TRUTHS["var_ate"],
        study.CALIBRATION_N,
    )
    assert ratio < 0.1 < sizing.SE_BAND[0]


#: The calibration family's probability on the empirical leg at R (design review B3): below
#: 0.95 up to the 40,000 ceiling. The owner adopted the control-variate leg (2026-11-30); the
#: empirical leg is reported beside it.
EMPIRICAL_FAMILY = {3_200: 0.405, 12_000: 0.689, 40_000: 0.804}


def test_the_empirical_leg_is_computed_beside_the_control_variate_leg() -> None:
    """Reported beside the adopted control-variate leg (plan 5.1; design review B3): no R up to
    the ceiling sizes the empirical leg."""
    rows = _calibration_rows(_pilot())
    boot = sizing.bootstrap_ratios(rows, seed=study.SEED)
    for replicates, expected in EMPIRICAL_FAMILY.items():
        reading = sizing.family_probability(
            rows, replicates, seed=study.SEED, leg="empirical", boot=boot
        )
        assert reading["family"] == pytest.approx(expected, abs=0.005), replicates
    assert max(EMPIRICAL_FAMILY.values()) < sizing.FAMILY_TARGET
    assert max(EMPIRICAL_FAMILY) == sizing.R_MAX
    agreement = sizing.agreement_z(rows, seed=study.SEED)
    assert all(abs(z) <= sizing.AGREEMENT_SDS for z in agreement.values()), agreement


@functools.cache
def _moments(estimand: str, mutate: str | None) -> sizing.OracleMoments:
    return sizing.pooled_moments(
        tools.arm_phi(study.LAW, pilot.draw(study.CALIBRATION_N, r), study.TRUTHS, mutate)[estimand]
        for r in range(pilot.PILOT_DRAWS)
    )


@pytest.mark.parametrize("estimand", study.CALIBRATION_ESTIMANDS)
def test_the_oracle_condition_holds_on_the_pilot_rows(estimand: str) -> None:
    _pilot()
    var_eff = study.TRUTHS[f"var_{estimand}"]
    assert sizing.oracle_condition(_moments(estimand, None), var_eff)["passed"]
    assert not sizing.oracle_condition(_moments(estimand, None), 0.96 * var_eff)["passed"]
    for mutate in tools.ORACLE_MUTATIONS:
        assert not sizing.oracle_condition(_moments(estimand, mutate), var_eff)["passed"], mutate


def test_the_direct_analytic_se_ratio_is_reported() -> None:
    """D-both's mean SE over A-both's on shared draws (plan rev 8, 5.2: 0.976 at n = 2,000)."""
    table = _pilot()
    at = table.loc[(table["n"] == study.CALIBRATION_N) & (table["estimand"] == "ate")]
    means = at.groupby("arm")["std_error"].mean()
    assert means["D-both"] / means["A-both"] == pytest.approx(0.976, abs=0.001)


def test_a_qwrong_coverage_floor_cells_pass_with_probability_95() -> None:
    table = _pilot()
    floor = table.loc[table["arm"] == pilot.FLOOR_ARM]
    assert set(floor.groupby(["n", "estimand"]).size()) == {pilot.PILOT_DRAWS}
    for (n, e), group in floor.groupby(["n", "estimand"]):
        p = sizing.proportion_gate(
            int(group["covered"].sum()),
            len(group),
            study.PROPERTY_REPLICATES,
            lower=study.STUDY.margins.coverage_floor,
        )
        assert p >= 0.95, (n, e, p)


def test_the_pilot_records_the_c1_selections() -> None:
    _pilot()
    selections = pd.read_csv(pilot.SELECTIONS_CSV)
    assert set(selections["arm"]) == {"D-both", "D-Qwrong", "C-additive"}
    assert (selections.groupby(["n", "arm", "member"])["count"].sum() > 0).all()


def _paired(table: pd.DataFrame) -> tuple[dict[Any, np.ndarray], dict[Any, np.ndarray]]:
    positive: dict[Any, np.ndarray] = {}
    control: dict[Any, np.ndarray] = {}
    for n in study.GATED_RUNGS:
        for e in study.SEPARATION_ESTIMANDS:
            for arm, target in (("D-Qwrong", positive), ("C-additive", control)):
                group = table.loc[
                    (table["n"] == n) & (table["arm"] == arm) & (table["estimand"] == e)
                ].sort_values("replicate")
                target[(e, n)] = group["raw_error"].to_numpy()
    return positive, control


def test_the_n1000_pilot_is_extended_to_2400_paired_draws() -> None:
    positive, control = _paired(_pilot())
    for key in positive:
        expected = pilot.DRAWS[key[1]]
        assert len(positive[key]) == len(control[key]) == expected, key


def test_the_paired_gate_and_detection_pass_with_probability_95() -> None:
    """At the declared R, under the ceiling the budget allows (plan rev 8, 5.2, M3)."""
    positive, control = _paired(_pilot())
    limits = {key: study.ADDITIVE_LIMITS[key[0]] for key in positive}
    reading = sizing.paired_separation(
        positive, control, limits, study.PROPERTY_REPLICATES, seed=study.RESAMPLING_SEED
    )
    assert study.PROPERTY_REPLICATES <= study.REPLICATE_CEILING
    assert reading["gate"] >= 0.95 and reading["detection"] >= 0.95, reading


#: The floor below which R is not set (5.1: the margins of the cells without a pilot are argued
#: at 3,200).
R_FLOOR = 3_200


def test_the_declared_r_is_the_sized_one() -> None:
    """R is the smallest multiple of 400 at which every piloted gate reaches 0.95, held at the
    floor the unpiloted cells' margins were argued at, and never past the ceiling (M3)."""
    table = _pilot()
    positive, control = _paired(table)
    limits = {key: study.ADDITIVE_LIMITS[key[0]] for key in positive}
    paired = next(
        replicates
        for replicates in range(sizing.R_STEP, study.REPLICATE_CEILING + 1, sizing.R_STEP)
        if sizing.paired_separation(
            positive, control, limits, replicates, seed=study.RESAMPLING_SEED
        )["gate"]
        >= 0.95
    )
    calibration = sizing.size_family(_calibration_rows(table), seed=study.SEED)["R"]
    assert max(paired, calibration, R_FLOOR) == study.PROPERTY_REPLICATES


def test_the_control_variate_verdicts_read_the_ratio_and_the_cell_role() -> None:
    """A synthetic run whose SE ratio is known exactly: ``cv_verdicts`` passes the calibrated
    positive, fails the under-covering one, and passes the plug-in-only control only when its
    interval lies wholly below the band."""
    rng = np.random.default_rng(11)
    n, draws, var_eff = 1_000, 2_000, 1.0
    sd = np.sqrt(1.1 * var_eff / n)
    factors = {
        "good": 1.0,
        "low": 0.85,
        "x__plugin_only_control": 0.5,
        "y__plugin_only_control": 1.0,
    }
    rows = []
    for cell, factor in factors.items():
        oracle = rng.normal(0.0, np.sqrt(var_eff / n), draws)
        rows.append(
            pd.DataFrame(
                {
                    "cell": cell,
                    "n": n,
                    "truth": 0.0,
                    "oracle": oracle,
                    "estimate": oracle + rng.normal(0.0, np.sqrt(0.1 * var_eff / n), draws),
                    "std_error": factor * sd,
                    "oracle_m2": var_eff,
                    "oracle_m4": 3.0 * var_eff**2,
                }
            )
        )
    summary = pd.DataFrame(
        {
            "cell": list(factors),
            "property": "interval_calibration",
            "passed": False,
            "coverage_ci_lower": 0.94,
            "coverage_ci_upper": 0.96,
        }
    )
    conditions = sizing.cv_verdicts(
        summary,
        pd.concat(rows, ignore_index=True),
        var_eff=dict.fromkeys(factors, var_eff),
        seed_of=lambda cell: len(cell),
        coverage_band=sizing.COVERAGE_BAND,
        se_band=sizing.SE_BAND,
    )
    verdicts = dict(zip(summary["cell"], summary["passed"], strict=True))
    assert verdicts == {
        "good": True,
        "low": False,
        "x__plugin_only_control": True,
        "y__plugin_only_control": False,
    }
    ratios = dict(zip(summary["cell"], summary["cv_ratio"], strict=True))
    for cell, factor in factors.items():
        assert ratios[cell] == pytest.approx(factor, abs=0.04), cell
    assert summary["empirical_passed"].eq(False).all()
    assert len(conditions) == len(factors) and conditions["passed"].all()


# ---------------------------------------------------------------- failure accounting (review B1)

ACCOUNTED_DRAWS = 1_000


def _synthetic_cells() -> list[tools.SyntheticCell]:
    """Every declared cell, each passing its own verdict: correct positives, controls that
    clear their gates (both-wrong bias of one SD, C-additive at its limit, C-invalid's SE at
    0.06)."""
    var_eff = properties.var_eff_of_cells()
    out = []
    for group, n in properties.GROUPS:
        for family, name, role, _, e in properties._cells(group, n):
            shift, se_factor = 0.0, 1.0
            sd = float(np.sqrt(var_eff[name] / n))
            if family == "union_bias" and role == "control":
                shift = sd
            if family == "paired_separation" and role == "control":
                shift = float(study.ADDITIVE_LIMITS[e])
            if name.endswith("__plugin_only_control"):
                se_factor = 0.06
            out.append(
                tools.SyntheticCell(
                    family,
                    name,
                    role,
                    f"{group}_n{n}",
                    n,
                    laws.inference_truth(study.TRUTHS, e),
                    sd,
                    shift,
                    se_factor,
                )
            )
    return out


@functools.cache
def _accounted() -> tuple[pd.DataFrame, pd.DataFrame]:
    """A synthetic run that lost draw 7 of the n = 1,000 and n = 2,000 groups and C-invalid's."""
    from tests.studies.evidence import property_failures as pf

    cells = _synthetic_cells()
    rows = tools.synthetic_rows(cells, ACCOUNTED_DRAWS, seed=5)
    groups = (
        "ladder_n1000",
        f"ladder_n{study.CALIBRATION_N}",
        f"invalid_n{study.CALIBRATION_N}",
    )
    kept, records = tools.lose_draws(rows, cells, groups, replicate=7)
    kept = pf.stamp(kept, records)
    summary = properties.summarize_properties(kept)
    accounting = pf.property_accounting(
        kept, records, summary, record=study.STUDY, module=properties
    )
    return summary, accounting


@pytest.mark.parametrize(
    ("family", "legs"),
    [
        (
            "interval_calibration",
            {
                "control-variate ratio in calibration band",
                "coverage in calibration band",
                "control-variate ratio below the band",
            },
        ),
        ("coverage_floor", {"coverage floor"}),
        ("oracle_condition", {"oracle condition"}),
        ("paired_separation", {"raw bias below tau", "control detected"}),
        ("union_bias", None),
    ],
)
def test_a_lost_draw_is_accounted_on_the_family_rule(family: str, legs: set[str] | None) -> None:
    """B1: one lost draw per group is accounted by the family's declared rule, on the
    statistic its verdict reads, and leaves every passing row green."""
    from tests.studies.evidence import property_failures as pf

    summary, accounting = _accounted()
    gated = summary.loc[summary["property"] == family]
    assert len(gated) and gated["passed"].astype(bool).all()
    rows = accounting.loc[accounting["property"] == family]
    assert set(rows["cell"]) == set(gated["cell"]) - {
        cell for cell in gated["cell"] if "_n4000" in cell and family != "interval_calibration"
    }
    assert pf.NOT_ACCOUNTABLE_LEG not in set(rows["leg"])
    assert rows["gate_passed"].all() and (rows["reason"] == pf.WITHIN_BOUND).all()
    if legs is not None:
        assert legs <= set(rows["leg"])
        # A candidate fill moved each clause off its complete case: the set is not empty.
        clause_rows = rows.loc[rows["leg"].isin(legs)]
        assert (clause_rows["imputation"].str.len() > 0).all()


def test_the_control_variate_candidates_hold_the_complete_case_at_k_zero() -> None:
    """The k = 0 candidates are the complete case, and each lost draw's L is the one its seed
    regenerates."""
    rng = np.random.default_rng(2)
    estimate, std_error, oracle = rng.normal(size=50), rng.uniform(1, 2, 50), rng.normal(size=50)
    for _, e, s, o in sizing.cv_candidates(estimate, std_error, oracle, np.array([])):
        assert np.array_equal(e, estimate) and np.array_equal(s, std_error)
        assert np.array_equal(o, oracle)
    name = study.cell("A-both", "ate", study.CALIBRATION_N, "declared")
    replicate = 3
    frame = study.LAW.draw(
        study.CALIBRATION_N,
        stream_seed(study.STUDY, "property_sample", "ladder", study.CALIBRATION_N, replicate),
    )
    phi = tools.arm_phi(study.LAW, frame, study.TRUTHS)["ate"]
    assert properties.oracle_of(study.STUDY, name, replicate)["oracle"] == pytest.approx(
        study.TRUTHS["ate"] + phi.mean(), rel=1e-12
    )


def test_the_control_variate_candidates_reach_the_vertex_maximum_for_several_lost_draws() -> None:
    """Repeat review N-c: with three lost draws of different ``L``, the candidates' largest
    ``SD_cv`` equals the brute-force maximum over every min/max assignment of the residuals."""
    import itertools

    rng = np.random.default_rng(8)
    oracle = rng.normal(0.0, 1.0, 40)
    estimate = oracle + rng.normal(0.0, 0.3, 40)
    std_error = rng.uniform(1.0, 2.0, 40)
    lost = np.array([1.5, -2.0, 0.3])
    residual = estimate - oracle
    every = np.concatenate([oracle, lost])
    brute = max(
        sizing.cv_sd(np.concatenate([estimate, lost + np.array(fill)]), every, var_eff=1.0, n=1)
        for fill in itertools.product((residual.min(), residual.max()), repeat=len(lost))
    )
    candidates = max(
        sizing.cv_sd(e, o, var_eff=1.0, n=1)
        for _, e, _, o in sizing.cv_candidates(estimate, std_error, oracle, lost)
    )
    assert candidates == pytest.approx(brute, rel=1e-12)
    # Unsorted, the k + 1 splits miss it for this L order.
    unsorted = max(
        sizing.cv_sd(np.concatenate([estimate, lost + split[len(estimate) :]]), every, 1.0, 1)
        for split in (
            np.concatenate([residual, np.full(j, residual.min()), np.full(3 - j, residual.max())])
            for j in range(4)
        )
    )
    assert unsorted < brute


# ---------------------------------------------------------------------------- the declaration


def test_the_record_lists_every_study_specific_module_before_the_run() -> None:
    """The declared run's manifest hashes exactly ``modules``, so a missing one cannot be added
    later (as ``test_study_provenance`` checks a registered study's manifest)."""
    from tests.unit.test_study_provenance import _required_from

    record = study.STUDY
    required = _required_from(record.runner_module, record.properties_module)
    assert "tests/studies/riesz_sizing.py" in required
    assert required <= set(record.modules), sorted(required - set(record.modules))


def test_the_declared_run_form_regenerates_the_study() -> None:
    """The entry point is the declared run form, and the driver reads the declared sizes."""
    import inspect

    from tests.canonical.riesz_point import regenerate

    source = inspect.getsource(regenerate)
    assert "from tests.canonical.declared_run import run" in source
    assert (study.PRIMARY_REPLICATES, study.PRIMARY_N) == (1_200, study.CALIBRATION_N)
    assert study.STUDY.artifacts.resolve() == Path(regenerate.__file__).resolve().parent
