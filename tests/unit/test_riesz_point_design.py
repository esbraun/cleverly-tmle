"""The pre-run design of the ``riesz-point`` draft (R1 plan 5.1, 5.2).

Recomputed here without a fit: law NA's truths by two quadrature routes and against the plan's
values, the plug-in-only SE ratio of C-invalid, C-additive's exact limit raw bias ``L_e``, the
controls' exact limit standardized bias at n = 4,000, the declared outcome of D-Qwrong (the
main-terms GLM, A-Qwrong's, whose limit misses ``Q_0``), the sizing primitives on synthetic
inputs, and the seeds. The pilot checks (calibration ``R``, the ``c1`` selections, the paired
gate's and the detection check's pass probabilities) read
:data:`tests.studies.riesz_point_pilot.DRAWS_CSV` and skip until the pilot is committed.
"""

from __future__ import annotations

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


def test_the_seeds_are_fresh() -> None:
    roots = {r.seed for r in registered()} | {r.resampling_seed for r in registered()}
    assert study.SEED not in roots and study.RESAMPLING_SEED not in roots
    assert study.SLUG not in {r.slug for r in registered()}


# ---------------------------------------------------------------------------- pilot readings


def _pilot() -> pd.DataFrame:
    if not pilot.DRAWS_CSV.exists():
        pytest.skip("the riesz-point pilot is not committed yet")
    return pd.read_csv(pilot.DRAWS_CSV)


def test_the_pilot_sizes_calibration_within_the_declared_r() -> None:
    table = _pilot()
    rows = []
    for arm in ("A-both", "D-both"):
        for estimand in study.CALIBRATION_ESTIMANDS:
            group = table.loc[
                (table["n"] == study.CALIBRATION_N)
                & (table["arm"] == arm)
                & (table["estimand"] == estimand)
            ]
            ratio, ratio_sd = sizing.se_ratio_bootstrap(
                group["estimate"].to_numpy(), group["std_error"].to_numpy(), seed=study.SEED
            )
            rows.append(
                sizing.CalibrationRow(
                    f"{arm}/{estimand}", len(group), ratio, ratio_sd, int(group["covered"].sum())
                )
            )
    sized = sizing.size_calibration(rows)
    assert sized["R"] is not None and sized["R"] <= study.PROPERTY_REPLICATES, sized
    assert not sized["extend"], sized


def test_the_pilot_records_the_c1_selections() -> None:
    _pilot()
    selections = pd.read_csv(pilot.SELECTIONS_CSV)
    assert set(selections["arm"]) == {"D-both", "D-Qwrong", "C-additive"}
    assert (selections.groupby(["n", "arm", "member"])["count"].sum() > 0).all()


def test_the_paired_gate_and_detection_pass_with_probability_95() -> None:
    table = _pilot()
    positive: dict[tuple[str, int], np.ndarray] = {}
    control: dict[tuple[str, int], np.ndarray] = {}
    for n in study.GATED_RUNGS:
        for e in study.SEPARATION_ESTIMANDS:
            for arm, target in (("D-Qwrong", positive), ("C-additive", control)):
                group = table.loc[
                    (table["n"] == n) & (table["arm"] == arm) & (table["estimand"] == e)
                ].sort_values("replicate")
                target[(e, n)] = group["raw_error"].to_numpy()
    limits = {(e, n): study.ADDITIVE_LIMITS[e] for e, n in positive}
    reading = sizing.paired_separation(
        positive, control, limits, study.PROPERTY_REPLICATES, seed=study.RESAMPLING_SEED
    )
    assert reading["gate"] >= 0.95 and reading["detection"] >= 0.95, reading
