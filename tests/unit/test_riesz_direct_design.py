"""The pre-run design of the ``riesz-direct`` study (R1 plan 5.1, 5.3).

Recomputed here: the truths of DL-point, DL-mar, DL-na and DL-mtp by two quadrature routes and
against the plan; the exact projection of ``alpha_0`` on the default sieve at each rung's
``J(n)`` (below 0.10 for every gated arm; P-cap's near 0.17 is reported); DL-mtp's ratio
suprema; the R-additive floors and C-fixed's and R-additive's expected readings (the
``flexvar3.py`` method with the declared ``FLEX`` at its limit); ``FLEX``'s bounded rate check
(part 1 of the outcome-limit check) and its four mutation witnesses, each built through the
driver's own :class:`~tests.studies._riesz_flex.Flex`; the independent reconstruction of a
stored direct fit that audits the pilot's statistic, against a live fit. The pilot checks
(calibration ``R``, the level gate, the outcome-limit statistic, the audit units) read
:mod:`tests.studies.riesz_direct_pilot`'s tables and skip until the pilot is committed.
"""

from __future__ import annotations

import functools
import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from tests.studies import _riesz_flex as flex
from tests.studies import _riesz_laws as laws
from tests.studies import riesz_direct as study
from tests.studies import riesz_direct_pilot as pilot
from tests.studies import riesz_direct_properties as properties
from tests.studies import riesz_sizing as sizing
from tests.studies import riesz_study_tools as tools
from tests.studies.evidence.registry import registered

pytestmark = pytest.mark.xdist_group("riesz_direct_design")

ROUTE_TOLERANCE = 1e-5
PLAN_TOLERANCE = 5e-4
#: The projection error a gated dense arm must stay below at every rung (plan 5.1).
PROJECTION_CEILING = 0.10
#: Part 1a of the rate check on the kinked laws, and its in-span bound (plan 5.1).
RATE_CEILING = 0.01
IN_SPAN_CEILING = 0.005
#: Part 1b: the error at n = 4,000 over the error at n = 1,000.
RATE_RATIO = 0.6
#: Part 2: the outcome-limit statistic's bound, in SD units.
LIMIT_STATISTIC = 0.10
#: The R-additive floors must sit above the level threshold by this much (plan 5.3).
FLOOR_MINIMUM = 0.25
#: A fitted error may undershoot the exact floor only by grid rounding.
FLOOR_SLACK = 1e-9


def _terms(n: int) -> int:
    return max(4, flex.fifth_root(tools.training_size(n)))


def _projection_error(law: str, n: int) -> dict[Any, float]:
    terms = _terms(n)
    if law == "dl_mtp":
        dose = laws.dose_grid()
        columns = tools.cosine_tensor_on_grid(
            [(dose.w1 + 1.0) / 2.0, laws.dose_cdf(dose.a)], dose.w3, terms
        )
        out = {}
        for policy in laws.POLICIES:
            alpha = laws.ratio(policy, dose.a, dose.w1, dose.w3)
            out[policy] = tools.relative_error(
                tools.projection(columns, alpha, dose.weight), alpha, dose.weight
            )
        return out
    arm_law = study.ARM_LAWS[law]
    grid = laws.arm_grid(arm_law)
    parts = laws.arm_parts(arm_law, grid)
    columns = tools.cosine_tensor_on_grid([grid.u1, grid.u2], grid.w3, terms)
    return {
        a: tools.relative_error(
            tools.projection(columns, parts["alpha"][a], grid.weight * parts["fit"][a]),
            parts["alpha"][a],
            grid.weight * parts["fit"][a],
        )
        for a in (1, 0)
    }


# ---------------------------------------------------------------------------- truths


@pytest.mark.parametrize("law", ("dl_point", "dl_mar", "dl_na"))
def test_the_arm_truths_agree_by_two_routes(law: str) -> None:
    coarse = laws.arm_truths(study.ARM_LAWS[law])
    dense = laws.arm_truths(study.ARM_LAWS[law], laws.DENSE, dense=True)
    for key, value in coarse.items():
        assert dense[key] == pytest.approx(value, abs=ROUTE_TOLERANCE), (law, key)


def test_the_truths_match_the_plan() -> None:
    point, mar = study.ARM_TRUTHS["dl_point"], study.ARM_TRUTHS["dl_mar"]
    assert point["ate"] == pytest.approx(0.153333, abs=1e-6)
    assert point["var_ate"] == pytest.approx(1.09892, abs=1e-5)
    assert mar["ate"] == pytest.approx(point["ate"], abs=1e-12)
    assert mar["var_ate"] == pytest.approx(1.53355, abs=1e-5)
    assert study.ARM_TRUTHS["dl_na"]["ate"] == pytest.approx(0.164005, abs=1e-6)


def test_the_dose_truths_agree_by_two_routes() -> None:
    coarse = laws.dose_truths()
    dense = laws.dose_truths(laws.DENSE, dense=True)
    for key, value in coarse.items():
        assert dense[key] == pytest.approx(value, abs=ROUTE_TOLERANCE), key
    for policy in laws.POLICIES:
        assert coarse[f"mass_{policy}"] == pytest.approx(1.0, abs=ROUTE_TOLERANCE), policy
    assert coarse["smooth"] == pytest.approx(1.631391, abs=1e-6)
    assert coarse["cap"] == pytest.approx(1.705231, abs=1e-6)


def test_the_kinked_truth_reads_a_monte_carlo() -> None:
    frame = laws.DL_POINT.draw(400_000, 13)
    w = frame.loc[:, ["W1", "W2", "W3"]].to_numpy()
    effect = laws.DL_POINT.q(1.0, *w.T) - laws.DL_POINT.q(0.0, *w.T)
    se = float(np.std(effect) / np.sqrt(len(w)))
    assert abs(float(np.mean(effect)) - study.ARM_TRUTHS["dl_point"]["ate"]) < 4.0 * se


# ---------------------------------------------------------------------------- the dictionary


@pytest.mark.parametrize("law", ("dl_point", "dl_mar", "dl_na"))
def test_every_gated_arm_is_within_the_projection_ceiling(law: str) -> None:
    for n in study.LADDER:
        for a, error in _projection_error(law, n).items():
            assert error < PROJECTION_CEILING, (law, n, a, error)


def test_dl_mtp_smooth_is_gated_and_cap_is_reported() -> None:
    smooth = [_projection_error("dl_mtp", n)["smooth"] for n in study.LADDER]
    cap = [_projection_error("dl_mtp", n)["cap"] for n in study.LADDER]
    assert smooth[0] == pytest.approx(0.063, abs=PLAN_TOLERANCE)
    assert smooth[-1] == pytest.approx(0.049, abs=PLAN_TOLERANCE)
    assert max(smooth) < PROJECTION_CEILING
    assert all(c == pytest.approx(0.17, abs=0.01) for c in cap)
    assert study.GATED["dl_mtp"] == "smooth"
    assert all(
        name in study.PROPERTY_CELLS["reported"]
        for name in (study.cell("dl_mtp", "D-sieve", "cap", n) for n in study.LADDER)
    )


def test_the_dose_ratios_have_the_declared_suprema() -> None:
    grid = laws.dose_grid(laws.DENSE, dense=True)
    assert laws.ratio_supremum("smooth") == pytest.approx(2.0, abs=1e-12)
    assert laws.ratio_supremum("cap") == pytest.approx(2.40, abs=0.001)
    for policy in laws.POLICIES:
        values = laws.ratio(policy, grid.a, grid.w1, grid.w3)
        assert values.max() <= laws.ratio_supremum(policy) + 1e-9
        assert values.max() > laws.ratio_supremum(policy) - 0.01


def test_r_additive_floors_are_above_the_level_threshold() -> None:
    floors = tools.arm_floor(laws.NA, "additive")
    assert floors[1] == pytest.approx(0.263, abs=PLAN_TOLERANCE)
    assert floors[0] == pytest.approx(0.309, abs=PLAN_TOLERANCE)
    assert min(floors.values()) > FLOOR_MINIMUM > study.LEVEL_THRESHOLD


@pytest.mark.parametrize("replicate", (0, 1))
def test_an_r_additive_fit_never_beats_its_floor(replicate: int) -> None:
    frame = study.draw("dl_na", 1_000, 900 + replicate)
    result = study.fit("dl_na", "R-additive", frame, 77 + replicate)
    reading = tools.read_arm(result, laws.NA)
    floors = tools.arm_floor(laws.NA, "additive")
    for a in (1, 0):
        assert reading.errors[str(a)] >= floors[a] - FLOOR_SLACK, (a, reading.errors)


def _expected_reading(law: laws.ArmLaw, dictionary: str, n: int) -> tuple[float, float]:
    """A fixed dictionary's limit ATE bias in SD units and the SE ratio of its curve-only SE.

    The ``flexvar3.py`` method: the declared ``FLEX`` at its population limit, the fixed
    dictionary's representer limit (the projection of ``alpha_0`` on its span), and the
    first-order term ``c' I^{-1} S_Q`` the fixed dictionary's curve omits.
    """
    grid = laws.arm_grid(law)
    parts = laws.arm_parts(law, grid)
    truths = laws.arm_truths(law)
    m = tools.training_size(n)
    learner = flex.declared(m)
    basis = learner.design_from_u([grid.u1, grid.u2], grid.w3[:, None], learner.knots(m))
    columns = tools.dictionary_on_grid(dictionary, grid)
    bias, omitted = 0.0, {}
    for a, sign in ((1, 1.0), (0, -1.0)):
        weight = grid.weight * parts["fit"][a]
        q, alpha = parts["q"][a], parts["alpha"][a]
        limit = tools.projection(columns, alpha, weight)
        q_bar = expit(basis @ learner._solve(basis, q, weight, learner.total_penalty(m) / m))
        bias += sign * float(np.sum(weight * (limit - alpha) * (q - q_bar)))
        information = (basis * (weight * q_bar * (1.0 - q_bar))[:, None]).T @ basis
        score = (basis * (weight * (limit - alpha) * q_bar * (1.0 - q_bar))[:, None]).sum(axis=0)
        omitted[a] = basis @ np.linalg.solve(information + 1e-12 * np.eye(basis.shape[1]), score)
    curve, total = 0.0, 0.0
    for a, sign in ((1, 1.0), (0, -1.0)):
        q = parts["q"][a]
        for y, probability in ((1.0, q), (0.0, 1.0 - q)):
            mass = grid.weight * parts["fit"][a] * probability
            d = (parts["q"][1] - parts["q"][0] - truths["ate"]) + sign * (y - q) * parts["alpha"][a]
            curve += float(np.sum(mass * d**2))
            total += float(np.sum(mass * (d + sign * omitted[a] * (y - q)) ** 2))
    return bias / float(np.sqrt(curve / n)), float(np.sqrt(curve / total))


def test_c_fixed_expected_reading_is_the_declared_one() -> None:
    for n, (bias, ratio) in study.C_FIXED_EXPECTED.items():
        got = _expected_reading(laws.DL_POINT, "main", n)
        assert got[0] == pytest.approx(bias, abs=1e-4), n
        assert got[1] == pytest.approx(ratio, abs=1e-3), n


def test_r_additive_expected_reading_is_the_declared_one() -> None:
    low, high = study.R_ADDITIVE_EXPECTED["bias_sd"]
    for n in study.LADDER:
        bias, ratio = _expected_reading(laws.NA, "additive", n)
        assert low - 1e-4 <= bias <= high + 1e-4, n
        assert ratio == pytest.approx(study.R_ADDITIVE_EXPECTED["se_ratio"][0], abs=1e-3), n


# ---------------------------------------------------------------------------- FLEX rate check


def _rate_parts(law: str, learner_of: Any) -> set[str]:
    """The parts of the bounded rate check that ``learner_of(m)`` fails on ``law``."""
    target = None if law == "dl_mtp" else study.ARM_LAWS[law]
    errors = {
        n: tools.limit_errors(target, tools.training_size(n), learner_of(tools.training_size(n)))
        for n in study.LADDER
    }
    failed = set()
    ceiling = RATE_CEILING if law in ("dl_point", "dl_mar") else IN_SPAN_CEILING
    if max(max(e.values()) for e in errors.values()) > ceiling:
        failed.add("1a")
    if law in ("dl_point", "dl_mar"):
        first, last = errors[study.LADDER[0]], errors[study.LADDER[-1]]
        if any(last[a] > RATE_RATIO * first[a] for a in first):
            failed.add("1b")
    return failed


@pytest.mark.parametrize("law", study.LAWS)
def test_the_declared_flex_passes_the_rate_check(law: str) -> None:
    binary = law != "dl_mtp"
    assert _rate_parts(law, lambda m: flex.declared(m, binary=binary)) == set()


def test_the_rate_check_reproduces_the_plan_on_dl_point() -> None:
    errors = [tools.limit_errors(laws.DL_POINT, tools.training_size(n)) for n in study.LADDER]
    assert [round(e[1], 4) for e in errors] == [0.0058, 0.0048, 0.0026]
    assert [round(e[0], 4) for e in errors] == [0.0047, 0.0044, 0.0021]


@pytest.mark.parametrize("witness", flex.WITNESSES, ids=lambda w: w.name)
@pytest.mark.parametrize("law", ("dl_point", "dl_mar"))
def test_each_witness_fails_its_parts(law: str, witness: flex.Witness) -> None:
    failed = _rate_parts(law, lambda m: flex.witness_flex(witness, m))
    expected = {part for part in witness.fails if part != "2"}
    assert expected <= failed, (law, witness.name, failed)


def test_the_witnesses_change_the_learner_the_driver_fits() -> None:
    m = tools.training_size(4_000)
    declared = flex.declared(m)
    for witness in flex.WITNESSES:
        mutated = flex.witness_flex(witness, m)
        assert type(mutated) is type(declared)
        assert mutated.get_params() != declared.get_params(), witness.name


# ---------------------------------------------------------------------------- the audit


def _rebuild(
    fold: dict[str, Any],
    names: tuple[str, ...],
    axes: dict[str, tuple[np.ndarray, np.ndarray]],
    cells: np.ndarray,
) -> np.ndarray:
    """A fold's default dictionary at the grid, from its stored ``J``, levels and ECDF values.

    Written from the dictionary's definition (the column 1, then the cosine tensor of the
    ECDF-scaled continuous columns crossed with the joint levels, the level index fastest),
    not from the engine's code.
    """
    block = np.ones((len(cells), 1))
    for name in names:
        values, abscissae = axes[name]
        u = np.asarray(fold["ecdf"][name])[np.searchsorted(abscissae, values)]
        factor = np.column_stack(
            [np.ones_like(u)]
            + [np.sqrt(2.0) * np.cos(np.pi * j * u) for j in range(1, fold["terms"])]
        )
        block = (block[:, :, None] * factor[:, None, :]).reshape(len(u), -1)
    levels = [level[0] for level in fold["levels"]]
    indicators = np.column_stack([(cells == level).astype(float) for level in levels])
    crossed = (block[:, :, None] * indicators[:, None, :]).reshape(len(cells), -1)
    return np.column_stack([np.ones(len(cells)), crossed])


def _audit(law: str, n: int, fits: list[dict[str, Any]]) -> tuple[dict[str, float], float]:
    """The representer errors and the declared statistic of the gated estimand, recomputed."""
    m = tools.training_size(n)
    if law == "dl_mtp":
        dose = laws.dose_grid()
        axes = {"W1": (dose.w1, np.unique(dose.w1)), "A": (dose.a, np.unique(dose.a))}
        basis = [_rebuild(f, ("W1", "A"), axes, dose.w3) for f in fits]
        alpha0 = laws.ratio("smooth", dose.a, dose.w1, dose.w3)
        gap = laws.dose_mean(dose.a, dose.w1, dose.w3) - tools.cached_dose_limits(m)["declared"]
        member = "0.0"
        fitted = [
            b / np.asarray(f["members"][member]["scales"]) @ np.asarray(f["members"][member]["rho"])
            for b, f in zip(basis, fits, strict=True)
        ]
        errors = {
            "smooth": float(np.mean([tools.relative_error(x, alpha0, dose.weight) for x in fitted]))
        }
        sd = float(np.sqrt(laws.dose_truths()["var_smooth"] / n))
        statistic = float(np.mean([np.sum(dose.weight * (x - alpha0) * gap) for x in fitted])) / sd
        return errors, statistic
    arm_law = study.ARM_LAWS[law]
    grid = laws.arm_grid(arm_law)
    parts = laws.arm_parts(arm_law, grid)
    axes = {"W1": (grid.w1, np.unique(grid.w1)), "W2": (grid.w2, np.unique(grid.w2))}
    basis = [_rebuild(f, ("W1", "W2"), axes, grid.w3) for f in fits]
    limit = tools.cached_arm_limits(arm_law, m)["declared"]
    errors, total = {}, 0.0
    for a, sign in ((1, 1.0), (0, -1.0)):
        member = f"{float(a)}"
        weight = grid.weight * parts["fit"][a]
        fitted = [
            b / np.asarray(f["members"][member]["scales"]) @ np.asarray(f["members"][member]["rho"])
            for b, f in zip(basis, fits, strict=True)
        ]
        errors[str(a)] = float(
            np.mean([tools.relative_error(x, parts["alpha"][a], weight) for x in fitted])
        )
        total += sign * float(
            np.mean(
                [
                    np.sum(weight * (x - parts["alpha"][a]) * (parts["q"][a] - limit[a]))
                    for x in fitted
                ]
            )
        )
    sd = float(np.sqrt(laws.arm_truths(arm_law)["var_ate"] / n))
    return errors, total / sd


@pytest.mark.parametrize("law", ("dl_point", "dl_mtp"))
def test_the_audit_reconstruction_matches_a_live_fit(law: str) -> None:
    n = 1_000
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = study.fit(law, "D-sieve", study.draw(law, n, 31), 32)
    reading = study.read(law, result)
    errors, statistic = _audit(law, n, pilot.stored_fits(law, result))
    for member, value in errors.items():
        assert value == pytest.approx(reading.errors[member], rel=1e-9, abs=1e-12)
    assert statistic == pytest.approx(
        reading.statistic["declared"][study.GATED[law]], rel=1e-9, abs=1e-12
    )


# ---------------------------------------------------------------------------- declaration


def test_the_declared_cells_are_what_the_driver_writes() -> None:
    written = {
        (family, name)
        for group, n in properties.GROUPS
        for family, name, *_ in properties._cells(group, n)
    }
    declared = {(f, c) for f, cells in study.PROPERTY_CELLS.items() for c in cells}
    assert written == declared


def test_the_seeds_are_the_study_s_own() -> None:
    """The study is registered once, and no other registered study shares its seed roots."""
    others = [r for r in registered() if r.slug != study.SLUG]
    roots = {r.seed for r in others} | {r.resampling_seed for r in others}
    assert study.SEED not in roots and study.RESAMPLING_SEED not in roots
    assert [r.slug for r in registered()].count(study.SLUG) == 1


# ---------------------------------------------------------------------------- pilot readings


def _pilot() -> pd.DataFrame:
    if not pilot.DRAWS_CSV.exists():
        pytest.skip("the riesz-direct pilots are not committed yet")
    return pd.read_csv(pilot.DRAWS_CSV)


def _calibration_rows(
    table: pd.DataFrame, pilot_name: str, n: int
) -> list[sizing.CalibrationDraws]:
    rows = []
    for law in study.LAWS:
        group = table.loc[
            (table["pilot"] == pilot_name)
            & (table["law"] == law)
            & (table["n"] == n)
            & (table["replicate"] < pilot.DRAWS[pilot_name])
        ].sort_values("replicate")
        estimand = study.GATED[law]
        rows.append(
            sizing.CalibrationDraws(
                law,
                group["estimate"].to_numpy(float),
                group["std_error"].to_numpy(float),
                group["oracle"].to_numpy(float),
                study.truth(law, estimand),
                study.variance(law, estimand),
                n,
                group["covered"].to_numpy(bool),
                group=law,
            )
        )
    return rows


#: The pilot's control-variate ratios (plan rev 8, 5.3), with the bootstrap SD the plan prints.
CV_PILOT = {"dl_point": 0.9706, "dl_mar": 0.9660, "dl_mtp": 0.9832, "dl_na": 0.9719}
#: The reported n trend at n = 1,000 and 2,000 (plan rev 8, 5.1), read on the representer
#: pilot's 1,200 draws per rung (design review S1; rev 8 printed the 200-draw readings 0.917,
#: 0.947, 0.973, 0.957 and 0.957, 0.932, 0.986, 0.966).
CV_TREND = {
    1_000: {"dl_point": 0.9156, "dl_mar": 0.9344, "dl_mtp": 0.9781, "dl_na": 0.9626},
    2_000: {"dl_point": 0.9672, "dl_mar": 0.9496, "dl_mtp": 0.9841, "dl_na": 0.966},
}


def test_the_calibration_family_passes_on_the_control_variate_leg_at_the_declared_r() -> None:
    rows = _calibration_rows(_pilot(), "calibration", study.CALIBRATION_N)
    boot = sizing.bootstrap_ratios(rows, seed=study.SEED)
    reading = sizing.family_probability(rows, study.PROPERTY_REPLICATES, seed=study.SEED, boot=boot)
    for row in rows:
        assert reading["ratios"][row.name] == pytest.approx(CV_PILOT[row.name], abs=5e-4)
        bias = sizing.standardized_bias(row)
        assert abs(bias) <= 0.05, (row.name, bias)
        assert sizing.coverage_centre_consistent(row, reading["ratios"][row.name], bias), row.name
    assert reading["family"] >= sizing.FAMILY_TARGET, reading
    assert sizing.size_family(rows, seed=study.SEED)["R"] <= study.PROPERTY_REPLICATES


#: The calibration family's probability on the empirical leg at R (design review B3): below
#: 0.95 up to the 40,000 ceiling. The owner adopted the control-variate leg (2026-11-30); the
#: empirical leg is reported beside it.
EMPIRICAL_FAMILY = {4_800: 0.110, 12_000: 0.292, 40_000: 0.501}


def test_the_empirical_leg_is_computed_beside_the_control_variate_leg() -> None:
    """Reported beside the adopted control-variate leg (plan 5.1; design review B3): no R up to
    the ceiling sizes the empirical leg."""
    rows = _calibration_rows(_pilot(), "calibration", study.CALIBRATION_N)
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


def test_the_control_variate_trend_is_the_reported_one() -> None:
    table = _pilot()
    for n, expected in CV_TREND.items():
        for row in _calibration_rows(table, "representer", n):
            ratio = sizing.cv_ratio(row.estimate, row.std_error, row.oracle, row.var_eff, n)
            assert ratio == pytest.approx(expected[row.name], abs=2e-4), (n, row.name)


def test_the_representer_pilot_is_extended_to_1200_draws() -> None:
    """Design review S1: 1,200 draws per law at n = 1,000 and 2,000."""
    table = _pilot()
    representer = table.loc[table["pilot"] == "representer"]
    assert pilot.REPRESENTER_DRAWS == 1_200
    assert (representer.groupby(["law", "n"]).size() == pilot.REPRESENTER_DRAWS).all()
    assert len(representer.groupby(["law", "n"])) == len(study.LAWS) * 2


#: The laws whose root-n rate rows gate (the arm laws; DL-mtp's ladder gates bias only).
RATE_LAWS = ("dl_point", "dl_mar", "dl_na")
#: The designed pass probabilities at the declared R = 4,800 (design review S1): the 12 bias cells and the 6
#: rate rows read jointly (predictive), the calibration family on the control-variate leg, and
#: their product, the study's chance of no designed false red (the level gate reads 1.0).
DESIGNED = {"ladder": 0.971, "calibration": 0.984, "study": 0.955}
#: The R at which the study's product first reaches 0.95, the declared R (adopted).
STUDY_R_AT_95 = 4_800


def _ladder_draws(table: pd.DataFrame) -> dict[tuple[str, int], tuple[np.ndarray, np.ndarray]]:
    out = {}
    for law in study.LAWS:
        for n in study.LADDER:
            name = "calibration" if n == study.CALIBRATION_N else "representer"
            group = table.loc[
                (table["pilot"] == name)
                & (table["law"] == law)
                & (table["n"] == n)
                & (table["replicate"] < pilot.DRAWS[name])
            ]
            out[(law, n)] = (
                (group["estimate"] - group["truth"]).to_numpy(float),
                group["std_error"].to_numpy(float),
            )
    return out


#: The joint reading averages this many simulation seeds, each with a ladder bootstrap of
#: :data:`LADDER_BOOTSTRAP` (repeat review N-a: one seed's Monte Carlo error is the size of the
#: margin between R steps).
STUDY_SEEDS = 8
LADDER_BOOTSTRAP = 4_000


@functools.cache
def _study_reading(replicates: int) -> dict[str, Any]:
    table = _pilot()
    draws = _ladder_draws(table)
    rows = _calibration_rows(table, "calibration", study.CALIBRATION_N)
    readings = []
    for offset in range(STUDY_SEEDS):
        seed = study.SEED + offset
        ladder = sizing.ladder_family_probability(
            draws, study.LADDER, RATE_LAWS, replicates, seed=seed, boot=LADDER_BOOTSTRAP
        )
        calibration = sizing.family_probability(rows, replicates, seed=seed)["family"]
        readings.append(
            {
                "ladder": ladder["predictive"]["family"],
                "plugin": ladder["plugin"]["family"],
                "calibration": calibration,
                "study": ladder["predictive"]["family"] * calibration,
                "per_row": ladder["predictive"]["per_row"],
            }
        )
    out: dict[str, Any] = {
        key: float(np.mean([r[key] for r in readings]))
        for key in ("ladder", "plugin", "calibration", "study")
    }
    out["study_sd"] = float(np.std([r["study"] for r in readings], ddof=1))
    out["per_row"] = {
        name: float(np.mean([r["per_row"][name] for r in readings]))
        for name in readings[0]["per_row"]
    }
    return out


def test_the_bias_cells_and_rate_rows_are_read_jointly() -> None:
    """Design review S1: the 12 bias cells and 6 rate rows on one simulation, at the declared R.

    Plug-in, every row passes; with the pilot's uncertainty the DL-mar spread slope (pilot
    -0.553) binds. The study's chance is the product with the calibration family (read on a
    separate bootstrap; the n = 4,000 bias and calibration cells share draws, so the product is
    an approximation)."""
    reading = _study_reading(study.PROPERTY_REPLICATES)
    assert reading["plugin"] >= sizing.FAMILY_TARGET
    for key in DESIGNED:
        assert reading[key] == pytest.approx(DESIGNED[key], abs=0.003), key
    per_row: dict[str, float] = reading["per_row"]
    binding = min(per_row, key=lambda name: per_row[name])
    assert binding == "rate[dl_mar,spread]"
    assert study.PROPERTY_REPLICATES == STUDY_R_AT_95
    below = _study_reading(STUDY_R_AT_95 - sizing.R_STEP)
    # The seed average at 4,400 reads 0.945, about 4 seed-average SEs short of 0.95.
    assert below["study"] + 2 * below["study_sd"] / np.sqrt(STUDY_SEEDS) < sizing.FAMILY_TARGET


#: The fresh-draw check of DL-point's coverage at n = 4,000 (design review S2): draws 1,200 to
#: 2,399 of the calibration pilot's stream cover 1,129 times.
FRESH_COVERED = 1_129
#: The calibration family at R = 4,800 when the coverage leg reads the pilot's own coverage
#: instead of the normal-theory centre: on the first 1,200 DL-point draws, and with the fresh
#: draws pooled (DL-point's row 0.574 and 0.836).
PILOT_COVERAGE_FAMILY = {"first": 0.413, "pooled": 0.603}


def test_dl_point_coverage_on_fresh_draws_holds_the_normal_theory_centre() -> None:
    """S2: the coverage leg is sized at the normal-theory centre (0.943 for DL-point), where the
    first 1,200 pilot draws read 0.932. Fresh draws on the same stream read 0.941, and their
    exact 99% interval holds the centre. Both readings of the coverage leg are reported."""
    table = _pilot()
    fresh = table.loc[
        (table["pilot"] == "calibration")
        & (table["law"] == "dl_point")
        & (table["replicate"] >= pilot.PILOT_DRAWS)
    ]
    assert len(fresh) == pilot.FRESH_DRAWS["dl_point"] - pilot.PILOT_DRAWS
    rows = _calibration_rows(table, "calibration", study.CALIBRATION_N)
    (row,) = (r for r in rows if r.name == "dl_point")
    ratio = sizing.cv_ratio(row.estimate, row.std_error, row.oracle, row.var_eff, row.n)
    centre = float(np.asarray(sizing.normal_coverage(ratio, sizing.standardized_bias(row))))
    covered = int(fresh["covered"].sum())
    assert covered == FRESH_COVERED
    low, high = sizing.clopper_pearson(covered, len(fresh))
    assert low <= centre <= high
    assert row.covered.mean() < centre < covered / len(fresh) + 0.01
    reading = sizing.family_probability(
        rows, study.PROPERTY_REPLICATES, seed=study.SEED, coverage_from="pilot"
    )
    assert reading["family"] == pytest.approx(PILOT_COVERAGE_FAMILY["first"], abs=0.005)
    every = table.loc[(table["pilot"] == "calibration") & (table["law"] == "dl_point")]
    pooled = [
        sizing.CalibrationDraws(
            "dl_point",
            every["estimate"].to_numpy(float),
            every["std_error"].to_numpy(float),
            every["oracle"].to_numpy(float),
            row.truth,
            row.var_eff,
            row.n,
            every["covered"].to_numpy(bool),
            group="dl_point",
        ),
        *(r for r in rows if r.name != "dl_point"),
    ]
    reading = sizing.family_probability(
        pooled, study.PROPERTY_REPLICATES, seed=study.SEED, coverage_from="pilot"
    )
    assert reading["family"] == pytest.approx(PILOT_COVERAGE_FAMILY["pooled"], abs=0.005)


def _frames(law: str) -> Any:
    return (
        pilot.draw(("calibration", law, study.CALIBRATION_N, r)) for r in range(pilot.PILOT_DRAWS)
    )


@functools.cache
def _moments(law: str, mutate: str | None) -> sizing.OracleMoments:
    estimand = study.GATED[law]
    if law == "dl_mtp":
        return sizing.pooled_moments(
            tools.dose_phi(f, study.DOSE_TRUTHS, mutate)[estimand] for f in _frames(law)
        )
    arm_law, truths = study.ARM_LAWS[law], study.ARM_TRUTHS[law]
    return sizing.pooled_moments(
        tools.arm_phi(arm_law, f, truths, mutate)[estimand] for f in _frames(law)
    )


@pytest.mark.parametrize("law", study.LAWS)
def test_the_oracle_condition_holds_on_the_pilot_rows(law: str) -> None:
    _pilot()
    var_eff = study.variance(law, study.GATED[law])
    reading = sizing.oracle_condition(_moments(law, None), var_eff)
    assert reading["passed"], reading
    # The two mutations the plan names must fail: the residual term dropped, var_eff x 0.96.
    assert not sizing.oracle_condition(_moments(law, None), 0.96 * var_eff)["passed"]
    assert not sizing.oracle_condition(_moments(law, "drop_residual"), var_eff)["passed"]
    flipped = sizing.oracle_condition(_moments(law, "flip_control"), var_eff)
    # A control-arm sign flip changes the variance and is caught; DL-mtp has no control arm,
    # and flipping its shift term preserves the variance, the harmless kind of error.
    assert flipped["passed"] is (law == "dl_mtp"), (law, flipped)


def test_the_c1_edge_shares_are_reported() -> None:
    _pilot()
    selections = pd.read_csv(pilot.SELECTIONS_CSV)
    top, bottom = max(selections["c1"]), min(selections["c1"])

    def share(law: str, pilot_name: str, value: float, member: str, n: int) -> float:
        group = selections.loc[
            (selections["law"] == law)
            & (selections["pilot"] == pilot_name)
            & (selections["member"].astype(str) == member)
            & (selections["n"] == n)
        ]
        return float(group.loc[group["c1"] == value, "count"].sum() / group["count"].sum())

    # Plan rev 8, 5.1: the top value in 39% of DL-mar control-arm fits at n = 4,000 (78% at
    # n = 1,000 on the 1,200-draw representer pilot, as on its first 200), the bottom value in
    # every DL-mtp P-smooth fit.
    assert share("dl_mar", "calibration", top, "0", 4_000) == pytest.approx(0.39, abs=0.01)
    assert share("dl_mar", "representer", top, "0", 1_000) == pytest.approx(0.78, abs=0.01)
    assert share("dl_mtp", "calibration", bottom, "smooth", 4_000) == pytest.approx(1.0, abs=0.01)


def test_the_level_gate_passes_with_probability_95() -> None:
    table = _pilot()
    group = table.loc[(table["pilot"] == "calibration") & (table["law"] == "dl_na")]
    for member in ("1", "0"):
        probability = sizing.level_gate(
            group[f"error_{member}"].to_numpy(), study.PROPERTY_REPLICATES, study.LEVEL_THRESHOLD
        )
        assert probability >= 0.95, (member, probability)


def test_the_outcome_limit_statistic_is_small_and_the_rev2_witness_is_not() -> None:
    table = _pilot()
    rev2 = next(w for w in flex.WITNESSES if "2" in w.fails)
    for (law, n), group in table.groupby(["law", "n"]):
        assert abs(group["statistic[declared]"].mean()) <= LIMIT_STATISTIC, (law, n)
    point = table.loc[table["law"] == "dl_point"]
    assert point.groupby("n")[f"statistic[{rev2.name}]"].mean().abs().max() > LIMIT_STATISTIC


def test_the_pilot_records_every_selection() -> None:
    _pilot()
    selections = pd.read_csv(pilot.SELECTIONS_CSV)
    assert set(selections["law"]) == set(study.LAWS)


def test_the_audit_units_recompute_the_stored_statistic() -> None:
    _pilot()
    for unit in json.loads(pilot.AUDIT_JSON.read_text()):
        errors, statistic = _audit(unit["law"], unit["n"], unit["fits"])
        gated = study.GATED[unit["law"]]
        assert statistic == pytest.approx(unit["statistic"][gated], rel=1e-8, abs=1e-10), unit[
            "law"
        ]
        for member, value in errors.items():
            assert value == pytest.approx(unit["errors"][member], rel=1e-8), unit["law"]


# ---------------------------------------------------------------- failure accounting (review B1)

ACCOUNTED_DRAWS = 1_000
LOST_GROUPS = (
    "dl_na_n1000",
    "dl_mtp_n1000",
    f"dl_point_n{study.CALIBRATION_N}",
    f"dl_na_n{study.CALIBRATION_N}",
    f"invalid_n{study.CALIBRATION_N}",
)


def _synthetic_cells() -> list[tools.SyntheticCell]:
    """Every declared cell passing its own verdict: unbiased root-n positives, D-sieve's DL-na
    representer error about 0.13 and R-additive's 0.30, C-invalid's SE at 0.06."""
    rng = np.random.default_rng(9)
    out = []
    for group, n in properties.GROUPS:
        for family, name, role, law, arm, estimand in properties._cells(group, n):
            level = 0.30 if arm == "R-additive" else 0.13
            extra = {
                "representer_error_a": level + rng.normal(0.0, 0.02, ACCOUNTED_DRAWS),
                "representer_error_b": level + rng.normal(0.0, 0.02, ACCOUNTED_DRAWS),
                "limit_statistic": 0.0,
            }
            out.append(
                tools.SyntheticCell(
                    family,
                    name,
                    role,
                    f"{group}_n{n}",
                    n,
                    study.truth(law, estimand),
                    float(np.sqrt(study.variance(law, estimand) / n)),
                    se_factor=0.06 if name.endswith("__plugin_only_control") else 1.0,
                    extra=extra,
                )
            )
    return out


@functools.cache
def _accounted() -> tuple[pd.DataFrame, pd.DataFrame]:
    from tests.studies.evidence import property_failures as pf

    cells = _synthetic_cells()
    rows = tools.synthetic_rows(cells, ACCOUNTED_DRAWS, seed=6)
    kept, records = tools.lose_draws(rows, cells, LOST_GROUPS, replicate=11)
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
        ("root_n_and_efficiency", {"bias equivalent"}),
        ("representer_level", {"representer level"}),
        ("oracle_condition", {"oracle condition"}),
        ("ladder_bias", None),
        ("root_n_rate", None),
    ],
)
def test_a_lost_draw_is_accounted_on_the_family_rule(family: str, legs: set[str] | None) -> None:
    """B1: a lost draw is accounted by the family's declared rule and leaves every passing row
    green; ``root_n_and_efficiency`` reads its bias clause alone (no coverage floor or SE
    sanity clause, which its verdict does not gate)."""
    from tests.studies.evidence import property_failures as pf

    summary, accounting = _accounted()
    gated = summary.loc[(summary["property"] == family) & (summary["role"] != "diagnostic")]
    assert len(gated) and gated["passed"].astype(bool).all()
    rows = accounting.loc[accounting["property"] == family]
    assert len(rows) and set(rows["cell"]) <= set(gated["cell"])
    assert pf.NOT_ACCOUNTABLE_LEG not in set(rows["leg"])
    assert rows["gate_passed"].all() and (rows["reason"] == pf.WITHIN_BOUND).all()
    if legs is not None:
        clauses = set(rows["leg"]) - {pf.BOUND_LEG, pf.WITNESS_LEG}
        assert legs <= clauses
        if family == "root_n_and_efficiency":
            assert clauses == legs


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

    from tests.canonical.riesz_direct import regenerate

    source = inspect.getsource(regenerate)
    assert "from tests.canonical.declared_run import run" in source
    assert (study.PRIMARY_REPLICATES, study.PRIMARY_N) == (1_200, study.CALIBRATION_N)
    assert study.STUDY.artifacts.resolve() == Path(regenerate.__file__).resolve().parent
