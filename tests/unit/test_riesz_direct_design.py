"""The pre-run design of the ``riesz-direct`` draft (R1 plan 5.1, 5.3).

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

import json
import warnings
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


def test_the_seeds_are_fresh() -> None:
    roots = {r.seed for r in registered()} | {r.resampling_seed for r in registered()}
    assert study.SEED not in roots and study.RESAMPLING_SEED not in roots
    assert study.SLUG not in {r.slug for r in registered()}


# ---------------------------------------------------------------------------- pilot readings


def _pilot() -> pd.DataFrame:
    if not pilot.DRAWS_CSV.exists():
        pytest.skip("the riesz-direct pilots are not committed yet")
    return pd.read_csv(pilot.DRAWS_CSV)


def test_the_pilot_sizes_calibration_within_the_declared_r() -> None:
    table = _pilot()
    rows = []
    for law in study.LAWS:
        group = table.loc[(table["pilot"] == "calibration") & (table["law"] == law)]
        ratio, ratio_sd = sizing.se_ratio_bootstrap(
            group["estimate"].to_numpy(), group["std_error"].to_numpy(), seed=study.SEED
        )
        rows.append(
            sizing.CalibrationRow(law, len(group), ratio, ratio_sd, int(group["covered"].sum()))
        )
    sized = sizing.size_calibration(rows)
    assert sized["R"] is not None and sized["R"] <= study.PROPERTY_REPLICATES, sized
    assert not sized["extend"], sized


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
