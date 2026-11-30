"""The pre-run design of the ``riesz-regimen`` draft (R1 plan 5.4).

Recomputed here without a fit:

- law RL's truths and efficient variances, each by two routes;
- the exact projection error of each node's stage representer on the span the engine builds,
  per regimen and rung, below the plan's 0.10, with the node-2 level crossing as its witness;
- the outcome GLMs' population limits (exact at node 2, under ``1e-6`` at node 1), each with a
  witness that drops the jump feature;
- C-invalid's plug-in-only ratio;
- the declared cells, the seeds, the record's module list and the draft regenerate entry;
- the failure accounting on a synthetic run.

The pilot checks read :data:`tests.studies.riesz_regimen_pilot.DRAWS_CSV` and skip until the
pilot is committed: the calibration family and the bias cells at R, the sized R, the oracle
condition and its mutations, C-invalid on the same leg, the paired SE ratio and the ``c1``
selections.
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from cleverly.riesz.dictionary import terms_per_column
from tests.studies import _riesz_flex as flex
from tests.studies import _riesz_regimen_law as law
from tests.studies import riesz_regimen as study
from tests.studies import riesz_regimen_pilot as pilot
from tests.studies import riesz_regimen_properties as properties
from tests.studies import riesz_sizing as sizing
from tests.studies import riesz_study_tools as tools
from tests.studies.evidence.registry import registered
from tests.studies.evidence.seeds import stream_seed

pytestmark = pytest.mark.xdist_group("riesz_regimen_design")

#: Two quadrature routes of the law agree far below this.
ROUTE_TOLERANCE = 1e-9
#: The plan's ceiling on each node's projection error (5.4).
PROJECTION_CEILING = 0.10
#: The node-1 pseudo-outcome GLM's population error is under this.
PSEUDO_CEILING = 1e-6
#: The training share of an outer fold.
TRAIN = 1.0 - 1.0 / tools.N_FOLDS


def test_the_truths_agree_by_two_routes() -> None:
    """The g-formula by quadrature, the weighting identity by enumeration, and a finer rule."""
    quadrature, weighted, finer = law.truths(), law.ipw_truths(), law.truths(2 * law.POINTS)
    for e in study.ESTIMANDS:
        assert weighted[e] == pytest.approx(quadrature[e], abs=ROUTE_TOLERANCE), e
        assert finer[e] == pytest.approx(quadrature[e], abs=ROUTE_TOLERANCE), e
    assert law.grid().mass.sum() == pytest.approx(1.0, abs=1e-12)


def test_the_truth_reads_a_monte_carlo_of_the_law() -> None:
    """A weighting estimate on 400,000 draws lies within 4 SEs of each truth."""
    frame = law.draw(400_000, 3)
    for e in study.ESTIMANDS:
        values = law.phi(frame, e) + study.TRUTHS[e]
        se = values.std() / np.sqrt(len(values))
        assert abs(values.mean() - study.TRUTHS[e]) < 4 * se, e


def test_the_efficient_variance_agrees_by_two_routes() -> None:
    """``E[phi_0^2]`` by enumeration of ``phi_0`` and by its three martingale terms; the
    enumerated ``phi_0`` has mean zero."""
    enumerated = law.efficient_variances()
    for regimen in law.REGIMENS:
        assert law.closed_variance(regimen) == pytest.approx(enumerated[regimen], rel=1e-10)
    g = law.grid()
    columns = {"W": g.w, "A1": g.a1, "L1": g.l1, "A2": g.a2, "O2": 1.0 - g.c2, "Y": g.y}
    for e in study.ESTIMANDS:
        assert abs(np.sum(g.mass * law._phi(e, columns, study.TRUTHS))) < 1e-12, e
    assert enumerated == study.VAR_EFF


# ------------------------------------------------------------------------------ projections


def _cosines(u: np.ndarray, terms: int) -> np.ndarray:
    return np.column_stack(
        [np.ones_like(u)] + [np.sqrt(2.0) * np.cos(np.pi * j * u) for j in range(1, terms)]
    )


@functools.cache
def _projection_errors(cross_levels: bool = True) -> dict[tuple[str, int, int], float]:
    """Each node's relative projection error on the engine's span, by regimen, rung and node.

    Node 1: the cosine basis of ``W``'s CDF, ``J`` at the training size, against
    ``1 / g_1(d_1 | W)`` in the norm of its cell ``1(A1 = d1)``. Node 2: the cosine basis of the
    followers' CDF of ``W`` crossed with ``L1`` (``cross_levels``), ``J`` at the followers'
    training size, against ``1 / (c_2 g_2)`` in the norm of its cell.
    """
    w, v = law.w_nodes(4 * law.POINTS)
    out = {}
    for regimen in law.REGIMENS:
        d1 = law.RULES[regimen][0](w)
        g = law.g1_followed(regimen, w)
        density = v * g
        order = np.argsort(w)
        cdf = np.empty_like(w)
        cdf[order] = np.cumsum(density[order]) - density[order] / 2.0
        cdf /= density.sum()
        both = np.r_[w, w]
        l1 = np.r_[np.zeros_like(w), np.ones_like(w)]
        a1 = np.r_[d1, d1]
        target2 = law.alpha2(regimen, both, a1, l1)
        weight2 = (
            np.r_[density, density]
            * law.bern(law.l1_prob(a1, both), l1)
            * (1.0 - law.c2_prob(l1, a1))
            * law.g2_followed(regimen, both, a1, l1)
        )
        for n in study.LADDER:
            terms1 = terms_per_column(int(TRAIN * n))
            span1 = _cosines((w + 1.0) / 2.0, terms1)
            target1 = law.alpha1(regimen, w)
            out[(regimen, n, 1)] = tools.relative_error(
                tools.projection(span1, target1, v * g), target1, v * g
            )
            terms2 = terms_per_column(int(TRAIN * n * density.sum()))
            levels = l1 if cross_levels else np.zeros_like(l1)
            span2 = tools.cosine_tensor_on_grid([np.r_[cdf, cdf]], levels, terms2)
            out[(regimen, n, 2)] = tools.relative_error(
                tools.projection(span2, target2, weight2), target2, weight2
            )
    return out


def test_each_node_projection_error_is_below_the_plans_ceiling() -> None:
    errors = _projection_errors()
    assert len(errors) == len(law.REGIMENS) * len(study.LADDER) * 2
    worst = max(errors.values())
    assert worst < PROJECTION_CEILING, errors
    # The dynamic regimen's jump at W = 0 binds: 0.037 at node 1, 0.032 at node 2.
    assert max(errors, key=lambda key: errors[key])[0] == "d"
    assert worst == pytest.approx(0.0367, abs=5e-4)


def test_the_node_two_span_needs_its_level_crossing() -> None:
    """Witness: without the ``L1`` levels the node-2 span misses every regimen's representer
    by more than the ceiling, so the check above reads the crossing."""
    errors = _projection_errors(cross_levels=False)
    for regimen in law.REGIMENS:
        assert errors[(regimen, study.CALIBRATION_N, 2)] > PROJECTION_CEILING, regimen


# ------------------------------------------------------------------------- the outcome GLMs


def _limit(features: str, w: np.ndarray, target: np.ndarray, weight: np.ndarray) -> np.ndarray:
    basis = study.FEATURES[features](w)
    return np.asarray(expit(basis @ flex.logistic_newton(basis, target, weight, 0.0)))


@pytest.mark.parametrize("regimen", law.REGIMENS)
def test_the_node_two_outcome_glm_is_correct(regimen: str) -> None:
    """``Q_2(W, d1, L1, d2)`` on the followers is in the GLM's family: its population limit is
    exact, and it misses the dynamic regimen without the jump feature."""
    w, v = law.w_nodes()
    w2 = np.r_[w, w]
    d1 = law.RULES[regimen][0](w2)
    l1 = np.r_[np.zeros_like(w), np.ones_like(w)]
    x = np.column_stack([w2, l1])
    target = law.q2_regimen(regimen, w2, d1, l1)
    weight = (
        np.r_[v, v]
        * law.g1_followed(regimen, w2)
        * law.bern(law.l1_prob(d1, w2), l1)
        * (1.0 - law.c2_prob(l1, d1))
        * law.g2_followed(regimen, w2, d1, l1)
    )
    fitted = _limit("outcome", x, target, weight)
    assert np.max(np.abs(fitted - target)) < 1e-9, regimen
    basis = study.FEATURES["outcome"](x)[:, :3]
    without = expit(basis @ flex.logistic_newton(basis, target, weight, 0.0))
    miss = np.max(np.abs(without - target))
    assert miss > 0.05 if regimen == "d" else miss < 1e-9, (regimen, miss)


@pytest.mark.parametrize("regimen", law.REGIMENS)
def test_the_node_one_pseudo_glm_error_is_negligible(regimen: str) -> None:
    """``Q_1^d(W)`` is a mixture of two logistic curves; the piecewise-cubic quasi-binomial
    limit misses it by under ``1e-6``, and by over 0.05 on ``d`` with one cubic."""
    w, v = law.w_nodes(4 * law.POINTS)
    d1 = law.RULES[regimen][0](w)
    target = law.q1(regimen, w, d1)
    weight = v * law.g1_followed(regimen, w)
    x = w[:, None]
    assert np.max(np.abs(_limit("pseudo", x, target, weight) - target)) < PSEUDO_CEILING
    basis = study.FEATURES["pseudo"](x)[:, :4]
    single = expit(basis @ flex.logistic_newton(basis, target, weight, 0.0))
    miss = np.max(np.abs(single - target))
    assert miss > 0.05 if regimen == "d" else miss < 1e-3, (regimen, miss)


def test_the_learners_fit_the_engine_layout() -> None:
    """The GLMs recover a known logistic model on the engine's ``(W, L1)`` layout."""
    rng = np.random.default_rng(4)
    x = np.column_stack([rng.uniform(-1, 1, 20_000), rng.integers(0, 2, 20_000)])
    beta = np.array([0.2, 0.5, -0.7, 0.6])
    y = rng.binomial(1, expit(study.FEATURES["outcome"](x) @ beta))
    fitted = study.RegimenGLM("outcome").fit(x, y)
    assert np.allclose(fitted.coef_, beta, atol=0.1)
    pseudo = study.PseudoGLM().fit(x[:, :1], expit(study.FEATURES["pseudo"](x[:, :1])[:, 1]))
    assert np.all((pseudo.predict(x[:, :1]) > 0) & (pseudo.predict(x[:, :1]) < 1))


@functools.cache
def _live_fit() -> Any:
    return study.fit_arm(study.ARMS["A-both"], law.draw(1_000, 12), 5)


def test_the_engine_keys_read_each_estimand() -> None:
    """On a live fit, the contrast key is ``s11 - s00`` and node 1's targeted plug-in (the
    outermost stage, which C-invalid reads) averages to each regimen's estimate."""
    result = _live_fit()
    psi = {e: float(result.estimates[study.KEYS[e]].psi) for e in study.ESTIMANDS}
    assert psi["contrast"] == pytest.approx(psi["s11"] - psi["s00"], abs=1e-12)
    for regimen in law.REGIMENS:
        assert study.plugin_values(result, regimen).mean() == pytest.approx(psi[regimen], abs=1e-9)
    assert study.solved(result)


def test_c_invalid_plug_in_only_ratio_is_far_below_the_band() -> None:
    """The plug-in-only SE reads only node 1's targeted plug-in: at the law its SD over the
    efficient SD of the contrast is 0.017."""
    w, v = law.w_nodes()
    treated, reference = law.CONTRAST
    gap = law.q1(treated, w, law.RULES[treated][0](w)) - law.q1(
        reference, w, law.RULES[reference][0](w)
    )
    variance = np.sum(v * gap**2) - np.sum(v * gap) ** 2
    ratio = float(np.sqrt(variance / study.VAR_EFF["contrast"]))
    assert ratio == pytest.approx(0.0167, abs=1e-4)
    assert ratio < study.PLUGIN_ONLY_CEILING < sizing.SE_BAND[0]


# ------------------------------------------------------------------------------- the record


def test_the_declared_cells_are_what_the_driver_writes() -> None:
    written: dict[str, set[str]] = {}
    for group, n in properties.GROUPS:
        for family, name, *_ in properties._cells(group, n):
            written.setdefault(family, set()).add(name)
    assert written == {family: set(cells) for family, cells in study.PROPERTY_CELLS.items()}
    assert len(study.PROPERTY_CELLS["interval_calibration"]) == 7
    assert len(study.PROPERTY_CELLS["regimen_bias"]) == 24
    assert set(study.KEYS) == set(study.ESTIMANDS)


def test_the_seeds_are_fresh() -> None:
    from tests.studies import riesz_direct, riesz_point, riesz_weak_overlap

    taken = {r.seed for r in registered()} | {r.resampling_seed for r in registered()}
    for other in (riesz_point, riesz_direct, riesz_weak_overlap):
        taken |= {other.SEED, other.RESAMPLING_SEED}
    assert not {study.SEED, study.RESAMPLING_SEED} & taken
    assert study.SLUG not in {r.slug for r in registered()}


def test_the_record_lists_every_study_specific_module() -> None:
    from tests.unit.test_study_provenance import _required_from

    record = study.STUDY
    required = _required_from(record.runner_module, record.properties_module)
    assert "tests/studies/_riesz_regimen_law.py" in required
    assert required <= set(record.modules), sorted(required - set(record.modules))


def test_the_draft_regenerate_entry_reads_the_study() -> None:
    from tests.canonical.riesz_regimen import regenerate

    assert study.STUDY.artifacts.resolve() == Path(regenerate.__file__).resolve().parent
    assert (study.PRIMARY_REPLICATES, study.PRIMARY_N) == (1_200, study.CALIBRATION_N)


# ---------------------------------------------------------------------------- pilot readings


def _pilot() -> pd.DataFrame:
    if not pilot.DRAWS_CSV.exists():
        pytest.skip("the riesz-regimen pilot is not committed yet")
    return pd.read_csv(pilot.DRAWS_CSV)


def _calibration_rows(table: pd.DataFrame) -> list[sizing.CalibrationDraws]:
    rows = []
    for arm in study.LADDER_ARMS:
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
                    study.TRUTHS[estimand],
                    study.VAR_EFF[estimand],
                    study.CALIBRATION_N,
                    group["covered"].to_numpy(bool),
                    group="n2000",
                )
            )
    return rows


def _bias_draws(table: pd.DataFrame) -> dict[tuple[str, int], tuple[np.ndarray, np.ndarray]]:
    out = {}
    for arm in study.LADDER_ARMS:
        for e in study.ESTIMANDS:
            for n in study.LADDER:
                group = table.loc[
                    (table["n"] == n) & (table["arm"] == arm) & (table["estimand"] == e)
                ].sort_values("replicate")
                errors = (group["estimate"] - group["truth"]).to_numpy(float)
                out[(f"{arm}/{e}", n)] = (errors, group["std_error"].to_numpy(float))
    return out


#: Seeds the study reading is averaged over (as ``riesz-direct``'s).
STUDY_SEEDS = 8


@functools.cache
def _study_reading(replicates: int) -> dict[str, Any]:
    table = _pilot()
    draws, rows = _bias_draws(table), _calibration_rows(table)
    readings = []
    for offset in range(STUDY_SEEDS):
        seed = study.SEED + offset
        bias = sizing.ladder_family_probability(draws, study.LADDER, (), replicates, seed=seed)
        calibration = sizing.family_probability(rows, replicates, seed=seed)["family"]
        readings.append(
            {
                "bias": bias["predictive"]["family"],
                "calibration": calibration,
                "study": bias["predictive"]["family"] * calibration,
            }
        )
    return {key: float(np.mean([r[key] for r in readings])) for key in readings[0]}


#: The pilot's control-variate ratios at n = 2,000. D-both on ``d`` binds the family (its row
#: passes with probability 0.974 at R = 3,200).
CV_PILOT = {
    "A-both/s11": 1.0082,
    "A-both/d": 1.0056,
    "A-both/contrast": 1.0023,
    "D-both/s11": 0.9819,
    "D-both/d": 0.9624,
    "D-both/contrast": 0.9731,
}
#: The seed-averaged pass probabilities at the declared R: the 24 bias cells jointly, the
#: calibration family, and their product.
DESIGNED = {"bias": 1.0, "calibration": 0.968, "study": 0.968}
#: The smallest multiple of 400 whose seed-averaged study reading reaches 0.95 (2,800 reads
#: 0.939), equal to the floor.
SIZED_R = 3_200


def test_the_pilot_covers_every_cell() -> None:
    table = _pilot()
    sizes = table.groupby(["n", "arm", "estimand"]).size()
    assert set(sizes) == {pilot.PILOT_DRAWS}
    assert len(sizes) == len(study.LADDER) * len(study.LADDER_ARMS) * len(study.ESTIMANDS) + 1
    assert table["solved"].all()


def test_the_calibration_family_passes_on_the_control_variate_leg() -> None:
    rows = _calibration_rows(_pilot())
    reading = sizing.family_probability(rows, study.PROPERTY_REPLICATES, seed=study.SEED)
    for row in rows:
        assert reading["ratios"][row.name] == pytest.approx(CV_PILOT[row.name], abs=5e-4)
        bias = sizing.standardized_bias(row)
        assert abs(bias) <= 0.1, (row.name, bias)
        assert sizing.coverage_centre_consistent(row, reading["ratios"][row.name], bias), row.name
    assert reading["family"] >= sizing.FAMILY_TARGET, reading


def test_the_study_passes_with_its_designed_probability() -> None:
    """The bias cells (joint, on the pilot's bootstrap) times the calibration family, averaged
    over seeds, at the declared R and one step below it."""
    reading = _study_reading(study.PROPERTY_REPLICATES)
    for key, expected in DESIGNED.items():
        assert reading[key] == pytest.approx(expected, abs=0.003), key
    assert reading["study"] >= sizing.FAMILY_TARGET


def test_the_declared_r_is_the_sized_one() -> None:
    """R is the smallest multiple of 400 at which the study reading reaches 0.95, held at the
    floor of 3,200 (plan 5.1)."""
    _pilot()
    assert max(SIZED_R, 3_200) == study.PROPERTY_REPLICATES
    if SIZED_R > sizing.R_STEP:
        assert _study_reading(SIZED_R - sizing.R_STEP)["study"] < sizing.FAMILY_TARGET


#: The calibration family's probability on the empirical leg (plan 5.1): below 0.95 up to the
#: 40,000 ceiling, as for the freeze-1 studies. The owner adopted the control-variate leg
#: (2026-11-30); the empirical leg is reported beside it.
EMPIRICAL_FAMILY = {3_200: 0.055, 12_000: 0.284, 40_000: 0.463}


def test_the_empirical_leg_is_computed_beside_the_control_variate_leg() -> None:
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


def test_c_invalid_fails_on_the_same_leg() -> None:
    table = _pilot()
    group = table.loc[table["arm"] == pilot.INVALID].sort_values("replicate")
    ratio = sizing.cv_ratio(
        group["estimate"].to_numpy(),
        group["std_error"].to_numpy(),
        group["oracle"].to_numpy(),
        study.VAR_EFF[study.CONTROL_ESTIMAND],
        study.CALIBRATION_N,
    )
    assert ratio < 0.1 < sizing.SE_BAND[0]


@functools.cache
def _moments(estimand: str, drop_residual: bool) -> sizing.OracleMoments:
    return sizing.pooled_moments(
        law.phi(pilot.draw(study.CALIBRATION_N, r), estimand, drop_residual=drop_residual)
        for r in range(pilot.PILOT_DRAWS)
    )


@pytest.mark.parametrize("estimand", study.ESTIMANDS)
def test_the_oracle_condition_holds_on_the_pilot_rows(estimand: str) -> None:
    """Plan 5.1: the pooled ``phi_0`` of the pilot draws reads ``var_eff``, and the two
    mutations (``var_eff`` times 0.96, the residual term dropped) fail."""
    _pilot()
    var_eff = study.VAR_EFF[estimand]
    assert sizing.oracle_condition(_moments(estimand, False), var_eff)["passed"]
    assert not sizing.oracle_condition(_moments(estimand, False), 0.96 * var_eff)["passed"]
    assert not sizing.oracle_condition(_moments(estimand, True), var_eff)["passed"]


#: D-both's mean SE over A-both's on shared draws, per rung (contrast).
DIRECT_ANALYTIC_SE = {1_000: 0.9585, 2_000: 0.9774, 4_000: 0.9868}


def test_the_direct_analytic_se_ratio_is_reported() -> None:
    table = _pilot()
    for n, expected in DIRECT_ANALYTIC_SE.items():
        at = table.loc[(table["n"] == n) & (table["estimand"] == "contrast")]
        means = at.groupby("arm")["std_error"].mean()
        assert means["D-both"] / means["A-both"] == pytest.approx(expected, abs=0.001), n


def test_the_pilot_records_the_c1_selections() -> None:
    _pilot()
    selections = pd.read_csv(pilot.SELECTIONS_CSV)
    assert set(selections["arm"]) == {"D-both"}
    counts = selections.groupby(["n", "regimen", "node"])["count"].sum()
    assert len(counts) == len(study.LADDER) * len(law.REGIMENS) * 2
    assert set(counts) == {pilot.PILOT_DRAWS * tools.N_FOLDS}


# ------------------------------------------------------------------------ failure accounting

ACCOUNTED_DRAWS = 1_000


def _synthetic_cells() -> list[tools.SyntheticCell]:
    """Every declared cell, each passing its own verdict (C-invalid's SE at 0.02)."""
    var_eff = properties.var_eff_of_cells()
    out = []
    for group, n in properties.GROUPS:
        for family, name, role, _, e in properties._cells(group, n):
            sd = float(np.sqrt(var_eff[name] / n))
            factor = 0.02 if name.endswith("__plugin_only_control") else 1.0
            out.append(
                tools.SyntheticCell(
                    family, name, role, f"{group}_n{n}", n, study.TRUTHS[e], sd, 0.0, factor
                )
            )
    return out


@functools.cache
def _accounted() -> tuple[pd.DataFrame, pd.DataFrame]:
    """A synthetic run that lost draw 7 of the n = 1,000 and n = 2,000 groups and C-invalid's."""
    from tests.studies.evidence import property_failures as pf

    cells = _synthetic_cells()
    rows = tools.synthetic_rows(cells, ACCOUNTED_DRAWS, seed=5)
    groups = ("ladder_n1000", f"ladder_n{study.CALIBRATION_N}", f"invalid_n{study.CALIBRATION_N}")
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
        ("oracle_condition", {"oracle condition"}),
        ("regimen_bias", None),
    ],
)
def test_a_lost_draw_is_accounted_on_the_family_rule(family: str, legs: set[str] | None) -> None:
    """One lost draw per group is accounted by the family's declared rule, on the statistic its
    verdict reads, and leaves every passing row green."""
    from tests.studies.evidence import property_failures as pf

    summary, accounting = _accounted()
    gated = summary.loc[summary["property"] == family]
    assert len(gated) and gated["passed"].astype(bool).all()
    rows = accounting.loc[accounting["property"] == family]
    assert set(rows["cell"]) == set(gated["cell"]) - {
        cell for cell in gated["cell"] if "_n4000" in cell
    }
    assert pf.NOT_ACCOUNTABLE_LEG not in set(rows["leg"])
    assert rows["gate_passed"].all() and (rows["reason"] == pf.WITHIN_BOUND).all()
    if legs is not None:
        assert legs <= set(rows["leg"])
        clause_rows = rows.loc[rows["leg"].isin(legs)]
        assert (clause_rows["imputation"].str.len() > 0).all()


def test_removing_a_rule_leaves_its_family_unaccounted() -> None:
    """Witness: without the control-variate rule, the calibration family's lost draws fall
    through to a rule that does not read their statistic."""
    from tests.studies.evidence import property_failures as pf

    cells = _synthetic_cells()
    rows = tools.synthetic_rows(cells, ACCOUNTED_DRAWS, seed=5)
    kept, records = tools.lose_draws(rows, cells, (f"ladder_n{study.CALIBRATION_N}",), replicate=7)
    kept = pf.stamp(kept, records)
    summary = properties.summarize_properties(kept)

    class Without:
        FAILURE_BOUND = properties.FAILURE_BOUND
        PROPERTY_RULES = tuple(
            rule
            for rule in properties.PROPERTY_RULES
            if "interval_calibration" not in rule.families
        )

    accounting = pf.property_accounting(kept, records, summary, record=study.STUDY, module=Without)
    rows_of = accounting.loc[accounting["property"] == "interval_calibration"]
    full = pf.property_accounting(kept, records, summary, record=study.STUDY, module=properties)
    full_rows = full.loc[full["property"] == "interval_calibration"]
    assert set(rows_of["leg"]) != set(full_rows["leg"])


def test_a_lost_draws_oracle_is_regenerated_from_its_seed() -> None:
    name = study.cell("A-both", "contrast", study.CALIBRATION_N, "declared")
    replicate = 3
    frame = law.draw(
        study.CALIBRATION_N,
        stream_seed(study.STUDY, "property_sample", "ladder", study.CALIBRATION_N, replicate),
    )
    expected = study.TRUTHS["contrast"] + law.phi(frame, "contrast").mean()
    assert properties.oracle_of(study.STUDY, name, replicate)["oracle"] == pytest.approx(
        expected, rel=1e-12
    )
