"""The pre-run design of the ``riesz-regimen`` study (R1 plan 5.4).

Recomputed here without a fit:

- law RL's truths and efficient variances, each by two routes, and node 1's share of them (the
  SE ratio with node 1's term dropped is at most 0.90, design review B1);
- the exact projection error of each node's stage representer on the span the engine builds,
  per regimen and rung, below the plan's 0.10, with the node-2 level crossing as its witness;
- the outcome GLMs' population limits (exact at node 2, under ``1e-6`` at node 1), each with a
  witness that drops the jump feature;
- C-invalid's plug-in-only ratio;
- the declared cells, the seeds, the record's module list and the declared run form;
- the failure accounting on a synthetic run that loses a draw of every group.

The pilot checks read :data:`tests.studies.riesz_regimen_pilot.DRAWS_CSV` and skip until the
pilot is committed: the calibration family, the bias positives, the controls' power and the
oracle condition at R, the sized R, the coverage reading both ways on the sizing and the fresh
draws (S1), node 1's mutations (B1), C-invalid on the same leg, the direct rows' trend (S2)
and the ``c1`` selections.
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from scipy.stats import norm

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
    # The dynamic regimen's jump at W = 0 binds: 0.037 at node 1, 0.027 at node 2.
    assert max(errors, key=lambda key: errors[key])[0] == "d"
    assert worst == pytest.approx(0.0367, abs=5e-4)


def test_the_node_two_span_needs_its_level_crossing() -> None:
    """Witness: without the ``L1`` levels the node-2 span misses ``s00``'s and ``d``'s
    representers by more than the ceiling, and every regimen's by over four times its crossed
    error (``s11``: 0.072 against 0.003, as ``L1 = 1`` on 89% of its followers), so the check
    above reads the crossing."""
    crossed, errors = _projection_errors(), _projection_errors(cross_levels=False)
    for regimen in law.REGIMENS:
        key = (regimen, study.CALIBRATION_N, 2)
        assert errors[key] > 4 * crossed[key], regimen
        if regimen != "s11":
            assert errors[key] > PROJECTION_CEILING, regimen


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
    """``Q_1^d(W)`` is a mixture of two logistic curves; the piecewise-sextic quasi-binomial
    limit misses it by under ``1e-6``, and by over 0.05 on ``d`` with one sextic."""
    w, v = law.w_nodes(4 * law.POINTS)
    d1 = law.RULES[regimen][0](w)
    target = law.q1(regimen, w, d1)
    weight = v * law.g1_followed(regimen, w)
    x = w[:, None]
    assert np.max(np.abs(_limit("pseudo", x, target, weight) - target)) < PSEUDO_CEILING
    basis = study.FEATURES["pseudo"](x)[:, : study.PSEUDO_DEGREE + 1]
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
    efficient SD of the contrast is 0.145."""
    w, v = law.w_nodes()
    treated, reference = law.CONTRAST
    gap = law.q1(treated, w, law.RULES[treated][0](w)) - law.q1(
        reference, w, law.RULES[reference][0](w)
    )
    variance = np.sum(v * gap**2) - np.sum(v * gap) ** 2
    ratio = float(np.sqrt(variance / study.VAR_EFF["contrast"]))
    assert ratio == pytest.approx(0.1447, abs=1e-4)
    assert ratio < study.PLUGIN_ONLY_CEILING < sizing.SE_BAND[0]


# ------------------------------------------------------------------------------- the record


def test_the_declared_cells_are_what_the_driver_writes() -> None:
    written: dict[str, set[str]] = {}
    for group, n in properties.GROUPS:
        for family, name, *_ in properties._cells(group, n):
            written.setdefault(family, set()).add(name)
    assert written == {family: set(cells) for family, cells in study.PROPERTY_CELLS.items()}
    assert len(study.PROPERTY_CELLS["interval_calibration"]) == 7
    assert len(study.PROPERTY_CELLS["regimen_bias"]) == 39
    assert len(study.PROPERTY_CELLS["reported"]) == 12
    assert set(study.KEYS) == set(study.ESTIMANDS)


def test_the_seeds_are_the_study_s_own() -> None:
    """The study is registered once, and no other study shares its seed roots."""
    from tests.studies import riesz_direct, riesz_point, riesz_weak_overlap

    others = [r for r in registered() if r.slug != study.SLUG]
    taken = {r.seed for r in others} | {r.resampling_seed for r in others}
    for other in (riesz_point, riesz_direct, riesz_weak_overlap):
        taken |= {other.SEED, other.RESAMPLING_SEED}
    assert not {study.SEED, study.RESAMPLING_SEED} & taken
    assert [r.slug for r in registered()].count(study.SLUG) == 1


def test_the_declared_run_form_regenerates_the_study(monkeypatch: pytest.MonkeyPatch) -> None:
    """The entry point is the declared run form, and the driver reads the declared sizes."""
    import runpy

    from tests.canonical import declared_run
    from tests.canonical.riesz_regimen import regenerate

    runs: list[tuple[str, str, Path]] = []
    monkeypatch.setattr(
        declared_run,
        "run",
        lambda subject, properties, *, here: runs.append(
            (subject.__name__, properties.__name__, here)
        ),
    )
    runpy.run_path(str(regenerate.__file__), run_name="__main__")
    record = study.STUDY
    assert runs == [(record.runner_module, record.properties_module, record.artifacts.resolve())]
    assert study.STUDY.reference is None

    assert study.STUDY.artifacts.resolve() == Path(regenerate.__file__).resolve().parent
    assert (study.PRIMARY_REPLICATES, study.PRIMARY_N) == (1_200, study.CALIBRATION_N)


# ---------------------------------------------------------------------------- pilot readings


def _pilot() -> pd.DataFrame:
    if not pilot.DRAWS_CSV.exists():
        pytest.skip("the riesz-regimen pilot is not committed yet")
    return pd.read_csv(pilot.DRAWS_CSV)


def _ladder(table: pd.DataFrame) -> pd.DataFrame:
    """The sizing draws: the coverage extension's are read only by the S1 checks."""
    return table.loc[table["replicate"] < pilot.PILOT_DRAWS]


def _extension(table: pd.DataFrame) -> pd.DataFrame:
    return table.loc[table["replicate"] >= pilot.PILOT_DRAWS]


def _rows_of(table: pd.DataFrame, arm: str, estimand: str, n: int) -> pd.DataFrame:
    return table.loc[
        (table["n"] == n) & (table["arm"] == arm) & (table["estimand"] == estimand)
    ].sort_values("replicate")


def _calibration_rows(
    table: pd.DataFrame, std_error: str = "std_error"
) -> list[sizing.CalibrationDraws]:
    rows = []
    for arm in study.CORRECT_ARMS:
        for estimand in study.CALIBRATION_ESTIMANDS:
            group = _rows_of(table, arm, estimand, study.CALIBRATION_N)
            rows.append(
                sizing.CalibrationDraws(
                    f"{arm}/{estimand}",
                    group["estimate"].to_numpy(float),
                    group[std_error].to_numpy(float),
                    group["oracle"].to_numpy(float),
                    study.TRUTHS[estimand],
                    study.VAR_EFF[estimand],
                    study.CALIBRATION_N,
                    group["covered"].to_numpy(bool),
                    group="n2000",
                )
            )
    return rows


def _bias_draws(
    table: pd.DataFrame, estimate: str = "estimate", arms: tuple[str, ...] = study.BIAS_ARMS
) -> dict[tuple[str, int], tuple[np.ndarray, np.ndarray]]:
    out = {}
    for arm in arms:
        for e in study.ESTIMANDS:
            for n in study.LADDER:
                group = _rows_of(table, arm, e, n)
                errors = (group[estimate] - group["truth"]).to_numpy(float)
                out[(f"{arm}/{e}", n)] = (errors, group["std_error"].to_numpy(float))
    return out


def _standardized(errors: np.ndarray) -> float:
    return float(errors.mean() / errors.std(ddof=1))


def _control_biases(table: pd.DataFrame) -> dict[str, float]:
    """C-bothwrong's standardized bias per control estimand at n = 4,000."""
    return {
        e: _standardized(
            (lambda g: (g["estimate"] - g["truth"]).to_numpy(float))(
                _rows_of(table, study.CONTROL_ARM, e, study.CONTROL_N)
            )
        )
        for e in study.CONTROL_ESTIMANDS
    }


def _discriminated(bias: float, replicates: int) -> float:
    """P(a bias interval at standardized ``bias`` lies wholly outside the 0.25 margin at R)."""
    return float(norm.cdf(np.sqrt(replicates) * (abs(bias) - sizing.BIAS_MARGIN) - sizing.Z99))


def _oracle_false_fail(replicates: int) -> float:
    """The oracle condition's false-fail chance over its rows at R (the driver's N1 note).

    The variance leg's tolerance in SEs reads ``phi_0``'s kurtosis at the law; the mean leg is
    a 4-SE test. A-both and D-both pool the same draws, so each calibration estimand counts
    once, and C-invalid's contrast once more, on its own draws.
    """
    g = law.grid()
    columns = {"W": g.w, "A1": g.a1, "L1": g.l1, "A2": g.a2, "O2": 1.0 - g.c2, "Y": g.y}
    pooled = replicates * study.CALIBRATION_N
    total = 0.0
    for e in (*study.CALIBRATION_ESTIMANDS, study.CONTROL_ESTIMAND):
        phi = law._phi(e, columns, study.TRUTHS)
        kurtosis = np.sum(g.mass * phi**4) / np.sum(g.mass * phi**2) ** 2
        ses = sizing.CONDITION_TOLERANCE / np.sqrt((kurtosis - 1.0) / pooled)
        total += 2.0 * norm.sf(ses) + 2.0 * norm.sf(sizing.CONDITION_MEAN_SES)
    return float(total)


#: Seeds the study reading is averaged over (as ``riesz-direct``'s).
STUDY_SEEDS = 8


@functools.cache
def _study_reading(replicates: int) -> dict[str, Any]:
    table = _ladder(_pilot())
    draws, rows = _bias_draws(table), _calibration_rows(table)
    control = float(
        np.prod([_discriminated(b, replicates) for b in _control_biases(table).values()])
    )
    oracle = 1.0 - _oracle_false_fail(replicates)
    readings = []
    for offset in range(STUDY_SEEDS):
        seed = study.SEED + offset
        bias = sizing.ladder_family_probability(draws, study.LADDER, (), replicates, seed=seed)
        calibration = sizing.family_probability(rows, replicates, seed=seed)["family"]
        readings.append(
            {
                "bias": bias["predictive"]["family"],
                "calibration": calibration,
                "study": bias["predictive"]["family"] * calibration * control * oracle,
            }
        )
    out = {key: float(np.mean([r[key] for r in readings])) for key in readings[0]}
    return out | {"control": control, "oracle": oracle}


#: The pilot's control-variate ratios at n = 2,000. D-both on ``d`` binds the family (its row
#: passes with probability 0.978 at R = 3,200).
CV_PILOT = {
    "A-both/s11": 1.0037,
    "A-both/d": 1.0024,
    "A-both/contrast": 1.0011,
    "D-both/s11": 0.9692,
    "D-both/d": 0.9636,
    "D-both/contrast": 0.9750,
}
#: The seed-averaged pass probabilities at the declared R: the 36 bias positives jointly, the
#: calibration family, the three controls' power, the oracle condition's true pass, and the
#: study (their product).
DESIGNED = {"bias": 1.0, "calibration": 0.964, "control": 1.0, "oracle": 0.999, "study": 0.963}
#: The smallest multiple of 400 whose seed-averaged study reading reaches 0.95 (2,800 reads
#: 0.929).
SIZED_R = 3_200


def test_the_pilot_covers_every_cell() -> None:
    table = _pilot()
    sizes = _ladder(table).groupby(["n", "arm", "estimand"]).size()
    assert set(sizes) == {pilot.PILOT_DRAWS}
    ladder = len(study.LADDER) * len(pilot.PILOT_ARMS) * len(study.ESTIMANDS)
    assert len(sizes) == ladder + len(study.ESTIMANDS) + 1
    extension = _extension(table).groupby(["n", "arm", "estimand"]).size()
    assert set(extension) == {pilot.EXTENSION_DRAWS}
    assert len(extension) == len(study.CORRECT_ARMS) * len(study.ESTIMANDS) + 1
    # One direct node-2 solve of ``s11`` (draw 685 at n = 1,000, both direct arms, c1 at the
    # grid's low edge) met no stopping rule. The fit is kept with an inflated SE (0.032 against
    # A-both's 0.016), and the run records it in ``solved`` and counts it per cell.
    unsolved = table.loc[~table["solved"]].drop_duplicates(["n", "replicate", "arm"])
    assert set(zip(unsolved["n"], unsolved["replicate"], strict=True)) == {(1_000, 685)}
    assert set(unsolved["arm"]) == {"D-both", "D-Qwrong"}
    assert "solved" in properties.ROW_COLUMNS


def test_the_calibration_family_passes_on_the_control_variate_leg() -> None:
    rows = _calibration_rows(_ladder(_pilot()))
    reading = sizing.family_probability(rows, study.PROPERTY_REPLICATES, seed=study.SEED)
    for row in rows:
        assert reading["ratios"][row.name] == pytest.approx(CV_PILOT[row.name], abs=5e-4)
        bias = sizing.standardized_bias(row)
        assert abs(bias) <= 0.1, (row.name, bias)
        assert sizing.coverage_centre_consistent(row, reading["ratios"][row.name], bias), row.name
    assert reading["family"] >= sizing.FAMILY_TARGET, reading


def test_the_study_passes_with_its_designed_probability() -> None:
    """The bias positives (joint, on the pilot's bootstrap), the calibration family, the
    controls' power and the oracle condition, averaged over seeds, at the declared R."""
    reading = _study_reading(study.PROPERTY_REPLICATES)
    for key, expected in DESIGNED.items():
        assert reading[key] == pytest.approx(expected, abs=0.003), key
    assert reading["study"] >= sizing.FAMILY_TARGET


def test_the_declared_r_is_the_sized_one() -> None:
    """R is the smallest multiple of 400 at which the study reading reaches 0.95, and at least
    the floor of 3,200 (plan 5.1)."""
    _pilot()
    assert max(SIZED_R, 3_200) == study.PROPERTY_REPLICATES
    if SIZED_R > sizing.R_STEP:
        assert _study_reading(SIZED_R - sizing.R_STEP)["study"] < sizing.FAMILY_TARGET


#: The calibration family's probability on the empirical leg (plan 5.1), reported beside the
#: adopted control-variate leg (2026-11-30).
EMPIRICAL_FAMILY = {3_200: 0.038, 12_000: 0.224, 40_000: 0.385}


def test_the_empirical_leg_is_computed_beside_the_control_variate_leg() -> None:
    rows = _calibration_rows(_ladder(_pilot()))
    boot = sizing.bootstrap_ratios(rows, seed=study.SEED)
    for replicates, expected in EMPIRICAL_FAMILY.items():
        reading = sizing.family_probability(
            rows, replicates, seed=study.SEED, leg="empirical", boot=boot
        )
        assert reading["family"] == pytest.approx(expected, abs=0.005), replicates
    assert max(EMPIRICAL_FAMILY) == sizing.R_MAX
    agreement = sizing.agreement_z(rows, seed=study.SEED)
    assert all(abs(z) <= sizing.AGREEMENT_SDS for z in agreement.values()), agreement


# ------------------------------------------------------------------- S1: the coverage reading

#: The calibration family read from the pilot's own coverage (Jeffreys posterior of each row's
#: covered count) in place of the normal-theory centre, at the declared R (design review S1).
PILOT_COVERAGE_FAMILY = 0.477
#: Each calibration row's coverage on the 2,000 fresh extension draws at n = 2,000.
FRESH_COVERAGE = {
    "A-both/s11": 0.955,
    "A-both/d": 0.948,
    "A-both/contrast": 0.9595,
    "D-both/s11": 0.947,
    "D-both/d": 0.9395,
    "D-both/contrast": 0.951,
}
#: The family read from the fresh draws' coverage, as above.
FRESH_COVERAGE_FAMILY = 0.821


def test_the_coverage_reading_is_reported_both_ways() -> None:
    """S1: the family on the normal-theory centre (the designed reading) and on the pilot's own
    coverage, on the sizing draws and on the fresh extension draws."""
    table = _pilot()
    rows = _calibration_rows(_ladder(table))
    reading = sizing.family_probability(
        rows, study.PROPERTY_REPLICATES, seed=study.SEED, coverage_from="pilot"
    )
    assert reading["family"] == pytest.approx(PILOT_COVERAGE_FAMILY, abs=0.005)
    fresh = _calibration_rows(_extension(table))
    for row in fresh:
        assert row.draws == pilot.EXTENSION_DRAWS
        assert float(np.mean(row.covered)) == pytest.approx(FRESH_COVERAGE[row.name], abs=1e-9)
    fresh_reading = sizing.family_probability(
        fresh, study.PROPERTY_REPLICATES, seed=study.SEED, coverage_from="pilot"
    )
    assert fresh_reading["family"] == pytest.approx(FRESH_COVERAGE_FAMILY, abs=0.005)


# ------------------------------------------------------------------ B1: node 1's witnesses


def test_dropping_node_ones_term_leaves_the_band_at_the_law() -> None:
    """B1: node 1's curve term carries enough of ``var_eff`` that the SE ratio without it is at
    most 0.90 on every estimand, far below the band's 0.93."""
    ratios = law.dropped_node1_ratios()
    for e in study.ESTIMANDS:
        assert ratios[e] <= 0.90, (e, ratios[e])
    assert ratios == pytest.approx(
        {"s11": 0.8400, "s00": 0.8637, "d": 0.8489, "contrast": 0.8493}, abs=5e-4
    )


#: The control-variate ratio of each calibration row with node 1's term dropped from the
#: reported curve (the pilot's ``se_without_node1``).
WITHOUT_NODE1 = {
    "A-both/s11": 0.8464,
    "A-both/d": 0.8528,
    "A-both/contrast": 0.8540,
    "D-both/s11": 0.8160,
    "D-both/d": 0.8192,
    "D-both/contrast": 0.8294,
}


def test_a_missing_node_one_term_fails_calibration_on_the_pilot() -> None:
    """B1 mutation: the fitted curve without node 1's term reads a control-variate ratio whose
    99% interval at R lies wholly below the band, on every calibration row."""
    rows = _calibration_rows(_ladder(_pilot()), std_error="se_without_node1")
    boot = sizing.bootstrap_ratios(rows, seed=study.SEED)
    sd = np.asarray(boot["cv"]).std(axis=0, ddof=1)
    scale = np.sqrt(pilot.PILOT_DRAWS / study.PROPERTY_REPLICATES)
    for k, row in enumerate(rows):
        ratio = sizing.cv_ratio(row.estimate, row.std_error, row.oracle, row.var_eff, row.n)
        assert ratio == pytest.approx(WITHOUT_NODE1[row.name], abs=5e-4), row.name
        assert ratio + 3 * sizing.Z99 * sd[k] * scale < sizing.SE_BAND[0], row.name


#: A-Qwrong's standardized bias at n = 4,000 under the two node-1 mutations.
MUTATED_BIAS = {
    ("estimate_without_node1_fluctuation", "s00"): -4.1502,
    ("estimate_without_node1_fluctuation", "d"): 2.2963,
    ("estimate_without_node1_fluctuation", "contrast"): 4.3575,
    ("estimate_untargeted_handoff", "s00"): -4.1522,
    ("estimate_untargeted_handoff", "d"): 2.3003,
    ("estimate_untargeted_handoff", "contrast"): 4.3589,
}


@pytest.mark.parametrize(
    "mutation", ["estimate_without_node1_fluctuation", "estimate_untargeted_handoff"]
)
def test_a_broken_node_one_fluctuation_fails_the_qwrong_bias_cells(mutation: str) -> None:
    """B1 mutations: a skipped node-1 fluctuation, and node 1 targeted toward node 2's
    untargeted fit, move A-Qwrong's ``s00``, ``d`` and contrast at n = 4,000 by enough that
    the bias interval lies wholly outside 0.25 with probability at least 0.99 at R; the
    unmutated arm passes."""
    table = _ladder(_pilot())
    for e in study.CONTROL_ESTIMANDS:
        group = _rows_of(table, "A-Qwrong", e, study.CONTROL_N)
        mutated = _standardized((group[mutation] - group["truth"]).to_numpy(float))
        assert mutated == pytest.approx(MUTATED_BIAS[(mutation, e)], abs=0.005)
        assert _discriminated(mutated, study.PROPERTY_REPLICATES) >= 0.99, (e, mutated)
        clean = _standardized((group["estimate"] - group["truth"]).to_numpy(float))
        assert abs(clean) <= 0.1, (e, clean)


# ------------------------------------------------------------------------- S3: the controls

#: C-bothwrong's standardized bias at n = 4,000 in the pilot.
CONTROL_BIAS = {"s00": -4.1473, "d": -2.0798, "contrast": 4.3564}


def test_the_both_wrong_control_has_power() -> None:
    """S3: C-bothwrong's bias interval lies wholly outside 0.25 with probability 1 at R, on
    every control estimand; the Qwrong positives' biases sit inside the bias family above."""
    biases = _control_biases(_ladder(_pilot()))
    for e, expected in CONTROL_BIAS.items():
        assert biases[e] == pytest.approx(expected, abs=0.005), e
        assert _discriminated(biases[e], study.PROPERTY_REPLICATES) >= 0.999, e


#: D-Qwrong's standardized bias on the contrast per rung, and its raw bias.
D_QWRONG_CONTRAST = {1_000: 0.4366, 2_000: 0.4221, 4_000: 0.3399}


def test_d_qwrong_is_no_bias_positive() -> None:
    """D-Qwrong (node-2 outcome without ``L1``, direct representer) is consistent but its
    standardized bias does not vanish: the bias is the product of an outcome error of order 1
    and the learned representer's error, so it stays near 0.3-0.4 SD while the raw bias falls.
    It would fail the 0.25 gate at R, so its cells are reported with no verdict."""
    table = _ladder(_pilot())
    raw = []
    for n, expected in D_QWRONG_CONTRAST.items():
        errors = (lambda g: (g["estimate"] - g["truth"]).to_numpy(float))(
            _rows_of(table, "D-Qwrong", "contrast", n)
        )
        assert _standardized(errors) == pytest.approx(expected, abs=0.005), n
        raw.append(abs(errors.mean()))
    assert raw == sorted(raw, reverse=True)
    assert "D-Qwrong" not in {name.split("_")[0] for name in study.PROPERTY_CELLS["regimen_bias"]}
    assert {name.split("_")[0] for name in study.PROPERTY_CELLS["reported"]} == {"D-Qwrong"}


def test_c_invalid_fails_on_the_same_leg() -> None:
    table = _ladder(_pilot())
    group = table.loc[table["arm"] == pilot.INVALID].sort_values("replicate")
    ratio = sizing.cv_ratio(
        group["estimate"].to_numpy(),
        group["std_error"].to_numpy(),
        group["oracle"].to_numpy(),
        study.VAR_EFF[study.CONTROL_ESTIMAND],
        study.CALIBRATION_N,
    )
    assert ratio < study.PLUGIN_ONLY_CEILING < sizing.SE_BAND[0]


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


# ------------------------------------------------------------------ S2: the direct rows' trend

#: D-both's mean SE over A-both's on shared draws, per rung (contrast).
DIRECT_ANALYTIC_SE = {1_000: 1.0021, 2_000: 0.9791, 4_000: 0.9866}
#: D-both ``d``'s control-variate ratio per rung.
DIRECT_D_TREND = {1_000: 0.9604, 2_000: 0.9636, 4_000: 0.9707}


def test_the_direct_rows_trend_toward_one() -> None:
    """S2: the driver's owner note records a second-order trend, which this reads."""
    table = _ladder(_pilot())
    for n, expected in DIRECT_ANALYTIC_SE.items():
        at = table.loc[(table["n"] == n) & (table["estimand"] == "contrast")]
        means = at.groupby("arm")["std_error"].mean()
        assert means["D-both"] / means["A-both"] == pytest.approx(expected, abs=0.001), n
    for n, expected in DIRECT_D_TREND.items():
        group = _rows_of(table, "D-both", "d", n)
        ratio = sizing.cv_ratio(
            group["estimate"].to_numpy(),
            group["std_error"].to_numpy(),
            group["oracle"].to_numpy(),
            study.VAR_EFF["d"],
            n,
        )
        assert ratio == pytest.approx(expected, abs=5e-4), n
    assert list(DIRECT_D_TREND.values()) == sorted(DIRECT_D_TREND.values())


def test_the_pilot_records_the_c1_selections() -> None:
    _pilot()
    selections = pd.read_csv(pilot.SELECTIONS_CSV)
    assert set(selections["arm"]) == {"D-both", "D-Qwrong"}
    counts = selections.groupby(["arm", "n", "regimen", "node"])["count"].sum()
    assert len(counts) == 2 * len(study.LADDER) * len(law.REGIMENS) * 2
    assert set(counts) == {pilot.PILOT_DRAWS * tools.N_FOLDS}


# ------------------------------------------------------------------------ failure accounting

ACCOUNTED_DRAWS = 1_000


def _synthetic_cells() -> list[tools.SyntheticCell]:
    """Every declared cell, each passing its own verdict (C-invalid's SE at 0.02, the bias
    controls shifted by one SD)."""
    var_eff = properties.var_eff_of_cells()
    out = []
    for group, n in properties.GROUPS:
        for family, name, role, _, e in properties._cells(group, n):
            sd = float(np.sqrt(var_eff[name] / n))
            factor = 0.02 if name.endswith("__plugin_only_control") else 1.0
            shift = sd if family == "regimen_bias" and role == "control" else 0.0
            out.append(
                tools.SyntheticCell(
                    family,
                    name,
                    role,
                    f"{group}_n{n}",
                    n,
                    study.TRUTHS[e],
                    sd,
                    shift,
                    factor,
                    extra={"solved": 1},
                )
            )
    return out


@functools.cache
def _accounted() -> tuple[pd.DataFrame, pd.DataFrame]:
    """A synthetic run that lost draw 7 of every draw group."""
    from tests.studies.evidence import property_failures as pf

    cells = _synthetic_cells()
    rows = tools.synthetic_rows(cells, ACCOUNTED_DRAWS, seed=5)
    groups = tuple(f"{group}_n{n}" for group, n in properties.GROUPS)
    assert "ladder_n4000" in groups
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
    assert set(rows["cell"]) == set(gated["cell"])
    assert pf.NOT_ACCOUNTABLE_LEG not in set(rows["leg"])
    assert rows["gate_passed"].all() and (rows["reason"] == pf.WITHIN_BOUND).all()
    if legs is not None:
        assert legs <= set(rows["leg"])
        clause_rows = rows.loc[rows["leg"].isin(legs)]
        assert (clause_rows["imputation"].str.len() > 0).all()


def test_removing_a_rule_leaves_its_family_unaccounted() -> None:
    """Witness: without the control-variate rule, the calibration family's lost draws fall
    through to the shared rule's empirical-ratio clause, which does not read the statistic the
    verdict reads; with it, they are accounted on the control-variate ratio only."""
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
    cv_leg, empirical_leg = (
        "control-variate ratio in calibration band",
        "se ratio in calibration band",
    )
    assert empirical_leg in set(rows_of["leg"]) and cv_leg not in set(rows_of["leg"])
    assert cv_leg in set(full_rows["leg"]) and empirical_leg not in set(full_rows["leg"])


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


def test_an_unsolved_fit_is_kept_and_counted() -> None:
    """Design review N-a: an unsolved draw stays in its cell's rows and is counted in the
    ``unsolved_fits`` reading; a solved run reads zero."""
    cells = _synthetic_cells()
    rows = tools.synthetic_rows(cells, 40, seed=5)
    name = study.cell("D-both", "s11", 1_000)
    clean = {
        r["cell"]: r["mean"]
        for r in properties.reported_rows(rows)
        if r["property"] == "unsolved_fits"
    }
    assert set(clean.values()) == {0.0}
    rows.loc[(rows["cell"] == name) & (rows["replicate"] == 3), "solved"] = 0
    counted = {
        r["cell"]: r["mean"]
        for r in properties.reported_rows(rows)
        if r["property"] == "unsolved_fits"
    }
    assert counted[name] == pytest.approx(1 / 40)
    assert len(rows.loc[rows["cell"] == name]) == 40
