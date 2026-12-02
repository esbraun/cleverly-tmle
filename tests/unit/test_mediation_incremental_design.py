r"""The design of ``mediation-incremental`` on law S (plan X5 2.3 (IPSI) and 5.4).

The incremental truths of :mod:`tests.studies._mediation_incremental_law` are pinned against
the plan's own quadrature (``pop.py`` of the plan scripts, ``ipsi_fit`` at the truth); the
W-only pseudo-regression class reproduces :math:`\Delta s` and :math:`q_2` on the grid, and a
per-arm fit of the same targets does not (the nonzero witness for pooling them); the in-sample
fit on the grid at the true nuisances is the truth, with every score solved; and the one-step
arm of the ``b``-tilt check is the plug-in plus the mean of the influence curve, centred, which
differs from the plug-in on a sample.
"""

from __future__ import annotations

import functools

import numpy as np
import pytest

from cleverly.estimators import _mediation_targeting
from cleverly.estimators._mediation_nuisance import fit_incremental_pseudo
from tests.studies import _mediation_incremental_law as law
from tests.studies import _mediation_static_law as static
from tests.studies import mediation_incremental as incremental
from tests.studies import mediation_incremental_btilt as btilt

pytestmark = pytest.mark.xdist_group("mediation_incremental_design")

#: ``ipsi_fit(law_S(v), truth, [0.5, 2], target=False)`` of the plan's ``pop.py``, to 6 digits:
#: theta10, then theta1d and theta2d at delta 0.5 and 2.
PLAN_TRUTH = {
    "S": (0.630628, 0.589857, 0.601188, 0.672051, 0.651625),
    "S0": (0.520617, 0.484956, 0.492448, 0.556277, 0.534714),
}


@pytest.mark.parametrize("name", sorted(PLAN_TRUTH))
def test_truth_matches_the_plan_quadrature(name: str) -> None:
    np.testing.assert_allclose(law.truth(law.LAWS[name]), PLAN_TRUTH[name], atol=1e-6)


def test_effects_are_the_engine_contrasts() -> None:
    blocks = np.array([0.5, 0.6, 0.55, 0.4, 0.45])
    np.testing.assert_allclose(
        law.effects(blocks), [0.05, 0.05, 0.1, -0.05, -0.05, -0.1], atol=1e-15
    )
    assert law.effect_names()[:3] == tuple(
        f"{stem}[{law.interventions()[0].name}]" for stem in ("de_ipsi", "ie_ipsi", "te_ipsi")
    )


@functools.cache
def _grid(name: str) -> object:
    return static.grid(law.LAWS[name], kw=8, km=12)


@pytest.mark.parametrize("name", ["S", "S0"])
def test_w_only_class_reproduces_its_truth_on_the_grid(name: str) -> None:
    target = law.LAWS[name]
    grid = _grid(name)
    w = grid[list(static.COVARIATES)].to_numpy()
    weight = grid["weight"].to_numpy()
    m1, m2 = grid["M1"].to_numpy(), grid["M2"].to_numpy()
    w1, w2, w3 = w.T
    truth = law.w_features(target, w, km=20)
    pseudo_outcomes = []
    if target.has_z:
        for a in (0.0, 1.0):
            pseudo_outcomes.append(
                target.b(a, 1.0, m1, m2, w1, w2, w3) - target.b(a, 0.0, m1, m2, w1, w2, w3)
            )
    pseudo_outcomes.append(
        law._u(target, 1.0, m1, m2, w1, w2, w3) - law._u(target, 0.0, m1, m2, w1, w2, w3)
    )
    for column, outcome in enumerate(pseudo_outcomes):
        model = law.IncrementalPseudoRegression(name).fit(w, outcome, weight)
        np.testing.assert_allclose(model.predict(w), truth[:, column], atol=1e-8)
        # A per-arm fit targets E[. | A, W], which differs wherever M depends on A.
        design = np.column_stack([grid["A"].to_numpy(), w])
        per_arm = static.TruePseudoRegression(name).fit(design, outcome, weight)
        assert np.max(np.abs(per_arm.predict(design) - truth[:, column])) > 1e-3


@pytest.mark.parametrize("name", ["S", "S0"])
def test_population_fit_at_the_truth_is_the_truth(name: str) -> None:
    target = law.LAWS[name]
    grid = static.grid(target)
    result, estimator = law.fit(target, grid, "truth", seed=0, population=True)
    np.testing.assert_allclose(result.targeting.psi, law.truth(target), atol=1e-8)
    assert max(result.targeting.final.values()) <= 1e-10
    psi, influence = law.one_step(result, estimator)
    np.testing.assert_allclose(psi, law.truth(target), atol=1e-8)
    weights = np.asarray(result.data.weights, dtype=float)
    np.testing.assert_allclose(np.average(influence, axis=0, weights=weights), 0.0, atol=1e-12)


def test_one_step_is_the_plug_in_plus_the_mean_curve() -> None:
    target = law.LAWS["S"]
    frame = target.draw(law.N, 20261202)
    result, estimator = law.fit(target, frame, law.ORACLE_HR, seed=5)
    data = result.data
    initial = _mediation_targeting.target_incremental(
        data,
        estimator._outcome(data),
        result.nuisance,
        fit_incremental_pseudo(data, result.nuisance).oof,
        estimator._deltas(data),
        bound=result.targeting.bound,
        alpha=estimator.submodel_alpha,
        tol=estimator.tol,
        targeted=False,
    )
    assert initial.passes == 0
    psi, influence = law.one_step(result, estimator)
    correction = initial.influence.mean(axis=0)
    np.testing.assert_allclose(psi, initial.psi + correction, atol=1e-14)
    np.testing.assert_allclose(influence.mean(axis=0), 0.0, atol=1e-14)
    # Nonzero witness: on a sample the correction moves every block off the plug-in.
    assert np.all(np.abs(correction) > 1e-5)
    # And the TMLE is a different estimator on the same fits.
    assert np.max(np.abs(psi - result.targeting.psi)) > 1e-5


def test_check_reads_effects_as_block_contrasts() -> None:
    psi = np.array([0.5, 0.6, 0.55, 0.4, 0.45])
    influence = np.arange(25, dtype=float).reshape(5, 5)
    estimates, curves = btilt._with_effects(psi, influence, law.contrasts())
    np.testing.assert_allclose(estimates[5:], law.effects(psi), atol=1e-15)
    np.testing.assert_allclose(curves[:, 5], influence[:, 2] - influence[:, 0])
    assert len(btilt.labels()) == estimates.shape[0] == 11


def test_initial_fits_give_the_engine_fit_and_its_one_step() -> None:
    target = law.LAWS["S"]
    frame = target.draw(law.N, 20261203)
    fits = law.initial(target, frame, law.ORACLE_HR, seed=9)
    result, estimator = law.fit(target, frame, law.ORACLE_HR, seed=9)
    np.testing.assert_allclose(fits.target().psi, result.targeting.psi, atol=1e-14)
    for got, expected in zip(fits.one_step(), law.one_step(result, estimator), strict=True):
        np.testing.assert_allclose(got, expected, atol=1e-14)


def _truths(mode: str) -> np.ndarray:
    if mode == "control":
        blocks = static.truth(static.LAWS["S"])
        return np.concatenate([blocks, static.effects(blocks)])
    blocks = law.truth(law.LAWS["S"])
    return np.concatenate([blocks, law.effects(blocks)])


def _write(path, miss: dict, draws: int = 200, refuse: tuple = ()) -> list:
    """Synthetic lines: both arms exact up to noise, except the TMLE missing row ``miss[mode]``
    on half the draws, and the check's draws in ``refuse`` refused by the loop."""
    import json

    lines = []
    for mode in ("control", "check"):
        truths = _truths(mode)
        for r in range(draws):
            noise = 1e-4 * ((r * 7) % 5) * np.arange(1, len(truths) + 1)
            tmle = truths + noise
            if r % 2 and miss.get(mode) is not None:
                tmle[miss[mode]] += 1.0
            se = [0.01] * len(truths)
            record = {
                "mode": mode,
                "replicate": r,
                "onestep": {"estimate": (truths - noise).tolist(), "se": se},
            }
            if mode == "check" and r in refuse:
                record["tmle_error"] = "DataError: unsolved"
            else:
                record["tmle"] = {"estimate": tmle.tolist(), "se": se}
            lines.append(json.dumps(record))
    path.mkdir()
    (path / "x.jsonl").write_text("\n".join(lines) + "\n")
    return [path]


def _summary(raws: list):
    return btilt.summarize(raws, draws=200, control_draws=200, write=False)


def test_check_rule_fires_on_any_row(tmp_path) -> None:
    for row in (2, 7):  # a block, then an effect
        table = _summary(_write(tmp_path / str(row), {"control": 4, "check": row}))
        assert btilt.control_detects(table)
        assert btilt.decision(table) == "weighted"
        check = table[(table["mode"] == "check") & (table["reading"] == "kept")]
        assert check["fires"].tolist() == [k == row for k in range(11)]


def test_check_reads_unweighted_only_when_the_control_detects(tmp_path) -> None:
    assert btilt.decision(_summary(_write(tmp_path / "a", {"control": 4}))) == "unweighted"
    assert btilt.decision(_summary(_write(tmp_path / "b", {}))) == "control failed"
    # A firing check row decides whatever the control shows.
    assert btilt.decision(_summary(_write(tmp_path / "c", {"check": 7}))) == "weighted"


def test_refused_loops_are_misses_in_the_second_reading(tmp_path) -> None:
    table = _summary(_write(tmp_path / "r", {"control": 4}, refuse=tuple(range(0, 200, 4))))
    check = table[table["mode"] == "check"]
    kept = check[check["reading"] == "kept"]
    as_miss = check[check["reading"] == "refused_as_miss"]
    assert not kept["fires"].any() and kept["used"].iloc[0] == 150
    assert as_miss["fires"].all() and as_miss["used"].iloc[0] == 200
    assert btilt.decision(table) == "weighted"


def test_population_g1_b1_loop_solves_the_b_tilt() -> None:
    """Plan 4.1: the IPSI g1+b1 population cell, where a log-likelihood comparison written in
    eta stalls the line search, converges with every score, the b tilt's included, below 1e-10."""
    target = law.LAWS["S"]
    result, _ = law.fit(target, _grid("S"), "g1+b1", seed=0, population=True)
    assert max(v for k, v in result.targeting.final.items() if k.startswith("b[")) < 1e-10
    assert max(result.targeting.final.values()) <= 1e-10


@pytest.mark.parametrize("cell", ["q2", "p1"])
def test_law_s_draws_converge_with_no_inner_code(cell: str) -> None:
    """Plan 4.1 on law S: a strong q error (q2) converges in the loop, and an intercept-only
    pseudo-regression (p1), whose first-pass g tilt has exactly zero columns, converges with
    no failure code, because the rank-revealed basis drops them."""
    target = law.LAWS["S"]
    result, _ = law.fit(target, target.draw(law.N, 102), cell, seed=2)
    assert max(result.targeting.final.values()) <= 1e-10
    assert result.targeting.codes == {}
    if cell == "p1":
        fits = law.initial(target, target.draw(law.N, 102), cell, seed=2)
        g1 = 1.0 / (
            1.0 + np.exp(-_mediation_targeting._shrunk_logit(fits.nuisance.oof.g[:, 1], 0.9995))
        )
        columns = _mediation_targeting._g_columns(
            g1, fits.pseudo.oof["ubar"], fits.pseudo.oof["q2"], law.DELTAS
        )
        assert np.sum(~np.any(columns, axis=0)) == 3


# ----------------------------------------------------------------------------- the limits (5.4)

LIMIT_TOLERANCE = 0.006
ROBUSTNESS = [(name, cell) for name in ("S", "S0") for cell in incremental.CELLS[name]]


@functools.cache
def _population(name: str, cell: str, submodel: str = "weighted") -> tuple[np.ndarray, np.ndarray]:
    """The cell's effects at its population fit and their influence curves' SD at n = 2000."""
    target = law.LAWS[name]
    grid = static.grid(target)
    estimator = law.engine(target, cell, seed=0, population=True)
    data = static.mediation_data(target, grid)
    fits = law.Initial(
        estimator,
        data,
        estimator._outcome(data),
        *_nuisance(estimator, data),
    )
    targeting = fits.target(submodel=submodel)
    assert max(targeting.final.values()) < 1e-10
    weights = np.asarray(data.weights, dtype=float)
    weights = weights / weights.sum()
    curves = np.column_stack(
        [targeting.influence[:, i] - targeting.influence[:, k] for i, k in law.contrasts()]
    )
    sd = np.sqrt(weights @ curves**2 / law.N)
    return law.effects(np.asarray(targeting.psi)), sd


def _nuisance(estimator, data):  # type: ignore[no-untyped-def]
    from cleverly.estimators._mediation_nuisance import draw_folds, fit_nuisances

    outcome = estimator._outcome(data)
    folds = draw_folds(data, estimator.n_folds, estimator.cross_fit, estimator.random_state)
    nuisance = fit_nuisances(data, outcome, estimator._learners(data), folds, ())
    return nuisance, fit_incremental_pseudo(data, nuisance)


def _limit(name: str, cell: str, submodel: str = "weighted") -> np.ndarray:
    truth = np.array([incremental.truths(name)[e] for e in law.effect_names()])
    _, sd = _population(name, "truth")
    effects, _ = _population(name, cell, submodel)
    return (effects - truth) / sd


@pytest.mark.parametrize(("name", "cell"), ROBUSTNESS, ids=[f"{n}:{c}" for n, c in ROBUSTNESS])
def test_every_cell_limit_is_the_declared_one_with_every_tilt_solved(name: str, cell: str) -> None:
    limit = _limit(name, cell)
    expected = incremental.LIMITS[name].get(cell, (0.0,) * 6)
    np.testing.assert_allclose(limit, expected, atol=LIMIT_TOLERANCE)
    if cell in incremental.CONSISTENT[name]:
        assert np.max(np.abs(limit)) <= 0.01
    if cell in incremental.MUST_FAIL[name]:
        declared = incremental.EFFECT_LABELS.index(incremental.MUST_FAIL[name][cell])
        assert abs(limit[declared]) >= 0.377


@pytest.mark.parametrize("cell", sorted(incremental.POOLED_LIMITS["S"]))
def test_the_switch_moves_the_limits_it_names(cell: str) -> None:
    """The cells whose kind the weighted switch re-chose read the plan's pooled limits under
    mutation M21, so the move is the submodel's (q1+p1: 0.00 pooled, +0.95 weighted on
    ie[0.5])."""
    np.testing.assert_allclose(
        _limit("S", cell, "pooled"), incremental.POOLED_LIMITS["S"][cell], atol=LIMIT_TOLERANCE
    )


def test_the_cell_lists_are_declared_once() -> None:
    for name in ("S", "S0"):
        cells = incremental.CELLS[name]
        assert len(cells) == len(set(cells))
        assert set(incremental.LIMITS[name]) == set(incremental.MUST_FAIL[name]) | set(
            incremental.READING[name]
        )


def test_pilot_summary_reads_every_cell_and_child(tmp_path) -> None:
    import json

    from tests.studies import mediation_incremental_pilot as pilot

    rng = np.random.default_rng(0)
    lines = []
    for name in pilot.LAWS:
        truths = incremental.truths(name)
        for r in range(5):
            fits = {}
            for cell in (*pilot.pilot_cells(name), *pilot.CHILDREN):
                if cell in pilot.CHILDREN and pilot.CHILDREN[cell] not in incremental.CELLS[name]:
                    continue
                readings = {
                    label: [truths[label] + 0.01 * rng.normal(), 0.01] for label in pilot.labels()
                }
                fits[cell] = {"readings": readings, "passes": 10 + r, "codes": {}, "seconds": 0.1}
            fits["q1"] = {"error": "DataError: unsolved", "seconds": 0.1}
            lines.append(json.dumps({"mode": "pilot", "law": name, "replicate": r, "fits": fits}))
    (tmp_path / "p.jsonl").write_text("\n".join(lines) + "\n")
    table = pilot.summarize([tmp_path], draws=5, write=False)
    s = table[table["law"] == "S"]
    assert set(s["cell"]) == {"truth", *incremental.CELLS["S"], *pilot.CHILDREN}
    assert (s.loc[s["cell"] == "q1", "refused"] == 5).all()
    assert (s.loc[s["cell"] == "g1", "passes_max"] == 14).all()
    assert s.loc[s["cell"] == "g1", "minus_truth_low_99"].notna().all()
    assert "b4" not in set(s["cell"])
