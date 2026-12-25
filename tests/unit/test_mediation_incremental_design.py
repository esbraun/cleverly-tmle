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
import importlib

import numpy as np
import pandas as pd
import pytest

from cleverly.estimators import _mediation_targeting
from cleverly.estimators._mediation_nuisance import fit_incremental_pseudo
from cleverly.utils.bounds import OutcomeFloor
from tests.studies import _mediation_incremental_law as law
from tests.studies import _mediation_static_law as static
from tests.studies import mediation_incremental as incremental
from tests.studies import mediation_incremental_btilt as btilt
from tests.studies.evidence.registry import StudyRecord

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
            1.0
            + np.exp(
                -_mediation_targeting._shrunk_logit(
                    fits.nuisance.oof.g[:, 1], OutcomeFloor.fixed(0.9995)
                )
            )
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
    mutation M21, so the move is the submodel's (q1+p1: 0.00 pooled, -0.91 weighted on
    de[2]; r1+b1 te[2]: -0.56 pooled, -0.43 weighted)."""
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


def test_every_control_is_declared_on_its_largest_prediction() -> None:
    """Plan 5.1: a must-fail kind is fixed before the pilot from limit / own-eff >= 0.377, on
    the effect with the largest prediction (``h1+b2`` on ``de`` by 5.4's exception: ``ie``'s own
    SD collapses at fixed nuisance limits; a ``g`` cell's prediction is its pilot); ``r1+b1``,
    below 0.377 on every effect, is a reading, and the plug-in gates every effect that
    reaches it."""
    for name in ("S", "S0"):
        own = incremental.OWN_OVER_EFFICIENT[name]
        limits = {**incremental.LIMITS[name], **incremental.CONTROL_LIMITS[name]}

        def prediction(cell: str, limits: dict = limits, own: dict = own) -> np.ndarray:
            return np.abs(np.asarray(limits[cell])) / np.asarray(own[cell])

        declared = {**incremental.MUST_FAIL[name], **incremental.CONTROLS[name]}
        for cell, effect in declared.items():
            index = incremental.EFFECT_LABELS.index(effect)
            assert prediction(cell)[index] >= 0.377, (name, cell)
            if not cell.startswith(("g", "h1+b2")):
                assert prediction(cell)[index] == prediction(cell).max(), (name, cell)
        gated = {
            incremental.EFFECT_LABELS[i]
            for i, value in enumerate(prediction("b3+plug_in"))
            if value >= 0.377
        }
        assert gated == set(incremental.NECESSITY[name])
    r1b1 = np.abs(incremental.LIMITS["S"]["r1+b1"]) / incremental.OWN_OVER_EFFICIENT["S"]["r1+b1"]
    assert r1b1.max() < 0.377
    assert "r1+b1" in incremental.READING["S"]


@pytest.mark.parametrize("name", ["S", "S0"])
def test_every_control_limit_is_the_declared_one(name: str) -> None:
    """M12's and the plug-in's limits under the weighted tilt (minor m1 of the pilot review)."""
    target = law.LAWS[name]
    estimator = law.engine(target, "truth", seed=0, population=True)
    data = static.mediation_data(target, static.grid(target))
    truth = np.array([incremental.truths(name)[e] for e in law.effect_names()])
    _, sd = _population(name, "truth")
    for label, cell, kwargs in (
        ("g1+no_g_tilt", "g1", {"mutation": "no_g_tilt"}),
        ("b3+plug_in", "b3", {"targeted": False}),
    ):
        cell_estimator = law.engine(target, cell, seed=0, population=True)
        fits = law.Initial(
            cell_estimator, data, cell_estimator._outcome(data), *_nuisance(cell_estimator, data)
        )
        psi = law.effects(np.asarray(fits.target(**kwargs).psi))
        np.testing.assert_allclose(
            (psi - truth) / sd, incremental.CONTROL_LIMITS[name][label], atol=LIMIT_TOLERANCE
        )
    del estimator


def test_the_pilot_reads_the_engine_fit_and_its_se() -> None:
    """The pilot's estimate and SE of the truth cell equal ``MediationTMLE.fit`` (minor m3)."""
    from tests.studies import mediation_incremental_pilot as pilot

    target = law.LAWS["S0"]
    frame = target.draw(law.N, 20261204)
    fits = pilot.fit_cells("S0", ("truth",), frame, 11)
    result, _ = law.fit(target, frame, "truth", seed=11)
    for label, (psi, se) in fits["truth"]["readings"].items():
        assert abs(psi - float(result[label].psi)) < 1e-12, label
        assert abs(se - float(result[label].std_error)) < 1e-12, label
    assert set(fits["truth"]["inner"]) == set(result.targeting.tilts)


def test_a_refusal_is_parsed_by_cause() -> None:
    from cleverly.exceptions import DataError
    from tests.studies import mediation_incremental_pilot as pilot

    cap = pilot.refusal(DataError("left the g score(s) unsolved after 2000 passes (largest"))
    assert cap["reason"] == "cap" and cap["passes"] == 2000
    assert pilot.refusal(DataError("the b[2] tilt took a non-finite step"))["reason"] == "nonfinite"
    assert pilot.refusal(DataError("something else"))["reason"] == "other"


def _pilot_lines(pilot, rng, draws: int, bias: dict | None = None) -> list:  # type: ignore[no-untyped-def]
    """Synthetic engine-pilot lines: every cell near its truth plus its declared limit."""
    import json

    bias = bias or {}
    lines = []
    for name in pilot.LAWS:
        truths = incremental.truths(name)
        sds = incremental.efficient_sds(name)
        for r in range(draws):
            fits = {}
            for cell in (*pilot.pilot_cells(name), *pilot.CHILDREN):
                if cell in pilot.CHILDREN and pilot.CHILDREN[cell] not in incremental.CELLS[name]:
                    continue
                limit = pilot._limit(name, cell) or (0.0,) * 6
                readings = {}
                for label in pilot.labels():
                    shift = 0.0
                    if label in law.effect_names():
                        shift = limit[law.effect_names().index(label)] * sds[label]
                    shift += bias.get((name, cell, label), 0.0) * sds[label]
                    noise = sds[label] * rng.normal()
                    readings[label] = [truths[label] + shift + noise, sds[label]]
                fits[cell] = {
                    "readings": readings,
                    "passes": 10 + r % 7,
                    "codes": {"g": {"singular_hessian": 1}} if r == 0 else {},
                    "inner": {"g": 50 if r == 1 else 4},
                    "seconds": 0.1,
                }
            if name == "S" and r == 2:
                fits["q1"] = {"error": "DataError: x", "reason": "cap", "passes": 2000}
            lines.append(
                json.dumps({"mode": "pilot", "law": name, "cell": "", "replicate": r, "fits": fits})
            )
    return lines


def test_pilot_summary_reads_every_cell_child_and_cause(tmp_path) -> None:
    from tests.studies import mediation_incremental_pilot as pilot

    rng = np.random.default_rng(0)
    (tmp_path / "p.jsonl").write_text("\n".join(_pilot_lines(pilot, rng, 6)) + "\n")
    table, fits, calibration = pilot.summarize([tmp_path], draws=6, write=False)
    s = fits[fits["law"] == "S"].set_index("cell")
    assert set(s.index) == {"truth", *incremental.CELLS["S"], *pilot.CHILDREN}
    assert s.loc["q1", "refused_cap"] == 1 and s.loc["q1", "passes_at_cap"] == 1
    assert s.loc["g1", "passes_max"] == 15 and s.loc["g1", "inner_at_cap"] == 1
    assert s.loc["g1", "codes"] == "g:singular_hessian=1"
    labelled = table[(table["law"] == "S") & (table["cell"] == "g1")]
    assert labelled["difference_low"].notna().all()
    assert set(calibration.columns) >= {"se_ratio", "se_ratio_bootstrap_sd", "c", "coverage"}
    assert len(calibration) == 22
    with_limit = table[(table["cell"] == "q1+b1") & (table["label"] == law.effect_names()[5])]
    assert np.allclose(with_limit["limit"], -2.93)


def test_classify_demotes_a_control_and_refuses_while_pilots_are_owed(tmp_path) -> None:
    from tests.studies import mediation_incremental_pilot as pilot

    rng = np.random.default_rng(1)
    te2 = law.effect_names()[5]
    de2 = law.effect_names()[3]
    # q1+p1's de[2] pilot reads on the wrong side of its limit: an engine sign defect, demoted.
    lines = _pilot_lines(pilot, rng, 150, bias={("S", "q1+p1", de2): 2.0})
    (tmp_path / "p.jsonl").write_text("\n".join(lines) + "\n")
    table, fits, _ = pilot.summarize([tmp_path], draws=150, write=False)
    outcome = pilot.classify(table, fits)
    assert ("S", "q1+p1", de2) in outcome["demoted"]
    assert ("S", "q1+b1", te2) not in outcome["demoted"]
    assert "S/q1" in outcome["over_limit"]  # 1 refusal in 150 draws
    with pytest.raises(RuntimeError, match="calibration pilots owed"):
        pilot.ready(outcome)
    assert outcome["slow_g_owed"]
    capped = pilot.cap_refusals(pilot.read_raw([tmp_path]))
    assert capped == [(("pilot", "S", "", 2), "q1")]
    owed = pilot.classify(table, fits, cap_refused=capped)["replay_owed"]
    assert owed == ["S/pilot||q1/2"]


# ----------------------------------------------------------------------- IPSI sizing (plan 5.4)


@pytest.mark.parametrize(
    ("rows", "coverage", "expected"),
    [
        (6, 0.936, 8_000),
        (6, 0.934, 8_800),
        (6, 0.932, 12_000),
        (6, 0.930, 15_600),
        (2, 0.932, 10_000),
        (2, 0.930, 14_400),
    ],
)
def test_the_calibration_r_is_the_plans_joint_need(
    rows: int, coverage: float, expected: int
) -> None:
    """``ipsi_r83.txt`` of the plan: the joint need of the 22 rows at c = 0.572."""
    from tests.studies import mediation_incremental_sizing as sizing

    coverages = [coverage] * rows + [0.95] * (22 - rows)
    assert sizing.calibration_replicates([0.572] * 22, coverages) == expected


def test_the_calibration_r_covers_dispersion_and_the_bonferroni_bound() -> None:
    from tests.studies import mediation_incremental_sizing as sizing

    assert sizing.calibration_replicates([1.5] * 22, [0.95] * 22) == 10_000
    assert sizing.calibration_replicates([0.3] * 22, [0.95] * 22) == 8_000
    assert round(sizing.CALIBRATION_Z, 3) == 3.506


def test_the_slow_g_pass_is_the_plans() -> None:
    """Plan 5.4: at bias 0.18 the pass is 0.997, 0.954 and 0.52 at SE ratio 0.95, 0.93, 0.90."""
    from tests.studies import mediation_incremental_sizing as sizing

    got = [sizing.slow_g_pass(0.18, ratio) for ratio in (0.95, 0.93, 0.90)]
    np.testing.assert_allclose(got, [0.997, 0.954, 0.52], atol=0.003)
    plug = sizing.slow_g_pass(0.18, 0.97)
    assert sizing.slow_g_predictive_pass(0.18, 1_000, 0.97, 0.02) < plug


def test_a_g_cell_is_classified_by_its_pilot_bound_alone() -> None:
    from tests.studies import mediation_incremental_sizing as sizing

    # A g cell whose limit predicts 0.1 still holds on a pilot bound above 0.377 ...
    assert sizing.must_fail_holds("g1+p1", 0.1, 1.0, 0.5, 1_000)
    # ... while a correct-g cell needs its prediction too.
    assert not sizing.must_fail_holds("q1+p1", 0.1, 1.0, 0.5, 1_000)
    assert not sizing.must_fail_holds("g1+no_g_tilt", 0.7, 1.0, -0.8, 1_000)


def test_the_slow_g_ladder_cells() -> None:
    assert [law.slow_g_cell(n, r) for n, r in incremental.SLOW_G_RUNGS] == [
        "gt0.840",
        "gt0.529",
        "gt0.333",
        "gt0.637",
        "gt0.482",
    ]
    assert incremental.slow_g_cells(2_000) == ("gt0.529", "gt0.637")
    assert incremental.slow_g_rate(500, "gt0.840") == pytest.approx(1 / 3)
    x = np.random.default_rng(0).uniform(-1, 1, (40, 3))
    np.testing.assert_allclose(
        law.SlowG("S", 1.0).probability(x), static.Oracle("S", "g", "g1").probability(x)
    )
    assert law.bound_at(law.N) == law.BOUND
    sds = incremental.efficient_sds("S")
    quarter = incremental.efficient_sds("S", 4 * law.N)
    assert quarter["te_ipsi[odds x2]"] == pytest.approx(sds["te_ipsi[odds x2]"] / 2)


def test_the_calibration_screen_follows_up_a_law_in_its_zone() -> None:
    import pandas as pd

    from tests.studies import mediation_incremental_pilot as pilot

    rows = []
    for name in pilot.LAWS:
        for label in pilot.labels():
            # S's first block sits 3 SD off ratio 1: between 2.576 and 3.506, so S owes stage 2.
            ratio = 1.0 + (3.0 * 0.012 if (name, label) == ("S", pilot.labels()[0]) else 0.0)
            rows.append(
                {
                    "law": name,
                    "label": label,
                    "draws": 4_000,
                    "refused": 0,
                    "se_ratio": ratio,
                    "se_ratio_bootstrap_sd": 0.012,
                    "c": 0.576,
                    "coverage": 0.95,
                    "stage": 1,
                }
            )
    outcome = pilot._calibration_outcome(pd.DataFrame(rows), {})
    assert outcome["calibration_followup"] == ["S"]
    assert outcome["calibration_owed"] == ["S: the 12,000-draw follow-up is owed"]
    assert outcome["calibration_flags"] == []
    assert outcome["calibration_replicates"] == 8_000


def test_the_slow_g_summary_reads_each_rung(tmp_path) -> None:
    import json

    from tests.studies import mediation_incremental_pilot as pilot

    rng = np.random.default_rng(3)
    truths = incremental.truths("S")
    lines = []
    for n in incremental.SLOW_G_SIZES:
        sds = incremental.efficient_sds("S", n)
        for r in range(40):
            fits = {}
            for cell in ("truth", *incremental.slow_g_cells(n)):
                readings = {
                    label: [truths[label] + sds[label] * rng.normal(), sds[label]]
                    for label in pilot.labels()
                }
                fits[cell] = {"readings": readings, "passes": 5, "codes": {}, "inner": {"g": 3}}
            record = {"mode": "gslow", "law": "S", "cell": f"n{n}", "replicate": r, "fits": fits}
            lines.append(json.dumps(record))
    (tmp_path / "g.jsonl").write_text("\n".join(lines) + "\n")
    table = pilot.summarize_gslow([tmp_path], draws=40, write=False)
    rungs = table[table["cell"] != "truth"]
    assert set(rungs["cell"]) == {law.slow_g_cell(n, r) for n, r in incremental.SLOW_G_RUNGS}
    assert rungs["predictive_pass"].between(0, 1).all()
    assert rungs["difference"].notna().all()
    gated = table[np.isclose(table["rate"], 1 / 3)]
    assert len(gated) == 3 * 6


def test_a_converged_replay_recovers_the_draw_and_names_the_cap(tmp_path) -> None:
    import json

    from tests.studies import mediation_incremental_pilot as pilot

    rng = np.random.default_rng(2)
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "p.jsonl").write_text("\n".join(_pilot_lines(pilot, rng, 150)) + "\n")
    table, fits, _ = pilot.summarize([raw], draws=150, write=False)
    records = pilot.read_raw([raw])
    capped = pilot.cap_refusals(records)
    replays = tmp_path / "replay"
    replays.mkdir()
    line = {
        "mode": "replay",
        "law": "S",
        "cell": "pilot||q1|8000",
        "replicate": 2,
        "cap": 8000,
        "fits": {"q1": {"readings": {}, "passes": 3100}},
    }
    (replays / "r.jsonl").write_text(json.dumps(line) + "\n")
    replay = pilot.summarize_replay([replays])
    recovered, needed = pilot.recovered_draws(records, replay)
    assert recovered == {"S/q1": 1} and needed == {"S/q1": 3100}
    outcome = pilot.classify(
        table, fits, cap_refused=capped, replay=replay, recovered=recovered, passes_needed=needed
    )
    assert outcome["replay_owed"] == [] and "S/q1" not in outcome["over_limit"]
    assert outcome["declared_cap"] == 3100
    # Without the raw directories the cap refusals are owed, never silently absent.
    assert pilot.classify(table, fits)["replay_owed"]


def test_a_crash_is_recorded_and_a_bound_reading_needs_a_diagnosis(monkeypatch) -> None:
    from tests.studies import mediation_incremental_pilot as pilot
    from tests.studies import mediation_static_sizing as shared

    def broken(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise ZeroDivisionError("a bug")

    monkeypatch.setattr(pilot.law, "initial", broken)
    out = pilot.fit_cells("S", ("g1",), law.LAWS["S"].draw(200, 1), 3)
    assert out["g1"]["reason"] == "crash" and "ZeroDivisionError" in out["g1"]["trace"]
    assert out["g1+no_g_tilt"]["reason"] == "parent"
    outcome = {
        "calibration_replicates": 8000,
        "calibration_owed": [],
        "calibration_refused": [],
        "over_limit": [],
        "family": shared.FamilySize(4400, read_by_bound=[("S", "h1+r1", "ie")]),
        "slow_g_owed": [],
        "replay_owed": [],
        "extended_incomplete": [],
        "crashed": ["S/g1"],
        "flagged": [],
        "calibration_flags": [],
        "demoted": [],
        "nonfinite": [],
    }
    with pytest.raises(RuntimeError, match=r"crashed.*no recorded diagnosis: \[\('S', 'h1\+r1'"):
        pilot.ready(outcome)


# ----------------------------------------------------------------------------- the declaration


def test_the_declared_counts_are_the_committed_pilots() -> None:
    """Plan 5.1, 5.4: every count and kind the declaration sets is the committed pilots'."""
    from tests.studies import mediation_incremental_pilot as pilot
    from tests.studies import mediation_incremental_sizing as sizing

    outcome = pilot.classify_committed()
    pilot.ready(outcome)
    assert outcome["calibration_replicates"] == incremental.CALIBRATION_REPLICATES
    family = outcome["family"]
    assert family.replicates == incremental.CONSISTENT_REPLICATES <= sizing.R_MAX
    read = set(family.read_by_bound) | set(family.read_by_path)
    assert read == set(incremental.PILOT_READINGS)
    assert {(name, cell) for name, cell, _ in outcome["demoted"]} == set(incremental.PILOT_DEMOTED)
    assert outcome["declared_cap"] == pilot.CAP
    assert not outcome["slow_g_claim"]
    from tests.studies import mediation_incremental_slow_g as slow

    assert slow.SLOW_G_CLAIMED is outcome["slow_g_claim"]


def test_the_record_keeps_the_pilots_seeds() -> None:
    """Registering the record moves no pilot seed: ``stream_seed`` reads only its seeds."""
    from types import SimpleNamespace

    from tests.studies.evidence.seeds import stream_seed

    bare = SimpleNamespace(seed=incremental.SEED, resampling_seed=incremental.RESAMPLING_SEED)
    for labels in (
        ("x5i-pilot/ipsi-1", "S", "pilot", 0),
        ("x5i-calpilot/ipsi-1", "S0", "truth", 9),
    ):
        assert incremental.sample_seed(*labels) == stream_seed(bare, *labels)  # type: ignore[arg-type]
    assert incremental.sample_seed("x5i-pilot/ipsi-1", "S", "pilot", 0) == 977756669


@pytest.mark.parametrize("name", ["S", "S0", "null_iie", "null_ide"])
def test_the_declared_efficiency_bounds_are_the_curves_at_the_truth(name: str) -> None:
    sds = incremental.efficient_sds(name)
    for label, value in incremental.EFFICIENCY_BOUNDS.items():
        law_name = next(
            n for n in sorted(law.LAWS, key=len, reverse=True) if label.startswith(f"{n}_")
        )
        if law_name != name:
            continue
        short = label[len(law_name) + 1 :]
        expected = sds[incremental.ENGINE[short]] * np.sqrt(incremental.N)
        assert value == pytest.approx(expected, abs=2e-6), label


def test_the_cells_cover_the_plan_s_families() -> None:
    cells = incremental.PROPERTY_CELLS
    assert len(cells["interval_calibration"]) == 22 * 3
    consistent = sum(len(c) for c in incremental.CONSISTENT.values())
    assert consistent == 27
    controls = sum(len(c) for c in incremental.MUST_FAIL.values())
    assert (
        len(cells["mediation_robustness"])
        == 6 * consistent - len(incremental.PILOT_READINGS) + controls
    )
    every = sum(len(c) for c in incremental.CELLS.values()) * 6
    assert len(cells["mediation_robustness"]) + len(cells["mediation_robustness_reading"]) == every
    assert cells["g_targeting_necessity"] == ("S_te_x0.5__untilted", "S0_te_x0.5__untilted")
    assert len(cells["g_targeting_necessity_reading"]) == 2 * 12 - 2 + 2
    assert "S_te_x0.5__displacement" in cells["g_targeting_necessity_reading"]
    assert set(cells[incremental.CALIBRATION_READING]) == set(incremental.READING_PREDICTIONS)
    assert len(cells[incremental.CALIBRATION_READING]) == 11
    assert len(cells["targeting_necessity"]) == 2 * 4 * 2
    assert len(cells["type_i_error"]) == len(cells["power"]) == 4
    # Every declared control is gated on its declared effect, and nothing else is.
    for name, declared in incremental.MUST_FAIL.items():
        for cell, effect in declared.items():
            assert incremental.robustness_cell(name, cell, effect) in cells["mediation_robustness"]
    # The pilot's reading leaves the gate.
    assert "S_q2__te_x0.5" in cells["mediation_robustness_reading"]
    assert incremental.STUDY.property_cells is cells
    assert incremental.STUDY.publication_policy == "gated"


def test_every_cell_s_role_is_the_one_its_draw_writes() -> None:
    from tests.studies import mediation_incremental_properties as properties

    derived = {c for cells in properties.DERIVED_CELLS.values() for c in cells}
    declared = {(c.property, c.cell): c for c in properties.declared_cells()}
    assert {f for f, _ in declared} == set(incremental.PROPERTY_CELLS)
    for family, names in incremental.PROPERTY_CELLS.items():
        assert {c for f, c in declared if f == family} == set(names)
    for (family, cell), item in declared.items():
        assert item.role == properties.role_of(family, cell)
        if family == "mediation_robustness" and item.role == "positive":
            assert item.replicates == incremental.CONSISTENT_REPLICATES
        if f"{family}/{cell}" in derived:
            assert item.role == "control"


@functools.cache
def _replications() -> dict[str, list[dict]]:
    import warnings

    from tests.studies import mediation_incremental_properties as properties

    wanted = {
        ("calibration", "S0", "truth"),
        ("robustness", "S", "b3"),
        ("robustness", "S", "q1+b1"),
        ("robustness", "S", "q2"),
        ("g_tilt", "S", "g1"),
        ("type_i", "null_iie", "truth"),
        ("power", "S0", "truth"),
        ("reading", "S", "truth"),
    }
    out = {}
    for key in properties.payloads(cap=1):
        group = key[0][:3]
        if group in wanted:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                out["/".join(group)] = (key, properties._replication(key, properties._draw(key)))
    return out


def test_each_group_writes_exactly_its_declared_cells_with_their_roles() -> None:
    from tests.studies import mediation_incremental_properties as properties

    derived = {c for cells in properties.DERIVED_CELLS.values() for c in cells}
    replications = _replications()
    assert len(replications) == 8
    for key, rows in replications.values():
        written = {f"{row['property']}/{row['cell']}" for row in rows}
        assert written == set(properties._cells_of(key)) - derived
        for row in rows:
            assert row["role"] == properties.role_of(row["property"], row["cell"])


def test_the_second_arms_are_the_engine_s_on_the_same_fits() -> None:
    """M12's untilted arm and the plug-in re-target the fit's own initial fits, exactly."""
    import warnings

    from tests.studies import mediation_incremental_properties as properties

    model = law.LAWS["S"]
    frame = model.draw(incremental.N, 11)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result, estimator = law.fit(model, frame, "g1", seed=5)
        fits = law.initial(model, frame, "g1", seed=5)
        shipped = law.readings(fits.target())[0]
        for kwargs in ({"mutation": "no_g_tilt"}, {"targeted": False}):
            arm = properties._second_arm(result, estimator, **kwargs)
            expected = law.readings(fits.target(**kwargs))[0][5:]
            got = np.array([arm[label][0] for label in incremental.EFFECT_LABELS])
            np.testing.assert_allclose(got, expected, atol=1e-12)
            # The arm differs from the shipped fit: the witness that it re-targets.
            assert np.max(np.abs(got - shipped[5:])) > 1e-5
    effects = [result[name].psi for name in law.effect_names()]
    np.testing.assert_allclose(effects, shipped[5:], atol=1e-12)


def test_every_control_reads_on_the_side_of_its_limit() -> None:

    from tests.studies import mediation_incremental_properties as properties

    sides = {}
    for family in properties.SIGNED:
        for cell in incremental.PROPERTY_CELLS[family]:
            if properties.role_of(family, cell) == "control":
                sides[(family, cell)] = properties.control_side(cell, family)
    assert sides == {
        ("mediation_robustness", "S_q1+b1__te_x2"): -1,
        ("mediation_robustness", "S_g1+p1__te_x2"): 1,
        ("mediation_robustness", "S_h1+b2__de_x2"): 1,
        ("mediation_robustness", "S_q1+p1__de_x2"): -1,
        ("mediation_robustness", "S0_g1+p1__te_x2"): 1,
        ("mediation_robustness", "S0_h1+b2__de_x2"): 1,
        ("g_targeting_necessity", "S_te_x0.5__untilted"): 1,
        ("g_targeting_necessity", "S0_te_x0.5__untilted"): 1,
    }


def test_the_signed_rule_fails_a_control_beyond_the_margin_on_the_wrong_side() -> None:
    """The shipped verdict, not a copy: a control beyond the margin the wrong way is red."""
    import pandas as pd

    from tests.studies import mediation_incremental_properties as properties

    def run(cell: str, family: str, low: float, high: float) -> bool:
        summary = pd.DataFrame(
            {
                "property": [family],
                "cell": [cell],
                "role": ["control"],
                "bias": [(low + high) / 2],
                "bias_ci_lower": [low],
                "bias_ci_upper": [high],
                "bias_margin": [0.25],
                "bias_equivalent": [False],
                "bias_discriminated": [min(abs(low), abs(high)) > 0.25 and low * high > 0],
                "passed": [False],
                "property_passed": pd.Series([None], dtype=object),
            }
        )
        properties.signed_bias_verdicts(summary, families=properties.SIGNED, side=properties._side)
        return bool(summary["passed"].iloc[0])

    assert run("S_te_x0.5__untilted", "g_targeting_necessity", 0.5, 0.9)
    assert not run("S_te_x0.5__untilted", "g_targeting_necessity", -0.9, -0.5)
    assert run("S_q1+b1__te_x2", "mediation_robustness", -2.5, -2.0)
    assert not run("S_q1+b1__te_x2", "mediation_robustness", 2.0, 2.5)


def test_the_power_cells_clear_their_floor_at_the_exact_law() -> None:
    from tests.studies.evidence.property_verdicts import design_power, power_cell_pass_probability

    expected = {("S", "de[0.5]"): 0.996, ("S", "ie[2]"): 0.912}
    for name, effects in incremental.POWER.items():
        truths = incremental.truths(name)
        for effect in effects:
            short = incremental.EFFECT_SHORT[effect]
            sd = incremental.EFFICIENCY_BOUNDS[f"{name}_{short}"]
            power = design_power(truths[incremental.EFFECT_ENGINE[effect]], sd, incremental.N)
            if (name, effect) in expected:
                assert round(power, 3) == expected[(name, effect)]
            assert power_cell_pass_probability(power, incremental.POWER_REPLICATES) > 0.99


def test_the_null_laws_hold_their_tested_nulls() -> None:
    for name, effects in incremental.TYPE_I.items():
        truths = incremental.truths(name)
        for effect in effects:
            assert abs(truths[incremental.EFFECT_ENGINE[effect]]) < 1e-12


def test_the_seeds_are_fresh_and_the_streams_distinct() -> None:
    from tests.studies import mediation_incremental_slow_g as slow
    from tests.studies.evidence.registry import registered

    others = [r for r in registered() if r.slug not in {incremental.SLUG, slow.SLUG}]
    assert len(others) == len(registered()) - 2
    used = {r.seed for r in others} | {r.resampling_seed for r in others}
    mine = {incremental.SEED, incremental.RESAMPLING_SEED, slow.SEED, slow.RESAMPLING_SEED}
    assert len(mine) == 4 and not mine & used
    assert len(set(incremental.STREAMS.values())) == len(incremental.STREAMS)
    assert slow.STREAMS["primary"] not in incremental.STREAMS.values()


# ----------------------------------------------------------------------------- the slow-g study


def test_the_slow_g_rows_gate_only_the_one_third_rungs() -> None:
    from tests.studies import mediation_incremental_slow_g as slow
    from tests.studies import mediation_incremental_slow_g_properties as properties

    cells = properties.declared_cells()
    assert len(cells) == 5 * 6 == len(slow.PROPERTY_CELLS[slow.FAMILY])
    gated = {c.cell for c in cells if c.role == "positive"}
    assert len(gated) == 3 * 6
    assert all(
        cell.split("__")[1] in ("gt0.840_n500", "gt0.529_n2000", "gt0.333_n8000") for cell in gated
    )
    assert {c.replicates for c in cells} == {slow.REPLICATES} == {2_000}
    assert slow.STUDY.publication_policy == "reporting"
    assert set(slow.SLOW_G_LIMITS) == {
        (n, law.slow_g_cell(n, rate)) for n, rate in incremental.SLOW_G_RUNGS
    }


def test_the_slow_g_sentence_needs_every_gated_rung(monkeypatch: pytest.MonkeyPatch) -> None:
    import pandas as pd

    from tests.studies import mediation_incremental_slow_g as slow

    summary = pd.DataFrame(
        {
            "property": [slow.FAMILY] * 3,
            "role": ["positive", "positive", "diagnostic"],
            "passed": [True, True, True],
        }
    )
    # Not claimed (the pilots' predictive passes): no run states it.
    assert slow.slow_g_sentence(summary) is None
    monkeypatch.setattr(slow, "SLOW_G_CLAIMED", True)
    assert slow.slow_g_sentence(summary) == slow.SLOW_G_SENTENCE
    summary.loc[1, "passed"] = False
    assert slow.slow_g_sentence(summary) is None


@pytest.mark.parametrize("rung", incremental.SLOW_G_RUNGS, ids=lambda r: f"n{r[0]}-r{r[1]:.2f}")
def test_the_slow_g_limits_are_the_engine_s(rung: tuple[int, float]) -> None:
    import warnings

    from tests.studies import mediation_incremental_slow_g as slow

    n, rate = rung
    cell = law.slow_g_cell(n, rate)
    model = law.LAWS["S"]
    estimator = law.engine(model, cell, seed=0, population=True, bound=law.bound_at(n))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = estimator.fit(static.mediation_data(model, static.grid(model)))
    truths = incremental.truths("S")
    sds = incremental.efficient_sds("S", n)
    limits = [(result[e].psi - truths[e]) / sds[e] for e in law.effect_names()]
    np.testing.assert_allclose(limits, slow.SLOW_G_LIMITS[(n, cell)], atol=6e-4)


@pytest.mark.parametrize("module", ["mediation_incremental", "mediation_incremental_slow_g"])
def test_the_declared_run_reads_every_attribute_it_needs(module: str) -> None:
    """Design review ipsi-1, B1: the driver's arguments resolve on both study modules."""
    import importlib
    from pathlib import Path

    from tests.canonical import regenerate

    study = importlib.import_module(f"tests.studies.{module}")
    for name in ("PRIMARY_N", "PRIMARY_REPLICATES", "draw_and_fit", "CONFIGURATION", "STUDY"):
        assert hasattr(study, name), name
    here = Path(study.STUDY.artifacts)
    import sys

    argv = sys.argv
    try:
        sys.argv = ["regenerate"]
        # A pending comparator's run passes no Reference here (regenerate.declared).
        arguments = regenerate._arguments(study, here, None)
    finally:
        sys.argv = argv
    assert arguments.n == study.PRIMARY_N
    assert arguments.replicates == study.PRIMARY_REPLICATES


def test_the_slow_g_primary_is_a_reported_scenario() -> None:
    from tests.studies import mediation_incremental_slow_g as slow

    assert slow.STUDY.reported_scenarios == frozenset(slow.SCENARIOS)


def test_reading_predictions_are_the_slow_g_pilots_truth_cell_at_n_8000() -> None:
    table = pd.read_csv(incremental.ROOT / "tests/studies/mediation_incremental_pilot_gslow.csv")
    truth = table[(table["cell"] == "truth") & (table["n"] == incremental.CALIBRATION_READING_N)]
    assert len(truth) == 6
    for row in truth.itertuples():
        short = {engine: short for short, engine in incremental.ENGINE.items()}[row.label]
        key = f"S_{short}__{incremental.S_READING}"
        assert incremental.READING_PREDICTIONS[key] == (
            round(row.se_over_sd, 3),
            round(row.coverage, 3),
        )
    for short in incremental.SHORT[:5]:
        assert incremental.READING_PREDICTIONS[f"S_{short}__{incremental.S_READING}"] == (1.0, 0.95)


def test_the_route_chances_are_recomputed_from_the_stage_2_readings() -> None:
    from tests.studies import mediation_incremental_sizing as sizing

    assert abs(sizing.ROUTE_BOUNDARY - 0.952) < 5e-4
    table = pd.read_csv(
        incremental.ROOT / "tests/studies/mediation_incremental_pilot_calibration_extended.csv"
    )
    stage_2 = table[(table["law"] == "S") & (table["stage"] == 2)].set_index("label")
    family = 1.0
    assert set(incremental.ROUTE_CHANCES) == set(incremental.ROUTE_LABELS)
    for label, (red, taken) in incremental.ROUTE_CHANCES.items():
        stem, delta = label.removeprefix("S_").split("_x")
        row = stage_2.loc[incremental.ENGINE[f"{stem}_x{delta}"]]
        got_red, got_taken = sizing.route_chances(row["se_ratio"], row["c"], row["coverage"])
        assert got_red == pytest.approx(red, abs=5e-4)
        assert got_taken == pytest.approx(taken, abs=5e-4)
        family *= 1 - got_red * (1 - got_taken)
    assert family == pytest.approx(incremental.ROUTE_FAMILY, abs=5e-4)
    # The nonzero witness: a row whose SE ratio sits wholly below the boundary is rarely taken.
    assert sizing.route_chances(0.90, 0.6, 0.935)[1] < 0.01


def _route_summary(rows: list[tuple[str, float, float, float, bool]]) -> pd.DataFrame:
    from tests.studies.evidence.inference import clopper_pearson

    lost = {"S_ie_x0.5": 150}
    records = []
    for label, low, high, coverage, passed in rows:
        survivors = 8_000 - lost.get(label, 0)
        interval = clopper_pearson(round(coverage * survivors), survivors, confidence_level=0.99)
        records.append(
            {
                "property": "interval_calibration",
                "cell": f"{label}__{incremental.POSITIVE}",
                "se_ratio_ci_lower": low,
                "se_ratio_ci_upper": high,
                "coverage": coverage,
                "coverage_ci_lower": interval.low,
                "coverage_ci_upper": interval.high,
                "replicates": survivors,
                "failed_replicates": lost.get(label, 0),
                "passed": passed,
            }
        )
    return pd.DataFrame(records)


def test_the_calibration_route_takes_only_the_diagnosed_shortfall() -> None:
    from tests.studies import mediation_incremental_properties as properties

    summary = _route_summary(
        [
            ("S_ie_x2", 0.928, 0.972, 0.938, False),  # the diagnosed shortfall: taken
            ("S_ie_x2", 0.905, 0.950, 0.938, False),  # wholly below 0.952: a defect suspect
            ("S_de_x0.5", 0.935, 0.980, 0.925, False),  # coverage below the band: suspect
            ("S_de_x2", 0.928, 1.075, 0.950, False),  # fails at the upper end too: suspect
            ("S_te_x2", 0.928, 0.972, 0.940, False),  # not a route row: suspect
            ("S0_ie_x2", 0.928, 0.972, 0.940, False),  # not on S: suspect
            ("S_ie_x0.5", 0.928, 0.972, 0.932, False),  # 150 lost draws, none covered: suspect
            ("S_de_x2", 0.95, 1.0, 0.95, True),  # green: no route
        ]
    )
    properties.calibration_route(summary)
    assert list(summary["calibration_route"].iloc[:7]) == [
        incremental.ROUTE_TAKEN,
        *["defect_suspect"] * 6,
    ]
    assert pd.isna(summary["calibration_route"].iloc[7])


def test_the_route_is_declared_with_its_owner_and_mechanism() -> None:
    route = incremental.CALIBRATION_ROUTE
    for phrase in (
        "Eric's decision (2026-12-02",
        "ACCEPTED_BY_EXCEPTION",
        "ROUTE_OWNER",
        "replicates_sha256",
        "no calibrated interval",
        "decide nothing",
    ):
        assert phrase in route
    assert incremental.ROUTE_OWNER == "X5-ipsi-finite-se"
    assert incremental.CALIBRATION_READING_REPLICATES == 4_000


# ----------------------------------------------------------------- the committed truths

#: The shared truth-binding tolerances of ``test_mediation_static_design``.
TRUTH_RELATIVE_TOLERANCE = 1e-12
TRUTH_ABSOLUTE_FLOOR = 1e-15


def _replicate_truths(record: StudyRecord) -> pd.DataFrame:
    return pd.read_parquet(
        record.artifact("property-replicates.parquet"), columns=["property", "cell", "truth"]
    )


def _truth_findings(rows: pd.DataFrame) -> list[str]:
    """Every committed replicate truth that is not its law's quadrature value.

    The rows are grouped by ``(property, cell)``, and each cell must carry one truth on every
    row.  A cell is ``<law>_<short>__<suffix>`` or ``<law>_<cell>__<short>``, with ``<short>``
    a label of :data:`~tests.studies.mediation_incremental.SHORT`: the part after the law's
    name when it is a label, and the suffix otherwise.  The ``g`` tilt's paired displacement
    is written with truth 0.
    """
    findings = []
    for (prop, cell), selected in rows.groupby(["property", "cell"], sort=True):
        distinct = selected["truth"].unique()
        if len(distinct) != 1:
            findings.append(f"{prop}/{cell} carries {len(distinct)} truths across its rows")
            continue
        head, suffix = str(cell).split("__", 1)
        name = next(
            name
            for name in sorted(law.LAWS, key=len, reverse=True)
            if head == name or head.startswith(f"{name}_")
        )
        rest = head[len(name) + 1 :]
        short = rest if rest in incremental.ENGINE else suffix
        if short not in incremental.ENGINE:
            findings.append(f"{prop}/{cell} names no parameter of law {name}")
            continue
        expected = (
            0.0 if suffix == "displacement" else incremental.truths(name)[incremental.ENGINE[short]]
        )
        published = float(distinct[0])
        if not np.isclose(
            published, expected, rtol=TRUTH_RELATIVE_TOLERANCE, atol=TRUTH_ABSOLUTE_FLOOR
        ):
            findings.append(f"{prop}/{cell} publishes {published!r}, law {expected!r}")
    return findings


@pytest.mark.parametrize("module", ["mediation_incremental", "mediation_incremental_slow_g"])
def test_every_committed_property_truth_is_its_law_s_own(module: str) -> None:
    """Every replicate row's truth is the quadrature's, read back through the cell names.

    The shared truth-binding test reads ``dgp.truth()[estimand]``, which a mediation cell
    does not have (one robustness or rung fit writes a row for each effect), so this test binds
    the truths instead, row by row and at the shared tolerance.
    """
    record = importlib.import_module(f"tests.studies.{module}").STUDY
    assert _truth_findings(_replicate_truths(record)) == []


def test_a_perturbed_committed_truth_is_found() -> None:
    """The deliberate-mutation controls of the binding: one row's truth moved by 1e-9
    relative splits its cell, and the whole cell moved is found against the law."""
    rows = _replicate_truths(incremental.STUDY)
    cell = rows["cell"] == "S_ie_x2__correctly_specified"
    one = rows.copy()
    one.loc[one.index[cell][0], "truth"] *= 1.0 + 1e-9
    assert _truth_findings(one) == [
        "interval_calibration/S_ie_x2__correctly_specified carries 2 truths across its rows"
    ]
    whole = rows.copy()
    whole.loc[cell, "truth"] *= 1.0 + 1e-9
    moved = float(whole.loc[cell, "truth"].iloc[0])
    expected = incremental.truths("S")["ie_ipsi[odds x2]"]
    assert _truth_findings(whole) == [
        f"interval_calibration/S_ie_x2__correctly_specified publishes {moved!r}, law {expected!r}"
    ]
