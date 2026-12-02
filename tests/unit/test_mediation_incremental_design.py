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
    estimates, curves = btilt._with_effects(psi, influence)
    np.testing.assert_allclose(estimates[5:], law.effects(psi), atol=1e-15)
    np.testing.assert_allclose(curves[:, 5], influence[:, 2] - influence[:, 0])
    assert len(btilt.labels()) == estimates.shape[0] == 11


def _raw(tmp_path, miss: int, draws: int = 200) -> list:
    """Synthetic check lines: both arms exact, except the TMLE missing row ``miss`` on half
    the draws."""
    import json

    reference = law.truth(law.LAWS[btilt.LAW])
    truths = np.concatenate([reference, law.effects(reference)])
    lines = []
    for r in range(draws):
        noise = 1e-4 * ((r * 7) % 5) * np.arange(1, len(truths) + 1)
        tmle = truths + noise
        if r % 2:
            tmle[miss] += 1.0
        se = [0.01] * len(truths)
        lines.append(
            json.dumps(
                {
                    "replicate": r,
                    "tmle": {"estimate": tmle.tolist(), "se": se},
                    "onestep": {"estimate": (truths - noise).tolist(), "se": se},
                }
            )
        )
    (tmp_path / "x.jsonl").write_text("\n".join(lines) + "\n")
    return [tmp_path]


def test_check_rule_fires_on_an_effect_and_not_on_a_block(tmp_path) -> None:
    effect = tmp_path / "effect"
    effect.mkdir()
    table = btilt.summarize(_raw(effect, miss=7), draws=200, write=False)
    assert btilt.decision(table) == "weighted"
    assert table.loc[7, "z"] < -btilt.RULE_Z and table["fires"].sum() == 1
    block = tmp_path / "block"
    block.mkdir()
    table = btilt.summarize(_raw(block, miss=2), draws=200, write=False)
    assert table.loc[2, "z"] < -btilt.RULE_Z
    assert btilt.decision(table) == "unweighted"
