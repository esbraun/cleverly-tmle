r"""The static mediation remainder, its robustness table, and where the typeset theorem errs.

On :mod:`tests.discrete_law_mediation` the one-step limit :math:`P D(\eta_1) - \theta` is a
finite sum, so the second-order remainder of Díaz et al. (2021) is checked by enumeration
rather than argued.  Five claims:

* The corrected closed form (plan 2.4) equals the enumerated remainder at every misspecified
  configuration; the supplement's typeset Theorem 4 (third term weighted :math:`g'/g_1^*`,
  last term missing) does not, wherever ``q`` is wrong.
* The full robustness table: every single and pairwise misspecification of ``g``, ``q``,
  ``h``, ``r``, ``b`` and the pseudo-regressions ``p``, for the one-step and for the TMLE
  limit, with each cell's signed per-block value pinned.  A consistent cell reads below
  ``1e-12``; a failing cell reads above ``1e-4``.  These pins are the evidence for the static
  ``q+p`` pair, which no study cell can detect after targeting at ``n = 2000``.
* Second order: along :math:`\eta_t = \eta + t(\eta_1 - \eta)` the remainder over
  :math:`t^2` converges as :math:`t \to 0`, for the one-step and the TMLE limit.
* The mutation controls M1-M3: dropping term (13), the ``q / r`` factor, or the ``h``
  factors makes the remainder first order along a path that moves the nuisance the dropped
  term protects.
* M19: with the supplement's Lemma-1 ``u``, ``q`` alone wrong biases the TMLE limit; with
  the plan's counterfactual regression it does not.
* M20: the TMLE limit of a failing cell depends on the submodel's path.  The pooled
  multi-column ``q`` and ``b`` tilts, with the clever covariates as columns and no weight,
  move the ``g+b`` limit off its weighted pin.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from tests import discrete_law_mediation as law_module

LAW = law_module.draw()
TRUTH = {key: LAW.nuisances()[key] for key in "gqhrb"}
WRONG = law_module.perturbed(LAW)
NAMES = "gqhrbp"
CELLS = ["+".join(c) for c in [(k,) for k in NAMES] + list(itertools.combinations(NAMES, 2))]
CONSISTENT = {
    *"gqhrbp",
    "g+h",
    "g+r",
    "q+h",
    "q+r",
    "h+r",
    "h+p",
    "r+p",
    "b+p",
}
FAILING = {"g+q", "g+b", "g+p", "q+b", "q+p", "h+b", "r+b"}

#: Each failing cell's signed value per block (theta(1,1), theta(1,0), theta(0,0)): the one-step
#: limit and the TMLE limit under the weighted per-block submodel, minus the truth.
PINNED = {
    "g+q": (
        (-2.5496345103e-03, -2.7305993928e-03, 1.1540091980e-03),
        (-2.6556577403e-03, -2.4244411256e-03, 7.2813230857e-04),
    ),
    "g+b": (
        (-1.0786090254e-03, 2.3037107275e-03, 3.6484154950e-03),
        (-8.4361650708e-04, 1.5959404713e-03, 1.1493060247e-03),
    ),
    "g+p": (
        (6.7202845879e-03, -8.0429431459e-03, 6.8918951276e-03),
        (4.2229029525e-03, -4.9846979093e-03, 5.6891003604e-03),
    ),
    "q+b": (
        (-4.0596469056e-03, -3.8543120735e-03, -7.7214784333e-04),
        (-4.1072228817e-03, -4.2659218922e-03, -7.3174645144e-04),
    ),
    "q+p": (
        (-4.6742902281e-03, -7.1475738354e-03, -2.7096295050e-03),
        (-4.9181278347e-03, -6.8249679048e-03, -2.7852024894e-03),
    ),
    "h+b": (
        (0.0, 1.2098272263e-02, 0.0),
        (0.0, 9.6044578667e-03, 0.0),
    ),
    "r+b": (
        (-9.1949415479e-03, -5.0862085372e-03, -5.1539469109e-03),
        (-7.8491682894e-03, -4.7003433907e-03, -5.7610154039e-03),
    ),
}


def _nuisance(cell: str) -> dict[str, np.ndarray]:
    return law_module.mix(TRUTH, WRONG, cell.replace("+", ""))


def _one_step(cell: str, **kwargs: object) -> np.ndarray:
    nuisance = _nuisance(cell)
    return np.array(
        [
            law_module.one_step_limit(LAW, nuisance, block, wrong_pseudo="p" in cell, **kwargs)  # type: ignore[arg-type]
            for block in law_module.BLOCKS
        ]
    )


def _path(t: float, names: str = "gqhrb") -> dict[str, np.ndarray]:
    return {
        key: TRUTH[key] + t * (WRONG[key] - TRUTH[key]) if key in names else TRUTH[key]
        for key in "gqhrb"
    }


def test_the_table_classifies_every_cell() -> None:
    assert set(CELLS) == CONSISTENT | FAILING
    assert not CONSISTENT & FAILING


class TestClosedForm:
    @pytest.mark.parametrize("cell", ["none", *CELLS, "g+q+h+r+b", "g+q+h+r+b+p"])
    def test_the_corrected_form_is_the_enumerated_remainder(self, cell: str) -> None:
        nuisance = law_module.mix(TRUTH, WRONG, cell.replace("+", "").replace("none", ""))
        for block in law_module.BLOCKS:
            pseudo_wrong = "p" in cell
            enumerated = law_module.one_step_limit(LAW, nuisance, block, wrong_pseudo=pseudo_wrong)
            closed = law_module.remainder(LAW, nuisance, block, wrong_pseudo=pseudo_wrong)
            assert closed == pytest.approx(enumerated, abs=1e-15)

    def test_the_typeset_theorem_misses_the_enumeration(self) -> None:
        # q and g wrong: the typeset weight g'/g1* on the third term, and the missing g x q
        # product term.  theta(1, 0) is the block where a' != a*, so both differences show.
        nuisance = _nuisance("g+q")
        block = (1, 0)
        enumerated = law_module.one_step_limit(LAW, nuisance, block)
        typeset = law_module.remainder(LAW, nuisance, block, typeset=True)
        assert enumerated == pytest.approx(-2.7305993928e-03, rel=1e-8)
        assert typeset == pytest.approx(8.497627085e-04, rel=1e-8)
        assert abs(typeset - enumerated) > 1e-3


class TestRobustnessTable:
    @pytest.mark.parametrize("cell", sorted(CONSISTENT))
    def test_a_consistent_cell_reads_zero(self, cell: str) -> None:
        assert np.max(np.abs(_one_step(cell))) < 1e-12
        tmle = law_module.tmle_limit(LAW, _nuisance(cell), wrong_pseudo="p" in cell)
        assert np.max(np.abs(tmle)) < 1e-12

    @pytest.mark.parametrize("cell", sorted(FAILING))
    def test_a_failing_cell_reads_its_pinned_value(self, cell: str) -> None:
        one_step, tmle_pin = PINNED[cell]
        tmle = law_module.tmle_limit(LAW, _nuisance(cell), wrong_pseudo="p" in cell)
        np.testing.assert_allclose(_one_step(cell), one_step, rtol=1e-7, atol=1e-15)
        np.testing.assert_allclose(tmle, tmle_pin, rtol=1e-7, atol=1e-15)
        assert np.max(np.abs(_one_step(cell))) > 1e-4
        assert np.max(np.abs(tmle)) > 1e-4


def _converges(values: list[float]) -> bool:
    """Successive differences of a sequence at halving ``t`` shrink: a Cauchy sequence."""
    first, second = values[0] - values[1], values[1] - values[2]
    return abs(second) <= 0.6 * abs(first) + 1e-12


class TestSecondOrder:
    STEPS = (4e-3, 2e-3, 1e-3)

    @pytest.mark.parametrize("block", range(3))
    def test_the_one_step_remainder_over_t_squared_converges(self, block: int) -> None:
        ratios = [
            law_module.one_step_limit(LAW, _path(t), law_module.BLOCKS[block]) / t**2
            for t in self.STEPS
        ]
        assert _converges(ratios)
        assert abs(ratios[-1] * self.STEPS[-1]) < 1e-4

    def test_the_tmle_limit_over_t_squared_converges(self) -> None:
        ratios = np.array([law_module.tmle_limit(LAW, _path(t)) / t**2 for t in self.STEPS])
        for block in range(3):
            assert _converges(list(ratios[:, block]))
        assert np.max(np.abs(ratios[-1] * self.STEPS[-1])) < 1e-4

    @pytest.mark.parametrize(
        ("mutation", "names"), [("drop_z_term", "q"), ("drop_qr", "rb"), ("drop_h", "hb")]
    )
    def test_m1_to_m3_a_dropped_term_makes_the_remainder_first_order(
        self, mutation: str, names: str
    ) -> None:
        # Each dropped term vanishes at the truth, so the witness moves the nuisances it
        # protects: the mutated slope R(t) / t stays away from zero, the shipped one goes to it.
        t = 1e-3
        nuisance = _path(t, names)
        mutated = [
            law_module.one_step_limit(LAW, nuisance, block, mutation=mutation) / t
            for block in law_module.BLOCKS
        ]
        shipped = [
            law_module.one_step_limit(LAW, nuisance, block) / t for block in law_module.BLOCKS
        ]
        assert max(map(abs, mutated)) > 1e-3
        assert max(map(abs, shipped)) < 1e-4


class TestLemmaOneU:
    def test_m19_q_alone_is_consistent_with_the_plan_u_only(self) -> None:
        nuisance = _nuisance("q")
        plan = law_module.tmle_limit(LAW, nuisance)
        lemma = law_module.tmle_limit(LAW, nuisance, u_style="lemma1")
        assert np.max(np.abs(plan)) < 1e-12
        assert np.max(np.abs(lemma)) > 1e-3


class TestPooledSubmodel:
    #: The g+b TMLE limit per block under the pooled multi-column submodel.
    POOLED_GB = (1.8622606093e-03, 9.9812198233e-04, -2.4011498395e-04)

    def test_m20_the_pooled_submodel_moves_the_g_b_limit(self) -> None:
        nuisance = _nuisance("g+b")
        weighted = law_module.tmle_limit(LAW, nuisance)
        pooled = law_module.tmle_limit(LAW, nuisance, submodel="pooled")
        np.testing.assert_allclose(weighted, PINNED["g+b"][1], rtol=1e-7, atol=1e-15)
        np.testing.assert_allclose(pooled, self.POOLED_GB, rtol=1e-7, atol=1e-15)
        assert np.max(np.abs(pooled - weighted)) > 1e-3

    @pytest.mark.parametrize("cell", sorted(CONSISTENT))
    def test_a_consistent_cell_reads_zero_under_either_submodel(self, cell: str) -> None:
        tmle = law_module.tmle_limit(
            LAW, _nuisance(cell), wrong_pseudo="p" in cell, submodel="pooled"
        )
        assert np.max(np.abs(tmle)) < 1e-12
