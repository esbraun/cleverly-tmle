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

The incremental blocks of Hejazi et al. (2023) get the same treatment (plan X5 2.5): their
robustness table, with every failing cell's per-block value pinned (``g`` alone fails: Lemma
3.7 needs ``g`` in every configuration); second order of the one-step remainder and of the
``g``-only TMLE bias, against the first-order bias without the ``g`` tilt (M12); and the
mutation controls M13 (the supplement's typeset ``g`` covariates miss the ``g``-score of
:math:`\theta_{1,0}`), M14 (the :math:`\bar u` tilt without an intercept) and M18 (the
:math:`\bar u` tilt on the initial :math:`\hat u`), each witnessed off the truth.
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
    """Successive differences of a sequence at halving ``t`` shrink: a Cauchy sequence.

    The absolute slack is the rounding floor of a ratio over ``t**2``: a remainder that is zero
    in exact arithmetic is about 1e-16 times the law's scale, which ``t = 1e-3`` lifts to about
    1e-10 (a block whose remainder vanishes read 3e-12, -1.4e-11 and 0 on Python 3.11).
    """
    first, second = values[0] - values[1], values[1] - values[2]
    return abs(second) <= 0.6 * abs(first) + 1e-9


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


# --------------------------------------------------------------------------- IPSI

#: The incremental blocks: theta_{1,0}, then theta_{1,delta} and theta_{2,delta} per delta.
IPSI_BLOCKS = law_module.ipsi_blocks()
IPSI_CONSISTENT = {*"qhrbp", "q+h", "q+r", "h+r", "h+p", "r+p", "b+p"}
IPSI_FAILING = {"g", "g+h", "g+r", "g+q", "g+b", "g+p", "q+b", "q+p", "h+b", "r+b"}

#: Each failing IPSI cell's signed value per block of ``IPSI_BLOCKS``: the one-step limit and
#: the TMLE limit, minus the truth.  Hejazi et al. (2023, Lemma 3.7) need ``g`` in every
#: configuration, so ``g`` alone fails, unlike the static table.
IPSI_PINNED = {
    "g": (
        (0.0, -2.2509490641e-04, -1.4142655530e-04, 8.8166693643e-04, 7.0424590814e-04),
        (0.0, -1.1870983444e-04, -1.1067735744e-04, 1.6285838608e-04, 1.2047805372e-04),
    ),
    "g+h": (
        (0.0, -2.2509490641e-04, -1.4142655530e-04, 8.8166693643e-04, 7.0424590814e-04),
        (0.0, -1.1870983444e-04, -1.1067735744e-04, 1.6285838608e-04, 1.2047805372e-04),
    ),
    "g+r": (
        (0.0, -2.2509490641e-04, -1.4142655530e-04, 8.8166693643e-04, 7.0424590814e-04),
        (0.0, -1.1870983444e-04, -1.1067735744e-04, 1.6285838608e-04, 1.2047805372e-04),
    ),
    "g+q": (
        (0.0, -4.0645137265e-05, 3.0260237418e-05, 5.6646896917e-04, 3.3938390440e-04),
        (0.0, -9.8304424257e-05, 2.8060103897e-04, 1.0261558900e-04, 9.3085137534e-04),
    ),
    "g+b": (
        (0.0, -4.1999158749e-04, 8.0447914893e-04, 1.0329006121e-03, 2.6584000522e-03),
        (0.0, -2.9547306408e-04, 9.6202594319e-04, 1.9912684101e-04, 2.0137896807e-03),
    ),
    "g+p": (
        (0.0, 5.9416231364e-04, -3.7087337445e-03, -3.7222668709e-04, -3.1193921273e-03),
        (0.0, 5.4694314541e-04, -5.0620913615e-04, -4.7782338330e-04, -4.6150811024e-04),
    ),
    "q+b": (
        (
            -1.8638161121e-03,
            -1.4671090038e-03,
            -1.0988805417e-03,
            -2.3551657224e-03,
            -2.2293300690e-03,
        ),
        (
            -1.2419623560e-03,
            -1.1701737860e-03,
            -9.5210161916e-04,
            -1.3296922372e-03,
            -1.1359690961e-03,
        ),
    ),
    "q+p": (
        (
            -2.3670748535e-03,
            -2.0942839108e-03,
            -3.6664502724e-03,
            -2.8098814309e-03,
            -4.6229786229e-03,
        ),
        (
            -2.4629715413e-03,
            -2.2223050149e-03,
            -3.3230576562e-03,
            -2.9529008866e-03,
            -4.4174482165e-03,
        ),
    ),
    "h+b": (
        (0.0, 0.0, -4.7860308691e-03, 0.0, 1.2366583200e-03),
        (0.0, 0.0, 4.2272344135e-04, 0.0, 3.1002392769e-04),
    ),
    "r+b": (
        (
            -5.2136335187e-03,
            -4.8467087160e-03,
            -4.5035804878e-03,
            -5.9166973004e-03,
            -4.6777081900e-03,
        ),
        (
            -2.2008263807e-03,
            -2.9244044700e-03,
            -1.9356595886e-03,
            -1.9541912633e-03,
            -1.4923736056e-03,
        ),
    ),
}


def _ipsi_nuisance(cell: str) -> dict[str, np.ndarray]:
    return law_module.mix(TRUTH, WRONG, cell.replace("+", ""))


def _ipsi_limits(cell: str, **kwargs: object) -> tuple[np.ndarray, np.ndarray]:
    nuisance = _ipsi_nuisance(cell)
    one_step = law_module.ipsi_one_step_limit(LAW, nuisance, wrong_pseudo="p" in cell)
    tmle = law_module.ipsi_tmle_limit(LAW, nuisance, wrong_pseudo="p" in cell, **kwargs)  # type: ignore[arg-type]
    return one_step, tmle


def _ipsi_centred_mean(fit: law_module.IPSIFit) -> np.ndarray:
    """``P D(eta~)`` per block, centred at the substitution estimate: zero when targeted."""
    return np.array(
        [
            (LAW.probs * law_module.ipsi_eif(LAW, fit.nuisance, fit.pseudo, block, psi)).sum()
            for block, psi in zip(IPSI_BLOCKS, fit.estimates, strict=True)
        ]
    )


def test_the_ipsi_table_classifies_every_cell() -> None:
    assert set(CELLS) == IPSI_CONSISTENT | IPSI_FAILING
    assert not IPSI_CONSISTENT & IPSI_FAILING


class TestIPSIRobustnessTable:
    @pytest.mark.parametrize("cell", ["none", *sorted(IPSI_CONSISTENT)])
    def test_a_consistent_cell_reads_zero(self, cell: str) -> None:
        one_step, tmle = _ipsi_limits(cell.replace("none", ""))
        assert np.max(np.abs(one_step)) < 1e-12
        assert np.max(np.abs(tmle)) < 1e-12

    @pytest.mark.parametrize("cell", sorted(IPSI_FAILING))
    def test_a_failing_cell_reads_its_pinned_value(self, cell: str) -> None:
        one_step, tmle = _ipsi_limits(cell)
        one_step_pin, tmle_pin = IPSI_PINNED[cell]
        np.testing.assert_allclose(one_step, one_step_pin, rtol=1e-7, atol=1e-14)
        np.testing.assert_allclose(tmle, tmle_pin, rtol=1e-7, atol=1e-14)
        assert np.max(np.abs(one_step)) > 1e-4
        assert np.max(np.abs(tmle)) > 1e-4

    @pytest.mark.parametrize("cell", ["g", "g+b", "q+b", "b+p", "q+p"])
    def test_every_score_is_solved_and_the_substitution_is_the_eif_mean(self, cell: str) -> None:
        fit = law_module.ipsi_tmle(LAW, _ipsi_nuisance(cell), wrong_pseudo="p" in cell)
        assert max(np.max(np.abs(score)) for score in fit.scores.values()) < 1e-13
        assert np.max(np.abs(_ipsi_centred_mean(fit))) < 1e-13


class TestIPSISecondOrder:
    STEPS = (4e-3, 2e-3, 1e-3)

    def test_the_one_step_remainder_over_t_squared_converges(self) -> None:
        ratios = np.array(
            [law_module.ipsi_one_step_limit(LAW, _path(t)) / t**2 for t in self.STEPS]
        )
        for block in range(len(IPSI_BLOCKS)):
            assert _converges(list(ratios[:, block]))
        assert np.max(np.abs(ratios[-1] * self.STEPS[-1])) < 1e-4

    def test_the_g_only_tmle_bias_is_second_order_and_the_untilted_bias_first(self) -> None:
        # The g tilt removes the g error along the directions D reads: bias / t^2 converges.
        # Without it (M12) the bias is first order: bias / t converges to a nonzero limit.
        tilted = np.array(
            [law_module.ipsi_tmle_limit(LAW, _path(t, "g")) / t**2 for t in self.STEPS]
        )
        untilted = np.array(
            [
                law_module.ipsi_tmle_limit(LAW, _path(t, "g"), mutation="no_g_tilt") / t
                for t in self.STEPS
            ]
        )
        steps = np.array(self.STEPS)
        for block in range(len(IPSI_BLOCKS)):
            # A block whose bias is rounding (|bias| < 1e-13 at every t) is second order already;
            # its bias / t^2 is rounding / t^2, whose differences need not shrink.
            at_rounding = np.max(np.abs(tilted[:, block] * steps**2)) < 1e-13
            assert at_rounding or _converges(list(tilted[:, block]))
            assert _converges(list(untilted[:, block]))
        assert np.max(np.abs(tilted[-1] * self.STEPS[-1])) < 1e-5
        assert np.min(np.abs(untilted[-1])) > 1e-4


class TestIPSIMutations:
    def test_m12_without_the_g_tilt_the_g_score_is_unsolved(self) -> None:
        nuisance = _ipsi_nuisance("g")
        shipped = law_module.ipsi_tmle(LAW, nuisance)
        mutated = law_module.ipsi_tmle(LAW, nuisance, mutation="no_g_tilt")
        assert np.max(np.abs(shipped.scores["g"])) < 1e-13
        assert np.min(np.abs(mutated.scores["g"])) > 1e-4

    def test_m13_the_typeset_s4_covariates_leave_the_theta_1_0_g_score_unsolved(self) -> None:
        # The supplement's M_D and M_I span {delta q1 / D^2, delta q2 / D^2} only, and the
        # g-score of theta_{1,0}, E[q1 (A - g)], lies outside that span.  Off the truth only:
        # at the true g every g-score is zero whatever the columns.
        nuisance = _ipsi_nuisance("g")
        shipped = law_module.ipsi_tmle(LAW, nuisance)
        mutated = law_module.ipsi_tmle(LAW, nuisance, mutation="s4_g")
        assert abs(shipped.scores["g"][0]) < 1e-15
        assert abs(mutated.scores["g"][0]) > 1e-5
        assert np.max(np.abs(mutated.scores["g"][1:])) < 1e-13
        assert abs(law_module.ipsi_tmle_limit(LAW, nuisance, mutation="s4_g")[0]) > 1e-5

    @pytest.mark.parametrize("cell", ["p", "b"])
    def test_m14_without_an_intercept_the_theta_1_0_u_score_is_unsolved(self, cell: str) -> None:
        nuisance = _ipsi_nuisance(cell)
        shipped = law_module.ipsi_tmle(LAW, nuisance, wrong_pseudo="p" in cell)
        mutated = law_module.ipsi_tmle(
            LAW, nuisance, wrong_pseudo="p" in cell, mutation="no_u_intercept"
        )
        assert abs(shipped.scores["u"][0]) < 1e-15
        assert abs(mutated.scores["u"][0]) > 1e-4
        assert abs(_ipsi_centred_mean(mutated)[0]) > 1e-4

    def test_m18_an_initial_u_in_the_u_tilt_leaves_the_theta_1_delta_score_unsolved(self) -> None:
        # At the true b the b tilt does not move, so u~ = u^ and the mutation is invisible;
        # a perturbed b moves u~ off u^.
        nuisance = _ipsi_nuisance("b")
        shipped = law_module.ipsi_tmle(LAW, nuisance)
        mutated = law_module.ipsi_tmle(LAW, nuisance, mutation="u_initial")
        assert np.max(np.abs(shipped.scores["u"])) < 1e-15
        assert np.max(np.abs(_ipsi_centred_mean(shipped))) < 1e-15
        # The u columns are the intercept and J_delta per delta: theta_{1,delta}'s scores.
        assert np.min(np.abs(mutated.scores["u"][1:])) > 1e-4
        assert np.max(np.abs(_ipsi_centred_mean(mutated))) > 1e-4
        unchanged = law_module.ipsi_tmle(LAW, TRUTH, mutation="u_initial")
        assert np.max(np.abs(unchanged.scores["u"])) < 1e-15
