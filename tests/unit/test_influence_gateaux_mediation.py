r"""Is the mediation EIF the derivative of the functional?

:mod:`tests.discrete_law_mediation` states :math:`\theta(a', a^*)` longhand from the
identification formula of Díaz et al. (2021, section 2) and differentiates it by a complex
step along the contamination path at each of the law's support points.  That derivative is the
efficient influence function of the nonparametric model, computed with no clever covariate and
nothing the library supplies.  The EIF of (12)-(14) of the paper, evaluated at the law's own
nuisances, has to equal it at every point, for every block, on the law with ``Z``, without
``Z``, with three arms, and with ``p(m | a, w) = p(m | w)``.

The negative controls: dropping term (13) (mutation M1) breaks the identity; the incremental
block :math:`\theta_{1,0}` is not ``E[Y]`` once ``Z`` is present (M16); and the interventional
functional is not the mediation formula with ``Z`` marginalised (M17).

The incremental blocks of Hejazi et al. (2023) are checked the same way: the EIF of plan X5 2.2
equals the complex-step derivative of :func:`~tests.discrete_law_mediation.theta_ipsi` at
every support point, for :math:`\theta_{1,0}` and for :math:`\theta_{1,\delta}` and
:math:`\theta_{2,\delta}` at each declared ``delta``.  Without ``Z``, :math:`\theta_{1,\delta}`
is the library's ``ey_ipsi``.
"""

from __future__ import annotations

import numpy as np
import pytest

from cleverly.estimators import TMLE
from cleverly.interventions import Incremental
from tests import discrete_law_mediation as law_module
from tests.unit._mediation_support import CellMean

LAWS = {
    "with_z": law_module.draw(),
    "no_z": law_module.no_z(),
    "three_arm": law_module.three_arm(),
    "iie_null": law_module.iie_null(),
}

#: Every ordered pair of arms of each law, the three report blocks among them.
CASES = [
    (name, (treated, control))
    for name, law in LAWS.items()
    for treated in range(law.arms)
    for control in range(law.arms)
]


def _truth_nuisance(law: law_module.MediationLaw) -> dict[str, np.ndarray]:
    tables = law.nuisances()
    return {key: tables[key] for key in "gqhrb"}


def _eif(law: law_module.MediationLaw, block: tuple[int, int], **kwargs: object) -> np.ndarray:
    nuisance = _truth_nuisance(law)
    du, v = law_module.pseudo(law, nuisance, block)
    center = float(law_module.theta(law.probs, *block))
    return law_module.eif(law, nuisance, block, du, v, center, **kwargs)  # type: ignore[arg-type]


class TestTheSampleRealisesTheLaw:
    @pytest.mark.parametrize("name", list(LAWS))
    def test_every_conditional_mean_of_the_frame_is_the_table(self, name: str) -> None:
        law = LAWS[name]
        frame = law.frame()
        assert len(frame) == law_module.N
        tables = law.nuisances()
        m = (3 * frame["M1"] + frame["M2"]).astype(int).to_numpy()
        z = frame["Z"].astype(int).to_numpy() if law.has_z else np.zeros(len(frame), int)
        w, a = frame["W"].astype(int).to_numpy(), frame["A"].astype(int).to_numpy()
        cells = frame.groupby([w, a, z, m])["Y"].mean()
        for (wi, ai, zi, mi), value in cells.items():
            assert value == pytest.approx(tables["b"][wi, ai, zi, mi], abs=1e-15)

    def test_the_law_is_asymmetric_where_the_controls_need_it(self) -> None:
        # Z moves M and Y, and A moves Z: the controls below compare quantities that agree
        # only when one of these is absent.
        tables = LAWS["with_z"].nuisances()
        assert np.max(np.abs(tables["q"][:, 1, 1] - tables["q"][:, 0, 1])) >= 0.25
        assert np.max(np.abs(tables["pm"][:, :, 1] - tables["pm"][:, :, 0])) >= 0.1
        assert np.max(np.abs(tables["b"][:, :, 1] - tables["b"][:, :, 0])) >= 0.25

    def test_the_iie_null_law_has_no_indirect_effect(self) -> None:
        law = LAWS["iie_null"]
        tables = law.nuisances()
        assert np.max(np.abs(tables["pma"][:, 1] - tables["pma"][:, 0])) < 1e-15
        iie = law_module.theta(law.probs, 1, 1) - law_module.theta(law.probs, 1, 0)
        assert abs(iie) < 1e-15


class TestTheEIFIsTheGateauxDerivative:
    @pytest.mark.parametrize(("name", "block"), CASES)
    def test_at_every_support_point(self, name: str, block: tuple[int, int]) -> None:
        law = LAWS[name]
        np.testing.assert_allclose(_eif(law, block), law_module.gateaux(law, *block), atol=1e-12)

    @pytest.mark.parametrize(("name", "block"), CASES)
    def test_along_three_random_paths(self, name: str, block: tuple[int, int]) -> None:
        law = LAWS[name]
        curve = _eif(law, block)
        rng = np.random.default_rng(20261129)
        for _ in range(3):
            score = rng.normal(size=law.probs.shape)
            score -= (law.probs * score).sum()
            expected = law_module.path_derivative(law, *block, score)
            assert (law.probs * curve * score).sum() == pytest.approx(expected, abs=1e-12)

    @pytest.mark.parametrize(("name", "block"), CASES)
    def test_the_binary_form_is_the_general_form(self, name: str, block: tuple[int, int]) -> None:
        law = LAWS[name]
        np.testing.assert_allclose(_eif(law, block), _eif(law, block, form="general"), atol=1e-14)

    @pytest.mark.parametrize(("name", "block"), CASES)
    def test_the_eif_has_mean_zero(self, name: str, block: tuple[int, int]) -> None:
        law = LAWS[name]
        assert abs((law.probs * _eif(law, block)).sum()) < 1e-15

    @pytest.mark.parametrize("block", law_module.BLOCKS)
    def test_m1_dropping_term_13_breaks_the_identity(self, block: tuple[int, int]) -> None:
        law = LAWS["with_z"]
        gap = _eif(law, block, mutation="drop_z_term") - law_module.gateaux(law, *block)
        assert np.max(np.abs(gap)) > 1e-2


class TestIdentities:
    @pytest.mark.parametrize("arm", [0, 1])
    def test_without_z_theta_a_a_is_the_counterfactual_mean(self, arm: int) -> None:
        # On the law without Z, theta(a, a) = E[E(Y | A = a, W)], the library's ey_a.  The
        # library's TMLE on the realised sample with saturated learners returns it exactly.
        law = LAWS["no_z"]
        fit = (
            TMLE(
                outcome_learner=CellMean(),
                treatment_learner=CellMean(),
                cross_fit=False,
                estimands="all",
                simultaneous=False,
                random_state=0,
            )
            .fit(law.frame(), outcome="Y", treatment="A", covariates=["W"])
            .single()
        )
        expected = float(law_module.theta(law.probs, arm, arm))
        assert fit.estimates[f"ey{arm}"].psi == pytest.approx(expected, abs=1e-12)

    def test_m16_theta_1_0_is_the_mean_outcome_only_without_z(self) -> None:
        with_z, without = LAWS["with_z"], LAWS["no_z"]
        gap = law_module.theta_ipsi(with_z.probs, 1.0, 1) - law_module.mean_outcome(with_z.probs)
        assert abs(gap) > 1e-3
        same = law_module.theta_ipsi(without.probs, 1.0, 1) - law_module.mean_outcome(without.probs)
        assert abs(same) < 1e-15

    def test_m17_the_interventional_functional_is_not_the_marginalised_formula(self) -> None:
        # Reading a natural effect with Z declared as the interventional functional, or the
        # interventional one as the formula a Z-free fit computes, gives a different number;
        # the design refuses the first (tests/unit/test_mediation_refusals.py).
        law = LAWS["with_z"]
        gap = law_module.theta(law.probs, 1, 0) - law_module.no_z_formula(law.probs, 1, 0)
        assert abs(gap) > 1e-3
        without = LAWS["no_z"]
        same = law_module.theta(without.probs, 1, 0) - law_module.no_z_formula(without.probs, 1, 0)
        assert abs(same) < 1e-15


#: The incremental blocks on every two-arm law.
IPSI_CASES = [
    (name, block) for name in ("with_z", "no_z", "iie_null") for block in law_module.ipsi_blocks()
]


class TestTheIPSIEIFIsTheGateauxDerivative:
    """Hejazi et al. (2023, Theorem 3.1 with Lemma 3.4), in the letters of plan X5 2.2."""

    @staticmethod
    def _eif(law: law_module.MediationLaw, block: tuple[float, int]) -> np.ndarray:
        nuisance = _truth_nuisance(law)
        pseudo = law_module.ipsi_pseudo(law, nuisance)
        center = float(law_module.theta_ipsi(law.probs, *block))
        return law_module.ipsi_eif(law, nuisance, pseudo, block, center)

    @pytest.mark.parametrize(("name", "block"), IPSI_CASES)
    def test_at_every_support_point(self, name: str, block: tuple[float, int]) -> None:
        law = LAWS[name]
        np.testing.assert_allclose(
            self._eif(law, block), law_module.ipsi_gateaux(law, block), atol=1e-12
        )

    @pytest.mark.parametrize(("name", "block"), IPSI_CASES)
    def test_the_eif_has_mean_zero(self, name: str, block: tuple[float, int]) -> None:
        law = LAWS[name]
        assert abs((law.probs * self._eif(law, block)).sum()) < 1e-15

    def test_without_z_theta_1_delta_is_the_incremental_mean(self) -> None:
        # Kennedy's incremental mean, the library's ey_ipsi, on the realised sample with
        # saturated learners.
        law = LAWS["no_z"]
        fit = (
            TMLE(
                outcome_learner=CellMean(),
                treatment_learner=CellMean(),
                cross_fit=False,
                incremental=[Incremental(delta) for delta in law_module.DELTAS],
                simultaneous=False,
                random_state=0,
            )
            .fit(law.frame(), outcome="Y", treatment="A", covariates=["W"])
            .single()
        )
        for delta in law_module.DELTAS:
            expected = float(law_module.theta_ipsi(law.probs, delta, 1))
            assert fit.estimates[f"ey_ipsi[odds x{delta:g}]"].psi == pytest.approx(
                expected, abs=1e-12
            )

    def test_m15_the_witness_law_has_a_positive_and_a_negative_direct_effect(self) -> None:
        # cleverly reports de_ipsi = theta_{2,delta} - theta_{1,0}, the negative of Hejazi et
        # al.'s psi_D.  The engine's sign witness (M15) needs a law on which de_ipsi is
        # positive at one delta, and the opposite sign at the other rules out a constant sign.
        law = LAWS["with_z"]
        natural = float(law_module.theta_ipsi(law.probs, 1.0, 1))
        direct = {
            delta: float(law_module.theta_ipsi(law.probs, delta, 2)) - natural
            for delta in law_module.DELTAS
        }
        assert direct[2.0] > 5e-3
        assert direct[0.5] < -2e-3
