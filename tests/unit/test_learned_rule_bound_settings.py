r"""The learned-rule omitted-variable bound in every setting (X11 part (n2), PR 1).

With every fold rule of every split held fixed, each report is a linear functional
:math:`\theta(\bar Q) = E\sum_d c(d, W)\bar Q(d, W)`, so its representer is :math:`c / p`.  Each
setting has two witnesses.

* The law witness: on :func:`tests.unit._rule_bound_support.law`, an exact law with an omitted
  binary ``U``, the setting's weight ``c`` gives :math:`\theta_L - \theta_S =
  E[\Delta\bar Q\,\Delta\alpha]` (Theorem 2 of Chernozhukov, Cinelli, Newey, Sharma and
  Syrgkanis, 2026), and the mutated weight the plan names misses that difference by a declared
  amount.
* The fit witness: the bound's representer and both of its estimates of ``nu^2`` equal the
  setting's weight over the fit's own bounded mechanism, row by row, computed longhand from the
  stored fold rules.  Each fit has fold rules that differ, so the weight is not a one-hot rule
  (a nonzero witness), and the mutation, a code path that reads the wrong weight, moves the
  bound's ``nu^2`` by a declared amount.

* W1 the mean over splits, and W14 its one draw: :class:`TestTheSplitMean`.
* W2 the stacked report: :class:`TestTheStackedReport`.
* W3 baseline strata: :class:`TestTheStrata`.
* W4 three arms: :class:`TestThreeArms`.
* W5 an intermediate: :class:`TestTheIntermediate`.
* W6 contrasts with a known regime and with the natural course: :class:`TestTheContrasts`.
"""

from __future__ import annotations

from functools import cache
from typing import Any

import numpy as np
import pytest

import cleverly.sensitivity.omitted_variable as ov
from cleverly.interventions import NaturalCourse, Static, Stochastic
from tests.unit import _learned_rule_support as support
from tests.unit import _rule_bound_support as exact
from tests.unit import test_learned_rule_arms as arms_tests
from tests.unit import test_learned_rule_intermediate as cde_tests
from tests.unit.test_learned_rule_strata import FIT as STRATA_FIT
from tests.unit.test_learned_rule_strata import _strata_frame

pytestmark = pytest.mark.xdist_group("learned_rule_bound_settings")

NAME = support.NAME
EXACT = 1e-12


def _assert_reads(result: Any, name: str, c: np.ndarray, g: np.ndarray, offset: float = 0.0) -> Any:
    """The fit witness: the bound's representer and both ``nu^2`` read ``c / g + offset``."""
    elements = ov.sensitivity_elements(result, name)
    expected = exact.at_observed(c / g + offset, result)
    np.testing.assert_allclose(elements.riesz_representer, expected, rtol=EXACT, atol=EXACT)
    assert elements.nu2 == pytest.approx(exact.doubly_robust_nu2(c, g, result, offset), rel=1e-10)
    plugin = ov.sensitivity_elements(result, name, nu2_estimator="plugin")
    assert plugin.nu2 == pytest.approx(
        float(np.average(expected**2, weights=result.data.weights)), rel=1e-10
    )
    return elements


def _assert_rules_differ(density: np.ndarray) -> None:
    """The nonzero witness: the combined density is not one-hot on some rows."""
    assert np.mean(np.max(density, axis=1) < 1.0) > 0.02


def _law_identity(law: exact.ExactLaw, c: np.ndarray) -> float:
    """Theorem 2 for the weight ``c``; returns the long-minus-short difference."""
    difference = law.theta_long(c) - law.theta_short(c)
    assert difference == pytest.approx(law.product(c), rel=1e-12, abs=1e-15)
    return difference


def _fold_table(n_levels: int, n_folds: int, n_arms: int, seed: int) -> np.ndarray:
    """``(m, V)`` arm codes: fold rules of ``W`` that differ at some levels."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, n_arms, size=(n_levels, n_folds))


def _density(table: np.ndarray, omega: np.ndarray, n_arms: int) -> np.ndarray:
    """``g*(a | w) = sum_v omega_v 1{a = d_v(w)}``, ``(K, m)``."""
    return np.stack([(table == arm).astype(float) @ omega for arm in range(n_arms)])


# ----------------------------------------------------------------- W1 and W14, the split mean


@cache
def _split_mean() -> Any:
    return support.fit(repeats=3)


class TestTheSplitMean:
    """W1 and W14: the mean over splits reads one representer, ``gbar* / g``, as one draw."""

    def test_the_law_reads_the_mean_of_the_split_densities(self) -> None:
        law = exact.law(2, seed=1)
        omega = np.full(4, 0.25)
        # Split 0's rules treat everyone at every level but one; split 1's treat no one there.
        tables = [np.ones((3, 4), dtype=int), np.zeros((3, 4), dtype=int)]
        tables[0][1, :2] = 0
        tables[1][1, :3] = 1
        splits = [_density(table, omega, 2) for table in tables]
        mean = np.mean(splits, axis=0)
        # The mean over splits is linear: its difference is the mean of the split differences.
        difference = _law_identity(law, mean)
        assert difference == pytest.approx(np.mean([_law_identity(law, c) for c in splits]))
        # The mutation: split 1's density alone.
        assert abs(law.product(splits[0]) - difference) > 0.01

    def test_the_bare_elements_are_one_draw_at_the_mean_density(self) -> None:
        result = _split_mean()
        densities = [exact.rule_density(result, r) for r in range(3)]
        mean = np.mean(densities, axis=0)
        assert np.max(np.abs(densities[0] - densities[1])) > 0.1
        elements = ov.sensitivity_elements(result, NAME)
        per_split = []
        for r in range(3):
            g = exact.bounded_mechanism(result, r)
            per_split.append(
                (
                    exact.at_observed(mean / g, result),
                    exact.doubly_robust_nu2(mean, g, result),
                )
            )
        representer = np.mean([item[0] for item in per_split], axis=0)
        np.testing.assert_allclose(elements.riesz_representer, representer, rtol=EXACT)
        assert elements.nu2 == pytest.approx(np.mean([item[1] for item in per_split]), rel=1e-10)
        sigma2 = np.mean([ov.sensitivity_elements(result, NAME, repeat=r).sigma2 for r in range(3)])
        assert elements.sigma2 == pytest.approx(sigma2, rel=1e-12)
        assert elements.features == ("learned_rule", "split_mean")

    def test_each_split_keeps_its_own_bound(self) -> None:
        result = _split_mean()
        for r in range(3):
            g = exact.bounded_mechanism(result, r)
            own = exact.rule_density(result, r)
            elements = ov.sensitivity_elements(result, NAME, repeat=r)
            assert elements.nu2 == pytest.approx(exact.doubly_robust_nu2(own, g, result), rel=1e-10)

    def test_the_bound_is_centred_at_the_mean_and_not_the_median(self) -> None:
        """W14, with its mutation: the median of the split bounds."""
        result = _split_mean()
        bounds = ov.omitted_variable_bounds(result, NAME, cf_y=0.05, cf_d=0.05)
        elements = ov.sensitivity_elements(result, NAME)
        psi = float(result[NAME].psi)
        strength = bounds.confounding_strength
        assert bounds.lower == pytest.approx(psi - strength * elements.max_bias, rel=1e-12)
        assert bounds.upper == pytest.approx(psi + strength * elements.max_bias, rel=1e-12)
        splits = [float(repeat.psi[NAME]) for repeat in result.repeats]
        assert psi == pytest.approx(np.mean(splits), rel=1e-12)
        scales = [ov.sensitivity_elements(result, NAME, repeat=r).max_bias for r in range(3)]
        median = float(np.median(np.array(splits) - strength * np.array(scales)))
        assert abs(median - bounds.lower) > 1e-4

    def test_the_mutation_of_one_split_s_rules_moves_nu2(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        result = _split_mean()
        correct = ov.sensitivity_elements(result, NAME).nu2

        def first_split(nuisances: Any, weights: Any) -> Any:
            return ov.combined_rule_regimes(nuisances[0], weights[0])

        monkeypatch.setattr(ov, "split_mean_regimes", first_split)
        assert abs(ov.sensitivity_elements(result, NAME).nu2 - correct) > 1e-3


# ------------------------------------------------------------------ W2, the stacked report


@cache
def _stacked() -> Any:
    # Heavy-tailed weights make the three folds' masses unequal: 0.51, 0.25 and 0.24.
    frame = support.law_frame(200, 2)
    frame = frame.assign(w=np.random.default_rng(1).lognormal(0.0, 1.5, 200))
    return (
        support.learned_tmle(cv_evaluation=False, n_folds=3)
        .fit(frame, outcome="Y", treatment="A", covariates=support.COVARIATES, weights="w")
        .single()
    )


class TestTheStackedReport:
    """W2: the stacked report weights fold ``v``'s rule by its share ``W_v / W``."""

    def test_the_law_reads_the_mass_weights(self) -> None:
        law = exact.law(2, seed=2)
        table = _fold_table(3, 3, 2, 5)
        stacked = _density(table, np.array([0.7, 0.2, 0.1]), 2)
        _law_identity(law, stacked)
        mutated = _density(table, np.full(3, 1 / 3), 2)
        assert abs(law.product(mutated) - law.product(stacked)) > 0.005

    def test_the_fit_reads_the_mass_weighted_density(self) -> None:
        result = _stacked()
        record = result.extra["learned_rule"].splits[0]
        weights = np.array(record.fold_weights)
        # The masses are unequal, so W_v / W is not 1/V.
        assert np.max(np.abs(weights - 1 / 3)) > 0.15
        c = exact.rule_density(result)
        _assert_rules_differ(c)
        elements = _assert_reads(result, NAME, c, exact.bounded_mechanism(result))
        assert elements.features == ("learned_rule", "stacked_report")

    def test_the_mutation_with_equal_weights_moves_nu2(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        result = _stacked()
        correct = ov.sensitivity_elements(result, NAME).nu2
        monkeypatch.setattr(ov, "fold_weights", lambda result, split: (1 / 3, 1 / 3, 1 / 3))
        assert abs(ov.sensitivity_elements(result, NAME).nu2 - correct) > 0.005


# -------------------------------------------------------------------------- W3, strata


@cache
def _stratified() -> Any:
    return (
        support.learned_tmle(n_folds=5)
        .fit(_strata_frame(), **STRATA_FIT, strata="S", weights="w")
        .single()
    )


class TestTheStrata:
    """W3: a stratum reads ``1{S = s} g* / (g p_s)``; the marginal value the unrestricted one."""

    def test_the_law_reads_the_restricted_weight(self) -> None:
        law = exact.law(2, n_levels=3, seed=3)
        star = _density(_fold_table(3, 4, 2, 6), np.full(4, 0.25), 2)
        for s in range(3):
            inside = (np.arange(3) == s).astype(float)
            restricted = star * inside[None] / law.p_w[s]
            _law_identity(law, restricted)
            # The mutation: the marginal weight in place of the stratum's.
            assert (
                abs(law.product(star) - law.product(restricted))
                > 0.05 * abs(law.product(restricted))
                or abs(law.nu2_short(star) - law.nu2_short(restricted)) > 0.05
            )

    def test_each_stratum_and_the_marginal_value(self) -> None:
        result = _stratified()
        data = result.data
        c = exact.rule_density(result)
        _assert_rules_differ(c)
        g = exact.bounded_mechanism(result)
        marginal = _assert_reads(result, NAME, c, g)
        assert "stratum" not in marginal.features
        names = [name for name in result.estimates if name != NAME]
        assert len(names) == data.n_strata >= 2
        weights = np.asarray(data.weights, dtype=float)
        for code, name in enumerate(names):
            inside = np.asarray(data.strata == code, dtype=float)
            share = float(np.average(inside, weights=weights))
            assert 0.05 < share < 0.95
            elements = _assert_reads(result, name, c * inside[:, None] / share, g)
            assert "stratum" in elements.features
            # The mutation: the marginal representer inside a stratum.
            assert abs(elements.nu2 - marginal.nu2) > 0.05

    def test_a_stratum_contrast_reads_the_restricted_difference(self) -> None:
        """m2: inside each stratum the rule differs from ``Static(0)``, so the restricted
        representer ``1{S = s} (g* - K) / (g p_s)`` is nonzero."""
        result = (
            support.learned_tmle(n_folds=5, interventions=[Static(0)])
            .fit(_strata_frame(), **STRATA_FIT, strata="S", weights="w")
            .single()
        )
        data = result.data
        regimes = result.repeats[0].nuisance.regimes
        known = np.asarray(regimes.values, dtype=float)[:, :, 1]
        c = exact.rule_density(result)
        g = exact.bounded_mechanism(result)
        weights = np.asarray(data.weights, dtype=float)
        stem = "ate_learned_rule[learned rule vs always 0]["
        names = [name for name in result.estimates if name.startswith(stem)]
        assert len(names) == data.n_strata >= 2
        for code, name in enumerate(names):
            inside = np.asarray(data.strata == code, dtype=float)
            share = float(np.average(inside, weights=weights))
            difference = (c - known) * inside[:, None] / share
            assert np.mean(np.abs(difference).sum(axis=1) > 0) > 0.05
            elements = _assert_reads(result, name, difference, g)
            assert elements.nu2 > 0.05


# ------------------------------------------------------------------------ W4, three arms


class TestThreeArms:
    """W4: the one-hot average over every arm of the fold rules' argmax codes."""

    def test_the_law_reads_every_arm(self) -> None:
        law = exact.law(3, seed=4)
        star = _density(_fold_table(3, 4, 3, 7), np.full(4, 0.25), 3)
        _law_identity(law, star)
        # The mutation: collapse arms 1 and 2 into one treated arm read at arm 1.
        collapsed = np.stack([star[0], star[1] + star[2], np.zeros(3)])
        assert abs(law.product(collapsed) - law.product(star)) > 0.01

    def test_the_fit_reads_the_three_arm_density(self) -> None:
        result = arms_tests._real()
        c = exact.rule_density(result)
        assert c.shape[1] == 3
        _assert_rules_differ(c)
        # Each arm carries mass somewhere, so the representer reads all three columns.
        assert np.all(c.max(axis=0) > 0.0)
        _assert_reads(result, NAME, c, exact.bounded_mechanism(result))


# ---------------------------------------------------------------------- W5, intermediate


class TestTheIntermediate:
    """W5: level ``z`` reads ``1{Z = z} g*_z(A | W) / (g(A | W) q(z | A, W))``."""

    def test_the_law_reads_the_level_s_mechanism(self) -> None:
        # The treatment node is the pair (A, Z): node 2 a + z.
        law = exact.law(4, seed=5)
        star = _density(_fold_table(3, 4, 2, 8), np.full(4, 0.25), 2)
        for z in (0, 1):
            c = np.zeros((4, 3))
            for a in (0, 1):
                c[2 * a + z] = star[a]
            _law_identity(law, c)
            # The mutation: the representer without q, the weight read as if p were g alone.
            p_s = law.p_short()
            g = np.stack([p_s[0] + p_s[1], p_s[2] + p_s[3]])
            q = np.stack([p_s[z] / g[0], p_s[2 + z] / g[1]])
            mutated = c.copy()
            for a in (0, 1):
                mutated[2 * a + z] = star[a] * q[a]
            assert abs(law.nu2_short(mutated) - law.nu2_short(c)) > 0.05

    @pytest.mark.parametrize("level", [0.0, 1.0])
    def test_the_fit_reads_the_level_s_representer(self, level: float) -> None:
        result = cde_tests._planted()[level]
        nuisance = result.repeats[0].nuisance
        c = exact.rule_density(result)
        _assert_rules_differ(c)
        g = exact.bounded_mechanism(result)
        q = np.asarray(
            nuisance.intermediate_density(level, result.config.missingness_bound), dtype=float
        )
        assert np.min(np.abs(q - 0.5)) < 0.5 and np.max(np.abs(q - 0.5)) > 0.05
        at_level = np.asarray(result.data.intermediate == level, dtype=float)
        elements = ov.sensitivity_elements(result, NAME)
        expected = at_level * exact.at_observed(c / (g * q), result)
        np.testing.assert_allclose(elements.riesz_representer, expected, rtol=EXACT, atol=EXACT)
        m = np.sum(c * c / (g * q), axis=1)
        dr = float(np.average(2.0 * m - expected**2, weights=result.data.weights))
        assert elements.nu2 == pytest.approx(dr, rel=1e-10)
        assert elements.features == ("intermediate", "learned_rule")
        # The mutation: the representer without q.
        assert abs(float(np.average(np.sum(c * c / g, axis=1))) - elements.nu2) > 0.05


# ----------------------------------------------------------------------- W6, contrasts

#: A stochastic known regime: treat with probability 0.7 wherever W2 = 1, else 0.2.
_STOCHASTIC = Stochastic(
    lambda w: np.column_stack(
        [1.0 - np.where(w["W2"] == 1, 0.7, 0.2), np.where(w["W2"] == 1, 0.7, 0.2)]
    ),
    name="mixed",
    density_kind="known",
)


@cache
def _contrasts() -> Any:
    return support.fit(interventions=[Static(0), _STOCHASTIC, NaturalCourse()])


class TestTheContrasts:
    """W6: ``(g* - K) / g`` against a known regime, ``g* / g - 1`` against the natural course."""

    def test_the_law_reads_the_difference_of_the_weights(self) -> None:
        law = exact.law(2, seed=6)
        star = _density(_fold_table(3, 4, 2, 9), np.full(4, 0.25), 2)
        known = np.stack([np.full(3, 0.4), np.full(3, 0.6)])
        difference = _law_identity(law, star - known)
        # The mutation: the sign of K flipped.
        assert abs(law.product(star + known) - difference) > 0.01

    def test_the_contrast_with_each_known_regime(self) -> None:
        result = _contrasts()
        regimes = result.repeats[0].nuisance.regimes
        c = exact.rule_density(result)
        _assert_rules_differ(c)
        g = exact.bounded_mechanism(result)
        for code, label in ((1.0, "always 0"), (2.0, "mixed")):
            known = np.asarray(regimes.values, dtype=float)[:, :, int(code)]
            name = f"ate_learned_rule[learned rule vs {label}]"
            elements = _assert_reads(result, name, c - known, g)
            assert elements.features == ("learned_rule", "rule_contrast")
            # The mutation: the sign of K flipped.
            flipped = exact.doubly_robust_nu2(c + known, g, result)
            assert abs(flipped - elements.nu2) > 0.5

    def test_the_contrast_with_the_natural_course_subtracts_one(self) -> None:
        result = _contrasts()
        c = exact.rule_density(result)
        g = exact.bounded_mechanism(result)
        name = "ate_learned_rule[learned rule vs natural course]"
        elements = _assert_reads(result, name, c, g, offset=-1.0)
        value = ov.sensitivity_elements(result, NAME)
        # nu^2_c = nu^2 - 1 at the law's mechanism; on the sample the doubly robust form keeps
        # the identity through E_n[1{A = a}/g] = 1 only approximately, so compare the
        # plug-in conditional moments, where it is exact: E_n sum_a g*^2/g - 1.
        conditional = float(np.average(np.sum(c * c / g, axis=1), weights=result.data.weights))
        offset = float(np.average(np.sum(c * (c / g - 1.0), axis=1), weights=result.data.weights))
        assert conditional - 1.0 == pytest.approx(offset, rel=1e-12)
        # The mutation: the value's nu^2, the -1 omitted, misses by at least 0.5.
        assert value.nu2 - elements.nu2 > 0.5

    def test_the_flipped_contrast_reads_the_negated_representer(self) -> None:
        result = support.fit(interventions=[Static(0), NaturalCourse()], reference="learned rule")
        names = [name for name in result.estimates if name.startswith("ate_learned_rule")]
        assert names == [
            "ate_learned_rule[always 0 vs learned rule]",
            "ate_learned_rule[natural course vs learned rule]",
        ]
        forward = support.fit(interventions=[Static(0), NaturalCourse()])
        for flipped, name in zip(
            names,
            [
                "ate_learned_rule[learned rule vs always 0]",
                "ate_learned_rule[learned rule vs natural course]",
            ],
            strict=True,
        ):
            a = ov.sensitivity_elements(result, flipped)
            b = ov.sensitivity_elements(forward, name)
            np.testing.assert_allclose(a.riesz_representer, -b.riesz_representer, rtol=EXACT)
            assert a.nu2 == pytest.approx(b.nu2, rel=1e-10)


# ------------------------------------------------------------------- the zero nu^2 guard


def test_a_zero_estimate_on_a_nonzero_representer_still_refuses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """m3: only an identically zero representer admits nu^2 = 0; a doubly robust mean of
    exactly 0 on a nonzero representer still refuses."""
    from cleverly.exceptions import CapabilityError

    result = support.fit()
    original = ov._riesz_representer

    def half_square(parameter: Any, submodel: Any, *args: Any, **kwargs: Any) -> np.ndarray:
        axis = args[-1] if args else None
        return 0.5 * original(parameter, submodel, axis) ** 2

    monkeypatch.setattr(ov, "_m_alpha", half_square)
    with pytest.raises(CapabilityError, match="returned 0"):
        ov.sensitivity_elements(result, NAME)
