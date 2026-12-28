"""The reassignment plasmode of X130 Part A3: its law, exact truth, identities and verdicts.

Plan ``rows/X130/plan-A3.md`` section 10 lists these tests (T1 to T8). Each check of a term
that vanishes at the truth carries a nonzero witness or a deliberate mutation that fails.
"""

from __future__ import annotations

import itertools
import warnings
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly import ATE, CausalStudy, PointTreatment
from cleverly.datasets import make_binary_outcome
from cleverly.exceptions import CapabilityError, RefusalReason
from cleverly.validation import (
    EquivalenceBands,
    FrozenReassignment,
    ReassignmentLaw,
    RefutationCheckpoint,
    planned_refits,
    refute,
)
from cleverly.validation import _reassignment as law_module
from cleverly.validation import _reassignment_test as test_module
from cleverly.validation._readings import BandReading, band_readings
from cleverly.validation._reassignment import (
    PLASMODE_G_BOUNDS,
    SCOPE_SENTENCE,
    RemainderTerms,
    draw_potential_outcomes,
    out_of_fold,
    reassignment_refusal,
    reassignment_target,
    select_propensity,
    unit_means,
)
from cleverly.validation._reassignment_test import (
    BLIND_NOTE,
    FAIL_ONLY_SENTENCE,
    ideal_false_fail_rate,
    law_seed,
)

#: One candidate and linear learners: the law builds in well under a second.
CHEAP = ReassignmentLaw(
    library=(("main", LogisticRegression(max_iter=1000)),),
    folds=3,
    reference_learner=LinearRegression(),
)
CHEAP_BINARY = replace(CHEAP, reference_learner=LogisticRegression(max_iter=1000))
FAIL_ONLY_TEXT = (
    "this report holds a fail-only check (reassignment), which never reports a pass, so its "
    "truth value is undefined; read report.passed is False for a confident fail, and each "
    "test's verdict"
)


def _frame(n: int = 300, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    w = rng.normal(size=(n, 2))
    a = (rng.random(n) < 1.0 / (1.0 + np.exp(-0.8 * w[:, 0]))).astype(int)
    y = 1.0 + a + w[:, 0] + 0.5 * w[:, 1] + rng.normal(size=n)
    return pd.DataFrame({"W1": w[:, 0], "W2": w[:, 1], "A": a, "Y": y})


def _fit(frame: pd.DataFrame, **options: Any) -> Any:
    covariates = tuple(name for name in frame.columns if name.startswith("W"))
    probabilities = options.pop("treatment_probabilities", None)
    design = PointTreatment(
        outcome="Y",
        treatment="A",
        adjustment=covariates,
        treatment_probabilities=probabilities,
    )
    options.setdefault("outcome_learner", LinearRegression())
    options.setdefault("treatment_learner", LogisticRegression(max_iter=1000))
    options.setdefault("cross_fit", False)
    options.setdefault("random_state", 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return CausalStudy(frame, design=design).identify(ATE()).estimate(**options)


#: The verdict path reads the fit's support; the sparse-arm label (X151-F5, tested in
#: tests/unit/test_arm_leverage.py) would take these small fits out of the pilot's scope.
pytestmark = pytest.mark.usefixtures("module_without_sparse_arm_label")


@pytest.fixture(scope="module")
def continuous() -> Any:
    return _fit(_frame())


@pytest.fixture(scope="module")
def binary() -> Any:
    frame = make_binary_outcome(n=300, seed=2)[0]
    return _fit(frame, outcome_learner=LogisticRegression(max_iter=1000))


def _by_hand(
    e: np.ndarray, means: np.ndarray, *, binary: bool = False, null: bool = False
) -> FrozenReassignment:
    """A frozen law with given propensity and unit means, for the exact checks."""
    return FrozenReassignment(
        propensity=np.asarray(e, dtype=float),
        selection=None,  # type: ignore[arg-type]
        reference_effect=0.0,
        unit_means=np.asarray(means, dtype=float),
        data=None,
        binary=binary,
        null=null,
    )


def _small(n: int = 8, seed: int = 3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    e = rng.uniform(0.2, 0.8, size=n)
    arm = (rng.random(n) < 0.5).astype(float)
    arm[:2] = (0.0, 1.0)
    y = rng.normal(2.0, 1.0, size=n)
    return e, arm, y


# ----------------------------------------------------------------------- T1 exact truth


class TestExactTruth:
    def test_the_continuous_truth_is_the_brute_force_sum_and_a_flipped_sign_fails(self) -> None:
        e, arm, y = _small()
        tau = 0.7
        frozen = _by_hand(e, unit_means(arm, y, 1.0, 1.0 + tau, binary=False))
        y1 = np.where(arm == 1, y, y + tau)
        y0 = np.where(arm == 0, y, y - tau)
        assert frozen.truth("ate") == pytest.approx(np.mean(y1 - y0)) == pytest.approx(tau)
        assert frozen.truth("ey1") == pytest.approx(y1.mean())
        assert frozen.truth("ey0") == pytest.approx(y0.mean())
        assert frozen.truth("att") == pytest.approx(np.sum(e * (y1 - y0)) / e.sum())
        assert frozen.truth("atc") == pytest.approx(np.sum((1 - e) * (y1 - y0)) / (1 - e).sum())
        assert frozen.truth("rr") == pytest.approx(y1.mean() / y0.mean())
        odds = (y1.mean() / (1 - y1.mean())) / (y0.mean() / (1 - y0.mean()))
        assert frozen.truth("or") == pytest.approx(odds)
        # Mutation: the imputation ``Y + (A - a) tau`` moves the truth by 2 tau and fails.
        flipped = _by_hand(e, unit_means(arm, y, 1.0 + tau, 1.0, binary=False))
        assert flipped.truth("ate") - frozen.truth("ate") == pytest.approx(-2 * tau)

    def test_a_clipped_continuous_truth_uses_the_clipped_values(self) -> None:
        e, arm, y = _small()
        bounds = (1.5, 2.5)
        means = unit_means(arm, y, 0.0, 0.8, binary=False, q_bounds=bounds)
        y1 = np.clip(np.where(arm == 1, y, y + 0.8), *bounds)
        y0 = np.clip(np.where(arm == 0, y, y - 0.8), *bounds)
        frozen = _by_hand(e, means)
        assert frozen.truth("ate") == pytest.approx(np.mean(y1 - y0))
        assert frozen.truth("ate") != pytest.approx(0.8)  # witness: the clip binds

    @pytest.mark.parametrize("direction", ["up", "down"])
    def test_the_binary_truth_follows_the_thinning_and_the_flip(self, direction: str) -> None:
        rng = np.random.default_rng(5)
        n = 12
        e = rng.uniform(0.2, 0.8, size=n)
        arm = np.tile([0.0, 1.0], n // 2)
        y = np.tile([0.0, 0.0, 1.0, 1.0], n // 4)
        p0, p1 = (0.3, 0.5) if direction == "up" else (0.5, 0.3)
        hi, lo = max(p0, p1), min(p0, p1)
        ratio, up = lo / hi, (hi - lo) / (1 - lo)
        high_arm = 1.0 if p1 >= p0 else 0.0
        # The arm with the higher mean thins toward the other; the other flips up.
        m_high = np.where(arm == high_arm, y, y + (1 - y) * up)
        m_low = np.where(arm == high_arm, y * ratio, y)
        m1, m0 = (m_high, m_low) if p1 >= p0 else (m_low, m_high)
        frozen = _by_hand(e, unit_means(arm, y, p0, p1, binary=True), binary=True)
        assert frozen.truth("ate") == pytest.approx(np.mean(m1 - m0))
        assert frozen.truth("att") == pytest.approx(np.sum(e * (m1 - m0)) / e.sum())
        assert frozen.truth("rr") == pytest.approx(m1.mean() / m0.mean())
        # Mutation: an inverted thinning ratio gives another truth.
        inverted = np.where(arm == high_arm, y / ratio, y)
        wrong = (m_high, inverted) if p1 >= p0 else (inverted, m_high)
        assert np.mean(wrong[0] - wrong[1]) != pytest.approx(frozen.truth("ate"))

    def test_att_weights_are_the_propensity_and_not_its_complement(self) -> None:
        e, _, _ = _small()
        means = np.column_stack([np.zeros(8), np.arange(8.0)])
        frozen = _by_hand(e, means)
        assert frozen.truth("att") == pytest.approx(np.sum(e * np.arange(8.0)) / e.sum())
        # Mutation witness: the 1 - e weights are the ATC's, a different number here.
        assert frozen.truth("att") != pytest.approx(frozen.truth("atc"))

    def test_the_null_imputes_the_arm_zero_value_for_both(self, continuous: Any) -> None:
        frozen = replace(CHEAP, effect=0.0).fit(continuous, seed=1)
        assert frozen.null
        assert np.array_equal(frozen.unit_means[:, 0], frozen.unit_means[:, 1])
        assert frozen.truth("ate") == 0.0

    def test_a_fitted_law_keeps_each_row_and_shifts_the_other_arm(self, continuous: Any) -> None:
        frozen = CHEAP.fit(continuous, seed=1)
        y = np.asarray(continuous.data.outcome, dtype=float)
        arm = np.asarray(continuous.data.treatment) == 1.0
        tau = float(frozen.reference_effect)  # type: ignore[arg-type]
        assert np.allclose(frozen.unit_means[:, 1], np.where(arm, y, y + tau))
        assert np.allclose(frozen.unit_means[:, 0], np.where(arm, y - tau, y))
        assert frozen.truth("ate") == pytest.approx(tau)


# ---------------------------------------------------------------------- T2 identities


def _assignments(e: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Every assignment of ``len(e)`` units and its probability."""
    n = e.size
    arms = np.array(list(itertools.product((0.0, 1.0), repeat=n)))
    weight = np.prod(np.where(arms == 1.0, e, 1.0 - e), axis=1)
    return arms, weight


def _flip_states(arm: np.ndarray, y: np.ndarray, p0: float, p1: float) -> list[Any]:
    """Each unit's uniform intervals: ``(probability, (n, 2) outcome pair)`` per state."""
    hi, lo = max(p0, p1), min(p0, p1)
    ratio, up = lo / hi, (hi - lo) / (1 - lo)
    cuts = sorted({0.0, min(ratio, up), max(ratio, up), 1.0})
    states = []
    for left, right in itertools.pairwise(cuts):
        if right > left:
            uniform = np.full(arm.size, 0.5 * (left + right))
            states.append((right - left, draw_potential_outcomes(arm, y, p0, p1, uniform)))
    return states


def _expected_aipw(
    e: np.ndarray, states: list[Any], q: np.ndarray, g: np.ndarray, psi: float
) -> np.ndarray:
    """``E[D*_i | S]`` of the ATE's influence function, by enumeration over assignments."""
    arms, weight = _assignments(e)
    total = np.zeros(e.size)
    for probability, pair in states:
        for a, w in zip(arms, weight, strict=True):
            y = np.where(a == 1, pair[:, 1], pair[:, 0])
            d = a / g * (y - q[:, 1]) - (1 - a) / (1 - g) * (y - q[:, 0]) + q[:, 1] - q[:, 0] - psi
            total += probability * w * d
    return total


class TestIdentities:
    def _law(self, binary: bool) -> tuple[FrozenReassignment, list[Any]]:
        e, arm, y = _small()
        if binary:
            y = (y > 2.0).astype(float)
            p0, p1 = 0.35, 0.6
            states = _flip_states(arm, y, p0, p1)
        else:
            p0, p1 = 1.0, 1.7
            states = [(1.0, unit_means(arm, y, p0, p1, binary=False))]
        return _by_hand(e, unit_means(arm, y, p0, p1, binary=binary), binary=binary), states

    @pytest.mark.parametrize("binary", [False, True])
    def test_i1_and_i2_hold_exactly_for_the_ate(self, binary: bool) -> None:
        frozen, states = self._law(binary)
        e = frozen.propensity
        rng = np.random.default_rng(11)
        q = rng.uniform(0.2, 0.8, size=(e.size, 2)) + (0.0 if binary else 1.5)
        g = np.clip(e + rng.normal(0, 0.1, e.size), 0.05, 0.95)
        psi_q = float(np.mean(q[:, 1] - q[:, 0]))
        expected = _expected_aipw(e, states, q, g, psi_q)
        terms = frozen.remainder("ate", q, g)
        taubar = frozen.unit_means[:, 1] - frozen.unit_means[:, 0]
        # The flips average to the unit means, so the enumeration reads the closed form.
        averaged = sum(p * pair for p, pair in states)
        assert np.allclose(averaged, frozen.unit_means)
        assert np.allclose(expected, taubar - psi_q + terms.remainder)  # (I1)
        assert np.allclose(terms.effect, taubar - terms.truth)
        # (I2): psi(Q) - psi_n + mean E[D*] = mean b.
        assert psi_q - terms.truth + expected.mean() == pytest.approx(terms.remainder.mean())
        # Witness: b is nonzero here, and the opposite sign fails (I1).
        assert np.abs(terms.remainder).max() > 1e-3
        assert not np.allclose(expected, taubar - psi_q - terms.remainder)

    def test_the_remainder_vanishes_when_g_is_e(self) -> None:
        frozen, _ = self._law(True)
        q = np.full((8, 2), 0.4)
        for target in ("ate", "att", "atc", "ey1", "ey0", "rr", "or"):
            assert np.allclose(frozen.remainder(target, q, frozen.propensity).remainder, 0.0)

    @pytest.mark.parametrize("level", ["ey1", "ey0"])
    def test_i1_holds_exactly_for_each_level(self, level: str) -> None:
        frozen, states = self._law(True)
        e = frozen.propensity
        q = np.full((8, 2), 0.45)
        g = np.clip(e - 0.1, 0.05, 0.95)
        arms, weight = _assignments(e)
        column = 1 if level == "ey1" else 0
        expected = np.zeros(8)
        for probability, pair in states:
            for a, w in zip(arms, weight, strict=True):
                own = a if column == 1 else 1 - a
                h = g if column == 1 else 1 - g
                y = np.where(a == 1, pair[:, 1], pair[:, 0])
                expected += probability * w * (own / h * (y - q[:, column]) + q[:, column])
        terms = frozen.remainder(level, q, g)
        m = frozen.unit_means[:, column]
        assert np.allclose(expected - terms.truth, terms.effect + terms.remainder)
        assert np.allclose(terms.effect, m - m.mean())

    def test_att_and_atc_estimating_equations_have_their_exact_expectations(self) -> None:
        frozen, states = self._law(False)
        e = frozen.propensity
        q = np.column_stack([np.full(8, 1.6), np.full(8, 2.9)])
        g = np.clip(e + 0.12, 0.05, 0.95)
        pbar = e.mean()
        arms, weight = _assignments(e)
        pair = states[0][1]
        att = frozen.remainder("att", q, g)
        atc = frozen.remainder("atc", q, g)
        exp_att = np.zeros(8)
        exp_atc = np.zeros(8)
        for a, w in zip(arms, weight, strict=True):
            y = np.where(a == 1, pair[:, 1], pair[:, 0])
            exp_att += w * (
                a * (y - q[:, 0] - att.truth) / pbar - (1 - a) * g / (1 - g) * (y - q[:, 0]) / pbar
            )
            exp_atc += w * (
                (1 - a) * (q[:, 1] - y - atc.truth) / (1 - pbar)
                + a * (1 - g) / g * (y - q[:, 1]) / (1 - pbar)
            )
        assert np.allclose(exp_att, att.effect + att.remainder)  # (I1-ATT)
        assert np.allclose(exp_atc, atc.effect + atc.remainder)
        assert np.abs(att.remainder).max() > 1e-3
        assert not np.allclose(exp_att, att.effect - att.remainder)

    def test_the_att_withheld_variance_is_first_order(self) -> None:
        # Review deviation 4: the ATT's U_n centres each row at t + b - mean(b), while the
        # expected squared estimating equation at psi_n + mean(b) centres at
        # t + b - e mean(b) / pbar. The gap is that closed form, and with a constant effect it
        # shrinks with mean(b) squared.
        frozen, states = self._law(False)
        e = frozen.propensity
        pbar = e.mean()
        arms, weight = _assignments(e)
        pair = states[0][1]
        q = np.column_stack([np.full(8, 1.6), np.full(8, 2.9)])
        scaled = []
        for offset in (0.1, 0.05, 0.025):
            g = np.clip(e + offset, 0.05, 0.95)
            att = frozen.remainder("att", q, g)
            b_bar = att.remainder.mean()
            centre = att.truth + b_bar
            first = np.zeros(8)
            second = np.zeros(8)
            for a, w in zip(arms, weight, strict=True):
                y = np.where(a == 1, pair[:, 1], pair[:, 0])
                d = a * (y - q[:, 0] - centre) / pbar - (1 - a) * g / (1 - g) * (y - q[:, 0]) / pbar
                first += w * d
                second += w * d**2
            vc = float(np.sum(second - first**2)) / 64
            gap = float(np.sum(second)) / 64 - vc - att.withheld_variance
            row = att.effect + att.remainder
            closed = float(np.sum((row - e * b_bar / pbar) ** 2 - (row - b_bar) ** 2)) / 64
            assert gap == pytest.approx(closed, abs=1e-12)
            assert abs(b_bar) > 1e-3
            scaled.append(gap / b_bar**2)
        assert max(scaled) / min(scaled) < 1.2

    def test_ratios_and_the_att_hold_to_first_order_in_a_large_simulation(self) -> None:
        rng = np.random.default_rng(7)
        n, draws = 20_000, 300
        e = rng.uniform(0.25, 0.75, size=n)
        arm = (rng.random(n) < 0.5).astype(float)
        y = (rng.random(n) < 0.4).astype(float)
        p0, p1 = 0.35, 0.5
        frozen = _by_hand(e, unit_means(arm, y, p0, p1, binary=True), binary=True)
        q = np.column_stack([np.full(n, 0.15), np.full(n, 0.8)])
        g = np.clip(e + 0.3 * (e - 0.5) + 0.1, 0.05, 0.95)
        estimates: dict[str, list[float]] = {"rr": [], "or": [], "att": []}
        for _ in range(draws):
            a = (rng.random(n) < e).astype(float)
            pair = draw_potential_outcomes(arm, y, p0, p1, rng.random(n))
            yy = np.where(a == 1, pair[:, 1], pair[:, 0])
            psi1 = np.mean(q[:, 1] + a / g * (yy - q[:, 1]))
            psi0 = np.mean(q[:, 0] + (1 - a) / (1 - g) * (yy - q[:, 0]))
            estimates["rr"].append(np.log(psi1 / psi0))
            estimates["or"].append(np.log(psi1 / (1 - psi1)) - np.log(psi0 / (1 - psi0)))
            estimates["att"].append(
                np.sum(a * (yy - q[:, 0]) - (1 - a) * g / (1 - g) * (yy - q[:, 0])) / a.sum()
            )
        for target, values in estimates.items():
            terms = frozen.remainder(target, q, g)
            shift = float(np.mean(values)) - terms.truth
            mc = float(np.std(values, ddof=1)) / np.sqrt(draws)
            bbar = float(terms.remainder.mean())
            # First order: within a fifth of the remainder, beyond the Monte Carlo error.
            tolerance = 4.0 * mc + 0.2 * abs(bbar)
            assert abs(shift - bbar) < tolerance, (target, shift, bbar, mc)
            assert abs(shift + bbar) > tolerance, (target, shift, bbar)  # witness: the sign


# --------------------------------------------------------------------- T3 leak witness


def _leak_bias(covariance: bool, leak: str) -> float:
    """The exact expected conditional bias of an oracle-surface AIPW under the imputation.

    The real law has propensity ``g0`` and arm means ``m0(a, W)``, with ``taubar0`` either
    correlated with ``g0 (1 - g0)`` or not. The imputation shifts by the mean of ``taubar0``.
    The generated propensity leaks the row's own real treatment (``"in_sample"``) or another
    row's (``"cross_fitted"``), with weight proportional to ``g0 (1 - g0)``.
    """
    g0 = np.array([0.2, 0.3, 0.5, 0.7, 0.8, 0.4, 0.6, 0.5])
    v = g0 * (1 - g0)
    taubar0 = 1.0 + 4.0 * (v - v.mean()) if covariance else 1.0 + np.array([1, -1] * 4) * 0.5
    if not covariance:
        # Orthogonal to v by construction: the covariance is zero.
        taubar0 = taubar0 - np.dot(taubar0 - taubar0.mean(), v - v.mean()) / np.dot(
            v - v.mean(), v - v.mean()
        ) * (v - v.mean())
    mu0 = np.linspace(0.0, 1.0, 8)
    tau = float(taubar0.mean())
    surfaces = np.column_stack(
        [mu0 + g0 * (taubar0 - tau), mu0 + taubar0 + (g0 - 1) * (taubar0 - tau)]
    )
    arms, weight = _assignments(g0)
    partner = np.roll(np.arange(8), 1)
    kappa = 0.8
    total = 0.0
    for real, w in zip(arms, weight, strict=True):
        y = mu0 + real * taubar0
        means = unit_means(real, y, 0.0, tau, binary=False)
        source = real if leak == "in_sample" else real[partner]
        g_source = g0 if leak == "in_sample" else g0[partner]
        e = g0 + kappa * v * (source - g_source)
        frozen = _by_hand(e, means)
        total += w * float(frozen.remainder("ate", surfaces, g0).remainder.mean())
    return total


class TestLeakWitness:
    def test_an_in_sample_propensity_leaks_and_the_cross_fitted_one_does_not(self) -> None:
        leaked = _leak_bias(True, "in_sample")
        g0 = np.array([0.2, 0.3, 0.5, 0.7, 0.8, 0.4, 0.6, 0.5])
        v = g0 * (1 - g0)
        taubar0 = 1.0 + 4.0 * (v - v.mean())
        predicted = 0.8 * float(np.mean(v * (taubar0 - taubar0.mean())))
        assert leaked == pytest.approx(predicted)
        assert leaked > 1e-3  # the predicted sign, and nonzero
        assert _leak_bias(True, "cross_fitted") == pytest.approx(0.0, abs=1e-12)

    def test_with_no_covariance_neither_propensity_biases(self) -> None:
        assert _leak_bias(False, "in_sample") == pytest.approx(0.0, abs=1e-12)
        assert _leak_bias(False, "cross_fitted") == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------- T4 withheld variance


class TestWithheldVariance:
    def test_the_expected_squared_influence_is_vc_plus_un(self) -> None:
        e, arm, y = _small()
        y = (y > 2.0).astype(float)
        p0, p1 = 0.35, 0.6
        frozen = _by_hand(e, unit_means(arm, y, p0, p1, binary=True), binary=True)
        states = _flip_states(arm, y, p0, p1)
        q = np.full((8, 2), 0.45)
        arms, weight = _assignments(e)
        for g, nonzero in ((np.clip(e + 0.15, 0.05, 0.95), True), (e, False)):
            terms = frozen.remainder("ate", q, g)
            centre = terms.truth + terms.remainder.mean()
            first = np.zeros(8)
            second = np.zeros(8)
            for probability, pair in states:
                for a, w in zip(arms, weight, strict=True):
                    yy = np.where(a == 1, pair[:, 1], pair[:, 0])
                    d = a / g * (yy - q[:, 1]) - (1 - a) / (1 - g) * (yy - q[:, 0])
                    d = d + q[:, 1] - q[:, 0] - centre
                    first += probability * w * d
                    second += probability * w * d**2
            vc = float(np.sum(second - first**2)) / 64
            assert float(np.sum(second)) / 64 == pytest.approx(vc + terms.withheld_variance)
            assert (terms.remainder_spread > 1e-6) is nonzero
            if not nonzero:
                assert terms.withheld_variance == pytest.approx(terms.effect_spread)
        assert terms.effect_spread > 0.0  # a binary effect varies by row

    def test_band_readings_use_un_in_the_bias_and_the_ratio(self) -> None:
        rng = np.random.default_rng(0)
        psi = rng.normal(1.0, 0.2, size=400)
        se = np.full(400, 0.21)
        plain = band_readings(psi, se, 1.0, EquivalenceBands())
        # Zero withheld variance reproduces today's readings bit for bit.
        assert band_readings(psi, se, 1.0, EquivalenceBands(), withheld_variance=0.0) == plain
        u = 0.01
        bias, ratio, _ = band_readings(psi, se, 1.0, EquivalenceBands(), withheld_variance=u)
        sd = float(np.std(psi, ddof=1))
        half = 1.959963984540054 * np.sqrt(sd**2 / 400 + u) / sd
        assert bias.upper - bias.estimate == pytest.approx(half)
        assert plain[1].estimate / ratio.estimate == pytest.approx(np.sqrt(1 + u / sd**2))
        assert plain[1].lower / ratio.lower == pytest.approx(np.sqrt(1 + u / sd**2))

    def test_the_coverage_jitter_moves_each_draw_by_its_own_normal(self) -> None:
        psi = np.linspace(-0.4, 0.4, 40)
        se = np.full(40, 0.2)
        plain = band_readings(psi, se, 0.0, EquivalenceBands())[2]
        jittered = band_readings(
            psi, se, 0.0, EquivalenceBands(), jitter_variance=0.04, jitter_seed=9
        )[2]
        z = np.random.default_rng(9).standard_normal(40)
        hits = np.count_nonzero(np.abs(psi - 0.2 * z) <= 1.959963984540054 * se)
        assert jittered.estimate == hits / 40
        assert jittered.estimate != plain.estimate  # nonzero witness
        with pytest.raises(ValueError, match="jitter_seed"):
            band_readings(psi, se, 0.0, EquivalenceBands(), jitter_variance=0.04)


# ----------------------------------------------------------------------------- T5 draws


class TestDraws:
    def test_a_draw_keeps_the_rows_and_draws_both_arms(self, continuous: Any) -> None:
        frozen = CHEAP.fit(continuous, seed=1)
        data = continuous.data
        drawn = frozen.draw(5)
        assert drawn.n == data.n
        assert np.array_equal(np.asarray(drawn.covariates), np.asarray(data.covariates))
        assert drawn.covariate_names == data.covariate_names
        assert str(drawn.family) == str(data.family)
        arm = np.asarray(drawn.treatment, dtype=float)
        assert set(np.unique(arm)) == {0.0, 1.0}
        outcome = np.asarray(drawn.outcome, dtype=float)
        expected = np.where(arm == 1.0, frozen.unit_means[:, 1], frozen.unit_means[:, 0])
        assert np.allclose(outcome, expected)
        again = frozen.draw(5)
        assert np.array_equal(np.asarray(again.treatment), arm)
        assert not np.array_equal(np.asarray(frozen.draw(6).treatment), arm)

    def test_a_binary_draw_keeps_the_observed_outcome_on_the_real_arm(self, binary: Any) -> None:
        frozen = CHEAP_BINARY.fit(binary, seed=1)
        drawn = frozen.draw(3)
        arm = np.asarray(drawn.treatment, dtype=float)
        real = np.asarray(binary.data.treatment, dtype=float)
        y = np.asarray(binary.data.outcome, dtype=float)
        outcome = np.asarray(drawn.outcome, dtype=float)
        assert set(np.unique(outcome)) <= {0.0, 1.0}
        assert np.array_equal(outcome[arm == real], y[arm == real])

    def test_a_known_mechanism_skips_selection_and_is_carried(self) -> None:
        frame = _frame(200)
        p1 = 1.0 / (1.0 + np.exp(-0.8 * frame["W1"].to_numpy()))
        frame = frame.assign(p0=1.0 - p1, p1=p1)
        fit = _fit(frame, treatment_probabilities={0: "p0", 1: "p1"})
        frozen = CHEAP.fit(fit, seed=1)
        assert frozen.selection.names == ("known mechanism",)
        assert frozen.selection.yours_tied
        assert np.allclose(frozen.propensity, p1)
        assert CHEAP.preparation_fits(fit) == CHEAP.folds * 2
        assert frozen.draw(2).known_treatment is not None


# ------------------------------------------------------------------------ T6 selection


class TestSelection:
    def _data(self) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(4)
        x = rng.normal(size=(400, 2))
        arm = (rng.random(400) < 1.0 / (1.0 + np.exp(-1.5 * x[:, 0]))).astype(int)
        return x, arm

    def test_the_smallest_out_of_fold_loss_is_chosen_with_its_paired_errors(self) -> None:
        x, arm = self._data()
        members = (("main", LogisticRegression()), ("prior", DummyClassifier()))
        e, table = select_propensity(
            x, arm, members, DummyClassifier(), folds=5, seed=2, bounds=(0.01, 0.99)
        )
        assert table.names == ("main", "prior", "yours")
        assert table.chosen == "main" == table.names[int(np.argmin(table.log_loss))]
        splits = law_module._stratified_folds(arm, 5, 2)
        direct = {
            name: law_module._log_loss(arm, out_of_fold(model, x, arm, splits, "classification"))
            for name, model in (*members, ("yours", DummyClassifier()))
        }
        for name, paired in zip(table.names, table.paired_se, strict=True):
            diff = direct[name] - direct["main"]
            assert paired == pytest.approx(np.std(diff, ddof=1) / np.sqrt(400))
        # A prior-only "yours" lies far more than one paired SE behind: not tied.
        assert not table.yours_tied
        assert np.all((e >= 0.01) & (e <= 0.99))

    def test_yours_is_tied_when_chosen_or_within_one_paired_error(self) -> None:
        x, arm = self._data()
        _, chosen = select_propensity(
            x,
            arm,
            (("prior", DummyClassifier()),),
            LogisticRegression(),
            folds=5,
            seed=2,
            bounds=(0.01, 0.99),
        )
        assert chosen.chosen == "yours" and chosen.yours_tied
        _, near = select_propensity(
            x,
            arm,
            (("main", LogisticRegression()),),
            LogisticRegression(C=0.9),
            folds=5,
            seed=2,
            bounds=(0.01, 0.99),
        )
        assert near.yours_tied

    def test_a_given_learner_is_always_chosen_and_yours_still_scored(self, continuous: Any) -> None:
        law = ReassignmentLaw(
            propensity=DummyClassifier(), folds=3, reference_learner=LinearRegression()
        )
        frozen = law.fit(continuous, seed=1)
        assert frozen.selection.chosen == "propensity"
        assert frozen.selection.names == ("propensity", "yours")
        # A prior-only generated propensity is one the fit's logistic model fits, and "yours"
        # scores no worse than it: the bias reading is blind here.
        assert frozen.selection.log_loss[1] < frozen.selection.log_loss[0]
        assert frozen.selection.yours_tied


# ------------------------------------------------------------------------- T7 refusals


def _kind(name: str) -> Any:
    from tests.unit._capability_sweep_support import KINDS

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return KINDS[name].build()


def _refused(result: Any, estimand: str | None = None, **options: Any) -> Any:
    estimand = estimand or next(iter(result.estimates))
    with pytest.raises(CapabilityError) as caught:
        refute(result, estimand=estimand, tests=("reassignment",), **options)
    return caught.value.refusal


class TestRefusals:
    def test_a_non_tmle_fit_is_redirected(self) -> None:
        refusal = _refused(_kind("iptw"))
        assert refusal.reason is RefusalReason.API_REDIRECTION
        assert "TMLE estimators only" in refusal.message()

    def test_a_weighted_fit_is_x82(self) -> None:
        refusal = _refused(_kind("weighted"))
        assert refusal.reason is RefusalReason.IMPLEMENTATION_GAP and refusal.roadmap == "X82"
        assert refusal.condition.startswith(
            "reassignment keeps each row once, and a weighted fit's rows describe a reweighted "
            "law that a reassigned treatment does not follow."
        )

    @pytest.mark.parametrize(
        ("kind", "record"),
        [
            ("tmle_case_control", "CASE_CONTROL_GENERATED_REFUSAL"),
            ("tmle_two_phase", "TWO_PHASE_GENERATED_REFUSAL"),
        ],
    )
    def test_a_sampling_design_meets_its_own_record(self, kind: str, record: str) -> None:
        from cleverly.estimators import two_phase

        fit = _kind(kind)
        refusal = reassignment_refusal(fit, next(iter(fit.estimates)), None, 30, EquivalenceBands())
        assert refusal == getattr(two_phase, record)

    def test_a_replicate_weight_design_meets_the_weighted_fit_text(self) -> None:
        # A replicate design is a weighted fit, and that text names what breaks here. The
        # learner tools themselves run on it, thinning whole PSUs (X130 Part D).
        from cleverly.validation._learner_refusals import learner_tools_refusal
        from tests.unit.test_learner_assessment import _replicate_fit

        fit = _replicate_fit("linearized")
        refusal = reassignment_refusal(fit, "ate", None, 30, EquivalenceBands())
        assert refusal is not None and refusal.reason is RefusalReason.IMPLEMENTATION_GAP
        assert refusal.roadmap == "X82"
        assert refusal.condition.startswith("reassignment keeps each row once")
        tools = learner_tools_refusal(fit, "the reassignment test")
        assert tools is None

    def test_a_result_with_no_identification_metadata_says_so(self, continuous: Any) -> None:
        bare = replace(continuous, parameter_keys={})
        refusal = reassignment_refusal(bare, "ate", None, 30, EquivalenceBands())
        assert refusal is not None and refusal.reason is RefusalReason.INVALID_DECLARATION
        assert "records none. Fit through CausalStudy" in refusal.condition
        assert "[]" not in refusal.condition

    def test_an_arm_smaller_than_the_folds_is_refused(self) -> None:
        frame = _frame(n=60)
        frame.loc[:, "A"] = 0
        frame.loc[:3, "A"] = 1
        fit = _fit(frame)
        refusal = reassignment_refusal(fit, "ate", None, 30, EquivalenceBands())
        assert refusal is not None and refusal.reason is RefusalReason.INVALID_DECLARATION
        assert refusal.condition.startswith(
            "the smaller arm holds 4 row(s), fewer than the 10 folds"
        )

    def test_three_arms_are_refused(self) -> None:
        refusal = _refused(_kind("multi_arm"))
        assert refusal.reason is RefusalReason.IMPLEMENTATION_GAP and refusal.roadmap == "X130"
        assert "more arms need an effect per arm pair and a multinomial selection" in (
            refusal.condition
        )

    @pytest.mark.parametrize(
        ("kind", "structure", "part"),
        [
            ("missing", "a missing outcome", None),
            ("missing_treatment", "a missing treatment", None),
            ("cde", "an intermediate", None),
            ("clustered", "a clustered fit", None),
            ("shift", "a continuous treatment", None),
            ("ltmle", "a longitudinal fit", "C"),
        ],
    )
    def test_a_later_part_names_its_part(self, kind: str, structure: str, part: str | None) -> None:
        refusal = _refused(_kind(kind))
        assert refusal.reason is RefusalReason.IMPLEMENTATION_GAP and refusal.roadmap == "X130"
        owner = f"is X130 Part {part}" if part else "is not built (X130)"
        assert refusal.condition == (
            f"the reassignment law for {structure} {owner}; A3 covers point binary treatments. "
            'Until it ships, the declared-process plasmode (tests=("plasmode",)) runs on this fit.'
        )

    def test_a_count_family_is_refused(self, continuous: Any) -> None:
        data = SimpleNamespace(
            **{
                name: getattr(continuous.data, name)
                for name in (
                    "is_weighted",
                    "has_missing_outcome",
                    "has_missing_treatment",
                    "has_intermediate",
                    "cluster",
                    "arm_codes",
                    "has_arms",
                )
            },
            family="poisson",
        )
        proxy = SimpleNamespace(assessment_family="point", fitted_method="tmle", data=data)
        refusal = reassignment_refusal(proxy, "ate", None, 400, EquivalenceBands())
        assert refusal is not None and refusal.reason is RefusalReason.IMPLEMENTATION_GAP
        assert refusal.condition.startswith(
            "a shift by a reference effect does not keep a count's support; the imputation for "
            "poisson is not built."
        )

    @pytest.mark.parametrize(
        ("estimand", "stratum", "what"),
        [("ey_obs", None, "ey_obs"), ("ate", ("high",), "a stratum of ate")],
    )
    def test_a_target_outside_the_arm_means_is_refused(
        self, continuous: Any, estimand: str, stratum: Any, what: str
    ) -> None:
        from cleverly.study import ParameterKey

        key = ParameterKey(alias="target", estimand=estimand, stratum=stratum)
        proxy = SimpleNamespace(parameter_keys={"target": key}, data=continuous.data)
        refusal = reassignment_target(proxy, "target")
        assert refusal.reason is RefusalReason.IMPLEMENTATION_GAP
        assert refusal.condition.startswith(
            "the reassignment law's withheld variance and remainder are derived for targets "
            "built from the two arm means (the levels, ATE, ATT, ATC, RR and OR); "
            f"{what} changes the treatment law itself or weights it, so its remainder under a "
            "reassigned treatment is not derived, and no pilot reads it."
        )

    def test_a_binary_arm_mean_at_one_is_refused(self) -> None:
        frame = make_binary_outcome(n=200, seed=2)[0]
        frame.loc[frame["A"] == 1, "Y"] = 1
        fit = _fit(frame, outcome_learner=LogisticRegression(max_iter=1000))
        with pytest.raises(CapabilityError) as caught:
            CHEAP_BINARY.fit(fit, seed=1)
        assert caught.value.refusal.reason is RefusalReason.INVALID_DECLARATION
        assert caught.value.refusal.condition.startswith(
            "the binary imputation needs both reference arm means strictly between 0 and 1; "
            "in the declared sample, arm 1"
        )

    def test_a_fitted_effect_on_a_binary_outcome_is_a_gap(self, binary: Any) -> None:
        refusal = _refused(binary, reassignment=replace(CHEAP_BINARY, effect="cate"))
        assert refusal.reason is RefusalReason.IMPLEMENTATION_GAP
        assert refusal.condition.startswith(
            "a fitted effect for a binary outcome needs a coupling of the two potential "
            "outcomes; the fitted couplings tried lost most of the reading's sensitivity, so A3 "
            "imputes binary outcomes with the constant-ratio flip only."
        )

    @pytest.mark.parametrize(
        ("law", "text"),
        [
            (replace(CHEAP, effect=0.5), "effect must be 'constant', 'cate' or 0.0"),
            (replace(CHEAP, effect="linear"), "effect must be 'constant', 'cate' or 0.0"),
            (replace(CHEAP, folds=1), "folds must be at least 2"),
            (replace(CHEAP, propensity=LogisticRegression()), "not both"),
            (replace(CHEAP, library=(("yours", LogisticRegression()),)), "reserved"),
            (replace(CHEAP, library=(("ols", LinearRegression()),)), "cannot predict"),
        ],
    )
    def test_a_malformed_law_is_an_invalid_declaration(
        self, continuous: Any, law: Any, text: str
    ) -> None:
        refusal = _refused(continuous, reassignment=law)
        assert refusal.reason is RefusalReason.INVALID_DECLARATION
        assert text in refusal.condition

    def test_too_few_draws_and_inexact_bands_are_refused(self, continuous: Any) -> None:
        refusal = _refused(continuous, reassignment=CHEAP, n_replicates=5)
        assert "reassignment was asked for 5 draw(s)" in refusal.condition

        class Bands(EquivalenceBands):
            pass

        refusal = _refused(continuous, reassignment=CHEAP, outcome_bands=Bands())
        assert "a subclass of EquivalenceBands is refused" in refusal.condition


# --------------------------------------------------------------- T8 summary and verdicts


def _inside(*_args: Any, **_kwargs: Any) -> tuple[BandReading, ...]:
    return (
        BandReading("bias", 0.0, -0.1, 0.1, (-0.2, 0.2), True),
        BandReading("se_ratio", 1.0, 0.9, 1.1, (0.85, 1.15), True),
        BandReading("coverage", 0.95, 0.92, 0.97, (0.88, 0.99), True),
    )


def _outside(*_args: Any, **_kwargs: Any) -> tuple[BandReading, ...]:
    _, ratio, coverage = _inside()
    return (BandReading("bias", 0.6, 0.35, 0.85, (-0.2, 0.2), False), ratio, coverage)


def _rows_at_ten(families: tuple[str, ...] = ("gaussian", "binomial")) -> tuple[Any, ...]:
    """The pilot's registry rows, widened to the small test fits at ten draws."""
    from cleverly.validation._interpretation import _reassignment_rows

    return tuple(
        replace(
            row,
            scope=replace(
                row.scope,
                replicates=frozenset({10}),
                n_min=0,
                n_max=None,
                covariates_per_row_max=None,
                min_event_count_min=None,
                cross_fitting=None,
            ),
        )
        for row in _reassignment_rows()
        if row.scope.outcome_families <= frozenset(families)
    )


@pytest.fixture
def verdicts(monkeypatch: pytest.MonkeyPatch) -> EquivalenceBands:
    """Reach the verdict path at ten draws: registry rows at R = 10, a threshold of ten."""
    from cleverly.validation import _interpretation

    monkeypatch.setattr(_interpretation, "VERDICT_EVIDENCE", _rows_at_ten())
    monkeypatch.setattr(test_module, "DEFAULT_BAND_REPLICATES", 10)
    return EquivalenceBands()


def _run(result: Any, bands: EquivalenceBands, law: Any = CHEAP, **options: Any) -> Any:
    return refute(
        result,
        tests=options.pop("tests", ("reassignment",)),
        n_replicates=10,
        reassignment=law,
        outcome_bands=bands,
        random_state=3,
        **options,
    )


class TestVerdicts:
    @pytest.mark.parametrize("kind", ["continuous", "binary"])
    def test_passed_is_never_true(
        self,
        kind: str,
        request: pytest.FixtureRequest,
        verdicts: EquivalenceBands,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fit = request.getfixturevalue(kind)
        law = CHEAP if kind == "continuous" else CHEAP_BINARY
        monkeypatch.setattr(test_module, "band_readings", _inside)
        quiet = _run(fit, verdicts, law)["reassignment"]
        assert quiet.passed is None and quiet.fail_only and quiet.rung == "L2"
        assert quiet.verdict == "no_confident_fail"
        assert all(reading.carries_verdict for reading in quiet.readings)
        assert FAIL_ONLY_SENTENCE in quiet.scope_sentence
        monkeypatch.setattr(test_module, "band_readings", _outside)
        loud = _run(fit, verdicts, law)["reassignment"]
        assert loud.passed is False and loud.verdict == "failed"
        assert "The bias lies above its band: a confident fail." in loud.scope_sentence

    def test_a_fit_outside_the_pilots_scope_is_descriptive(
        self, continuous: Any, verdicts: EquivalenceBands, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from cleverly.validation import _interpretation

        monkeypatch.setattr(test_module, "band_readings", _outside)
        monkeypatch.setattr(_interpretation, "VERDICT_EVIDENCE", _rows_at_ten(("binomial",)))
        test = _run(continuous, verdicts)["reassignment"]
        assert test.passed is None and not test.fail_only and test.verdict == "descriptive"
        assert not any(reading.carries_verdict for reading in test.readings)
        assert all(reading.note == "no calibration covers this fit" for reading in test.readings)

    def test_at_ten_draws_the_shipped_registry_gives_no_verdict(self, continuous: Any) -> None:
        test = _run(continuous, EquivalenceBands())["reassignment"]
        assert test.passed is None and not test.fail_only and test.rung == "L0"
        assert test.verdict == "descriptive"
        assert all(reading.note == "no calibration covers this fit" for reading in test.readings)
        assert "repeats" in test.scope_sentence
        text = str(
            refute(
                continuous,
                tests=("reassignment",),
                n_replicates=10,
                reassignment=CHEAP,
                random_state=3,
            ).summary()
        )
        assert FAIL_ONLY_SENTENCE not in text and "no pass or fail" not in text

    def test_a_covered_fit_below_the_bands_minimum_is_withheld(
        self, continuous: Any, verdicts: EquivalenceBands, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(test_module, "DEFAULT_BAND_REPLICATES", 400)
        test = _run(continuous, EquivalenceBands())["reassignment"]
        assert test.passed is None and not test.fail_only and test.rung == "L1"
        assert test.withheld == "10 draws are below the calibrated minimum of 400"

    def test_the_summary_prints_the_fail_only_words(
        self, continuous: Any, verdicts: EquivalenceBands, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(test_module, "band_readings", _inside)
        report = _run(continuous, verdicts)
        summary = report.summary()
        assert summary.reading == FAIL_ONLY_SENTENCE
        assert "no confident fail" in str(summary)
        assert SCOPE_SENTENCE.split(";")[0][:60] in " ".join(str(summary).split())
        labels = dict(report["reassignment"].extras)
        for line in (
            "outcome-only bias (SD)",
            "propensity RMSE",
            "reference effect",
            "withheld variance / draw variance",
            "ideal false-fail rate",
        ):
            assert line in labels

    def test_a_report_of_only_the_fail_only_test_makes_no_pass_statement(
        self, continuous: Any, verdicts: EquivalenceBands, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Review 2, R3: with no test that can pass, no "every test passed" sentence is vacuous.
        from cleverly._summary import vocabulary
        from cleverly.validation._refute_summary import _reading, _reading_open

        monkeypatch.setattr(test_module, "band_readings", _inside)
        report = _run(continuous, verdicts)
        assert _reading_open(report) == ""
        assert _reading(report) == FAIL_ONLY_SENTENCE
        assert vocabulary.REFUTATION_READINGS["passed"] not in str(report.summary())
        monkeypatch.setattr(test_module, "DEFAULT_BAND_REPLICATES", 400)
        withheld = _run(continuous, EquivalenceBands())
        assert _reading_open(withheld) == ""
        assert _reading(withheld) == vocabulary.REFUTATION_READINGS["no_verdict_one"]

    def test_learners_prints_the_fail_only_reading_and_flags_only_a_fail(
        self, continuous: Any, verdicts: EquivalenceBands, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from cleverly.validation import refute as refute_function

        # learners() runs refute at its default bands; give them the ten-draw minimum.
        defaults = refute_function.__wrapped__.__kwdefaults__  # type: ignore[attr-defined]
        monkeypatch.setitem(defaults, "outcome_bands", verdicts)
        monkeypatch.setattr(test_module, "band_readings", _inside)

        def check() -> Any:
            return continuous.diagnostics.learners(
                checks=("reassignment",), n_replicates=10, reassignment=CHEAP, random_state=0
            )["reassignment"]

        quiet = check()
        assert quiet.flagged is None and quiet.status == "ran"
        assert FAIL_ONLY_SENTENCE.rstrip(".") in quiet.reading
        monkeypatch.setattr(test_module, "band_readings", _outside)
        # Another seed, so the assessment cache cannot hand back the first report.
        loud = continuous.diagnostics.learners(
            checks=("reassignment",), n_replicates=10, reassignment=CHEAP, random_state=1
        )["reassignment"]
        assert loud.flagged is True
        assert "a confident fail" in loud.reading

    def test_learners_gives_a_withheld_fail_only_check_its_own_reason(
        self, continuous: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from cleverly.validation import _interpretation

        def reading(seed: int) -> str:
            return continuous.diagnostics.learners(
                checks=("reassignment",), n_replicates=10, reassignment=CHEAP, random_state=seed
            )["reassignment"].reading

        uncovered = reading(5)
        assert uncovered.split(". ", 1)[1].startswith(
            "This check reports a confident fail or nothing, and gives neither here because "
            "no calibration covers this kind of fit."
        )
        monkeypatch.setattr(_interpretation, "VERDICT_EVIDENCE", _rows_at_ten())
        assert (
            reading(6)
            .split(". ", 1)[1]
            .startswith(
                "This check reports a confident fail or nothing, and gives neither here because "
                "10 draws are below the calibrated minimum of 400."
            )
        )
        assert "no pass or fail" not in uncovered

    def test_the_combined_report_gives_a_fail_only_test_its_own_words(
        self, continuous: Any, verdicts: EquivalenceBands, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from cleverly.assessment import AssessmentStatus, _refute_item

        monkeypatch.setattr(test_module, "band_readings", _inside)
        quiet = _refute_item(_run(continuous, verdicts), continuous)
        assert quiet.status is AssessmentStatus.COMPLETED
        assert quiet.detail == (
            "fail-only tests ['reassignment'] found no reading confidently outside its band; "
            "they never report a pass"
        )
        monkeypatch.setattr(test_module, "DEFAULT_BAND_REPLICATES", 400)
        withheld = _refute_item(_run(continuous, EquivalenceBands()), continuous)
        assert withheld.status is AssessmentStatus.COMPLETED
        assert withheld.detail == (
            "the reassignment test reports a confident fail or nothing, and gives neither here "
            "because 10 draws are below the calibrated minimum of 400"
        )
        assert "descriptive" not in quiet.detail + withheld.detail
        monkeypatch.setattr(test_module, "band_readings", _outside)
        monkeypatch.setattr(test_module, "DEFAULT_BAND_REPLICATES", 10)
        loud = _refute_item(_run(continuous, verdicts), continuous)
        assert loud.status is AssessmentStatus.FAILED

    def test_a_mixed_report_is_none_with_its_own_type_error(
        self, continuous: Any, verdicts: EquivalenceBands, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(test_module, "band_readings", _inside)
        report = _run(continuous, verdicts, tests=("dummy_outcome", "reassignment"))
        generated, reassigned = report.tests
        mixed = replace(report, tests=(replace(generated, passed=True, rung="L2"), reassigned))
        assert mixed.passed is None
        with pytest.raises(TypeError) as caught:
            bool(mixed)
        assert str(caught.value) == FAIL_ONLY_TEXT
        failed = replace(mixed, tests=(mixed.tests[0], replace(reassigned, passed=False)))
        assert failed.passed is False and not bool(failed)

    def test_the_blind_note_follows_yours_tied_and_not_the_verdict(
        self, verdicts: EquivalenceBands, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(test_module, "band_readings", _outside)
        tied = _fit(_frame(seed=4))
        blind = _run(tied, verdicts)["reassignment"]
        prior = _fit(_frame(seed=4), treatment_learner=DummyClassifier())
        sighted = _run(prior, verdicts)["reassignment"]
        assert dict(blind.extras)["yours tied"] == 1.0
        assert dict(sighted.extras)["yours tied"] == 0.0
        notes = {reading.name: reading.note for reading in blind.readings}
        assert notes["bias"] == notes["coverage"] == BLIND_NOTE
        assert notes["se_ratio"] == ""
        assert all(reading.note == "" for reading in sighted.readings)
        assert blind.passed is sighted.passed is False

    def test_the_readings_are_wired_to_the_exact_truth(
        self, continuous: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen: dict[str, Any] = {}

        def capture(estimates: Any, errors: Any, truth: float, bands: Any, **kw: Any) -> Any:
            seen.update(estimates=np.asarray(estimates), errors=errors, truth=truth, **kw)
            seen["result"] = band_readings(estimates, errors, truth, bands, **kw)
            return seen["result"]

        monkeypatch.setattr(test_module, "band_readings", capture)
        _run(continuous, EquivalenceBands())
        frozen = CHEAP.fit(continuous, seed=law_seed(3, 6))
        assert seen["truth"] == pytest.approx(frozen.truth("ate"))
        # With the truth replaced by the refits' mean the bias reading is exactly zero, and
        # the reading used the law's truth, not that mean.
        estimates = seen["estimates"]
        centred = band_readings(
            estimates, np.full(estimates.size, 0.1), estimates.mean(), EquivalenceBands()
        )[0]
        assert centred.estimate == 0.0
        assert seen["truth"] != estimates.mean()
        # A continuous unclipped law has a constant effect: no coverage jitter beyond rounding,
        # so the coverage reading is the plain count.
        assert seen["jitter_variance"] < 1e-15
        plain = band_readings(estimates, seen["errors"], seen["truth"], EquivalenceBands())
        assert seen["result"][2].estimate == plain[2].estimate

    def test_the_withheld_variance_reads_each_refits_own_nuisance(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A nonzero witness for U_n's plumbing (review F6): a constant propensity is far from the
        # generated one, so b is not near zero, and an outcome far from zero with a lower q
        # bound of 10 makes a lost unscale visible. The nuisance is recomputed here from each
        # draw by refitting the same linear outcome model and the prior by hand.
        from cleverly.validation.refute import _CHILD_SEED_TAGS

        frame = _frame(seed=4)
        frame["Y"] += 20.0
        fit = _fit(frame, treatment_learner=DummyClassifier(), q_bounds=(10.0, 40.0))
        seen: dict[str, Any] = {}
        samples: list[Any] = []
        draw = FrozenReassignment.draw

        def recording(self: Any, seed: int) -> Any:
            samples.append(draw(self, seed))
            return samples[-1]

        def capture(estimates: Any, errors: Any, truth: float, bands: Any, **kw: Any) -> Any:
            seen.update(kw)
            return band_readings(estimates, errors, truth, bands, **kw)

        monkeypatch.setattr(FrozenReassignment, "draw", recording)
        monkeypatch.setattr(test_module, "band_readings", capture)
        _run(fit, EquivalenceBands())
        assert len(samples) == 10
        frozen = CHEAP.fit(fit, seed=law_seed(3, _CHILD_SEED_TAGS["reassignment"]))
        low, high = frozen.g_bounds
        g_rows, q_rows = [], []
        for sample in samples:
            arm = (np.asarray(sample.treatment, dtype=float) == frozen.arm_codes[1]).astype(float)
            x = np.column_stack([arm, np.asarray(sample.covariates, dtype=float)])
            model = LinearRegression().fit(x, np.asarray(sample.outcome, dtype=float))
            q_rows.append(
                [model.predict(np.column_stack([np.full_like(arm, a), x[:, 1:]])) for a in (0, 1)]
            )
            g_rows.append(np.full(arm.size, np.clip(arm.mean(), low, high)))
        g_bar = np.mean(g_rows, axis=0)
        q_bar = np.mean(q_rows, axis=0).T
        terms = frozen.remainder("ate", q_bar, g_bar)
        assert seen["withheld_variance"] == pytest.approx(terms.withheld_variance, rel=1e-6)
        assert terms.remainder_spread > 0.01 * terms.withheld_variance
        # Deliberate mutations: swapped arms and a lost lower bound each move U_n.
        for wrong in (q_bar[:, ::-1], q_bar - 10.0):
            moved = frozen.remainder("ate", wrong, g_bar).withheld_variance
            assert moved != pytest.approx(terms.withheld_variance, rel=1e-3)

    def test_a_binary_law_jitters_its_coverage(
        self, binary: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen: dict[str, Any] = {}

        def capture(estimates: Any, errors: Any, truth: float, bands: Any, **kw: Any) -> Any:
            seen.update(kw)
            return band_readings(estimates, errors, truth, bands, **kw)

        monkeypatch.setattr(test_module, "band_readings", capture)
        _run(binary, EquivalenceBands(), CHEAP_BINARY)
        assert seen["jitter_variance"] > 0.0 and seen["jitter_seed"] is not None


class TestRates:
    def test_the_ideal_false_fail_rate_is_tiny_at_400_draws(self) -> None:
        rate = ideal_false_fail_rate(
            {"bias", "se_ratio", "coverage"}, 400, 0.05, EquivalenceBands()
        )
        assert 0.0 <= rate < 0.001

    def test_it_grows_at_few_draws_and_counts_only_carrying_readings(self) -> None:
        bands = EquivalenceBands()
        assert ideal_false_fail_rate(set(), 400, 0.0, bands) == 0.0
        few = ideal_false_fail_rate({"coverage"}, 20, 0.0, bands)
        assert few > ideal_false_fail_rate({"coverage"}, 400, 0.0, bands)


class TestPlumbing:
    def test_planned_refits_count_the_draws_and_the_law(self, continuous: Any) -> None:
        plan = planned_refits(continuous, tests=("reassignment",), reassignment=CHEAP)
        test = plan.tests[0]
        assert test.draws == 400
        # One library member plus "yours", K fits each, and the reference's 2 K.
        assert test.preparation == CHEAP.folds * (1 + 1 + 2) == 12
        default = planned_refits(continuous, tests=("reassignment",), n_replicates=50)
        assert default.tests[0].preparation == 10 * (4 + 1 + 2)

    def test_a_checkpoint_resumes_the_same_report(self, continuous: Any, tmp_path: Any) -> None:
        def run() -> Any:
            return refute(
                continuous,
                tests=("reassignment",),
                n_replicates=10,
                reassignment=CHEAP,
                random_state=3,
                checkpoint=RefutationCheckpoint(tmp_path),
            )["reassignment"]

        first = run()
        second = run()
        assert first.values == second.values
        assert first.extras == second.extras
        assert all(record.nuisance is None for record in first.records)

    def test_the_remainder_terms_split_the_withheld_variance(self) -> None:
        terms = RemainderTerms(0.0, np.array([1.0, -1.0]), np.array([0.5, 0.0]))
        cross = 2 * float(np.sum(terms.effect * (terms.remainder - 0.25))) / 4
        assert terms.withheld_variance == pytest.approx(
            terms.effect_spread + terms.remainder_spread + cross
        )
        assert terms.jitter_variance == pytest.approx(max(0.0, terms.effect_spread + cross))

    def test_an_unrecorded_bound_clips_at_the_plasmode_default(self) -> None:
        proxy = SimpleNamespace(config=SimpleNamespace(g_bounds=None))
        assert law_module._g_bounds(proxy) == PLASMODE_G_BOUNDS


class TestExpansionBound:
    """X173-F5: the default pairwise and spline members are skipped when they would not fit."""

    def test_the_release_scale_shape_skips_pairwise_and_spline(self) -> None:
        # R0: 100,000 rows and 355 encoded columns, ten folds. The bound is 4 x 284 MB = 1.14 GB;
        # pairwise needs about 68 GB and the splines about 3.6 GB, so both are skipped.
        skipped = law_module.skipped_members(100_000, 355, 10)
        assert set(skipped) == {"pairwise", "spline"}
        assert skipped["pairwise"] == (
            "skipped: 63,190 interaction columns for 90,000 training rows"
        )
        assert skipped["spline"] == "skipped: 2,485 spline columns for 90,000 training rows"
        names = [name for name, _ in ReassignmentLaw().candidates(0, 100_000, 355)]
        assert names == ["main", "hgb"]

    def test_the_registered_scope_keeps_every_member(self) -> None:
        # The X130 A3 rows: at most 4,000 rows and six covariates (numeric, so the mechanism
        # has no more encoded columns than covariates). Every verdict-bearing fit keeps the
        # whole default library the study ran.
        from cleverly.validation._interpretation import VERDICT_EVIDENCE

        rows = [row for row in VERDICT_EVIDENCE if row.instrument == "reassignment"]
        assert rows
        for row in rows:
            n = row.scope.n_max
            k = round(row.scope.covariates_per_row_max * n)
            assert k <= 6
            assert law_module.skipped_members(n, k, ReassignmentLaw().folds) == {}

    def test_a_library_you_pass_is_never_trimmed(self) -> None:
        assert CHEAP.skipped(100_000, 355) == {}
        assert [name for name, _ in CHEAP.candidates(0, 100_000, 355)] == ["main"]

    def test_a_forced_skip_is_named_counted_and_printed(
        self, continuous: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(law_module, "EXPANSION_FLOOR_BYTES", 0)
        monkeypatch.setattr(law_module, "_EXPANSION_DESIGN_MULTIPLE", 0)
        law = ReassignmentLaw(folds=3, reference_learner=LinearRegression())
        frozen = law.fit(continuous, seed=1)
        assert dict(frozen.selection.skipped).keys() == {"pairwise", "spline"}
        assert "pairwise" not in frozen.selection.names
        assert "spline" not in frozen.selection.names
        members = len(law.members(0)) - 2
        assert law.preparation_fits(continuous) == 3 * (members + 1 + 2)
        plan = planned_refits(continuous, tests=("reassignment",), reassignment=law)
        test = plan.tests[0]
        assert test.preparation == law.preparation_fits(continuous)
        assert any("drops its default 'pairwise' member" in note for note in test.notes)
        report = refute(
            continuous,
            tests=("reassignment",),
            n_replicates=10,
            reassignment=law,
            random_state=3,
        )["reassignment"]
        assert "The selection skipped its default pairwise member" in report.scope_sentence
        assert "The selection skipped its default spline member" in report.scope_sentence

    def test_mutation_without_the_bound_the_members_come_back(
        self, continuous: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The deliberate-mutation control: with the bound disabled, the R0 shape keeps the
        # pairwise member that ran out of memory there, so the first test above would fail.
        monkeypatch.setattr(law_module, "skipped_members", lambda *_args: {})
        names = [name for name, _ in ReassignmentLaw().candidates(0, 100_000, 355)]
        assert "pairwise" in names and "spline" in names

    def test_a_large_expansion_in_your_library_gets_a_note(self, continuous: Any) -> None:
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import PolynomialFeatures

        law = replace(
            CHEAP,
            library=(
                ("main", LogisticRegression(max_iter=1000)),
                ("cubic", make_pipeline(PolynomialFeatures(3), LogisticRegression())),
            ),
        )
        assert law.preparation_notes(continuous) == ()
        note = law_module._user_expansion_note("cubic", law.library[1][1], 100_000, 355, 10)
        assert note is not None and "'cubic' expands 355 columns" in note
        assert law_module._user_expansion_note("main", law.library[0][1], 100_000, 355, 10) is None


class TestExpansionBoundary:
    """Witnesses on both sides of each member's threshold, so the peak factors are pinned."""

    @staticmethod
    def _rows_at(threshold_bytes_per_cell: float, k: int) -> int:
        # With ten folds a member is skipped when 0.9 n x columns x 8 x peak > 2**30.
        return int(2**30 / (0.9 * threshold_bytes_per_cell * k))

    def test_spline_is_kept_below_and_skipped_above_its_threshold(self) -> None:
        k = 50
        per_cell = law_module._expanded_columns("spline", k) / k * 8 * 2.0
        n = self._rows_at(per_cell, k)
        assert "spline" not in law_module.skipped_members(n - 20, k, 10)
        assert "spline" in law_module.skipped_members(n + 20, k, 10)

    def test_pairwise_is_kept_below_and_skipped_above_its_threshold(self) -> None:
        k = 20
        per_cell = law_module._expanded_columns("pairwise", k) / k * 8 * 1.5
        n = self._rows_at(per_cell, k)
        assert "pairwise" not in law_module.skipped_members(n - 20, k, 10)
        assert "pairwise" in law_module.skipped_members(n + 20, k, 10)

    def test_four_designs_raise_the_budget_above_the_floor(self) -> None:
        # Pairwise on 2 columns has 3 expanded columns: 0.9 n x 3 x 8 x 1.5 = 32.4 n bytes,
        # against four designs of 64 n bytes, so the design term keeps it at any size.
        assert law_module.skipped_members(50_000_000, 2, 10) == {"spline": _spline_reason(2)}


def _spline_reason(k: int) -> str:
    rows = 50_000_000 - 50_000_000 // 10
    return f"skipped: {7 * k:,} spline columns for {rows:,} training rows"
