"""The derived arm leverage factor, its count floor and its degrees-of-freedom cap (X151-F5 0.2.12).

The plans repository's ``rows/X151/fixes/F5/v0212/plan.md``, sections 4.2, 4.3 and 5.2, states
each check. For an arm with clever covariate ``h`` and observation weights ``w`` the fluctuation
gives row ``i`` the leverage mass ``l_i = w_i h_i^2 / S`` and the variance share
``q_i = w_i^2 h_i^2 / T``; ``A = sum l q``, ``B = sum l^2`` and ``c_S = 1 / sum q^2``. The factor
is ``(1 + (1 + b) B) / (1 - 2A + B)``: ``b = -1`` is the unbiased level of the plug-in variance,
exact in expectation, and ``b = 0`` the delete-one jackknife to first order. Each term below can
vanish at a convenient value (unit weights, one arm, an unbinding cap, no cluster), so each check
reads a design where it does not, beside the wrong reading it must differ from.
"""

from __future__ import annotations

import dataclasses
import math
import sys
import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.linear_model import LogisticRegression

from cleverly._inference_status import ARM_LEVERAGE_ALLOWANCE, SPARSE_ARM_STATUS
from cleverly._summary._estimates import estimates_table
from cleverly.estimators import TMLE, _arm_leverage
from cleverly.estimators._arm_leverage import (
    ArmCount,
    cluster_arm_allowance,
    is_weighted,
    with_arm_leverage,
)
from cleverly.fluctuation.iterative import InitialFit, solve_fluctuation
from cleverly.fluctuation.submodel import mean_submodel
from cleverly.inference import cluster as cluster_module
from cleverly.inference import influence, make_estimate
from cleverly.inference._summaries import estimate_reference_text
from cleverly.inference.influence import (
    ArmLeverage,
    LeverageCorrection,
    ParameterEstimate,
    apply_leverage,
    arm_leverage,
)
from tests.conftest import FAST_KWARGS

TMLE_MODULE = sys.modules[TMLE.__module__]
KAPPA = (stats.norm.ppf(0.975) ** 2 + 1.0) / 2.0


@pytest.fixture(autouse=True)
def _derived_factor(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every check here reads the derived factor, which ships off until step 5e of the 0.2.12
    selection: switch it on explicitly (a test that reads the first-order form switches it off)."""
    monkeypatch.setattr(_arm_leverage, "ARM_LEVERAGE_EXACT", True)


def _design(seed: int, n: int, log_sd: float) -> tuple[np.ndarray, np.ndarray]:
    """Review 2's ``m2b.py`` designs: ``h = 1 / g`` with ``g`` beta(0.8, 5) clipped at 0.02, and
    log-normal weights independent of ``h``, normalised to mean 1."""
    rng = np.random.default_rng(seed)
    g = np.clip(rng.beta(0.8, 5.0, n), 0.02, 1.0)
    w = np.exp(log_sd * rng.normal(size=n))
    return 1.0 / g, w / w.mean()


#: The moderate design (A 0.0282, B 0.0175) and the heavy one (A 0.347, B 0.216). The heavy
#: design sits above the count floor (``1 - 2A + B = 0.52``): a design with ``A`` near 0.36 and
#: ``1 - 2A + B < 1/2`` is labelled and held, so it cannot witness the unbiased level.
MODERATE = _design(3, 400, 1.2)
HEAVY = _design(28, 120, 1.8)


def _traces(h: np.ndarray, w: np.ndarray) -> dict[str, float]:
    """Exact homoskedastic expectations of the weighted one-parameter fluctuation, by traces.

    ``eps = sum w h e / S``; the residuals are ``P e``. ``E[HC0]``, ``E[HC3]``, the delete-one
    refit jackknife ``E[JK]`` and ``Var(eps)`` carry no sampling error (review 2, ``m2b.py``).
    """
    n = h.size
    s, t = np.sum(w * h**2), np.sum(w**2 * h**2)
    a = w * h / s
    p = np.eye(n) - np.outer(h, a)
    c0 = w**2 * h**2 / s**2
    ell = w * h**2 / s
    hc0 = float(np.sum(c0 * np.sum(p**2, axis=1)))
    hc3 = float(np.sum(c0 / (1.0 - ell) ** 2 * np.sum(p**2, axis=1)))
    refit = np.outer(1.0 / (s - w * h**2), w * h)
    np.fill_diagonal(refit, 0.0)
    jk = float((n - 1) / n * np.sum((refit - refit.mean(axis=0)) ** 2))
    return {
        "A": float(np.sum(w**3 * h**4) / (s * t)),
        "B": float(np.sum(w**2 * h**4) / s**2),
        "hc3": hc3 / hc0,
        "jk": jk / hc0,
        "truth": float(np.sum(a**2)) / hc0,
    }


# ---------------------------------------------------------------------------- C2, exact


def test_the_pieces_are_the_traces_a_and_b_and_the_kish_count_of_w_h() -> None:
    h, w = MODERATE
    arm = arm_leverage(h, w)
    exact = _traces(h, w)
    assert arm.leverage == pytest.approx(exact["A"], rel=1e-12)
    assert arm.leverage_square == pytest.approx(exact["B"], rel=1e-12)
    assert arm.leverage == pytest.approx(0.0282, abs=5e-5)
    assert arm.leverage_square == pytest.approx(0.0175, abs=5e-5)
    # c_S is the Kish count of w h, the count today's factor reads on a weighted fit.
    assert arm.count == pytest.approx(influence.arm_variance_share(w * h), rel=1e-12)
    # Unit weights: A = B = 1 / c_S.
    unit = arm_leverage(h)
    assert unit.leverage == pytest.approx(1.0 / unit.count, rel=1e-12)
    assert unit.leverage_square == pytest.approx(1.0 / unit.count, rel=1e-12)


def test_the_jackknife_level_matches_hc3_and_the_refit_jackknife_in_expectation() -> None:
    """b = 0 within 0.005 of E[HC3]/E[HC0] (gap 0.0001) and E[JK]/E[HC0] (gap 0.0027); the two
    first-order mutations (``1 + 2/vs(h)``, ``1 + 2(2A - B)``) miss by at least 0.019."""
    h, w = MODERATE
    exact = _traces(h, w)
    factor = arm_leverage(h, w).factor(0.0)
    assert abs(factor - exact["hc3"]) < 0.005
    assert abs(factor - exact["jk"]) < 0.005
    assert abs(factor - exact["hc3"]) < 2e-4
    big_a, big_b = exact["A"], exact["B"]
    mutations = {
        "1 + 2/vs(h), w ignored": 1.0 + 2.0 / influence.arm_variance_share(h),
        "1 + 2(2A - B)": 1.0 + 2.0 * (2.0 * big_a - big_b),
        "1 + 2/c_S, today's weighted count": 1.0 + 2.0 / arm_leverage(h, w).count,
    }
    for reading, value in mutations.items():
        assert abs(value - exact["hc3"]) >= 0.019, reading
        assert abs(value - exact["jk"]) >= 0.019, reading


@pytest.mark.parametrize("design", [MODERATE, HEAVY], ids=["moderate", "heavy"])
def test_the_unbiased_level_is_exact_at_any_weights(design: tuple[np.ndarray, np.ndarray]) -> None:
    """b = -1 equals Var(eps)/E[HC0] to 1e-10; at heavy weights a first-order 1 + 2A - B misses
    by about 0.44."""
    h, w = design
    exact = _traces(h, w)
    arm = arm_leverage(h, w)
    assert arm.factor(-1.0) == pytest.approx(exact["truth"], abs=1e-10)
    if design is HEAVY:
        assert 0.33 < arm.leverage < 0.40
        assert not arm.concentrated
        first_order = 1.0 + 2.0 * arm.leverage - arm.leverage_square
        assert exact["truth"] - first_order > 0.4


def test_the_librarys_weighted_fluctuation_refits_give_the_jackknife_ratio() -> None:
    """The library's linear fluctuation, refitted with each row deleted, on the moderate design.

    The delete-one refits of the library's weighted least-squares fluctuation equal the closed
    form ``sum_{j != i} w h e / sum_{j != i} w h^2`` on every row of three draws (a fluctuation
    that ignored the weights, or was not refitted on deletion, fails here). The ratio of means
    of that jackknife to HC0 over 2,000 noise draws then reads E[JK]/E[HC0] = 1.0560 within
    0.001, five Monte Carlo SEs, and the library's b = 0 factor within 0.005 of it (an
    unweighted A or B fails that).
    """
    h, w = MODERATE
    n = h.size
    treatment = np.ones(n)
    g = 1.0 / h
    submodel = mean_submodel(treatment, np.column_stack([1.0 - g, g]), arms=(0.0, 1.0))
    initial = InitialFit(np.full(n, 0.5), {0.0: np.full(n, 0.5), 1.0: np.full(n, 0.5)})
    rng = np.random.default_rng(11)
    s_full = np.sum(w * h**2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(3):
            y = 0.5 + 0.01 * rng.normal(size=n)
            e = y - 0.5
            library = np.empty(n)
            for i in range(n):
                keep = np.ones(n, dtype=bool)
                keep[i] = False
                fit = solve_fluctuation(y, initial, submodel, w, keep, kind="linear", warn=False)
                library[i] = fit.epsilon[1]
            closed = (np.sum(w * h * e) - w * h * e) / (s_full - w * h**2)
            np.testing.assert_allclose(library, closed, rtol=1e-9, atol=1e-15)
            full = solve_fluctuation(y, initial, submodel, w, kind="linear", warn=False)
            assert full.epsilon[1] == pytest.approx(np.sum(w * h * e) / s_full, rel=1e-9)
    noise = rng.normal(size=(2000, n))
    totals = noise @ (w * h)
    refits = (totals[:, None] - noise * (w * h)) / (s_full - w * h**2)
    jk = (n - 1) / n * np.sum((refits - refits.mean(axis=1, keepdims=True)) ** 2, axis=1)
    residual = noise - np.outer(totals / s_full, h)
    hc0 = np.sum((w * h / s_full) ** 2 * residual**2, axis=1)
    ratio = float(jk.mean() / hc0.mean())
    assert ratio == pytest.approx(_traces(h, w)["jk"], abs=0.001)
    assert ratio == pytest.approx(1.0560, abs=0.001)
    assert abs(arm_leverage(h, w).factor(0.0) - ratio) < 0.005
    unweighted_a = 1.0 / influence.arm_variance_share(h)
    mutated = (1.0 + unweighted_a) / (1.0 - 2.0 * unweighted_a + unweighted_a)
    assert abs(mutated - ratio) > 0.01


# ---------------------------------------------------------------------------- the count floor


def _estimate(name: str = "ey1", n: int = 40) -> ParameterEstimate:
    t = np.arange(n, dtype=float)
    curve = np.sin(1.3 * t) + 0.2 * np.cos(0.7 * t)
    return make_estimate(name, 0.4, curve - curve.mean(), n=n, rule_widened=False)


def _count(*arms: ArmLeverage, label: float = 60.0, **fields: Any) -> ArmCount:
    factor = min(arm.count for arm in arms)
    return ArmCount(factor, label, factor, False, tuple(arms), **fields)


def _run(
    name: str, count: ArmCount, estimate: ParameterEstimate | None = None
) -> ParameterEstimate:
    return with_arm_leverage(
        {name: estimate or _estimate(name)}, [{name: count}], cross_fit=True, classification=None
    )[name]


def test_the_count_floor_labels_a_concentrated_arm_and_holds_its_factor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """c = 2.5 takes (c + 1)/(c - 1); c = 1.5 is labelled at m = 3 + b and df = 1, where a factor
    without the floor reads (1.5 + 1)/0.5 = 5."""
    b = ARM_LEVERAGE_ALLOWANCE
    above = _run("ey1", _count(ArmLeverage.unit(2.5)))
    assert above.leverage is not None and not above.leverage.concentrated
    assert above.leverage.multiplier == pytest.approx((2.5 + 1.0 + b) / 1.5, rel=1e-12)
    below = _run("ey1", _count(ArmLeverage.unit(1.5)))
    assert below.leverage is not None and below.leverage.concentrated
    assert below.inference == SPARSE_ARM_STATUS
    assert below.leverage.multiplier == pytest.approx(3.0 + b, rel=1e-12)
    assert below.leverage.df == 1.0
    assert below.variance == pytest.approx(_estimate().variance * (3.0 + b), rel=1e-12)
    held = below.variance
    monkeypatch.setattr(influence, "ARM_LEVERAGE_COUNT_FLOOR", math.inf)
    dropped = _run("ey1", _count(ArmLeverage.unit(1.5)))
    assert dropped.leverage is not None
    assert dropped.leverage.multiplier == pytest.approx(5.0 + b, rel=1e-12)
    assert not math.isclose(dropped.variance, held)


def test_the_concentration_note_prints_the_count_of_the_most_concentrated_arm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A contrast of an arm at c = 1.09 and one at 60 prints 1.09, on the scale of the floor of 2.
    The reciprocal of ``1 - 2A + B`` is 12.1 for the first arm and 1.02 for the second."""
    notes: list[str] = []
    labelled = _arm_leverage._labelled

    def spy(estimate: Any, classification: Any, note: str, *, completed: bool = False) -> Any:
        notes.append(note)
        return labelled(estimate, classification, note, completed=completed)

    monkeypatch.setattr(_arm_leverage, "_labelled", spy)
    thin = dataclasses.replace(ArmLeverage.unit(1.09), residual=1.0)
    dense = dataclasses.replace(ArmLeverage.unit(60.0), residual=1.0, gradient=-1.0)
    contrast = _run("ate", _count(thin, dense))
    assert contrast.inference == SPARSE_ARM_STATUS
    # A weighted arm past the floor (1 - 2A + B < 1/2) prints a count under 2 too.
    heavy = _concentrated_weighted_arm()
    weighted = _run("ey1", _count(heavy))
    assert weighted.inference == SPARSE_ARM_STATUS
    assert notes == [
        _arm_leverage.CONCENTRATED_LEVERAGE_NOTE.format(count=f"{count:.2f}", floor="2")
        for count in (1.09, 1.0 / (2.0 * heavy.leverage - heavy.leverage_square))
    ]


def _concentrated_weighted_arm() -> ArmLeverage:
    """One row of weight 10 beside 12 of weight 1. The heavy row holds 0.89 of the variance share
    and 0.45 of the leverage, with ``1 - 2A + B`` = 0.41 and ``c_S`` = 1.25."""
    return arm_leverage(np.ones(13), np.r_[10.0, np.ones(12)])


def test_a_concentrated_arm_has_a_satterthwaite_count_under_two() -> None:
    """``1 - 2A + B = 1 - 1/c_S + sum((l - q)^2)``, so the floor of 1/2 implies ``c_S < 2`` and one
    row or cluster with more than half the variance share. The converse fails at unequal weights,
    and the leverage of that row can be under half."""
    rng = np.random.default_rng(20261222)
    concentrated = converse_fails = 0
    for _ in range(2_000):
        size = int(rng.integers(2, 12))
        h, w = np.exp(rng.normal(0.0, 1.5, (2, size)))
        groups = rng.integers(0, size, size) if rng.random() < 0.5 else np.arange(size)
        mass = np.bincount(groups, weights=w * h**2) / np.sum(w * h**2)
        share = np.bincount(groups, weights=(w * h) ** 2) / np.sum((w * h) ** 2)
        arm = arm_leverage(h, w, groups)
        pieces = 1.0 - 2.0 * arm.leverage + arm.leverage_square
        gap = float(np.sum((mass - share) ** 2))
        assert pieces == pytest.approx(1.0 - 1.0 / arm.count + gap, abs=1e-12)
        if arm.concentrated:
            concentrated += 1
            assert arm.count < 2.0
            assert share.max() > 0.5
        elif arm.count < 2.0:
            converse_fails += 1
    assert concentrated > 100
    assert converse_fails > 0
    heavy = _concentrated_weighted_arm()
    assert heavy.concentrated
    assert heavy.leverage == pytest.approx((10.0 * 100.0 + 12.0) / (22.0 * 112.0), rel=1e-12)


def test_a_concentrated_weighted_arm_holds_its_clustered_term_at_two() -> None:
    """The whole factor of a concentrated arm, clustered term included, is held at c = 2 (review 1,
    m1). Reading the term over the arm's own c_S = 1.25 instead gives 3 + b + term/1.25 and
    fails."""
    b, term = ARM_LEVERAGE_ALLOWANCE, KAPPA
    arm = dataclasses.replace(_concentrated_weighted_arm(), cluster_term=term)
    assert arm.concentrated
    assert arm.count == pytest.approx(1.25, abs=0.01)
    assert arm.factor(b) == pytest.approx(3.0 + b + term / 2.0, rel=1e-12)
    assert not math.isclose(arm.factor(b), 3.0 + b + term / arm.count, rel_tol=1e-6)


# ---------------------------------------------------------------------------- the df cap


def test_the_df_cap_reads_the_satterthwaite_count_in_its_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A weighted fit with c_S about 10 and c_lab 60 reads t(c_S - 1); a mutation reading
    c_lab - 1 differs. Under ``"weighted"`` an unweighted fit keeps t(c_lab - 1); under
    ``"every"`` a clustered unweighted fit reads t(min(c_lab, c_S) - 1)."""
    arm = replace_count(ArmLeverage.unit(10.2), rows=60.0)
    weighted = _run("ey1", _count(arm, label=60.0, weighted=True))
    assert weighted.leverage is not None
    assert weighted.leverage.cap_count == pytest.approx(10.2)
    assert weighted.effective_df == pytest.approx(9.2)
    assert weighted.effective_df != max(60.0 - 1.0, 5.0)
    unweighted = _run("ey1", _count(arm, label=60.0, weighted=False))
    assert unweighted.leverage is not None and unweighted.leverage.cap_count is None
    assert unweighted.effective_df == pytest.approx(59.0)
    monkeypatch.setattr(_arm_leverage, "ARM_DF_CAP_SCOPE", "every")
    every = _run("ey1", _count(arm, label=60.0, weighted=False))
    assert every.effective_df == pytest.approx(9.2)
    monkeypatch.setattr(_arm_leverage, "ARM_DF_CAP_SCOPE", "rows")
    with pytest.raises(ValueError, match="scope"):
        _run("ey1", _count(arm, label=60.0))


def replace_count(arm: ArmLeverage, **fields: Any) -> ArmLeverage:
    from dataclasses import replace

    return replace(arm, **fields)


def test_one_t_penalty_inside_the_cap_scope(monkeypatch: pytest.MonkeyPatch) -> None:
    """On a weighted clustered fit with the df capped at c_S - 1, the clustered term is K1, which
    is 0 there, under each shape; a mutation adding K0's kappa / c_S fails."""
    arm = replace_count(ArmLeverage.unit(8.0), rows=60.0)
    count = ArmCount(8.0, 60.0, 60.0, True, (arm,), True)
    expected = (8.0 + 1.0 + ARM_LEVERAGE_ALLOWANCE) / 7.0
    # A nonzero kappa (the shipped one is 0, the 0.2.12 selection), so the shapes can differ.
    monkeypatch.setattr(_arm_leverage, "CLUSTER_ARM_ALLOWANCE", KAPPA)
    for shape in ("bracket", "transfer", "reference"):
        monkeypatch.setattr(_arm_leverage, "CLUSTER_ARM_SHAPE", shape)
        out = _run("ey1", count)
        assert out.leverage is not None
        assert out.leverage.arms[0].cluster_term == 0.0, shape
        assert out.leverage.multiplier == pytest.approx(expected, rel=1e-12), shape
        assert out.leverage.multiplier != pytest.approx(expected + KAPPA / 8.0, rel=1e-6)
    # Outside the scope (unweighted) the bracket keeps kappa / c_S.
    monkeypatch.setattr(_arm_leverage, "CLUSTER_ARM_SHAPE", "bracket")
    out = _run("ey1", count._replace(weighted=False))
    assert out.leverage is not None
    assert out.leverage.multiplier == pytest.approx(expected + KAPPA / 8.0, rel=1e-12)


def _weights_fit(weights: Any) -> Any:
    rng = np.random.default_rng(5)
    n = 300
    x = rng.normal(size=n)
    p1 = np.clip(1.0 / (1.0 + np.exp(-(-1.8 + 1.5 * x))), 0.05, 0.95)
    a = rng.binomial(1, p1)
    frame = pd.DataFrame({"x": x, "a": a, "y": rng.binomial(1, 0.3 + 0.3 * a), "p1": p1})
    frame["p0"] = 1.0 - frame["p1"]
    options: dict[str, Any] = {}
    if weights is not None:
        frame["w"] = weights
        options.update(weights="w", mechanism_law="target")
    estimator = TMLE(
        **{**FAST_KWARGS, "estimands": ("ey1", "ey0", "ate", "att"), "g_bounds": (0.01, 0.99)}
    )
    return estimator.fit(
        frame,
        outcome="y",
        treatment="a",
        covariates=["x"],
        treatment_probabilities={1: "p1", 0: "p0"},
        **options,
    ).single()


@pytest.mark.parametrize("scope", ["weighted", "every"])
def test_constant_weights_read_as_unweighted(monkeypatch: pytest.MonkeyPatch, scope: str) -> None:
    monkeypatch.setattr(_arm_leverage, "ARM_DF_CAP_SCOPE", scope)
    plain = _weights_fit(None)
    for value in (1.0, 3.0):
        fitted = _weights_fit(np.full(300, value))
        for name, estimate in plain.estimates.items():
            other = fitted.estimates[name]
            np.testing.assert_allclose(other.ci, estimate.ci, rtol=1e-12, atol=1e-12)
            assert other.inference == estimate.inference, name
    assert not is_weighted(np.full(5, 3.0))
    assert is_weighted(np.array([1.0, 1.0 + 1e-9]))


# ---------------------------------------------------------------------------- C3


def test_a_contrast_combines_its_arms_by_their_residual_shares() -> None:
    sparse = ArmLeverage(0.1, 0.08, 9.0, 4.0, gradient=1.0)
    dense = ArmLeverage(0.01, 0.009, 100.0, 1.0, gradient=-1.0)
    b = ARM_LEVERAGE_ALLOWANCE
    one = LeverageCorrection(9.0, 9.0, b, exact=True, arms=(sparse,))
    assert one.shares == (1.0,)
    assert one.multiplier == pytest.approx(sparse.factor(b), rel=1e-14)
    both = LeverageCorrection(9.0, 9.0, b, exact=True, arms=(sparse, dense))
    assert both.shares == pytest.approx((0.8, 0.2))
    assert dense.factor(b) < both.multiplier < sparse.factor(b)
    assert both.multiplier == pytest.approx(
        1.0 + 0.8 * (sparse.factor(b) - 1.0) + 0.2 * (dense.factor(b) - 1.0), rel=1e-14
    )
    swapped = LeverageCorrection(
        9.0,
        9.0,
        b,
        exact=True,
        arms=(replace_count(sparse, residual=1.0), replace_count(dense, residual=4.0)),
    )
    assert not math.isclose(swapped.multiplier, both.multiplier, rel_tol=1e-6)
    # A log risk ratio weighs each arm by gamma_a = 1 / mu_a.
    rr = LeverageCorrection(
        9.0,
        9.0,
        b,
        exact=True,
        arms=(replace_count(sparse, gradient=1 / 0.1), replace_count(dense, gradient=-1 / 0.5)),
    )
    assert rr.shares[0] == pytest.approx(100 * 4.0 / (100 * 4.0 + 4 * 1.0))


@pytest.fixture(scope="module")
def weighted_att() -> tuple[Any, dict[str, Any]]:
    seen: dict[str, Any] = {}
    original = TMLE_MODULE.arm_counts

    def recording(nuisance: Any, data: Any, config: Any, reference: Any, **options: Any) -> Any:
        seen.update(nuisance=nuisance, data=data, targeted=options.get("targeted"))
        return original(nuisance, data, config, reference, **options)

    rng = np.random.default_rng(9)
    n = 400
    x = rng.normal(size=n)
    p1 = np.clip(1.0 / (1.0 + np.exp(-(1.6 + 1.2 * x))), 0.05, 0.97)
    a = rng.binomial(1, p1)
    frame = pd.DataFrame(
        {"x": x, "a": a, "y": rng.binomial(1, 0.3 + 0.2 * a), "p1": p1, "w": rng.uniform(0.3, 3, n)}
    )
    frame["p0"] = 1.0 - frame["p1"]
    seen["p1"] = p1
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(TMLE_MODULE, "arm_counts", recording)
        # A module fixture fits before the autouse switch: set it here too.
        patch.setattr(_arm_leverage, "ARM_LEVERAGE_EXACT", True)
        result = (
            TMLE(
                **{
                    **FAST_KWARGS,
                    "estimands": ("ey1", "ey0", "ate", "att", "rr", "or"),
                    "g_bounds": (0.01, 0.99),
                }
            )
            .fit(
                frame,
                outcome="y",
                treatment="a",
                covariates=["x"],
                weights="w",
                mechanism_law="target",
                treatment_probabilities={1: "p1", 0: "p0"},
            )
            .single()
        )
    return result, seen


def test_the_att_residual_part_leaves_out_the_q_and_share_terms(
    weighted_att: tuple[Any, dict[str, Any]],
) -> None:
    """On a weighted design with a sparse control arm, the ATT's control arm reads
    R = sum w^2 h^2 e^2 over its rows, from h = g/(1 - g) and the targeted residuals; the sum of
    squares of the ATT's curve on those rows (which carries the P(A = 1) term) differs."""
    result, seen = weighted_att
    record = result.estimates["att"].leverage
    assert record is not None and record.exact and len(record.arms) == 2
    data = seen["data"]
    a = np.asarray(data.treatment, dtype=float)
    w = np.asarray(data.weights, dtype=float)
    # The ATT's own targeting group's fit (review 1, S3), not the mean group's.
    targeted = result.fluctuations["att"].targeted
    assert seen["targeted"]["att"] is targeted
    scaler = seen["nuisance"].scaler
    y = np.asarray(scaler.scale(np.asarray(data.outcome, dtype=float)))
    e = y - targeted.observed
    mean_e = y - result.fluctuations["mean"].targeted.observed
    assert not np.allclose(e, mean_e, rtol=1e-6)
    control = a == 0
    g1 = np.asarray(result.config.g_bounds_conditional)
    p1 = np.clip(seen["p1"], *g1)
    h = p1[control] / (1.0 - p1[control])
    expected = float(np.sum(w[control] ** 2 * h**2 * e[control] ** 2))
    assert record.arms[1].residual == pytest.approx(expected, rel=1e-8)
    curve = result.estimates["att"].influence_curve
    assert not math.isclose(
        record.arms[1].residual, float(np.sum(curve[control] ** 2)), rel_tol=1e-3
    )
    # The treated arm is flat: h = 1, its residual part sum w^2 e^2.
    treated = ~control
    assert record.arms[0].residual == pytest.approx(
        float(np.sum(w[treated] ** 2 * e[treated] ** 2)), rel=1e-8
    )
    assert record.arms[1].gradient == -1.0 and record.arms[0].gradient == 1.0
    wrong = float(np.sum(w[control] ** 2 * h**2 * mean_e[control] ** 2))
    assert not math.isclose(record.arms[1].residual, wrong, rel_tol=1e-6)


def test_the_log_risk_ratio_reads_gamma_one_over_mu(
    weighted_att: tuple[Any, dict[str, Any]],
) -> None:
    result, _ = weighted_att
    record = result.estimates["rr"].leverage
    assert record is not None
    mu1, mu0 = result.estimates["ey1"].psi, result.estimates["ey0"].psi
    assert record.arms[0].gradient == pytest.approx(1.0 / mu1, rel=1e-6)
    assert record.arms[1].gradient == pytest.approx(-1.0 / mu0, rel=1e-6)
    ate = result.estimates["ate"].leverage
    assert ate is not None
    assert ate.arms[0].gradient == 1.0 and ate.arms[1].gradient == -1.0


def test_the_log_odds_ratio_reads_the_logit_gradient(
    weighted_att: tuple[Any, dict[str, Any]],
) -> None:
    """The log odds ratio's arms read gamma = 1/(mu (1 - mu)), signed (review 1, S4), in the fit and
    in an odds ratio built after it, which then takes the fitted OR's factor. A gradient of 1
    (the mutation that survived the suite) gives the ATE's shares and misses."""
    from cleverly.inference.results import ratio_contrast

    result, _ = weighted_att
    record = result.estimates["or"].leverage
    assert record is not None
    mu1, mu0 = result.estimates["ey1"].psi, result.estimates["ey0"].psi
    assert record.arms[0].gradient == pytest.approx(1.0 / (mu1 * (1.0 - mu1)), rel=1e-6)
    assert record.arms[1].gradient == pytest.approx(-1.0 / (mu0 * (1.0 - mu0)), rel=1e-6)
    assert not math.isclose(abs(record.arms[0].gradient), 1.0, rel_tol=1e-3)
    post = ratio_contrast(result.estimates, "ey1", "ey0", kind="or", n=result.n, name="or_post")
    assert post.leverage is not None
    assert post.leverage.multiplier == pytest.approx(record.multiplier, rel=1e-6)
    assert [a.gradient for a in post.leverage.arms] == pytest.approx(
        [a.gradient for a in record.arms], rel=1e-6
    )
    ate = result.estimates["ate"].leverage
    assert ate is not None
    assert not math.isclose(record.multiplier, ate.multiplier, rel_tol=1e-6)


def test_a_contrast_built_after_the_fit_reads_the_fitted_arms(
    weighted_att: tuple[Any, dict[str, Any]],
) -> None:
    """``ey1 - ey0`` and ``ey1 / ey0`` built after a weighted fit take the fitted ATE's and log
    risk ratio's derived factor, from the inputs' arms at the contrast's gradient. The mutation,
    a record read at unit weights of the smallest count, misses both."""
    result, _ = weighted_att
    difference = result.contrast(lambda p: p[0] - p[1], ["ey1", "ey0"])
    ate = result.estimates["ate"]
    assert difference.leverage is not None and ate.leverage is not None
    assert difference.leverage.multiplier == pytest.approx(ate.leverage.multiplier, rel=1e-9)
    assert difference.variance == pytest.approx(ate.variance, rel=1e-8)
    ratio = result.contrast(lambda p: p[0] / p[1], ["ey1", "ey0"], scale="ratio")
    rr = result.estimates["rr"]
    assert ratio.leverage is not None and rr.leverage is not None
    assert ratio.leverage.multiplier == pytest.approx(rr.leverage.multiplier, rel=1e-6)
    np.testing.assert_allclose(ratio.ci, rr.ci, rtol=1e-6)
    inputs = [result.estimates["ey1"], result.estimates["ey0"]]
    unit = influence.shared_leverage(inputs)
    assert unit is not None and not unit.arms
    assert not math.isclose(unit.multiplier, ate.leverage.multiplier, rel_tol=1e-4)
    # An arm two inputs share is read once, at the sum of its gradients.
    shared = influence.shared_leverage([result.estimates["ey1"]] * 2, [1.0, 1.0])
    assert shared is not None and len(shared.arms) == 1 and shared.arms[0].gradient == 2.0
    assert [a.key for a in result.estimates["ate"].leverage.arms] == ["arm:1", "arm:0"]
    assert [a.key for a in result.estimates["att"].leverage.arms] == ["flat:1", "att:1:0"]


def test_unread_residual_parts_fall_back_and_say_so() -> None:
    """A contrast whose residual parts are not all read gives the larger arm the whole share, and
    the record says so (review 1, m9)."""
    read = LeverageCorrection(
        10.0,
        10.0,
        0.0,
        exact=True,
        arms=(ArmLeverage(0.1, 0.1, 10.0, 1.0), ArmLeverage(0.2, 0.2, 5.0, 1.0, gradient=-1.0)),
    )
    assert read.shares_read and read.shares == pytest.approx((0.5, 0.5))
    unread = LeverageCorrection(
        10.0,
        10.0,
        0.0,
        exact=True,
        arms=(
            ArmLeverage(0.1, 0.1, 10.0, 1.0),
            ArmLeverage(0.2, 0.2, 5.0, math.nan, gradient=-1.0),
        ),
    )
    assert not unread.shares_read and unread.shares == (0.0, 1.0)
    assert LeverageCorrection(10.0, 10.0, 0.0, exact=True).shares_read


def test_two_arms_with_equal_pieces_stay_two_arms(weighted_att: tuple[Any, dict[str, Any]]) -> None:
    """Arms merge on their identity, not on equal floats (review 1, m3): arm 0 given arm 1's exact
    pieces stays a second arm of ``ey1 - ey0``. Merging on the values would sum the gradients
    1 and -1 to 0 and drop both arms."""
    from dataclasses import replace

    result, _ = weighted_att
    one = result.estimates["ey1"]
    assert one.leverage is not None
    (arm,) = one.leverage.arms
    twin = replace(one, leverage=replace(one.leverage, arms=(replace(arm, key="arm:0"),)))
    contrast = influence.shared_leverage([one, twin], [1.0, -1.0])
    assert contrast is not None
    assert [a.gradient for a in contrast.arms] == [1.0, -1.0]


def test_one_arm_in_two_strata_stays_two_arms() -> None:
    """A contrast built after the fit across strata reads two row blocks (review 2, NM1):
    ``ey1[s=1] - ey1[s=0]``, sparse against dense, keeps arm 1 of each stratum at gradients 1
    and -1 and is widened past the dense stratum's factor. The mutation, an arm identity without
    its stratum, merges the two arms at gradient 0 and reads the dense factor alone."""
    rng = np.random.default_rng(3)
    n = 600
    s = rng.binomial(1, 0.5, n)
    x = rng.normal(size=n)
    # Stratum 1 treats about one row in ten; stratum 0 about half.
    p1 = np.clip(
        np.where(s == 1, 1.0 / (1.0 + np.exp(2.6 - x)), 1.0 / (1.0 + np.exp(-0.2 * x))),
        0.02,
        0.98,
    )
    a = rng.binomial(1, p1)
    frame = pd.DataFrame(
        {"x": x, "s": s, "a": a, "y": rng.binomial(1, 0.3 + 0.2 * a), "p1": p1, "p0": 1.0 - p1}
    )
    result = (
        TMLE(**{**FAST_KWARGS, "estimands": ("ey1", "ey0", "ate"), "g_bounds": (0.01, 0.99)})
        .fit(
            frame,
            outcome="y",
            treatment="a",
            covariates=["x", "s"],
            strata=["s"],
            mechanism_law="target",
            treatment_probabilities={1: "p1", 0: "p0"},
        )
        .single()
    )
    sparse, dense = result.estimates["ey1[s=1]"], result.estimates["ey1[s=0]"]
    assert sparse.leverage is not None and dense.leverage is not None
    assert [a.key for a in sparse.leverage.arms] == ["arm:1@s=1"]
    assert [a.key for a in dense.leverage.arms] == ["arm:1@s=0"]
    assert sparse.leverage.multiplier > dense.leverage.multiplier + 0.1
    contrast = result.contrast(lambda q: q[0] - q[1], ["ey1[s=1]", "ey1[s=0]"])
    assert contrast.leverage is not None
    assert [a.key for a in contrast.leverage.arms] == ["arm:1@s=1", "arm:1@s=0"]
    assert [a.gradient for a in contrast.leverage.arms] == pytest.approx([1.0, -1.0], abs=1e-6)
    assert contrast.leverage.multiplier > dense.leverage.multiplier + 0.1
    # The mutation: the same arms keyed without their stratum merge, and the dense one wins.
    from dataclasses import replace

    def unscoped(estimate: ParameterEstimate) -> ParameterEstimate:
        record = estimate.leverage
        assert record is not None
        arms = tuple(replace(arm, key=arm.key.split("@")[0]) for arm in record.arms)
        return replace(estimate, leverage=replace(record, arms=arms))

    merged = influence.shared_leverage([unscoped(sparse), unscoped(dense)], [1.0, -1.0])
    assert merged is not None and len(merged.arms) == 1
    assert merged.multiplier == pytest.approx(dense.leverage.multiplier, rel=1e-9)


# ---------------------------------------------------------------------------- K1


def test_the_reference_shape_prices_only_the_t_term_the_reference_lacks() -> None:
    count = ArmCount(12.0, 30.0, 30.0, True)
    # Zero where df_ref <= c_fac - 1: the reference already carries the whole term.
    assert cluster_arm_allowance(count, KAPPA, "reference", reference_df=11.0) == 0.0
    assert cluster_arm_allowance(count, KAPPA, "reference", reference_df=8.0) == 0.0
    # Equal to the transfer where F1 sets no reference, or does not bind.
    transfer = cluster_arm_allowance(count, KAPPA, "transfer")
    assert cluster_arm_allowance(count, KAPPA, "reference") == pytest.approx(transfer)
    assert cluster_arm_allowance(count, KAPPA, "reference", reference_df=35.0) == pytest.approx(
        transfer
    )
    # Where F1 binds (df 20 < c_lab - 1), the term reads it; a mutation reading c_lab - 1 fails.
    binding = cluster_arm_allowance(count, KAPPA, "reference", reference_df=20.0)
    assert binding == pytest.approx(KAPPA * (1.0 - 12.0 / 21.0))
    assert not math.isclose(binding, transfer, rel_tol=1e-6)
    # A per-arm count overrides the estimand's.
    assert cluster_arm_allowance(
        count, KAPPA, "reference", factor_count=6.0, reference_df=20.0
    ) == pytest.approx(KAPPA * (1.0 - 6.0 / 21.0))


def _forty_clusters(seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    clusters, size = 40, 20
    g = np.repeat(np.arange(clusters), size)
    n = clusters * size
    u = 0.3 * rng.normal(size=clusters)[g]
    x = rng.normal(size=n)
    p1 = np.clip(1.0 / (1.0 + np.exp(-(-1.0 + u + 0.5 * x))), 0.05, 0.95)
    a = rng.binomial(1, p1)
    return pd.DataFrame(
        {"x": x, "a": a, "y": rng.binomial(1, 0.3 + 0.3 * a), "p1": p1, "p0": 1 - p1, "g": g}
    )


def _half_width(
    monkeypatch: pytest.MonkeyPatch, frame: pd.DataFrame, threshold: int, shape: str
) -> tuple[float, ParameterEstimate]:
    monkeypatch.setattr(cluster_module, "FEW_CLUSTER_THRESHOLD", threshold)
    monkeypatch.setattr(_arm_leverage, "CLUSTER_ARM_SHAPE", shape)
    # The D6 kappa: the shipped one is 0 (the 0.2.12 selection), under which no shape adds a term.
    monkeypatch.setattr(_arm_leverage, "CLUSTER_ARM_ALLOWANCE", KAPPA)
    estimator = TMLE(**{**FAST_KWARGS, "estimands": ("ey1",), "g_bounds": (0.01, 0.99)})
    fitted = estimator.fit(
        frame,
        outcome="y",
        treatment="a",
        covariates=["x"],
        id="g",
        treatment_probabilities={1: "p1", 0: "p0"},
    ).single()
    estimate = fitted.estimates["ey1"]
    return (estimate.ci[1] - estimate.ci[0]) / 2.0, estimate


def test_the_reference_shape_is_continuous_at_forty_clusters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One 40-cluster draw (c_fac about 27, the K1 term positive on both sides), with the
    few-cluster reference toggled on (threshold 41) and off (40): K1's half-widths agree within
    0.5%; the bracket K0 jumps by about 2% and fails the same tolerance."""
    frame = _forty_clusters()
    with_reference, estimate = _half_width(monkeypatch, frame, 41, "reference")
    assert estimate.reference_df == 38
    assert estimate.leverage is not None
    count = estimate.leverage.arms[0].count
    assert 20.0 < count < 39.0
    assert estimate.leverage.arms[0].cluster_term > 0.0
    without, estimate = _half_width(monkeypatch, frame, 40, "reference")
    assert estimate.reference_df is None
    assert estimate.leverage is not None and estimate.leverage.arms[0].cluster_term > 0.0
    assert abs(with_reference / without - 1.0) < 0.005
    bracket_on, _ = _half_width(monkeypatch, frame, 41, "bracket")
    bracket_off, _ = _half_width(monkeypatch, frame, 40, "bracket")
    assert abs(bracket_on / bracket_off - 1.0) > 0.01


# ---------------------------------------------------------------------------- the switch


def test_the_first_order_switch_reproduces_todays_record(monkeypatch: pytest.MonkeyPatch) -> None:
    """With the derived factor off the record is today's: ``1 + (2 + b + term)/c_fac`` at the
    smallest count and ``df = c_lab - 1``, whatever the arms' pieces say."""
    arm = replace_count(ArmLeverage.unit(9.0), rows=40.0)
    count = ArmCount(9.0, 40.0, 40.0, False, (arm,), True)
    monkeypatch.setattr(_arm_leverage, "ARM_LEVERAGE_EXACT", False)
    out = _run("ey1", count)
    assert out.leverage is not None and not out.leverage.exact
    assert out.leverage.multiplier == pytest.approx(1.0 + (2.0 + ARM_LEVERAGE_ALLOWANCE) / 9.0)
    assert out.leverage.df == 39.0
    assert out.leverage.arms == (arm,)
    corrected = apply_leverage(_estimate(), LeverageCorrection(9.0, 40.0, ARM_LEVERAGE_ALLOWANCE))
    assert out.ci == corrected.ci


# ---------------------------------------------------------------------------- I11 and I12


def _band_members() -> dict[str, ParameterEstimate]:
    """Three members: m = 1.2 (critical 2.32 to 2.12, above the z floor), m = 1.5, and a
    ``variance="switched"`` member whose reported variance exceeds its curve's."""
    from dataclasses import replace

    from cleverly.inference.switched import SwitchedVariance

    n = 60
    t = np.arange(n, dtype=float)
    curves = [np.sin(0.7 * t + k) + 0.4 * np.cos(1.9 * t * (k + 1)) for k in range(3)]
    curves = [curve - curve.mean() for curve in curves]
    first = apply_leverage(
        make_estimate("ey1", 0.4, curves[0], n=n, rule_widened=False),
        LeverageCorrection(20.0, 20.0, 2.0),
    )
    second = apply_leverage(
        make_estimate("ey0", 0.5, curves[1], n=n, rule_widened=False),
        LeverageCorrection(10.0, 10.0, 3.0),
    )
    third = make_estimate("ate", 0.1, curves[2], n=n, rule_widened=False)
    record = SwitchedVariance(
        influence_variance=float(third.variance),
        predictable_variance=2.0 * float(third.variance),
        relative_sd=0.9,
        threshold=0.1,
    )
    third = replace(third, variance=record.variance, switched=record)
    assert first.leverage is not None and first.leverage.multiplier == pytest.approx(1.2)
    assert second.leverage is not None and second.leverage.multiplier == pytest.approx(1.5)
    assert record.variance > float(record.influence_variance)
    return {"ey1": first, "ey0": second, "ate": third}


def test_median_bands_read_each_curves_own_standard_error() -> None:
    """``median_bands`` over two identical draws equals ``simultaneous_bands`` on one (I11). The
    body that standardized the per-draw curves by the corrected standard error gave a critical
    value about 1/sqrt(m) of the right one."""
    from cleverly.inference.multiplier import median_bands, simultaneous_bands

    members = _band_members()
    options: dict[str, Any] = {"random_state": 4, "band_scale": "identity", "n_replicates": 4000}
    single = simultaneous_bands(members, **options)
    repeated = median_bands([members, members], members, **options)
    assert repeated.critical_value == pytest.approx(single.critical_value, rel=1e-12)
    for name in members:
        np.testing.assert_allclose(repeated.bands[name], single.bands[name], rtol=1e-12)
    # The mutation: every member standardized by its corrected standard error.
    from cleverly.inference import multiplier as multiplier_module

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(multiplier_module, "_critical_std_error", multiplier_module._band_std_error)
        mutated = median_bands([members, members], members, **options)
    assert not math.isclose(mutated.critical_value, single.critical_value, rel_tol=1e-4)


def test_the_replicate_diagnostic_reads_the_curves_own_standard_error() -> None:
    """``influence_curve_std_err`` of a linearized replicate restamp of a corrected estimate is
    the uncorrected curve's (I12); the body that kept the multiplier gave sqrt(m) times it."""
    from cleverly.data.replicates import ReplicateDesign, resolve_replicates
    from cleverly.inference.replicate import with_linearized

    estimate = _estimate("ate", n=30)
    n = estimate.n
    columns = np.full((n, n), n / (n - 1.0))
    np.fill_diagonal(columns, 0.0)
    design = ReplicateDesign(columns=tuple(f"jk{j}" for j in range(n)), type="JK1", combined=False)
    rw = resolve_replicates(columns, np.ones(n), design, None)
    record = LeverageCorrection(20.0, 20.0, 2.0)
    restamped = with_linearized(apply_leverage(estimate, record), rw)
    assert restamped.replicate is not None
    assert restamped.replicate.influence_variance == pytest.approx(estimate.variance, rel=1e-14)
    row = restamped.to_frame().iloc[0]
    assert row["influence_curve_std_err"] == pytest.approx(math.sqrt(estimate.variance), rel=1e-12)
    assert not math.isclose(
        row["influence_curve_std_err"], math.sqrt(estimate.variance * 1.2), rel_tol=1e-6
    )


def test_one_row_per_cluster_reports_the_df_its_interval_reads() -> None:
    """A fit with ``id=`` and one row per cluster has a reference df and no cluster smaller than the
    sample. Its reported df and reference words are the capped df of the interval and the test."""
    rng = np.random.default_rng(1)
    x = rng.normal(size=30)
    arm = rng.integers(0, 2, 30)
    outcome = (rng.random(30) < 1.0 / (1.0 + np.exp(-arm - x))).astype(int)
    frame = pd.DataFrame({"x": x, "a": arm, "y": outcome, "g": np.arange(30)})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted = TMLE(
            estimands=("ate",),
            outcome_learner=LogisticRegression(),
            treatment_learner=LogisticRegression(),
            random_state=0,
        ).fit(frame, outcome="y", treatment="a", covariates=["x"], id="g")
    estimate = fitted.single().estimates["ate"]
    assert estimate.n_clusters == estimate.n and estimate.leverage is not None
    # The control: the cap is below the uncapped reference df, so the two texts differ.
    assert estimate.reference_df is not None and estimate.leverage.df < estimate.reference_df
    df = estimate.effective_df
    assert df == estimate.leverage.df
    low, high = estimate.ci
    assert (high - low) / 2.0 == pytest.approx(stats.t.ppf(0.975, df) * estimate.std_error)
    assert estimate_reference_text(estimate) == f"t, {df:.1f} df"
    # The note on rows follows the cap: it goes when the cluster df binds instead.
    note = "fewer rows carry"
    bound = dataclasses.replace(estimate, reference_df=5.0)
    assert bound.effective_df == 5.0 and estimate_reference_text(bound) == "t, 5 df"
    for each, printed in ((estimate, True), (bound, False)):
        _, notes = estimates_table({"ate": each}, level=0.95)
        assert (note in " ".join(str(item) for item in notes)) is printed
