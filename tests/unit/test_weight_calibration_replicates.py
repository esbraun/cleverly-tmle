"""The replicate-weight member of the inverse-weight calibration (X132 plan C sec. 2.6, 4.5).

A replicate-weight fit refers the group moments to the design's replicate variance, computed
by applying each replicate column to the moment with the score and groups held fixed, and to
``F(G, nu - G + 1)`` on the design's structural degrees of freedom. Each identity is checked
against a hand computation, and each mutation control replaces the named piece with a
plausible wrong one and asserts the identity then breaks.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.linalg import hadamard
from scipy.stats import chi2, f, kstest

from cleverly import ReplicateDesign
from cleverly._summary import vocabulary
from cleverly.data import CausalData
from cleverly.data.replicates import replicate_df, resolve_replicates
from cleverly.estimators import TMLE
from cleverly.learners import GLM
from cleverly.validation import _weight_calibration as wc
from cleverly.validation import inverse_weight_calibration

MUTATION_FLOOR = 0.05


def _design(R: int, type: str, **kwargs: Any) -> ReplicateDesign:
    return ReplicateDesign(columns=tuple(f"r{j}" for j in range(R)), type=type, **kwargs)


def _resolve(m: np.ndarray, type: str, strata: np.ndarray | None = None, **kwargs: Any) -> Any:
    if strata is not None:
        kwargs["strata"] = "st"
    design = _design(m.shape[1], type, combined=False, **kwargs)
    return resolve_replicates(m, np.ones(m.shape[0]), design, None, strata)


def _paired(L: int = 8, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """``L`` strata of 2 PSUs with unequal sizes."""
    rng = np.random.default_rng(seed)
    psu = np.repeat(np.arange(2 * L), rng.integers(3, 7, size=2 * L))
    return psu, psu // 2


def _brr(psu: np.ndarray, stratum: np.ndarray, L: int, low: float = 0.0) -> np.ndarray:
    size = 1
    while size < L + 1:
        size *= 2
    H = hadamard(max(size, 4))[:, 1 : L + 1]
    up = (psu % 2 == 0)[:, None] == (H[:, stratum].T > 0)
    return np.where(up, 2.0 - low, low)


def _jkn(psu: np.ndarray, stratum: np.ndarray) -> np.ndarray:
    columns = []
    for g in np.unique(psu):
        h = stratum[psu == g][0]
        n_h = np.unique(psu[stratum == h]).size
        column = np.ones(psu.size)
        column[stratum == h] = n_h / (n_h - 1)
        column[psu == g] = 0.0
        columns.append(column)
    return np.column_stack(columns)


def _jk1(psu: np.ndarray) -> np.ndarray:
    J = np.unique(psu).size
    return np.column_stack([np.where(psu == g, 0.0, J / (J - 1)) for g in range(J)])


def _bootstrap(psu: np.ndarray, stratum: np.ndarray, R: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    columns = []
    for _ in range(R):
        column = np.zeros(psu.size)
        for h in np.unique(stratum):
            members = np.unique(psu[stratum == h])
            counts = np.bincount(
                rng.integers(0, members.size, members.size - 1), minlength=members.size
            )
            for g, count in zip(members, counts, strict=True):
                column[psu == g] = count * members.size / (members.size - 1)
        columns.append(column)
    return np.column_stack(columns)


def _designs() -> dict[str, Any]:
    psu, stratum = _paired()
    L = int(stratum.max()) + 1
    return {
        "JK1": _resolve(_jk1(psu), "JK1"),
        "JKn": _resolve(_jkn(psu, stratum), "JKn", strata=stratum),
        "bootstrap": _resolve(_bootstrap(psu, stratum, 24, seed=4), "bootstrap", strata=stratum),
        "BRR": _resolve(_brr(psu, stratum, L), "BRR"),
        "Fay": _resolve(_brr(psu, stratum, L, 0.5), "Fay", rho=0.5),
    }


def _moment_inputs(n: int, seed: int = 1) -> tuple[np.ndarray, ...]:
    rng = np.random.default_rng(seed)
    score = rng.uniform(0.2, 0.8, n)
    indicator = rng.binomial(1, score).astype(float)
    weights = rng.uniform(0.5, 2.5, n)
    code = np.minimum((np.argsort(np.argsort(score)) * 4) // n, 3).astype(np.int64)
    return indicator, score, weights, code


def _hand(indicator, score, weights, code, rw) -> np.ndarray:
    """``scale * sum_r rscale_r (M_r - c)(M_r - c)^T`` over the group moments themselves."""
    groups = int(code.max()) + 1
    contribution = weights * (indicator / score - 1.0)
    full = np.bincount(code, weights=contribution, minlength=groups)
    replicate = np.column_stack(
        [
            np.bincount(code, weights=rw.multipliers[:, r] * contribution, minlength=groups)
            for r in range(rw.n_replicates)
        ]
    ).T
    centre = full if rw.mse else replicate[rw.rscales > 0].mean(axis=0)
    deviation = replicate - centre
    return rw.scale * (deviation * rw.rscales[:, None]).T @ deviation


@pytest.mark.parametrize("kind", ["JK1", "JKn", "bootstrap", "BRR", "Fay"])
def test_the_replicate_variance_matches_its_hand_computation(kind: str) -> None:
    rw = _designs()[kind]
    indicator, score, weights, code = _moment_inputs(rw.multipliers.shape[0])
    got = wc._replicate_variance(indicator, score, weights, code, rw)
    want = _hand(indicator, score, weights, code, rw)
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)
    assert got.shape == (4, 4)
    # Mutation controls: the unweighted moment, and the moment without the inverse weight
    # (``w (D - s)``, the score's residual), each move it. A flipped sign does not: the
    # covariance squares it out, so the sign is witnessed on the statistic instead.
    unweighted = wc._replicate_variance(indicator, score, np.ones_like(weights), code, rw)
    residual = wc._replicate_variance(indicator * score, score, weights * score, code, rw)
    scale = np.linalg.norm(want)
    assert np.linalg.norm(unweighted - want) > MUTATION_FLOOR * scale
    assert np.linalg.norm(residual - want) > MUTATION_FLOOR * scale


@pytest.mark.parametrize(
    ("kind", "nu"), [("JK1", 15), ("JKn", 8), ("bootstrap", 8), ("BRR", 8), ("Fay", 8)]
)
def test_the_structural_degrees_of_freedom_per_type(kind: str, nu: int) -> None:
    """16 PSUs in 8 strata of 2: JK1 counts PSUs minus 1, the others PSUs minus strata."""
    assert replicate_df(_designs()[kind]) == nu


def test_the_replicate_p_value_is_the_wishart_f_reference() -> None:
    statistic, groups, nu = 7.3, 4, 30
    want = f.sf(statistic * (nu - groups + 1) / (nu * groups), groups, nu - groups + 1)
    assert wc.replicate_p_value(statistic, groups, nu) == pytest.approx(want, rel=1e-14)
    assert np.isnan(wc.replicate_p_value(statistic, 31, 30))
    assert np.isnan(wc.replicate_p_value(float("nan"), groups, nu))


def test_the_f_reference_is_exact_for_a_scaled_wishart_and_chi_square_is_not() -> None:
    """Hotelling: with ``V ~ W(nu, S)/nu`` independent of ``z ~ N(0, S)``, the reference is
    exact. The chi-square reference on the same statistics rejects far too often."""
    rng = np.random.default_rng(12)
    groups, nu, reps = 5, 20, 4000
    root = np.linalg.cholesky(np.eye(groups) + 0.4)
    p_f, p_chi = [], []
    for _ in range(reps):
        z = root @ rng.normal(size=groups)
        x = rng.normal(size=(nu, groups)) @ root.T
        v = x.T @ x / nu
        stat = float(z @ np.linalg.solve(v, z))
        p_f.append(wc.replicate_p_value(stat, groups, nu))
        p_chi.append(chi2.sf(stat, groups))
    assert kstest(p_f, "uniform").pvalue > 0.01
    assert np.mean(np.asarray(p_chi) < 0.05) > 0.08
    assert abs(np.mean(np.asarray(p_f) < 0.05) - 0.05) < 0.015


def test_merge_groups_joins_the_lightest_adjacent_pair_until_the_target() -> None:
    code = np.repeat(np.arange(5), [3, 1, 1, 4, 2])
    weights = np.ones(code.size)
    merged = wc.merge_groups(code, weights, 3)
    assert merged.max() == 2
    # Masses 3,1,1,4,2: join 1+1 (pair 1-2), then 3+2=5 vs 2+4=6 vs 4+2=6: join 0-1.
    np.testing.assert_array_equal(merged, np.repeat([0, 1, 2], [5, 4, 2]))
    assert np.all(np.diff(merged) >= 0)
    np.testing.assert_array_equal(wc.merge_groups(code, weights, 5), code)
    assert wc.merge_groups(code, weights, 0).max() == 0


def test_a_replicated_reading_refuses_redraws() -> None:
    assert wc.draw_plan(2, 500, None, clustered=True, replicated=True) == ("replicate_f", None)
    assert wc.draw_plan(2, 500, 0, clustered=False, replicated=True) == (None, None)
    with pytest.raises(ValueError, match="replicate-weight fit"):
        wc.draw_plan(2, 500, 400, clustered=False, replicated=True)


def _fit(psus: int, per: int = 20, seed: int = 5) -> Any:
    rng = np.random.default_rng(seed)
    psu = np.repeat(np.arange(psus), per)
    w1 = rng.normal(size=psu.size) + rng.normal(size=psus)[psu]
    a = rng.binomial(1, 1.0 / (1.0 + np.exp(-0.4 * w1)))
    y = rng.binomial(1, 1.0 / (1.0 + np.exp(-(-0.2 + 0.6 * a + 0.5 * w1))))
    wt = rng.uniform(1.0, 3.0, psu.size)
    frame = pd.DataFrame({"y": y, "a": a, "w1": w1, "wt": wt})
    for g in range(psus):
        frame[f"jk{g}"] = wt * np.where(psu == g, 0.0, psus / (psus - 1))
    design = ReplicateDesign(columns=tuple(f"jk{g}" for g in range(psus)), type="JK1")
    data = CausalData.from_frame(
        frame, outcome="y", treatment="a", covariates=["w1"], weights="wt", replicates=design
    )
    estimator = TMLE(
        outcome_learner=GLM(family="binomial"),
        treatment_learner=GLM(family="binomial"),
        random_state=0,
        estimands=["ate"],
    )
    return estimator.fit(data).single()


def test_a_replicate_fit_reads_the_f_reference_with_no_finding_until_gated() -> None:
    reading = inverse_weight_calibration(_fit(30))
    tested = [test for test in reading.tests if test.tested]
    assert tested
    for test in tested:
        assert test.reference == "replicate_f"
        assert test.design_df == 29
        assert len(test.groups) <= 29 - wc.IW_REPLICATE_MARGIN
        assert 0.0 <= test.p_value <= 1.0
        assert test.finding is False  # descriptive until P0-C passes
    assert wc._REPLICATE_FORM == "descriptive"
    text = " ".join(reading.summary().split())
    assert " ".join(wc.IW_REPLICATE.split())[:120] in text
    with pytest.raises(ValueError, match="replicate-weight fit"):
        inverse_weight_calibration(_fit(30), draws=400)


def test_too_few_design_degrees_of_freedom_omit_the_member() -> None:
    reading = inverse_weight_calibration(_fit(8, per=60))
    assert reading.tests
    for test in reading.tests:
        assert test.omission == wc.IW_REPLICATE_DF
        assert not test.finding


def test_the_nuisance_report_names_the_replicate_reference() -> None:
    from cleverly.validation import nuisance_diagnostics

    text = " ".join(str(nuisance_diagnostics(_fit(30)).summary()).split())
    assert vocabulary.WEIGHT_REPLICATE in text
