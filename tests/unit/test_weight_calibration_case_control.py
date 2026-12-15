"""The case-control member of the inverse-weight calibration (X132 plan C sec. 2.6).

On a case-control sample the outcome fixes the sampling, so no row's indicator has a null law
of its own. The member reads the Wald statistic of the design-weighted group moments with the
stratified sandwich as its variance: rows within the case and control strata on an unmatched
design, whole matched sets in one stratum on a matched one. Its reference is the bootstrap-t
law of that statistic, resampling the same units with the score and groups held fixed, and an
estimated prevalence ``q0`` drawn into each replicate. The sandwich and chi-square form is the
fallback above the work cap, and the alternative method under study.
"""

from __future__ import annotations

import functools
from typing import Any

import numpy as np
import pytest
from scipy import stats

from cleverly.validation import _weight_calibration as wc
from cleverly.validation import inverse_weight_calibration

pytestmark = pytest.mark.filterwarnings("ignore")


def _design(
    case: np.ndarray,
    *,
    sets: np.ndarray | None = None,
    prevalence: float | None = 0.3,
    se: float = 0.0,
    method: str = "bootstrap",
) -> wc.CaseControlDesign:
    return wc.CaseControlDesign(
        case=case.astype(bool),
        sets=sets,
        prevalence=None if sets is not None else prevalence,
        prevalence_se=se,
        method=method,  # type: ignore[arg-type]
    )


def _draws(units: np.ndarray, design: wc.CaseControlDesign, draws: int, seed: int) -> np.ndarray:
    use, strata, case = wc._case_control_units(units, design)
    rank = np.linalg.matrix_rank(wc._case_control_variance(use, strata, case, design))
    return wc._case_control_draws(
        use,
        strata,
        case,
        design,
        use.sum(axis=0),
        int(rank),
        draws,
        np.random.default_rng(seed),
    )


# ------------------------------------------------------------------ units and the sandwich


def test_a_matched_design_resamples_whole_sets_in_one_stratum() -> None:
    curves = np.arange(12.0).reshape(6, 2)
    sets = np.array([1, 0, 1, 2, 0, 2])
    units, strata, case = wc._case_control_units(curves, _design(np.zeros(6), sets=sets))
    np.testing.assert_array_equal(units, [[10.0, 12.0], [4.0, 6.0], [16.0, 18.0]])
    np.testing.assert_array_equal(strata, 0)
    assert not case.any()
    # An unmatched design keeps the rows, stratified by the outcome.
    flags = np.array([1, 0, 0, 1, 1, 0])
    units, strata, case = wc._case_control_units(curves, _design(flags))
    np.testing.assert_array_equal(units, curves)
    np.testing.assert_array_equal(strata, flags)
    np.testing.assert_array_equal(case, flags.astype(bool))


def test_subset_recodes_the_kept_sets() -> None:
    design = _design(np.array([1, 0, 0, 1, 0, 0]), sets=np.array([0, 0, 1, 1, 2, 2]))
    kept = design.subset(np.array([False, False, True, True, True, True]))
    np.testing.assert_array_equal(kept.sets, [0, 0, 1, 1])
    np.testing.assert_array_equal(kept.case, [False, True, False, False])


def test_the_stratified_sandwich_matches_a_monte_carlo_of_stratified_sampling() -> None:
    """Over draws of fixed-size strata with different means, the sandwich's mean equals the
    total's covariance; the pooled sandwich, which ignores the strata, overstates it."""
    rng = np.random.default_rng(20261212)
    sizes, means = (120, 280), (np.array([2.0, -1.0]), np.array([-1.0, 0.5]))
    strata = np.repeat([0, 1], sizes)
    reps = 4000
    totals = np.empty((reps, 2))
    mean_sandwich = np.zeros((2, 2))
    mean_pooled = np.zeros((2, 2))
    for r in range(reps):
        units = np.concatenate(
            [
                m + rng.normal(size=(n, 2)) @ np.array([[1.0, 0.3], [0.0, 0.8]])
                for n, m in zip(sizes, means, strict=True)
            ]
        )
        totals[r] = units.sum(axis=0)
        mean_sandwich += wc._stratified_sandwich(units, strata) / reps
        mean_pooled += wc._stratified_sandwich(units, np.zeros(units.shape[0], int)) / reps
    observed = np.cov(totals.T)
    np.testing.assert_allclose(mean_sandwich, observed, rtol=0.08, atol=8.0)
    assert np.all(np.diag(mean_pooled) > 1.3 * np.diag(observed))


def test_a_stratum_of_one_unit_adds_nothing() -> None:
    units = np.array([[1.0], [2.0], [4.0]])
    strata = np.array([0, 0, 1])
    assert wc._stratified_sandwich(units, strata)[0, 0] == pytest.approx(2 * 0.5)


def test_an_estimated_prevalence_adds_its_gradient_term() -> None:
    rng = np.random.default_rng(3)
    case = rng.random(50) < 0.4
    units = rng.normal(size=(50, 2)) + case[:, None]
    strata = case.astype(int)
    known = wc._case_control_variance(units, strata, case, _design(case, prevalence=0.2))
    estimated = wc._case_control_variance(
        units, strata, case, _design(case, prevalence=0.2, se=0.03)
    )
    gradient = units[case].sum(axis=0) / 0.2 - units[~case].sum(axis=0) / 0.8
    np.testing.assert_allclose(estimated - known, 0.03**2 * np.outer(gradient, gradient))
    # A matched design carries no prevalence term.
    sets = np.arange(50) // 2
    matched = _design(case, sets=sets)
    use, s, c = wc._case_control_units(units, matched)
    np.testing.assert_allclose(
        wc._case_control_variance(use, s, c, matched), wc._stratified_sandwich(use, s)
    )


# ------------------------------------------------------------------ the bootstrap-t law


def test_the_bootstrap_resamples_within_strata() -> None:
    """With strata of very different means the bootstrap-t law is chi-square on ``G`` df;
    resampling across the strata would move the total by the strata's mean gap and inflate it."""
    rng = np.random.default_rng(11)
    case = np.repeat([True, False], (300, 700))
    units = rng.normal(size=(1000, 2)) + np.where(case[:, None], 6.0, -3.0)
    law = _draws(units, _design(case), 3000, 5)
    assert np.isfinite(law).all()
    assert np.median(law) == pytest.approx(stats.chi2.median(2), rel=0.12)
    assert np.quantile(law, 0.95) == pytest.approx(stats.chi2.ppf(0.95, 2), rel=0.15)


def test_matched_sets_resample_whole() -> None:
    """A matched design's law is chi-square too, and a within-set shift that cancels in each
    set's sum cannot move it: the sets stay whole."""
    rng = np.random.default_rng(12)
    sets = np.repeat(np.arange(400), 3)
    curves = rng.normal(size=(1200, 2))
    shift = np.tile([5.0, -2.5, -2.5], 400)[:, None] * np.array([1.0, -1.0])
    design = _design(np.tile([True, False, False], 400), sets=sets)
    plain = _draws(curves, design, 2000, 9)
    shifted = _draws(curves + shift, design, 2000, 9)
    np.testing.assert_allclose(plain, shifted, rtol=1e-9)
    assert np.median(plain) == pytest.approx(stats.chi2.median(2), rel=0.12)


def test_a_replicate_that_loses_rank_counts_in_the_tail() -> None:
    """A group carried by two units of one stratum drops out of each replicate that misses
    both, ``(1 - 2/n_h)^{n_h}`` of them; each such replicate is ``inf``."""
    rng = np.random.default_rng(13)
    case = np.repeat([True, False], (200, 300))
    units = np.zeros((500, 2))
    units[:, 0] = rng.normal(size=500)
    units[7, 1] = 1.0
    units[8, 1] = -0.5
    law = _draws(units, _design(case), 4000, 3)
    missing = np.mean(np.isinf(law))
    expected = (1 - 2 / 200) ** 200
    assert missing == pytest.approx(expected, abs=0.03)


def test_a_drawn_prevalence_outside_the_unit_interval_counts_in_the_tail() -> None:
    rng = np.random.default_rng(14)
    case = np.repeat([True, False], (300, 700))
    units = rng.normal(size=(1000, 2)) + case[:, None]
    law = _draws(units, _design(case, prevalence=0.3, se=1.0), 4000, 4)
    expected = stats.norm.cdf(-0.3) + stats.norm.sf(0.7)
    assert np.mean(np.isinf(law)) == pytest.approx(expected, abs=0.03)


def test_the_prevalence_draw_keeps_the_law_chi_square() -> None:
    """With a sizable prevalence error and a large prevalence gradient, the replicates that
    draw ``q0*`` and add ``se^2 J* J*'`` stay chi-square; the sandwich without the term is
    then far smaller than the moment's spread across the drawn prevalences."""
    rng = np.random.default_rng(15)
    case = np.repeat([True, False], (400, 600))
    units = rng.normal(size=(1000, 2)) + np.where(case[:, None], 1.0, -0.4)
    design = _design(case, prevalence=0.3, se=0.02)
    law = _draws(units, design, 3000, 6)
    assert np.isfinite(law).mean() > 0.99
    assert np.median(law[np.isfinite(law)]) == pytest.approx(stats.chi2.median(2), rel=0.15)
    strata = case.astype(int)
    gradient = wc._prevalence_gradient(units, case, 0.3)
    term = 0.02**2 * np.outer(gradient, gradient)
    assert np.trace(term) > np.trace(wc._stratified_sandwich(units, strata))


# ------------------------------------------------------------------ the plan and the member


def test_draw_plan_of_a_case_control_fit() -> None:
    assert wc.draw_plan(4, 1000, None, clustered=False, case_control="bootstrap") == (
        "case_control_bootstrap",
        wc.default_draws(4),
    )
    assert wc.draw_plan(4, 1000, 400, clustered=False, case_control="bootstrap") == (
        "case_control_bootstrap",
        400,
    )
    assert wc.draw_plan(4, 1000, None, clustered=False, case_control="sandwich") == (
        "case_control_sandwich",
        None,
    )
    assert wc.draw_plan(4, 1000, 0, clustered=False, case_control="sandwich") == (None, None)
    with pytest.raises(ValueError, match="stratified sandwich"):
        wc.draw_plan(4, 1000, 400, clustered=False, case_control="sandwich")
    huge = wc._IW_DRAW_CAP  # one row more than the fewest draws allow
    assert wc.draw_plan(4, huge, None, clustered=False, case_control="bootstrap") == (
        "case_control_sandwich",
        None,
    )


def _member(
    monkeypatch: Any, method: str, seen: dict[str, float], **kwargs: Any
) -> wc.InverseWeightTest:
    rng = np.random.default_rng(16)
    n = 600
    score = rng.uniform(0.2, 0.8, n)
    indicator = rng.binomial(1, score).astype(float)
    case = rng.random(n) < 0.4
    group = (score > 0.5).astype(int)

    def groups(score: Any, weights: Any, floor: float, fold: Any) -> Any:
        seen["floor"] = floor
        return group

    monkeypatch.setattr(wc, "groups", groups)
    return wc.member(
        "propensity[1]",
        "propensity",
        "1",
        "estimated",
        indicator,
        score,
        np.where(case, 0.3 / 0.4, 0.7 / 0.6),
        None,
        bound=(0.0, 1.0),
        clipped=np.zeros(n, dtype=bool),
        case_control=_design(case, method=method),
        **kwargs,
    )


def test_the_sandwich_method_raises_the_floor_and_reads_chi_square(monkeypatch: Any) -> None:
    seen: dict[str, float] = {}
    test = _member(monkeypatch, "sandwich", seen)
    assert seen["floor"] == wc.IW_CASE_CONTROL_SANDWICH_FLOOR
    assert test.reference == "case_control_sandwich"
    assert test.draws is None
    assert test.p_value == pytest.approx(stats.chi2.sf(test.statistic, test.df))
    assert not test.finding  # descriptive until the P0-C pilot


def test_the_bootstrap_method_keeps_the_floor_and_counts_its_tail(monkeypatch: Any) -> None:
    seen: dict[str, float] = {}
    test = _member(monkeypatch, "bootstrap", seen, draws=400, seed=1)
    assert seen["floor"] == wc.IW_FLOOR
    assert test.reference == "case_control_bootstrap"
    assert test.draws == 400
    assert test.df == 2
    assert 1 / 401 <= test.p_value <= 1.0
    assert test.p_value * 401 == pytest.approx(round(test.p_value * 401))
    assert not test.finding
    with pytest.raises(ValueError, match="seed"):
        _member(monkeypatch, "bootstrap", seen, draws=400)


# ------------------------------------------------------------------ end to end


@functools.cache
def _fit(matched: bool) -> Any:
    from sklearn.linear_model import LogisticRegression

    from cleverly import CaseControl
    from cleverly.estimators import TMLE
    from tests.unit import _two_phase_support as law

    estimator = TMLE(
        outcome_learner=LogisticRegression(max_iter=1000),
        treatment_learner=LogisticRegression(max_iter=1000),
        cross_fit=True,
        n_folds=3,
        random_state=0,
    )
    roles = {"outcome": "Y", "treatment": "A", "covariates": ["W1", "W2"]}
    if matched:
        declaration = CaseControl(
            matched_set="set", matched_on="W1", prevalence_given_match=law.prevalence_given_w1()
        )
        return estimator.fit(
            law.matched_sample(300, 2, 3), **roles, case_control=declaration
        ).single()
    declaration = CaseControl(prevalence=law.prevalence(), prevalence_se=0.01)
    return estimator.fit(
        law.case_control_sample(400, 600, 2), **roles, case_control=declaration
    ).single()


@pytest.mark.parametrize("matched", [False, True], ids=["unmatched", "matched"])
def test_a_case_control_fit_reads_the_bootstrap_reference(matched: bool) -> None:
    fitted = _fit(matched)
    reading = inverse_weight_calibration(fitted)
    assert reading.tests
    assert reading.reference == "case_control_bootstrap"
    assert wc.IW_CASE_CONTROL_BOOTSTRAP in reading.cannot_show
    assert wc.IW_WEIGHTED not in reading.cannot_show
    for test in reading.tests:
        assert test.tested
        assert test.reference == "case_control_bootstrap"
        assert test.draws == wc.default_draws(reading.family_size)
        assert not test.finding
        assert 0.0 < test.p_value <= 1.0
        assert sum(group.n for group in test.groups) <= len(fitted.data.outcome)


def test_the_nuisance_report_reads_a_case_control_fit() -> None:
    from cleverly._summary import vocabulary
    from cleverly.validation import nuisance_diagnostics

    text = " ".join(str(nuisance_diagnostics(_fit(True)).summary()).split())
    assert vocabulary.WEIGHT_CASE_CONTROL_BOOTSTRAP in text
    assert vocabulary.WEIGHT_REFERENCE_WORDS["case_control_bootstrap"] in text
