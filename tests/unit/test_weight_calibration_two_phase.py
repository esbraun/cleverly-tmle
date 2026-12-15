"""The two-phase member of the inverse-weight calibration (X132 plan C sec. 2.6, 4.5).

On a two-phase sample each group's moment is the augmented phase-two moment
``m = sum [(C/pi) user x e - (C/pi - 1) G(V)]``, with ``G`` the regression of ``user x e``
on the phase-one columns, and its variance is the population term ``sum user^2 (1 - s)/s`` per
group, estimated on the phase-two rows at ``1/pi``, plus the sampling term
``sum_{C=1} (1 - pi)/pi^2 (user x e - G)(user x e - G)'``. The augmentation ``+G`` on the rows
outside phase two needs no user weight there, where a fit's record holds zero. The law here is small
and discrete: ``v`` on every row, ``w`` on phase two only, the level's indicator ``D`` drawn
from the score ``s(v, w)``, and a phase-two probability that reads ``(v, D)``, so the design
is outcome-dependent in the indicator. ``G`` is the oracle ``user(v) E[x e | v, D]``.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pytest
from scipy.special import expit

from cleverly.validation import _weight_calibration as wc
from cleverly.validation import inverse_weight_calibration


def _p_w(v: Any) -> Any:
    return 0.3 + 0.4 * np.asarray(v, dtype=float)


def _score(v: Any, w: Any) -> Any:
    return expit(-0.3 + 0.8 * np.asarray(v, dtype=float) + 0.9 * np.asarray(w, dtype=float))


def _pi(v: Any, d: Any) -> Any:
    return expit(-1.0 + 1.2 * np.asarray(d, dtype=float) + 0.5 * np.asarray(v, dtype=float))


def _user(v: Any) -> Any:
    return 1.0 + np.asarray(v, dtype=float)


def _oracle(v: np.ndarray, d: np.ndarray) -> np.ndarray:
    """``G(v, D) = E[1{w = g} (D/s - 1) | v, D]`` for the groups ``g = w``."""
    out = np.zeros((v.size, 2))
    joint = np.zeros((v.size, 2))
    for w in (0, 1):
        pw = np.where(w == 1, _p_w(v), 1.0 - _p_w(v))
        s = _score(v, w)
        joint[:, w] = pw * np.where(d == 1, s, 1.0 - s)
        out[:, w] = d / s - 1.0
    return out * joint / joint.sum(axis=1, keepdims=True)


def _cohort(n: int, rng: np.random.Generator) -> tuple[np.ndarray, ...]:
    v = rng.binomial(1, 0.5, n)
    w = rng.binomial(1, _p_w(v))
    s = _score(v, w)
    d = rng.binomial(1, s).astype(float)
    return v, w, s, d


def _target(w: np.ndarray, s: np.ndarray, d: np.ndarray, c: np.ndarray) -> np.ndarray:
    """``x e`` on the phase-two rows, zero elsewhere."""
    target = np.zeros((w.size, 2))
    target[np.arange(w.size), w] = d / s - 1.0
    return target * c[:, None]


def _weighted(v: np.ndarray, x: np.ndarray) -> np.ndarray:
    """``user x``, the scale :func:`wc._two_phase_moment` reads."""
    return _user(v)[:, None] * x


def _design(
    v: np.ndarray, d: np.ndarray, c: np.ndarray, pi: np.ndarray, record: bool = False
) -> wc.PhaseTwoDesign:
    """The design at the oracle ``G``; ``record`` zeroes the user weight off phase two, as a
    fit's record holds it."""
    fitted = _weighted(v, _oracle(v, d))
    user = np.where(c.astype(bool), _user(v), 0.0) if record else _user(v)
    return wc.PhaseTwoDesign(
        phase_two=c.astype(bool), user=user, sampling=pi, augment=lambda _: fitted
    )


def _population(
    v: np.ndarray, w: np.ndarray, s: np.ndarray, c: np.ndarray, pi: np.ndarray
) -> np.ndarray:
    """The shipped population term: ``user^2/pi (1 - s)/s`` summed by group on phase two."""
    keep = c.astype(bool)
    term = _user(v[keep]) ** 2 / pi[keep] * (1.0 - s[keep]) / s[keep]
    return np.diag(np.bincount(w[keep], weights=term, minlength=2))


def test_the_sampling_term_is_the_conditional_variance_given_the_cohort() -> None:
    """Over phase-two draws on one cohort, the sampling term's mean and the moment's
    covariance both equal ``sum user^2 (1 - pi)/pi (x e - G)(x e - G)'`` on every row."""
    rng = np.random.default_rng(20261210)
    v, w, s, d = _cohort(600, rng)
    pi = _pi(v, d)
    full = _target(w, s, d, np.ones(v.size))
    residual = full - _oracle(v, d)
    scale = _user(v) ** 2 * (1.0 - pi) / pi
    expected = (residual * scale[:, None]).T @ residual
    reps = 6000
    moments = np.empty((reps, 2))
    terms = np.zeros((2, 2))
    for r in range(reps):
        c = rng.binomial(1, pi).astype(float)
        moments[r], term = wc._two_phase_moment(
            _weighted(v, _target(w, s, d, c)), _weighted(v, _oracle(v, d)), _design(v, d, c, pi)
        )
        terms += term / reps
    np.testing.assert_allclose(moments.mean(axis=0), _user(v) @ full, atol=0.6)
    np.testing.assert_allclose(np.diag(terms), np.diag(expected), rtol=0.04)
    np.testing.assert_allclose(np.diag(np.cov(moments.T)), np.diag(expected), rtol=0.06)


def test_the_total_variance_matches_a_monte_carlo_over_cohort_and_phase_two() -> None:
    """Population plus sampling term matches the moment's covariance over both draws; the
    variance without the population term falls short of it."""
    rng = np.random.default_rng(20261211)
    n, reps = 600, 6000
    moments = np.empty((reps, 2))
    total = np.zeros((2, 2))
    sampling_only = np.zeros((2, 2))
    for r in range(reps):
        v, w, s, d = _cohort(n, rng)
        pi = _pi(v, d)
        c = rng.binomial(1, pi).astype(float)
        moments[r], term = wc._two_phase_moment(
            _weighted(v, _target(w, s, d, c)), _weighted(v, _oracle(v, d)), _design(v, d, c, pi)
        )
        total += (_population(v, w, s, c, pi) + term) / reps
        sampling_only += term / reps
    observed = np.diag(np.cov(moments.T))
    assert np.all(np.abs(moments.mean(axis=0)) < 4 * np.sqrt(observed / reps))
    np.testing.assert_allclose(np.diag(total), observed, rtol=0.06)
    # The mutant that drops the population term understates every group's variance.
    assert np.all(np.diag(sampling_only) < 0.8 * observed)


def test_the_record_scale_keeps_the_augmentation_outside_phase_two(
    monkeypatch: Any,
) -> None:
    """With the user weight zero off phase two, as a fit's record holds it, ``member``'s
    moment is still unbiased for ``sum user x e`` and its sampling term matches the moment's
    spread over phase-two draws;
    the mutant that weights the ``+G`` term by the record's zero drops it on the rows outside
    phase two and misses both."""
    rng = np.random.default_rng(20261212)
    v, w, s, d = _cohort(600, rng)
    pi = _pi(v, d)
    full = _user(v) @ _target(w, s, d, np.ones(v.size))
    reps = 3000
    shipped = np.empty((reps, 2))
    mutant = np.empty((reps, 2))
    variance = np.zeros(2)
    for r in range(reps):
        c = rng.binomial(1, pi).astype(float)
        keep = c.astype(bool)
        design = _design(v, d, c, pi, record=True)
        monkeypatch.setattr(wc, "groups", lambda score, weights, floor, fold, k=keep: w[k])
        test = wc.member(
            "propensity[1]",
            "propensity",
            "1",
            "estimated",
            d,
            s,
            np.ones(v.size),
            None,
            bound=(0.0, 1.0),
            clipped=np.zeros(v.size, dtype=bool),
            two_phase=design,
        )
        shipped[r] = [g.moment for g in test.groups]
        # On one cohort the spread is the sampling term's alone: the population term is the
        # cohort draw's share.
        total = np.array([g.moment / g.z for g in test.groups]) ** 2
        variance += (total - np.diag(_population(v, w, s, c, pi))) / reps
        ratio = np.where(keep, 1.0 / pi, 0.0)
        fitted = design.augment(None)
        target = _weighted(v, _target(w, s, d, c))
        mutant[r] = ratio @ target - (design.user * (c * ratio - 1.0)) @ fitted
    spread = shipped.var(axis=0)
    np.testing.assert_allclose(shipped.mean(axis=0), full, atol=4 * np.sqrt(spread.max() / reps))
    np.testing.assert_allclose(variance, spread, rtol=0.12)
    assert np.all(np.abs(mutant.mean(axis=0) - full) > 10 * np.sqrt(mutant.var(axis=0) / reps))


def _enumerated(pi_model: Any) -> tuple[np.ndarray, ...]:
    """Every ``(v, w, D, C)`` cell once, with ``user`` carrying the cell's probability, so a
    moment, linear in ``user``, is its expectation."""
    rows = []
    for v in (0, 1):
        for w in (0, 1):
            pw = _p_w(v) if w else 1.0 - _p_w(v)
            s = float(_score(v, w))
            for d in (0, 1):
                pd_ = s if d else 1.0 - s
                pc = float(_pi(v, d))
                for c in (0, 1):
                    prob = 0.5 * pw * pd_ * (pc if c else 1.0 - pc)
                    rows.append((v, w, d, c, s, prob))
    v, w, d, c, s, prob = (np.array(column) for column in zip(*rows, strict=True))
    v, w, c = v.astype(int), w.astype(int), c.astype(float)
    d = d.astype(float)
    return v, w, d, c, s, prob, pi_model(v, d)


def _expected_moment(fitted_sign: float, drop: bool, weighted: bool) -> np.ndarray:
    # A wrong sampling model: the indicator's coefficient halved and the intercept moved.
    v, w, d, c, s, prob, pi_wrong = _enumerated(
        lambda v, d: expit(-0.6 + 0.6 * d + 0.5 * np.asarray(v, dtype=float))
    )
    sampling = pi_wrong if weighted else np.ones(v.size)
    weight = (_user(v) * prob)[:, None]
    fitted = np.zeros((v.size, 2)) if drop else fitted_sign * weight * _oracle(v, d)
    design = wc.PhaseTwoDesign(
        phase_two=c.astype(bool), user=_user(v) * prob, sampling=sampling, augment=lambda t: t
    )
    moment, _ = wc._two_phase_moment(weight * _target(w, s, d, c), fitted, design)
    return moment


def test_the_augmentation_is_unbiased_under_a_wrong_sampling_model() -> None:
    """With the true ``G`` the shipped sign has mean zero under a wrong ``pi``; the flipped
    sign, the dropped ``G`` term and the unaugmented unweighted moment do not."""
    np.testing.assert_allclose(_expected_moment(1.0, False, True), 0.0, atol=1e-14)
    flipped = _expected_moment(-1.0, False, True)
    dropped = _expected_moment(1.0, True, True)
    unweighted = _expected_moment(1.0, True, False)
    for wrong in (flipped, dropped, unweighted):
        assert np.max(np.abs(wrong)) > 0.02


def test_member_reads_the_augmented_moment_and_its_variance(monkeypatch: Any) -> None:
    """``member`` refers ``m' V^{-1} m`` to chi-square on the hand-computed moment and
    variance; the counts read the design weight ``user/pi``."""
    rng = np.random.default_rng(7)
    v, w, s, d = _cohort(2000, rng)
    pi = _pi(v, d)
    c = rng.binomial(1, pi).astype(float)
    keep = c.astype(bool)
    monkeypatch.setattr(wc, "groups", lambda score, weights, floor, fold: w[keep])
    test = wc.member(
        "propensity[1]",
        "propensity",
        "1",
        "estimated",
        d,
        s,
        np.ones(v.size),
        None,
        bound=(0.0, 1.0),
        clipped=np.zeros(v.size, dtype=bool),
        two_phase=_design(v, d, c, pi),
    )
    moment, term = wc._two_phase_moment(
        _weighted(v, _target(w, s, d, c)), _weighted(v, _oracle(v, d)), _design(v, d, c, pi)
    )
    variance = _population(v, w, s, c, pi) + term
    assert test.reference == "chi_square_two_phase"
    assert test.df == 2
    assert test.statistic == pytest.approx(float(moment @ np.linalg.solve(variance, moment)))
    assert [g.moment for g in test.groups] == pytest.approx(list(moment))
    design_weight = _user(v[keep]) / pi[keep]
    for g, group in enumerate(test.groups):
        assert group.observed == pytest.approx(np.sum((design_weight * d[keep])[w[keep] == g]))
    assert not test.finding  # descriptive until the P0-C pilot
    with pytest.raises(ValueError, match="draws"):
        wc.member(
            "propensity[1]",
            "propensity",
            "1",
            "estimated",
            d,
            s,
            np.ones(v.size),
            None,
            bound=(0.0, 1.0),
            clipped=np.zeros(v.size, dtype=bool),
            draws=100,
            seed=1,
            two_phase=_design(v, d, c, pi),
        )


@pytest.fixture(scope="module")
def fitted() -> Any:
    from sklearn.linear_model import LinearRegression, LogisticRegression

    from cleverly.estimators import TMLE
    from tests.unit import _two_phase_support as law

    estimator = TMLE(
        outcome_learner=LogisticRegression(max_iter=1000),
        treatment_learner=LogisticRegression(max_iter=1000),
        sampling_learner=LogisticRegression(max_iter=1000),
        phase_one_learner=LinearRegression(),
        cross_fit=True,
        n_folds=3,
        random_state=0,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return estimator.fit(
            law.cohort(1500, 5),
            outcome="Y",
            treatment="A",
            covariates=["W1", "W2"],
            phase_two="C",
            phase_one=["W1", "Y"],
        ).single()


def test_a_two_phase_fit_reads_the_augmented_reference(fitted: Any) -> None:
    reading = inverse_weight_calibration(fitted)
    assert reading.tests
    assert reading.reference == "chi_square_two_phase"
    assert wc.IW_TWO_PHASE in reading.cannot_show
    phase_two = int(fitted.data.two_phase.n_phase_two)
    for test in reading.tests:
        assert test.tested
        assert test.reference == "chi_square_two_phase"
        assert not test.finding
        assert 0.0 <= test.p_value <= 1.0
        assert sum(group.n for group in test.groups) <= phase_two
    with pytest.raises(ValueError, match="draws"):
        inverse_weight_calibration(fitted, draws=200)


def test_the_nuisance_report_reads_a_two_phase_fit(fitted: Any) -> None:
    from cleverly.validation import nuisance_diagnostics

    text = " ".join(str(nuisance_diagnostics(fitted).summary()).split())
    from cleverly._summary import vocabulary

    assert vocabulary.WEIGHT_TWO_PHASE in text
