"""The joint test of projection coefficients holds its size on exact finite designs (X319).

Each design draws normal errors, builds the shipped corrected curves as a linear map of the
residuals, and compares the statistic with the critical value of the shipped reference.  The
chi-square reference and a Hotelling reference with a matched df are the controls.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
from scipy import stats

from cleverly.inference import _joint_reference as module
from cleverly.inference import _projection_leverage as leverage
from cleverly.inference._joint_reference import joint_p_value
from cleverly.inference._projection_leverage import (
    DecidingDesign,
    PooledCovariance,
    ScorePiece,
    UnitVariances,
    correct,
)

SAMPLES = 20_000

#: Three standard errors, which join that of the samples (0.0015 at 0.05) and that of the
#: reference's own critical value (up to 4% of the p-value).
TOLERANCE = {0.05: 0.0075, 0.01: 0.0025}


class Design:
    """A finite design: terms, units and weights, with the shipped record and curves.

    The first ``untested`` terms are fitted and left out of the joint statistic.
    """

    def __init__(
        self,
        terms: np.ndarray,
        unit: np.ndarray | None = None,
        weight: np.ndarray | None = None,
        untested: int = 0,
    ) -> None:
        n, q = terms.shape
        self.tested = np.eye(q)[untested:]
        weight = np.ones(n) if weight is None else weight
        self.terms, self.weight, self.unit = terms, weight, unit
        self.bread = np.linalg.inv((weight[:, None] * terms).T @ terms)
        units = np.arange(n) if unit is None else unit
        starts = np.flatnonzero(np.r_[True, np.diff(units) > 0])
        maker = np.eye(n) - terms @ self.bread @ (weight[:, None] * terms).T
        maps = np.empty((starts.size, q, n))
        for row in range(n):
            corrected = self.correct(np.eye(n)[row])
            maps[:, :, row] = np.add.reduceat(corrected.curve, starts, axis=0)
        self.maps = maps @ maker
        self.record: DecidingDesign = corrected.design

    def correct(self, residual: np.ndarray):  # type: ignore[no-untyped-def]
        n, q = self.terms.shape
        piece = ScorePiece(
            design=self.terms[:, None, :],
            score=self.weight[:, None],
            pull=np.ones((n, 1)),
            residual=residual[:, None],
            covariance=PooledCovariance(np.eye(1), None),
            loading=np.eye(q),
            fold=None,
        )
        # The clustered variance has a divisor that this factor cancels, and it has its own test.
        with patch.object(leverage, "_centring_factor", lambda codes, mass: np.ones(codes.size)):
            return correct([piece], np.eye(q), n, cluster=self.unit)

    def statistics(self, samples: int = SAMPLES) -> np.ndarray:
        """The joint statistic of every term under the null, one per sample of normal errors."""
        rng = np.random.default_rng(3)
        n = self.terms.shape[0]
        out = []
        for start in range(0, samples, 1000):
            errors = rng.normal(size=(min(1000, samples - start), n))
            score = errors @ (self.weight[:, None] * self.terms)
            units = np.tensordot(errors, self.maps, axes=(1, 2))
            covariance = np.einsum("mgp,mgq->mpq", units, units)
            # The tested coefficients: the pieces above load on the scores and not on them.
            load = self.tested @ self.bread
            read = score @ load.T
            solved = np.linalg.solve(load @ covariance @ load.T, read[:, :, None])[:, :, 0]
            out.append(np.einsum("mp,mp->m", read, solved))
        return np.concatenate(out)

    def critical(self, level: float) -> float:
        """The statistic whose shipped p-value is ``level``."""
        q, load = len(self.tested), self.tested @ self.bread

        def gap(statistic: float) -> float:
            return math.log(joint_p_value(statistic, self.record, load).value / level)

        # Secant steps on the log p-value, which is close to linear in the statistic's root.
        near = math.sqrt(stats.chi2.isf(level, q))
        far, step = near * 1.3, gap(near**2)
        for _ in range(8):
            value = gap(far**2)
            if abs(value) < 0.005:
                break
            near, far, step = far, far - value * (far - near) / (value - step), value
        else:
            raise AssertionError("the critical value did not converge")
        return far**2


def thin_rows(
    held: int, terms: int, thin: int, *, n: int = 240, spread: float | None = None
) -> Design:
    rng = np.random.default_rng(1)
    blocks = np.array([[float(i // held == j) for j in range(thin)] for i in range(n)])
    weight = None if spread is None else np.exp(spread * rng.normal(size=n))
    return Design(
        np.concatenate([blocks, rng.normal(size=(n, terms - thin))], axis=1), None, weight
    )


def clusters(
    count: int, terms: int, *, rows: int = 4, thin: bool = False, spread: float | None = None
) -> Design:
    rng = np.random.default_rng(1)
    unit = np.repeat(np.arange(count), rows)
    x = rng.normal(size=(unit.size, terms)) + rng.normal(size=(count, terms))[unit]
    if thin:
        x[:, 0] = unit < 5
    weight = None if spread is None else np.exp(spread * rng.normal(size=count))[unit]
    return Design(x, unit, weight)


def factor(count: int, levels: int, *, rows: int = 4) -> Design:
    """An intercept that is not tested and a factor set by the unit, ``count / levels`` a level."""
    unit = np.repeat(np.arange(count), rows)
    held = unit % levels
    blocks = [np.ones(unit.size), *(held == level for level in range(1, levels))]
    terms = np.column_stack(blocks).astype(float)
    return Design(terms, None if rows == 1 else unit, untested=1)


SIZED = {
    "40 clusters, a factor of 8 levels": lambda: factor(40, 8),
    "40 clusters, a factor of 10 levels": lambda: factor(40, 10),
    "60 clusters, a factor of 12 levels": lambda: factor(60, 12),
    "a factor of three levels of four rows": lambda: factor(12, 3, rows=1),
    "a factor of five levels of four rows": lambda: factor(20, 5, rows=1),
    "one thin term of five rows, 2 terms": lambda: thin_rows(5, 2, 1),
    "one thin term of five rows, 5 terms": lambda: thin_rows(5, 5, 1),
    "one thin term of five rows, 8 terms": lambda: thin_rows(5, 8, 1),
    "one thin term of four rows, 5 terms": lambda: thin_rows(4, 5, 1),
    "one thin term of nine rows, 5 terms": lambda: thin_rows(9, 5, 1),
    "four thin terms of five rows, 8 terms": lambda: thin_rows(5, 8, 4),
    "all three terms thin, nine rows each": lambda: thin_rows(9, 3, 3, n=27),
    "60 clusters, 3 dense terms": lambda: clusters(60, 3),
    "60 clusters, 5 dense terms": lambda: clusters(60, 5),
    "60 clusters, 8 dense terms": lambda: clusters(60, 8),
    "100 clusters, 8 dense terms": lambda: clusters(100, 8),
}

WEIGHTED = {
    "thin terms with row weights": lambda: thin_rows(12, 8, 4, spread=0.5),
    "dense terms with cluster weights": lambda: clusters(60, 8, spread=0.5),
}


@pytest.fixture(scope="module", params=SIZED)
def sized(request: pytest.FixtureRequest) -> Iterator[tuple[Design, np.ndarray]]:
    design = SIZED[request.param]()
    yield design, design.statistics()


@pytest.mark.parametrize("level", [0.05, 0.01])
def test_the_reference_holds_its_size_where_the_chi_square_does_not(
    sized: tuple[Design, np.ndarray], level: float
) -> None:
    design, statistics = sized
    size = np.mean(statistics > design.critical(level))
    assert abs(size - level) <= TOLERANCE[level]
    plain = np.mean(statistics > stats.chi2.isf(level, len(design.tested)))
    assert plain > level + TOLERANCE[level]


def test_a_reference_of_the_tested_terms_alone_rejects_too_often(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The mutation: a law that leaves the fitted intercept out of the residuals."""
    design = factor(40, 10)
    statistics = design.statistics()
    whitened = module._whitened

    def reduced(*args: Any) -> Any:
        white, tested, drawn = whitened(*args)
        return tested @ white, np.eye(len(tested)), drawn

    monkeypatch.setattr(module, "_whitened", reduced)
    assert np.mean(statistics > design.critical(0.05)) > 0.05 + TOLERANCE[0.05]


@pytest.mark.parametrize("name", WEIGHTED)
def test_unequal_weights_do_not_raise_the_size(name: str) -> None:
    design = WEIGHTED[name]()
    assert np.mean(design.statistics() > design.critical(0.05)) <= 0.05 + TOLERANCE[0.05]


def test_a_matched_hotelling_reference_misses_with_several_thin_terms() -> None:
    """The mutation: one df, that of the thinnest term, put on the whole statistic."""
    design = thin_rows(5, 4, 4, n=40)
    statistics = design.statistics()
    nu, q = 4, 4
    hotelling = stats.f.isf(0.05, q, nu - q + 1) * nu * q / (nu - q + 1)
    assert abs(np.mean(statistics > design.critical(0.05)) - 0.05) <= TOLERANCE[0.05]
    assert np.mean(statistics > hotelling) < 0.05 - TOLERANCE[0.05]


@pytest.mark.parametrize(
    ("count", "terms", "thin"), [(24, 4, False), (24, 4, True), (38, 6, False), (38, 6, True)]
)
def test_few_clusters_read_the_larger_of_two_references(count: int, terms: int, thin: bool) -> None:
    """Below 40 clusters the test is the larger of its own law's p-value and Hotelling's.

    The mutation reads the thin term's own df as the design's: with one term on five clusters
    the size then falls under half the level, or no reference exists.
    """
    design = clusters(count, terms, rows=10, thin=thin)
    statistics = design.statistics()
    own = design.critical(0.05)

    def bound(nu: float) -> float:
        if nu - terms + 1 <= 0:
            return math.inf
        scale = nu * terms / (nu - terms + 1)
        return float(stats.f.isf(0.05, terms, nu - terms + 1) * scale)

    size = np.mean(statistics > max(own, bound(count - 2)))
    assert 0.03 <= size <= 0.05 + TOLERANCE[0.05]
    if thin:
        assert np.mean(statistics > max(own, bound(4))) < 0.03


@pytest.fixture(scope="module")
def thin_design() -> Design:
    return thin_rows(5, 5, 1)


def test_two_calls_agree_to_the_bit(thin_design: Design) -> None:
    first, second = (joint_p_value(20.0, thin_design.record, np.eye(5)) for _ in range(2))
    assert first == second


def test_the_reference_does_not_depend_on_the_coding(thin_design: Design) -> None:
    turn = np.random.default_rng(4).normal(size=(5, 5))
    plain = joint_p_value(20.0, thin_design.record, np.eye(5)).value
    turned = joint_p_value(20.0, thin_design.record, turn).value
    assert turned == pytest.approx(plain, rel=0.05)


def test_many_small_units_give_the_chi_square_to_the_bit() -> None:
    rng = np.random.default_rng(2)
    n = 4000
    terms = rng.uniform(-1.0, 1.0, size=(n, 3))
    piece = ScorePiece(
        design=terms[:, None, :],
        score=np.ones((n, 1)),
        pull=np.ones((n, 1)),
        residual=rng.normal(size=(n, 1)),
        covariance=PooledCovariance(np.eye(1), None),
        loading=np.eye(3),
        fold=None,
    )
    record = correct([piece], np.eye(3), n).design
    read = joint_p_value(7.5, record, np.eye(3))
    assert read == (float(stats.chi2.sf(7.5, 3)), False)


@pytest.mark.parametrize("held", [4, 5])
def test_a_far_statistic_is_never_below_the_thin_terms_own_p_value(
    held: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The largest squared t among the terms is at most the statistic, so t(K - 1) is a floor.

    Two controls fail it: the mean plus two standard errors as the bound, and an error taken
    on averages that were not divided by their largest first, whose squares underflow.
    """
    record = thin_rows(held, 5, 1).record

    def reads(seeds: int) -> list[bool]:
        out = []
        for statistic in (3e3, 1e4, 1e5, 1e6):
            floor = 2.0 * stats.t.sf(math.sqrt(statistic), held - 1)
            for seed in range(seeds):
                monkeypatch.setattr(module, "_SEED", seed)
                out.append(joint_p_value(statistic, record, np.eye(5)).value >= floor)
        return out

    assert all(reads(20))

    def normal_bound(averages: np.ndarray) -> float:
        error = float(np.std(averages, ddof=1)) / math.sqrt(averages.size)
        return float(averages.mean()) + 2.0 * error

    def unscaled(averages: np.ndarray) -> bool:
        error = float(np.std(averages, ddof=1)) / math.sqrt(averages.size)
        return error <= module.RESOLVED_ERROR * float(averages.mean())

    with monkeypatch.context() as control:
        control.setattr(module, "_upper_bound", normal_bound)
        assert not all(reads(5))
    with monkeypatch.context() as control:
        control.setattr(module, "_resolved", unscaled)
        assert not all(reads(5))


def test_the_bound_is_the_empirical_bernstein_one() -> None:
    """By hand, with ``log = ln(2 * 5 / 0.01) = 6.907755`` and 1,001 averages.

    One average is 1 and the others are 0, so the mean and the variance are ``1 / 1001``.  The
    bound is ``0.000999 + sqrt(2 * 0.000999 * 6.907755 / 1001) + 7 * 6.907755 / 3000``.
    """
    averages = np.zeros(1001)
    averages[0] = 1.0
    assert module._upper_bound(averages) == pytest.approx(0.0208303, abs=1e-6)
    assert module._upper_bound(np.ones(5)) == 1.0


@pytest.mark.parametrize("seed", range(10))
def test_a_tested_term_without_variance_is_refused(seed: int) -> None:
    """Its variance is rounding error once it is read through the eigenvectors of the rest."""
    rng = np.random.default_rng(seed)
    factors = rng.normal(size=(60, 1, 5))
    factors[:, :, 2] = 0.0
    twin = rng.normal(size=(60, 1, 5)) * np.array([1.0, 1e-9, 1e7, 1.0, 1.0])
    twin[:, :, 3] = twin[:, :, 1]
    for held, tested in ((factors, np.eye(5)[1:4]), (twin, np.array([[0, 1.0, 0, -1.0, 0]]))):
        units = UnitVariances(60, 5, 1)
        units.add_factors(np.arange(60), held, units.next_piece(1))
        with pytest.raises(np.linalg.LinAlgError):
            joint_p_value(8.0, DecidingDesign(units, units), tested)
    # The dead term does not stop a test of the others.
    units = UnitVariances(60, 5, 1)
    units.add_factors(np.arange(60), factors, units.next_piece(1))
    assert 0.0 < joint_p_value(8.0, DecidingDesign(units, units), np.eye(5)[[0, 1]]).value < 0.1


def test_a_singular_working_variance_is_refused(thin_design: Design) -> None:
    repeated = np.array([[0.0, 1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0, 0.0]])
    with pytest.raises(np.linalg.LinAlgError):
        joint_p_value(5.0, thin_design.record, repeated)


def test_a_dead_coefficient_does_not_refuse_the_term_that_loads_on_it() -> None:
    factors = np.random.default_rng(0).normal(size=(60, 1, 3))
    factors[:, :, 2] = 0.0
    units = UnitVariances(60, 3, 1)
    units.add_factors(np.arange(60), factors, units.next_piece(1))
    design = DecidingDesign(units, units)
    plain = joint_p_value(8.0, design, np.eye(3)[:2]).value
    loaded = np.array([[1.0, 0.0, 1e7], [0.0, 1.0, 0.0]])
    assert joint_p_value(8.0, design, loaded).value == pytest.approx(plain, rel=1e-6)
