"""The leverage correction under a replicate variance, on exact finite designs (X336).

Each design fits a weighted regression by hand, so the intermediate curve is a linear map of the true
errors.  The expectation, the degrees of freedom and the joint law of the shipped replicate
covariance then follow from matrices.  ``test_replicate_projection_fits.py`` reads whole fits.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace
from functools import cached_property
from typing import Any

import numpy as np
import pytest
from scipy import stats

from cleverly.data.replicates import ReplicateWeights
from cleverly.inference import _joint_reference as joint
from cleverly.inference import _projection_leverage as leverage
from cleverly.inference._joint_reference import joint_p_value
from cleverly.inference._projection_leverage import (
    Corrected,
    PooledCovariance,
    ReplicateForm,
    ScorePiece,
    _linear_correct,
)
from cleverly.inference.replicate import _centre, replicate_covariance, replicate_statistics
from tests.unit.test_replicate_weights import _brr, _jk1, _jkn

UNITS = 40
APART = (0, 3, 6, 9, 12, 15, 18)
FILLED = tuple(range(8))
MIXED = (0, 1, 2, 5, 9, 14, 21, 30)

#: Three standard errors of the samples, joined with those of the reference's critical value.
TOLERANCE = {0.05: 0.0075, 0.01: 0.0025}


def _bootstrap(psu: np.ndarray, stratum: np.ndarray, count: int = 200) -> np.ndarray:
    """Rescaled bootstrap multipliers: ``H - 1`` draws of the ``H`` units of each stratum."""
    rng = np.random.default_rng(4)
    out = np.zeros((UNITS, count))
    unit = np.unique(psu, return_index=True)[1]
    for h in np.unique(stratum):
        held = np.flatnonzero(stratum[unit] == h)
        size = held.size
        draws = rng.multinomial(size - 1, np.full(size, 1.0 / size), size=count)
        out[held] = draws.T * size / (size - 1)
    return out[psu]


def replicates(kind: str, psu: np.ndarray, *, mse: bool = True, fpc: float = 1.0) -> Any:
    """The resolved design ``kind`` on the units ``psu``."""
    pairs, fours = psu // 2, psu // 4
    multipliers, scale, rscale = {
        "JK1": lambda: (_jk1(psu), (UNITS - 1) / UNITS, 1.0),
        "JKn pairs": lambda: (_jkn(psu, pairs), 1.0, 0.5),
        "JKn fours": lambda: (_jkn(psu, fours), 1.0, 0.75),
        "BRR": lambda: (_brr(psu, pairs, UNITS // 2), 1.0, None),
        "Fay": lambda: (_brr(psu, pairs, UNITS // 2, low=0.3), 1.0 / 0.7**2, None),
        "bootstrap": lambda: (_bootstrap(psu, fours), 1.0, None),
        "pairs": lambda: (_jk1(pairs), (UNITS // 2 - 1) / (UNITS // 2), 1.0),
    }[kind]()
    count = multipliers.shape[1]
    factor = 1.0 / count if rscale is None else rscale
    return ReplicateWeights(
        multipliers=multipliers,
        scale=scale,
        rscales=np.full(count, factor * fpc),
        mse=mse,
        type="other",
        rho=None,
        columns=tuple(str(r) for r in range(count)),
        degf=None,
        groups=psu,
        group_source="id",
        strata=None,
        fay_adjusted=False,
        indicator=None,
        positive=np.ones(psu.size, dtype=bool),
    )


class Regression:
    """A weighted regression on ``(1, x, v)``, with ``v`` 1 on the units ``thin`` alone.

    The errors are standard normal, which is the working law of the correction.
    """

    def __init__(
        self,
        thin: tuple[int, ...],
        kind: str,
        *,
        weighted: bool = True,
        recode: np.ndarray | None = None,
        calibrated: bool = False,
        alike: bool = False,
        **settings: Any,
    ) -> None:
        rng = np.random.default_rng(1)
        self.psu = np.repeat(np.arange(UNITS), rng.integers(2, 9, UNITS))
        n = self.psu.size
        level = np.isin(self.psu, thin).astype(float)
        x = rng.normal(size=n)
        if alike:
            # Every unit then holds the same rows, and ``x`` tells nothing of the level.
            self.psu, x = np.repeat(np.arange(UNITS), 5), np.tile(np.arange(-2.0, 3.0), UNITS)
            n, level = self.psu.size, np.isin(self.psu, thin).astype(float)
        terms = np.column_stack([np.ones(n), x, level])
        self.terms = terms if recode is None else terms @ recode
        self.weight = np.exp(rng.normal(0.0, 0.5, n)) if weighted else np.ones(n)
        self.replicates = replicates(kind, self.psu, **settings)
        if calibrated:
            self._calibrate(rng.normal(size=n))
        lifted = self.weight[:, None] * self.terms
        self.gram = lifted.T @ self.terms / n
        #: The coefficients' errors, and the residuals, as maps of the true errors.
        self.solve = np.linalg.solve(self.gram * n, lifted.T)
        self.residual = np.eye(n) - self.terms @ self.solve

    def _calibrate(self, noise: np.ndarray) -> None:
        """Rake each replicate to the full-sample totals of a constant and a covariate."""
        margin = np.column_stack([np.ones(self.psu.size), self.terms[:, 1] + noise])
        total, moved = self.weight @ margin, self.replicates.multipliers.copy()
        for column in moved.T:
            held = margin * (self.weight * column)[:, None]
            column *= 1.0 + margin @ np.linalg.solve(held.T @ margin, total - held.sum(axis=0))
        self.replicates = replace(self.replicates, multipliers=moved)

    @cached_property
    def fitted(self) -> Corrected:
        """The linear correction of residuals that are all 1."""
        n, p = self.terms.shape
        piece = ScorePiece(
            design=self.terms[:, None, :],
            score=self.weight[:, None],
            pull=np.ones((n, 1)),
            residual=np.ones((n, 1)),
            covariance=PooledCovariance(np.eye(1), None),
            loading=np.eye(p),
            fold=None,
        )
        return _linear_correct([piece], self.gram, n, cluster=self.psu, replicates=self.replicates)

    @cached_property
    def deviations(self) -> np.ndarray:
        """``(p, R, n)``: the scaled replicate deviations of the curve, by true error."""
        n, p = self.terms.shape
        curves = self.fitted.curve[:, :, None] * self.residual[:, None, :]
        rw = self.replicates
        totals, full = replicate_statistics(curves.reshape(n, -1), rw)
        scaled = _centre(totals, full, rw) * np.sqrt(rw.scale * rw.rscales)[:, None]
        return np.moveaxis(scaled.reshape(-1, p, n), 1, 0)

    @property
    def expected(self) -> np.ndarray:
        """The expectation of the linear replicate covariance."""
        return np.tensordot(self.deviations, self.deviations, axes=([1, 2], [1, 2]))

    @cached_property
    def shares(self) -> np.ndarray:
        """``A_gg``: what the design gives a unit of variance 1."""
        n = self.psu.size
        sizes = np.bincount(self.psu)
        single = (self.psu[:, None] == np.arange(UNITS)) / sizes
        return np.asarray(n**2 * np.diag(replicate_covariance(single, self.replicates)))

    @property
    def target(self) -> np.ndarray:
        """What the design reports on the true errors, in expectation."""
        return np.asarray((self.solve * self.shares[self.psu]) @ self.solve.T)

    def error(self) -> float:
        """The largest relative error of the expected variances and covariances."""
        spread = np.sqrt(np.diag(self.target))
        return float(np.max(np.abs(self.expected - self.target) / np.outer(spread, spread)))


LAYOUTS = {"apart": APART, "mixed": MIXED, "filled": FILLED}
KINDS = ("JK1", "JKn pairs", "JKn fours", "BRR", "Fay", "bootstrap")


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("kind", KINDS)
def test_the_form_expects_what_the_design_reports_on_true_errors(kind: str, layout: str) -> None:
    assert Regression(LAYOUTS[layout], kind).error() < 1e-10


@pytest.mark.parametrize("kind", ["JKn pairs", "BRR", "bootstrap"])
@pytest.mark.parametrize("settings", [{"mse": False}, {"fpc": 0.3}, {"mse": False, "fpc": 0.3}])
def test_the_centre_and_a_finite_population_correction_are_the_designs(
    kind: str, settings: dict[str, Any]
) -> None:
    case = Regression(FILLED, kind, **settings)
    assert case.error() < 1e-10
    if "fpc" in settings:
        full = Regression(FILLED, kind, **{**settings, "fpc": 1.0})
        assert case.target == pytest.approx(0.3 * full.target, rel=1e-10)


@pytest.mark.parametrize("mse", [True, False])
def test_a_replicate_without_a_factor_moves_nothing(mse: bool) -> None:
    case = Regression(FILLED, "JKn pairs", mse=mse)
    plain, rw = case.expected, case.replicates
    idle = Regression(FILLED, "JKn pairs", mse=mse)
    idle.replicates = replace(
        rw,
        multipliers=np.column_stack([rw.multipliers, 1.0 + idle.psu % 5]),
        rscales=np.append(rw.rscales, 0.0),
        columns=(*rw.columns, "idle"),
    )
    assert idle.error() < 1e-10
    assert idle.expected == pytest.approx(plain, rel=1e-10)


def test_terms_of_very_different_size_keep_the_expectation() -> None:
    """The variances of the coefficients differ by a factor of 1e16, and none is off the range."""
    size = np.diag([1e-4, 1.0, 1e4])
    case = Regression(FILLED, "BRR", recode=size)
    assert case.error() < 1e-8
    plain = Regression(FILLED, "BRR").fitted.curve
    assert case.fitted.curve @ size == pytest.approx(plain, rel=1e-7)


@pytest.mark.parametrize("kind", ["JKn pairs", "bootstrap"])
def test_a_piece_that_solves_nothing_enters_the_form(kind: str) -> None:
    """The curve of a continuous dose holds an initial residual, which no equation pulled."""
    case = Regression(FILLED, kind)
    n, p = case.terms.shape
    spread = 0.5 + np.arange(n) % 3

    def curve(solved: float, free: float) -> np.ndarray:
        shared: dict[str, Any] = {"score": case.weight[:, None], "loading": np.eye(p)}
        shared["design"] = case.terms[:, None, :]
        ones = np.ones((n, 1))
        pieces = [
            ScorePiece(
                pull=ones,
                residual=solved * ones,
                covariance=PooledCovariance(np.eye(1), None),
                **shared,
            ),
            ScorePiece(
                pull=None,
                residual=free * ones,
                covariance=PooledCovariance(np.eye(1), spread[:, None]),
                solves=False,
                **shared,
            ),
        ]
        return _linear_correct(
            pieces, case.gram, n, cluster=case.psu, replicates=case.replicates
        ).curve

    parts = [
        curve(1.0, 0.0)[:, :, None] * case.residual[:, None, :],
        curve(0.0, 1.0)[:, :, None] * np.diag(spread)[:, None, :],
    ]
    found = np.zeros((p, p))
    for part in parts:
        rw = case.replicates
        totals, full = replicate_statistics(part.reshape(n, -1), rw)
        moved = _centre(totals, full, rw) * np.sqrt(rw.scale * rw.rscales)[:, None]
        moved = moved.reshape(-1, p, n)
        found += np.einsum("rpe,rqe->pq", moved, moved)
    held = case.solve * (case.shares[case.psu] * (1.0 + spread**2))
    assert found == pytest.approx(held @ case.solve.T, rel=1e-9)


def test_multipliers_that_differ_in_a_unit_read_its_mean() -> None:
    case = Regression(FILLED, "JKn pairs", calibrated=True)
    held = np.array([np.ptp(case.replicates.multipliers[case.psu == g], axis=0) for g in range(9)])
    assert held.max() > 0.05
    assert 1e-8 < case.error() < 0.02


def _clustered_curve(patch: pytest.MonkeyPatch) -> None:
    """The unit roots alone, which correct the clustered variance."""
    original = ReplicateForm.__init__

    def unmatched(self: ReplicateForm, columns: Any, blocks: Any, working: Any) -> None:
        original(self, columns, blocks, working)
        self.change = np.eye(self.change.shape[0])

    patch.setattr(ReplicateForm, "__init__", unmatched)


def _first_order(patch: pytest.MonkeyPatch) -> None:
    original = leverage._unit_roots

    def flat(variance: Any, pull: Any, total: Any) -> Any:
        roots, *rest = original(variance, pull, total)
        return np.broadcast_to(np.eye(roots.shape[-1]), roots.shape).copy(), *rest

    patch.setattr(leverage, "_unit_roots", flat)
    _clustered_curve(patch)


def _one_cross_term(patch: pytest.MonkeyPatch) -> None:
    original = ReplicateForm._expected

    def half(self: ReplicateForm, blocks: Any) -> np.ndarray:
        full = original(self, blocks)
        for units, maps, variance, pull in blocks:
            columns = self.columns[units]
            pulled = np.tensordot(columns, maps @ pull, axes=(0, 0))
            along = np.tensordot(columns, maps @ variance, axes=(0, 0))
            cross = np.tensordot(pulled, along, axes=([0, 2], [0, 2]))
            full = full + (cross + cross.T) / 2.0
        return full

    patch.setattr(ReplicateForm, "_expected", half)


@pytest.mark.parametrize("mutation", [_clustered_curve, _first_order, _one_cross_term])
def test_each_part_of_the_expectation_is_needed(
    mutation: Callable[[pytest.MonkeyPatch], None], monkeypatch: pytest.MonkeyPatch
) -> None:
    mutation(monkeypatch)
    assert Regression(FILLED, "JKn pairs").error() > 0.02


# ---- Combinations the design does not show ------------------------------------------------------


def test_a_level_whose_units_are_deleted_together_is_not_shown() -> None:
    """The fitted total of the level is 0, and each replicate reads that total alone."""
    alike: dict[str, Any] = {"weighted": False, "alike": True}
    design = Regression((0, 1), "pairs", **alike).fitted.design
    assert not any(np.abs(form).max() > 1e-12 for form in design.lost)
    level, slope = np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0])
    assert design.unestimable_shares(level)[0] > 0.9
    assert design.unestimable_shares(slope)[0] < 0.01
    # Coded by cells, the level is one coefficient and the form gives it exactly nothing.
    cells = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 1.0]])
    coded = Regression((0, 1), "pairs", recode=cells, **alike).fitted.design
    found = coded.deciding_dfs(np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]))
    assert found[0] == 0.0 and found[1] > 5.0
    # Units that differ leave a small total, which one replicate reads.
    uneven = Regression((0, 1), "pairs").fitted.design
    assert uneven.deciding_dfs(level)[0] < 2.0


def test_a_strong_finite_population_correction_does_not_withhold() -> None:
    level = np.array([0.0, 0.0, 1.0])
    full, small = (
        Regression(APART, "JKn pairs", fpc=fpc).fitted.design.deciding_dfs(level)[0]
        for fpc in (1.0, 1e-6)
    )
    assert small == pytest.approx(full, rel=1e-6) and small > 3.0


@pytest.mark.parametrize("tile", [None, 6 * 8 * 40 * 7])
def test_many_combinations_read_what_each_reads_alone(
    tile: int | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    design = Regression(MIXED, "bootstrap").fitted.design
    a = np.random.default_rng(3).normal(size=(30, 3))
    alone = [design.deciding_dfs(row)[0] for row in a]
    if tile is not None:
        # The matrices are then read a few columns at a time.
        monkeypatch.setattr(leverage.node_arms, "TILE_BYTES", tile)
    assert design.deciding_dfs(a) == pytest.approx(alone, rel=1e-9)


RECODE = np.array([[1.0, 0.3, 0.0], [0.0, -2.0, 0.5], [0.4, 0.0, 1e4]])


def test_a_new_basis_moves_the_curve_as_the_coefficients() -> None:
    """``terms @ recode`` has the coefficients ``recode^-1 beta``."""
    plain = Regression(FILLED, "bootstrap").fitted.curve
    turned = Regression(FILLED, "bootstrap", recode=RECODE).fitted.curve
    assert turned @ RECODE.T == pytest.approx(plain, rel=1e-7, abs=1e-9)


def test_a_triangular_root_would_depend_on_the_basis(monkeypatch: pytest.MonkeyPatch) -> None:
    original = leverage._power

    def triangular(values: Any, vectors: Any, kept: Any, power: float) -> Any:
        root = original(values, vectors, kept, power)
        if power != -0.5 or not np.all(kept):
            return root
        return np.linalg.cholesky(root @ root)

    monkeypatch.setattr(leverage, "_power", triangular)
    plain = Regression(FILLED, "bootstrap").fitted.curve
    order = np.eye(3)[[2, 0, 1]]
    turned = Regression(FILLED, "bootstrap", recode=order).fitted.curve
    assert np.max(np.abs(turned @ order.T - plain)) > 1e-3 * np.max(np.abs(plain))


READ = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.5, 0.0]])


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("kind", KINDS)
def test_the_degrees_of_freedom_match_two_moments(kind: str, layout: str) -> None:
    case = Regression(LAYOUTS[layout], kind)
    found = case.fitted.design.deciding_dfs(READ)
    for combination, df in zip(READ, found, strict=True):
        root = np.tensordot(combination, case.deviations, axes=1)
        moment = root @ root.T
        assert df == pytest.approx(np.trace(moment) ** 2 / np.sum(moment**2), rel=1e-8)
    if layout == "filled" and kind == "JKn pairs":
        # The eight units fill four strata, so the count is not the seven of the unit rule.
        assert found[1] < 4.5
        assert replace(case.fitted.design, form=None).deciding_dfs(READ)[1] > 5.5


def test_many_combinations_read_the_same_degrees_of_freedom(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    design = Regression(MIXED, "BRR").fitted.design
    many = np.random.default_rng(0).normal(size=(50, 3))
    shared = design.deciding_dfs(many)
    single = np.array([design.deciding_dfs(row)[0] for row in many])
    assert shared == pytest.approx(single, rel=1e-9)
    monkeypatch.setattr(leverage.node_arms, "TILE_BYTES", 1)
    assert design.deciding_dfs(many) == pytest.approx(shared, rel=1e-9)


def test_a_design_without_variance_gives_no_degrees_of_freedom() -> None:
    """Replicates that delete nothing of the thin units leave their level without a variance."""
    case = Regression((0, 1), "JKn pairs")
    fixed = case.replicates.multipliers.copy()
    # Rounded weights leave a small trace of variance.
    fixed[case.psu < 2] = 1.0 + 0.003 * np.sign(fixed[case.psu < 2] - 1.0)
    case.replicates = replace(case.replicates, multipliers=fixed)
    thin = case.psu < 2
    middle = np.average(case.terms[thin, 1], weights=case.weight[thin])
    combinations = np.array([[1.0, middle, 1.0], [1.0, 0.0, 0.0]])
    level, dense = case.fitted.design.deciding_dfs(combinations)
    assert level == 0.0 and dense > 15.0


def test_a_combination_outside_the_kept_range_is_withheld() -> None:
    """Two columns that nearly agree leave a difference below the cut, in one unit alone."""
    count, small = 40, 1e-6
    noise = np.zeros(count)
    noise[0] = 1.0
    x = np.full(count, 1.0 / np.sqrt(count))
    working = leverage.UnitVariances(count, 2)
    pairs = np.array([[[a, a], [a, a]] for a in x**2])
    pairs[:, 1, 1] += small**2 * noise
    working.add(np.arange(count), pairs)
    free = np.zeros((count, 2, 2))
    law = leverage.FormBlock(np.arange(count), free + np.eye(2), pairs, free)
    columns = np.sqrt((count - 1) / count) * (np.eye(count) * count / (count - 1) - 1 / (count - 1))
    form = leverage.ReplicateForm(columns, [law], working)
    read = np.array([[1.0, 0.0], [1.0, -1.0]])
    shares = form.unseen_shares(read, working)
    assert shares[0] < 1e-6 and shares[1] > 0.9


# ---- The joint test ---------------------------------------------------------------------------


class Size:
    """The rejection rates of the joint law at the true coefficients."""

    def __init__(self, kind: str, **settings: Any) -> None:
        case = Regression(FILLED, kind, weighted=False, **settings)
        self.design, rng = case.fitted.design, np.random.default_rng(3)
        self.read = np.eye(3)[1:]
        chol = np.linalg.cholesky(case.target[1:, 1:])
        out = []
        for _ in range(20):
            errors = rng.normal(size=(1_000, case.psu.size))
            rows = np.tensordot(errors, case.deviations[1:], axes=(1, 2))
            covariance = rows @ rows.transpose(0, 2, 1)
            # The coefficients are independent of the residuals.
            beta = rng.normal(size=(1_000, 2)) @ chol.T
            solved = np.linalg.solve(covariance, beta[:, :, None])[:, :, 0]
            out.append(np.sum(beta * solved, axis=1))
        self.statistics = np.concatenate(out)

    def at(self, level: float, design: Any = None) -> float:
        """The share of samples whose p-value is at most ``level``."""
        design = self.design if design is None else design
        low, high = 1.0, 40.0
        for _ in range(14):
            middle = math.sqrt(low * high)
            value = joint_p_value(middle**2, design, self.read).value
            low, high = (middle, high) if value > level else (low, middle)
        return float(np.mean(self.statistics > high**2))


@pytest.fixture(
    scope="module",
    params=[("JK1", 1.0), ("JKn pairs", 1.0), ("JKn pairs", 0.7), ("bootstrap", 1.0)],
    ids=lambda case: f"{case[0]}, {case[1]}",
)
def size(request: pytest.FixtureRequest) -> tuple[Size, float]:
    kind, fpc = request.param
    return Size(kind, fpc=fpc), fpc


@pytest.mark.parametrize("level", [0.05, 0.01])
def test_the_joint_law_of_a_design_holds_its_size(size: tuple[Size, float], level: float) -> None:
    assert abs(size[0].at(level) - level) <= TOLERANCE[level]


def test_another_joint_law_misses_the_size(monkeypatch: pytest.MonkeyPatch) -> None:
    case = Size("JKn pairs", fpc=0.7)
    # The law of the clustered variance.
    clustered = case.at(0.01, replace(case.design, form=None))
    assert clustered > 0.01 + 2.0 * TOLERANCE[0.01]
    # Hotelling's at the count of the design alone.
    hotelling = 20.0 * 2.0 / 19.0 * stats.f.isf(0.01, 2, 19)
    assert np.mean(case.statistics > hotelling) > 0.01 + 2.0 * TOLERANCE[0.01]
    # The units' total in place of what the design expects.
    original = leverage.UnitVariances.total
    monkeypatch.setattr(leverage.UnitVariances, "total", lambda self, weights=None: original(self))
    assert abs(case.at(0.05) - 0.05) > 2.0 * TOLERANCE[0.05]


def test_small_units_enter_the_joint_law_by_their_expectation() -> None:
    """The mean of ``S`` is the identity whichever units are drawn."""
    case = Regression(FILLED, "JKn pairs")
    form = case.fitted.design.form
    assert form is not None
    white = np.linalg.inv(np.linalg.cholesky(case.target)) / case.psu.size
    terms = white @ form.whole
    for drawn in (np.ones(UNITS, bool), np.arange(UNITS) < 8, np.arange(UNITS) >= 8):
        law = joint._ReplicateLaw(form, terms, drawn)
        mean = np.mean([law._covariances(250).mean(axis=0) for _ in range(80)], axis=0)
        assert mean == pytest.approx(np.eye(3), abs=0.03)
