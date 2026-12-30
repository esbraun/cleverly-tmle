"""The leverage correction of a projection's coefficients, checked without simulation (X319).

The reference is a dense residual maker: the ``(nR, nR)`` matrix that takes true residuals to
fitted ones.  With it the expected outer product of the corrected scores is an exact matrix
product, so each check compares two closed forms and no draw enters.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from cleverly.inference import _projection_leverage as module
from cleverly.inference._projection_leverage import (
    DecidingCombination,
    EventCovariance,
    PooledCovariance,
    ScorePiece,
    _linear_correct,
    combine,
    correct,
    first_order_curve,
    pooled_covariance,
)
from cleverly.inference.cluster import deciding_clusters_df

ROWS = 60


@dataclass(frozen=True)
class Case:
    """One finite design: ``U`` and ``D`` are read from the piece it builds."""

    design: np.ndarray
    score: np.ndarray
    pull: np.ndarray
    matrix: np.ndarray
    spread: np.ndarray | None
    cluster: np.ndarray | None
    fold: np.ndarray | None

    @property
    def units(self) -> np.ndarray:
        return np.arange(ROWS) if self.cluster is None else self.cluster

    @property
    def sigma(self) -> np.ndarray:
        """The ``(n, R, R)`` working covariances."""
        c = np.ones(self.score.shape) if self.spread is None else self.spread
        return self.matrix[None] * c[:, :, None] * c[:, None, :]

    def piece(self, residual: np.ndarray, **changes: object) -> ScorePiece:
        fields = {
            "design": self.design,
            "score": self.score,
            "pull": self.pull,
            "residual": residual,
            "covariance": PooledCovariance(self.matrix, self.spread),
            "loading": np.eye(self.design.shape[2]),
            "fold": self.fold,
        }
        return ScorePiece(**(fields | changes))  # type: ignore[arg-type]

    def maker(self) -> np.ndarray:
        """The dense residual maker, solved fold by fold."""
        n, r, q = self.design.shape
        u = (self.design * self.score[:, :, None]).reshape(-1, q)
        d = (self.design * self.pull[:, :, None]).reshape(-1, q)
        fold = np.zeros(n, dtype=int) if self.fold is None else self.fold
        out = np.eye(n * r)
        for code in np.unique(fold):
            at = np.flatnonzero(np.repeat(fold == code, r))
            out[np.ix_(at, at)] -= d[at] @ np.linalg.solve(u[at].T @ d[at], u[at].T)
        return out


def _case(name: str, seed: int = 9) -> Case:
    # At this seed no unit holds every thin row of a fold, so every direction is estimable.
    rng = np.random.default_rng(seed)
    thin = np.zeros(ROWS)
    thin[[1, 5, 9, 17, 30, 31, 44, 52]] = 1.0
    basis = np.stack([np.ones(ROWS), thin, rng.normal(size=ROWS)], axis=1)
    arms = 2 if "arms" in name else 1
    design = np.stack([basis * rng.uniform(0.5, 2.0, ROWS)[:, None] for _ in range(arms)], axis=1)
    weight = np.exp(0.7 * rng.normal(size=ROWS)) if "weights" in name else np.ones(ROWS)
    pull = rng.uniform(0.6, 1.4, (ROWS, arms)) if "pull" in name else np.ones((ROWS, arms))
    spread = rng.uniform(0.3, 1.2, (ROWS, arms)) if "spread" in name else None
    matrix = np.array([[1.0, 0.4], [0.4, 0.8]])[:arms, :arms]
    cluster = None
    if "clusters" in name:
        cluster = np.sort(rng.choice(14, size=ROWS, p=np.arange(1, 15) / 105.0))
        cluster = np.unique(cluster, return_inverse=True)[1]
    fold = None
    if "folds" in name:
        # Strata can cut across clusters, and folds never do.
        by_row = cluster is None or "crossed" in name
        fold = np.arange(ROWS) % 2 if by_row else cluster % 2
    return Case(design, np.tile(weight[:, None], (1, arms)), pull, matrix, spread, cluster, fold)


CASES = (
    "rows",
    "rows, weights",
    "rows, weights, pull, spread",
    "rows, weights, folds",
    "rows, weights, arms, pull",
    "clusters",
    "clusters, weights, pull",
    "clusters, weights, arms, spread",
    "clusters, weights, folds",
    "clusters, weights, pull, crossed folds",
)


def _no_centring(monkeypatch: pytest.MonkeyPatch) -> None:
    """Leave the factor that cancels the clustered variance's own divisor to its own test."""
    monkeypatch.setattr(module, "_centring_factor", lambda codes, mass: np.ones(codes.size))


def _curve_map(case: Case, **changes: object) -> np.ndarray:
    """``(units, q, nR)``: the corrected unit scores as a linear map of the residuals."""
    n, r, q = case.design.shape
    units = int(case.units.max()) + 1
    out = np.zeros((units, q, n * r))
    for entry in range(n * r):
        residual = np.zeros(n * r)
        residual[entry] = 1.0
        curve = _linear_correct(
            [case.piece(residual.reshape(n, r), **changes)],
            np.eye(q),
            n,
            cluster=case.cluster,
        ).curve
        np.add.at(out[:, :, entry], case.units, curve)
    return out


def _expected(case: Case, maps: np.ndarray) -> np.ndarray:
    """The expected sum of squares of the corrected scores at the working covariance."""
    n, r, _ = case.design.shape
    sigma = np.zeros((n * r, n * r))
    for i, block in enumerate(case.sigma):
        sigma[i * r : (i + 1) * r, i * r : (i + 1) * r] = block
    linear = maps @ case.maker()
    return np.einsum("gpa,ab,gqb->pq", linear, sigma, linear)


def _truth(case: Case) -> np.ndarray:
    u = case.design * case.score[:, :, None]
    return np.einsum("nrp,nrs,nsq->pq", u, case.sigma, u)


def _error(case: Case, **changes: object) -> float:
    truth = _truth(case)
    return float(np.abs(_expected(case, _curve_map(case, **changes)) - truth).max() / truth.max())


@pytest.mark.parametrize("name", CASES)
def test_the_corrected_variance_is_unbiased(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    _no_centring(monkeypatch)
    assert _error(_case(name)) < 1e-10


def _root_of_the_share(
    variance: np.ndarray, pull: np.ndarray, total: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """X231's rule, which is exact at equal weights only."""
    values, vectors = np.linalg.eigh(np.eye(pull.shape[1]) - pull)
    root = (vectors * values[:, None, :] ** -0.5) @ np.swapaxes(vectors, 1, 2)
    return root, np.zeros_like(total), np.zeros_like(total)


def _no_root(
    variance: np.ndarray, pull: np.ndarray, total: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    eye = np.broadcast_to(np.eye(pull.shape[1]), pull.shape)
    return eye, np.zeros_like(total), np.zeros_like(total)


@pytest.mark.parametrize("mutation", [_no_root, _root_of_the_share])
def test_another_root_is_biased_with_weights(mutation, monkeypatch: pytest.MonkeyPatch) -> None:
    _no_centring(monkeypatch)
    case = _case("clusters, weights, pull")
    assert _error(case) < 1e-10
    monkeypatch.setattr(module, "_unit_roots", mutation)
    assert _error(case) > 1e-3


def test_the_equal_weight_rule_is_the_older_root(monkeypatch: pytest.MonkeyPatch) -> None:
    _no_centring(monkeypatch)
    case = _case("clusters")
    ours = _curve_map(case)
    monkeypatch.setattr(module, "_unit_roots", _root_of_the_share)
    np.testing.assert_allclose(_curve_map(case), ours, atol=1e-10)


def test_each_part_of_the_pull_is_needed(monkeypatch: pytest.MonkeyPatch) -> None:
    _no_centring(monkeypatch)
    # The factor of the pull that is not constant.
    case = _case("rows, weights, pull, spread")
    assert _error(case, pull=np.ones_like(case.pull)) > 1e-3
    # Equations solved within folds, corrected as if they were pooled.
    case = _case("rows, weights, folds")
    assert _error(case, fold=None) > 1e-3
    # The working variance of the sum in place of the sum of the pulls.
    case = _case("rows, weights, pull, spread")
    solve = module._solve
    monkeypatch.setattr(module, "_solve", lambda b, v, *rest: solve(v, v, *rest))
    assert _error(case) > 1e-3


@pytest.mark.parametrize("name", CASES)
def test_recoding_moves_the_curve_as_the_coefficients(name: str) -> None:
    case = _case(name)
    rng = np.random.default_rng(3)
    residual = rng.normal(size=case.score.shape)
    recode = np.array([[1.0, 0.0, 0.0], [0.7, 2.0, 0.0], [-0.3, 0.2, 1.5]])
    jacobian = np.einsum("nrp,nrq->pq", case.design, case.design) / ROWS

    def fit(turn: np.ndarray):
        # The terms become ``turn @ phi``, so the coefficients become ``turn^-T beta``.
        piece = case.piece(residual, design=case.design @ turn.T)
        return correct([piece], turn @ jacobian @ turn.T, ROWS, cluster=case.cluster)

    plain, moved = fit(np.eye(3)), fit(recode)
    back = np.linalg.inv(recode).T
    np.testing.assert_allclose(moved.curve, plain.curve @ back.T, atol=1e-10)
    values = rng.normal(size=(5, 3))
    # The same fitted value in both codings.
    np.testing.assert_allclose(
        moved.design.deciding_dfs(values @ recode.T), plain.design.deciding_dfs(values), rtol=1e-9
    )
    np.testing.assert_allclose(
        moved.design.row_counts(values @ recode.T), plain.design.row_counts(values), rtol=1e-9
    )


def test_the_symmetric_root_depends_on_the_coding() -> None:
    """Also unbiased, and rejected: a fitted value's interval may not read the coding."""
    case = _case("clusters, weights, pull")
    u = (case.design * case.score[:, :, None])[:, 0]
    d = (case.design * case.pull[:, :, None])[:, 0]
    own = case.units == int(np.argmax(np.bincount(case.units)))

    def power(matrix: np.ndarray, exponent: float) -> np.ndarray:
        values, vectors = np.linalg.eigh((matrix + matrix.T) / 2.0)
        return (vectors * values**exponent) @ vectors.T

    def roots(turn: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The symmetric root and this module's, both in the coding ``turn``."""
        score, pull = u @ turn.T, d @ turn.T
        share = score[own].T @ pull[own] @ np.linalg.inv(score.T @ pull)
        v, total = score[own].T @ score[own], score.T @ score
        fitted = v - share @ v - v @ share.T + share @ total @ share.T
        half = power(v, 0.5)
        symmetric = half @ power(half @ fitted @ half, -0.5) @ half
        np.testing.assert_allclose(symmetric @ fitted @ symmetric.T, v, rtol=1e-8, atol=1e-8)
        solved, *_ = module._solve(score.T @ pull, total, np.eye(3), ROWS, lambda: score)
        ours = module._unit_roots(
            (solved.white @ v @ solved.white.T)[None],
            (solved.white @ score[own].T @ pull[own] @ solved.white.T)[None],
            solved.total,
        )[0][0]
        return symmetric, solved.back @ ours @ solved.white

    recode = np.array([[1.0, 0.0, 0.0], [0.7, 2.0, 0.0], [-0.3, 0.2, 1.5]])
    plain, moved = roots(np.eye(3)), roots(recode)
    np.testing.assert_allclose(moved[1], recode @ plain[1] @ np.linalg.inv(recode), atol=1e-9)
    assert np.abs(moved[0] - recode @ plain[0] @ np.linalg.inv(recode)).max() > 1e-3


@pytest.mark.parametrize("name", CASES)
def test_the_deciding_df_is_the_explicit_sum(name: str) -> None:
    case = _case(name)
    rng = np.random.default_rng(4)
    second = _case(name, seed=11)
    jacobian = np.einsum("nrp,nrq->pq", case.design, case.design) / ROWS
    loading = rng.normal(size=(3, 3))
    pieces = [
        case.piece(rng.normal(size=case.score.shape)),
        second.piece(rng.normal(size=second.score.shape), loading=loading, fold=case.fold),
    ]
    design = correct(pieces, jacobian, ROWS, cluster=case.cluster).design
    combination = np.array([0.3, 1.0, -0.4])

    def explicit(units: np.ndarray, maps=(np.eye(3), loading), used=(case, second)) -> float:
        gamma = np.zeros(int(units.max()) + 1)
        for one, by in zip(used, maps, strict=False):
            row = by.T @ np.linalg.solve(jacobian.T, combination)
            for i in range(ROWS):
                h = one.score[i] * (one.design[i] @ row)
                gamma[units[i]] += h @ one.sigma[i] @ h
        return deciding_clusters_df(gamma)

    whole = DecidingCombination(design, combination)
    assert whole.deciding_df == pytest.approx(explicit(case.units), rel=1e-10)
    assert whole.row_count == pytest.approx(explicit(np.arange(ROWS)) + 1.0, rel=1e-10)
    # A dropped piece and a dropped map are both visible.
    assert abs(explicit(case.units, used=(case,)) - explicit(case.units)) > 1e-3
    assert abs(explicit(case.units, maps=(np.eye(3), np.eye(3))) - explicit(case.units)) > 1e-3
    if case.cluster is not None:
        assert abs(whole.row_count - 1.0 - whole.deciding_df) > 1.0


def test_the_sum_of_the_pieces_is_the_first_order_curve() -> None:
    case = _case("clusters, weights, arms, spread")
    residual = np.random.default_rng(1).normal(size=case.score.shape)
    jacobian = np.diag([2.0, 1.0, 3.0])
    fixed = np.random.default_rng(2).normal(size=(ROWS, 3))
    expected = np.einsum("nr,nrp->np", residual * case.score, case.design) / np.diag(jacobian)
    plain = first_order_curve([case.piece(residual)], jacobian, ROWS, fixed)
    np.testing.assert_allclose(plain, expected + fixed, atol=1e-12)


def test_the_cluster_factor_cancels_the_divisor_of_the_variance() -> None:
    from cleverly.inference.cluster import influence_variance

    case = _case("clusters, weights")
    weights = case.score[:, 0]
    residual = np.random.default_rng(5).normal(size=case.score.shape)
    residual -= case.design[:, 0] @ np.linalg.solve(
        np.einsum("np,n,nq->pq", case.design[:, 0], weights, case.design[:, 0]),
        np.einsum("np,n,nr->pr", case.design[:, 0], weights, residual),
    )
    with pytest.MonkeyPatch.context() as patch:
        _no_centring(patch)
        bare = correct(
            [case.piece(residual)], np.eye(3), ROWS, cluster=case.cluster, centring=weights
        ).curve
    curve = correct(
        [case.piece(residual)], np.eye(3), ROWS, cluster=case.cluster, centring=weights
    ).curve
    sums = np.zeros((int(case.units.max()) + 1, 3))
    np.add.at(sums, case.units, bare)
    shares = np.bincount(case.units, weights=weights) / weights.sum()
    for j in range(3):
        centred = sums[:, j] - (1.0 - shares) ** -1 * shares * np.sum(sums[:, j] * (1.0 - shares))
        expected = float(np.sum(centred**2)) / ROWS**2
        got = influence_variance(curve[:, j], case.cluster, centring=weights)
        assert got == pytest.approx(expected, rel=1e-10)
        assert influence_variance(bare[:, j], case.cluster, centring=weights) > got


def test_a_cluster_in_two_blocks_does_not_read_the_row_order() -> None:
    case = _case("clusters, weights, pull, crossed folds")
    residual = np.random.default_rng(8).normal(size=case.score.shape)
    order = np.random.default_rng(9).permutation(ROWS)

    def fitted(at: np.ndarray):
        taken = {key: getattr(case, key)[at] for key in ("design", "score", "pull", "fold")}
        return correct(
            [case.piece(residual[at], **taken)], np.eye(3), ROWS, cluster=case.cluster[at]
        )

    plain, moved = fitted(np.arange(ROWS)), fitted(order)
    np.testing.assert_allclose(moved.curve, plain.curve[order], atol=1e-11)
    np.testing.assert_allclose(
        moved.design.deciding_dfs(np.eye(3)), plain.design.deciding_dfs(np.eye(3)), rtol=1e-10
    )


@pytest.mark.parametrize("clustered", [False, True])
def test_the_units_of_a_term_move_nothing(clustered: bool) -> None:
    case = _case("clusters, weights, pull" if clustered else "rows, weights, pull, spread")
    residual = np.random.default_rng(3).normal(size=case.score.shape)
    jacobian = np.einsum("nrp,nrq->pq", case.design, case.design) / ROWS
    dollars = np.diag([1.0, 1.0, 1e6])

    def fitted(turn: np.ndarray) -> np.ndarray:
        piece = case.piece(residual, design=case.design @ turn)
        return correct([piece], turn @ jacobian @ turn, ROWS, cluster=case.cluster).curve

    plain = fitted(np.eye(3))
    np.testing.assert_allclose(fitted(dollars) @ dollars, plain, rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize("clustered", [False, True])
def test_a_block_with_no_scored_row_adds_nothing(clustered: bool) -> None:
    case = _case("clusters, weights, folds" if clustered else "rows, weights, folds")
    residual = np.random.default_rng(3).normal(size=case.score.shape)
    score = np.where(case.fold[:, None] == 1, 0.0, case.score)
    curve = correct(
        [case.piece(residual, score=score)], np.eye(3), ROWS, cluster=case.cluster
    ).curve
    assert np.all(np.isfinite(curve))
    np.testing.assert_array_equal(curve[case.fold == 1], 0.0)
    assert np.abs(curve[case.fold == 0]).max() > 0.1


def test_one_row_in_each_cluster_gives_the_unclustered_curve() -> None:
    case = _case("rows, weights, arms, pull")
    residual = np.random.default_rng(6).normal(size=case.score.shape)
    rows = correct([case.piece(residual)], np.eye(3), ROWS).curve
    label = np.random.default_rng(7).permutation(ROWS)
    lone = correct([case.piece(residual)], np.eye(3), ROWS, cluster=label).curve
    np.testing.assert_allclose(lone, rows * np.sqrt((ROWS - 1) / ROWS), atol=1e-12)


@pytest.mark.parametrize("clustered", [False, True])
@pytest.mark.parametrize("coding", ["level", "reference", "turned"])
def test_a_direction_one_unit_sets_is_reported_and_dropped(clustered: bool, coding: str) -> None:
    for seed in range(40):
        rng = np.random.default_rng(seed)
        lone = np.zeros(ROWS)
        lone[: 4 if clustered else 1] = 1.0
        cluster = np.repeat(np.arange(15), 4) if clustered else None
        basis = np.stack([np.ones(ROWS), lone, rng.normal(size=ROWS)], axis=1)
        if coding == "reference":
            basis[:, 1] = 1.0 - lone
        turn = np.linalg.qr(rng.normal(size=(3, 3)))[0] if coding == "turned" else np.eye(3)
        design = (basis @ turn.T)[:, None, :]
        weight = np.exp(0.5 * rng.normal(size=ROWS))[:, None]
        residual = rng.normal(size=(ROWS, 1))
        gram = np.einsum("nrp,nr,nrq->pq", design, weight, design)
        residual -= design[:, 0] @ np.linalg.solve(
            gram, np.einsum("nrp,nr,nr->p", design, weight, residual)[:, None]
        )
        piece = ScorePiece(
            design, weight, np.ones((ROWS, 1)), residual, PooledCovariance(np.eye(1)), np.eye(3)
        )
        fitted = correct([piece], gram / ROWS, ROWS, cluster=cluster)
        # The value at the lone unit, the effect of its level, and the slope that ignores it.
        rows = np.array([[1.0, lone[0], 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        if coding == "reference":
            rows[0, 1] = 0.0
        shares = fitted.design.unestimable_shares(rows @ turn.T)
        assert shares[0] > 0.5 and shares[1] > 0.5
        assert shares[2] < 0.01
        assert np.all(np.isfinite(fitted.curve))


def test_a_direction_no_row_reads_is_reported() -> None:
    # Every thin row is treated, so the arm-1 and arm-0 thin cells are not told apart by scores.
    rng = np.random.default_rng(0)
    arm = rng.integers(0, 2, ROWS).astype(float)
    thin = np.zeros(ROWS)
    thin[:9] = 1.0
    arm[:9] = 1.0

    def terms(a: np.ndarray) -> np.ndarray:
        return np.stack([np.ones(ROWS), a, thin, a * thin], axis=1)

    both = np.stack([terms(np.zeros(ROWS)), terms(np.ones(ROWS))], axis=1)
    gram = np.einsum("nrp,nrq->pq", both, both) / ROWS
    ones = np.ones((ROWS, 1))
    residual = rng.normal(size=(ROWS, 1))
    piece = ScorePiece(
        terms(arm)[:, None, :],
        2.0 * ones,
        ones,
        residual,
        PooledCovariance(np.eye(1)),
        np.eye(4),
        metric=gram,
    )
    fitted = correct([piece], gram, ROWS)
    shares = fitted.design.unestimable_shares(np.eye(4))
    assert np.all(shares[:2] < 1e-8)
    assert np.all(shares[2:] > 0.1)
    # The effect of the arm that has thin rows is estimated.
    assert fitted.design.unestimable_shares(np.array([0.0, 0.0, 1.0, 1.0]))[0] < 1e-8
    assert np.all(np.isfinite(fitted.curve))


def test_the_event_covariance_is_the_multinomial_one() -> None:
    rng = np.random.default_rng(2)
    hazards = rng.dirichlet([1.0, 1.0, 3.0], size=(7, 4))[:, :, :2]
    hazards[2, 1:] = 0.0
    design = rng.normal(size=(7, 8, 3))
    y = EventCovariance(hazards).root(np.arange(7), design)
    for i in range(7):
        sigma = np.zeros((8, 8))
        for t in range(4):
            p = hazards[i, t]
            sigma[2 * t : 2 * t + 2, 2 * t : 2 * t + 2] = np.diag(p) - np.outer(p, p)
        np.testing.assert_allclose(y[i].T @ y[i], design[i].T @ sigma @ design[i], atol=1e-12)


def test_the_pooled_covariance_reads_only_active_entries() -> None:
    rng = np.random.default_rng(8)
    residual = rng.normal(size=(200, 3))
    active = (rng.random((200, 3)) < 0.6).astype(float)
    active[:, 2] = 0.0
    weights = rng.uniform(0.5, 2.0, 200)
    out = pooled_covariance(residual, active, weights, block=37).matrix
    first = active[:, 0] > 0
    assert out[0, 0] == pytest.approx(np.average(residual[first, 0] ** 2, weights=weights[first]))
    assert out[2, 2] == 0.0
    unit = pooled_covariance(residual, active, weights, unit=True).matrix
    np.testing.assert_allclose(np.diag(unit), 1.0)


def test_row_blocks_change_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("rows, weights, arms, pull", "clusters, weights, folds"):
        case = _case(name)
        residual = np.random.default_rng(9).normal(size=case.score.shape)
        whole = correct([case.piece(residual)], np.eye(3), ROWS, cluster=case.cluster)
        with monkeypatch.context() as patch:
            patch.setattr(module.node_arms, "TILE_BYTES", 4096)
            split = correct([case.piece(residual)], np.eye(3), ROWS, cluster=case.cluster)
        np.testing.assert_allclose(split.curve, whole.curve, atol=1e-12)
        np.testing.assert_allclose(
            split.design.deciding_dfs(np.eye(3)), whole.design.deciding_dfs(np.eye(3)), rtol=1e-12
        )


def test_a_direction_without_a_row_is_read_from_the_rows_and_not_from_their_squares() -> None:
    """A sum over many rows can give the empty cell of a modifier far from 0 some strength."""
    low, high = 120.0, 121.0
    cells = np.array([[1.0, a, v, a * v] for v in (low, high) for a in (0.0, 1.0)])
    metric = cells.T @ cells / 2.0
    rows, away = np.delete(cells, 2, axis=0), np.array([-low, low, 1.0, -1.0])
    exact, dual = rows.T @ rows, np.linalg.solve(cells, np.eye(4)[2])
    np.testing.assert_allclose(rows @ away, 0.0, atol=1e-12)
    np.testing.assert_allclose(cells @ dual, np.eye(4)[2], atol=1e-8)
    noise = 1e-7 * np.outer(cells[2], cells[2])
    _, unread, _ = module._solve(exact + noise, exact, metric, 200_000, lambda: rows)
    assert unread.shape == (4, 1)
    np.testing.assert_allclose(rows @ unread, 0.0, atol=1e-9)
    assert abs(float((cells[2] @ unread)[0])) == pytest.approx(np.sqrt(2.0), rel=1e-5)
    # One row of the cell among them is a row, however little strength it adds.
    held = np.vstack([rows, 1e-3 * cells[2]])
    _, unread, _ = module._solve(held.T @ held, exact, metric, 200_000, lambda: held)
    assert unread.shape == (4, 0)


def test_a_piece_that_solves_nothing_has_no_pull() -> None:
    case = _case("clusters, weights, arms, spread")
    residual = np.random.default_rng(1).normal(size=case.score.shape)
    pieces = [case.piece(residual, solves=False)]
    for cluster in (None, case.cluster):
        with pytest.MonkeyPatch.context() as patch:
            _no_centring(patch)
            free = correct(pieces, np.eye(3), ROWS, cluster=cluster)
            np.testing.assert_allclose(
                free.curve, first_order_curve(pieces, np.eye(3), ROWS), atol=1e-12
            )
            pulled = correct([case.piece(residual)], np.eye(3), ROWS, cluster=cluster)
        assert np.abs(pulled.curve - free.curve).max() > 1e-3
        np.testing.assert_allclose(
            free.design.deciding_dfs(np.eye(3)), pulled.design.deciding_dfs(np.eye(3)), rtol=1e-10
        )


def test_a_combination_reads_its_own_units() -> None:
    case = _case("rows")
    design = correct([case.piece(np.zeros((ROWS, 1)))], np.eye(3), ROWS).design
    other = correct([case.piece(np.zeros((ROWS, 1)))], np.eye(3), ROWS).design
    first, second = (DecidingCombination(design, row) for row in np.eye(3)[:2])
    mixed = combine([(1.0, first), (-2.0, second)])
    assert mixed is not None
    np.testing.assert_array_equal(mixed.coefficients, [1.0, -2.0, 0.0])
    assert combine([(1.0, first), (1.0, DecidingCombination(other, np.eye(3)[0]))]) is None
    assert combine([(1.0, first), (1.0, None)]) is None
    assert combine([(1.0, first), (0.0, None)]) is not None
