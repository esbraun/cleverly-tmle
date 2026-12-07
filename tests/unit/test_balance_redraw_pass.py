"""The point balance redraw pass: per-arm GEMMs against exact sums, its price and its memory.

X177-F4. :func:`~cleverly.sensitivity._balance_bands.smd` sums each arm's units through one
product of the arm's indicator with its block of ``M``. These tests hold it against a
``math.fsum`` reference of the same SMD, hold the pass it replaced (kept here as
``_previous_smd``) to the same reference at a looser bound, and run the deliberate mutations
the fix plan names, each of which these checks must catch.
"""

from __future__ import annotations

import math
import tracemalloc
from typing import Any

import numpy as np
import pytest

from cleverly.sensitivity import _balance_bands as bb
from cleverly.sensitivity import _balance_time_bands as tb

# ------------------------------------------------------------------ laws and references


def _contrasts(arms: int, estimand: str) -> tuple[bb.Contrast, ...]:
    every = tuple(range(arms))
    if estimand == "ate":
        if arms == 2:
            return (bb.Contrast(1, (0,), None, every),)
        return tuple(bb.Contrast(a, tuple(b for b in every if b != a), None, every) for a in every)
    return tuple(
        bb.Contrast(a, (0,), a if estimand == "att" else 0, (a if estimand == "att" else 0,))
        for a in range(1, arms)
    )


def _law(
    n: int,
    arms: int,
    estimand: str,
    *,
    seed: int = 0,
    weighted: bool = True,
    clip: tuple[float, float] | None = (0.05, 0.95),
    columns: int = 3,
    contrasts: tuple[bb.Contrast, ...] | None = None,
) -> bb.BalanceLayout:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, columns))
    linear = np.column_stack(
        [np.zeros(n)] + [0.7 * k * x[:, 0] - 0.4 * x[:, 1 % columns] for k in range(1, arms)]
    )
    score = np.exp(linear)
    score /= score.sum(axis=1, keepdims=True)
    clipped = score if clip is None else np.clip(score, *clip)
    base = rng.uniform(0.3, 2.7, n) if weighted else np.ones(n)
    return bb.layout(score, clipped, base, x, contrasts or _contrasts(arms, estimand))


def _draws(lay: bb.BalanceLayout, count: int, seed: int) -> np.ndarray:
    return bb._drawn_treatments(np.cumsum(lay.score, axis=1), count, bb.balance_stream(seed))


def _exact_smd(lay: bb.BalanceLayout, treatment: np.ndarray) -> np.ndarray:
    """Every SMD of every draw by ``math.fsum`` sums over the units of each arm."""
    x, base, m = lay.matrix, lay.base, lay.matrix.shape[1]
    out = np.full((treatment.shape[0], lay.rows), np.nan)
    for d, labels in enumerate(treatment):

        def hajek(
            arms: tuple[int, ...], focal: int | None, column: int, labels: Any = labels
        ) -> float:
            mask = np.isin(labels, arms)
            weight = np.array(
                [
                    bb._arm_weight(lay, int(a), focal)[i]
                    for i, a in zip(np.flatnonzero(mask), labels[mask], strict=True)
                ]
            )
            total = math.fsum(weight)
            if not total > 0:
                return math.nan
            return math.fsum(weight * x[mask, column]) / total

        def variance(arm: int, column: int, labels: Any = labels) -> float:
            mask = labels == arm
            b, v = base[mask], x[mask, column]
            total = math.fsum(b)
            if not total > 0:
                return math.nan
            effective = total - math.fsum(b * b) / total
            if not effective > 0:
                return math.nan
            mean = math.fsum(b * v) / total
            return math.fsum(b * (v - mean) ** 2) / effective

        for index, contrast in enumerate(lay.contrasts):
            for column in range(m):
                spread = math.sqrt(
                    math.fsum(variance(a, column) for a in contrast.spread) / len(contrast.spread)
                )
                if not spread > 0:
                    continue
                group = hajek((contrast.group,), contrast.focal, column)
                rest = hajek(contrast.rest, contrast.focal, column)
                out[d, index * m + column] = (group - rest) / spread
    return out


def _previous_smd(lay: bb.BalanceLayout, treatment: np.ndarray) -> np.ndarray:
    """The pass before X177-F4: masked weighted sums per arm and contrast."""
    treatment = np.atleast_2d(treatment)
    draws = treatment.shape[0]
    base, matrix = lay.base, lay.matrix
    squares = matrix**2
    needed = sorted({arm for contrast in lay.contrasts for arm in contrast.spread})
    variance: dict[int, np.ndarray] = {}
    with np.errstate(divide="ignore", invalid="ignore"):
        for arm in needed:
            weighted = np.where(treatment == arm, base, 0.0)
            total = weighted.sum(axis=1)
            first = weighted @ matrix
            second = weighted @ squares
            square_weights = weighted @ base
            mean = first / total[:, None]
            effective = total - square_weights / total
            value = (second - first * mean) / effective[:, None]
            value[~(total > 0) | ~(effective > 0)] = np.nan
            variance[arm] = value
        out = np.empty((draws, lay.rows))
        columns = matrix.shape[1]
        own = bb._own_score(lay.clipped, treatment)
        for index, contrast in enumerate(lay.contrasts):
            omega = bb._weights(lay, treatment, own, contrast.focal)
            in_group = np.where(treatment == contrast.group, omega, 0.0)
            group_total = in_group.sum(axis=1)
            group_sum = in_group @ matrix
            others = tuple(arm for arm in range(lay.arms) if arm != contrast.group)
            if contrast.rest == others:
                rest_total = omega.sum(axis=1) - group_total
                rest_sum = omega @ matrix - group_sum
            else:
                in_rest = np.where(np.isin(treatment, contrast.rest), omega, 0.0)
                rest_total = in_rest.sum(axis=1)
                rest_sum = in_rest @ matrix
            spread = np.sqrt(np.mean([variance[arm] for arm in contrast.spread], axis=0))
            spread[~(spread > 0)] = np.nan
            difference = group_sum / group_total[:, None] - rest_sum / rest_total[:, None]
            out[:, index * columns : (index + 1) * columns] = difference / spread
    return out


def _close(value: np.ndarray, reference: np.ndarray, tolerance: float) -> bool:
    same_nan = bool(np.array_equal(np.isnan(value), np.isnan(reference)))
    finite = ~np.isnan(reference)
    error = np.abs(value[finite] - reference[finite]) / np.maximum(1.0, np.abs(reference[finite]))
    return same_nan and bool(np.all(error <= tolerance))


#: E1's cases: arms, estimand, data weights, bound, and a strict subset of arms as the rest.
_CASES = [
    (arms, estimand, weighted, clip)
    for arms in (2, 3, 5)
    for estimand in ("ate", "att", "atc")
    for weighted in (False, True)
    for clip in ((0.05, 0.95), None)
]


def _case_id(case: tuple[Any, ...]) -> str:
    arms, estimand, weighted, clip = case
    return f"{arms}-{estimand}-{'w' if weighted else 'u'}-{'clip' if clip else 'free'}"


# ------------------------------------------------------------------ E1: the pass is neutral


@pytest.mark.parametrize("case", _CASES, ids=_case_id)
def test_the_pass_matches_exact_sums_and_so_does_the_previous_one(case: tuple[Any, ...]) -> None:
    arms, estimand, weighted, clip = case
    lay = _law(400, arms, estimand, weighted=weighted, clip=clip, seed=arms)
    treatment = _draws(lay, 6, seed=3)
    exact = _exact_smd(lay, treatment)
    assert np.isfinite(exact).any()
    assert _close(bb.smd(lay, treatment), exact, 1e-12)
    assert _close(_previous_smd(lay, treatment), exact, 1e-9)


def test_a_longitudinal_layer_matches_exact_sums() -> None:
    """Three labels with a strict subset as the rest, as a stratum's layer has, and a layer read
    from a column subset of the stratum's labels."""
    contrasts = (bb.Contrast(2, (0,), None, (0, 2)), bb.Contrast(1, (0,), None, (0, 1)))
    lay = _law(400, 3, "ate", contrasts=contrasts, seed=5)
    labels = _draws(lay, 6, seed=4)
    exact = _exact_smd(lay, labels)
    assert _close(bb.smd(lay, labels), exact, 1e-12)
    wide = np.concatenate([labels, labels[:, :50]], axis=1)
    local = np.arange(lay.n)
    assert _close(bb.smd(lay, wide[:, local]), exact, 1e-12)


def test_declared_functions_and_many_columns_match_exact_sums() -> None:
    lay = _law(300, 3, "att", columns=7, seed=9)
    treatment = _draws(lay, 4, seed=2)
    assert _close(bb.smd(lay, treatment), _exact_smd(lay, treatment), 1e-12)


def test_categorical_levels_match_exact_sums() -> None:
    """Indicator columns of a three-level factor and an integer code, as a categorical
    covariate's design columns are: sums of repeated small values, with rare levels."""
    rng = np.random.default_rng(11)
    levels = rng.choice(3, size=400, p=[0.6, 0.3, 0.1])
    matrix = np.column_stack(
        [(levels == 1).astype(float), (levels == 2).astype(float), rng.integers(0, 5, 400)]
    )
    base = _law(400, 3, "ate", seed=11)
    for estimand in ("ate", "att", "atc"):
        lay = bb.layout(base.score, base.clipped, base.base, matrix, _contrasts(3, estimand))
        treatment = _draws(lay, 6, seed=6)
        exact = _exact_smd(lay, treatment)
        assert np.isfinite(exact).any()
        assert _close(bb.smd(lay, treatment), exact, 1e-12)


def test_the_bands_replay_with_identical_tail_counts() -> None:
    """On continuous covariates at moderate ``n`` the previous and the new pass give the same
    tail counts and bands for five seeds."""
    lay = _law(2000, 3, "ate", seed=8)
    observed = bb.smd(lay, _draws(lay, 1, seed=99))[0]
    for seed in range(5):
        treatment = _draws(lay, 400, seed=seed)
        new, old = bb.smd(lay, treatment), _previous_smd(lay, treatment)
        assert [a.tolist() for a in bb.tail_counts(observed, new)] == [
            a.tolist() for a in bb.tail_counts(observed, old)
        ]
        rank = bb.band_rank(400, lay.rows // 3)
        np.testing.assert_allclose(bb.band(new, rank), bb.band(old, rank), rtol=1e-12)


# ------------------------------------------------------------------ the empty arm


@pytest.mark.parametrize("estimand", ["ate", "att", "atc"])
def test_an_empty_arm_gives_nan(estimand: str) -> None:
    lay = _law(6, 2, estimand, seed=1)
    every = np.vstack([np.ones(6, dtype=np.int8), np.zeros(6, dtype=np.int8)])
    assert np.isnan(bb.smd(lay, every)).all()


def test_the_rest_arm_of_an_att_sums_to_an_exact_zero_when_empty() -> None:
    """Arm 0 is the ATT's rest and in no spread, so only an exact zero total gives ``nan``: the
    witness of mutation (e), on 1,000 rows with non-dyadic weights over several seeds."""
    for seed in range(8):
        lay = _law(1000, 2, "att", seed=seed)
        drawn = bb.smd(lay, np.ones((1, 1000), dtype=np.int8))
        assert np.isnan(drawn).all()


# ------------------------------------------------------------------ deliberate mutations


def _fails_e1(lay: bb.BalanceLayout, seed: int = 3) -> bool:
    treatment = _draws(lay, 6, seed)
    return not _close(bb.smd(lay, treatment), _exact_smd(lay, treatment), 1e-12)


def test_swapped_tilt_ratio_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    lay = _law(300, 3, "att", seed=2)
    weight = bb._arm_weight

    def swapped(
        lay: bb.BalanceLayout, arm: int, focal: int | None, rows: slice = slice(None)
    ) -> np.ndarray:
        if focal is None or arm == focal:
            return weight(lay, arm, focal, rows)
        return lay.base[rows] * lay.clipped[rows, arm] / lay.clipped[rows, focal]

    reference = _exact_smd(lay, _draws(lay, 6, 3))
    monkeypatch.setattr(bb, "_arm_weight", swapped)
    assert not _close(bb.smd(lay, _draws(lay, 6, 3)), reference, 1e-12)


def test_base_in_place_of_its_square_fails_on_a_weighted_law(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lay = _law(300, 2, "ate", seed=4)
    assert not _fails_e1(lay)
    fill = bb._fill_block

    def mutated(lay: bb.BalanceLayout, cols: Any, arm: int, rows: slice, out: Any) -> None:
        fill(lay, cols, arm, rows, out)
        offset = cols.spread.get(arm)
        if offset is not None:
            m = lay.matrix.shape[1]
            out[:, offset + 2 * m + 1] = lay.base[rows]

    monkeypatch.setattr(bb, "_fill_block", mutated)
    assert _fails_e1(lay)


def test_a_rest_of_every_other_arm_fails_on_three_arms() -> None:
    """Mutation (c) is made on the layout, not the pass: the rest widened to every other arm
    must move the SMD away from the exact sums of the declared rest."""
    lay = _law(300, 3, "att", seed=6)
    treatment = _draws(lay, 6, 3)
    exact = _exact_smd(lay, treatment)
    widened = bb.layout(
        lay.score,
        lay.clipped,
        lay.base,
        lay.matrix,
        tuple(
            bb.Contrast(c.group, tuple(a for a in range(3) if a != c.group), c.focal, c.spread)
            for c in lay.contrasts
        ),
    )
    assert not _close(bb.smd(widened, treatment), exact, 1e-12)


def test_the_unclipped_score_in_the_ate_weight_fails_on_a_binding_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lay = _law(300, 3, "ate", clip=(0.2, 0.8), seed=7)
    assert not np.array_equal(lay.score, lay.clipped)
    weight = bb._arm_weight

    def unclipped(
        lay: bb.BalanceLayout, arm: int, focal: int | None, rows: slice = slice(None)
    ) -> np.ndarray:
        if focal is None:
            return lay.base[rows] / lay.score[rows, arm]
        return weight(lay, arm, focal, rows)

    reference = _exact_smd(lay, _draws(lay, 6, 3))
    monkeypatch.setattr(bb, "_arm_weight", unclipped)
    assert not _close(bb.smd(lay, _draws(lay, 6, 3)), reference, 1e-12)


def test_arm_zero_as_total_minus_arm_one_loses_the_empty_arm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mutation (e): arm 0's sums as the column totals of ``M_0`` minus the arm-1 product. On
    the ATT all-ones witness the leftover is not an exact zero on at least one seed, so the
    draw that should be ``nan`` comes out finite."""
    sums = bb._arm_sums

    def shortcut(lay: bb.BalanceLayout, cols: Any, treatment: np.ndarray) -> dict[int, Any]:
        out = sums(lay, cols, treatment)
        if 0 in cols.width:
            block = np.empty((lay.n, cols.width[0]))
            bb._fill_block(lay, cols, 0, slice(0, lay.n), block)
            ones = (treatment == 1).astype(float)
            out[0] = block.sum(axis=0) - ones @ block
        return out

    monkeypatch.setattr(bb, "_arm_sums", shortcut)
    finite = 0
    for seed in range(8):
        lay = _law(1000, 2, "att", seed=seed)
        finite += int(np.isfinite(bb.smd(lay, np.ones((1, 1000), dtype=np.int8))).any())
    assert finite >= 1


def test_a_zero_bound_is_refused() -> None:
    lay = _law(50, 2, "ate", clip=None, seed=1)
    clipped = lay.clipped.copy()
    clipped[0, 0] = 0.0
    broken = bb.BalanceLayout(lay.score, clipped, lay.base, lay.matrix, lay.contrasts)
    with pytest.raises(ValueError, match="finite and positive"):
        bb.smd(broken, _draws(lay, 2, 1))


# ------------------------------------------------------------------ E2: columns and price


@pytest.mark.parametrize("arms", [2, 3, 5])
@pytest.mark.parametrize("columns", [1, 4])
def test_the_gemm_width_of_each_estimand(arms: int, columns: int) -> None:
    m = columns
    expected = {
        "ate": arms * (3 * m + 3),
        "att": (arms - 1) * (3 * m + 3),
        "atc": (2 * m + 2) + (arms - 1) * (m + 1),
    }
    for estimand, width in expected.items():
        assert bb.gemm_columns(_law(20, arms, estimand, columns=columns)) == width


def test_the_price_is_its_formula() -> None:
    lay = _law(5000, 3, "att", columns=4)
    width = bb.gemm_columns(lay)
    batch = bb.batch_size(lay.n, lay.arms, [(lay.n, width)])
    per_unit = bb._PRICE_DRAW + bb._PRICE_ARM * 3 + bb._PRICE_COLUMN * width
    build = -(-(bb._PRICE_BUILD * lay.n * width) // batch)
    assert bb.draw_price(lay) == lay.n * per_unit + build
    assert isinstance(bb.draw_price(lay), int)


def test_the_default_draws_follow_the_price(monkeypatch: pytest.MonkeyPatch) -> None:
    lay = _law(1000, 2, "ate")
    family = lay.rows
    price = bb.draw_price(lay)
    wanted = max(2000, 800 * family)
    monkeypatch.setattr(bb, "_POINT_WORK_CAP", wanted * price)
    assert bb.default_draws(lay, family) == wanted
    monkeypatch.setattr(bb, "_POINT_WORK_CAP", 300 * family * price)
    assert bb.default_draws(lay, family) == 300 * family
    monkeypatch.setattr(bb, "_POINT_WORK_CAP", (200 * family - 1) * price)
    assert bb.default_draws(lay, family) is None
    assert bb.forced_seconds(lay, family) == wanted * price / 10**12


def test_the_longitudinal_bands_keep_their_own_count() -> None:
    assert tb._WORK_CAP == 6 * 10**10
    assert not hasattr(bb, "_WORK_CAP")


# ------------------------------------------------------------------ memory


@pytest.mark.parametrize(("arms", "estimand", "n"), [(2, "ate", 200_000), (5, "ate", 100_000)])
def test_the_draws_stay_within_the_memory_budget(arms: int, estimand: str, n: int) -> None:
    """At 200,000 rows binary, and five-arm ATE where ``M`` is widest, the draws keep their
    peak traced allocation within 256 MB plus a margin."""
    lay = _law(n, arms, estimand, seed=1)
    draws = 2 * bb.batch_size(lay.n, lay.arms, [(lay.n, bb.gemm_columns(lay))]) + 1
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        bb._smd_null_draws(lay, draws, bb.balance_stream(0))
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 2**28 + 64 * 2**20, peak / 2**20


def test_one_full_batch_at_five_arms_and_millions_of_rows_stays_within_the_budget() -> None:
    """Five-arm ATE at 3,000,000 rows, one full batch: the weights of each pair are built per
    row chunk, so the peak stays under the budget (full-length weights held 345 MiB here)."""
    lay = _law(3_000_000, 5, "ate", seed=1)
    draws = bb.batch_size(lay.n, lay.arms, [(lay.n, bb.gemm_columns(lay))])
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        bb._smd_null_draws(lay, draws, bb.balance_stream(0))
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 2**28 + 16 * 2**20, peak / 2**20


def test_a_longitudinal_stratum_sizes_its_batch_by_each_layers_own_chunk() -> None:
    """Each layer is summed in its own chunks, so the batch must fit the largest chunk of any
    layer: a narrow layer's longer chunk counts as much as a wide layer's block of ``M``."""
    wide, narrow = (40_000, 300), (40_000, 9)
    both = bb.batch_size(40_000, 3, [wide, narrow])
    assert both <= min(bb.batch_size(40_000, 3, [wide]), bb.batch_size(40_000, 3, [narrow]))
    chunks = [(bb._chunk_rows(rows, width), width) for rows, width in (wide, narrow)]
    fixed = 9 * bb._uniform_draws(40_000) * 40_000 + max(8 * c * w for c, w in chunks)
    per_draw = 2 * 40_000 + max(9 * c + 16 * w for c, w in chunks)
    assert both == (bb._MEMORY_BUDGET - fixed) // per_draw
    assert bb.batch_size(40_000, 3, [wide, narrow], extra=40_000) < both
