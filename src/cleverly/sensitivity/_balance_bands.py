"""The null band and p-value of each weighted SMD of a covariate balance table.

The table is :func:`~cleverly.sensitivity.covariate_balance`'s.

Roadmap X132, Part A. The null is that the score is the treatment's law given the covariates,
so each row's treatment is an independent draw from its score. The reference is the SMD's law
under that null:

- **redraws** (``"randomization"``): ``B`` draws of every row's treatment from the unclipped
  score, each with the clipped weights, the Hajek means and the spread recomputed. On a fixed
  (declared) score the observed treatments are exchangeable with the draws, so the p-value is
  exact at every ``B``; on an out-of-fold learned score the fitted scores are held fixed and
  the size is measured, not guaranteed.
- **normal** (``"normal_clustered"`` on a clustered fit, ``"normal_large"`` above the work
  cap): centred at the plug-in null mean, the SMD with each arm indicator replaced by its
  unclipped score, with the null-form standard error of the delta-method influence curve,
  enumerated over the arms, plus the within-cluster cross-products on a clustered fit.

A row is a finding when ``p < 0.05/m`` over the ``m`` rows of the call with a finite SMD,
spread and null scale. Under redraws the rule is evaluated in integers, ``40 m (1 + k) < B + 1``
for the smaller tail count ``k``, and the band is the pair of order statistics that agrees
with it, so a row is a finding exactly when its SMD lies strictly outside its band.

Everything here works on arrays (:class:`BalanceLayout`), so the tests can call the reference
without a fit.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Final, Literal

import numpy as np

from .._typing import BoolArray, FloatArray, IntArray
from ..inference.delta import reference_quantiles, two_sided_pvalues

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ..data.replicates import ReplicateWeights
    from ..validation._weight_calibration import CaseControlDesign, PhaseTwoDesign

__all__ = [
    "BALANCE_ALPHA",
    "BALANCE_TAG",
    "BalanceLayout",
    "Contrast",
    "balance_stream",
]

#: The family error rate of one call's rows.
BALANCE_ALPHA: Final = 0.05

#: ``1 / BALANCE_ALPHA``, the integer the finding rule ``(1 + k) / (B + 1) < alpha / (2 m)``
#: is evaluated with: ``2 m (1 + k) / alpha = 40 m (1 + k) < B + 1``.
_INVERSE_HALF_ALPHA: Final = 40

#: The tag of the balance draw stream, ``SeedSequence([seed, BALANCE_TAG])``. "BAL1" in ASCII,
#: four nonzero bytes: a zero tag would alias ``default_rng(seed)``, because ``SeedSequence``
#: pads with zeros. Apart from refute's child tags one to five and the latent tag 3, from
#: ``COUPLING_SEED_TAG = 0x43504C31``, ``_COLLISION_TAG = 0x434F5645`` and
#: ``_SIMULATION_SEED_TAG = 0x47464D31``.
BALANCE_TAG: Final = 0x42414C31

#: The price of a point call above which the default draws are reduced, in picoseconds of one
#: thread: 30 seconds. The price is a deterministic count (:func:`draw_price`), not a timing,
#: so a recorded seed replays the same table on any machine.
_POINT_WORK_CAP: Final = 30 * 10**12

#: The point redraw pass's price per unit and draw, in picoseconds: ``_PRICE_DRAW`` for the
#: uniform, ``_PRICE_ARM`` per arm (the treatment comparison and the indicator),
#: ``_PRICE_COLUMN`` per GEMM column (:func:`gemm_columns`), and ``_PRICE_BUILD`` per element of
#: ``M`` rebuilt once per batch. Each is set so the priced time is at least the measured one
#: on every cell of the measurement grid (an upper envelope): warm medians of three whole
#: redraw passes at one thread, K in {2, 3, 5}, the ATE, ATT and ATC, m in {1, 4, 11, 30} at
#: n = 50,000 and 300,000, and five shapes at n = 3e6 and 1e7 (the smallest batches), on an
#: Intel Xeon at 2.1 GHz with NumPy 2.5 and OpenBLAS 0.3.34 (SkylakeX). The envelope prices
#: those cells at 1.0 to 1.8 times their measured time.
_PRICE_DRAW: Final = 88
_PRICE_ARM: Final = 5866
_PRICE_COLUMN: Final = 68
_PRICE_BUILD: Final = 5685

#: The default draws per row of the call, and their floor: about 20 draws in each tail at
#: the threshold.
_DRAWS_PER_ROW: Final = 800
_MIN_DEFAULT_DRAWS: Final = 2000

#: The fewest draws per row the work cap may leave before the normal reference takes over:
#: about five draws in each tail at the threshold.
_FEWEST_DRAWS_PER_ROW: Final = 200

#: The memory budget of the draws in bytes (:func:`batch_size` states what it holds).
_MEMORY_BUDGET: Final = 2**28

#: How far a drawn score's row sum may depart from one.
_SIMPLEX_TOLERANCE: Final = 1e-8

#: Elements of one chunk of ``M`` in the redraw pass (8 MiB of float64 across every arm), and
#: its most rows.
_CHUNK_ELEMENTS: Final = 2**20
_CHUNK_ROWS: Final = 8192

#: Elements of one ``n x columns`` block of the influence curve.
_BLOCK: Final = 2**22

#: Elements per row chunk of a null-form block: a chunk's influence values and buffers stay in
#: cache, and the column sums continue across chunks in row order (:func:`_continue_sum`).
_NULL_CHUNK: Final = 2**15

Reference = Literal[
    "randomization",
    "normal_clustered",
    "normal_large",
    "replicate_t",
    "normal_case_control",
    "normal_two_phase",
]

#: How each design's band is read (X132 plan C sec. 2.6). A ``"tested"`` band gives findings;
#: a ``"descriptive"`` one is printed, but a row outside it is not a finding. The design pilot
#: P0-C (``tests/studies/inverse_weight_calibration_designs_p0c.json``) measured each band's
#: family-wise size at the truth. The replicate and case-control bands passed and are tested.
#: The two-phase band's witness rows rejected above its reference (about 0.025 and 0.019 at
#: 0.0125), so it stays descriptive.
DESIGN_BAND_FORMS: Final[dict[str, Literal["descriptive", "tested"]]] = {
    "replicate_t": "tested",
    "normal_case_control": "tested",
    "normal_two_phase": "descriptive",
}


@dataclass(frozen=True)
class Contrast:
    """One comparison of the table, by arm index.

    Parameters
    ----------
    group : int
        The arm of the first group.
    rest : tuple of int
        The arms of the second group.
    focal : int or None
        For the ATT or ATC, the arm whose units keep their weight and whose odds tilt the
        others; ``None`` for the ATE, where each unit counts as one over its own arm's score.
    spread : tuple of int
        The arms whose base-weighted variances make the spread.
    """

    group: int
    rest: tuple[int, ...]
    focal: int | None
    spread: tuple[int, ...]


@dataclass(frozen=True)
class BalanceLayout:
    """Everything the weighted SMDs read besides the treatments, on the recorded rows.

    Parameters
    ----------
    score : FloatArray
        ``(n, K)`` unclipped score, one column per arm: the law the treatments are drawn from.
    clipped : FloatArray
        ``(n, K)`` score within the fit's bounds, which the weights divide by.
    base : FloatArray
        ``(n,)`` data weights.
    matrix : FloatArray
        ``(n, p)`` covariates and declared functions, each centred at its base-weighted mean
        (the SMD does not move).
    contrasts : tuple of Contrast
        The comparisons. Rows run contrast by contrast, columns within each.
    refill : callable or None, default=None
        Writes the centred ``matrix`` again into the array it is given, from the same source
        and by the same operations that built it, so the bytes come back identical. With it,
        the spread pass squares deviations in ``matrix`` itself and then refills it, rather
        than holding a second ``(n, p)`` array. It is bound to this ``matrix``: a
        :func:`dataclasses.replace` that swaps the matrix must drop or replace it too.
    centre : FloatArray or None, default=None
        The base-weighted means :func:`layout` subtracted, for a ``refill``.
    """

    score: FloatArray
    clipped: FloatArray
    base: FloatArray
    matrix: FloatArray
    contrasts: tuple[Contrast, ...]
    refill: Callable[[FloatArray], None] | None = None
    centre: FloatArray | None = None

    @property
    def n(self) -> int:
        return int(self.base.shape[0])

    @property
    def arms(self) -> int:
        return int(self.score.shape[1])

    @property
    def rows(self) -> int:
        return len(self.contrasts) * int(self.matrix.shape[1])

    def on_simplex(self) -> bool:
        """Whether every row of the drawn score is a distribution over the arms."""
        score = self.score
        return bool(
            np.all(np.isfinite(score))
            and np.all(score >= 0.0)
            and np.all(np.abs(score.sum(axis=1) - 1.0) <= _SIMPLEX_TOLERANCE)
        )


def layout(
    score: FloatArray,
    clipped: FloatArray,
    base: FloatArray,
    matrix: FloatArray,
    contrasts: tuple[Contrast, ...],
    *,
    owned: bool = False,
) -> BalanceLayout:
    """A :class:`BalanceLayout` with the matrix centred at its base-weighted means.

    Parameters
    ----------
    score : FloatArray
        ``(n, K)`` unclipped score.
    clipped : FloatArray
        ``(n, K)`` clipped score.
    base : FloatArray
        ``(n,)`` data weights.
    matrix : FloatArray
        ``(n, p)`` columns.
    contrasts : tuple of Contrast
        The comparisons.
    owned : bool, default=False
        Whether ``matrix`` is a C-ordered float array that the caller hands over, so it is
        centred in place instead of copied. The values are the same either way.

    Returns
    -------
    BalanceLayout
        The layout.
    """
    base = np.asarray(base, dtype=float)
    matrix = np.asarray(matrix, dtype=float).reshape(base.shape[0], -1)
    total = float(base.sum())
    centre = (base @ matrix) / total if total > 0 else np.zeros(matrix.shape[1])
    if owned:
        matrix -= centre
    else:
        matrix = matrix - centre
    return BalanceLayout(
        score=np.asarray(score, dtype=float),
        clipped=np.asarray(clipped, dtype=float),
        base=base,
        matrix=matrix,
        contrasts=tuple(contrasts),
        centre=centre,
    )


def balance_stream(seed: int) -> np.random.Generator:
    """The generator of the balance draws for a resolved seed.

    Parameters
    ----------
    seed : int
        The resolved root seed.

    Returns
    -------
    numpy.random.Generator
        ``default_rng(SeedSequence([seed, BALANCE_TAG]))``.
    """
    return np.random.default_rng(np.random.SeedSequence([int(seed), BALANCE_TAG]))


# ------------------------------------------------------------------ the statistic


@dataclass(frozen=True)
class _Columns:
    """Which per-arm sums the call's contrasts read, and where each sits in its arm's block.

    Arm ``a``'s block of ``M`` holds, for each unit, a spread part when ``a`` is in some
    contrast's ``spread`` (``base x``, ``base x^2``, ``base``, ``base^2``: ``2 m + 2`` columns)
    and a weight part for each focal ``f`` that some contrast reads at ``a`` with ``a != f``
    (``omega x``, ``omega``: ``m + 1`` columns, ``omega`` from :func:`_arm_weight`). The sums
    of a draw are ``1{T = a} @ M_a``, so a group or rest that holds no unit sums to an exact
    zero and its Hajek mean is ``nan``, as the spread of an empty arm is.
    """

    spread: dict[int, int]  # arm -> offset of its spread part
    weight: dict[tuple[int, int | None], int]  # (arm, focal) -> offset of its weight part
    width: dict[int, int]  # arm -> its block's columns

    @property
    def total(self) -> int:
        return sum(self.width.values())


def _columns(lay: BalanceLayout) -> _Columns:
    return _columns_of(lay.arms, int(lay.matrix.shape[1]), lay.contrasts)


def _columns_of(arms: int, m: int, contrasts: Sequence[Contrast]) -> _Columns:
    """:func:`_columns` from the layout's shape alone, so a layout need not be built."""
    spread_arms = sorted({arm for contrast in contrasts for arm in contrast.spread})
    pairs: list[tuple[int, int | None]] = []
    for contrast in contrasts:
        for arm in (contrast.group, *contrast.rest):
            if arm == contrast.focal:
                if arm not in spread_arms:
                    raise ValueError(
                        f"arm {arm} is the focal arm of a contrast but in no spread, so its "
                        "base-weighted sums are not built"
                    )
                continue
            if (arm, contrast.focal) not in pairs:
                pairs.append((arm, contrast.focal))
    spread: dict[int, int] = {}
    weight: dict[tuple[int, int | None], int] = {}
    width: dict[int, int] = {}
    for arm in range(arms):
        offset = 0
        if arm in spread_arms:
            spread[arm] = offset
            offset += 2 * m + 2
        for pair in pairs:
            if pair[0] == arm:
                weight[pair] = offset
                offset += m + 1
        if offset:
            width[arm] = offset
    return _Columns(spread=spread, weight=weight, width=width)


def gemm_columns(lay: BalanceLayout) -> int:
    """``W``: the columns of every arm's block of ``M`` together, the GEMM width of a draw.

    Parameters
    ----------
    lay : BalanceLayout
        The layout.

    Returns
    -------
    int
        ``K (3 m + 3)`` for the ATE, ``(K - 1)(3 m + 3)`` for the ATT,
        ``(2 m + 2) + (K - 1)(m + 1)`` for the ATC, and the sum of the contrasts' blocks in
        general.
    """
    return _columns(lay).total


def gemm_width(arms: int, columns: int, contrasts: Sequence[Contrast]) -> int:
    """:func:`gemm_columns` from the layout's shape alone.

    Parameters
    ----------
    arms : int
        ``K``.
    columns : int
        ``m``, the layout's columns.
    contrasts : sequence of Contrast
        The comparisons.

    Returns
    -------
    int
        The same width :func:`gemm_columns` gives for a layout of that shape.
    """
    return _columns_of(arms, columns, contrasts).total


def _chunk_rows(n: int, width: int) -> int:
    """Rows per chunk of ``M``, chosen from ``(n, W)`` only: at most :data:`_CHUNK_ROWS`, so the
    ``(b, c)`` indicator stays small beside the ``(b, n)`` treatments, and at most
    :data:`_CHUNK_ELEMENTS` elements of ``M``."""
    return max(1, min(n, _CHUNK_ROWS, max(256, _CHUNK_ELEMENTS // max(width, 1))))


def _checked_clip(lay: BalanceLayout) -> None:
    check_clipped(lay.clipped)


def check_clipped(clipped: FloatArray) -> None:
    """Refuse bounded probabilities that are zero or not finite, as :func:`smd` does.

    Raises
    ------
    ValueError
        If a bounded probability is zero or not finite.
    """
    if not (np.all(np.isfinite(clipped)) and np.all(clipped > 0.0)):
        bad = ~(np.isfinite(clipped) & (clipped > 0.0))
        row, arm = (int(i) for i in np.argwhere(bad)[0])
        raise ValueError(
            "the bounded treatment probabilities the balance weights divide by must be finite "
            f"and positive; arm {arm} of row {row} is {clipped[row, arm]!r}, so the lower "
            "bound is zero or the score is unbounded there, and that unit has no finite weight"
        )


def _fill_block(
    lay: BalanceLayout,
    cols: _Columns,
    arm: int,
    rows: slice,
    out: FloatArray,
) -> None:
    """Arm ``arm``'s block of ``M`` on ``rows``, written into ``out`` (``(c, W_a)``).

    The weights are computed on the chunk alone, so no full-length array is held.
    """
    m = int(lay.matrix.shape[1])
    x = lay.matrix[rows]
    base = lay.base[rows]
    offset = cols.spread.get(arm)
    if offset is not None:
        np.multiply(base[:, None], x, out=out[:, offset : offset + m])
        np.multiply(out[:, offset : offset + m], x, out=out[:, offset + m : offset + 2 * m])
        out[:, offset + 2 * m] = base
        np.multiply(base, base, out=out[:, offset + 2 * m + 1])
    for pair, start in cols.weight.items():
        if pair[0] != arm:
            continue
        omega = _arm_weight(lay, arm, pair[1], rows)
        np.multiply(omega[:, None], x, out=out[:, start : start + m])
        out[:, start + m] = omega


def _arm_sums(lay: BalanceLayout, cols: _Columns, treatment: IntArray) -> dict[int, FloatArray]:
    """``1{T = a} @ M_a`` for every arm with a block, ``(B, W_a)``, accumulated over row chunks.

    The chunks depend on ``(n, W)`` only. The last bits of a draw's sums may still vary with
    the batch through the BLAS kernel (one draw runs as a matrix-vector product), as they did
    before.
    """
    draws, n = treatment.shape
    chunk = _chunk_rows(n, cols.total)
    sums = {arm: np.zeros((draws, width)) for arm, width in cols.width.items()}
    products = {arm: np.empty((draws, width)) for arm, width in cols.width.items()}
    blocks = {arm: np.empty((chunk, width)) for arm, width in cols.width.items()}
    hit = np.empty((draws, chunk), dtype=bool)
    indicator = np.empty((draws, chunk))
    for start in range(0, n, chunk):
        stop = min(n, start + chunk)
        size = stop - start
        rows = slice(start, stop)
        labels = treatment[:, rows]
        for arm in cols.width:
            block = blocks[arm][:size]
            _fill_block(lay, cols, arm, rows, block)
            np.equal(labels, arm, out=hit[:, :size])
            np.copyto(indicator[:, :size], hit[:, :size])
            np.matmul(indicator[:, :size], block, out=products[arm])
            sums[arm] += products[arm]
    return sums


def smd(lay: BalanceLayout, treatment: IntArray) -> FloatArray:
    """The weighted SMD of every row for each of a batch of treatment vectors.

    Each arm's sums are one product of its indicator with its block of ``M``
    (:func:`gemm_columns`); the group, rest and spread sums are sums of those blocks. The
    elementwise products are the ones a per-unit weight gives, so only the summation order
    differs from summing each weighted column directly.

    Parameters
    ----------
    lay : BalanceLayout
        The layout.
    treatment : IntArray
        ``(B, n)`` arm indices.

    Returns
    -------
    FloatArray
        ``(B, rows)``; ``nan`` where a group or a spread arm is empty.

    Raises
    ------
    ValueError
        If a bounded probability is zero or not finite.
    """
    _checked_clip(lay)
    treatment = np.atleast_2d(treatment)
    draws = treatment.shape[0]
    m = int(lay.matrix.shape[1])
    cols = _columns(lay)
    sums = _arm_sums(lay, cols, treatment)

    def part(arm: int, focal: int | None) -> tuple[FloatArray, FloatArray]:
        """The weighted column sums and the weight total of ``arm``'s units toward ``focal``."""
        block = sums[arm]
        if arm == focal:
            offset = cols.spread[arm]
            return block[:, offset : offset + m], block[:, offset + 2 * m]
        offset = cols.weight[(arm, focal)]
        return block[:, offset : offset + m], block[:, offset + m]

    variance: dict[int, FloatArray] = {}
    out = np.empty((draws, lay.rows))
    with np.errstate(divide="ignore", invalid="ignore"):
        for arm, offset in cols.spread.items():
            block = sums[arm]
            first = block[:, offset : offset + m]
            second = block[:, offset + m : offset + 2 * m]
            total = block[:, offset + 2 * m]
            square_weights = block[:, offset + 2 * m + 1]
            mean = first / total[:, None]
            effective = total - square_weights / total
            value = (second - first * mean) / effective[:, None]
            bad = ~(total > 0) | ~(effective > 0)
            value[bad] = np.nan
            variance[arm] = value
        for index, contrast in enumerate(lay.contrasts):
            group_sum, group_total = part(contrast.group, contrast.focal)
            rest_sum = np.zeros((draws, m))
            rest_total = np.zeros(draws)
            for arm in contrast.rest:
                arm_sum, arm_total = part(arm, contrast.focal)
                rest_sum = rest_sum + arm_sum
                rest_total = rest_total + arm_total
            spread = np.sqrt(np.mean([variance[arm] for arm in contrast.spread], axis=0))
            spread[~(spread > 0)] = np.nan
            difference = group_sum / group_total[:, None] - rest_sum / rest_total[:, None]
            out[:, index * m : (index + 1) * m] = difference / spread
    return out


def _own_score(clipped: FloatArray, treatment: IntArray) -> FloatArray:
    own = np.empty(treatment.shape)
    for arm in range(clipped.shape[1]):
        np.copyto(own, clipped[:, arm], where=treatment == arm)
    return own


def _weights(
    lay: BalanceLayout, treatment: IntArray, own: FloatArray, focal: int | None
) -> FloatArray:
    """Each unit's weight: one over its own arm's score, or the tilted weight toward ``focal``."""
    if focal is None:
        return lay.base / own
    omega = (lay.base * lay.clipped[:, focal]) / own
    np.copyto(omega, np.broadcast_to(lay.base, omega.shape), where=treatment == focal)
    return omega


# ------------------------------------------------------------------ the redraw reference


def draw_price(lay: BalanceLayout) -> int:
    """The price of one point redraw, in picoseconds of one thread.

    ``n (c_draw + c_arm K + c_col W) + ceil(c_build n W / b)``, with ``W`` the GEMM columns
    (:func:`gemm_columns`) and ``b`` the draws per batch (:func:`batch_size`), since ``M`` is
    rebuilt once per batch. An integer computed from the layout alone.

    Parameters
    ----------
    lay : BalanceLayout
        The layout.

    Returns
    -------
    int
        Picoseconds.
    """
    n, width = lay.n, gemm_columns(lay)
    batch = batch_size(n, lay.arms, [(n, width)])
    per_unit = _PRICE_DRAW + _PRICE_ARM * lay.arms + _PRICE_COLUMN * width
    return n * per_unit + -(-(_PRICE_BUILD * n * width) // batch)


def default_draws(lay: BalanceLayout, family: int) -> int | None:
    """The draws a call runs without ``draws=``, or ``None`` when the normal reference serves.

    The default ``max(2000, 800 m)`` is reduced to the largest count whose price
    ``B x draw_price`` stays within :data:`_POINT_WORK_CAP` (30 seconds), provided
    ``B >= 200 m``.

    Parameters
    ----------
    lay : BalanceLayout
        The layout.
    family : int
        The rows in the family, which set the tail the draws must resolve.

    Returns
    -------
    int or None
        The draws.
    """
    wanted = max(_MIN_DEFAULT_DRAWS, _DRAWS_PER_ROW * family)
    per_draw = max(draw_price(lay), 1)
    if wanted * per_draw <= _POINT_WORK_CAP:
        return wanted
    allowed = _POINT_WORK_CAP // per_draw
    return int(allowed) if allowed >= _FEWEST_DRAWS_PER_ROW * family else None


def forced_seconds(lay: BalanceLayout, family: int) -> float:
    """The seconds the default draws would take, for the note of a call above the cap.

    Parameters
    ----------
    lay : BalanceLayout
        The layout.
    family : int
        The rows in the family.

    Returns
    -------
    float
        The default draws times :func:`draw_price`, in seconds.
    """
    wanted = max(_MIN_DEFAULT_DRAWS, _DRAWS_PER_ROW * family)
    return wanted * draw_price(lay) / 10**12


def _uniform_draws(n: int) -> int:
    """Uniform vectors drawn at once: their 9 bytes per element take an eighth of the budget."""
    return max(1, _MEMORY_BUDGET // (8 * 9 * max(n, 1)))


def batch_size(n: int, arms: int, layers: Sequence[tuple[int, int]], extra: int = 0) -> int:
    """Draws per batch within :data:`_MEMORY_BUDGET`.

    The largest ``b`` with ``t b n + 9 s n + max_l (9 b c_l + 8 c_l W_l + 16 b W_l) + b e <=
    budget``: the drawn treatments (``t`` is the code's bytes plus one byte of headroom: 2 with
    ``int8`` codes, 3 with ``int16`` at 127 arms or more), ``s`` uniform vectors and their
    comparison (:func:`_uniform_draws`), and, for the widest layer, the ``(b, c_l)`` indicator
    and mask of a chunk of ``c_l`` rows (:func:`_chunk_rows`), that chunk of ``M``, the product
    and its accumulator, and ``e`` bytes per draw a caller holds beside them. Layers are summed
    one at a time, so the largest one counts.

    Parameters
    ----------
    n : int
        The rows the treatments are drawn for.
    arms : int
        The arms, which set the treatment code's width.
    layers : sequence of (int, int)
        Each layer's rows and GEMM columns ``W`` (:func:`gemm_columns`); a point call has one.
    extra : int
        Bytes per draw the caller holds besides (a longitudinal layer's copy of its labels).

    Returns
    -------
    int
        At least one.
    """
    n = max(n, 1)
    code = 2 if arms < 127 else 3
    chunks = [(_chunk_rows(max(rows, 1), width), width) for rows, width in layers]
    fixed = 9 * _uniform_draws(n) * n + max(8 * c * w for c, w in chunks)
    per_draw = code * n + max(9 * c + 16 * w for c, w in chunks) + extra
    return max(1, (_MEMORY_BUDGET - fixed) // per_draw)


def _drawn_treatments(cumulative: FloatArray, count: int, rng: np.random.Generator) -> IntArray:
    """``count`` treatment vectors, each row's arm drawn from its score's cumulative row.

    The uniforms are drawn :func:`_uniform_draws` vectors at a time; the stream does not
    depend on how the draws are split.
    """
    n = cumulative.shape[0]
    kind = np.int8 if cumulative.shape[1] < 127 else np.int16
    treatment = np.zeros((count, n), dtype=kind)
    step = _uniform_draws(n)
    for start in range(0, count, step):
        stop = min(count, start + step)
        uniform = rng.random((stop - start, n))
        for arm in range(cumulative.shape[1] - 1):
            treatment[start:stop] += uniform >= cumulative[:, arm]
        del uniform
    return treatment


def _smd_null_draws(lay: BalanceLayout, draws: int, rng: np.random.Generator) -> FloatArray:
    """The weighted SMD of every row under ``draws`` treatment vectors drawn from the score.

    The treatments are drawn from the unclipped score; the weights, the Hajek means and the
    spread are recomputed from the clipped score in every draw. Draws run in batches sized
    by :func:`batch_size`, so memory stays within :data:`_MEMORY_BUDGET` wherever one draw
    fits in it (the layout itself, held by the caller, is not counted); the stream does not
    depend on the batch size.

    Parameters
    ----------
    lay : BalanceLayout
        The layout; its score must be on the simplex.
    draws : int
        The draws.
    rng : numpy.random.Generator
        The stream, from :func:`balance_stream`.

    Returns
    -------
    FloatArray
        ``(draws, rows)``; ``nan`` where a drawn group or spread arm is empty.
    """
    cumulative = np.cumsum(lay.score, axis=1)
    out = np.empty((draws, lay.rows))
    size = batch_size(lay.n, lay.arms, [(lay.n, gemm_columns(lay))])
    for start in range(0, draws, size):
        stop = min(draws, start + size)
        treatment = _drawn_treatments(cumulative, stop - start, rng)
        out[start:stop] = smd(lay, treatment)
        del treatment
    return out


def tail_counts(observed: FloatArray, drawn: FloatArray) -> tuple[IntArray, IntArray]:
    """Draws at or above, and at or below, each row's observed SMD; a ``nan`` draw counts in both.

    Parameters
    ----------
    observed : FloatArray
        ``(rows,)`` observed SMDs.
    drawn : FloatArray
        ``(B, rows)`` drawn SMDs.

    Returns
    -------
    tuple of IntArray
        ``k_hi`` and ``k_lo``.
    """
    empty = ~np.isfinite(drawn)
    with np.errstate(invalid="ignore"):
        high = np.sum((drawn >= observed) | empty, axis=0)
        low = np.sum((drawn <= observed) | empty, axis=0)
    return high.astype(int), low.astype(int)


def randomization_p(high: int, low: int, draws: int) -> float:
    """``min(1, 2 min((1 + k_hi)/(B + 1), (1 + k_lo)/(B + 1)))``.

    Parameters
    ----------
    high : int
        Draws at or above the observed SMD.
    low : int
        Draws at or below it.
    draws : int
        ``B``.

    Returns
    -------
    float
        The p-value.
    """
    return min(1.0, 2.0 * (1 + min(high, low)) / (draws + 1))


def is_finding(high: int, low: int, draws: int, family: int) -> bool:
    """``p < 0.05/m``, in integers: ``40 m (1 + k) < B + 1`` for the smaller tail count.

    Parameters
    ----------
    high : int
        Draws at or above the observed SMD.
    low : int
        Draws at or below it.
    draws : int
        ``B``.
    family : int
        ``m``.

    Returns
    -------
    bool
        Whether the row is a finding.
    """
    return _INVERSE_HALF_ALPHA * family * (1 + min(high, low)) < draws + 1


def band_rank(draws: int, family: int) -> int:
    """``k_max + 1``: the rank of the band's ends among the draws.

    ``k_max = ceil((B + 1)/(40 m)) - 2`` is the largest tail count that still satisfies
    :func:`is_finding`.

    Parameters
    ----------
    draws : int
        ``B``.
    family : int
        ``m``.

    Returns
    -------
    int
        The rank, at least one when ``B >= 40 m``.
    """
    divisor = _INVERSE_HALF_ALPHA * family
    return -(-(draws + 1) // divisor) - 1


def band(drawn: FloatArray, rank: int) -> tuple[FloatArray, FloatArray]:
    """The ``rank``-th smallest and ``rank``-th largest draw of each row.

    A ``nan`` draw ranks as extreme in both directions.

    Parameters
    ----------
    drawn : FloatArray
        ``(B, rows)``.
    rank : int
        ``k_max + 1``.

    Returns
    -------
    tuple of FloatArray
        ``smd_null_low`` and ``smd_null_high``.
    """
    empty = ~np.isfinite(drawn)
    low = np.sort(np.where(empty, -np.inf, drawn), axis=0)[rank - 1]
    high = -np.sort(-np.where(empty, np.inf, drawn), axis=0)[rank - 1]
    return low, high


# ------------------------------------------------------------------ influence and normal forms


@dataclass(frozen=True)
class _Moments:
    """The observed plug-in quantities of one contrast, per column."""

    omega: FloatArray  # (n,) observed weights
    group: FloatArray  # (n,) observed group indicator
    rest: FloatArray  # (n,) observed rest indicator
    group_total: float
    rest_total: float
    group_mean: FloatArray  # (p,)
    rest_mean: FloatArray
    arm_mean: dict[int, FloatArray]
    arm_variance: dict[int, FloatArray]
    arm_total: dict[int, float]
    arm_square: dict[int, float]
    spread: FloatArray
    smd: FloatArray


_Spread = tuple[FloatArray, FloatArray, float, float]


def _moments(
    lay: BalanceLayout,
    treatment: IntArray,
    contrast: Contrast,
    spreads: dict[int, _Spread] | None = None,
) -> _Moments:
    held = treatment.reshape(1, -1)
    own = _own_score(lay.clipped, held)
    omega = _weights(lay, held, own, contrast.focal)[0]
    group = (treatment == contrast.group).astype(float)
    rest = np.isin(treatment, contrast.rest).astype(float)
    matrix, base = lay.matrix, lay.base
    group_total = float(np.sum(omega * group))
    rest_total = float(np.sum(omega * rest))
    group_mean = ((omega * group) @ matrix) / group_total
    rest_mean = ((omega * rest) @ matrix) / rest_total
    means: dict[int, FloatArray] = {}
    variances: dict[int, FloatArray] = {}
    totals: dict[int, float] = {}
    squares: dict[int, float] = {}
    for arm in contrast.spread:
        if spreads is not None and arm in spreads:
            # An arm's spread moments read the treatment, the base weights and the table
            # only, so another contrast of the same call already computed these values.
            means[arm], variances[arm], totals[arm], squares[arm] = spreads[arm]
            continue
        weighted = np.where(treatment == arm, base, 0.0)
        total = float(weighted.sum())
        square = float(weighted @ base)
        mean = (weighted @ matrix) / total
        effective = total - square / total
        means[arm] = mean
        if lay.refill is None:
            deviation = matrix - mean
            np.square(deviation, out=deviation)
            variances[arm] = (weighted @ deviation) / effective
            del deviation
        else:
            # The same elementwise steps and the same product as above, on the layout's own
            # array, which is then written again from its source.
            try:
                np.subtract(matrix, mean, out=matrix)
                np.square(matrix, out=matrix)
                variances[arm] = (weighted @ matrix) / effective
            finally:
                lay.refill(matrix)
        totals[arm] = total
        squares[arm] = square
        if spreads is not None:
            spreads[arm] = (mean, variances[arm], total, square)
    spread = np.sqrt(np.mean([variances[arm] for arm in contrast.spread], axis=0))
    return _Moments(
        omega=omega,
        group=group,
        rest=rest,
        group_total=group_total,
        rest_total=rest_total,
        group_mean=group_mean,
        rest_mean=rest_mean,
        arm_mean=means,
        arm_variance=variances,
        arm_total=totals,
        arm_square=squares,
        spread=spread,
        smd=(group_mean - rest_mean) / spread,
    )


def _arm_weight(
    lay: BalanceLayout, arm: int, focal: int | None, rows: slice = slice(None)
) -> FloatArray:
    """``omega_i(a)``: the clipped weight each row would have at ``arm``, on ``rows``."""
    base, clipped = lay.base[rows], lay.clipped[rows]
    with np.errstate(divide="ignore", invalid="ignore"):
        if focal is None:
            return base / clipped[:, arm]
        if arm == focal:
            return base.copy()
        return base * clipped[:, focal] / clipped[:, arm]


def _influence_at(
    lay: BalanceLayout,
    moments: _Moments,
    contrast: Contrast,
    arm: int,
    columns: slice,
) -> FloatArray:
    """``IF_i(a)`` of the SMD for every row at ``arm``, the plug-in quantities held observed.

    The delta method on the stack of Hajek and spread moments, with the spread's exact
    derivative under a multiplicative perturbation of the row's data weight:

    - ``phi_G = n omega G (X - mu_G) / sum(omega G)``, ``phi_R`` likewise;
    - ``psi_b = n w B ((X - m_b)^2 - v_b (1 - 2 w / S1_b + S2_b / S1_b^2)) / D_b``, with
      ``D_b = S1_b - S2_b / S1_b`` the reliability-weighted variance's divisor, and
      ``IF_s = (1 / (2 s)) (1 / |S|) sum_b psi_b``;
    - ``IF_SMD = (phi_G - phi_R) / s - SMD IF_s / s``.
    """
    n = lay.n
    x = lay.matrix[:, columns]
    omega = _arm_weight(lay, arm, contrast.focal)
    spread = moments.spread[columns]
    with np.errstate(divide="ignore", invalid="ignore"):
        value = np.zeros_like(x)
        if arm == contrast.group:
            value += (n * omega / moments.group_total)[:, None] * (x - moments.group_mean[columns])
        if arm in contrast.rest:
            value -= (n * omega / moments.rest_total)[:, None] * (x - moments.rest_mean[columns])
        value /= spread
        if arm in contrast.spread:
            w = lay.base
            total = moments.arm_total[arm]
            square = moments.arm_square[arm]
            effective = total - square / total
            factor = 1.0 - 2.0 * w / total + square / total**2
            psi = (n * w / effective)[:, None] * (
                (x - moments.arm_mean[arm][columns]) ** 2
                - moments.arm_variance[arm][columns] * factor[:, None]
            )
            influence_spread = psi / (2.0 * spread * len(contrast.spread))
            value -= moments.smd[columns] * influence_spread / spread
    return value


def influence(lay: BalanceLayout, treatment: IntArray) -> FloatArray:
    """``IF_SMD`` at the observed treatment, ``(n, rows)``.

    Parameters
    ----------
    lay : BalanceLayout
        The layout.
    treatment : IntArray
        ``(n,)`` observed arm indices.

    Returns
    -------
    FloatArray
        The influence value of each row, column by column of the table.
    """
    columns = lay.matrix.shape[1]
    out = np.zeros((lay.n, lay.rows))
    every = slice(0, columns)
    spreads: dict[int, _Spread] = {}
    for index, contrast in enumerate(lay.contrasts):
        moments = _moments(lay, treatment, contrast, spreads)
        block = out[:, index * columns : (index + 1) * columns]
        for arm in range(lay.arms):
            mask = treatment == arm
            block[mask] = _influence_at(lay, moments, contrast, arm, every)[mask]
    return out


@dataclass(frozen=True)
class NullForm:
    """The normal reference's ingredients for every row.

    Parameters
    ----------
    centre : FloatArray
        The plug-in null mean of each row's clipped SMD.
    se : FloatArray
        The null-form standard error, with the within-cluster cross-products when clustered.
    not_psd : FloatArray
        Boolean, per row: a clustered variance that came out negative or zero.
    """

    centre: FloatArray
    se: FloatArray
    not_psd: BoolArray


def _blocks(columns: int, n: int) -> Iterator[slice]:
    size = max(1, _BLOCK // max(n, 1))
    for start in range(0, columns, size):
        yield slice(start, min(columns, start + size))


def null_form(
    lay: BalanceLayout, treatment: IntArray, cluster: FloatArray | None = None
) -> NullForm:
    """The plug-in centre and the null-form standard error of every row.

    ``se^2 = (sum_i sum_a s_a (IF_i(a) - c_i)^2 + sum_c sum_{i != j in c} e_i e_j) / n^2``, with
    ``c_i = sum_a s_a IF_i(a)``, ``e_i = IF_i(A_i) - c_i`` and the cross term only on a
    clustered fit. The centre replaces each arm indicator in the numerator and denominator of
    each Hajek mean by the unclipped score: ``sum_i sum_a s_a omega_i(a) G_i(a) X_i /
    sum_i sum_a s_a omega_i(a) G_i(a)``, the spread held observed.

    Parameters
    ----------
    lay : BalanceLayout
        The layout.
    treatment : IntArray
        ``(n,)`` observed arm indices.
    cluster : FloatArray or None
        ``(n,)`` cluster labels, or ``None``.

    Returns
    -------
    NullForm
        Per row; NaN on the rows of a contrast with an arm that has no weighted row.
    """
    n, columns = lay.n, lay.matrix.shape[1]
    centre = np.full(lay.rows, np.nan)
    se = np.full(lay.rows, np.nan)
    not_psd = np.zeros(lay.rows, dtype=bool)
    codes = None if cluster is None else np.unique(np.asarray(cluster), return_inverse=True)[1]
    # An arm whose score is positive on every row needs no ``np.where`` guard: the guarded and
    # unguarded products are then the same numbers.
    positive = [bool(np.all(lay.score[:, arm] > 0)) for arm in range(lay.arms)]
    spreads: dict[int, _Spread] = {}
    with np.errstate(divide="ignore", invalid="ignore"):
        for index, contrast in enumerate(lay.contrasts):
            if not all(np.any((treatment == arm) & (lay.base > 0)) for arm in contrast.spread):
                # An arm the contrast reads has no weighted row here, so its observed moments,
                # and the rows' null form with them, are undefined: the rows stay NaN. Data
                # weights are finite and non-negative, so this is exactly when `_moments`
                # would divide by a zero arm total.
                continue
            moments = _moments(lay, treatment, contrast, spreads)
            part = slice(index * columns, (index + 1) * columns)
            centre[part] = _centre(lay, contrast, moments)
            values = np.full(columns, np.nan)
            flags = np.zeros(columns, dtype=bool)
            for block in _blocks(columns, n):
                if block.stop - block.start == 1:
                    total = _whole_block_total(lay, moments, contrast, block, treatment, codes)
                else:
                    total = _chunked_block_total(
                        lay, moments, contrast, block, treatment, codes, positive
                    )
                flags[block] = ~(total > 0)
                values[block] = np.where(total > 0, np.sqrt(np.maximum(total, 0.0)) / n, np.nan)
            se[part] = values
            not_psd[part] = flags if codes is not None else False
    return NullForm(centre=centre, se=se, not_psd=not_psd)


def _whole_block_total(
    lay: BalanceLayout,
    moments: _Moments,
    contrast: Contrast,
    block: slice,
    treatment: IntArray,
    codes: IntArray | None,
) -> FloatArray:
    """``n^2 se^2`` of one block over all rows at once.

    A one-column block is contiguous, so numpy sums it pairwise, and only this whole-array
    form keeps that order.
    """
    n = lay.n
    mean = np.zeros((n, block.stop - block.start))
    observed = np.zeros_like(mean)
    for arm in range(lay.arms):
        at = _influence_at(lay, moments, contrast, arm, block)
        weight = lay.score[:, arm][:, None]
        mean += np.where(weight > 0, weight * at, 0.0)
        mask = treatment == arm
        observed[mask] = at[mask]
    total = np.zeros(block.stop - block.start)
    for arm in range(lay.arms):
        at = _influence_at(lay, moments, contrast, arm, block)
        weight = lay.score[:, arm][:, None]
        total += np.sum(np.where(weight > 0, weight * (at - mean) ** 2, 0.0), axis=0)
    if codes is not None:
        residual = observed - mean
        sums = np.zeros((int(codes.max()) + 1, residual.shape[1]))
        np.add.at(sums, codes, residual)
        total += np.sum(sums**2, axis=0) - np.sum(residual**2, axis=0)
    return total


def _continue_sum(running: FloatArray | None, chunk: FloatArray) -> FloatArray:
    """The column sums of the rows so far and ``chunk``, in the order of one ``axis=0`` sum.

    For a C-ordered ``(rows, b)`` float array with ``b >= 2``, numpy's ``axis=0`` sum adds the
    rows one after another into the running row. Prepending the running row to the next chunk
    continues that sequence exactly, so the chunked sums are the whole-array sums, bit for bit.
    A one-column array is summed pairwise instead, which is why :func:`_whole_block_total`
    handles it.
    """
    if chunk.ndim != 2 or chunk.shape[1] < 2:
        raise ValueError("a continued column sum needs a chunk of at least two columns")
    if running is None:
        return np.add.reduce(chunk, axis=0)
    return np.add.reduce(np.concatenate([running[None, :], chunk]), axis=0)


@dataclass(frozen=True)
class _ArmTerms:
    """One arm's column constants of :func:`_influence_at` on one block."""

    group: bool
    rest: bool
    spread_arm: bool
    spread: FloatArray
    group_mean: FloatArray
    rest_mean: FloatArray
    total: float
    square: float
    effective: float
    arm_mean: FloatArray
    arm_variance: FloatArray
    divisor: FloatArray
    smd: FloatArray


def _arm_terms(moments: _Moments, contrast: Contrast, arm: int, block: slice) -> _ArmTerms:
    group = arm == contrast.group
    rest = arm in contrast.rest
    spread_arm = arm in contrast.spread
    spread = moments.spread[block]
    total = square = effective = float("nan")
    unused = np.empty(0)  # a term the arm does not read
    arm_mean = arm_variance = divisor = smd_ = unused
    if spread_arm:
        total = moments.arm_total[arm]
        square = moments.arm_square[arm]
        effective = total - square / total
        arm_mean = moments.arm_mean[arm][block]
        arm_variance = moments.arm_variance[arm][block]
        divisor = 2.0 * spread * len(contrast.spread)
        smd_ = moments.smd[block]
    return _ArmTerms(
        group=group,
        rest=rest,
        spread_arm=spread_arm,
        spread=spread,
        group_mean=moments.group_mean[block] if group else unused,
        rest_mean=moments.rest_mean[block] if rest else unused,
        total=total,
        square=square,
        effective=effective,
        arm_mean=arm_mean,
        arm_variance=arm_variance,
        divisor=divisor,
        smd=smd_,
    )


def _influence_rows(
    lay: BalanceLayout,
    moments: _Moments,
    contrast: Contrast,
    arm: int,
    terms: _ArmTerms,
    rows: slice,
    x: FloatArray,
    value: FloatArray,
    scratch: FloatArray,
) -> FloatArray:
    """:func:`_influence_at` on ``rows`` into ``value``: the same operations in the same order."""
    n = lay.n
    omega = _arm_weight(lay, arm, contrast.focal, rows)
    value[...] = 0.0
    if terms.group:
        np.subtract(x, terms.group_mean, out=scratch)
        scratch *= (n * omega / moments.group_total)[:, None]
        value += scratch
    if terms.rest:
        np.subtract(x, terms.rest_mean, out=scratch)
        scratch *= (n * omega / moments.rest_total)[:, None]
        value -= scratch
    value /= terms.spread
    if terms.spread_arm:
        w = lay.base[rows]
        factor = 1.0 - 2.0 * w / terms.total + terms.square / terms.total**2
        np.subtract(x, terms.arm_mean, out=scratch)
        np.square(scratch, out=scratch)
        scratch -= terms.arm_variance * factor[:, None]
        np.multiply((n * w / terms.effective)[:, None], scratch, out=scratch)
        scratch /= terms.divisor
        np.multiply(terms.smd, scratch, out=scratch)
        scratch /= terms.spread
        value -= scratch
    return value


def _chunked_block_total(
    lay: BalanceLayout,
    moments: _Moments,
    contrast: Contrast,
    block: slice,
    treatment: IntArray,
    codes: IntArray | None,
    positive: list[bool],
) -> FloatArray:
    """:func:`_whole_block_total` for a block of at least two columns, a row chunk at a time.

    Each arm's influence on a chunk is computed once into a reused buffer, and every column sum
    continues across chunks in row order (:func:`_continue_sum`), so the result is the same
    bits as the whole-array form, with the chunk's arrays in cache.
    """
    n, width = lay.n, block.stop - block.start
    step = max(64, _NULL_CHUNK // width)
    terms = [_arm_terms(moments, contrast, arm, block) for arm in range(lay.arms)]
    buffers = [np.empty((min(step, n), width)) for _ in range(lay.arms)]
    scratch_all = np.empty((min(step, n), width))
    mean_all = np.empty((min(step, n), width))
    sums_by_arm: list[FloatArray | None] = [None] * lay.arms
    cluster_sums = None if codes is None else np.zeros((int(codes.max()) + 1, width))
    residual_sum: FloatArray | None = None
    for start in range(0, n, step):
        rows = slice(start, min(n, start + step))
        size = rows.stop - rows.start
        x = lay.matrix[rows, block]
        scratch = scratch_all[:size]
        mean = mean_all[:size]
        mean[...] = 0.0
        influence = []
        for arm in range(lay.arms):
            at = _influence_rows(
                lay, moments, contrast, arm, terms[arm], rows, x, buffers[arm][:size], scratch
            )
            influence.append(at)
            weight = lay.score[rows, arm][:, None]
            if positive[arm]:
                np.multiply(weight, at, out=scratch)
                mean += scratch
            else:
                mean += np.where(weight > 0, weight * at, 0.0)
        if codes is not None:
            observed = np.zeros_like(mean)
            held = treatment[rows]
            for arm in range(lay.arms):
                mask = held == arm
                observed[mask] = influence[arm][mask]
        for arm in range(lay.arms):
            weight = lay.score[rows, arm][:, None]
            if positive[arm]:
                np.subtract(influence[arm], mean, out=scratch)
                np.square(scratch, out=scratch)
                np.multiply(weight, scratch, out=scratch)
                squared = scratch
            else:
                squared = np.where(weight > 0, weight * (influence[arm] - mean) ** 2, 0.0)
            sums_by_arm[arm] = _continue_sum(sums_by_arm[arm], squared)
        if codes is not None and cluster_sums is not None:
            residual = observed - mean
            np.add.at(cluster_sums, codes[rows], residual)
            residual_sum = _continue_sum(residual_sum, residual**2)
    total = np.zeros(width)
    for arm in range(lay.arms):
        running = sums_by_arm[arm]
        assert running is not None
        total += running
    if cluster_sums is not None:
        assert residual_sum is not None
        total += np.sum(cluster_sums**2, axis=0) - residual_sum
    return total


def _centre(lay: BalanceLayout, contrast: Contrast, moments: _Moments) -> FloatArray:
    def expected(arms: tuple[int, ...]) -> FloatArray:
        numerator = np.zeros(lay.matrix.shape[1])
        denominator = 0.0
        for arm in arms:
            weight = lay.score[:, arm] * _arm_weight(lay, arm, contrast.focal)
            weight = np.where(lay.score[:, arm] > 0, weight, 0.0)
            numerator += weight @ lay.matrix
            denominator += float(weight.sum())
        return numerator / denominator

    return (expected((contrast.group,)) - expected(contrast.rest)) / moments.spread


# ------------------------------------------------------------------ a survey design's bands


@dataclass(frozen=True)
class BandDesign:
    """A survey design whose variance replaces the null form (X132 plan C sec. 2.6).

    Exactly one field is set. The band keeps the null form's centre and linearization,
    ``SMD - centre ~ sum_i e_i / n`` with ``e_i = IF_i(A_i) - c_i``, and reads the variance
    of that sum from the design.

    Parameters
    ----------
    replicates : ReplicateWeights or None
        Replicate weights over the layout's rows: the replicate variance, with ``t(nu)``
        critical values at the design's degrees of freedom.
    case_control : CaseControlDesign or None
        A case-control design over the layout's rows: the stratified sandwich of the
        resampling units, with the declared prevalence's term when it is estimated.
    two_phase : PhaseTwoDesign or None
        A two-phase design over the layout's rows: the augmented sum's two-term variance,
        the phase-one population term plus the phase-two sampling term.
    """

    replicates: ReplicateWeights | None = None
    case_control: CaseControlDesign | None = None
    two_phase: PhaseTwoDesign | None = None

    def __post_init__(self) -> None:
        count = sum(
            part is not None for part in (self.replicates, self.case_control, self.two_phase)
        )
        if count != 1:
            raise ValueError(f"a band design sets exactly one design; got {count}")

    @property
    def reference(self) -> Reference:
        """The reference the design's bands use."""
        if self.replicates is not None:
            return "replicate_t"
        if self.case_control is not None:
            return "normal_case_control"
        return "normal_two_phase"


def _residual_block(
    lay: BalanceLayout,
    moments: _Moments,
    contrast: Contrast,
    block: slice,
    treatment: IntArray,
    rate: FloatArray | None,
) -> tuple[FloatArray, FloatArray]:
    """``(e, population)`` of one block: ``e_i = IF_i(A_i) - c_i``, ``(n, b)``, and
    ``sum_i r_i sum_a s_a (IF_i(a) - c_i)^2`` with the row rates ``r`` (zeros without them).
    """
    n = lay.n
    mean = np.zeros((n, block.stop - block.start))
    observed = np.zeros_like(mean)
    for arm in range(lay.arms):
        at = _influence_at(lay, moments, contrast, arm, block)
        weight = lay.score[:, arm][:, None]
        mean += np.where(weight > 0, weight * at, 0.0)
        mask = treatment == arm
        observed[mask] = at[mask]
    population = np.zeros(block.stop - block.start)
    if rate is not None:
        for arm in range(lay.arms):
            at = _influence_at(lay, moments, contrast, arm, block)
            weight = (lay.score[:, arm] * rate)[:, None]
            population += np.sum(np.where(weight > 0, weight * (at - mean) ** 2, 0.0), axis=0)
    return observed - mean, population


def _design_variance(
    residual: FloatArray, population: FloatArray, design: BandDesign
) -> tuple[FloatArray, FloatArray]:
    """``(se^2, shift)`` of one block's rows under ``design``.

    - Replicates: ``scale sum_r rscale_r (t_r - t)^2`` of ``t_r = sum_i m_ri e_i / n``,
      already on the scale of ``se^2``.
    - Case-control: the diagonal of the units' stratified sandwich of ``e``, over ``n^2``.
    - Two-phase: ``e`` in the user's scale is ``u x = e pi*`` on the phase-two rows, and
      the augmented sum ``m = sum [(C/pi*) u x - (C/pi* - 1) G(V)]``, with ``G`` the
      regression of ``u x`` on the phase-one columns, replaces ``sum e``, so the centre
      moves by ``(sum e - m) / n``; ``se^2`` is the population term plus the diagonal of
      the sampling term, over ``n^2``.

    The shift is zero off the two-phase design.
    """
    from ..validation._weight_calibration import (
        _case_control_units,
        _case_control_variance,
        _two_phase_moment,
    )

    n = residual.shape[0]
    shift = np.zeros(residual.shape[1])
    if design.replicates is not None:
        from ..inference.replicate import _centre as replicate_centre
        from ..inference.replicate import replicate_statistics

        rw = design.replicates
        totals, full = replicate_statistics(residual, rw)
        deviation = replicate_centre(totals, full, rw)
        return np.asarray(rw.scale * (rw.rscales @ deviation**2), dtype=float), shift
    if design.case_control is not None:
        units, strata, cases = _case_control_units(residual, design.case_control)
        variance = _case_control_variance(units, strata, cases, design.case_control)
        return np.diag(variance) / n**2, shift
    tp = design.two_phase
    assert tp is not None
    target = residual * np.where(tp.phase_two, tp.sampling, 0.0)[:, None]
    moment, sampling = _two_phase_moment(target, tp.augment(target), tp)
    shift = (residual.sum(axis=0) - moment) / n
    return (population + np.diag(sampling)) / n**2, shift


def design_form(
    lay: BalanceLayout, treatment: IntArray, design: BandDesign
) -> tuple[NullForm, int | None]:
    """The centre and standard error of every row under a survey design.

    The centre is the null form's (:func:`null_form`), moved by the augmentation on a
    two-phase design; the standard error is :func:`_design_variance`'s. A design variance is
    a sum of squares, so it is never flagged as not positive semi-definite: a zero variance
    leaves its row out of the family.

    Parameters
    ----------
    lay : BalanceLayout
        The layout, on the design's rows.
    treatment : IntArray
        ``(n,)`` observed arm indices.
    design : BandDesign
        The design.

    Returns
    -------
    tuple
        The :class:`NullForm`, and the replicate degrees of freedom (``None`` off a replicate
        design).
    """
    n, columns = lay.n, lay.matrix.shape[1]
    centre = np.full(lay.rows, np.nan)
    se = np.full(lay.rows, np.nan)
    rate = None if design.two_phase is None else np.asarray(design.two_phase.sampling, float)
    spreads: dict[int, _Spread] = {}
    with np.errstate(divide="ignore", invalid="ignore"):
        for index, contrast in enumerate(lay.contrasts):
            if not all(np.any((treatment == arm) & (lay.base > 0)) for arm in contrast.spread):
                continue  # as in null_form: the contrast's moments are undefined
            moments = _moments(lay, treatment, contrast, spreads)
            start = index * columns
            centre[start : start + columns] = _centre(lay, contrast, moments)
            for block in _blocks(columns, n):
                residual, population = _residual_block(
                    lay, moments, contrast, block, treatment, rate
                )
                variance, shift = _design_variance(residual, population, design)
                part = slice(start + block.start, start + block.stop)
                centre[part] += shift
                se[part] = np.where(variance > 0, np.sqrt(np.maximum(variance, 0.0)), np.nan)
    nu = None
    if design.replicates is not None:
        from ..data.replicates import replicate_df

        nu = replicate_df(design.replicates)
    return NullForm(centre=centre, se=se, not_psd=np.zeros(lay.rows, dtype=bool)), nu


def normal_p(observed: FloatArray, centre: FloatArray, se: FloatArray) -> FloatArray:
    """``2 Phi(-|SMD - centre| / se)``.

    Parameters
    ----------
    observed : FloatArray
        The observed SMDs.
    centre : FloatArray
        The plug-in centres.
    se : FloatArray
        The null-form standard errors.

    Returns
    -------
    FloatArray
        The p-values.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        return two_sided_pvalues((observed - centre) / se)


def critical_value(family: int) -> float:
    """``z_{1 - 0.05 / (2 m)}``.

    Parameters
    ----------
    family : int
        ``m``.

    Returns
    -------
    float
        The critical value.
    """
    return float(reference_quantiles(BALANCE_ALPHA / family))


def level_text(family: int) -> str:
    """The band's level, ``1 - 0.05 / m``, as ``"99.2%"``.

    Parameters
    ----------
    family : int
        ``m``.

    Returns
    -------
    str
        The level.
    """
    return f"{100.0 * (1.0 - BALANCE_ALPHA / family):.1f}%"


# ------------------------------------------------------------------ the bands of a call


@dataclass(frozen=True)
class Bands:
    """The band columns of every row of one call, and how they were made.

    Parameters
    ----------
    se : FloatArray
        ``smd_weighted_se``.
    low : FloatArray
        ``smd_null_low``.
    high : FloatArray
        ``smd_null_high``.
    p : FloatArray
        ``smd_weighted_p``.
    family : int
        ``m``.
    reference : str or None
        ``"randomization"``, ``"normal_clustered"``, ``"normal_large"``, a design's
        ``"replicate_t"``, ``"normal_case_control"`` or ``"normal_two_phase"``, or ``None``
        with ``draws=0``.
    draws : int or None
        ``B`` under redraws.
    seed : int or None
        The resolved seed under redraws.
    left_out : tuple of int
        Rows with a finite SMD left out of the family for a missing spread or null scale, or
        a non-PSD clustered variance.
    not_finite : tuple of int
        Rows whose observed SMD is not finite.
    not_psd : tuple of int
        Rows whose clustered variance is not positive.
    forced_seconds : float or None
        Under ``"normal_large"``, the seconds the default redraws would take.
    df : int or None
        Under ``"replicate_t"``, the replicate design's degrees of freedom.
    """

    se: FloatArray
    low: FloatArray
    high: FloatArray
    p: FloatArray
    family: int
    reference: Reference | None
    draws: int | None = None
    seed: int | None = None
    left_out: tuple[int, ...] = ()
    not_finite: tuple[int, ...] = ()
    not_psd: tuple[int, ...] = ()
    forced_seconds: float | None = None
    df: int | None = None


def check_draws(draws: object) -> int | None:
    """``draws`` as an int, or ``None``; a bool, a non-integer or a negative count raises.

    Parameters
    ----------
    draws : object
        The argument.

    Returns
    -------
    int or None
        The count.
    """
    if draws is None:
        return None
    if isinstance(draws, bool) or not isinstance(draws, (int, np.integer)):
        raise ValueError(f"draws must be a whole number of at least 0; got {draws!r}")
    if int(draws) < 0:
        raise ValueError(f"draws must be at least 0; got {draws!r}")
    return int(draws)


def compute_bands(
    lay: BalanceLayout,
    treatment: IntArray,
    observed: FloatArray,
    *,
    cluster: FloatArray | None,
    draws: int | None,
    seed_of: Callable[[], int],
    design: BandDesign | None = None,
) -> Bands:
    """The band columns of a covered call.

    Parameters
    ----------
    lay : BalanceLayout
        The layout; its score is on the simplex.
    treatment : IntArray
        ``(n,)`` observed arm indices.
    observed : FloatArray
        ``(rows,)`` observed SMDs, as the table prints them.
    cluster : FloatArray or None
        Cluster labels on a clustered fit (at least the minimum number of clusters).
    draws : int or None
        ``draws=``, already checked by :func:`check_draws`.
    seed_of : callable
        Called with no argument to resolve the seed, only when redraws run.
    design : BandDesign or None, default=None
        A survey design whose variance replaces the null form (:func:`design_form`); the
        cluster is then ignored, because the design states the whole variance.

    Returns
    -------
    Bands
        The columns.

    Raises
    ------
    ValueError
        When ``draws`` is positive and below ``40 m``, or positive on a clustered fit or
        a design.
    """
    rows = lay.rows
    nan = np.full(rows, np.nan)
    nu: int | None = None
    if design is not None:
        if draws is not None and draws > 0:
            raise ValueError(
                "draws= sets the treatment redraws, and a survey design's bands use the "
                "design variance instead, because no exact redraw exists under a sampling "
                "design; leave draws= out, or pass draws=0 for the differences alone."
            )
        form, nu = design_form(lay, treatment, design)
    else:
        form = null_form(lay, treatment, cluster)
    spread_ok = np.isfinite(observed)
    not_finite = tuple(int(i) for i in np.flatnonzero(~np.isfinite(observed)))
    scale_ok = np.isfinite(form.se) & (form.se > 0)
    member = spread_ok & scale_ok
    left_out = tuple(int(i) for i in np.flatnonzero(spread_ok & ~scale_ok))
    not_psd = tuple(int(i) for i in np.flatnonzero(form.not_psd & spread_ok))
    family = int(member.sum())
    se = np.where(scale_ok, form.se, np.nan)
    empty = Bands(
        se=se,
        low=nan.copy(),
        high=nan.copy(),
        p=nan.copy(),
        family=family,
        reference=None,
        left_out=left_out,
        not_finite=not_finite,
        not_psd=not_psd,
    )
    if draws is not None and draws > 0 and cluster is not None:
        raise ValueError(
            "draws= sets the treatment redraws, and a clustered fit uses the normal reference "
            "with the within-cluster cross-products instead, because independent redraws "
            "would understate the variance; leave draws= out, or pass draws=0 for the "
            "differences alone."
        )
    if draws == 0 or family == 0:
        return empty
    if design is not None:
        return _normal(empty, observed, form, member, design.reference, nu)
    if draws is not None and draws < _INVERSE_HALF_ALPHA * family:
        raise ValueError(
            f"draws must be 0 or at least {_INVERSE_HALF_ALPHA * family} (40 times the "
            f"{family} rows in the family); fewer draws cannot reach a finding at the family "
            f"level; got {draws}."
        )
    if cluster is not None:
        return _normal(empty, observed, form, member, "normal_clustered")
    chosen = draws if draws is not None else default_draws(lay, family)
    if chosen is None:
        return replace(
            _normal(empty, observed, form, member, "normal_large"),
            forced_seconds=forced_seconds(lay, family),
        )
    seed = int(seed_of())
    drawn = _smd_null_draws(lay, chosen, balance_stream(seed))
    high, low = tail_counts(observed, drawn)
    rank = band_rank(chosen, family)
    band_low, band_high = band(drawn, rank)
    p = np.array(
        [randomization_p(int(h), int(lo), chosen) for h, lo in zip(high, low, strict=True)]
    )
    return replace(
        empty,
        low=np.where(member, band_low, np.nan),
        high=np.where(member, band_high, np.nan),
        p=np.where(member, p, np.nan),
        reference="randomization",
        draws=chosen,
        seed=seed,
    )


def _normal(
    empty: Bands,
    observed: FloatArray,
    form: NullForm,
    member: BoolArray,
    reference: Reference,
    nu: int | None = None,
) -> Bands:
    """The normal bands, or ``t(nu)`` bands at a replicate design's degrees of freedom."""
    if nu is None:
        z = critical_value(empty.family)
        p = normal_p(observed, form.centre, form.se)
    else:
        z = float(reference_quantiles(BALANCE_ALPHA / empty.family, nu))
        with np.errstate(divide="ignore", invalid="ignore"):
            p = two_sided_pvalues((observed - form.centre) / form.se, nu)
    low = np.where(member, form.centre - z * form.se, np.nan)
    high = np.where(member, form.centre + z * form.se, np.nan)
    return replace(
        empty,
        low=low,
        high=high,
        p=np.where(member, p, np.nan),
        reference=reference,
        df=nu,
    )


def resolution(draws: int | None) -> float | None:
    """The p-value's resolution ``1 / (B + 1)``, or ``None`` without draws.

    Parameters
    ----------
    draws : int or None
        ``B``.

    Returns
    -------
    float or None
        The resolution.
    """
    return None if draws is None else 1.0 / (draws + 1)
