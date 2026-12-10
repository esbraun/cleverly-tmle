"""The null bands of the per-stratum rows of a balance-over-time table.

Roadmap X132, Part B (plan section 2.7). A ``confounding`` row at node ``t`` compares two groups
of ``A_t`` within a stratum of the earlier treatments, weighted by one over the bounded
cumulative probability. Under the null that ``A_t`` given the history follows the fitted law,
and given the history (which fixes the stratum, the earlier factors and the covariates), the
rows' labels are independent draws from that law. So Part A's construction applies within each
stratum: redraw every row's label at the node from its fitted law, recompute the own factor
inside the bounded product, the groups, the Hajek means and the spread, and read the band and
the p-value from the draws. ``censoring`` rows redraw the retention from the censoring factor,
and eliminated-cause rows the competing factor. ``feedback`` rows have no null law and keep
empty bands.

Each stratum is a :class:`~cleverly.sensitivity._balance_bands.BalanceLayout` whose score is
the node's law and whose clipped score is the bounded denominator at each group, so Part A's
statistic, normal form and band rules are reused unchanged. The family is the set of
score-eligible per-stratum rows of the call: a row whose expected count in either group under
the law is below ``e_min``, or whose covariate is constant in the stratum, is left out before
any draw.
"""

from __future__ import annotations

import math
import zlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final, Literal

import numpy as np

from .._typing import FloatArray, IntArray
from ._balance_bands import (
    _FEWEST_DRAWS_PER_ROW,
    _INVERSE_HALF_ALPHA,
    _MIN_DEFAULT_DRAWS,
    BALANCE_ALPHA,
    BALANCE_TAG,
    BalanceLayout,
    Contrast,
    NullForm,
    Reference,
    _drawn_treatments,
    band,
    band_rank,
    batch_size,
    critical_value,
    gemm_width,
    is_finding,
    layout,
    normal_p,
    null_form,
    randomization_p,
    smd,
    tail_counts,
)

if TYPE_CHECKING:
    from .balance_time import ExposureColumns, TimeBalanceRow, _Exposure

__all__ = ["TimeBands", "TimeReference", "exposure_stream", "minimum_expected", "time_bands"]

#: The references of a balance-over-time table: Part A's three, and ``"randomization_ipcw"``
#: for a continuous-time survival fit, whose confounding rows are redrawn and whose joint and
#: censoring rows read the normal reference in inverse-probability-of-censoring form.
TimeReference = Literal["randomization", "normal_clustered", "normal_large", "randomization_ipcw"]

#: The default draws per row of the family, as Part A: about 20 draws in each tail at the
#: threshold.
_DRAWS_PER_ROW: Final = 800

#: The work count above which the default draws are reduced, in multiply-adds. The longitudinal
#: bands keep this count; the point bands price a draw by :func:`._balance_bands.draw_price`.
#: A count, not a time, so a recorded seed replays the same table on any machine.
_WORK_CAP: Final = 6 * 10**10

#: Multiply-adds per draw, per row of a layer and per unit: six weighted sums.
_WORK_PER_DRAW: Final = 6

#: Multiply-adds per second on one thread, for the time a forced call is said to take.
_WORK_RATE: Final = 2 * 10**9

#: Why a feedback row has no band.
FEEDBACK_NO_BAND: Final = (
    "feedback rows carry no band: a later covariate may depend on the earlier treatment, so "
    "its weighted difference is not zero under a correct mechanism and no null law follows "
    "from the mechanism alone"
)

#: Why a row is left out for its stratum's size.
SMALL_STRATUM: Final = "too few rows in this stratum for a band"

#: Why a row is left out for its covariate.
CONSTANT_IN_STRATUM: Final = "the covariate is constant in this stratum, so it has no spread"

#: Why the normal reference gives no finding over time (X132 Part B declared study): the
#: per-stratum weights are cumulative products, and in strata of a few hundred to a few thousand
#: rows the linearized SE misses the redraw spread of the SMD by up to half, in both directions,
#: so the reference's tail at the family level is not the nominal one (cell B-LBC: 122 of 400
#: null data sets of 2,000 units in 200 clusters gave a finding at the family level of 0.05).
NORMAL_UNCALIBRATED: Final = (
    "the normal reference is not calibrated for these rows: their weights are cumulative "
    "products, and its linearized SE can miss the spread of the weighted SMD by half, so each "
    "row prints its SMD and null-form SE with no band, p-value or finding"
)

#: ``"descriptive"``: the normal reference prints each row's null-form SE with no band, p-value
#: or finding (:data:`NORMAL_UNCALIBRATED`). ``"gated"`` gives the normal bands and findings;
#: only the X132 study reads it, to record the rate the descriptive form rests on.
_NORMAL_FORM: Literal["descriptive", "gated"] = "descriptive"


def exposure_stream(seed: int, diagnostic: str, exposure: str) -> np.random.Generator:
    """The draw stream of one exposure.

    ``SeedSequence([seed, BALANCE_TAG, crc32("<diagnostic>:<exposure>")])``, so a row's band
    does not depend on which other exposures the call has, and the point table's stream
    ``SeedSequence([seed, BALANCE_TAG])`` does not move.

    Parameters
    ----------
    seed : int
        The resolved root seed.
    diagnostic : str
        The diagnostic.
    exposure : str
        The exposure's name.

    Returns
    -------
    numpy.random.Generator
        The stream.
    """
    tag = zlib.crc32(f"{diagnostic}:{exposure}".encode())
    return np.random.default_rng(np.random.SeedSequence([int(seed), BALANCE_TAG, tag]))


def minimum_expected(family: int) -> float:
    """``e_min``: the smallest expected count whose Poisson chance of fewer than two is small.

    The smallest ``e`` with ``exp(-e) (1 + e) < 0.05 / (4 m)``, so that every row in a family of
    ``m`` can reach a finding (plan B sec. 2.7). About 12 at ``m = 200``.

    Parameters
    ----------
    family : int
        ``m``, at least one.

    Returns
    -------
    float
        ``e_min``.
    """
    target = BALANCE_ALPHA / (4.0 * max(int(family), 1))

    def chance(e: float) -> float:
        return math.exp(-e) * (1.0 + e)

    low, high = 0.0, 1.0
    while chance(high) >= target:
        high *= 2.0
    for _ in range(100):
        middle = 0.5 * (low + high)
        if chance(middle) < target:
            high = middle
        else:
            low = middle
    return high


@dataclass
class _Layer:
    """One stratum's covariates that share a finite mask, without their matrix.

    The matrix is the large part of a layout, so a layer keeps the rows and columns it reads
    and :meth:`layout` gathers them at the point of use.
    """

    local: np.ndarray  # bool over the stratum's rows
    treatment: IntArray  # observed group codes on the layout's rows
    cluster: IntArray | None
    keys: list[int | None]  # table index of each layout row, or None
    eligible: np.ndarray  # bool per layout row: in the family
    chosen: IntArray  # the layout's rows, as rows of the data
    positions: list[int]  # the layout's columns, as positions in the exposure's covariates
    score: FloatArray  # (rows, K) the stratum law on the layout's rows
    clipped: FloatArray  # (rows, K) the bounded weight denominators on those rows
    base: FloatArray  # (rows,) data weights on those rows
    contrasts: tuple[Contrast, ...]
    covariates: Sequence[tuple[str, int, FloatArray]]  # the exposure's covariate columns

    @property
    def n(self) -> int:
        return int(self.chosen.shape[0])

    @property
    def columns(self) -> int:
        return len(self.positions)

    @property
    def rows(self) -> int:
        return len(self.contrasts) * self.columns

    @property
    def arms(self) -> int:
        return int(self.score.shape[1])

    def layout(self, matrix: FloatArray | None = None) -> BalanceLayout:
        """The layer's :class:`BalanceLayout`, gathered from ``matrix`` or from its columns.

        ``matrix`` is the exposure's ``(n, C)`` matrix
        (:func:`~cleverly.sensitivity.balance_time.exposure_matrix`). Either way the layout's
        matrix is the C-ordered array of the layer's columns on its rows, centred in place: the
        same numbers a column stack gives.
        """
        if matrix is None:
            columns = [np.asarray(self.covariates[p][2], dtype=float) for p in self.positions]
            gathered = np.column_stack([column[self.chosen] for column in columns])
        else:
            gathered = np.take(matrix, self.chosen, axis=0)
            if len(self.positions) != matrix.shape[1]:
                gathered = np.ascontiguousarray(gathered[:, self.positions])
        return layout(
            score=self.score,
            clipped=self.clipped,
            base=self.base,
            matrix=gathered,
            contrasts=self.contrasts,
            owned=True,
        )


@dataclass
class _Stratum:
    """One stratum of one exposure: its law over all of its rows, and its layers."""

    law: FloatArray
    layers: list[_Layer]


@dataclass
class _Source:
    """One banded exposure."""

    diagnostic: str
    exposure: str
    strata: list[_Stratum]
    origin: _Exposure  # the comparison, for its covariate matrix


@dataclass(frozen=True)
class TimeBands:
    """The band columns of the rows of one call.

    Parameters
    ----------
    se : dict of int to float
        ``smd_weighted_se`` per table index.
    low : dict of int to float
        ``smd_null_low`` per table index.
    high : dict of int to float
        ``smd_null_high`` per table index.
    p : dict of int to float
        ``smd_weighted_p`` per table index.
    finding : dict of int to bool
        Whether each banded row is a finding.
    family : int
        ``m``: the score-eligible per-stratum rows of the call.
    reference : str or None
        ``"randomization"``, ``"normal_clustered"``, ``"normal_large"``,
        ``"randomization_ipcw"``, or ``None``.
    draws : int or None
        ``B`` under redraws.
    seed : int or None
        The resolved seed under redraws.
    e_min : float or None
        The smallest expected group count a row's stratum needs to join the family.
    notes : tuple of str
        Sentences for the table's ``band_note``.
    """

    se: dict[int, float] = field(default_factory=dict)
    low: dict[int, float] = field(default_factory=dict)
    high: dict[int, float] = field(default_factory=dict)
    p: dict[int, float] = field(default_factory=dict)
    finding: dict[int, bool] = field(default_factory=dict)
    family: int = 0
    reference: TimeReference | None = None
    draws: int | None = None
    seed: int | None = None
    e_min: float | None = None
    notes: tuple[str, ...] = ()


def _row_key(
    diagnostic: str, exposure: str, history: str, contrast: str, covariate: str, node: int
) -> tuple[str, str, str, str, str, int]:
    return (diagnostic, exposure, history, contrast, covariate, node)


def _sources(
    exposures: Sequence[_Exposure],
    rows: Sequence[TimeBalanceRow],
    base: FloatArray,
    cluster: IntArray | None,
    omitted: dict[int, str],
) -> tuple[list[_Source], list[tuple[_Layer, int]], int]:
    """The banded exposures, every layer with its candidate count, and the candidate total."""
    index = {
        _row_key(
            row.diagnostic,
            row.exposure,
            row.history,
            row.contrast,
            row.covariate,
            row.covariate_node,
        ): position
        for position, row in enumerate(rows)
    }
    from .balance_time import _GATHER_ELEMENTS, ExposureColumns, _stable_order

    sources: list[_Source] = []
    every: list[tuple[_Layer, int]] = []
    candidates = 0
    for number, exposure in enumerate(exposures):
        if exposure.law is None or exposure.denominators is None or number in omitted:
            continue
        read = np.flatnonzero(exposure.rows & (exposure.group >= 0))
        read = read[_stable_order(exposure.strata[read])]
        others = sorted(code for code in exposure.labels if code != exposure.reference)
        contrasts = tuple(
            Contrast(code, (exposure.reference,), None, (code, exposure.reference))
            for code in others
        )
        strata: list[_Stratum] = []
        columns = ExposureColumns(exposure)
        complete = columns.complete if read.size else None
        cuts = np.flatnonzero(np.diff(exposure.strata[read])) + 1
        for inside in np.split(read, cuts) if read.size else []:
            assert complete is not None
            stratum = int(exposure.strata[inside[0]])
            law = np.asarray(exposure.law[inside], dtype=float)
            history = exposure.history_labels.get(stratum, "")
            groups: dict[bytes, list[int]] = {}
            every_row = np.ones(inside.size, dtype=bool).tobytes()
            for position in range(len(exposure.covariates)):
                if complete[position]:
                    if inside.size < 2:
                        continue
                    key = every_row
                else:
                    finite = np.isfinite(columns.columns[position][inside])
                    if finite.sum() < 2:
                        continue
                    key = finite.tobytes()
                groups.setdefault(key, []).append(position)
            layers: list[_Layer] = []
            for mask_bytes, positions in groups.items():
                local = np.frombuffer(mask_bytes, dtype=bool).copy()
                chosen = inside[local]
                constant = _constant_columns(columns, chosen, positions, _GATHER_ELEMENTS)
                keys: list[int | None] = []
                eligible: list[bool] = []
                for contrast in contrasts:
                    for column, p in enumerate(positions):
                        name, node, _ = exposure.covariates[p]
                        keys.append(
                            index.get(
                                _row_key(
                                    exposure.diagnostic,
                                    exposure.exposure,
                                    history,
                                    exposure.contrast_words[contrast.group],
                                    name,
                                    node,
                                )
                            )
                        )
                        # The expected counts are held against e_min once the candidate
                        # count is known; a constant covariate never joins.
                        eligible.append(not bool(constant[column]))
                layer = _Layer(
                    local=local,
                    treatment=np.asarray(exposure.group[chosen], dtype=np.int64),
                    cluster=None if cluster is None else cluster[chosen],
                    keys=keys,
                    eligible=np.asarray(eligible, dtype=bool),
                    chosen=chosen,
                    positions=positions,
                    score=law[local],
                    clipped=np.asarray(exposure.denominators[chosen], dtype=float),
                    base=np.asarray(base[chosen], dtype=float),
                    contrasts=contrasts,
                    covariates=exposure.covariates,
                )
                layers.append(layer)
                count = int(layer.eligible.sum())
                every.append((layer, count))
                candidates += count
            strata.append(_Stratum(law=law, layers=layers))
        sources.append(_Source(exposure.diagnostic, exposure.exposure, strata, exposure))
    return sources, every, candidates


def _constant_columns(
    columns: ExposureColumns, rows: IntArray, positions: list[int], elements: int
) -> np.ndarray:
    """Per position, whether the column takes one value on ``rows``: ``np.ptp(...) == 0``.

    A column that differs on a few spread-out rows of ``rows`` is not constant, and only the
    others are read in full, a block of at most ``elements`` values at a time; max and min are
    exact, so the flags are ``np.ptp``'s.
    """
    probe = rows[np.linspace(0, rows.size - 1, min(rows.size, 64)).astype(np.int64)]
    sample = columns.fortran(probe, positions)
    constant = ~(sample != sample[0]).any(axis=0)
    left = [position for position, flag in zip(positions, constant, strict=True) if flag]
    if left:
        full = np.empty(len(left), dtype=bool)
        step = max(1, elements // max(rows.size, 1))
        for start in range(0, len(left), step):
            block = columns.fortran(rows, left[start : start + step])
            full[start : start + step] = np.ptp(block, axis=0) == 0.0
            del block
        constant[constant] = full
    return constant


def _expected_counts(layer: _Layer, stratum_law: FloatArray) -> FloatArray:
    """Per layout row, the smaller expected group count of its contrast in the stratum."""
    columns = layer.columns
    out = np.empty(layer.rows)
    for position, contrast in enumerate(layer.contrasts):
        expected = min(
            float(stratum_law[:, contrast.group].sum()),
            float(stratum_law[:, contrast.rest[0]].sum()),
        )
        out[position * columns : (position + 1) * columns] = expected
    return out


def time_bands(
    exposures: Sequence[_Exposure],
    rows: Sequence[TimeBalanceRow],
    *,
    base: FloatArray,
    cluster: IntArray | None,
    draws: int | None,
    seed_of: Callable[[], int],
    omitted: dict[int, str],
    extra: tuple[int, Callable[[float], int]] | None = None,
) -> TimeBands:
    """The band columns of every per-stratum row with a null law.

    Parameters
    ----------
    exposures : sequence of _Exposure
        The call's comparisons, as :func:`~cleverly.sensitivity.balance_time.longitudinal_exposures`
        returns them.
    rows : sequence of TimeBalanceRow
        The table's rows.
    base : FloatArray
        ``(n,)`` data weights.
    cluster : IntArray or None
        ``(n,)`` cluster codes on a clustered fit.
    draws : int or None
        ``draws=``, already checked.
    seed_of : callable
        Resolves the seed, called only when redraws run.
    omitted : dict of int to str
        Exposures (by position) that carry no band, with the reason.
    extra : tuple or None
        Rows banded outside this function that join the family: their candidate count, and a
        function from ``e_min`` to how many of them are eligible (the continuous-time joint
        and censoring rows, X132 plan C sec. 2.3).

    Returns
    -------
    TimeBands
        The columns, keyed by table index.

    Raises
    ------
    ValueError
        When ``draws`` is positive and below ``40 m``, or positive on a clustered fit.
    """
    sources, every, candidates = _sources(exposures, rows, base, cluster, omitted)
    notes: list[str] = []
    more, eligible_more = extra if extra is not None else (0, lambda _: 0)
    total = candidates + more
    e_min = minimum_expected(total) if total else None
    small = 0
    layer_law: dict[int, FloatArray] = {}
    for source in sources:
        for stratum in source.strata:
            for layer in stratum.layers:
                # The layer's own rows: a covariate finite on fewer rows has fewer draws.
                layer_law[id(layer)] = stratum.law[layer.local]
    for layer, _ in every:
        assert e_min is not None
        expected = _expected_counts(layer, layer_law[id(layer)])
        large = expected >= e_min
        small += int((layer.eligible & ~large).sum())
        layer.eligible = layer.eligible & large
    family = int(sum(int(layer.eligible.sum()) for layer, _ in every))
    if e_min is not None:
        family += int(eligible_more(e_min))
    if small:
        notes.append(f"{small} rows: {SMALL_STRATUM}, so left out of the family.")
    if draws is not None and draws > 0 and cluster is not None:
        raise ValueError(
            "draws= sets the treatment redraws, and a clustered fit uses the normal reference "
            "with the within-cluster cross-products instead, because independent redraws "
            "would understate the variance; leave draws= out, or pass draws=0 for the "
            "differences alone."
        )
    if family == 0 or draws == 0:
        return TimeBands(family=family, e_min=e_min, notes=tuple(notes))
    if draws is not None and draws < _INVERSE_HALF_ALPHA * family:
        raise ValueError(
            f"draws must be 0 or at least {_INVERSE_HALF_ALPHA * family} (40 times the "
            f"{family} rows in the family); fewer draws cannot reach a finding at the family "
            f"level; got {draws}."
        )
    observed = {
        id(layer): np.array(
            [np.nan if key is None else float(rows[key].smd_weighted) for key in layer.keys]
        )
        for layer, _ in every
    }
    if cluster is not None:
        notes.append(
            "This is a clustered fit, and independent redraws would understate the variance; "
            f"{NORMAL_UNCALIBRATED}."
        )
        out = _normal(sources, observed, family, "normal_clustered")
        return _finish(out, family, e_min, notes, "normal_clustered")
    per_draw = sum(_WORK_PER_DRAW * layer.n * max(layer.rows, 1) for layer, _ in every)
    chosen = draws
    if chosen is None:
        wanted = max(_MIN_DEFAULT_DRAWS, _DRAWS_PER_ROW * family)
        if wanted * per_draw <= _WORK_CAP:
            chosen = wanted
        else:
            allowed = _WORK_CAP // max(per_draw, 1)
            if allowed >= _FEWEST_DRAWS_PER_ROW * family:
                chosen = int(allowed)
    if chosen is None:
        seconds = max(_MIN_DEFAULT_DRAWS, _DRAWS_PER_ROW * family) * per_draw / _WORK_RATE
        notes.append(
            f"This call is above the work cap for redraws, and {NORMAL_UNCALIBRATED}; pass "
            f"draws= to force redraws (about {_seconds_text(seconds)})."
        )
        out = _normal(sources, observed, family, "normal_large")
        return _finish(out, family, e_min, notes, "normal_large")
    seed = int(seed_of())
    out = _redraws(sources, observed, family, chosen, seed)
    bands = _finish(out, family, e_min, notes, "randomization")
    return TimeBands(
        se=bands.se,
        low=bands.low,
        high=bands.high,
        p=bands.p,
        finding=bands.finding,
        family=family,
        reference="randomization",
        draws=chosen,
        seed=seed,
        e_min=e_min,
        notes=bands.notes,
    )


_Columns = dict[str, dict[int, float]]


def _empty_columns() -> _Columns:
    return {"se": {}, "low": {}, "high": {}, "p": {}, "finding": {}}


def _source_matrix(source: _Source) -> FloatArray:
    from .balance_time import exposure_matrix

    return exposure_matrix(source.origin)


def _normal(
    sources: list[_Source],
    observed: dict[int, FloatArray],
    family: int,
    reference: Reference,
) -> _Columns:
    out = _empty_columns()
    z = critical_value(family)
    for source in sources:
        banded = [
            layer for stratum in source.strata for layer in stratum.layers if layer.eligible.any()
        ]
        if not banded:
            continue
        # One exposure's matrix is alive while its layouts are gathered; the largest layout is
        # gathered last and the matrix freed before its null form, so the two largest arrays
        # of the call are never held together with that layout's moment temporaries.
        sizes = [layer.n * layer.columns for layer in banded]
        largest = sizes.index(max(sizes))
        matrix: FloatArray | None = _source_matrix(source)
        order = [position for position in range(len(banded)) if position != largest] + [largest]
        for position in order:
            layer = banded[position]
            lay = layer.layout(matrix)
            if position == largest:
                del matrix
                matrix = None
            cluster = None if layer.cluster is None else np.asarray(layer.cluster, dtype=float)
            form = null_form(lay, layer.treatment, cluster)
            del lay
            _normal_columns(out, layer, form, observed[id(layer)], z, family)
    del reference
    return out


def _normal_columns(
    out: _Columns,
    layer: _Layer,
    form: NullForm,
    values: FloatArray,
    z: float,
    family: int,
) -> None:
    p = normal_p(values, form.centre, form.se)
    for position, key in enumerate(layer.keys):
        if key is None:
            continue
        se = float(form.se[position])
        out["se"][key] = se
        if not layer.eligible[position] or not (math.isfinite(se) and se > 0):
            continue
        centre = float(form.centre[position])
        out["low"][key] = centre - z * se
        out["high"][key] = centre + z * se
        value = float(p[position])
        out["p"][key] = value
        out["finding"][key] = bool(
            math.isfinite(float(values[position])) and value < BALANCE_ALPHA / family
        )


def stratum_null_draws(
    stratum: _Stratum,
    draws: int,
    rng: np.random.Generator,
    layouts: Sequence[BalanceLayout] | None = None,
) -> list[FloatArray]:
    """The weighted SMDs of every layer of one stratum under ``draws`` redraws of the labels.

    One label vector per draw is drawn over the stratum's rows from the law, so every layer of
    the stratum reads the same draws.

    Parameters
    ----------
    stratum : _Stratum
        The stratum.
    draws : int
        ``B``.
    rng : numpy.random.Generator
        The exposure's stream.
    layouts : sequence of BalanceLayout or None
        The layers' layouts, in order, when the caller has gathered them; built from the
        layers' columns otherwise.

    Returns
    -------
    list of FloatArray
        ``(B, rows)`` per layer.
    """
    if layouts is None:
        layouts = [layer.layout() for layer in stratum.layers]
    cumulative = np.cumsum(stratum.law, axis=1)
    outputs = [np.empty((draws, layer.rows)) for layer in stratum.layers]
    # One batch serves every layer, and the layers run one at a time, so the batch is sized by
    # the largest layer's chunk, with each layer's copy of its labels held beside the stratum's.
    size = batch_size(
        stratum.law.shape[0],
        stratum.law.shape[1],
        [
            (layer.n, gemm_width(layer.arms, layer.columns, layer.contrasts))
            for layer in stratum.layers
        ],
        extra=max(layer.n for layer in stratum.layers),
    )
    for start in range(0, draws, size):
        stop = min(draws, start + size)
        labels = _drawn_treatments(cumulative, stop - start, rng)
        for out, layer, lay in zip(outputs, stratum.layers, layouts, strict=True):
            out[start:stop] = smd(lay, labels[:, layer.local])
        del labels
    return outputs


def _redraws(
    sources: list[_Source],
    observed: dict[int, FloatArray],
    family: int,
    draws: int,
    seed: int,
) -> _Columns:
    out = _empty_columns()
    rank = band_rank(draws, family)
    for source in sources:
        rng = exposure_stream(seed, source.diagnostic, source.exposure)
        banded = [
            stratum
            for stratum in source.strata
            if any(layer.eligible.any() for layer in stratum.layers)
        ]
        if not banded:
            continue
        matrix: FloatArray | None = _source_matrix(source)
        for number, stratum in enumerate(banded):
            # The stratum's layouts are gathered once, before its batches, and dropped after;
            # the matrix goes once the last stratum's layouts are gathered.
            layouts = [layer.layout(matrix) for layer in stratum.layers]
            if number == len(banded) - 1:
                del matrix
                matrix = None
            drawn_all = stratum_null_draws(stratum, draws, rng, layouts)
            del layouts
            for layer, drawn in zip(stratum.layers, drawn_all, strict=True):
                values = observed[id(layer)]
                high, low = tail_counts(values, drawn)
                band_low, band_high = band(drawn, rank)
                for position, key in enumerate(layer.keys):
                    if key is None or not layer.eligible[position]:
                        continue
                    h, lo = int(high[position]), int(low[position])
                    out["low"][key] = float(band_low[position])
                    out["high"][key] = float(band_high[position])
                    out["p"][key] = randomization_p(h, lo, draws)
                    out["finding"][key] = bool(
                        math.isfinite(float(values[position])) and is_finding(h, lo, draws, family)
                    )
    return out


def _finish(
    columns: _Columns,
    family: int,
    e_min: float | None,
    notes: list[str],
    reference: Reference,
) -> TimeBands:
    if reference != "randomization" and _NORMAL_FORM == "descriptive":
        # The normal reference over time prints the null-form SE alone (NORMAL_UNCALIBRATED).
        return TimeBands(
            se={k: float(v) for k, v in columns["se"].items()},
            family=0,
            reference=None,
            e_min=e_min,
            notes=tuple(notes),
        )
    return TimeBands(
        se={k: float(v) for k, v in columns["se"].items()},
        low={k: float(v) for k, v in columns["low"].items()},
        high={k: float(v) for k, v in columns["high"].items()},
        p={k: float(v) for k, v in columns["p"].items()},
        finding={k: bool(v) for k, v in columns["finding"].items()},
        family=family,
        reference=reference,
        e_min=e_min,
        notes=tuple(notes),
    )


def _seconds_text(seconds: float) -> str:
    if seconds < 120:
        return f"{max(1, round(seconds))} s"
    return f"{round(seconds / 60)} min"
