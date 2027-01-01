r"""The conditional density of a continuous treatment, by pooled hazard.

An arm-coded treatment has a mechanism that is a *distribution over arms*: an ``(n, K)``
matrix, estimated by a classifier.  A continuous one has a conditional *density*
:math:`g(a \mid W)` on a continuum, and nothing in the learner layer predicts one.

Rather than widening the learner contract, this module factorises the density into the
conditional probabilities the layer already estimates.  Cut the treatment's range into
``B`` bins with edges :math:`e_0 < \dots < e_B`, write :math:`b(a)` for the bin holding
:math:`a`, and define the **discrete hazard**

.. math::

    \lambda_b(W) = P\bigl(b(A) = b \mid b(A) \ge b,\ W\bigr).

Then

.. math::

    P\bigl(b(A) = b \mid W\bigr)
      = \lambda_b(W) \prod_{j < b} \bigl(1 - \lambda_j(W)\bigr).

Every :math:`\lambda_b` is a conditional probability of a binary event, so **one** binary
classifier fit on a long ``(unit, bin)`` expansion estimates all of them at once.  That is
why :data:`~cleverly._typing.Learner` needs no ``predict_density``: any scikit-learn
classifier, any preset library, and :class:`~cleverly.learners.SuperLearner` itself serve
here unchanged.  The Super Learner's negative log-likelihood on the long data is the
discretised conditional log-likelihood of the bin masses, so its model selection selects
bin masses; the reading below derives the density from them.

The construction follows Diaz & van der Laan (2011).

**The grid.**  :func:`bin_edges` starts from ``K`` equal-mass bins, the *core*, and refines
the outer ones.  A core bin wider than the mean width ``h`` of the interior core bins is cut
into pieces no wider than ``h``.  An empty run of pieces longer than ``2 h`` and longer than
the span of the :data:`TAIL_ROWS` observations beside it becomes one empty *gap* bin, and the
other pieces are merged from the outside in until each holds at least
``min(TAIL_ROWS, m)`` of the ``m`` observations of its stretch.  Core edges are never removed,
so ``density_bins`` keeps meaning ``K``.  Equal-mass bins alone widen in the tails as ``n``
grows (Diaz & van der Laan 2011, Section 2.2, relay Denby and Mallows: equal-area bins
oversmooth the tails), and a density ratio read from them does not converge there.

**The reading.**  The density is not read as a histogram.  For each row, take its bin
probabilities :math:`p_b`, and, if the fit declares a support :math:`[l_i, u_i]`, each bin's
*effective interval*, its intersection with that support (the whole bin otherwise).  Mass on
bins wholly outside the support is dropped and the row rescaled to one.  A bin is *active*
when it holds an observation of the sample the edges were read from (:attr:`occupied`), its
effective interval has positive length, and :math:`p_b > 10^{-10}`.  A maximal run of active
bins is a *segment*.  Inside a segment of two or more bins, :math:`\log \hat g` is the
corrected log frequency polygon: linear between knots at the effective bin centres, with
values :math:`c_b = \log(p_b / w_b) - \varphi(s_b w_b)`, where
:math:`\varphi(x) = \log(\sinh(x/2) / (x/2))` turns a bin average into a point value under a
local slope :math:`s_b`, and the knots are the fixed point of the slopes they imply.  The end
half-bins continue the end secant (linear log tails, as in Kooperberg & Stone 1991,
Section 2).  Each segment is rescaled to its total mass, so the total mass, the fitted
hazards and the pooled likelihood are unchanged.  An inactive bin and a one-bin segment read
:math:`p_b / w_b` on the effective interval.  The density is zero outside the edges and
outside a declared support.  The reading is exact for a density that is exponential on a
segment, and its local error is second order in the bin width where :math:`\log g` has a
bounded second derivative.  How fast a ratio read this way converges is the package's own
argument and is measured, not taken from a published theorem; the technical reference states
it with its conditions.

**Why the edges come from the whole sample.**  They discretise the *support*, and marginal
quantiles of :math:`A` involve neither :math:`W` nor :math:`Y`, so the dependence they
introduce is far weaker than the conditional fit the cross-fitting exists to protect.  The
alternative -- edges per fold -- would give each fold its own grid, and the evaluated
density could then no longer be one ``(n, B)`` matrix that
:meth:`ConditionalDensity.density_at` reads row by row.  Pass ``edges=`` to remove the
question entirely.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Protocol, cast, overload

import numpy as np
from joblib import effective_n_jobs

from .._typing import BoolArray, FloatArray, IntArray, Learner
from .._warnings import warn as _warn
from ..data.weighting import positive_rows
from ..exceptions import DataError, MethodConfigurationError
from ..utils.memory import available_memory
from ..utils.parallel import map_parallel, resolve_n_jobs
from ._fitting import fit_learner, predict_mean
from ._keeping import held_out as fold_label
from .crossfit import Folds
from .pooled_hazard import covariate_copies, fit_hazard_learner, is_table_free, table_free_bytes
from .screeners import learner_for_rows
from .super_learner import SuperLearnerDiagnostics

__all__ = [
    "ConditionalDensity",
    "DensityDiagnostics",
    "DesignRows",
    "DoseCluster",
    "MixedDensity",
    "PredictionMemory",
    "bin_edges",
    "bin_occupancy",
    "density_fit_memory",
    "fit_conditional_density",
    "isolated_dose_clusters",
    "preflight_conditional_densities",
    "warn_if_flat",
]

#: Hazards are floored away from 0 and 1 before the log.  ``pyproject.toml`` turns a
#: ``RuntimeWarning`` into an error, so an unfloored ``log(0)`` in a fold where some
#: classifier saturates is a build failure rather than a ``-inf`` that propagates.
_HAZARD_EPS = 1e-12

#: Above this share of moved rows whose observed and moved dose share one flat bin, the
#: ratio carries no information from the density for most rows and the fit says so.  Not a
#: threshold with a derivation behind it: it is the point at which most moved rows read a
#: ratio fixed by the bin alone (exactly one for a shift).
_FLAT_WARNING = 0.5

#: The fewest observations a refined outer bin holds, where its stretch has that many.  A bin
#: probability estimated from ``m`` rows has a relative standard error of about
#: ``1 / sqrt(m)``, 22% at 20 rows, and the outer bins are where a density ratio weights that
#: error most.
TAIL_ROWS = 20

#: How much longer than its local span an empty run must be to become a gap when fewer than
#: :data:`TAIL_ROWS` observations lie beyond it, counted up to the next run longer than its own
#: local span and ``2 h`` (cut or not) in the same core bin, or the sample's end.  Such a run
#: would close a stretch thinner than the floor between two empty bins, or at the end, where
#: the outermost bin carries the mass beyond the sample's extreme: at factor 1 an ordinary top
#: spacing of an exponential tail is cut off in about 9% of samples, and the extreme then sits
#: alone in its bin.  At 3 that falls to about 0.2%.  Other runs keep factor 1.
THIN_STRETCH_FACTOR = 3.0

#: A bin whose probability is at most this is inactive for its row and breaks the row's
#: segment.  Hazards are clipped to ``[1e-12, 1 - 1e-12]`` (:data:`_HAZARD_EPS`), so a bin
#: outside a row's support, or past the bin where its hazard reaches the upper clip, carries
#: at most about ``1e-12`` of the row's mass; the floor sits a factor of 100 above that.
_ACTIVE_FLOOR = 1e-10

#: The knots of a row are iterated until no knot moves by more than this, in log units.  The
#: iteration contracts slowly on steep rows, so the stopping step is far above the error
#: left: at ``1e-12`` an exponential law is read to about ``1e-13`` on ordinary slopes and
#: ``4e-12`` where ``|s w|`` reaches 21 (``tests/unit/test_density_reconstruction.py``).
_KNOT_TOLERANCE = 1e-12

#: The most passes of the knot iteration.  A row still moving at the cap keeps its capped
#: iterate; segment masses are exact either way, because each segment is rescaled after.
_KNOT_PASSES = 200

#: The reading works on blocks of rows of about this many ``(row, bin)`` entries, which
#: bounds its temporaries at a few tens of megabytes whatever ``n`` and ``B`` are.
_BLOCK_ENTRIES = 500_000


#: The smallest default bin count, the count every fit used before the default grew with n.
MIN_DEFAULT_BINS = 20


def default_density_bins(n: int) -> int:
    """The default bin count of a binned density fitted on ``n`` rows: ``max(20, ceil(2 n^(1/3)))``.

    A histogram density is consistent only if its bin count grows with ``n`` while each bin
    still holds a growing number of rows.  A fixed count is not: on the continuous laws of the
    ``longitudinal-mtp`` study, the error of a binned density ratio in the tail bins did not
    shrink from ``n = 2,000`` to ``n = 8,000`` at a fixed count, and fell as the count grew.
    Scott (1979, *Biometrika* 66(3):605-610) gives the rate: the bin width that minimises the
    integrated squared error shrinks as ``n^(-1/3)``.  The constant 2 is the Rice
    rule.  Below ``n = 1,000`` the floor of 20 bins applies.

    Parameters
    ----------
    n : int
        The number of rows the density is fitted on.

    Returns
    -------
    int
        The bin count.
    """
    return max(MIN_DEFAULT_BINS, math.ceil(2.0 * max(int(n), 1) ** (1.0 / 3.0)))


def hazard_design_bytes(n: int, n_bins: int, n_covariates: int, *, index_only: bool = False) -> int:
    """The bytes of the pooled hazard design at equal-mass bins: ``n (K + 1) / 2`` records.

    Equal-mass bins put about ``n / K`` rows in each bin, and a row in bin ``b`` contributes
    ``b + 1`` records, so the long table holds about ``n (K + 1) / 2`` records.  Each record
    holds the covariates, the bin index and ``K - 2`` drop-first indicators of the ``K - 1``
    hazards, at 8 bytes each.  A learner with ``bin_design = "index"`` omits the indicators.
    At the default count the total grows as ``n^(5/3)``.

    Parameters
    ----------
    n : int
        The rows the density is fitted on.
    n_bins : int
        The bin count ``K``.
    n_covariates : int
        The covariate columns.
    index_only : bool
        Whether the design omits the indicator block.

    Returns
    -------
    int
        The design's bytes, before any copy a learner makes.
    """
    records = n * (n_bins + 1) // 2
    columns = n_covariates + (1 if index_only else max(n_bins - 1, 1))
    return int(records * columns * 8)


def _refuse_unaffordable(
    records: int,
    columns: int,
    n: int,
    n_bins: int,
    n_covariates: int,
    index_only: bool,
    *,
    concurrent: int = 1,
    retained: int = 0,
    designs: int = 0,
    table_at: Callable[[int], int] | None = None,
    core: int | None = None,
    table_free: bool = False,
    gathers: int = 1,
    allocated: int | None = None,
) -> None:
    """Refuse a hazard design larger than the available memory, before it is allocated.

    ``concurrent`` is the number of fold fits that hold a long table at the same time, which
    is the number of parallel workers of a cross-fitted fit.  ``retained`` is the bytes that
    stay allocated beside the table, such as the evaluated densities of the earlier
    components of a vector node.  A refusal names the design's size, the memory available,
    and the largest core count (``density_bins``) whose design fits in half of it.  Where the
    platform reports no available memory, nothing is checked.

    ``table_at`` gives the bytes of the table at a core count, on the refined grid that count
    gives the same rows (:func:`bin_edges`), and ``core`` is the core count of this grid.
    Without them the advice falls back to :func:`hazard_design_bytes` at ``n_bins``.

    ``table_free`` marks a table-free hazard learner
    (:class:`~cleverly.learners.PooledHazardLogistic`), which builds no table: its fit is
    counted by :func:`_table_free_density` in place of ``records * columns``, with ``gathers``
    copies of the covariates.

    ``designs`` is the bytes the counterfactual predictions of a vector node hold beside the
    table (:class:`PredictionMemory`), which no bin count changes.  When they alone exceed
    half the memory, the refusal names the ways to shrink them.

    A point ``TMLE`` fit also counts its density's tables in its own memory check
    (:func:`density_fit_memory`, :mod:`cleverly.estimators._memory`), which reads
    ``max_memory_bytes`` and refuses before any learner.  This check stays: it covers every
    density fit, nested and refit ones included, against the memory available now.
    """
    free = available_memory()
    table = (
        _table_free_density(n, n_covariates, n_bins, gathers, allocated)
        if table_free
        else records * columns * 8
    )
    needed = table * concurrent + retained + designs
    if free is None or needed <= free:
        return

    def bytes_at(k: int) -> int:
        if table_at is not None:
            return table_at(k)
        if table_free:
            return _table_free_density(n, n_covariates, k, gathers, allocated)
        return hazard_design_bytes(n, k, n_covariates, index_only=index_only)

    def affordable(k: int) -> bool:
        return bytes_at(k) * concurrent + retained + designs <= free // 2

    # The table grows with the core count, so the largest affordable count is found by
    # bisection; each candidate's refined grid is computed before its memory is quoted.
    top = (n_bins if core is None else core) - 1
    fits: list[int] = []
    if top >= 2 and affordable(2):
        low, high = 2, top
        while low < high:
            middle = (low + high + 1) // 2
            if affordable(middle):
                low = middle
            else:
                high = middle - 1
        fits = [low]
    advice = (
        f"Pass density_bins={max(fits)} or fewer, whose design takes at most half of it."
        if fits
        else "No bin count fits; fit on fewer rows."
    )
    gib = 1024.0**3
    if designs:
        advice += (
            f" The counterfactual designs and values of the node hold {designs / gib:.1f} GiB, "
            "which no bin count changes. To shrink them, declare fewer policies or pieces at "
            "the node, collapse a categorical component, pass n_jobs=1, or pass "
            "ratio='classifier', which evaluates no counterfactual design."
        )
    held = (
        ""
        if concurrent == 1 and not retained and not designs
        else (
            f" ({concurrent} fold fit(s) at once, beside {retained / gib:.1f} GiB already held"
            + (f" and {designs / gib:.1f} GiB of counterfactual designs" if designs else "")
            + ")"
        )
    )
    if table_free:
        raise MethodConfigurationError(
            f"the binned density's table-free hazard fit (PooledHazardLogistic) needs "
            f"{needed / gib:.1f} GiB ({n:,} rows x {n_covariates:,} covariates and the Newton "
            f"system{held}) for {n_bins} bins, and {free / gib:.1f} GiB of memory is available. "
            f"{advice} This check reads the memory available now; max_memory_bytes= does not "
            "change it."
        )
    raise MethodConfigurationError(
        f"the binned density's pooled hazard design needs {needed / gib:.1f} GiB "
        f"({records:,} records x {columns:,} columns x 8 bytes{held}) for {n:,} rows and "
        f"{n_bins} bins, and {free / gib:.1f} GiB of memory is available. {advice} The default "
        "bin count grows as 2 n^(1/3), so the design grows as n^(5/3). This check reads the "
        "memory available now; max_memory_bytes= does not change it."
    )


def _equal_mass_edges(a: FloatArray, n_bins: int, name: str | None) -> FloatArray:
    """Equal-mass edges: empirical quantiles, duplicates dropped, outer edges padded."""
    if n_bins < 2:
        raise DataError(f"a binned density needs at least 2 bins; got {n_bins}")
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(a, quantiles))
    if edges.size < 3:
        what = "the treatment" if name is None else f"the dose {name!r}"
        raise DataError(
            f"{what} has too few distinct values to form {n_bins} bins; "
            f"only {edges.size - 1} non-empty bin(s) survive. Reduce n_bins, or model "
            "the treatment as arms."
        )
    # Widen the outer edges by a hair so the smallest and largest observations land
    # strictly inside a bin rather than on its boundary, where ``digitize`` would push
    # the maximum into a bin that does not exist.
    span = float(edges[-1] - edges[0])
    pad = max(span, 1.0) * 1e-9
    edges[0] -= pad
    edges[-1] += pad
    return np.asarray(edges, dtype=float)


def _count(ordered: FloatArray, lower: float, upper: float) -> int:
    """How many sorted values lie in the closed interval ``[lower, upper]``."""
    return int(
        np.searchsorted(ordered, upper, side="right") - np.searchsorted(ordered, lower, side="left")
    )


def _merge_stretch(ordered: FloatArray, cuts: FloatArray, upper: bool) -> list[float]:
    """The inner cuts of one non-empty stretch that survive the :data:`TAIL_ROWS` floor.

    The stretch is merged from its outer end inward: a bin closes once it holds at least
    ``min(TAIL_ROWS, m)`` of the stretch's ``m`` observations, and a short remainder at the
    inner end joins the last closed bin.
    """
    lower, higher = float(cuts[0]), float(cuts[-1])
    need = min(TAIL_ROWS, _count(ordered, lower, higher))
    inner = [float(cut) for cut in cuts[1:-1]]
    sequence = inner[::-1] if upper else inner
    kept: list[float] = []
    start = higher if upper else lower
    for cut in sequence:
        held = _count(ordered, cut, start) if upper else _count(ordered, start, cut)
        if held >= need:
            kept.append(cut)
            start = cut
    if kept:
        end = lower if upper else higher
        rest = _count(ordered, end, kept[-1]) if upper else _count(ordered, kept[-1], end)
        if rest < need:
            kept.pop()
    return kept


def _width_cap(core: FloatArray) -> float:
    """``h``, the mean width of the interior core bins.

    The outer core edges are left out, so one extreme dose, which moves only ``e_0`` or
    ``e_K``, cannot coarsen the grid.
    """
    k = core.size - 1
    return float(core[k - 1] - core[1]) / (k - 2)


def _local_span(ordered: FloatArray, x0: float, x1: float, upper: bool) -> float:
    """The span of the :data:`TAIL_ROWS` observations next to an empty run on its inner side.

    An empty run shorter than that is ordinary spacing in a thinning tail, not a gap.
    """
    if upper:
        below = int(np.searchsorted(ordered, x0, side="right"))
        return x0 - float(ordered[max(below - TAIL_ROWS, 0)])
    above = int(np.searchsorted(ordered, x1, side="left"))
    return float(ordered[min(above + TAIL_ROWS - 1, ordered.size - 1)]) - x1


def _rows_beyond(
    ordered: FloatArray, x0: float, x1: float, upper: bool, wide: list[tuple[float, float]]
) -> int:
    """The observations an empty run ``[x0, x1]`` would leave on its outer side.

    They are counted up to the nearest ``wide`` run on that side (:func:`_wide_runs`), or to
    the sample's end, so a far cluster beyond a second gap does not make a thin stretch
    between the two read as full.  Only the run's own core bin is searched: a wide run in a
    later core bin does not stop the count, which matters only when a cluster beyond it holds
    nearly a core bin of rows.
    """
    if upper:
        ends = [lo for lo, _ in wide if lo >= x1]
        if ends:
            return _count(ordered, x1, min(ends))
        return int(ordered.size - np.searchsorted(ordered, x1, side="left"))
    ends = [hi for _, hi in wide if hi <= x0]
    if ends:
        return _count(ordered, max(ends), x0)
    return int(np.searchsorted(ordered, x0, side="right"))


def _wide_runs(
    ordered: FloatArray, cuts: FloatArray, runs: list[tuple[int, int]], upper: bool, h: float
) -> list[tuple[float, float]]:
    """The empty runs of one core bin long enough to be a gap at factor 1, cut or not.

    A run is wide when it is longer than ``2 h`` and than its own local span.  The nearest
    one on a run's outer side bounds the stretch a cut would leave (:func:`_rows_beyond`).
    """
    return [
        (float(cuts[p]), float(cuts[q]))
        for p, q in runs
        if cuts[q] - cuts[p] > max(2.0 * h, _local_span(ordered, cuts[p], cuts[q], upper))
    ]


def _refine(a: FloatArray, core: FloatArray) -> FloatArray:
    """The outer refinement of an equal-mass core: width cap, gap bins and the row floor."""
    k = core.size - 1
    if k < 3:
        return core
    h = _width_cap(core)
    if not h > 0.0:
        return core
    ordered = np.sort(a)
    median = float(np.median(a))
    out = [float(core[0])]
    for lower, higher in itertools.pairwise(core):
        parts = math.ceil((higher - lower) / h - 1e-9)
        if parts <= 1:
            out.append(float(higher))
            continue
        cuts = np.linspace(lower, higher, parts + 1)
        # Each piece is half open on the right, as a bin is, except the last.
        counts = np.array(
            [
                _count(ordered, x, y) - (0 if j == parts - 1 else _count(ordered, y, y))
                for j, (x, y) in enumerate(itertools.pairwise(cuts))
            ]
        )
        upper = 0.5 * (lower + higher) > median
        runs: list[tuple[int, int]] = []
        j = 0
        while j < parts:
            if counts[j] > 0:
                j += 1
                continue
            stop = j
            while stop < parts and counts[stop] == 0:
                stop += 1
            runs.append((j, stop))
            j = stop

        wide = _wide_runs(ordered, cuts, runs, upper, h)
        stretches: list[tuple[str, int, int]] = []
        start = 0
        for j, stop in runs:
            x0, x1 = float(cuts[j]), float(cuts[stop])
            # A run with fewer than TAIL_ROWS observations beyond it, up to the next wide run
            # or the sample's end, must be longer than THIN_STRETCH_FACTOR spans, since it
            # would leave a thin stretch between two empty bins or at the end.
            beyond = _rows_beyond(ordered, x0, x1, upper, wide)
            factor = THIN_STRETCH_FACTOR if beyond < TAIL_ROWS else 1.0
            if x1 - x0 > 2.0 * h and x1 - x0 > factor * _local_span(ordered, x0, x1, upper):
                if j > start:
                    stretches.append(("data", start, j))
                stretches.append(("gap", j, stop))
                start = stop
        if parts > start:
            stretches.append(("data", start, parts))
        for kind, first, last in stretches:
            piece = cuts[first : last + 1]
            out.extend([float(piece[0]), float(piece[-1])])
            if kind == "data":
                out.extend(_merge_stretch(ordered, piece, upper))
        out.append(float(higher))
    return np.asarray(np.unique(np.asarray(out, dtype=float)), dtype=float)


def bin_edges(values: FloatArray, n_bins: int, *, name: str | None = None) -> FloatArray:
    """The bin edges of a binned density: an equal-mass core of ``n_bins`` bins, refined outside.

    The core is the empirical quantiles, so each core bin holds about the same number of
    observations.  Ties can make two quantiles coincide; duplicates are dropped and the core
    count falls, which is reported rather than worked around.  Equal-mass bins widen in the
    tails as the sample grows, so the outer core bins are refined:

    - a core bin wider than ``h``, the mean width of the interior core bins, is cut into equal
      pieces no wider than ``h``;
    - a run of pieces holding no observation becomes one empty *gap* bin when it is longer
      than ``2 h`` and longer than the span of the :data:`TAIL_ROWS` observations next to it
      on its inner side, or than :data:`THIN_STRETCH_FACTOR` times that span when fewer than
      :data:`TAIL_ROWS` observations lie beyond it, counted up to the next run in the same
      core bin longer than its own local span and ``2 h`` (cut or not), or the sample's end;
    - the other pieces are merged from the outer end inward until each bin holds at least
      ``min(TAIL_ROWS, m)`` of the ``m`` observations of its stretch.

    Core edges are never removed, so without ties the grid has at least ``n_bins`` bins.
    An unsplit core bin keeps its share of the rows.  ``name`` is the column the values belong
    to, which a refusal names; a vector node fits one density per continuous component.

    Parameters
    ----------
    values : ndarray
        The doses the grid is read from.
    n_bins : int
        The core count ``K``.
    name : str or None
        The dose's name, for the refusal.

    Returns
    -------
    ndarray
        Strictly increasing edges, at least ``n_bins + 1`` of them when no quantiles tie.

    Raises
    ------
    DataError
        If fewer than two core bins survive the ties, or ``n_bins`` is below two.
    """
    return _refined_grid(values, n_bins, name)[0]


_STANDARD_BIN_EDGES = bin_edges


def _refined_grid(values: FloatArray, n_bins: int, name: str | None) -> tuple[FloatArray, int]:
    """Return the refined edges and the core count after dropping tied quantiles."""
    a = np.asarray(values, dtype=float).reshape(-1)
    core = _equal_mass_edges(a, n_bins, name)
    return _refine(a, core), int(core.size - 1)


@dataclass(frozen=True)
class DoseCluster:
    """A cluster of doses beyond an empty gap bin of the density grid.

    Parameters
    ----------
    lower : float
        The smallest dose of the cluster.
    upper : float
        The largest dose of the cluster.
    rows : int
        The number of doses in the cluster.
    """

    lower: float
    upper: float
    rows: int


def isolated_dose_clusters(
    values: FloatArray, min_rows: int = 3, *, n_bins: int | None = None
) -> tuple[DoseCluster, ...]:
    """The clusters of doses that lie beyond a gap bin of the density grid.

    The grid is :func:`bin_edges` at ``n_bins`` core bins, by default
    :func:`default_density_bins` of the number of doses.  A gap bin is an empty refined bin
    wider than twice the mean interior core width.  A cluster is the doses between a gap bin
    and the next gap bin, or the end of the doses, on the gap's outer side.  A cluster of
    ``min_rows`` doses or more is returned.  A stacked classifier can smooth over such a
    cluster, so a fit on the classifier route warns when it finds one.  A far cluster of one
    or two doses is not returned at the default ``min_rows=3``.

    Parameters
    ----------
    values : array-like
        The observed doses.  Values that are not finite are ignored.
    min_rows : int, default=3
        The fewest doses a returned cluster holds.
    n_bins : int or None
        The core bin count of the grid; ``None`` takes the default.

    Returns
    -------
    tuple of DoseCluster
        The clusters, in increasing dose order.

    Raises
    ------
    ValueError
        If ``min_rows`` is below one.

    Examples
    --------
    >>> import numpy as np
    >>> from cleverly.learners import isolated_dose_clusters
    >>> rng = np.random.default_rng(0)
    >>> doses = np.r_[rng.normal(size=2000), np.full(6, 8.0)]
    >>> isolated_dose_clusters(doses)
    (DoseCluster(lower=8.0, upper=8.0, rows=6),)
    """
    if int(min_rows) < 1:
        raise ValueError(f"min_rows must be at least 1; got {min_rows!r}")
    a = np.asarray(values, dtype=float).reshape(-1)
    a = np.sort(a[np.isfinite(a)])
    k = default_density_bins(a.size) if n_bins is None else int(n_bins)
    if a.size == 0 or np.unique(a).size <= k:
        return ()
    core = _equal_mass_edges(a, k, None)
    if core.size - 1 < 3:
        return ()
    h = _width_cap(core)
    if not h > 0.0:
        return ()
    edges = _refine(a, core)
    held = bin_occupancy(a, edges)
    widths = np.diff(edges)
    gaps = np.flatnonzero(~held & (widths > 2.0 * h))
    median = float(np.median(a))
    found: dict[tuple[float, float], int] = {}
    for g in gaps:
        if 0.5 * (edges[g] + edges[g + 1]) > median:
            later = gaps[gaps > g]
            low, high = edges[g + 1], (edges[later[0]] if later.size else np.inf)
            inside = a[(a >= low) & (a < high)]
        else:
            earlier = gaps[gaps < g]
            low, high = (edges[earlier[-1] + 1] if earlier.size else -np.inf), edges[g]
            inside = a[(a > low) & (a <= high)]
        if inside.size >= min_rows:
            found[(float(inside[0]), float(inside[-1]))] = int(inside.size)
    return tuple(DoseCluster(lo, hi, rows) for (lo, hi), rows in sorted(found.items()))


def bin_occupancy(values: FloatArray, edges: FloatArray) -> BoolArray:
    """The ``(B,)`` mask of bins that hold at least one of ``values``.

    A bin holds a value in ``[e_b, e_{b+1})``, and the last bin holds its upper edge too, as
    the density fit assigns rows to bins.  Values outside the edges are ignored.

    Parameters
    ----------
    values : ndarray
        The doses the edges were read from.
    edges : ndarray
        ``(B + 1,)`` bin edges.

    Returns
    -------
    ndarray
        ``(B,)`` booleans.
    """
    a = np.asarray(values, dtype=float).reshape(-1)
    e = np.asarray(edges, dtype=float)
    inside = a[(a >= e[0]) & (a <= e[-1])]
    index = np.clip(np.digitize(inside, e) - 1, 0, e.size - 2)
    return np.asarray(np.bincount(index, minlength=e.size - 1) > 0, dtype=bool)


# ------------------------------------------------------------------- the reading


def _phi(x: FloatArray) -> FloatArray:
    """``log(sinh(x/2) / (x/2))``: the log-average of ``exp(s (a - m))`` over a bin, ``x = s w``."""
    half = np.abs(np.asarray(x, dtype=float)) * 0.5
    small = half < 5e-3
    large = half > 300.0
    middle = np.where(small | large, 1.0, half)
    out = np.log(np.sinh(middle) / middle)
    if small.any():
        h2 = half[small] ** 2
        out[small] = h2 / 6.0 - h2 * h2 / 180.0 + h2 * h2 * h2 / 2835.0
    if large.any():
        out[large] = half[large] - np.log(2.0 * half[large])
    return np.asarray(out, dtype=float)


def _log_exp_integral(start: FloatArray, slope: FloatArray, length: FloatArray) -> FloatArray:
    """``log int_0^length exp(start + slope x) dx``; ``-inf`` where ``length <= 0``.

    The integral is taken from the end of the piece with the larger log value, so it stays
    finite however steep the piece: ``exp(top) * length * (1 - exp(-|z|)) / |z|`` with
    ``z = slope * length``.
    """
    start = np.asarray(start, dtype=float)
    slope = np.asarray(slope, dtype=float)
    length = np.asarray(length, dtype=float)
    z = np.abs(slope * length)
    top = start + np.maximum(slope * length, 0.0)
    small = z < 1e-8
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        relative = np.where(small, -0.5 * z, np.log(-np.expm1(-z) / np.where(small, 1.0, z)))
        out = top + np.log(np.where(length > 0.0, length, 1.0)) + relative
    return np.asarray(np.where(length > 0.0, out, -np.inf), dtype=float)


def _exp_integral(start: FloatArray, slope: FloatArray, length: FloatArray) -> FloatArray:
    """``int_0^length exp(start + slope x) dx``, stable in ``slope * length`` (zero or large)."""
    with np.errstate(over="ignore"):
        return np.asarray(np.exp(_log_exp_integral(start, slope, length)), dtype=float)


@dataclass(frozen=True)
class _Knots:
    """The reading of a block of rows: knot values, secants, links and the projection.

    ``value`` holds each bin's knot after the segment rescale (zero off multi-bin segments),
    ``secant`` the slope between two linked knots, and ``link`` whether bins ``b`` and
    ``b + 1`` lie in one segment of the row.  ``scale`` is the support projection's row
    factor: a bin's projected probability is its probability over ``scale`` inside the
    row's support.
    """

    probabilities: FloatArray
    edges: FloatArray
    lower: FloatArray | None
    upper: FloatArray | None
    value: FloatArray
    secant: FloatArray
    link: BoolArray
    scale: FloatArray
    passes: int
    capped: int

    @property
    def nbytes(self) -> int:
        return int(self.value.nbytes + self.secant.nbytes + self.link.nbytes + self.scale.nbytes)

    def take(self, rows: IntArray, index: IntArray) -> dict[str, FloatArray]:
        """Per-row arrays at bins ``index`` (one bin per entry of ``rows``)."""
        e = self.edges
        n_bins = e.size - 1
        left = e[index]
        right = e[index + 1]
        if self.lower is not None:
            left = np.maximum(left, self.lower[rows])
        if self.upper is not None:
            right = np.minimum(right, self.upper[rows])
        width = np.clip(right - left, 0.0, None)
        linked_left = np.where(index > 0, self.link[rows, np.maximum(index - 1, 0)], False)
        linked_right = np.where(
            index < n_bins - 1, self.link[rows, np.minimum(index, n_bins - 2)], False
        )
        secant_left = np.where(linked_left, self.secant[rows, np.maximum(index - 1, 0)], 0.0)
        secant_right = np.where(linked_right, self.secant[rows, np.minimum(index, n_bins - 2)], 0.0)
        probability = self.probabilities[rows, index] / self.scale[rows]
        probability = np.where(width > 0.0, probability, 0.0)
        return {
            "left": left,
            "right": right,
            "width": width,
            "centre": 0.5 * (left + right),
            "multi": linked_left | linked_right,
            "value": self.value[rows, index],
            "slope_left": np.where(linked_left, secant_left, secant_right),
            "slope_right": np.where(linked_right, secant_right, secant_left),
            "flat": probability / np.where(width > 0.0, width, 1.0),
        }


def _effective(
    edges: FloatArray, lower: FloatArray | None, upper: FloatArray | None, n: int
) -> tuple[FloatArray, FloatArray]:
    left = np.broadcast_to(edges[:-1], (n, edges.size - 1))
    right = np.broadcast_to(edges[1:], (n, edges.size - 1))
    if lower is not None:
        left = np.maximum(left, lower[:, None])
    if upper is not None:
        right = np.minimum(right, upper[:, None])
    return np.asarray(left, dtype=float), np.asarray(right, dtype=float)


def _knots(
    probabilities: FloatArray,
    edges: FloatArray,
    occupied: BoolArray,
    lower: FloatArray | None = None,
    upper: FloatArray | None = None,
    *,
    floor: float = _ACTIVE_FLOOR,
    passes: int = _KNOT_PASSES,
) -> _Knots:
    """The corrected log polygon of each row's bin probabilities (the module docstring)."""
    p = np.asarray(probabilities, dtype=float)
    n, n_bins = p.shape
    e = np.asarray(edges, dtype=float)
    left, right = _effective(e, lower, upper, n)
    width = np.clip(right - left, 0.0, None)
    supported = width > 0.0
    scale = np.ones(n)
    if lower is not None or upper is not None:
        # Only a row whose support cuts a bin is projected, so a support past every edge
        # leaves the reading bit for bit as it is without one.
        cut = np.any((left != e[None, :-1]) | (right != e[None, 1:]), axis=1)
        total = np.where(supported, p, 0.0).sum(axis=1)
        scale = np.where(cut & (total > 0.0), total, 1.0)
    projected = np.where(supported, p, 0.0) / scale[:, None]
    active = np.asarray(occupied, dtype=bool)[None, :] & supported & (projected > floor)
    safe_width = np.where(supported, width, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        level = np.where(active, np.log(np.where(active, projected, 1.0) / safe_width), 0.0)
    centre = 0.5 * (left + right)
    link = active[:, :-1] & active[:, 1:]
    gap = np.where(link, centre[:, 1:] - centre[:, :-1], 1.0)
    has_left = np.zeros((n, n_bins), dtype=bool)
    has_right = np.zeros((n, n_bins), dtype=bool)
    has_left[:, 1:] = link
    has_right[:, :-1] = link
    # The slope map: an interior bin averages its two secants, an end bin of a segment takes
    # the secant to its one neighbour, and a bin outside every segment has no slope.
    from_left_weight = np.where(has_left, np.where(has_right, 0.5, 1.0), 0.0)
    from_right_weight = np.where(has_right, np.where(has_left, 0.5, 1.0), 0.0)
    inverse_gap = np.where(link, 1.0 / gap, 0.0)
    slope = np.zeros((n, n_bins))
    todo = np.flatnonzero(link.any(axis=1))
    work_level, work_width = level[todo], width[todo]
    work_gap = inverse_gap[todo]
    work_left, work_right = from_left_weight[todo][:, 1:], from_right_weight[todo][:, :-1]
    work_slope = np.zeros((todo.size, n_bins))
    previous = np.full((todo.size, n_bins), np.inf)
    used = 0
    while todo.size and used < passes:
        used += 1
        knot = work_level - _phi(work_slope * work_width)
        secant = np.diff(knot, axis=1) * work_gap
        work_slope = np.zeros_like(knot)
        work_slope[:, 1:] += work_left * secant
        work_slope[:, :-1] += work_right * secant
        moving = np.max(np.abs(knot - previous), axis=1) > _KNOT_TOLERANCE
        previous = knot
        if not moving.all():
            slope[todo[~moving]] = work_slope[~moving]
            todo = todo[moving]
            work_level, work_width = work_level[moving], work_width[moving]
            work_gap, work_slope = work_gap[moving], work_slope[moving]
            work_left, work_right = work_left[moving], work_right[moving]
            previous = previous[moving]
    slope[todo] = work_slope
    capped = int(todo.size)
    knot = np.where(active, level - _phi(slope * width), 0.0)
    secant = np.where(link, np.diff(knot, axis=1) / gap, 0.0)
    from_left = np.zeros((n, n_bins))
    from_right = np.zeros((n, n_bins))
    from_left[:, 1:] = secant
    from_right[:, :-1] = secant
    multi = has_left | has_right
    slope_left = np.where(has_left, from_left, from_right)
    slope_right = np.where(has_right, from_right, from_left)
    # Each half bin's integral in log space, from the end with the larger value, so a steep
    # piece cannot overflow; the segment's log integral is a log-sum-exp over its halves.
    log_mass = np.logaddexp(
        _log_exp_integral(knot - slope_left * (centre - left), slope_left, centre - left),
        _log_exp_integral(knot, slope_right, right - centre),
    )
    log_mass = np.where(multi, log_mass, -np.inf)
    # Segment ids: a new segment starts wherever a bin is not linked to its left neighbour.
    segment = np.cumsum(~has_left, axis=1) - 1
    flat_index = (np.arange(n)[:, None] * n_bins + segment).ravel()
    top = np.full(n * n_bins, -np.inf)
    np.maximum.at(top, flat_index, log_mass.ravel())
    safe_top = np.where(np.isfinite(top), top, 0.0)
    with np.errstate(under="ignore"):
        summed = np.bincount(
            flat_index, np.exp(log_mass.ravel() - safe_top[flat_index]), minlength=n * n_bins
        )
    held = np.bincount(flat_index, np.where(multi, projected, 0.0).ravel(), minlength=n * n_bins)
    with np.errstate(divide="ignore", invalid="ignore"):
        shift = np.log(held) - (np.log(summed) + safe_top)
    used_segments = np.unique(flat_index[multi.ravel()])
    if not np.all(np.isfinite(shift[used_segments])):
        raise FloatingPointError(
            "a segment of the binned density's reading has no finite integral; its knots "
            "are not finite (an internal error, please report it)"
        )
    value = np.where(multi, knot + shift[flat_index].reshape(n, n_bins), 0.0)
    return _Knots(p, e, lower, upper, value, secant, link, scale, used, capped)


def _knots_by_block(
    probabilities: FloatArray,
    edges: FloatArray,
    occupied: BoolArray,
    lower: FloatArray | None,
    upper: FloatArray | None,
) -> _Knots:
    """:func:`_knots` a block of rows at a time; every step is row-wise, so the values agree."""
    p = np.asarray(probabilities, dtype=float)
    n, n_bins = p.shape
    block = max(1, _BLOCK_ENTRIES // max(n_bins, 1))
    if n <= block:
        return _knots(p, edges, occupied, lower, upper)
    parts = [
        _knots(
            p[start : start + block],
            edges,
            occupied,
            None if lower is None else lower[start : start + block],
            None if upper is None else upper[start : start + block],
        )
        for start in range(0, n, block)
    ]
    return _Knots(
        p,
        np.asarray(edges, dtype=float),
        lower,
        upper,
        np.vstack([part.value for part in parts]),
        np.vstack([part.secant for part in parts]),
        np.vstack([part.link for part in parts]),
        np.concatenate([part.scale for part in parts]),
        max(part.passes for part in parts),
        sum(part.capped for part in parts),
    )


def _read(knots: _Knots, values: FloatArray) -> FloatArray:
    """The reading at ``(n, m)`` values, one row of values per row of the knots."""
    n = knots.value.shape[0]
    v = np.asarray(values, dtype=float).reshape(n, -1)
    rows = np.repeat(np.arange(n), v.shape[1])
    return _read_at(knots, rows, v.ravel()).reshape(v.shape)


def _read_at(knots: _Knots, rows: IntArray, flat: FloatArray) -> FloatArray:
    """The reading of row ``rows[j]`` at ``flat[j]``: every step is entrywise.

    ``rows`` and ``flat`` broadcast against each other, so ``(r, 1)`` rows against ``(1, K)``
    values read an ``(r, K)`` grid with one bin search per value.  The exponential always runs
    on a fresh array of the broadcast shape, as it does on the flat call.
    """
    e = knots.edges
    finite = np.isfinite(flat)
    safe = np.where(finite, flat, e[0])
    index = np.clip(np.searchsorted(e, safe, side="right") - 1, 0, e.size - 2)
    at = knots.take(rows, index)
    # A value on the left edge of a bin the support cuts away entirely is the row's upper
    # bound itself, and reads the bin it closes.
    closing = (at["width"] <= 0.0) & (index > 0) & (safe == e[index])
    if closing.any():
        index = np.where(closing, index - 1, index)
        at = knots.take(rows, index)
    inside = finite & (safe >= e[0]) & (safe <= e[-1])
    inside = inside & (safe >= at["left"]) & (safe <= at["right"]) & (at["width"] > 0.0)
    slope = np.where(safe >= at["centre"], at["slope_right"], at["slope_left"])
    with np.errstate(over="ignore"):
        polygon = np.exp(at["value"] + slope * (safe - at["centre"]))
    out = np.where(at["multi"], polygon, at["flat"])
    out = np.where(inside & np.isfinite(out), out, 0.0)
    return np.asarray(out, dtype=float)


def _mass(knots: _Knots, lower: FloatArray, upper: FloatArray) -> FloatArray:
    """``int_lower^upper`` of the reading, per row; zero where ``upper <= lower``."""
    n, n_bins = knots.value.shape
    lo = np.broadcast_to(np.asarray(lower, dtype=float).reshape(-1), (n,))
    hi = np.broadcast_to(np.asarray(upper, dtype=float).reshape(-1), (n,))
    out = np.zeros(n)
    block = max(1, _BLOCK_ENTRIES // max(n_bins, 1))
    columns = np.arange(n_bins)
    for start in range(0, n, block):
        rows = np.arange(start, min(n, start + block))
        k = rows.size
        r = np.repeat(rows, n_bins)
        at = knots.take(r, np.tile(columns, k))
        a = np.repeat(lo[rows], n_bins)
        b = np.repeat(hi[rows], n_bins)
        x0 = np.clip(np.maximum(a, at["left"]), at["left"], at["right"])
        x1 = np.clip(np.minimum(b, at["right"]), at["left"], at["right"])
        length = np.clip(x1 - x0, 0.0, None)
        centre = at["centre"]
        # The left half [left, centre] and the right half [centre, right] of a multi bin.
        l0, l1 = x0, np.minimum(x1, centre)
        r0, r1 = np.maximum(x0, centre), x1
        start_left = at["value"] + at["slope_left"] * (l0 - centre)
        start_right = at["value"] + at["slope_right"] * (r0 - centre)
        polygon = _exp_integral(
            start_left, at["slope_left"], np.clip(l1 - l0, 0.0, None)
        ) + _exp_integral(start_right, at["slope_right"], np.clip(r1 - r0, 0.0, None))
        piece = np.where(at["multi"], polygon, at["flat"] * length)
        out[rows] = np.sum(np.where(length > 0.0, piece, 0.0).reshape(k, n_bins), axis=1)
    return np.asarray(np.where(hi > lo, out, 0.0), dtype=float)


def _check_support(
    support: tuple[FloatArray, FloatArray] | None, n: int
) -> tuple[FloatArray, FloatArray] | None:
    if support is None:
        return None
    lower = np.asarray(support[0], dtype=float).reshape(-1)
    upper = np.asarray(support[1], dtype=float).reshape(-1)
    if lower.shape != (n,) or upper.shape != (n,):
        raise ValueError(
            f"a declared support needs (lower, upper) of shape ({n},); got "
            f"{lower.shape} and {upper.shape}"
        )
    # A row with no bound (NaN, such as a row that does not hold the node) is unbounded.
    lower = np.where(np.isnan(lower), -np.inf, lower)
    upper = np.where(np.isnan(upper), np.inf, upper)
    if np.any(np.logical_not(lower < upper)):
        raise ValueError("a declared support needs lower < upper on every row")
    return lower, upper


@dataclass(frozen=True)
class DensityDiagnostics:
    """What the density fit looked like, for the report and for the positivity check.

    Parameters
    ----------
    n_bins : int
        Bins actually used: the refined grid, after duplicate quantiles were dropped.
    edges : ndarray
        The bin boundaries.
    min_density : float
        Smallest :math:`\\hat g(A_i \\mid W_i)` over the sample.  The denominator of every
        clever covariate, so the number a positivity problem shows up in first.
    integrated : tuple of float
        ``(min, max)`` of :math:`\\int \\hat g(a \\mid W_i)\\,da` over rows.  Both should be
        one to machine precision; anything else is a bug in the hazard product, not a
        modelling matter.
    learner : tuple of SuperLearnerDiagnostics
        Per-fold Super Learner diagnostics, empty when the learner is not an ensemble.
    density_reading_passes : int
        The most passes of the reading's knot iteration any row needed.
    density_reading_capped_rows : int
        The rows still moving at the iteration's cap of 200 passes.  They keep their capped
        iterate, whose segment masses are exact.
    core_bins : int or None
        The core count ``K`` of a grid the fit built (``density_bins``), before the outer
        refinement; ``None`` for explicit ``edges=``.
    realized_core_bins : int or None
        The number of core bins after dropping tied quantiles and before refinement.
        The count is unknown for explicit edges or a replacement edge builder.
    """

    n_bins: int
    edges: FloatArray
    min_density: float
    integrated: tuple[float, float]
    learner: tuple[SuperLearnerDiagnostics, ...] = ()
    density_reading_passes: int = 0
    density_reading_capped_rows: int = 0
    core_bins: int | None = None
    realized_core_bins: int | None = None


@dataclass(frozen=True)
class ConditionalDensity:
    """An evaluated conditional density: one row of bin probabilities per observation.

    Like :class:`~cleverly.interventions.RegimeSet`, this holds *evaluated arrays and no
    callables*.  The density is estimated once, out of fold, and stored as the ``(n, B)``
    matrix :math:`P(b(A) = b \\mid W_i)`; every later evaluation -- at the observed
    treatment, at a shifted one, at a grid for a plot -- reads row ``i`` by the corrected
    log polygon of the module docstring, not a model call.

    That is not only an efficiency: it is what makes "``g(A | W)`` and ``g(A - delta | W)``
    come from the same out-of-fold model" a structural fact rather than an invariant
    somebody has to maintain.  It is also what lets a fit survive
    :func:`~cleverly.load`, a bootstrap resample and every
    :meth:`~cleverly.estimators.TMLE.retarget` without the learner being refit.  The knots of
    the reading are computed once per instance and are not saved with it.

    Parameters
    ----------
    bin_probabilities : ndarray
        ``(n, B)``, rows summing to one.  Out-of-fold predictions.
    edges : ndarray
        ``(B + 1,)`` bin boundaries, strictly increasing.
    occupied : ndarray
        ``(B,)`` booleans: the bins that hold an observation of the sample the edges were
        read from.  An empty bin breaks every row's segment.
    support : tuple of ndarray or None
        The declared support ``(lower, upper)`` on each row, or ``None``.  The density is
        read over each bin's intersection with the row's support and is zero outside it.
    """

    bin_probabilities: FloatArray
    edges: FloatArray
    occupied: BoolArray
    support: tuple[FloatArray, FloatArray] | None = None

    def __post_init__(self) -> None:
        p = np.asarray(self.bin_probabilities, dtype=float)
        e = np.asarray(self.edges, dtype=float)
        if p.ndim != 2:
            raise ValueError(f"bin probabilities must be (n, B); got shape {p.shape}")
        if e.ndim != 1 or e.size != p.shape[1] + 1:
            raise ValueError(
                f"a density over {p.shape[1]} bins needs {p.shape[1] + 1} edges; got {e.size}"
            )
        if np.any(np.diff(e) <= 0.0):
            raise ValueError("bin edges must be strictly increasing")
        occupied = np.asarray(self.occupied)
        if occupied.shape != (p.shape[1],) or occupied.dtype != bool:
            raise ValueError(
                f"occupied must be a boolean mask of shape ({p.shape[1]},); got "
                f"{occupied.dtype} of shape {occupied.shape}"
            )
        object.__setattr__(self, "support", _check_support(self.support, p.shape[0]))

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state.pop("_reading", None)
        return state

    def _knots(self) -> _Knots:
        """The reading's knots, computed once per instance."""
        found = self.__dict__.get("_reading")
        if found is None:
            lower, upper = (None, None) if self.support is None else self.support
            found = _knots_by_block(self.bin_probabilities, self.edges, self.occupied, lower, upper)
            object.__setattr__(self, "_reading", found)
        return cast(_Knots, found)

    # ------------------------------------------------------------------ access

    @property
    def n(self) -> int:
        """Return the number of observations."""
        return int(self.bin_probabilities.shape[0])

    @property
    def n_bins(self) -> int:
        """Return the number of bins the treatment support is divided into.

        Returns
        -------
        int
            Bin count, which is the second axis of :attr:`bin_probabilities`.
        """
        return int(self.bin_probabilities.shape[1])

    @property
    def widths(self) -> FloatArray:
        """``(B,)`` bin widths, the Jacobian turning a probability into a density."""
        return np.asarray(np.diff(self.edges), dtype=float)

    @property
    def knot_passes(self) -> tuple[int, int]:
        """``(passes, capped)``: the knot iteration's passes and the rows left at its cap.

        A row still moving after the cap keeps its capped iterate.  Its segment masses are
        exact either way, because each segment is rescaled to its total probability.
        """
        knots = self._knots()
        return knots.passes, knots.capped

    def bin_of(self, values: FloatArray) -> IntArray:
        """Which bin each value falls in; ``-1`` outside the edges.

        ``-1`` rather than a clamp, so a caller that evaluates outside the observed range
        gets a zero density and can see that it did, instead of silently reading the
        nearest edge bin.

        Parameters
        ----------
        values : ndarray
            ``(n,)`` treatment values, one per row.

        Returns
        -------
        ndarray
            ``(n,)`` bin index per row, and ``-1`` where the value is outside the edges.
        """
        a = np.asarray(values, dtype=float).reshape(-1)
        index = np.digitize(a, self.edges) - 1
        outside = (a < self.edges[0]) | (a > self.edges[-1])
        index = np.clip(index, 0, self.n_bins - 1)
        return np.asarray(np.where(outside, -1, index), dtype=np.int64)

    def density_at(self, values: FloatArray) -> FloatArray:
        """:math:`\\hat g(a_i \\mid W_i)` for one value per row; zero outside the support.

        The corrected log polygon of row ``i``'s bin probabilities (the module docstring),
        evaluated at ``values[i]``.  The knots are computed on the first call and kept, so
        this can be called as often as an estimand needs without refitting anything.

        Parameters
        ----------
        values : ndarray
            ``(n,)`` treatment values, one per row.

        Returns
        -------
        ndarray
            ``(n,)`` density at those values, and zero outside the edges and outside a
            declared support.
        """
        a = np.asarray(values, dtype=float).reshape(-1)
        if a.size != self.n:
            raise ValueError(f"density_at needs one value per row: got {a.size} for {self.n} rows")
        return _read(self._knots(), a).reshape(-1)

    def _density_on(self, rows: IntArray, values: FloatArray) -> FloatArray:
        """``(len(rows), len(values))`` density of each of ``rows`` at every one of ``values``.

        Entry ``[j, k]`` is :meth:`density_at` of a column of ``values[k]`` at row
        ``rows[j]``, the same value, read from the cached knots without a full-length call.
        """
        r = np.asarray(rows, dtype=np.int64).reshape(-1)
        v = np.asarray(values, dtype=float).reshape(-1)
        # A column of rows against a row of values: the bin search runs once per value, not
        # once per entry, and every entry reads what the flat call ``_read_at(repeat(r),
        # tile(v))`` reads, byte for byte (X142 9z part E).
        grid = _read_at(self._knots(), r[:, None], v[None, :])
        return np.ascontiguousarray(np.broadcast_to(grid, (r.size, v.size)))

    def mass_between(self, lower: FloatArray, upper: FloatArray) -> FloatArray:
        """``(n,)`` values of :math:`\\int_{l_i}^{u_i} \\hat g(a \\mid W_i)\\, da`, in closed form.

        The reading is exponential-linear on each half of a bin, so the integral is a sum of
        closed forms over the pieces ``[lower, upper]`` overlaps.

        Parameters
        ----------
        lower : ndarray
            ``(n,)`` lower end per row, or a scalar.
        upper : ndarray
            ``(n,)`` upper end per row, or a scalar.

        Returns
        -------
        ndarray
            ``(n,)`` probability per row; zero where ``upper <= lower``.
        """
        return _mass(self._knots(), lower, upper)

    def integrated(self) -> FloatArray:
        """``(n,)`` values of :math:`\\int \\hat g(a \\mid W_i)\\, da`, which must all be one.

        The closed-form integral of the reading itself over the edges.  Each segment of the
        reading keeps its total probability, and mass outside a declared support is
        projected away, so this is a check on the arithmetic rather than on the model; it is
        reported because a silent failure here would rescale every clever covariate by an
        amount no other diagnostic would see.

        Returns
        -------
        ndarray
            ``(n,)`` integral of the fitted density over the support, per row.
        """
        e = np.asarray(self.edges, dtype=float)
        return self.mass_between(np.full(self.n, e[0]), np.full(self.n, e[-1]))

    def flat_fraction(self, shifted: FloatArray, observed: FloatArray) -> float:
        """Share of moved rows whose observed and moved dose fall in one flat bin.

        A bin is *flat* for a row when the reading is constant on it: an empty bin, a bin
        with almost no mass, or a one-bin segment.  Where both doses share such a bin, the
        density ratio carries no information from the density (for a shift it is exactly
        one there, for ``Scale(c)`` it is ``1 / c``).

        Each row's segments are its own, so the arrays hold every row of the density, in
        its order; rows the policy leaves alone are not counted.

        Parameters
        ----------
        shifted : ndarray
            ``(n,)`` dose the policy assigns.
        observed : ndarray
            ``(n,)`` dose actually received.

        Returns
        -------
        float
            The share among rows whose dose moves; one when no dose moves, since a policy
            that moves nobody is invisible however the density reads.

        Raises
        ------
        ValueError
            If the arrays do not hold one value per row of the density.
        """
        moved_to = np.asarray(shifted, dtype=float).reshape(-1)
        a = np.asarray(observed, dtype=float).reshape(-1)
        if moved_to.size != self.n or a.size != self.n:
            raise ValueError(
                f"flat_fraction reads each row's own segments, so it needs one dose per row "
                f"of the density ({self.n}), not {moved_to.size} and {a.size}."
            )
        moved = moved_to != a
        if not moved.any():
            return 1.0
        here = self.bin_of(a)
        there = self.bin_of(moved_to)
        same = moved & (here >= 0) & (here == there)
        if not same.any():
            return 0.0
        rows = np.flatnonzero(same)
        multi = self._knots().take(rows, here[rows])["multi"]
        return float(np.count_nonzero(np.logical_not(multi)) / np.count_nonzero(moved))

    def subset(self, index: Any) -> ConditionalDensity:
        """The same density on a row subset -- a bootstrap resample, a validation fold.

        The rows are sliced and the edges and occupancy kept, exactly as
        :meth:`~cleverly.interventions.RegimeSet.subset` slices its densities: re-deriving
        the edges from the resample would give the subset a different discretisation from
        the fit it is meant to be a replicate of.

        Parameters
        ----------
        index : array_like
            Row positions or a boolean mask.

        Returns
        -------
        ConditionalDensity
            The same density over the selected rows.
        """
        idx = np.asarray(index)
        if idx.dtype == bool:
            idx = np.flatnonzero(idx)
        support = None if self.support is None else (self.support[0][idx], self.support[1][idx])
        return replace(self, bin_probabilities=self.bin_probabilities[idx], support=support)


@dataclass(frozen=True)
class MixedDensity:
    r"""The law of a dose with declared atoms, as a density against Lebesgue plus counting.

    Let the declared atoms be :math:`a_1, \ldots, a_K` and :math:`p_k(h) = P(A = a_k \mid h)`.
    The law of the dose is :math:`\sum_k p_k(h) \delta_{a_k} + (1 - \sum_k p_k(h)) f(\cdot
    \mid h)\,da`, with :math:`f` the density of the dose on the rows that hold no atom.
    With respect to Lebesgue measure plus counting measure on the atoms its density is
    :math:`p_k(h)` at an atom and :math:`(1 - \sum_k p_k(h)) f(a \mid h)` elsewhere.

    Like :class:`ConditionalDensity` it holds evaluated arrays and no model: one row per
    observation, out of fold.

    Parameters
    ----------
    atoms : tuple of float
        The declared atoms, in order.
    atom_probabilities : ndarray
        ``(n, K)`` fitted :math:`p_k(h_i)`, out of fold.
    continuous : ConditionalDensity or None
        The density :math:`f` of the dose given the history on the rows with no atom, or
        ``None`` at a node whose every observed dose is a declared atom.

    Attributes
    ----------
    n : int
    """

    atoms: tuple[float, ...]
    atom_probabilities: FloatArray
    continuous: ConditionalDensity | None

    def __post_init__(self) -> None:
        p = np.asarray(self.atom_probabilities, dtype=float)
        if p.ndim != 2 or p.shape[1] != len(self.atoms):
            raise ValueError(
                f"atom probabilities must be (n, {len(self.atoms)}); got shape {p.shape}"
            )
        if self.continuous is not None and self.continuous.n != p.shape[0]:
            raise ValueError("the continuous density and the atom probabilities differ in rows")

    @property
    def n(self) -> int:
        """Return the number of observations."""
        return int(np.asarray(self.atom_probabilities).shape[0])

    def _continuous_share(self) -> FloatArray:
        return np.clip(1.0 - np.asarray(self.atom_probabilities, dtype=float).sum(axis=1), 0.0, 1.0)

    def atom_of(self, values: FloatArray) -> IntArray:
        """The index of the declared atom each value equals, and ``-1`` elsewhere.

        Parameters
        ----------
        values : ndarray
            ``(n,)`` doses, one per row.

        Returns
        -------
        ndarray
            ``(n,)`` atom index per row.
        """
        v = np.asarray(values, dtype=float).reshape(-1)
        out = np.full(v.size, -1, dtype=np.int64)
        for index, atom in reversed(list(enumerate(self.atoms))):
            hit = np.abs(v - float(atom)) <= 1e-12 * max(1.0, abs(float(atom)))
            out = np.where(hit, index, out)
        return out

    def density_at(self, values: FloatArray) -> FloatArray:
        r"""The density against Lebesgue plus counting measure, at one value per row.

        Parameters
        ----------
        values : ndarray
            ``(n,)`` doses, one per row.

        Returns
        -------
        ndarray
            ``(n,)`` :math:`p_k(h_i)` at an atom and :math:`(1 - \sum_k p_k) f(a_i \mid h_i)`
            elsewhere.
        """
        v = np.asarray(values, dtype=float).reshape(-1)
        if v.size != self.n:
            raise ValueError(f"density_at needs one value per row: got {v.size} for {self.n} rows")
        index = self.atom_of(v)
        p = np.asarray(self.atom_probabilities, dtype=float)
        if self.continuous is None:
            elsewhere = np.zeros(v.size)
        else:
            elsewhere = self._continuous_share() * self.continuous.density_at(v)
        at_atom = p[np.arange(v.size), np.maximum(index, 0)] if p.shape[1] else np.zeros(v.size)
        return np.asarray(np.where(index >= 0, at_atom, elsewhere), dtype=float)

    def mass_between(self, lower: FloatArray, upper: FloatArray) -> FloatArray:
        r"""The probability that the dose has no atom and lies in ``[lower, upper]``, per row.

        :math:`(1 - \sum_k p_k(h_i)) \int_{l_i}^{u_i} f(s \mid h_i)\,ds`, with the integral
        of the continuous part in closed form (:meth:`ConditionalDensity.mass_between`).

        Parameters
        ----------
        lower : ndarray
            ``(n,)`` lower end per row.
        upper : ndarray
            ``(n,)`` upper end per row.

        Returns
        -------
        ndarray
            ``(n,)`` probability per row.
        """
        if self.continuous is None:
            return np.zeros(self.n)
        mass = self.continuous.mass_between(lower, upper)
        return np.asarray(self._continuous_share() * mass, dtype=float)

    def subset(self, index: Any) -> MixedDensity:
        """The same law on a row subset.

        Parameters
        ----------
        index : array_like
            Row positions or a boolean mask.

        Returns
        -------
        MixedDensity
            The same law over the selected rows.
        """
        idx = np.asarray(index)
        if idx.dtype == bool:
            idx = np.flatnonzero(idx)
        return MixedDensity(
            self.atoms,
            np.asarray(self.atom_probabilities)[idx],
            None if self.continuous is None else self.continuous.subset(idx),
        )


# ------------------------------------------------------------------- fitting


#: A hazard learner that sets ``bin_design = "index"`` reads only the bin index, so the
#: pooled design omits the indicator block.  The block has ``K - 1`` columns over about
#: ``n K / 2`` records, which is most of the memory of a fit at a large bin count.
INDEX_ONLY = "index"


def _index_only(learner: Any) -> bool:
    return getattr(learner, "bin_design", None) == INDEX_ONLY


#: The largest nonzero count of a sparse hazard design: liblinear takes 32-bit indices only.
_SPARSE_NNZ_LIMIT = 2**31 - 1


def _sparse_route(learner: Any, records: int, n_covariates: int, n_hazards: int) -> bool:
    """Whether the pooled hazard design is passed as a CSR matrix rather than dense (X106 D1b).

    Only scikit-learn's own ``LogisticRegression`` with the ``liblinear`` solver, which turns
    a dense design into its nonzeros before it fits, so the two inputs give the same model
    bit for bit.  Every other learner, a subclass included, gets the dense design.  A design
    whose nonzeros could pass 32-bit indexing stays dense too, and so does one whose sparse
    build counts no fewer bytes than the dense table (few bins: :func:`_record_columns`).
    """
    from sklearn.linear_model import LogisticRegression

    return (
        type(learner) is LogisticRegression
        and getattr(learner, "solver", None) == "liblinear"
        and not _index_only(learner)
        and records * (n_covariates + 2) <= _SPARSE_NNZ_LIMIT
        and _record_columns(n_covariates, n_hazards, False, True)
        < _record_columns(n_covariates, n_hazards, False, False)
    )


def _record_columns(n_covariates: int, n_hazards: int, index_only: bool, sparse: bool) -> int:
    """Eight-byte columns per record a guard counts: the dense width, or the sparse build over 8.

    A sparse record holds at most the covariates, the bin index and one indicator, each as an
    8-byte value and a 4-byte column index, plus its 4-byte row pointer.  The build beside the
    CSR arrays holds 8-byte record vectors (unit, bin, target, and one column's chosen rows,
    units and positions at a time, ten in all with their copies) and a one-byte mask per
    covariate: ``p + 84`` bytes a record.  Measured CSR build peaks came to 0.85 to 0.94 of
    the count (tracemalloc, 1 to 20 covariates, 12 to 200 bins).
    """
    if sparse:
        return -(-((n_covariates + 2) * 12 + 4 + n_covariates + 84) // 8)
    return n_covariates + _bin_block(np.zeros(1, dtype=np.int64), n_hazards, index_only).shape[1]


def _long_sparse(covariates: FloatArray, rows: IntArray, index: IntArray, n_hazards: int) -> Any:
    """The pooled hazard design of :func:`_long_expansion` as CSR, built without a dense table.

    Each record's nonzeros are its unit's nonzero covariates, then the bin index and its
    indicator when the bin is not the first, in column order: the entries liblinear reads
    from the dense design.
    """
    from scipy import sparse

    p = covariates.shape[1]
    nonzero = covariates != 0.0
    before = np.cumsum(nonzero, axis=1) - nonzero
    counts = nonzero.sum(axis=1)[rows] + 2 * (index > 0)
    indptr = np.zeros(rows.size + 1, dtype=np.int32)
    np.cumsum(counts, out=indptr[1:])
    del counts
    nnz = int(indptr[-1])
    data = np.empty(nnz, dtype=float)
    indices = np.empty(nnz, dtype=np.int32)
    for j in range(p):
        chosen = np.flatnonzero(nonzero[rows, j])
        unit = rows[chosen]
        at = indptr[chosen] + before[unit, j]
        data[at] = covariates[unit, j]
        indices[at] = j
    del before
    later = np.flatnonzero(index > 0)
    at = indptr[later] + nonzero[rows[later]].sum(axis=1)
    data[at] = index[later]
    indices[at] = p
    data[at + 1] = 1.0
    indices[at + 1] = p + index[later]
    width = p + n_hazards
    return sparse.csr_matrix((data, indices, indptr), shape=(rows.size, width))


def _bin_block(index: IntArray, n_hazards: int, index_only: bool = False) -> FloatArray:
    """How the bin a record belongs to enters the pooled hazard design.

    Two representations of the same integer, side by side, because the two kinds of
    candidate estimators need different ones:

    - **drop-first indicators**, so a model linear in its design gets a *free* baseline
      hazard -- one coefficient per bin, unconstrained.  This is the discrete-time hazard
      model's nonparametric baseline, and without it a logistic regression would force the
      log-odds of the hazard to be linear in the bin index, which is a very particular
      density family rather than a mild approximation.  The drop-first convention is the
      one :meth:`~cleverly.data.CausalData.treatment_block` already uses, for the same
      full-rank reason.
    - **the index itself**, so a tree can split on it and so any learner can form an
      interaction between the bin and ``W``.  Without it, indicators alone would let a
      linear model shift the whole baseline by ``W`` but never change its *shape* with
      ``W`` -- a proportional-hazards restriction on the density that nothing here needs.
    """
    if index_only:
        return index.astype(float).reshape(-1, 1)
    indicators = (index.reshape(-1, 1) == np.arange(1, n_hazards).reshape(1, -1)).astype(float)
    return np.column_stack([index.astype(float), indicators])


_FILL_ELEMENTS = 1 << 22
"""Most entries of the hazard table one fill block writes (32 MB of float64).

A record wider than this is written one record a block.
"""


def _fill_records(p: int, width: int) -> int:
    """Records per fill block of a hazard table with ``p + width`` columns."""
    return max(1, _FILL_ELEMENTS // (p + width))


def _long_expansion(
    covariates: FloatArray,
    bins: IntArray,
    n_hazards: int,
    index_only: bool = False,
    sparse: bool = False,
) -> tuple[Any, FloatArray, IntArray]:
    """The ``(unit, bin)`` records a pooled hazard model is fit on.

    Unit ``i`` contributes one record per bin ``b <= min(b_i, n_hazards - 1)``: it was "at
    risk" in each of them and "stopped" only in its own.  The bin joins the design through
    :func:`_bin_block`, which is what lets a single pooled model carry a different hazard
    per bin.

    Returns the design, the 0/1 target, and the originating row of each record -- the last
    so weights and cluster codes can be lifted to the long table without being recomputed.
    With ``sparse`` the design is the same matrix as CSR (:func:`_long_sparse`).
    """
    counts = np.minimum(bins, n_hazards - 1) + 1
    rows = np.repeat(np.arange(bins.size, dtype=np.int64), counts)
    offsets = np.repeat(np.cumsum(counts) - counts, counts)
    index = np.arange(rows.size, dtype=np.int64) - offsets
    del offsets
    if sparse:
        if index_only:
            raise ValueError("the sparse hazard design carries the indicator block")
        target = (index == bins[rows]).astype(float)
        return _long_sparse(covariates, rows, index, n_hazards), target, rows
    # The design is filled in place, a block of records at a time, rather than stacked from
    # whole blocks: the table is most of a fit's memory, and stacking held it twice.  Each
    # block writes each record's entries contiguously; a column-by-column fill writes with a
    # stride of the table's width and is several times slower.  A block's covariates are one
    # block-sized temporary (at most ``_FILL_ELEMENTS`` entries, unless one record is wider).
    # Every entry is the value ``np.column_stack([covariates[rows], _bin_block(index, ...)])``
    # gives, in C order.
    p = covariates.shape[1]
    width = 1 if index_only else n_hazards
    design = np.empty((rows.size, p + width), dtype=np.result_type(covariates, float))
    step = _fill_records(p, width)
    levels = np.arange(1, width, dtype=np.int64)
    for start in range(0, rows.size, step):
        stop = min(start + step, rows.size)
        block = index[start:stop]
        design[start:stop, :p] = covariates[rows[start:stop]]
        design[start:stop, p] = block
        design[start:stop, p + 1 :] = block[:, None] == levels
    target = (index == bins[rows]).astype(float)
    return design, target, rows


def _hazard_matrix(
    model: Learner, covariates: FloatArray, n_hazards: int, index_only: bool = False
) -> FloatArray:
    """``(n, n_hazards)`` predicted hazards, one column per bin the model covers.

    A model fitted without the table (``hazards_fitted_``, :func:`fit_hazard_learner`) gives
    them from the covariates alone.
    """
    if getattr(model, "hazards_fitted_", False):
        hazards = np.array(model.predict_hazards(covariates), dtype=float, copy=None)
        # Clipped in place: the hazards are a fresh array, and a copy would hold them twice.
        return np.clip(hazards, _HAZARD_EPS, 1.0 - _HAZARD_EPS, out=hazards)
    n = covariates.shape[0]
    columns = [
        predict_mean(
            model,
            np.column_stack(
                [covariates, _bin_block(np.full(n, b, dtype=np.int64), n_hazards, index_only)]
            ),
            "classification",
        )
        for b in range(n_hazards)
    ]
    return np.clip(np.column_stack(columns), _HAZARD_EPS, 1.0 - _HAZARD_EPS)


def _probabilities_from_hazards(hazards: FloatArray) -> FloatArray:
    """Turn ``(n, B-1)`` hazards into ``(n, B)`` bin probabilities, in log space.

    The last bin needs no hazard: a unit that survived every earlier bin is in it with
    probability one, which is what makes the rows sum to one *exactly* rather than to
    within a tolerance.

    The product runs through ``log1p`` rather than ``cumprod`` because a saturated
    classifier gives hazards at the clip boundary, and a cumulative product of a few
    hundred of those underflows to zero -- after which dividing by a bin width raises the
    ``RuntimeWarning`` that this project's pytest configuration turns into a failure.
    """
    log_survival = np.cumsum(np.log1p(-hazards), axis=1)
    leading = np.log(hazards)
    leading[:, 1:] += log_survival[:, :-1]
    return np.asarray(
        np.exp(np.column_stack([leading, log_survival[:, -1]])),
        dtype=float,
    )


def _blocked_probabilities(
    model: Learner, covariates: FloatArray, n_hazards: int, out: FloatArray | None = None
) -> FloatArray:
    """The bin probabilities of a table-free hazard model, a block of rows at a time.

    Every step is row-wise, so the blocks give the values one call gives, without its
    ``(n, B)`` temporaries: the hazards and the log-survival steps of :data:`_BLOCK_ENTRIES`
    entries at a time.
    """
    n = covariates.shape[0]
    result = np.empty((n, n_hazards + 1), dtype=float) if out is None else out
    step = max(1, _BLOCK_ENTRIES // (n_hazards + 1))
    for start in range(0, n, step):
        stop = min(start + step, n)
        result[start:stop] = _probabilities_from_hazards(
            _hazard_matrix(model, covariates[start:stop], n_hazards)
        )
    return result


class DesignRows(Protocol):
    """A conditioning design built on demand, a block of rows at a time.

    A counterfactual design differs from the fitted one in a few columns.  Building it for
    one fold's held-out rows only, from the columns it changes, keeps no ``(n, p)`` array
    per design (:mod:`~cleverly.interventions.joint_density`).
    """

    @property
    def nbytes(self) -> int:
        """Bytes the object holds besides the fitted design."""
        ...

    def __call__(self, index: IntArray, fitted: FloatArray) -> FloatArray:
        """The design at rows ``index``, given ``fitted``, the fitted design at those rows."""
        ...


#: Out-of-fold densities at further conditioning designs: by key, ``(design, values)`` or
#: ``(design, values, support)``, with ``design`` the ``(n, p)`` covariates the density
#: conditions on, or a :class:`DesignRows` that builds them, and ``values`` the ``(n,)`` or
#: ``(n, m)`` doses it is evaluated at.  ``values`` may instead be an interval request
#: ``(lower, upper)`` of two such arrays, which returns the mean density over each interval.
#: ``support`` is the declared ``(lower, upper)`` on each row of that design.
PredictDesigns = Mapping[Hashable, tuple[Any, ...]]


@dataclass(frozen=True)
class _Grid:
    """The bins of one density fit, read from the rows it is fitted on.

    ``core`` is the core count of a grid the fit built itself and ``None`` for explicit
    edges.  ``values`` are the doses the grid was read from, for the refusal's advice.
    """

    edges: FloatArray
    bins: IntArray
    n_total: int
    n_hazards: int
    occupied: BoolArray
    core: int | None = None
    values: FloatArray | None = None
    realized_core: int | None = None


def _grid(
    treatment: FloatArray,
    mask: BoolArray | None,
    n_bins: int | None,
    edges: Sequence[float] | None,
    name: str | None,
    occupied: BoolArray | None = None,
) -> _Grid:
    """The edges, the occupancy and each row's bin, with the default and the edges checked.

    ``occupied`` travels with explicit ``edges``: a caller that reads its edges from another
    sample passes that sample's occupancy beside them.  Without it the occupancy is read
    from the rows the grid is read from.
    """
    grid_values = treatment if mask is None else treatment[mask]
    if occupied is not None and edges is None:
        raise TypeError("occupied= travels with edges=; pass both or neither")
    core = realized_core = None
    if edges is None:
        core = default_density_bins(grid_values.size) if n_bins is None else n_bins
        builder = bin_edges
        if builder is _STANDARD_BIN_EDGES:
            grid, realized_core = _refined_grid(grid_values, core, name)
        else:
            # The final edges alone cannot distinguish core bins from refinements.
            grid = builder(grid_values, core, name=name)
    else:
        grid = np.asarray(edges, dtype=float)
    if grid.ndim != 1 or grid.size < 3 or np.any(np.diff(grid) <= 0.0):
        raise DataError("edges= must be a strictly increasing sequence of at least 3 values")
    n_total = int(grid.size - 1)
    bins = np.clip(np.digitize(treatment, grid) - 1, 0, n_total - 1).astype(np.int64)
    mask_bins = (
        bin_occupancy(grid_values, grid)
        if occupied is None
        else np.asarray(occupied, dtype=bool).reshape(-1)
    )
    if mask_bins.shape != (n_total,):
        raise ValueError(f"occupied= needs one entry per bin ({n_total}); got {mask_bins.shape}")
    return _Grid(grid, bins, n_total, n_total - 1, mask_bins, core, grid_values, realized_core)


def _table_at(
    learner: Learner,
    n_covariates: int,
    grid: _Grid,
    name: str | None,
    train: FloatArray | None = None,
) -> Callable[[int], int] | None:
    """The bytes of the hazard table at another core count, on that count's refined grid."""
    if grid.core is None or grid.values is None:
        return None
    values = grid.values
    training = values if train is None else train
    index_only = _index_only(learner)
    free = is_table_free(learner)

    def table(k: int) -> int:
        edges = bin_edges(values, k, name=name)
        b = edges.size - 1
        if free:
            return _table_free_density(
                training.size, n_covariates, b, covariate_copies(learner), grid.bins.size
            )
        bins = np.clip(np.digitize(training, edges) - 1, 0, b - 1)
        records = int(np.sum(np.minimum(bins, b - 2) + 1))
        sparse = _sparse_route(learner, records, n_covariates, b - 1)
        return records * _record_columns(n_covariates, b - 1, index_only, sparse) * 8

    return table


def _table_size(
    learner: Learner, n_covariates: int, grid: _Grid, mask: BoolArray | None
) -> tuple[int, int, int]:
    """``(records, columns, rows)`` of the pooled hazard table over the fitted rows."""
    index_only = _index_only(learner)
    fitted_bins = grid.bins if mask is None else grid.bins[mask]
    records = int(np.sum(np.minimum(fitted_bins, grid.n_hazards - 1) + 1))
    sparse = _sparse_route(learner, records, n_covariates, grid.n_hazards)
    columns = _record_columns(n_covariates, grid.n_hazards, index_only, sparse)
    return records, columns, int(fitted_bins.size)


def density_fit_memory(
    learner: Learner,
    treatment: FloatArray,
    draws: Sequence[Folds],
    n_covariates: int,
    *,
    n_bins: int | None = None,
    mask: BoolArray | None = None,
    clustered: bool = False,
    name: str | None = None,
) -> tuple[int, int, int]:
    """What a binned density fit holds, for the point memory guard (X142 part 3).

    Reads the grid :func:`fit_conditional_density` reads, from the observed doses only: it
    draws no random number, fits no learner and warns of nothing.

    - ``mechanism``: the largest fold fit over every draw, on that fold's training rows
      with ``mask`` applied as the fit applies it: the hazard table (the CSR build on the
      sparse route), the record vectors the fit holds beside it (target, source, weight and
      units, and groups with clusters), the covariate gather the table is filled from, one
      fill block's covariates, and the fit's output bin probabilities, ``(n, n_total)``,
      allocated before the fold loop (counted in every fold's term, so ``k`` concurrent
      folds count it ``k`` times where it is held once).
    - ``reading``: the knot reading of :meth:`ConditionalDensity.integrated`, which runs once
      after the fold loop over every row: about 30 block-sized temporaries of at most
      ``_BLOCK_ENTRIES`` entries.
    - ``kept``: what one draw's density keeps through the later phases: its bin probabilities
      and the reading's knot values, secants and links, ``3 n B`` doubles.

    A table-free hazard learner (:class:`~cleverly.learners.PooledHazardLogistic`) builds no
    table: its ``mechanism`` term is :func:`~cleverly.learners.pooled_hazard.table_free_bytes`
    of the fold's rows, and the output bin probabilities.

    Parameters
    ----------
    learner : Learner
        The resolved treatment learner.
    treatment : ndarray
        ``(n,)`` observed dose.
    draws : sequence of Folds
        Every outer draw's split.
    n_covariates : int
        The columns of the design the density conditions on.
    n_bins : int or None
        The core bin count, as the fit takes it.
    mask : ndarray or None
        The rows that hold a dose.
    clustered : bool
        Whether the fit carries cluster codes, one more record vector.
    name : str or None
        The dose's name, for the grid's refusals.

    Returns
    -------
    tuple of int
        ``(mechanism, reading, kept)`` in bytes.
    """
    a = np.asarray(treatment, dtype=float).reshape(-1)
    grid = _grid(a, mask, n_bins, None, name)
    index_only = _index_only(learner)
    free = is_table_free(learner)
    total = grid.n_total
    per_record = 4 + int(clustered)
    mechanism = 0
    for folds in draws:
        splits = [np.arange(a.size, dtype=np.int64)] if folds.is_single else [t for t, _ in folds]
        for rows in splits:
            if mask is not None:
                rows = rows[mask[rows]]
            if free:
                mechanism = max(
                    mechanism,
                    _table_free_fold(
                        rows.size, a.size, folds, n_covariates, grid, covariate_copies(learner)
                    ),
                )
                continue
            records = int(np.sum(np.minimum(grid.bins[rows], grid.n_hazards - 1) + 1))
            sparse = _sparse_route(learner, records, n_covariates, grid.n_hazards)
            columns = _record_columns(n_covariates, grid.n_hazards, index_only, sparse)
            width = 1 if index_only else grid.n_hazards
            block = n_covariates * min(records, _fill_records(n_covariates, width))
            fit = 8 * (
                records * columns
                + per_record * records
                + rows.size * n_covariates
                + (0 if sparse else block)
                + a.size * total
            )
            mechanism = max(mechanism, fit)
    reading = 30 * 8 * min(a.size * total, _BLOCK_ENTRIES)
    kept = 3 * 8 * a.size * total
    return mechanism, reading, kept


#: ``(rows, B)`` arrays one block of a table-free prediction holds: the hazards, the
#: log-survival steps and the bin probabilities (:func:`_blocked_probabilities`).
_PREDICTION_PER_BIN = 6


def _table_free_density(
    n: int, n_covariates: int, n_bins: int, gathers: int, allocated: int | None = None
) -> int:
    """A table-free density fit on ``n`` rows with ``n_bins`` bins, for the density's refusal.

    The fit (:func:`~cleverly.learners.pooled_hazard.table_free_bytes`) or the blocked
    prediction, whichever is larger, beside the ``(n, B)`` output probabilities.
    """
    total = n if allocated is None else allocated
    block = _PREDICTION_PER_BIN * min(total * n_bins, _BLOCK_ENTRIES)
    fit = table_free_bytes(n, n_covariates, n_bins - 1, gathers=gathers)
    return max(fit, 8 * block) + 8 * total * n_bins


def _table_free_fold(
    train: int, n: int, folds: Folds, n_covariates: int, grid: _Grid, gathers: int = 1
) -> int:
    """A table-free fold's peak: its fit or its prediction, beside the output probabilities.

    The prediction runs a block of rows at a time (:func:`_blocked_probabilities`), about
    :data:`_PREDICTION_PER_BIN` arrays of :data:`_BLOCK_ENTRIES` entries. A cross-fitted fold
    also gathers its held-out rows' covariates and returns their ``(rows, B)`` probabilities,
    and the density holds every fold's until they are written to the output. Measured peaks up
    to the density's reading (``tracemalloc``, 20,000 to 100,000 rows, 2 to 100 covariates, 20
    to 177 bins, one to three folds) came to 0.82 to 0.96 of the term.
    """
    total = grid.n_total
    block = _PREDICTION_PER_BIN * min(n * total, _BLOCK_ENTRIES)
    if folds.is_single:
        predict = block
    else:
        test = max(int(np.size(t)) for _, t in folds)
        predict = test * (n_covariates + total) + n * total + block
    fit = table_free_bytes(train, n_covariates, grid.n_hazards, gathers=gathers)
    return max(fit, 8 * predict) + 8 * n * total


def _concurrent_folds(folds: Folds, n_jobs: int) -> int:
    """How many fold fits hold a long table at once: one, or the parallel workers."""
    if folds.is_single:
        return 1
    # joblib's count: -1 is every core, as the point guard reads it.
    return max(1, min(int(effective_n_jobs(resolve_n_jobs(n_jobs))), folds.n_folds))


@dataclass(frozen=True)
class PredictionMemory:
    """What one density's counterfactual predictions hold beside its long table.

    Parameters
    ----------
    held : int
        Bytes the calling process holds while the density is fitted: the stored columns
        of every design, the values, and the predictions, counted twice when the fold
        results arrive at once.
    shipped : int
        Bytes each parallel worker receives a copy of: the stored columns and the values.
    rows : int
        Bytes one fold builds at once to predict one design: its held-out rows of the
        design, of the hazards and of the bin probabilities.
    kept : int
        Bytes the predictions keep after the fit, which later components see as held.
    """

    held: int = 0
    shipped: int = 0
    rows: int = 0
    kept: int = 0

    def peak(self, concurrent: int) -> int:
        """The bytes beside the tables when ``concurrent`` fold fits run at once.

        Parameters
        ----------
        concurrent : int
            The fold fits that run at once.

        Returns
        -------
        int
            The peak.
        """
        copies = concurrent * self.shipped if concurrent > 1 else 0
        return self.held + copies + concurrent * self.rows


def preflight_conditional_densities(
    learner: Learner,
    components: Sequence[tuple[int, FloatArray]],
    folds: Folds,
    *,
    n_bins: int | None = None,
    fit_mask: Any = None,
    component_masks: Sequence[tuple[BoolArray, BoolArray]] = (),
    n_jobs: int = 1,
    names: Sequence[str | None] = (),
    predictions: Sequence[PredictionMemory] = (),
) -> None:
    """Refuse a set of densities that one node fits in turn, before the first is fitted.

    A vector node fits one density per continuous component, one after another.  Each fit's
    long table is freed before the next one is built, and each fit keeps its ``(n, B)`` bin
    probabilities.  The peak at component ``k`` is therefore the bin probabilities of the
    components before it plus the table of component ``k`` times the fold fits that run at
    once.  This checks that peak for every component before any learner runs, so a node never
    fits its first density and then refuses its second.

    Parameters
    ----------
    learner : Learner
        The hazard learner.
    components : sequence of tuple
        ``(n_covariates, dose)`` per component, in fit order.
    folds : Folds
        The outer split.
    n_bins : int or None
        The bin count, or ``None`` for the default.
    component_masks : sequence of pairs of ndarray
        Grid and training masks for each dose, overriding the shared mask.
    fit_mask : array_like or None
        The rows each density is fitted on.
    n_jobs : int
        Parallel workers across the folds.
    names : sequence of str or None
        The component names, for the refusals.
    predictions : sequence of PredictionMemory
        What each component's counterfactual predictions hold, in fit order; missing
        entries hold nothing.  The peak at component ``k`` adds its own
        :meth:`PredictionMemory.peak` and the predictions the earlier components kept.

    Raises
    ------
    MethodConfigurationError
        If a component's peak exceeds the available memory.
    """
    mask = None if fit_mask is None else np.asarray(fit_mask, dtype=bool).reshape(-1)
    concurrent = _concurrent_folds(folds, n_jobs)
    retained = 0
    labels = list(names) + [None] * (len(components) - len(names))
    costs = list(predictions) + [PredictionMemory()] * (len(components) - len(predictions))
    for i, ((n_covariates, dose), name, cost) in enumerate(
        zip(components, labels, costs, strict=True)
    ):
        a = np.asarray(dose, dtype=float).reshape(-1)
        owner, train = component_masks[i] if component_masks else (mask, mask)
        grid = _grid(a, owner, n_bins, None, name)
        records, columns, rows = _table_size(learner, n_covariates, grid, train)
        _refuse_unaffordable(
            records,
            columns,
            rows,
            grid.n_total,
            n_covariates,
            _index_only(learner),
            concurrent=concurrent,
            retained=retained,
            designs=cost.peak(concurrent),
            table_at=_table_at(
                learner, n_covariates, grid, name, None if train is None else a[train]
            ),
            core=grid.core,
            table_free=is_table_free(learner),
            allocated=a.size,
            gathers=covariate_copies(learner),
        )
        retained += a.size * grid.n_total * 8 + cost.kept


def _density_checks(
    learner: Learner,
    n_covariates: int,
    treatment: FloatArray,
    folds: Folds,
    *,
    n_bins: int | None,
    edges: Sequence[float] | None,
    mask: BoolArray | None,
    name: str | None,
    n_jobs: int,
    retained: int,
    occupied: BoolArray | None = None,
) -> _Grid:
    """The bins of a density fit and its memory refusal, which precede its first learner.

    :func:`fit_conditional_density` and :func:`plan_conditional_density` both call it, so a
    preview raises what the fit raises before it builds a table.
    """
    grid = _grid(treatment, mask, n_bins, edges, name, occupied)
    records, columns, rows_fitted = _table_size(learner, n_covariates, grid, mask)
    _refuse_unaffordable(
        records,
        columns,
        rows_fitted,
        grid.n_total,
        n_covariates,
        _index_only(learner),
        concurrent=_concurrent_folds(folds, n_jobs),
        retained=retained,
        table_at=_table_at(learner, n_covariates, grid, name),
        core=grid.core,
        table_free=is_table_free(learner),
        allocated=treatment.size,
        gathers=covariate_copies(learner),
    )
    return grid


def _lookup(
    probabilities: FloatArray,
    edges: FloatArray,
    occupied: BoolArray,
    support: tuple[FloatArray, FloatArray] | None,
    values: FloatArray,
) -> FloatArray:
    """The reading of each row's bin probabilities at its ``(m,)`` values: ``(rows, m)``.

    The same reading as :meth:`ConditionalDensity.density_at`, for bin probabilities that
    are not kept, such as a fold's predictions at a counterfactual design.
    """
    p = np.asarray(probabilities, dtype=float)
    lower, upper = (None, None) if support is None else support
    knots = _knots_by_block(p, edges, occupied, lower, upper)
    return _read(knots, np.asarray(values, dtype=float).reshape(p.shape[0], -1))


def _lookup_mean(
    probabilities: FloatArray,
    edges: FloatArray,
    occupied: BoolArray,
    support: tuple[FloatArray, FloatArray] | None,
    lower: FloatArray,
    upper: FloatArray,
) -> FloatArray:
    """The mean of the reading over each row's ``(m,)`` intervals: ``(rows, m)``.

    ``mean * (upper - lower)`` is the closed-form integral of :func:`_lookup` over the
    interval.  A zero-length interval reads the density at its point.
    """
    p = np.asarray(probabilities, dtype=float)
    lo_support, hi_support = (None, None) if support is None else support
    knots = _knots_by_block(p, edges, occupied, lo_support, hi_support)
    lo = np.asarray(lower, dtype=float).reshape(p.shape[0], -1)
    hi = np.asarray(upper, dtype=float).reshape(p.shape[0], -1)
    out = np.zeros(lo.shape)
    point = _read(knots, lo)
    for j in range(lo.shape[1]):
        length = hi[:, j] - lo[:, j]
        mass = _mass(knots, lo[:, j], hi[:, j])
        safe = np.where(length > 0.0, length, 1.0)
        out[:, j] = np.where(length > 0.0, mass / safe, point[:, j])
    return out


@dataclass(frozen=True)
class _Request:
    """One entry of ``predict_designs``: a design, its values or interval, its support."""

    design: Any
    values: list[FloatArray]
    support: tuple[FloatArray, FloatArray] | None


@overload
def fit_conditional_density(
    learner: Learner,
    covariates: FloatArray,
    treatment: FloatArray,
    weights: FloatArray,
    folds: Folds,
    *,
    n_bins: int | None = ...,
    edges: Sequence[float] | None = ...,
    occupied: BoolArray | None = ...,
    support: tuple[FloatArray, FloatArray] | None = ...,
    groups: IntArray | None = ...,
    n_jobs: int = ...,
    fit_mask: Any = ...,
    name: str | None = ...,
    retained: int = ...,
    predict_designs: None = ...,
) -> tuple[ConditionalDensity, DensityDiagnostics]: ...


@overload
def fit_conditional_density(
    learner: Learner,
    covariates: FloatArray,
    treatment: FloatArray,
    weights: FloatArray,
    folds: Folds,
    *,
    n_bins: int | None = ...,
    edges: Sequence[float] | None = ...,
    occupied: BoolArray | None = ...,
    support: tuple[FloatArray, FloatArray] | None = ...,
    groups: IntArray | None = ...,
    n_jobs: int = ...,
    fit_mask: Any = ...,
    name: str | None = ...,
    retained: int = ...,
    predict_designs: PredictDesigns,
) -> tuple[ConditionalDensity, DensityDiagnostics, dict[Hashable, FloatArray]]: ...


def fit_conditional_density(
    learner: Learner,
    covariates: FloatArray,
    treatment: FloatArray,
    weights: FloatArray,
    folds: Folds,
    *,
    n_bins: int | None = None,
    edges: Sequence[float] | None = None,
    occupied: BoolArray | None = None,
    support: tuple[FloatArray, FloatArray] | None = None,
    groups: IntArray | None = None,
    n_jobs: int = 1,
    fit_mask: Any = None,
    name: str | None = None,
    retained: int = 0,
    predict_designs: PredictDesigns | None = None,
) -> (
    tuple[ConditionalDensity, DensityDiagnostics]
    | tuple[ConditionalDensity, DensityDiagnostics, dict[Hashable, FloatArray]]
):
    """Cross-fit :math:`g(a \\mid W)` and return it evaluated at every row.

    The fold loop is deliberately *not* :func:`cross_fit_predictions`.  That helper's
    contract is ``n`` rows in, ``n`` predictions out; a hazard model trains on a long
    expansion of :math:`\\sum_i (b_i + 1)` records and produces an ``(n, B)`` matrix, so
    bending the shared helper would put two orthogonal modes on one function.  What is
    shared is what matters: the same :class:`~cleverly.learners.Folds`, so a row's density
    and its outcome regression come from the same split, and
    :func:`~cleverly.learners.fit_learner`, so weights, cluster codes and screening
    pipelines route exactly as they do for every other nuisance.

    ``fit_mask`` restricts the rows a fold trains on, and the rows the bin edges are read
    from, to the rows that hold a dose: a longitudinal node is fitted on the units still in
    the study before it. Only positive-weight rows in the selection enter the grid and
    training. With ``None``, all positive-weight rows qualify. Predictions cover every row.

    ``edges=`` fixes the grid.  ``occupied=`` travels with it: a caller that reads the edges
    from another sample passes that sample's :func:`bin_occupancy` beside them, so that a
    density fitted on a subset breaks its segments at the same bins as the density fitted
    on every row.  ``edges=`` alone takes the occupancy of the rows the fit reads the grid
    from; ``occupied=`` without ``edges=`` is a :class:`TypeError`.

    ``support=`` is the declared support ``(lower, upper)`` on each row of ``covariates``.
    The hazard fit does not read it.  The returned density reads each row over its support
    (the module docstring), and is zero outside it.

    ``predict_designs`` evaluates the density at further conditioning designs, by key: each
    entry is ``(design, values)`` or ``(design, values, support)``, and the result holds the
    density at ``values`` given ``design``, one value per entry of ``values``, read with
    that design's declared support when it carries one.  ``values`` may also be an interval
    request ``(lower, upper)`` of two arrays of one shape; the result then holds the mean
    density over each interval, whose product with the interval's length is the exact
    integral of the reading.  Row ``i`` of every design is predicted by
    the model of the fold that held row ``i`` out, as
    :func:`~cleverly.estimators._nuisance.cross_fit_predictions` predicts its designs.  Only
    these values are kept, not the bin probabilities at each design.  The density of a
    vector treatment reads a component's density at counterfactual values of the components
    it conditions on, which is what this is for.  With ``predict_designs`` the function
    returns the predictions as a third element.

    Before any fold allocates its long table, the fit counts the records of the table over
    every fitted row and raises :class:`~cleverly.exceptions.MethodConfigurationError` when
    the table, times the fold fits that run at once, plus ``retained`` bytes the caller
    already holds, exceeds the available memory.  The message gives the size and a bin count
    that fits.  A fold trains on a subset of those rows, so the count bounds every fold.
    """
    w = np.asarray(covariates, dtype=float)
    a = np.asarray(treatment, dtype=float).reshape(-1)
    sample_weight = np.asarray(weights, dtype=float).reshape(-1)
    mask = None if fit_mask is None else np.asarray(fit_mask, dtype=bool).reshape(-1)
    mask = positive_rows(sample_weight, mask)
    grid = _density_checks(
        learner,
        w.shape[1],
        a,
        folds,
        n_bins=n_bins,
        edges=edges,
        mask=mask,
        name=name,
        n_jobs=n_jobs,
        retained=retained,
        occupied=occupied,
    )
    n_total, n_hazards, bins = grid.n_total, grid.n_hazards, grid.bins
    index_only = _index_only(learner)
    declared = _check_support(support, a.size)
    designs: dict[Hashable, _Request] = {}
    for key, entry in ({} if predict_designs is None else dict(predict_designs)).items():
        design, values = entry[0], entry[1]
        bounds = _check_support(entry[2] if len(entry) > 2 else None, a.size)
        interval = isinstance(values, tuple)
        shape = (
            (a.size, design(np.zeros(1, dtype=np.int64), w[:1]).shape[1])
            if callable(design) and a.size
            else np.asarray(design).shape
        )
        if shape != (a.size, w.shape[1]):
            raise ValueError(
                f"predict design {key!r} has shape {shape}; the density "
                f"conditions on {(a.size, w.shape[1])}"
            )
        parts = [np.asarray(v, dtype=float) for v in (values if interval else (values,))]
        if any(part.shape[0] != a.size for part in parts) or (
            interval and (len(parts) != 2 or parts[0].shape != parts[1].shape)
        ):
            raise ValueError(f"predict design {key!r} needs one row of values per unit")
        designs[key] = _Request(design, parts, bounds)

    table_free = is_table_free(learner)

    def fit_on(rows: IntArray) -> Learner:
        if mask is not None:
            rows = rows[mask[rows]]
        if table_free:
            # The same pooled logistic model, fitted from the units without the table.
            return fit_hazard_learner(
                learner,
                w[rows],
                bins[rows],
                n_hazards,
                sample_weight[rows],
                units=rows,
                groups=None if groups is None else np.asarray(groups)[rows],
            )
        records = int(np.sum(np.minimum(bins[rows], n_hazards - 1) + 1))
        sparse = _sparse_route(learner, records, w.shape[1], n_hazards)
        design, target, source = _long_expansion(w[rows], bins[rows], n_hazards, index_only, sparse)
        return fit_learner(
            # A screened treatment learner keeps its training units' covariates and every
            # bin column; the covariates lead the hazard design.
            learner_for_rows(learner, rows, design.shape[1]),
            design,
            target,
            sample_weight[rows][source],
            groups=None if groups is None else np.asarray(groups)[rows][source],
            # The row of each record: a share refit thins whole rows, not records.
            units=rows[source],
            warn_unweighted=False,
        )

    def predicted_at(model: Learner, test: IntArray) -> dict[Hashable, FloatArray]:
        out = {}
        for key, request in designs.items():
            design = request.design
            held_out = (
                np.asarray(design(test, w[test]), dtype=float)
                if callable(design)
                else np.asarray(design, dtype=float)[test]
            )
            probabilities = (
                _blocked_probabilities(model, held_out, n_hazards)
                if table_free
                else _probabilities_from_hazards(
                    _hazard_matrix(model, held_out, n_hazards, index_only)
                )
            )
            bounds = (
                None
                if request.support is None
                else (request.support[0][test], request.support[1][test])
            )
            if len(request.values) == 2:
                out[key] = _lookup_mean(
                    probabilities,
                    grid.edges,
                    grid.occupied,
                    bounds,
                    request.values[0][test],
                    request.values[1][test],
                )
            else:
                out[key] = _lookup(
                    probabilities, grid.edges, grid.occupied, bounds, request.values[0][test]
                )
        return out

    probabilities = np.empty((a.size, n_total), dtype=float)
    predictions = {
        key: np.zeros((a.size, int(np.prod(request.values[0].shape[1:], dtype=int))))
        for key, request in designs.items()
    }
    diagnostics: list[SuperLearnerDiagnostics] = []

    if folds.is_single:
        everyone = np.arange(a.size, dtype=np.int64)
        with fold_label(0, folds):
            model = fit_on(everyone)
        if table_free:
            _blocked_probabilities(model, w, n_hazards, out=probabilities)
        else:
            probabilities[:] = _probabilities_from_hazards(
                _hazard_matrix(model, w, n_hazards, index_only)
            )
        for key, values in predicted_at(model, everyone).items():
            predictions[key][:] = values
        found = getattr(model, "diagnostics_", None)
        if found is not None:
            diagnostics.append(found)
    else:

        def run_fold(
            fold: int, train: IntArray, test: IntArray
        ) -> tuple[IntArray, FloatArray, dict[Hashable, FloatArray], Any]:
            with fold_label(fold, folds):
                model = fit_on(train)
            if table_free:
                values = _blocked_probabilities(model, w[test], n_hazards)
            else:
                values = _probabilities_from_hazards(
                    _hazard_matrix(model, w[test], n_hazards, index_only)
                )
            return (
                test,
                values,
                predicted_at(model, test),
                getattr(model, "diagnostics_", None),
            )

        for test, values, at_designs, found in map_parallel(
            run_fold,
            [(fold, train, test) for fold, (train, test) in enumerate(folds)],
            n_jobs=n_jobs,
        ):
            probabilities[test] = values
            for key, predicted in at_designs.items():
                predictions[key][test] = predicted
            if found is not None:
                diagnostics.append(found)

    density = ConditionalDensity(probabilities, grid.edges, grid.occupied, declared)
    integrated = density.integrated()
    observed = density.density_at(a)
    if mask is not None:
        observed = observed[mask]
    report = DensityDiagnostics(
        n_bins=n_total,
        edges=grid.edges,
        min_density=float(observed.min()),
        integrated=(float(integrated.min()), float(integrated.max())),
        learner=tuple(diagnostics),
        density_reading_passes=density.knot_passes[0],
        density_reading_capped_rows=density.knot_passes[1],
        core_bins=grid.core,
        realized_core_bins=grid.realized_core,
    )
    if predict_designs is None:
        return density, report
    shaped = {
        key: predictions[key].reshape(request.values[0].shape) for key, request in designs.items()
    }
    return density, report, shaped


#: The warning of a policy that moves no row's dose, on either ratio route.
UNMOVED_WARNING = (
    "the policy changes no row's dose, so its density ratio is one on every row and the "
    "intervention is invisible: it estimates the natural course. Check the policy's cap or "
    "gate if it was meant to move some doses."
)


def plan_conditional_density(
    learner: Learner,
    treatment: FloatArray,
    weights: FloatArray,
    folds: Folds | None,
    *,
    n_bins: int | None = None,
    edges: Sequence[float] | None = None,
    occupied: BoolArray | None = None,
    groups: IntArray | None = None,
    fit_mask: Any = None,
    seed_fixed: bool = True,
    nominal_folds: int | None = None,
    n_covariates: int | None = None,
    n_jobs: int = 1,
    name: str | None = None,
    retained: int = 0,
) -> Any:
    """The fits :func:`fit_conditional_density` makes, counted without fitting.

    One pooled hazard fit per fold, on the fold's long table.  The table's 0/1 target is
    built only when the learner is a Super Learner, whose inner folds read it.  Given
    ``n_covariates``, it first runs the fit's checks before its first learner: the bin
    edges and the memory refusal of the table.

    Parameters
    ----------
    learner : Learner
        The resolved treatment learner.
    treatment : ndarray
        ``(n,)`` observed dose.
    weights : ndarray
        ``(n,)`` observation weights.
    folds : Folds or None
        The outer split, or ``None`` with ``nominal_folds``.
    n_bins : int or None
        The bin count, as the fit takes it.
    occupied : ndarray or None
        Occupancy of the sample that supplied explicit edges.
    edges : sequence of float or None
        Declared edges, as the fit takes them.
    groups : ndarray or None
        Cluster codes.
    fit_mask : ndarray or None
        The rows that hold a dose.
    seed_fixed : bool
        As :func:`cleverly._planned_fits.count_learner`.
    nominal_folds : int or None
        Count this many fits at the learner's nominal counts in place of ``folds``: a
        bootstrap replicate's.
    n_covariates : int or None
        The columns of the design the fit conditions on, which the memory refusal reads.
        ``None`` skips the checks, for a caller that ran them already.
    n_jobs : int
        Parallel workers across the folds, as the fit takes it.
    name : str or None
        The dose's name, for the refusals.
    retained : int
        Bytes the fit's caller holds beside the table, as the fit takes it.

    Returns
    -------
    Count
        The fits and candidate fits.
    """
    from .._planned_fits import Count, count_learner, count_nominal, needs_target
    from ._fitting import accepts_groups

    if nominal_folds is not None:
        return count_nominal(learner, np.array([0.0, 1.0]), nominal_folds, task="classification")
    assert folds is not None
    a = np.asarray(treatment, dtype=float).reshape(-1)
    mask = None if fit_mask is None else np.asarray(fit_mask, dtype=bool).reshape(-1)
    mask = positive_rows(np.asarray(weights, dtype=float).reshape(-1), mask)
    reads = needs_target(learner)
    if n_covariates is not None:
        checked = _density_checks(
            learner,
            n_covariates,
            a,
            folds,
            n_bins=n_bins,
            edges=edges,
            occupied=occupied,
            mask=mask,
            name=name,
            n_jobs=n_jobs,
            retained=retained,
        )
        grid = checked if reads else None
    else:
        grid = _grid(a, mask, n_bins, edges, None, occupied) if reads else None
    routed = groups if groups is not None and accepts_groups(learner) else None
    out = Count()
    trains = [np.arange(a.size, dtype=np.int64)] if folds.is_single else [t for t, _ in folds]
    for rows in trains:
        if mask is not None:
            rows = rows[mask[rows]]
        if grid is None:
            out.add(count_learner(learner, None, seed_fixed=seed_fixed))
            continue
        bins = grid.bins[rows]
        counts = np.minimum(bins, grid.n_hazards - 1) + 1
        source = np.repeat(np.arange(bins.size, dtype=np.int64), counts)
        offsets = np.repeat(np.cumsum(counts) - counts, counts)
        index = np.arange(source.size, dtype=np.int64) - offsets
        target = (index == bins[source]).astype(float)
        out.add(
            count_learner(
                learner,
                target,
                groups=None if routed is None else np.asarray(routed)[rows][source],
                seed_fixed=seed_fixed,
            )
        )
    return out


def warn_if_flat(
    density: ConditionalDensity,
    shifted: FloatArray,
    observed: FloatArray,
    component: str | None = None,
) -> float:
    """Warn when most moved rows keep their dose inside one flat bin, and return the share.

    Separated from the fit so the check happens where the *policy* is known: the density
    knows its own resolution, but only an intervention knows how far it means to move.  The
    share is :meth:`ConditionalDensity.flat_fraction`.

    ``component`` names the dose of a vector node.  The share counts only the rows whose
    dose the policy changes, so a gated map is not charged for the rows it leaves alone, and
    the message names the dose rather than the clever covariate: another component of the
    node can move on the same row, so that row's ratio need not be one.

    Parameters
    ----------
    density : ConditionalDensity
        The fitted density.
    shifted : ndarray
        ``(n,)`` dose the policy assigns.
    observed : ndarray
        ``(n,)`` dose received.
    component : str or None
        The dose's name at a vector node.

    Returns
    -------
    float
        The flat share.
    """
    flat = density.flat_fraction(shifted, observed)
    changed = int(np.count_nonzero(np.asarray(shifted, dtype=float) != np.asarray(observed)))
    if flat > _FLAT_WARNING:
        grid = f"({density.n_bins} bins over [{density.edges[0]:.3g}, {density.edges[-1]:.3g}])"
        if not np.any(np.asarray(shifted, dtype=float) != np.asarray(observed, dtype=float)):
            _warn(UNMOVED_WARNING, UserWarning, stacklevel=3)
            return flat
        if component is None:
            message = (
                f"the policy keeps {flat:.1%} of the rows it moves inside one flat bin of the "
                f"estimated density {grid}: an empty bin, a bin with almost no mass, or an "
                "isolated bin, where the density is read as constant. For those rows the "
                "density ratio is fixed by the bin alone (exactly one for a shift), so the "
                "intervention is invisible rather than merely noisy."
            )
        else:
            message = (
                f"the policy changes {component!r} on {changed} rows, and keeps "
                f"{flat:.1%} of them inside one flat bin of its estimated density {grid}: an "
                "empty bin, a bin with almost no mass, or an isolated bin, where the density "
                f"is read as constant. On those rows the density of {component!r} cannot tell "
                "the changed dose from the natural one, and that change is invisible rather "
                "than merely noisy."
            )
        _warn(
            f"{message} Use more bins, or a larger change of dose, or read the estimate as the "
            "effect of a policy the bins can resolve.",
            UserWarning,
            stacklevel=3,
        )
    return flat
