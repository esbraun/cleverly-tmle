r"""The memory model and allocation preflight of the continuous-time engine.

:class:`~cleverly.survival.ContinuousSurvivalTMLE` walks over blocks of ``c`` units
(:mod:`cleverly.survival._chunked`).  It holds every unit only in vectors and ``(n, P)`` arrays,
one block of ``(2, J, c, M)`` arrays at a time, and every unit at every grid time only for the
blocks it keeps between passes ("resident" blocks), as many as the budget allows.
:func:`peak_bytes` predicts the largest number of bytes the fit holds at once in each phase, from
the dimensions alone, and :func:`check_memory` refuses a fit only when its prediction with no
block kept exceeds the budget, before any nuisance is fitted.  :func:`resident_count` sizes the
kept blocks to the rest of the budget; it never refuses and never changes a result.

Each phase is a sum of the arrays the code holds there, shape times item size, so each term can
be checked against the line that allocates it.  Write ``n`` units, ``J`` causes, ``M`` grid
times, ``G`` the times of the event-support grid the walk runs on (at most ``M``), ``c`` the
units of a block, ``P = 2 J Q`` targets and ``E`` the trial steps a pass evaluates:

* ``nuisance``: the data, the fitted models' per-unit factors, and per concurrent job
  (:func:`nuisance_bytes`) the largest Cox fit's ``(n_train, d)`` arrays and blocks
  (:func:`~cleverly.survival.cox._loglik_parts`) beside the treatment model's selection.
* ``initial``: one block's initial jumps on the full grid with their survival, then its
  censoring weights, as the pass that checks the initial fit builds them.
* ``walk``: the kept blocks, a rebuilt block or a block's trial step (its direction, candidate,
  curves and score temporaries), and the full ``(n, P)`` arrays of each trial.
* ``off_grid``: the final pass: the walk's state beside one ``(n, 2J x 100)`` array of the
  off-grid diagnostic, and under ``variance="switched"`` the predictable variation
  (``engine._Predictable``): every unit's ``(n, P)`` plug-ins and one
  buffer of targeted jumps on the walk's grid, ``(2, J, b, G)`` for the ``b`` units of
  :func:`~cleverly.survival._targeting.predictable_rows` (sized by the full grid), with that
  buffer's weights, curves and moment temporaries, which hold at most about
  ``_PV_BLOCK_CELLS`` cells.  It grows with ``n``
  only through the plug-ins.  With ``n_jobs`` threads each holds one block's working arrays,
  and finished blocks' off-grid rows and targeted jumps wait for their turn; the buffer is
  added on the calling thread once a batch of blocks has finished.
* ``band``: the multiplier buffer of :func:`~cleverly.inference.simultaneous_bands`, beside the
  record's copy of the readers the censored PIT and the risk table take (:func:`record_readers`).
* ``bootstrap``, with ``n_bootstrap``: the fit's result (every estimate's influence curve, the
  record and the data) and the replicate draws, beside one replicate fit per worker process,
  each at the peak this model predicts for a fit of ``n`` units on the full grid, trained on
  every unit, with one walk thread and no band (:func:`bootstrap_held`).  A resample's grid
  holds at most the fit's times, so that prediction bounds every replicate.  The workers are
  ``min(n_jobs, n_bootstrap)``: the peak grows by one replicate per worker, and the walk's own
  threads do not multiply it, since each replicate walks on one thread.

The prediction does not cover a user learner's own allocations.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final

from ..exceptions import MethodConfigurationError
from ..inference.multiplier import _BLOCK_BYTES
from ..utils.memory import available_memory
from ._censoring_steps import (
    _HIST_BINS,
    censoring_omega_bytes,
    censoring_steps_bytes,
    censoring_steps_work_bytes,
)
from ._step_runs import step_runs_bytes
from ._targeting import predictable_rows
from .cox import _BLOCK_BYTES as _COX_BLOCK_BYTES

#: Bytes of one float64.
F8: Final = 8
#: The band's multiplier buffer with its packed draw beside it.
BAND_BUFFER: Final = 2 * _BLOCK_BYTES
#: Allocations no array shape accounts for (small arrays, Python objects, the fitted models),
#: with a margin.  It keeps the prediction an upper bound at small ``n``.
FIXED: Final = 1 << 20
#: Random times of the off-grid diagnostic, ``engine.OFF_GRID_TIMES``; the engine imports this
#: module, so a test pins the two equal.
OFF_GRID: Final = 100
#: Bytes per training row and Cox design column of a hazard fit's arrays of that shape:
#: ``CoxHazard.fit``'s design (built by the interaction hstack, or standardized from the input)
#: and the temporary of its column standard deviations; later the standardized design and the
#: blocks below (``cox._loglik_parts`` streams the event times' mean covariates a few blocks at
#: a time since X171-F8, so the second array now over-prices that phase).  The larger of the two
#: phases is two arrays plus the blocks.
COX_FIT: Final = 2 * F8
#: Bytes per training row and covariate column of the copies a hazard selection holds: the
#: fold's training rows and a member's inner-fold rows (``engine``, ``cox.select_hazard``).
COX_ROWS: Final = 2 * F8
#: Blocks of design rows ``cox._loglik_parts`` and the blocked partial likelihood hold at once:
#: a block's product and its running sum (the gathered rows are freed by the product), or a
#: block's design and its standardized copy.
COX_BLOCKS: Final = 2
#: Bytes per training row and covariate of the default treatment model's selection (the
#: scaler's copies and the solver's).
TREATMENT_FIT: Final = 6 * F8


#: The trial steps a streamed node's pass evaluates (``_chunked.LADDER``).
LADDER_RUNGS: Final = 4

#: Grid-sized arrays one block of a blocked reduction holds at once
#: (``_longitudinal_stream.retained``): the jumps, one working copy (NumPy reuses the
#: temporaries of the clip, complement and mask in place) and the factors, with the mask.
REDUCE_COPIES: Final = 3
#: Grid-sized float copies the calibration clock pass holds per block (X131 Part C): the jump
#: accumulator, one hazard's cumulative curve and the two copies its jumps take, with the
#: block's masks (traced at n 300).
CLOCK_COPIES: Final = 5
#: The cells of one block of the continuation's grid hazards: the linear path's ``(c_blk, U,
#: B)`` arrays, or the generic path's stacked features (X139 B1).
CONTINUATION_CELLS: Final = 2**20
#: Arrays of :data:`CONTINUATION_CELLS` floats one continuation block holds at once: on the
#: linear path the logit, its expit and clip, the share left, the masked value and the old and
#: new running sum; on the generic path the stacked features, their gathered windows, the
#: scaler's copy and the predictions.
CONTINUATION_COPIES: Final = 8

#: The resident set over the array bytes the model counts, which the kept blocks are sized to
#: leave room for.  The C library's allocator keeps freed block-sized arrays in its heap once
#: its mmap threshold has risen, so the resident set of a walk read 7 to 9% above its predicted
#: arrays at 8,000 to 32,000 units (and under them with the threshold held fixed).
ALLOCATOR_MARGIN: Final = 1.15


#: The keyword arguments of :func:`bootstrap_held`, as :func:`peak_bytes` takes them.
BOOTSTRAP_HELD: Final = (
    "n",
    "causes",
    "estimates",
    "rows",
    "covariates",
    "n_bootstrap",
    "times",
    "pairs",
)


def record_readers(n: int, causes: int, rows: int) -> int:
    """The bytes of one copy of the readers the censored PIT and the time-t risk table take.

    The initial pass allocates them (``engine._Initial``) and the record copies them, so a fit
    holds one copy from the initial pass on and a second from the record on.

    Parameters
    ----------
    n : int
        Units.
    causes : int
        Causes ``J``.
    rows : int
        Weight rows ``Q``, which bound the target times ``K``.

    Returns
    -------
    int
        The ``(J, n, K)`` risks at the target times and the ``(n,)`` survival just before and
        through each row's own time and the censoring survival through it, ``8 n (J Q + 3)``.
    """
    return F8 * int(n) * (int(causes) * int(rows) + 3)


def estimate_count(causes: int, horizons: int, restricted: int) -> int:
    """The estimates a fit reports: risks, differences and ratios, and the restricted means.

    Parameters
    ----------
    causes : int
        Causes ``J``.
    horizons : int
        Target times ``K``.
    restricted : int
        Restriction times.

    Returns
    -------
    int
        ``4 J K`` (two arms' risks, their difference and ratio) plus ``3 J + 3`` per restriction
        time (two arms' RMTL per cause and their difference, two RMSTs and theirs).
    """
    J, K, R = int(causes), int(horizons), int(restricted)
    return 4 * J * K + R * (3 * J + 3)


def bootstrap_held(
    *,
    n: int,
    causes: int,
    estimates: int,
    rows: int,
    covariates: int,
    n_bootstrap: int,
    times: int = 0,
    pairs: int | None = None,
) -> int:
    """The bytes the fit's result and the replicate draws hold while the replicates run.

    Parameters
    ----------
    n : int
        Units.
    causes : int
        Causes ``J``.
    estimates : int
        The fit's estimates (:func:`estimate_count`).
    rows : int
        Weight rows ``Q``, which bound the target times of the record's retention readers.
    covariates : int
        Baseline covariates ``p``.
    n_bootstrap : int
        Replicates.
    times : int
        Grid size ``M``, which bounds the record's stored censoring steps.
    pairs : int or None
        The rows' censoring steps, in place of that bound.

    Returns
    -------
    int
        Each estimate's ``(n,)`` influence curve, the record's ``(2, n, K)`` retention, its
        per-unit vectors and its readers (:func:`record_readers`), its censoring steps
        (:func:`~._censoring_steps.censoring_steps_bytes`), the stored copy of the data, and
        an estimate and a standard error per replicate and estimate.
    """
    n, E, Q, p, B = int(n), int(estimates), int(rows), int(covariates), int(n_bootstrap)
    return (
        F8 * n * (E + 2 * Q + 7 + p + 3)
        + record_readers(n, causes, Q)
        + censoring_steps_bytes(n, times, pairs)
        + 2 * F8 * B * E
    )


class ContinuousSurvivalMemoryError(MethodConfigurationError):  # numpydoc ignore=PR01
    """A continuous-time fit predicted to need more memory than its budget.

    Raised before any nuisance is fitted.  ``predicted`` and ``budget`` are in bytes, ``None``
    on a copy rebuilt from the refusal alone.
    """

    predicted: int | None = None
    budget: int | None = None


@dataclass(frozen=True)
class PeakEstimate:
    """The predicted peak of a continuous-time fit and the phase that reaches it.

    Parameters
    ----------
    phases : dict of str to int
        The predicted bytes live at the peak of each phase.
    n : int
        Units.
    causes : int
        Causes ``J``.
    times : int
        Grid size ``M``.
    rows : int
        Weight rows ``Q`` of one arm and cause.
    influence_curve : int or None
        Under ``variance="switched"``, the predicted peak of the same fit with
        ``variance="influence_curve"``, which has no predictable-variation pass; ``None``
        otherwise.
    """

    phases: dict[str, int]
    n: int
    causes: int
    times: int
    rows: int
    influence_curve: int | None = None

    @property
    def bytes(self) -> int:
        """The predicted peak, the largest phase."""
        return max(self.phases.values())

    @property
    def phase(self) -> str:
        """The phase that reaches the peak."""
        return max(self.phases, key=self.phases.__getitem__)


def slot_bytes(units: int, causes: int, kept: int) -> int:
    """The bytes a kept block of ``units`` holds: its jumps, curves, weight and indicators.

    Parameters
    ----------
    units : int
        The block's units.
    causes : int
        Causes ``J``.
    kept : int
        The walk's grid size ``G``.

    Returns
    -------
    int
        ``(33 J + 33) units G``: jumps and incidences ``(2, J, c, G)``, survival and weight
        ``(2, c, G)``, and the boolean at-risk ``(c, G)`` and event ``(J, c, G)`` indicators.
    """
    return (33 * int(causes) + 33) * int(units) * int(kept)


def _rebuild(c: int, J: int, M: int, G: int) -> int:
    """A block built from the fitted models: its jumps, curves and weight, at their peak."""
    cM, cG = c * M, c * G
    return max(
        # The jumps on the full grid, then the grid's kept columns copied out of them.
        16 * J * cM + max(24 * cM, 16 * J * cG),
        # The curves of the jumps: survival, the survival just before each time, incidences.
        32 * J * cG + 32 * cG,
        # The censoring weight on the full grid beside the jumps and curves: the censoring
        # jumps, their product limit, the product with the propensity and its bounded inverse,
        # and the first build's count of bounded cells.
        32 * J * cG + 16 * cG + 48 * cM,
    )


def _direction(c: int, J: int, M: int, G: int, *, factual: bool, restricted: bool) -> int:
    """A block's direction being formed beside its state."""
    cG = c * G
    # The direction beside the summed quotient and one conditional_risk call's increments,
    # their reverse sums and the quotient; the factual tilt's masked copy beside the direction.
    # The quotient reads only the walk's grid, a restricted mean's weights too.
    peak = 16 * J * cG + 32 * cG
    if factual:
        peak = max(peak, 32 * J * cG)
    return peak


def _trial(c: int, J: int, M: int, G: int, *, factual: bool, restricted: bool) -> int:
    """One trial step on a block beside its state and direction, at its peak."""
    cM, cG = c * M, c * G
    # The score temporaries of evaluate_rows: one arm's weighted jumps, the summed ratio, the
    # ratio cumulated before each time and the survival before each time, then a cause's
    # increment and cumulated sum; with several causes the next cause's increment and sum are
    # formed beside the last's, so two of each are alive at once.  On a reduced grid with a
    # restricted mean one cumulated sum is also read at every full-grid time.
    score = 8 * J * cG + (48 if J > 1 else 40) * cG + (16 * cM if restricted else 0)
    return max(
        _direction(c, J, M, G, factual=factual, restricted=restricted),
        # The direction beside the overflow bound's survival before each time, one cause's
        # increments and their reverse sums, and its quotients and factor at the runs of dropped
        # times (Walker.reach), at most one per walk-grid time.  On deep rows the reverse sums
        # are freed before the recurrence, whose weighted increments, factor and gathered jumps
        # then take their place, so the deep path holds no more.
        16 * J * cG + 48 * cG,
        # The direction beside the increment, the tilted candidate and its denominators, then
        # the candidate's curves and their score temporaries.
        16 * J * cG + max(32 * J * cG + 32 * cG, 32 * J * cG + 16 * cG + score),
        # The direction beside the exact overflow check of one run of units on the full grid:
        # its weights, filled curves, indicators, direction and the exp at the dropped times.
        16 * J * cG + ((65 + 60 * J) * overflow_rows(c, G, M) * M if G < M else 0),
    )


def overflow_rows(block: int, kept: int, times: int) -> int:
    """The units one run of the exact overflow check takes on the full grid.

    A quarter of a block's cells on the walk's grid, spread over the full grid's times, and at
    least one unit.

    Parameters
    ----------
    block : int
        The block's units.
    kept : int
        The walk's grid size ``G``.
    times : int
        The full grid size ``M``.

    Returns
    -------
    int
        Units per run.
    """
    return max(1, int(block) * int(kept) // (4 * int(times)))


def _replay(c: int, J: int, M: int, G: int, *, factual: bool, restricted: bool) -> int:
    """One accepted step applied to a block beside its old state."""
    cG = c * G
    return max(
        _direction(c, J, M, G, factual=factual, restricted=restricted),
        # The direction and the tilted jumps, then the new jumps and their curves.
        32 * J * cG + 32 * cG,
    )


def _variation(n: int, J: int, M: int, G: int, Q: int) -> tuple[int, int]:
    """The switched variance's predictable pass in the final pass: what it keeps and adds.

    Returns the bytes it keeps through the final pass and the most its buffer's moment adds
    beside them, both bounded by one buffer of ``predictable_rows`` units, not by ``n M``.
    The buffer holds its units on the walk's grid of ``G`` times (X170-F3); only the censoring
    weight is formed on the full grid of ``M`` before its kept times are read.
    """
    b = min(n, predictable_rows(J, Q, M))
    bM, bG = b * M, b * G
    # Every unit's plug-ins (n, P) and the buffer of targeted jumps on the walk's grid
    # (2, J, b, G).
    kept = F8 * n * 2 * J * Q + 16 * J * bG
    working = max(
        # The buffer's censoring weight on the full grid: the censoring jumps, their product
        # limit and the product with the propensity, then its kept times beside it.
        64 * bM + 16 * bG,
        # The bounded weight and the floored ratio beside the curves being formed (survival,
        # the survival just before each time, its combined jump and the incidences).
        32 * bG + 48 * bG + 16 * J * bG,
        # The weight, the ratio and the survival beside one arm's moment: the clever
        # covariates (J, J Q, b, G) with the first moment, the scaled covariates and one
        # product (J Q, b, G each), and the arm's weights and their square roots.  Forming the
        # covariates, one cause's conditional risks and their reverse sums (3 Q) hold less, and
        # so does the deep rows' recurrence in conditional_risk, which runs after those sums
        # are freed.
        48 * bG + F8 * bG * (J * J * Q + 3 * J * Q + 2),
    )
    return kept, working


def _final(c: int, J: int, G: int, width: int) -> int:
    """The off-grid rows of one block beside its targeted state."""
    cG = c * G
    # The score temporaries, the block's parts and plug-ins, and the padded copy that carries
    # them into the sums.
    return 11 * J * cG + 48 * cG + 3 * F8 * c * width


def nuisance_bytes(
    *,
    train_size: int,
    covariates: int,
    design_width: int,
    jobs: int,
    units: int | None = None,
    causes: int = 1,
) -> int:
    """The bytes the nuisance phase holds at once: ``jobs`` concurrent fits of the largest kind.

    A job is one hazard selection (its row copies, the largest Cox model's design arrays and
    its blocks) or one treatment-model selection; with ``jobs`` threads up to ``jobs`` of them
    run at once, each at most the larger kind.  After the fits, each fitted hazard reads its
    prediction units' per-row scales (``_chunked.HazardSource.add``): a copy of their covariates
    with the arm set, its design and the standardized design, one arm at a time.  Every hazard's
    scales, the propensities and the fold labels stay.

    Parameters
    ----------
    train_size : int
        The most units a nuisance model is fitted on.
    covariates : int
        Baseline covariates ``p``.
    design_width : int
        The widest Cox design, ``0`` with none.
    jobs : int
        The fits that run at once.
    units : int or None
        Units ``n``; ``None`` takes ``train_size``.  The prediction units of a fold are at most
        this many.
    causes : int
        Causes ``J``.

    Returns
    -------
    int
        Bytes.
    """
    n, p, d = int(train_size), int(covariates), int(design_width)
    m = n if units is None else int(units)
    cox = 0
    if d:
        cox = (
            COX_ROWS * n * (p + 1)
            + COX_FIT * n * d
            + COX_BLOCKS * min(_COX_BLOCK_BYTES, F8 * n * d)
            # The per-row vectors of the fit: times, events and entries, their risk-set orders
            # and positions, the risks and their sums, H and its compensated parts, the root
            # weights, the event indicators the selection builds and its fold labels.
            + 24 * F8 * n
        )
    treatment = TREATMENT_FIT * n * (p + 1) + F8 * n * (p + 1) * 4
    # A fitted hazard's scales on its prediction units: the arm-set covariates, the design and
    # its standardized copy, beside the scales every hazard keeps for both arms.
    scales = F8 * m * ((p + 1) + 2 * d) if d else 0
    kept = F8 * m * (2 * (int(causes) + 1) + 4)
    return max(max(1, int(jobs)) * max(cox, treatment), scales) + kept


# The continuous-time longitudinal nuisance phase (X171-F8), traced at n 1k to 30k with 105
# design columns: a hazard selection holds about two Cox designs' worth of arrays (the design
# read from the segment rows and the pieces the fit scales and gathers from it) and at most one
# streaming block's worth of products beside them; a treatment selection holds one design of
# its training visits and, while it builds and fits them, a few blocks of rows of it.  The
# data's columns and the fitted models' kept rows sit beside either one, about ``d + 40``
# floats a visit.
LONGITUDINAL_HAZARD_COPIES: Final = 2
LONGITUDINAL_TREATMENT_BLOCKS: Final = 3
LONGITUDINAL_HELD_COLUMNS: Final = 40


def longitudinal_nuisance_bytes(
    *, segment_rows: int, visits: int, covariates: int, design_width: int
) -> int:
    """The bytes the continuous-time longitudinal nuisance phase holds at once.

    The selections run one at a time.  A hazard selection reads its segment design a block of
    rows at a time (``nuisance.DesignRows``), so it holds the Cox design and its standardized
    copy, one streaming block (:data:`~.cox._BLOCK_BYTES`) and the fit's per-row vectors.  The
    treatment selection builds each fold's design when it fits it (``treatment_rows``), so it
    holds one design of the visits, interacted with the first-visit indicator (``2 d - 5``
    columns), and up to :data:`LONGITUDINAL_TREATMENT_BLOCKS` blocks of rows, or a quarter more
    than a design shorter than that, while it builds and fits.  Beside either one sit the data's
    columns and the fitted models' kept rows.  Unlike :func:`nuisance_bytes`, which other
    engines share, no design of every segment or visit is held through the fits.

    Parameters
    ----------
    segment_rows : int
        Segment rows the hazards are fitted on.
    visits : int
        Visit rows.
    covariates : int
        Design columns ``d``.
    design_width : int
        The widest Cox design of the hazard libraries, ``0`` with none.

    Returns
    -------
    int
        Bytes.
    """
    from ._longitudinal_nuisance import _DESIGN_BLOCK

    S, V, d, w = int(segment_rows), int(visits), int(covariates), int(design_width)
    hazard = 0
    if w:
        cox = F8 * S * w
        hazard = LONGITUDINAL_HAZARD_COPIES * cox + min(_COX_BLOCK_BYTES, cox) + 24 * F8 * S
    width = max(2 * d - 5, d)
    treatment = F8 * width * (V + min(5 * V // 4, LONGITUDINAL_TREATMENT_BLOCKS * _DESIGN_BLOCK))
    held = F8 * V * (d + LONGITUDINAL_HELD_COLUMNS) + FIXED
    return max(hazard, treatment) + held


def fitted_hazards_bytes(*, folds: int, causes: int, times: int, train_size: int) -> int:
    """The bytes the fitted hazard models keep from the nuisance phase to the end of the fit.

    Each fold keeps its chosen model of each cause and of the censoring. A Cox model keeps its
    baseline hazard's event times and jumps, and the walk's source keeps that baseline on the
    grid (``HazardSource.add``). A training row is an event of at most one model, so a fold's
    models hold at most ``train_size`` event times between them.

    Parameters
    ----------
    folds : int
        The prediction folds, each with its own models.
    causes : int
        Causes ``J``; the censoring adds one model.
    times : int
        The grid's times ``M``.
    train_size : int
        The most units a nuisance model is fitted on.

    Returns
    -------
    int
        Bytes.
    """
    return F8 * int(folds) * ((int(causes) + 1) * int(times) + 2 * int(train_size))


def peak_bytes(
    n: int,
    causes: int,
    times: int,
    rows: int,
    *,
    covariates: int,
    train_size: int,
    design_width: int,
    simultaneous: bool,
    n_multiplier: int,
    factual_tilt: bool = False,
    stratified_learner: bool = False,
    restricted: bool = False,
    kept: int | None = None,
    resident_rows: int = 0,
    resident_blocks: int = 0,
    rungs: int | None = None,
    block: int | None = None,
    folds: int = 1,
    switched: bool,
    n_jobs: int = 1,
    n_bootstrap: int = 0,
    bootstrap_workers: int = 1,
    estimates: int = 0,
    pairs: int | None = None,
) -> PeakEstimate:
    """Predict the bytes a continuous-time fit holds at once, by phase.

    Parameters
    ----------
    n : int
        Units.
    causes : int
        Causes ``J``.
    times : int
        Grid size ``M``: the distinct observed times up to the last time a target reads.
    rows : int
        Weight rows ``Q``: target times plus restricted horizons.
    covariates : int
        Baseline covariates ``p``.
    train_size : int
        The most units a nuisance model is fitted on: ``n`` without cross-fitting, otherwise
        ``n`` minus the smallest fold.
    design_width : int
        The widest design column count of a Cox model in either library, ``0`` with none.
    simultaneous : bool
        Whether the fit builds a simultaneous band.
    n_multiplier : int
        The band's multiplier draws.
    factual_tilt : bool
        Whether the walk tilts only the received arm (``tilt="factual"``).
    stratified_learner : bool
        Whether a library holds a stratified Nelson-Aalen learner, which keeps a cell index
        per unit.
    restricted : bool
        Whether a target has weights other than a unit vector (a restricted mean), whose sums
        run on the full grid.
    kept : int or None
        The walk's grid size ``G``; ``None`` takes ``M``, an upper bound known before fitting.
    resident_rows : int
        The units of the kept blocks.
    resident_blocks : int
        The kept blocks.
    rungs : int or None
        The trial steps a pass evaluates; ``None`` takes one with every block kept and
        :data:`~cleverly.survival._chunked.LADDER` otherwise.
    block : int or None
        Units per block; ``None`` takes :func:`~cleverly.survival._chunked.chunk_size`.
    folds : int
        The prediction folds: a stratified learner keeps each fold's cell tables, at most a
        block's units each.
    switched : bool
        Whether the fit reports the switched variance (``variance="switched"``), whose final
        pass adds the targeted jumps on the full grid to the predictable variation, one buffer
        of units at a time, in block order on the calling thread.
    n_jobs : int
        The threads of the nuisance jobs and the walk.  Each nuisance job holds one fit's
        arrays; in the walk and the final pass each thread holds one block's working arrays
        (the initial phase's check runs on one thread), and the off-grid rows (and under
        ``switched`` the targeted jumps) of up to ``2 n_jobs - 1`` finished blocks wait to be
        added in row order.
    n_bootstrap : int
        Bootstrap replicates; ``0`` adds no ``bootstrap`` phase.
    bootstrap_workers : int
        The worker processes the replicates run on, each holding one replicate fit.
    estimates : int
        The fit's estimates (:func:`estimate_count`), whose influence curves the result holds
        while the replicates run.
    pairs : int or None
        The rows' censoring steps (:func:`~._censoring_steps.censoring_pairs`), whose
        :math:`\\Omega` the record keeps under :data:`~._censoring_steps.PAIR_CAP`; ``None``
        bounds them by ``n M``.

    Returns
    -------
    PeakEstimate
        The bytes of each phase.
    """
    from ._chunked import LADDER, chunk_size

    n, J, M, Q = int(n), int(causes), int(times), int(rows)
    G = M if kept is None else int(kept)
    c = chunk_size(n, J, M) if block is None else int(block)
    K = -(-n // c)
    # Threads beyond the blocks have nothing to work on; one block runs on the calling thread.
    W = max(1, min(int(n_jobs), K)) if K > 1 else 1
    R = int(resident_blocks)
    all_kept = R >= K
    E = (1 if all_kept else LADDER) if rungs is None else int(rungs)
    P = 2 * J * Q
    p = int(covariates)
    width = 2 * J * OFF_GRID
    # The data, the per-unit vectors and the record arrays, live through every phase: the
    # design and its inputs, the folds, the propensities, the retention readers, each model's
    # scales (and cell indices), the target weights and the metric, and the readers the
    # record takes.
    fixed = (
        FIXED
        + F8 * n * (p + 4) * 3
        + F8 * n * 8
        # The retention at each row's own time at the other arm, and the record's copy.
        + 2 * F8 * n
        + 16 * n * Q
        + record_readers(n, J, Q)
        + 16 * (J + 1) * n * (2 if stratified_learner else 1)
        + F8 * Q * M
        + F8 * P * P * 4
        # The off-grid diagnostic's weight rows, drawn before the walk.
        + F8 * OFF_GRID * G
        # A stratified learner's cell tables: both arms, every source and fold, a block's
        # units at most.
        + (16 * (J + 1) * int(folds) * c * M if stratified_learner else 0)
        # Every fold's fitted hazards, from the nuisance phase on.
        + fitted_hazards_bytes(folds=int(folds), causes=J, times=M, train_size=int(train_size))
    )
    influence = F8 * n * P  # one (n, P) float array
    nuisance = nuisance_bytes(
        train_size=int(train_size),
        covariates=p,
        design_width=int(design_width),
        # One job per fold and model (each cause, the censoring, the treatment), on the
        # walk's threads.
        jobs=min(max(1, int(n_jobs)), int(folds) * (J + 2)),
        units=n,
        causes=J,
    )
    cM = c * M
    # The censoring steps of the cumulative inverse-weight members (X132 plan C 2.2): built
    # over the initial phase's two loops over the blocks and kept in the record after it.
    steps = censoring_steps_bytes(n, M, pairs)
    omega = censoring_omega_bytes(n, M, pairs)
    recorder, chunk = censoring_steps_work_bytes(n, M, int(folds))
    initial = (
        max(
            # The block's jumps on the full grid, their combined jump and survival.
            16 * J * cM + 48 * cM,
            # The censoring jumps, their product limit and the product with the propensity,
            # beside the censoring-step recorder's arrays over one chunk of the block's rows,
            # and in the second loop the pairs' Omega, allocated between the loops.
            48 * cM + chunk + omega,
        )
        + 2 * J * cM
        # The recorder's per-row sums, vectors and histogram, through both loops.
        + steps
        - omega
        + recorder
    )
    resident = slot_bytes(int(resident_rows), J, G)
    slot = slot_bytes(c, J, G)
    rebuild = _rebuild(c, J, M, G)
    flags = {"factual": factual_tilt, "restricted": restricted}
    trial = slot + _trial(c, J, M, G, **flags)
    replay = slot + _replay(c, J, M, G, **flags)
    # The (n, P) arrays: the initial and current influence curves, each trial's parts and
    # plug-ins and its retry's, a summary being formed, and the low masks.
    held = influence * (4 + 4 * E) + 2 * n * (E + 1)
    if all_kept:
        # Every block's state is in ``resident``: the first pass builds the last blocks beside
        # the others, and a later pass works on kept blocks in place.
        last = slot_bytes(n - (K - 1) * c, J, G)
        walk = held + max(resident - last + W * rebuild, resident + W * (max(trial, replay) - slot))
    else:
        walk = held + resident + W * max(rebuild, replay, trial)
    walk += steps
    final_rows = slot + _final(c, J, G, width)
    # Under "switched" the final pass also adds each buffer of targeted jumps on the walk's
    # grid to the predictable variation, in block order on the calling thread.
    variation, adding = _variation(n, J, M, G, Q) if switched else (0, 0)

    def final_phase(switched: bool) -> int:
        """The final pass, with or without the predictable variation."""
        if all_kept:
            # Every block's state is in ``resident``; the pass works on each in place.
            out = resident + W * (max(replay, final_rows) - slot)
        else:
            out = resident + W * max(rebuild, replay, final_rows)
        # What a finished block hands to its commit: its off-grid parts and plug-ins and,
        # under "switched", its targeted jumps on the walk's grid, which stay alive until
        # then (a kept block's are its own, already in ``resident``).
        carried = 2 * F8 * c * width + (16 * J * c * G if switched and not all_kept else 0)
        # Up to ``2 W - 1`` finished blocks wait behind a block still running
        # (:func:`~._chunked.for_blocks`).
        waiting = (2 * W - 1) if W > 1 else 0
        out += waiting * carried
        if switched:
            # A commit adds a buffer to the variation on the calling thread once the batch's
            # blocks have finished, its ``2 W`` blocks' hand-overs (one on one thread) beside it.
            out = max(out, resident + (2 * W if W > 1 else 1) * carried + adding)
        return out + 2 * influence + F8 * n * width + (variation if switched else 0) + steps

    band = (BAND_BUFFER + F8 * int(n_multiplier) * P * 3) if simultaneous else 0
    phases = {
        "nuisance": nuisance,
        "initial": initial,
        "walk": walk,
        "off_grid": final_phase(switched),
        # The record's copy of the readers is made after the final pass, before the estimates.
        "band": 5 * influence + band + record_readers(n, J, Q) + steps,
    }

    def bootstrap_phase(switched: bool) -> int:
        """The result and the draws beside one replicate fit per worker."""
        replicate = peak_bytes(
            n,
            J,
            M,
            Q,
            covariates=p,
            # A resample's training rows never exceed n, and its grid never exceeds M.
            train_size=n,
            design_width=design_width,
            simultaneous=False,
            n_multiplier=n_multiplier,
            factual_tilt=factual_tilt,
            stratified_learner=stratified_learner,
            restricted=restricted,
            folds=folds,
            switched=switched,
            n_jobs=1,
        ).bytes
        held = bootstrap_held(
            n=n,
            causes=J,
            estimates=estimates,
            rows=Q,
            covariates=p,
            n_bootstrap=n_bootstrap,
            times=M,
            pairs=pairs,
        )
        return held + max(1, int(bootstrap_workers)) * replicate

    if n_bootstrap:
        # Only the studentized band reads a replicate's standard errors, so a replicate keeps
        # the switched variance only beside the band (``ContinuousSurvivalTMLE._replica``).
        phases["bootstrap"] = bootstrap_phase(switched and simultaneous)
    influence_curve = None
    if switched:
        # The same fit without the predictable variation: only the final pass differs.
        plain = {**phases, "off_grid": final_phase(False)}
        if n_bootstrap:
            plain["bootstrap"] = bootstrap_phase(False)
        influence_curve = max(plain.values()) + fixed
    return PeakEstimate(
        {name: value + fixed for name, value in phases.items()}, n, J, M, Q, influence_curve
    )


#: Each phase of :class:`PeakEstimate`, as a refusal names it.
PHASES: Final = {
    "nuisance": "fitting the nuisance models",
    "initial": "the pass that checks the initial hazard fits",
    "walk": "the targeting walk",
    "off_grid": "the final pass (the off-grid diagnostic)",
    "band": "the estimates and their simultaneous band",
    "bootstrap": "the full-refit bootstrap (the fit's result beside one replicate fit per worker)",
}


def _described(phase: str, switched: bool) -> str:
    """The phase in words; under the switched variance the final pass names its variation."""
    if phase == "off_grid" and switched:
        return (
            "the final pass (the off-grid diagnostic and the switched variance's predictable "
            "variation)"
        )
    return PHASES[phase]


def _gib(value: int) -> str:
    return f"{value / 1024.0**3:.2f} GiB ({value:,} bytes)"


def check_memory(estimate: PeakEstimate, max_memory_bytes: int | None) -> None:
    """Refuse a fit whose predicted peak with no block kept exceeds its memory budget.

    Parameters
    ----------
    estimate : PeakEstimate
        The prediction with no block kept and the walk on the full grid.
    max_memory_bytes : int or None
        The budget.  ``None`` reads the memory available now
        (:func:`~cleverly.utils.memory.available_memory`), and checks nothing where the
        platform does not report it.

    Raises
    ------
    ContinuousSurvivalMemoryError
        When the prediction exceeds the budget.
    """
    explicit = max_memory_bytes is not None
    budget = available_memory() if max_memory_bytes is None else int(max_memory_bytes)
    if budget is None or estimate.bytes <= budget:
        return
    source = f"max_memory_bytes={budget}" if explicit else "the memory available now"
    switched = estimate.influence_curve is not None
    condition = (
        f"The continuous-time fit is predicted to hold at least {_gib(estimate.bytes)} at once, "
        f"in {_described(estimate.phase, switched)}, for {estimate.n:,} units, "
        f"{estimate.causes} cause(s), {estimate.rows} target row(s) and "
        f"M = {estimate.times:,} grid times, and the budget is {_gib(budget)}, {source}. No "
        "budget lowers that with these settings: the prediction already walks over blocks of "
        "units and keeps no block between passes, so what remains is one block of units' "
        "arrays at a time and arrays with one row per unit. "
        "Nothing was fitted. The prediction does not count a user learner's own memory, and "
        "the available memory is read at one instant."
    )
    alternative = (
        "Pass max_memory_bytes= to set the budget yourself, higher or lower (an argument of "
        "ContinuousSurvivalTMLE, and a keyword of estimate() or a field of Runtime on a study)."
    )
    if estimate.phase == "bootstrap":
        alternative += (
            " With a smaller n_jobs the bootstrap holds fewer replicate fits at once; each "
            "worker holds one."
        )
    if estimate.influence_curve is not None and estimate.influence_curve < estimate.bytes:
        alternative += (
            ' With variance="influence_curve" the fit needs less, a predicted '
            f"{_gib(estimate.influence_curve)}: it skips the predictable variation and reports "
            "the influence-curve variance alone, without raising it where the influence curve "
            "is sparse."
        )
    error = ContinuousSurvivalMemoryError(condition, alternative=alternative)
    error.predicted = estimate.bytes
    error.budget = budget
    raise error


@dataclass(frozen=True)
class LongitudinalMemory:
    """The predicted peaks of a continuous-time longitudinal fit (X139 B6).

    Parameters
    ----------
    streamed : int
        The peak with no block kept between a node's passes: the least the fit can run in.
    whole : int
        The peak when every node is walked whole (every block kept).
    kept_block : int
        What one kept block of the largest node adds to ``streamed``.
    blocks : int
        Blocks of the largest node.
    """

    streamed: int
    whole: int
    kept_block: int
    blocks: int

    def resident(self, max_memory_bytes: int | None) -> tuple[int | None, int]:
        """The blocks to keep (``None``: walk every node whole) and the predicted peak.

        Under the budget of :func:`default_budget`, divided by :data:`ALLOCATOR_MARGIN`: the whole
        walk when it fits, otherwise as many kept blocks as fit beside the streamed peak.  The
        choice changes how often a block is rebuilt, never a result.

        Parameters
        ----------
        max_memory_bytes : int or None
            The fit's budget.

        Returns
        -------
        tuple
            The kept blocks and the prediction that goes with them.
        """
        budget = default_budget(max_memory_bytes, self.streamed) / ALLOCATOR_MARGIN
        if self.whole <= budget:
            return None, self.whole
        free = max(budget - self.streamed, 0.0)
        # Every block kept still streams (no dense walk): the whole walk did not fit.
        count = min(int(free // max(self.kept_block, 1)), self.blocks)
        return count, self.streamed + count * self.kept_block


def longitudinal_memory(
    *,
    node_rows: Sequence[int],
    times: int,
    causes: int,
    visit_times: int,
    targets: int,
    bins: int,
    units: int,
    covariates: int,
    block_cells: int,
    jobs: int = 1,
    segment_rows: int = 0,
    visits: int = 0,
    design_width: int = 0,
    generic_continuation: bool = False,
    stratified: bool = False,
    regimes: int = 1,
    step_pairs: int | None = None,
    folds: int = 1,
) -> LongitudinalMemory:
    """The predicted peaks of a continuous-time longitudinal fit, before any learner.

    The fit is the largest of its phases.  The nuisance phase holds one hazard or treatment
    selection at a time, each building its design rows as it reads them
    (:func:`longitudinal_nuisance_bytes`; the loop is serial).  A node's walk holds every node's
    per-row inputs (``_NodeSource``: the slot design, its observed copy for the factual visit
    jumps, the kept Cox scales, and with a stratified learner a curve per stratum and hazard, at
    most one per row), the continuation fit's stacked design, and either the whole node (its
    masks, slot weight and four states: the fit, a direction, the tilt's increment and the
    candidate, with each thread's block evaluation) or, per thread, one block being built or
    walked (the builder's temporaries, or the same four states of the block and its evaluation)
    with the ladder's parts.  The observed-history censoring products reduce every visit's grid
    row in blocks (``_longitudinal_stream.retained``).  Every unit's plug-in and influence rows
    of each regime sit beside them (X6 part (e), plan 3.5.8; X139 B6).

    Parameters
    ----------
    node_rows : sequence of int
        The rows of each node.
    times : int
        The grid size ``M``.
    causes : int
        Causes ``J``.
    visit_times : int
        The visit-grid size ``U``.
    targets : int
        Targets of one regime, ``J`` times the target times.
    bins : int
        Bins ``B``, one per target time.
    units : int
        Units ``n`` times the regimes.
    covariates : int
        Design columns ``d``.
    block_cells : int
        The cells of one block (``_longitudinal_targeting.NODE_CELLS``).
    jobs : int
        Threads.
    segment_rows : int
        Segment rows the nuisance models are fitted on.
    visits : int
        Visit rows.
    design_width : int
        The widest Cox design of the hazard libraries, ``0`` with none.
    generic_continuation : bool
        Whether the continuation learner is a user's, evaluated on its stacked features.
    stratified : bool
        Whether a hazard library holds a stratified Nelson-Aalen learner.
    regimes : int
        Regimes, each holding its units' inverse-weight steps
        (:func:`~._step_runs.step_runs_bytes`) from its node bases on.
    step_pairs : int or None
        The grid cells of every segment, which bound one regime's censoring steps; ``None``
        stores none.
    folds : int
        Cross-fitting folds: the step recorder keeps one histogram of :math:`\\log \\Omega`
        per fold while it runs.

    Returns
    -------
    LongitudinalMemory
        The streamed and whole peaks and what a kept block adds.
    """
    from ._longitudinal_targeting import node_bounds

    J, M, U, B, d = int(causes), int(times), int(visit_times), int(bins), int(covariates)
    P, E, threads = int(targets), J + 1, max(1, int(jobs))
    rows = [int(r) for r in node_rows]
    c = max(rows, default=0)
    width = P * max(M * E, U * B * J)
    bounds = node_bounds(c, P, E, M, (J, U, B)) if c else []
    block = max((hi - lo for lo, hi in bounds), default=0)
    cells = block * width  # one block's (target, ...) cells, at most ``block_cells``
    # Per row of a node: two copies of the design, the factor, entry, stop, codes, flags and
    # the kept scales of every hazard; with a stratified learner, each hazard keeps a curve per
    # stratum the node's rows fall in, at most one per row (the strata are not known before the
    # fits, so the bound is the rows).
    light = sum(F8 * r * (2 * d + 2 * P + 16 + (J + 2)) for r in rows)
    if stratified:
        light += sum((J + 2) * F8 * r * M for r in rows)
    unit_rows = F8 * 4 * int(units) * P
    R = max(1, int(regimes))
    # Every regime's inverse-weight steps (X132 plan C 2.4), kept for the record.
    steps = R * step_runs_bytes(int(units) // R, int(visits), step_pairs, sum(rows))
    # One regime's recorder at a time holds a histogram per fold.
    steps += F8 * max(1, int(folds)) * _HIST_BINS
    standing = light + unit_rows + FIXED + steps
    nuisance = (
        longitudinal_nuisance_bytes(
            segment_rows=int(segment_rows),
            visits=int(visits),
            covariates=d,
            design_width=int(design_width),
        )
        + unit_rows
    )
    following = max(rows[1:], default=0)
    continuation_fit = F8 * 3 * 2 * following * B * (d + 1 + B)
    # A block's state: the exits and the continuation; its fixed inputs: the masks and weight.
    state_row = F8 * (E * M + J * U * B)
    fixed_row = (1 + E) * M + F8 * M
    block_state = block * state_row
    block_fixed = block * fixed_row
    cont_block = (
        F8
        * CONTINUATION_COPIES
        * min(block * U * B * ((d + 1 + B) if generic_continuation else 1), CONTINUATION_CELLS)
    )
    builder = F8 * 14 * block * M + F8 * block * J * U * B + cont_block
    # A block's evaluation holds about two and a half of its (target, ...) grids at once: the
    # values and visit values of every target, the continuation's curves and the score's
    # working arrays (traced at n 300; X139 B6).
    evaluation = F8 * 5 * cells // 2
    walker = 4 * block_state + block_fixed + evaluation
    per_thread = max(builder, walker)
    rungs = F8 * 2 * (LADDER_RUNGS + 1) * c * P + F8 * c * (B * J + 2 * P)
    streamed_walk = standing + threads * per_thread + rungs
    whole_walk = (
        standing
        + c * fixed_row
        + 4 * c * state_row
        + threads * evaluation
        + F8 * c * (B * J + 4 * P)
    )
    # The observed-history censoring products (``_prefix``) reduce every visit's grid row by
    # blocks of at most ``REDUCE_CELLS`` cells, each holding about three grid-sized copies.
    from ._longitudinal_stream import reduce_rows

    V = max(int(visits), sum(rows))
    prefix = standing + F8 * (V * (d + 6) + REDUCE_COPIES * reduce_rows(V, M) * M)
    # The calibration clock pass (``_Fit._clock_rows``, X131 Part C) after the walks: the
    # segment design and its visit rows' copy, each process's per-row scales, and per block of
    # segment rows the grid-sized copies of its jumps.
    S = int(segment_rows)
    clock = standing + F8 * (S * (2 * (d + 1) + J + 12) + CLOCK_COPIES * reduce_rows(S, M) * M)
    streamed = max(nuisance, standing + continuation_fit, prefix, streamed_walk, clock)
    whole = max(nuisance, standing + continuation_fit, prefix, whole_walk, clock)
    kept_block = block_state + block_fixed
    return LongitudinalMemory(int(streamed), int(whole), int(kept_block), len(bounds))


def check_longitudinal_memory(predicted: int, max_memory_bytes: int | None) -> None:
    """Refuse a continuous-time longitudinal fit whose predicted peak exceeds its budget.

    Parameters
    ----------
    predicted : int
        The least peak the fit can run in (:attr:`LongitudinalMemory.streamed`).
    max_memory_bytes : int or None
        The budget; ``None`` reads the memory available now and checks nothing where the
        platform does not report it.

    Raises
    ------
    ContinuousSurvivalMemoryError
        When the prediction exceeds the budget.
    """
    explicit = max_memory_bytes is not None
    budget = available_memory() if max_memory_bytes is None else int(max_memory_bytes)
    if budget is None or predicted <= budget:
        return
    if explicit:
        source = f"max_memory_bytes={budget}"
    else:
        from ._chunked import DEFAULT_RESIDENT_CEILING

        ceiling = f"{DEFAULT_RESIDENT_CEILING / 1024.0**3:g} GiB"
        source = (
            f"the memory available now (the default ceiling of {ceiling} bounds only the "
            "blocks a walk keeps, and this peak keeps none)"
        )
    error = ContinuousSurvivalMemoryError(
        f"The continuous-time longitudinal fit is predicted to hold at least "
        f"{_gib(predicted)} at once, with its nodes walked a block of rows at a time, and the "
        f"budget is "
        f"{_gib(budget)}, {source}. Nothing was fitted.",
        alternative=(
            "Pass max_memory_bytes= to ContinuousLongitudinalTMLE to set the budget yourself, "
            "or choose fewer or earlier target times."
        ),
    )
    error.predicted = predicted
    error.budget = budget
    raise error


def default_budget(max_memory_bytes: int | None, streamed: float) -> float:
    """The memory a walk's kept blocks may fill, before the allocator margin.

    An explicit ``max_memory_bytes`` is the budget as given.  Under the default it is the
    smaller of :data:`~cleverly.survival._chunked.RESIDENT_SHARE` of the memory available now
    and :data:`~cleverly.survival._chunked.DEFAULT_RESIDENT_CEILING`, or the ceiling where the
    platform reports no memory, and never less than the walk's streamed peak (no kept block).
    The default bounds the cache only: the streamed walk's own check is against the memory
    available (:func:`check_longitudinal_memory`).

    Parameters
    ----------
    max_memory_bytes : int or None
        The fit's budget.
    streamed : float
        The walk's predicted peak with no block kept.

    Returns
    -------
    float
        The budget in bytes.
    """
    from ._chunked import DEFAULT_RESIDENT_CEILING, RESIDENT_SHARE

    if max_memory_bytes is not None:
        return float(max_memory_bytes)
    available = available_memory()
    cap = float(DEFAULT_RESIDENT_CEILING)
    if available is not None:
        cap = min(RESIDENT_SHARE * available, cap)
    return max(float(streamed), cap)


def resident_count(shape: dict[str, Any], bounds: Any, max_memory_bytes: int | None) -> int:
    """The blocks a walk keeps between passes: as many as the rest of the budget holds.

    The budget is :func:`default_budget`'s; the kept blocks are as many as leave the walk's
    prediction times :data:`ALLOCATOR_MARGIN` within it.  The count changes only how often a
    pass rebuilds a block, never a result.

    Parameters
    ----------
    shape : dict
        The keyword arguments of :func:`peak_bytes` for the walk, without the kept blocks.
    bounds : sequence of tuple of int
        Each block's row range, in row order.
    max_memory_bytes : int or None
        The fit's budget.

    Returns
    -------
    int
        The kept blocks, the first ones in row order.
    """
    estimate = peak_bytes(**shape)
    streamed = max(estimate.phases["walk"], estimate.phases["off_grid"])
    budget = default_budget(max_memory_bytes, streamed) / ALLOCATOR_MARGIN
    free = budget - streamed
    J, G = int(shape["causes"]), int(shape["kept"])
    count = units = 0
    for lo, hi in bounds:
        units += hi - lo
        if slot_bytes(units, J, G) > free:
            break
        count += 1
    return count


def train_size(folds: object, n: int, cross_fit: bool) -> int:
    """The most units one nuisance model is fitted on.

    Parameters
    ----------
    folds : array-like
        One fold label per unit.
    n : int
        Units.
    cross_fit : bool
        Whether each model is fitted out of fold.

    Returns
    -------
    int
        ``n`` without cross-fitting, otherwise ``n`` minus the smallest fold.
    """
    import numpy as np

    if not cross_fit:
        return int(n)
    _, counts = np.unique(np.asarray(folds), return_counts=True)
    return int(n - counts.min()) if counts.size else int(n)


def design_width(library: Any, covariates: int) -> int:
    """The widest design of a Cox model in ``library``, ``0`` with none.

    Parameters
    ----------
    library : iterable
        Hazard learners.
    covariates : int
        Baseline covariates ``p``; the design adds the treatment first.

    Returns
    -------
    int
        Columns: one for the treatment alone, ``p + 1`` for main terms and ``2 p + 1`` with
        the treatment interactions.
    """
    from .cox import CoxHazard

    widths = {"treatment": 1, "main": covariates + 1, "interaction": 2 * covariates + 1}
    return max(
        (widths[member.terms] for member in library if isinstance(member, CoxHazard)), default=0
    )


__all__ = [
    "BOOTSTRAP_HELD",
    "ContinuousSurvivalMemoryError",
    "LongitudinalMemory",
    "PeakEstimate",
    "bootstrap_held",
    "check_longitudinal_memory",
    "check_memory",
    "design_width",
    "estimate_count",
    "fitted_hazards_bytes",
    "longitudinal_memory",
    "nuisance_bytes",
    "peak_bytes",
    "record_readers",
    "resident_count",
    "slot_bytes",
    "train_size",
]
