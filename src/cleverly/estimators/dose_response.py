r"""CV-TMLE of the kernel-smoothed dose-response curve for a continuous treatment.

:class:`DoseResponseTMLE` fits the outcome regression and the conditional treatment density
once, out of fold, predicts the regression at every quadrature dose of the declaration's
composite rule, and then targets each declared ``(bandwidth, dose)`` pair with its own pooled
one-dimensional fluctuation (:func:`cleverly.dose_response.target_pair`).  The pairs' influence
curves are stacked, so the result carries a pointwise interval for each pair, the skew-widened t
of the pair's own influence curve, and a simultaneous band over the whole declared set.  The band
carries no small-sample correction, so a pair's own interval can reach past it.

The band covers every declared pair at once.  It therefore also covers the smoothed curve at a
bandwidth chosen from the declared set after looking at the results; a pointwise interval read
at such a bandwidth does not.  No interval here is for the unsmoothed curve
:math:`\theta(a_0)`, which is not pathwise differentiable (roadmap F39).

See ``docs/technical-reference/dose-response.md``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, ClassVar, Final, Literal, get_args

import numpy as np
from joblib import effective_n_jobs

from .._assessment_cache import AssessmentCache, result_cache_token
from .._cost_check import cost_checked, fit_threads
from .._inference_status import STATUS_RECORDS
from .._interval import IntervalCheckMixin
from .._planned_fits import PlanBuilder, PlannedFits, point_shapes
from .._summary import Detail, Summary, check_detail
from .._summary._estimates import DF_SHOWN_BELOW
from .._summary._learners import learner_name
from .._support import FLOOR_ALTERNATIVE, Support, combine_support, few_event_reason
from .._typing import FloatArray, IntArray, Learner
from .._warnings import FitWarning, records_fit, warn
from ..data import CausalData
from ..data.weighting import positive_rows
from ..dose_response import (
    BOUND,
    DEFAULT_SUPPORT_FLOOR,
    DoseResponse,
    QuadratureRule,
    _clipped_logit,
    _fluctuate,
    _fluctuate_from_logit,
    cap_score_weight,
    density_breaks,
    influence_curve,
    inverse_density,
    node_kish,
    pair_name,
    resolve_dose_floor,
    solve_fluctuation,
    starting_regression,
    support_from,
)
from ..exceptions import CapabilityError, DataError, DataWarning, RefusalReason
from ..inference.influence import ParameterEstimate, make_estimate
from ..inference.multiplier import (
    DEFAULT_BAND_REFERENCE,
    DEFAULT_KIND,
    DEFAULT_N_REPLICATES,
    BandReference,
    MultiplierKind,
    SimultaneousBands,
    band_columns,
    check_band_draws,
    simultaneous_bands,
)
from ..learners._fitting import refuse_classifier_outcome
from ..learners._keeping import check_keep_learners, keeps_learners
from ..learners._keeping import draw as keeping_draw
from ..learners._settled import fits_a_copy
from ..learners._threads import carries_threads, check_threads_per_fit
from ..learners.crossfit import Folds
from ..learners.density import (
    ConditionalDensity,
    _concurrent_folds,
    bin_edges,
    default_density_bins,
    density_fit_memory,
)
from ..learners.kept import FittedLearners
from ..provenance import record
from ..utils import memory
from ..utils.bounds import OutcomeFloor, OutcomeScaler
from ..utils.frames import frame_from_dict
from ..utils.memory import check_max_memory_bytes
from ..utils.text import distinct_texts
from ._memory import LEARNERS, MARGIN
from ._nuisance import (
    _STACKED_BYTES,
    _STACKED_ROWS,
    NodePredictions,
    NuisanceEstimates,
    fit_nuisances,
    plan_nuisances,
)
from .two_phase import refuse_design_estimator

__all__ = [
    "DOSE_RESPONSE_BAND_MEASURED",
    "DOSE_RESPONSE_BAND_PAIRS",
    "DOSE_RESPONSE_BAND_ROWS",
    "DOSE_RESPONSE_BAND_SCENARIO",
    "DOSE_RESPONSE_KERNEL",
    "DOSE_RESPONSE_MEASURED",
    "DOSE_RESPONSE_MEASURED_FOLDS",
    "DOSE_RESPONSE_STUDY",
    "DoseNuisanceRecord",
    "DoseResponseResult",
    "DoseResponseScoreReport",
    "DoseResponseSupportReport",
    "DoseResponseTMLE",
    "dose_response_support",
]

#: The doubling diagnostic warns when doubling the nodes moves an estimate by more than this
#: fraction of its standard error.
QUADRATURE_TOLERANCE: Final[float] = 0.05


#: The working set one row tile of the node pass may hold, in bytes (:func:`_node_pass`).
TILE_BYTES: Final[int] = 64 * 1024**2
#: Row-by-node arrays the node pass holds at once per tile: the gathered predictions, the
#: density reading's temporaries, the clever covariate and the fluctuation.  Measured 18.7 to
#: 19.0 (tracemalloc, 1,000 to 50,000 rows, 176 to 6,528 nodes).
_TILE_ARRAYS: Final[int] = 20
#: Per-row arrays each cell holds through targeting and the band: its plug-ins on both rules
#: and its influence curves (the mask, weights and clever covariate are rebuilt per stage,
#: :class:`_CellRows`).  Measured 3.9 (20,000 rows, 600 cells); counted at 8 for the stage
#: temporaries one cell holds at a time.
_CELL_ARRAYS: Final[int] = 8
#: The node memory prediction's margin over its measured terms, applied above the held
#: predictions, for allocations that move with library versions (a learner's copies of its
#: design).  Measured peaks came to 0.73 to 0.94 of the prediction in one process (X106 D3),
#: and to 0.80 to 0.87 with the byte-capped chunk (X142 9z part A).
_MEMORY_MARGIN: Final[float] = 1.25
#: Rows of a tile come in multiples of this, so a BLAS matrix-vector kernel that groups rows
#: by any divisor of it treats every row as it treats it in the untiled matrix.
_TILE_ROWS: Final[int] = 64

#: A test seam: called with each cell's untargeted per-row plug-in and its row weights, in
#: the order the cells are reported (``tests/studies`` reads the untargeted curve with it).
_untargeted_observer: Callable[[FloatArray, FloatArray], None] | None = None


def _clever_observed(weight_obs: FloatArray, g_obs: FloatArray) -> FloatArray:
    r"""The clever covariate :math:`w(A)/\hat g(A \mid W)` at the observed dose."""
    return np.divide(weight_obs, g_obs, out=np.zeros_like(weight_obs), where=weight_obs != 0.0)


@dataclass(eq=False)
class _Cell:
    """One pair in one stratum, with the scalars the observed dose determines.

    The cell's per-row arrays (mask, weights, clever covariate) are rebuilt from the data
    when needed (:class:`_CellRows`), so a fit with many strata holds none of them per cell.
    """

    pair: int
    h: float
    a0: float
    label: str | None
    stratum: int
    index: int = -1
    observed_zero: bool = False
    epsilon: float = 0.0
    score: float = float("nan")
    converged: bool = False
    capped: int = 0

    @property
    def solved(self) -> bool:
        return not self.observed_zero and self.converged


@dataclass(frozen=True)
class _CellRows:
    """One cell's per-row arrays, rebuilt from the data whenever a stage needs them."""

    mask: FloatArray
    row_weights: FloatArray
    weight_obs: FloatArray
    h_obs: FloatArray
    omega: FloatArray

    @classmethod
    def of(
        cls, cell: _Cell, curve: DoseResponse, data: CausalData, codes: IntArray, g_obs: FloatArray
    ) -> _CellRows:
        mask = positive_rows(data.weights, codes == cell.stratum).astype(float)
        row_weights = data.weights * mask
        weight_obs = np.where(data.weights > 0, curve.weight(cell.h, cell.a0, data.treatment), 0.0)
        with np.errstate(divide="ignore"):  # a zero density at a weighted dose refuses after
            h_obs = _clever_observed(weight_obs, g_obs)
        omega = np.asarray(row_weights, dtype=float)
        return cls(mask, row_weights, weight_obs, h_obs, omega / omega.mean())


@dataclass(frozen=True)
class _NodeReading:
    r"""One rule's node pass: plug-ins per solved cell, and the density's support facts.

    ``inverse[s, p]`` is :math:`\sum_i \sum_k m_k w_p(a_k)^2/\hat g(a_k \mid W_i)` over
    stratum ``s``'s rows, the node Kish's denominator
    (:func:`~cleverly.dose_response.node_kish`).
    """

    integral: dict[int, FloatArray]
    untargeted: dict[int, FloatArray]
    zero: Any
    minimum: Any
    inverse: Any


def _tile_height(rule_nodes: int) -> int:
    """Rows per tile: a multiple of 64 keeping the working set near :data:`TILE_BYTES`."""
    rows = TILE_BYTES // (rule_nodes * 8 * _TILE_ARRAYS) // _TILE_ROWS * _TILE_ROWS
    return max(_TILE_ROWS, rows)


def _tiles(nodes: NodePredictions, n: int, height: int) -> list[IntArray]:
    """Row tiles in fold order, ``height`` rows each, and the data's last rows last.

    Every tile but the last holds a multiple of 64 rows.  The last holds the data's final
    ``64 + n mod 64`` rows in order (every row when there are fewer): the ``n mod 64`` rows an
    untiled ``(n, K)`` matrix-vector product leaves to its kernel's tail, behind 64 rows so
    that the product is never a one-row call, which NumPy hands to a dot product instead.
    """
    last = max(n - n % _TILE_ROWS - _TILE_ROWS, 0)
    stream = np.concatenate(nodes.tests)
    stream = stream[stream < last]
    tiles = [stream[start : start + height] for start in range(0, stream.size, height)]
    tiles.append(np.arange(last, n))
    return tiles


def _node_pass(
    curve: DoseResponse,
    density: Any,
    nodes: NodePredictions,
    rule: QuadratureRule,
    offset: int,
    cells: Sequence[_Cell],
    codes: IntArray,
    n_strata: int,
    *,
    floor: OutcomeFloor,
    fluctuation: Literal["logistic", "linear"],
    observe: bool,
) -> _NodeReading:
    """Each solved cell's per-row targeted plug-in on ``rule``, read a row tile at a time.

    Bitwise what the untiled pass gives at one BLAS thread: every step is entrywise except
    the plug-in's matrix-vector product, and the tiles keep each row in the kernel's grouped
    or tail part as the untiled matrix does (:func:`_tiles`).
    """
    n = codes.size
    k = rule.n_nodes
    height = _tile_height(k)
    node_weights = {cell.pair: curve.weight(cell.h, cell.a0, rule.nodes) for cell in cells}
    integral = {i: np.empty(n) for i, cell in enumerate(cells) if cell.solved}
    untargeted = {
        i: np.empty(n) for i, cell in enumerate(cells) if observe and not cell.observed_zero
    }
    zero = np.zeros(k, dtype=bool)
    minimum = np.full((n_strata, k), np.inf)
    inverse = np.zeros((n_strata, rule.weights.shape[0]))
    by_pair: dict[int, list[int]] = {}
    for i, cell in enumerate(cells):
        by_pair.setdefault(cell.pair, []).append(i)
    for rows in _tiles(nodes, n, height):
        q_block = nodes.block(rows, offset, offset + k)
        g_block = density._density_on(rows, rule.nodes)
        tile_codes = codes[rows]
        zero |= np.any(g_block[tile_codes < n_strata] <= 0.0, axis=0)
        for s in range(n_strata):
            chosen = tile_codes == s
            if chosen.all():
                np.minimum(minimum[s], g_block.min(axis=0), out=minimum[s])
            elif chosen.any():
                np.minimum(minimum[s], g_block[chosen].min(axis=0), out=minimum[s])
        inverse_block = inverse_density(g_block)
        # Every solved cell fluctuates the same initial values: one clipped logit per tile.
        log_odds = _clipped_logit(q_block, floor) if fluctuation == "logistic" else None
        # Pair by pair: the shift at a node is epsilon w(a_k), the same for every row.
        for pair, members in by_pair.items():
            weights = rule.weights[pair]
            node_weight = node_weights[pair]
            inverse[:, pair] += np.bincount(
                tile_codes, weights=inverse_block @ (weights * node_weight), minlength=n_strata
            )[:n_strata]
            for i in members:
                if i in untargeted:
                    untargeted[i][rows] = q_block @ weights
                if i not in integral:
                    continue
                targeted = (
                    _fluctuate(q_block, node_weight, cells[i].epsilon, fluctuation, floor)
                    if log_odds is None
                    else _fluctuate_from_logit(log_odds, node_weight, cells[i].epsilon)
                )
                integral[i][rows] = targeted @ weights
                del targeted
        del inverse_block, log_odds
    return _NodeReading(integral, untargeted, zero, minimum, inverse)


def node_memory(
    *, n: int, n_nodes: int, rule_nodes: int, width: int, cells: int, n_jobs: int, n_folds: int
) -> int:
    """Predicted peak bytes of a dose-response fit from its outcome fit to its band's end.

    The terms, each measured on the tiled pass (X106 D3): the per-fold node predictions,
    ``K n 8``, held throughout; above them, the larger of the outcome stage (one stacked
    prediction chunk of at most 64 MiB and 200,000 rows and its predictions, the fold's
    held-out covariates the chunks are filled from, and each fold's training copy of the
    design; with parallel jobs on a cross-fitted fit, a fold's predictions in each worker and
    in transfer) and
    the targeting stage (one row tile's working set, the cells' per-row arrays, and the
    band's multiplier buffer).  The held density, its knots and the learners' own
    training memory are outside it.  Measured peaks came to 0.80 to 0.87 of the
    prediction (X142 9z part A; 0.73 to 0.94 before, X106 D3).

    Parameters
    ----------
    n : int
        Rows.
    n_nodes : int
        Nodes of both rules, ``K``.
    rule_nodes : int
        Nodes of the larger rule, which sets the tile's width.
    width : int
        Columns of the outcome design.
    cells : int
        Pairs times strata.
    n_jobs : int
        Parallel jobs of the nuisance fits; ``-1`` (every core) and other negative values
        are resolved by :func:`joblib.effective_n_jobs`.
    n_folds : int
        Cross-fitting folds (one in sample).

    Returns
    -------
    int
        Bytes.
    """
    held = n_nodes * n * 8
    # One stacked chunk and its predictions, the fold's gathered covariates the chunks copy
    # from, and the fold fit's training copy of the design.
    fold_rows = -(-n // max(n_folds, 1))
    chunk_rows = min(
        _STACKED_BYTES // (8 * max(width, 1)) + 1, _STACKED_ROWS, fold_rows * (n_nodes + 1)
    )
    # The chunk, the learner's predictions and their clipped copy.
    chunk = 8 * chunk_rows * (width + 2)
    outcome = chunk + 8 * fold_rows * width + 2 * n * 8 * (width + 1)
    # joblib's count: -1 is every core, as the point guard reads it.
    jobs = max(1, int(effective_n_jobs(n_jobs)))
    if jobs > 1 and n_folds > 1:
        # In sample one fit runs in the calling process: no worker holds a copy.
        outcome += min(jobs, n_folds) * (2 * n_nodes * fold_rows * 8 + outcome)
    height = max(
        _TILE_ROWS, TILE_BYTES // (rule_nodes * 8 * _TILE_ARRAYS) // _TILE_ROWS * _TILE_ROWS
    )
    tile = _TILE_ARRAYS * rule_nodes * 8 * min(n, max(height, 2 * _TILE_ROWS - 1))
    per_cell = _CELL_ARRAYS * n * 8 * cells
    replicates = min(256, max(4, (32 << 20) // max(n * 8, 1)))
    band = 2 * replicates * n * 8 + 2 * n * 8 * cells
    return int(held + _MEMORY_MARGIN * max(outcome, tile + per_cell, band + per_cell))


def _pair_cell_name(h: float, a0: float, stratum: str | None) -> str:
    """The parameter name of one pair in one stratum, as the fit declares it."""
    return pair_name(h, a0) if stratum is None else f"{pair_name(h, a0)}[{stratum}]"


@dataclass(frozen=True)
class PairSupport:
    """The support of one declared pair.

    Parameters
    ----------
    name : str
        The pair's parameter name.
    bandwidth : float
        The declared bandwidth.
    dose : float
        The declared dose.
    stratum : str or None
        The baseline stratum's label, or ``None`` on a fit without strata.
    rows : int
        Positive-weight rows whose observed dose gets a nonzero kernel weight.
    kish : float
        The node Kish effective size of the clever covariate
        (:func:`~cleverly.dose_response.node_kish`), which the label reads.
    sample_kish : float
        The Kish effective size of the clever covariate at the observed doses, before the
        score-weight cap, a diagnostic: it runs high when the covariate is heavy-tailed.
    min_density : float
        The smallest fitted density over the loaded observed doses and the pair's nodes.
    max_covariate : float
        The largest absolute clever covariate, before the score-weight cap.
    capped_rows : int
        Rows whose score weight :func:`~cleverly.dose_response.cap_score_weight` clipped,
        each carrying more of the score's variance than every smaller row together.  It is
        nonzero on about one supported fit in ten in the tails of heavy-tailed dose laws, even
        with the true density, and the clipped row is the one a fitted density far too small
        would leave.
    below_floor : bool
        Whether :attr:`kish`, or :attr:`rows`, is below the declaration's floor.
    """

    name: str
    bandwidth: float
    dose: float
    stratum: str | None
    rows: int
    kish: float
    sample_kish: float
    min_density: float
    max_covariate: float
    capped_rows: int
    below_floor: bool


@dataclass(frozen=True)
class DoseNuisanceRecord:
    """The outcome regression at each row's observed dose, kept for the nuisance report.

    One prediction per row, not one per quadrature node, so the result grows by O(n) floats
    (the memory check before the fit counts the node predictions, which the result does not
    keep).

    Parameters
    ----------
    predictions : ndarray
        The outcome regression at each row's observed dose, on the scaled outcome: out of
        fold on a cross-fitted fit, in sample otherwise.
    outcome : ndarray
        The observed outcome, unscaled.
    weights : ndarray
        The observation weights.
    folds : ndarray
        Each row's validation fold.
    cross_fitted : bool
        Whether the predictions were made out of fold.
    family : str
        The outcome family: ``"binomial"`` for a binary outcome.
    scaler : OutcomeScaler
        The map of the outcome onto the scale the fit targeted on.
    learner_diagnostics : Any
        The outcome learner's Super Learner diagnostics, or ``None``.
    constant_folds : tuple of int
        The folds whose training outcomes held one value, so the regression there is a
        constant.
    """

    predictions: FloatArray = field(compare=False)
    outcome: FloatArray = field(compare=False)
    weights: FloatArray = field(compare=False)
    folds: Any = field(compare=False)
    cross_fitted: bool
    family: str
    scaler: OutcomeScaler
    learner_diagnostics: Any = field(default=None, compare=False)
    constant_folds: tuple[int, ...] = ()


@dataclass(frozen=True)
class DoseResponseResult(IntervalCheckMixin, Mapping[str, ParameterEstimate]):
    """A fitted kernel-smoothed dose-response curve.

    Parameters
    ----------
    curve : DoseResponse
        The declaration.
    estimates : dict
        One :class:`~cleverly.inference.ParameterEstimate` per pair, keyed by name.
    band : SimultaneousBands
        The simultaneous band over every declared pair.
    pair_support : tuple of PairSupport
        One entry per reported estimate, in report order: every pair, and within a fit with
        baseline strata every pair in every stratum.
    quadrature_shift : float
        The largest change of an estimate, relative to its standard error, when the
        quadrature nodes are doubled.
    scores : dict
        The mean weighted score of each pair's fluctuation at its solution.
    n_nodes : int
        The quadrature doses.
    alpha : float
        The significance level of the intervals and of the band.
    nuisance_record : DoseNuisanceRecord
        The outcome regression at the observed dose, which ``diagnostics.nuisance_models()``
        reads.
    warnings : tuple of str
        The fit's notes: a quadrature-doubling shift above tolerance, an accepted
        composition no registered study measures (an in-sample fit, observation weights),
        and pairs below the support floor.
    backend : str or None
        The dataframe library the fit's data arrived in, which :meth:`to_frame` returns by
        default.
    provenance : Provenance or None
        The fit's data and fold fingerprints, seed and run label.  On a fit through
        :class:`~cleverly.CausalStudy` it also holds the study protocol's fingerprint.
    identified_effect : IdentifiedEffect or None
        The identified question of a fit through :class:`~cleverly.CausalStudy`, or ``None``
        on a direct fit.
    method : TMLEMethod or None
        The method configuration of a fit through :class:`~cleverly.CausalStudy`, or
        ``None`` on a direct fit.
    parameter_keys : dict
        The structured identity of each pair's estimate, keyed by its name, on a fit through
        :class:`~cleverly.CausalStudy`; empty on a direct fit.
    fitted_learners : FittedLearners or None
        Each fold's fitted nuisance learners under ``keep_learners=True``
        (:class:`~cleverly.learners.kept.FittedLearners`), else ``None``.
    fit_warnings : tuple of FitWarning
        The package warnings the fit raised, in first-seen order.
    """

    curve: DoseResponse
    estimates: dict[str, ParameterEstimate]
    band: SimultaneousBands
    pair_support: tuple[PairSupport, ...]
    quadrature_shift: float
    scores: dict[str, float]
    n_nodes: int
    alpha: float
    nuisance_record: DoseNuisanceRecord = field(repr=False, compare=False)
    warnings: tuple[str, ...] = field(default=())
    backend: str | None = None
    provenance: Any = field(default=None, compare=False)
    identified_effect: Any = field(default=None, repr=False, compare=False)
    method: Any = field(default=None, compare=False)
    parameter_keys: dict[str, Any] = field(default_factory=dict, compare=False)
    fitted_learners: FittedLearners | None = field(default=None, repr=False, compare=False)
    fit_warnings: tuple[FitWarning, ...] = field(default=(), compare=False)
    #: Assessment results keyed by operation and normalized arguments. ``init=False``, so a
    #: mapping handed to the constructor by ``dataclasses.replace`` cannot answer for
    #: another fit.
    assessment_cache: AssessmentCache = field(
        default_factory=AssessmentCache, init=False, repr=False, compare=False
    )

    #: The assessment family: one declaration per assessment operation in
    #: :data:`cleverly.assessment.ASSESSMENT_CAPABILITIES`.
    assessment_family: ClassVar[str] = "dose_response"
    #: The method identity of the result.
    fitted_method: ClassVar[str] = "tmle"

    def __getitem__(self, name: str) -> ParameterEstimate:
        return self.estimates[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self.estimates)

    def __len__(self) -> int:
        return len(self.estimates)

    def _cache_token(self) -> dict[str, Any]:
        """The content an assessment cache key reads when this result is an argument."""
        return result_cache_token(self, alpha=self.alpha, n_nodes=self.n_nodes)

    @property
    def few_rows_pairs(self) -> tuple[str, ...]:
        """The supported pairs whose interval rests on few rows, in report order.

        A pair is listed when its ``effective_df`` is below 250, the value under which the
        summary prints a df. A few rows then carry most of the interval's uncertainty, and its
        coverage can stay below the nominal level. It is a display rule, not a support floor.
        """
        return tuple(
            cell.name for cell in self.pair_support if _few_rows(self.estimates[cell.name])
        )

    @property
    def band_shortfalls(self) -> tuple[str, ...]:
        """The pairs whose own interval reaches past the band on at least one side.

        In report order, pairs below the support floor included. The pairs' intervals carry a
        small-sample correction and the band carries none, so a band can be the narrower one.
        For a statement about all pairs, take the further limit on each side at these pairs.
        """
        return _past_band(self.estimates, self.band, [cell.name for cell in self.pair_support])

    # ------------------------------------------------------------- assessment

    @property
    def diagnostics(self) -> Any:
        """The support, score, outcome-regression and influence diagnostics of the fit."""
        from ..assessment import DiagnosticsFacade

        return DiagnosticsFacade(self)

    @property
    def sensitivity(self) -> Any:
        """The sensitivity-analysis facade, whose every row refuses on this fit."""
        from ..assessment import SensitivityFacade

        return SensitivityFacade(self)

    @property
    def replayability(self) -> Any:
        """Which assessment operations survive from the stored fit."""
        from ..assessment import replayability

        return replayability(self)

    def validate(self) -> Any:
        """Run the inexpensive default battery without refitting.

        Returns
        -------
        ValidationReport
            One item per validated check, read off the stored fit.
        """
        from ..assessment import validate_result

        return validate_result(self)

    def assess(
        self,
        *,
        include_refits: bool = False,
        include_retargets: bool = False,
        arguments: Mapping[str, Mapping[str, Any]] | None = None,
        random_state: int | None = None,
    ) -> Any:
        """Run the applicable post-fit assessment battery.

        No refutation or sensitivity analysis is implemented for a dose-response curve, so
        those rows report their refusals.

        Parameters
        ----------
        include_refits : bool
            Run requested operations that refit nuisance models.
        include_retargets : bool
            Include moderate retargets.
        arguments : mapping or None
            Per-operation keyword arguments.
        random_state : int or None
            Common seed for stochastic refit operations.

        Returns
        -------
        AssessmentReport
            Validation, diagnostics, and sensitivity in one report.
        """
        from ..assessment import assess_result

        return assess_result(
            self,
            include_refits=include_refits,
            include_retargets=include_retargets,
            arguments=arguments,
            random_state=random_state,
        )

    def estimate(self, h: float, a0: float, stratum: str | None = None) -> ParameterEstimate:
        """The estimate at one declared pair.

        Parameters
        ----------
        h : float
            A declared bandwidth.
        a0 : float
            A declared dose.
        stratum : str or None
            The stratum label, such as ``"V=1"``, on a fit with baseline strata.

        Returns
        -------
        ParameterEstimate
            The estimate.

        Raises
        ------
        KeyError
            When no declared pair has exactly this bandwidth and dose, and no declared pair
            has the parameter name :func:`cleverly.dose_response.pair_name` gives them.

        Notes
        -----
        A pair matches by exact float equality first, then by its declared name, which
        formats each number to ten significant digits and is unique within a declaration.
        No tolerance is applied: two declared doses can be close in relative terms and
        still be different estimands.
        """
        cells = [cell for cell in self.pair_support if cell.stratum == stratum]
        for cell in cells:
            if cell.bandwidth == h and cell.dose == a0:
                return self.estimates[cell.name]
        named = [cell for cell in cells if cell.name == _pair_cell_name(h, a0, stratum)]
        if len(named) == 1:
            return self.estimates[named[0].name]
        raise KeyError(
            f"no declared pair with bandwidth {h!r}, dose {a0!r} and stratum {stratum!r}"
        )

    def to_frame(self, backend: str | None = None) -> Any:
        """One row per pair: the estimate, its pointwise interval, the band and the support.

        Parameters
        ----------
        backend : str or None
            The dataframe library, or ``None`` for the library the fit's data arrived in.

        Returns
        -------
        DataFrame
            Columns ``bandwidth``, ``dose`` and ``stratum`` (on a fit with strata), then the
            columns of :meth:`ParameterEstimate.to_dict <cleverly.ParameterEstimate.to_dict>`
            (``estimand``, ``psi``, ``support``, ``std_err``, ``ci_lower``, ``ci_upper``,
            ``p_value``, the scale, interval-scale, inference-status and support reason
            columns), then the band's columns, ``past_band``, ``rows``, ``kish`` and
            ``low_support``. ``past_band`` marks a pair whose own interval reaches past the band
            on at least one side (:attr:`band_shortfalls`). The
            band's columns are ``band_lower`` and ``band_upper``, its limits, and
            ``band_support``, ``band_support_reason``, ``band_support_evidence`` and
            ``band_support_limits``, the label of the band as a whole
            (``result.band.support``). That label can be ``experimental`` where the pair's own
            ``support`` is ``supported``.
        """
        stratified = any(cell.stratum is not None for cell in self.pair_support)
        rows = [self.estimates[support.name].to_dict() for support in self.pair_support]
        keys = list(dict.fromkeys(key for row in rows for key in row))
        columns: dict[str, list[Any]] = {
            "bandwidth": [support.bandwidth for support in self.pair_support],
            "dose": [support.dose for support in self.pair_support],
        }
        if stratified:
            columns["stratum"] = [support.stratum for support in self.pair_support]
        columns.update({key: [row.get(key) for row in rows] for key in keys})
        columns.update(band_columns(self.band, [s.name for s in self.pair_support], "band"))
        past = set(self.band_shortfalls)
        columns["past_band"] = [support.name in past for support in self.pair_support]
        columns["rows"] = [support.rows for support in self.pair_support]
        columns["kish"] = [support.kish for support in self.pair_support]
        columns["low_support"] = [support.below_floor for support in self.pair_support]
        return frame_from_dict(columns, backend=backend or self.backend)

    def summary(self, *, detail: Detail = "short") -> Summary:
        """The estimate of each pair, its interval and band, and what the fit rests on.

        Parameters
        ----------
        detail : {"short", "full"}, default="short"
            ``"full"`` adds the assumptions, the settings and the study description.

        Returns
        -------
        Summary
            The summary. It prints as text and renders as HTML in a notebook.
        """
        from ._dose_response_summary import dose_response_summary

        return dose_response_summary(self, check_detail(detail))

    def _repr_html_(self) -> str:
        return self.summary().as_html()

    def save(self, path: Any) -> Any:
        """Write this result to a trusted joblib artifact; see :func:`cleverly.load`.

        Parameters
        ----------
        path : path-like
            Destination file.

        Returns
        -------
        Path
            The destination path, as given.
        """
        from .serialize import save as _save

        return _save(self, path)

    def __repr__(self) -> str:
        return (
            f"DoseResponseResult(pairs={len(self.curve.pairs)}, "
            f"bandwidths={len(self.curve.bandwidths)}, doses={len(self.curve.doses)})"
        )


@dataclass(frozen=True)
class DoseResponseSupportReport:
    """The support of every declared pair: the fit's stored records, restated.

    No pair passes or fails: the node Kish floor bounds a label measured on simulated laws, not a
    positivity test of this sample, and a pair below it already carries the experimental
    ``low_dose_support_plugin`` interval (roadmap X95).

    Parameters
    ----------
    pairs : tuple of PairSupport
        One record per reported estimate, in report order.
    support_floor : float
        The declaration's node Kish floor.
    quadrature_shift : float
        The largest change of an estimate, in standard errors, when the quadrature nodes are
        doubled.
    effective_df : tuple of float or None
        The degrees of freedom each pair's interval reads, in the order of ``pairs``: small when
        a few rows carry most of its uncertainty.
    backend : str or None
        The dataframe library :meth:`to_frame` returns by default.
    """

    pairs: tuple[PairSupport, ...]
    support_floor: float
    quadrature_shift: float
    effective_df: tuple[float | None, ...]
    backend: str | None = None

    @property
    def below_floor(self) -> int:
        """The number of pairs whose node Kish size is below the floor."""
        return sum(1 for pair in self.pairs if pair.below_floor)

    @property
    def min_kish(self) -> float:
        """The smallest node Kish effective size of any pair."""
        return min(float(pair.kish) for pair in self.pairs)

    @property
    def capped_pairs(self) -> int:
        """The number of pairs whose score-weight cap clipped at least one row."""
        return sum(1 for pair in self.pairs if pair.capped_rows > 0)

    def to_frame(self, backend: str | None = None) -> Any:
        """One row per pair: its rows, Kish sizes, smallest density and largest covariate.

        Parameters
        ----------
        backend : str or None
            The dataframe library, or ``None`` for the fit's.

        Returns
        -------
        DataFrame
            Columns ``name``, ``bandwidth``, ``dose``, ``stratum``, ``rows``, ``kish`` (the node
            Kish the label reads), ``sample_kish``, ``min_density``, ``max_covariate``,
            ``capped_rows``, ``below_floor`` and ``effective_df``.
        """
        names = (
            "name",
            "bandwidth",
            "dose",
            "stratum",
            "rows",
            "kish",
            "sample_kish",
            "min_density",
            "max_covariate",
            "capped_rows",
            "below_floor",
        )
        return frame_from_dict(
            {
                **{name: [getattr(pair, name) for pair in self.pairs] for name in names},
                "effective_df": list(self.effective_df),
            },
            backend=backend or self.backend,
        )

    def __repr__(self) -> str:
        return (
            f"DoseResponseSupportReport(pairs={len(self.pairs)}, "
            f"min_kish={self.min_kish:.3g}, below_floor={self.below_floor}, "
            f"capped_pairs={self.capped_pairs})"
        )


@dataclass(frozen=True)
class DoseResponseScoreReport:
    """Each pair's fluctuation score against the package's score threshold.

    The score is the mean weighted score of the pair's fluctuation at its solution, on the
    scaled outcome.  The threshold is
    :func:`~cleverly.validation.score.score_threshold` at the largest finite scaled standard
    error of the pairs.  The fit refuses a pair whose fluctuation did not solve its score to
    about ``1e-6 * sd / sqrt(n)``, against a threshold of about ``1e-3 * sd / n``, so below
    about a million rows a stored fit passes and the report restates convergence.

    Parameters
    ----------
    names : tuple of str
        The pairs, in report order.
    scores : ndarray
        Each pair's score on the scaled outcome.
    std_errors : ndarray
        Each pair's plug-in standard error, divided by the outcome scaler's range.
    threshold : float
        The magnitude a score may reach and pass.
    tolerance : float
        The relative tolerance of the threshold.
    backend : str or None
        The dataframe library :meth:`to_frame` returns by default.
    """

    names: tuple[str, ...]
    scores: FloatArray = field(compare=False)
    std_errors: FloatArray = field(compare=False)
    threshold: float
    tolerance: float
    backend: str | None = None

    @property
    def ratios(self) -> FloatArray:
        """Each pair's ``abs(score) / threshold``."""
        return np.asarray(np.abs(self.scores) / self.threshold, dtype=float)

    @property
    def passed(self) -> bool:
        """Whether every pair's score is within the threshold."""
        return bool(np.all(self.ratios <= 1.0))

    def to_frame(self, backend: str | None = None) -> Any:
        """One row per pair: its score, scaled standard error, ratio and verdict.

        Parameters
        ----------
        backend : str or None
            The dataframe library, or ``None`` for the fit's.

        Returns
        -------
        DataFrame
            Columns ``name``, ``score``, ``scaled_std_error``, ``ratio``, ``threshold`` and
            ``passed``.
        """
        ratios = self.ratios
        return frame_from_dict(
            {
                "name": list(self.names),
                "score": np.asarray(self.scores, dtype=float),
                "scaled_std_error": np.asarray(self.std_errors, dtype=float),
                "ratio": ratios,
                "threshold": np.full(len(self.names), self.threshold),
                "passed": ratios <= 1.0,
            },
            backend=backend or self.backend,
        )

    def __repr__(self) -> str:
        worst = float(np.max(self.ratios)) if len(self.names) else float("nan")
        return (
            f"DoseResponseScoreReport(pairs={len(self.names)}, worst_ratio={worst:.3g}, "
            f"passed={self.passed})"
        )


def dose_support_report(result: DoseResponseResult) -> DoseResponseSupportReport:
    """The support report of a dose-response fit, read off its stored pair records.

    Parameters
    ----------
    result : DoseResponseResult
        The fit.

    Returns
    -------
    DoseResponseSupportReport
        The pairs' records and degrees of freedom, the floor and the quadrature shift.
    """
    return DoseResponseSupportReport(
        pairs=result.pair_support,
        support_floor=float(result.curve.support_floor),
        quadrature_shift=float(result.quadrature_shift),
        effective_df=tuple(
            result.estimates[pair.name].effective_df for pair in result.pair_support
        ),
        backend=result.backend,
    )


def dose_score_report(result: DoseResponseResult, *, tolerance: float) -> DoseResponseScoreReport:
    """The score report of a dose-response fit, on the scaled outcome.

    Parameters
    ----------
    result : DoseResponseResult
        The fit.
    tolerance : float
        The relative tolerance of :func:`~cleverly.validation.score.score_threshold`.

    Returns
    -------
    DoseResponseScoreReport
        Each pair's stored score against the threshold.
    """
    from ..validation.score import score_threshold

    names = tuple(result.scores)
    scale = float(result.nuisance_record.scaler.range)
    # ``plugin_std_error`` is readable on a pair below the floor too, whose ``std_error``
    # refuses; the score lives on the scaled outcome, so its standard error does as well.
    std_errors = np.array([result.estimates[name].plugin_std_error / scale for name in names])
    n = int(np.asarray(result.nuisance_record.predictions).size)
    return DoseResponseScoreReport(
        names=names,
        scores=np.array([float(result.scores[name]) for name in names]),
        std_errors=std_errors,
        threshold=score_threshold(std_errors, n, tolerance=tolerance),
        tolerance=float(tolerance),
        backend=result.backend,
    )


def dose_nuisance_report(result: DoseResponseResult) -> Any:
    """The fit of the outcome regression at the observed dose.

    Read through the point report's own helpers, with the evaluation basis set from the
    folds: out of fold on a cross-fitted fit, in sample otherwise.  No report of the dose
    density is built; the point report of a continuous treatment builds none either.

    Parameters
    ----------
    result : DoseResponseResult
        The fit.

    Returns
    -------
    NuisanceDiagnostics
        One ``outcome`` model report.
    """
    from ..validation.nuisance import (
        TMLE_CONSTANT_TARGET_IN_FOLD,
        EvaluationBasis,
        NuisanceDiagnostics,
        _binary_report,
        _continuous_report,
    )

    record = result.nuisance_record
    if record.family == "binomial":
        report = _binary_report(
            "outcome",
            record.predictions,
            record.outcome,
            record.weights,
            record.learner_diagnostics,
            folds=record.folds,
            cluster=None,
        )
        if record.constant_folds:
            report = replace(
                report,
                fold_omission=TMLE_CONSTANT_TARGET_IN_FOLD,
                omitted_folds=record.constant_folds,
            )
    else:
        report = _continuous_report(
            "outcome",
            record.predictions,
            record.scaler.scale(record.outcome),
            record.weights,
            record.learner_diagnostics,
        )
    evaluation: EvaluationBasis = "out_of_fold" if record.cross_fitted else "in_sample"
    return NuisanceDiagnostics(
        models=(replace(report, evaluation=evaluation),),
        evaluation=evaluation,
        backend=result.backend,
    )


#: A dose with fewer distinct values than this is refused as discrete.
MIN_DISTINCT_DOSES: Final[int] = 20


def dose_response_preflight(data: CausalData, curve: DoseResponse) -> None:
    """Refuse, before any learner, a dose-response fit the data or the declaration cannot carry.

    :class:`DoseResponseTMLE` and ``CausalStudy.identify`` of a
    :class:`~cleverly.study.DoseResponseCurve` both run it, so both refuse alike.  The checks
    run in this order: one continuous dose, at least :data:`MIN_DISTINCT_DOSES` distinct doses,
    no clustered rows, no declared treatment mechanism, no second mechanism, no declared dose
    atoms, a dose interval inside the observed dose range, and a declared conditional support
    that holds every observed dose and every pair's kernel on every row.

    Parameters
    ----------
    data : CausalData
        The prepared data.
    curve : DoseResponse
        The declaration.

    Raises
    ------
    CapabilityError
        If the data or the declaration is not supported.
    DataError
        If the dose interval leaves the observed dose range, or an observed dose lies outside
        its row's declared support.
    """
    _refuse_unsupported(data)
    lower, upper = curve.support
    observed = _positive_doses(data)
    qualifier = " among rows with positive weight" if observed.size < data.n else ""
    observed_low, observed_high = float(observed.min()), float(observed.max())
    if lower < observed_low or upper > observed_high:
        raise DataError(
            f"the dose interval [{lower:g}, {upper:g}] must lie inside the observed dose "
            f"range{qualifier} [{observed_low:g}, {observed_high:g}]: the fitted density is zero "
            "outside it. Declare the interval with a margin inside the expected range."
        )
    from ..interventions.policy import refuse_unsupported_doses

    kernels = []
    for (h, a0), name in zip(curve.pairs, curve.names, strict=True):
        kernels.append((name, max(a0 - h, lower), min(a0 + h, upper)))
    refuse_unsupported_doses(
        data,
        kernels,
        subject="doses inside the kernel of pair(s)",
        reason=(
            "the smoothed curve at those pairs averages the outcome regression over doses "
            "those rows cannot receive"
        ),
        alternative=(
            "Narrow the bandwidths or move the doses so every pair's kernel lies inside each "
            "row's declared support."
        ),
    )


def _positive_doses(data: CausalData) -> FloatArray:
    rows = positive_rows(data.weights)
    doses = np.asarray(data.treatment, dtype=float)
    return doses if rows is None else doses[rows]


def _refuse_unsupported(data: CausalData) -> None:
    if not data.is_continuous_treatment or data.treatment_kind == "vector":
        raise CapabilityError(
            "a dose-response curve needs one continuous treatment; pass "
            'treatment_kind="continuous"',
            reason=RefusalReason.INVALID_DECLARATION,
        )
    observed = _positive_doses(data)
    distinct = np.unique(observed).size
    if distinct < MIN_DISTINCT_DOSES:
        qualifier = " among rows with positive weight" if observed.size < data.n else ""
        raise CapabilityError(
            f"the dose takes only {distinct} distinct values{qualifier}: a smoothed curve "
            "integrates the "
            "outcome regression over every dose in the interval, and a discrete dose has no "
            "density between its values. Fit the levels as arms with TMLE instead.",
            reason=RefusalReason.INVALID_DECLARATION,
        )
    if data.replicates is not None:
        raise CapabilityError(
            "a dose-response curve does not yet support a replicate design: the design's PSUs "
            "are its clusters, and its pointwise intervals and band would need the package's "
            "few-cluster rule on the design's degrees of freedom (roadmap X95).",
            reason=RefusalReason.IMPLEMENTATION_GAP,
            alternative=(
                "Fit the dose at chosen levels with TMLE(policies=...), which reads replicates=."
            ),
            roadmap="X95",
        )
    if data.cluster is not None:
        raise CapabilityError(
            "a dose-response curve does not yet support clustered rows: its intervals and "
            "band would need the package's few-cluster rule (roadmap X95).",
            reason=RefusalReason.IMPLEMENTATION_GAP,
            alternative="Fit without id= only if the rows are independent.",
            roadmap="X95",
        )
    if data.known_treatment is not None:
        raise CapabilityError(
            "a dose-response curve fits its own dose density; a declared treatment mechanism "
            "is not supported",
            reason=RefusalReason.IMPLEMENTATION_GAP,
            alternative="Fit without the declared mechanism.",
            roadmap="X95",
        )
    if data.has_missing_outcome or data.has_intermediate or data.has_missing_treatment:
        raise CapabilityError(
            "a dose-response curve does not yet support a missing outcome, a missing "
            "treatment or an intermediate variable: the second mechanism would have to be "
            "evaluated at every quadrature dose.",
            reason=RefusalReason.IMPLEMENTATION_GAP,
            alternative="Fit the complete cases only if missingness is ignorable.",
            roadmap="X10",
        )
    if data.dose_atoms:
        raise CapabilityError(
            "a dose-response curve on a treatment with declared dose atoms is not supported",
            reason=RefusalReason.IMPLEMENTATION_GAP,
            alternative="Declare the dose without atoms.",
            roadmap="X95",
        )


#: The registered study that measures :class:`DoseResponseTMLE`.
DOSE_RESPONSE_STUDY: Final[str] = "dose-response"

#: The fold count the registered study ran, on one split with pooled targeting. A split with fewer
#: folds trains each nuisance on fewer rows, so its fit reads ``experimental`` (X310).
DOSE_RESPONSE_MEASURED_FOLDS: Final[int] = 5

#: The configurations the registered ``dose-response`` study measures, keyed by
#: ``(outcome, fluctuation, strata)``, each with the scenario that measures it.  Every scenario
#: fits cross-fitted nuisances on iid, unweighted rows with complete outcomes.  A configuration
#: outside this table, an in-sample fit or observation weights read experimental.
DOSE_RESPONSE_MEASURED: Final[Mapping[tuple[str, str, bool], str]] = {
    ("binary", "logistic", False): "binary, tail",
    ("binary", "logistic", True): "strata",
    ("continuous", "linear", False): "gaussian",
}

#: The pairs and the sample size of each of those scenarios.
DOSE_RESPONSE_SCENARIO_SIZES: Final[Mapping[str, tuple[int, int]]] = {
    "binary": (15, 4_000),
    "tail": (1, 1_000),
    "strata": (6, 8_000),
    "gaussian": (5, 4_000),
}

#: The registered study that measures the pairs' current interval, the skew-widened t, near the
#: support floor: these pairs, written ``(bandwidth, dose)``, at this size, in these
#: configurations.  It is never the evidence of the band or of a stratified pair, whose limits quote
#: the one stratified cell that it reports without a gate.
DOSE_RESPONSE_NEAR_FLOOR_STUDY: Final[str] = "dose-response-near-floor"
DOSE_RESPONSE_NEAR_FLOOR_PAIRS: Final[tuple[tuple[float, float], ...]] = (
    (1.0, 0.1),
    (1.0, 4.9),
    (0.5, 0.25),
    (0.5, 4.75),
)
DOSE_RESPONSE_NEAR_FLOOR_ROWS: Final[int] = 2_000
#: The lowest and highest coverage of the shipped interval over those pairs, by outcome, as the
#: labels quote it.  ``tests/unit/test_dose_response_near_floor_design.py`` holds each to the run.
DOSE_RESPONSE_NEAR_FLOOR_COVERAGE: Final[dict[str, tuple[float, float]]] = {
    "binary": (0.946, 0.952),
    "continuous": (0.957, 0.962),
}
#: The coverage of the one stratified pair the study reports, at n = 8,000 with learned nuisances.
DOSE_RESPONSE_NEAR_FLOOR_STRATUM_COVERAGE: Final[tuple[float, float, float]] = (
    0.940,
    0.930,
    0.949,
)
DOSE_RESPONSE_NEAR_FLOOR_MEASURED: Final[frozenset[tuple[str, str, bool]]] = frozenset(
    {("binary", "logistic", False), ("continuous", "linear", False)}
)

#: The one configuration whose simultaneous band the study measures (the band cell, on 15
#: pairs of the binary declaration).  A band of any other configuration reads experimental.
DOSE_RESPONSE_BAND_MEASURED: Final[tuple[str, str, bool]] = ("binary", "logistic", False)

#: The one property cell that measures the band's joint coverage: its scenario, its rows and
#: the pairs its band covers.  The ``tail`` scenario shares the configuration but fits one pair,
#: so it measures a pointwise interval and says nothing about a band.
DOSE_RESPONSE_BAND_SCENARIO: Final[str] = "binary"
DOSE_RESPONSE_BAND_ROWS: Final[int] = 4_000
DOSE_RESPONSE_BAND_PAIRS: Final[int] = 15

#: The multiplier draws the band cell measured: the Mammen multiplier at the default draw count,
#: as band-finite-sample Wave 2 regenerated it.  The band stays on the identity scale, because
#: the curve's estimates carry no range (:func:`make_estimate` gets no ``bounds``), so the
#: default ``band_scale="logit"`` has nothing to map and its limits can leave [0, 1].  A band
#: with fewer draws reads experimental.
DOSE_RESPONSE_BAND_DRAWS: Final[int] = DEFAULT_N_REPLICATES

#: The one smoothing kernel the registered study measures: every scenario declares the default
#: Epanechnikov kernel.  A curve that smooths with another kernel reads experimental.  The
#: ``dose-response-npcausal`` comparator fits the triweight kernel, but on a law whose curve is a
#: line, where kernel bias is zero by construction, so it measures nothing kernel-specific.
DOSE_RESPONSE_KERNEL: Final[str] = "epanechnikov"


def _few_rows(estimate: ParameterEstimate) -> bool:
    """Whether a supported pair's df is below the value under which the summary prints it."""
    df = estimate.effective_df
    return estimate.support.label == "supported" and df is not None and df < DF_SHOWN_BELOW


def _few_rows_limit(estimate: ParameterEstimate) -> str:
    """The limit a supported pair carries when a few rows set its interval's width."""
    assert estimate.effective_df is not None
    return (
        "A few rows carry most of this interval's uncertainty (df "
        f"{distinct_texts(estimate.effective_df, DF_SHOWN_BELOW, spec='.1f')[0]}), because of a "
        "large dose weight or an uncommon or extreme outcome. Coverage can then stay below the "
        "nominal level, and when the curve is skewed the misses fall mostly on one side. More "
        "rows near this dose help. A wider bandwidth can also help, but it estimates a more "
        "smoothed mean."
    )


def _past_band(
    estimates: Mapping[str, ParameterEstimate], band: SimultaneousBands, names: Sequence[str]
) -> tuple[str, ...]:
    """The ``names`` whose own interval reaches past the band's on at least one side."""
    past = []
    for name in names:
        low, high = estimates[name].ci
        band_low, band_high = band.bands[name]
        if low < band_low or high > band_high:
            past.append(name)
    return tuple(past)


def _shortfall_limit(names: Sequence[str]) -> str:
    """The limit a band carries when the pairs ``names`` have intervals that pass it."""
    return (
        f"At {', '.join(names)} the pair's own interval reaches past this band on at least one "
        "side. For a statement about all pairs, take the further limit on each side there. For "
        "one pair chosen before the fit, read its own interval."
    )


def _pair_limits(configuration: tuple[str, str, bool]) -> tuple[str, ...]:
    """What the registered cells of one configuration measured, a sentence for each study."""
    general = "One law family on a declared interval. The default learner library is not measured."
    if configuration not in DOSE_RESPONSE_MEASURED:
        return (general,)
    before = (
        "declared sieve learners, under the normal Wald interval, which the current interval "
        "contains"
    )
    if configuration[2]:
        pairs, n = DOSE_RESPONSE_SCENARIO_SIZES["strata"]
        coverage, low, high = DOSE_RESPONSE_NEAR_FLOOR_STRATUM_COVERAGE
        cells = [
            f"Measured at n = {n:,} over {pairs // 2} doses at one bandwidth in each of two "
            f"strata, with {before}.",
            "At bandwidth 1 and dose 0.25 in one stratum, at n = 8,000 with declared sieve "
            f"learners, the current interval covered {coverage:.3f} (99% interval {low:.3f} to "
            f"{high:.3f}), below the nominal 0.95 ({DOSE_RESPONSE_NEAR_FLOOR_STUDY}, reported "
            "without a gate).",
        ]
    elif configuration[0] == "binary":
        pairs, n = DOSE_RESPONSE_SCENARIO_SIZES["binary"]
        _, small = DOSE_RESPONSE_SCENARIO_SIZES["tail"]
        cells = [
            f"Measured over {pairs} (bandwidth, dose) pairs at n = {n:,} and at one pair near "
            f"the support floor at n = {small:,}, with {before}."
        ]
    else:
        pairs, n = DOSE_RESPONSE_SCENARIO_SIZES["gaussian"]
        cells = [f"Measured over {pairs} doses at one bandwidth at n = {n:,}, with {before}."]
    if configuration in DOSE_RESPONSE_NEAR_FLOOR_MEASURED:
        low, high = DOSE_RESPONSE_NEAR_FLOOR_COVERAGE[configuration[0]]
        cells.append(
            f"Measured near the support floor at {len(DOSE_RESPONSE_NEAR_FLOOR_PAIRS)} "
            f"(bandwidth, dose) pairs at n = {DOSE_RESPONSE_NEAR_FLOOR_ROWS:,}, with the true "
            "outcome regression and a near-exact dose density: the current interval covered "
            f"{low:.3f} to {high:.3f}."
        )
    return (general, *cells, "Another size or pair extrapolates from those cells.")


def _measured_reason(configuration: tuple[str, str, bool]) -> str:
    """Why a measured configuration's pairs read supported: its cells, by study."""
    scenario = DOSE_RESPONSE_MEASURED[configuration]
    sizes = [DOSE_RESPONSE_SCENARIO_SIZES[name] for name in scenario.split(", ")]
    cells = " and ".join(
        f"{pairs} {'pair' if pairs == 1 else 'pairs'} at n = {n:,}" for pairs, n in sizes
    )
    text = (
        f"The registered {DOSE_RESPONSE_STUDY} study measures this configuration at {cells} "
        f"(scenario {scenario})"
    )
    if configuration not in DOSE_RESPONSE_NEAR_FLOOR_MEASURED:
        return f"{text}."
    return (
        f"{text}, and the registered {DOSE_RESPONSE_NEAR_FLOOR_STUDY} study at "
        f"{len(DOSE_RESPONSE_NEAR_FLOOR_PAIRS)} pairs near the support floor at "
        f"n = {DOSE_RESPONSE_NEAR_FLOOR_ROWS:,}."
    )


def dose_response_support(
    *,
    outcome: str,
    fluctuation: str,
    strata: bool,
    n_folds: int,
    weighted: bool,
    n_replicates: int = DEFAULT_N_REPLICATES,
    restricted_mechanism: bool = False,
    multiplier_kind: str = DEFAULT_KIND,
    band_reference: str = DEFAULT_BAND_REFERENCE,
    kernel: str = DOSE_RESPONSE_KERNEL,
    support_floor: float = DEFAULT_SUPPORT_FLOOR,
    few_events: str | None = None,
) -> tuple[Support, Support]:
    """The support of a dose-response fit's pointwise intervals and of its band.

    A fit's intervals read ``supported`` when its configuration is one of
    :data:`DOSE_RESPONSE_MEASURED` and it is cross-fitted on at least
    :data:`DOSE_RESPONSE_MEASURED_FOLDS` folds, unweighted, smooths with
    :data:`DOSE_RESPONSE_KERNEL`, keeps a support floor of at least the default, and fits its
    dose density on every adjustment column.  Its band reads ``supported`` when, in addition, the
    configuration is :data:`DOSE_RESPONSE_BAND_MEASURED` and the band is the Mammen multiplier
    band with the normal reference at at least :data:`DOSE_RESPONSE_BAND_DRAWS` draws.  Otherwise
    each reads ``experimental``, with every reason that applies.  A pair below the support
    floor is experimental whatever this returns (status ``low_dose_support_plugin``).

    Parameters
    ----------
    outcome : {"binary", "continuous"}
        The outcome type.
    fluctuation : {"logistic", "linear"}
        The submodel on the scaled outcome.
    strata : bool
        Whether the fit reports one curve per baseline stratum.
    n_folds : int
        The realized folds of the fit's split, ``1`` for an in-sample fit.
    weighted : bool
        Whether the rows carry observation weights.
    n_replicates : int, default=10_000
        The multiplier draws behind the band.
    restricted_mechanism : bool, default=False
        Whether the dose density reads a declared proper subset of the adjustment columns
        (``PointTreatment(treatment_adjustment=)``).
    multiplier_kind : {"mammen", "rademacher", "normal"}, default="mammen"
        The multiplier distribution behind the band.
    band_reference : {"normal", "t"}, default="normal"
        The reference distribution of the band's critical values.
    kernel : {"epanechnikov", "triweight", "uniform"}, default="epanechnikov"
        The smoothing kernel of the declaration.
    support_floor : float, default=60.0
        The node-Kish and row-count floor below which a pair reads experimental.  The study
        measured the ``supported`` label at the default floor only and validates no lower one,
        so a lower floor reads experimental; a higher floor is stricter and keeps the label.
    few_events : str or None, default=None
        The sentence of :func:`~cleverly._support.few_event_reason` for the outcome floor of the
        logistic fluctuation, or ``None`` when the floor has enough events.

    Returns
    -------
    tuple of Support
        The support of each pair's estimate, then the support of the band.

    Examples
    --------
    >>> from cleverly.estimators.dose_response import dose_response_support
    >>> pairs, band = dose_response_support(
    ...     outcome="continuous", fluctuation="linear", strata=False,
    ...     n_folds=5, weighted=False,
    ... )
    >>> pairs.label, band.label
    ('supported', 'experimental')
    """
    configuration = (outcome, fluctuation, bool(strata))
    reasons: list[str] = []
    if n_folds < 2:
        reasons.append(
            "The fit is in-sample, and the registered study measures cross-fitted fits only."
        )
    elif n_folds < DOSE_RESPONSE_MEASURED_FOLDS:
        reasons.append(
            f"The fit's split has {n_folds} folds; the registered {DOSE_RESPONSE_STUDY} study "
            f"measured no fewer than {DOSE_RESPONSE_MEASURED_FOLDS}."
        )
    if weighted:
        reasons.append("No registered study measures a dose-response curve with weighted rows.")
    if restricted_mechanism:
        reasons.append(
            "No registered study measures a dose-response curve whose dose density reads a "
            "declared subset of the adjustment columns (treatment_adjustment=)."
        )
    if kernel != DOSE_RESPONSE_KERNEL:
        reasons.append(
            f"The registered {DOSE_RESPONSE_STUDY} study measures the {DOSE_RESPONSE_KERNEL} "
            f"kernel only, and this curve smooths with the {kernel} kernel."
        )
    if support_floor < DEFAULT_SUPPORT_FLOOR:
        declared, measured = distinct_texts(support_floor, DEFAULT_SUPPORT_FLOOR, spec="g")
        reasons.append(
            f"The support floor is {declared}, below the {measured} the "
            f"registered {DOSE_RESPONSE_STUDY} study measured, so pairs with less node "
            "support than any measured pair would read supported."
        )
    if few_events is not None:
        reasons.append(f"{few_events}. {FLOOR_ALTERNATIVE}")
    if configuration not in DOSE_RESPONSE_MEASURED:
        strata_words = " with baseline strata" if strata else ""
        reasons.append(
            f"No registered study measures a {outcome} outcome with the {fluctuation} "
            f"fluctuation{strata_words}: the dose-response study measures a binary outcome with "
            "the logistic fluctuation, with and without strata, and a continuous outcome with "
            "the linear fluctuation."
        )
    learners = (
        "One law family on a declared interval, with declared sieve learners. The default "
        "learner library is not measured."
    )
    limits = _pair_limits(configuration)
    band_limits = (
        learners,
        f"Joint coverage was measured at n = {DOSE_RESPONSE_BAND_ROWS:,} for one family of "
        f"{DOSE_RESPONSE_BAND_PAIRS} (bandwidth, dose) pairs only. A band at another sample size "
        "or over other pairs extrapolates from that cell.",
        "The band is built on the identity scale, so its limits can leave the outcome's range.",
        "The band carries no small-sample correction.",
    )
    if reasons:
        text = " ".join(reasons)
        return (
            Support("experimental", text, limits=limits),
            Support("experimental", text, limits=band_limits),
        )
    pairs = Support(
        "supported",
        _measured_reason(configuration),
        (DOSE_RESPONSE_STUDY, DOSE_RESPONSE_NEAR_FLOOR_STUDY)
        if configuration in DOSE_RESPONSE_NEAR_FLOOR_MEASURED
        else (DOSE_RESPONSE_STUDY,),
        limits=limits,
    )
    if configuration == DOSE_RESPONSE_BAND_MEASURED:
        if (multiplier_kind, band_reference) != (DEFAULT_KIND, DEFAULT_BAND_REFERENCE):
            return pairs, Support(
                "experimental",
                f"The registered {DOSE_RESPONSE_STUDY} study measured the Mammen multiplier "
                "band with the normal reference; this band uses the "
                f"{multiplier_kind} multiplier with the {band_reference} reference.",
                limits=band_limits,
            )
        if n_replicates >= DOSE_RESPONSE_BAND_DRAWS:
            return pairs, Support(
                "supported",
                f"The registered {DOSE_RESPONSE_STUDY} study measures this band's joint "
                f"coverage in one cell: scenario {DOSE_RESPONSE_BAND_SCENARIO}, "
                f"n = {DOSE_RESPONSE_BAND_ROWS:,}, {DOSE_RESPONSE_BAND_PAIRS} (bandwidth, dose) "
                f"pairs, with the Mammen multiplier at {DOSE_RESPONSE_BAND_DRAWS:,} draws on "
                "the identity scale, because the curve's estimates carry no range.",
                (DOSE_RESPONSE_STUDY,),
                limits=band_limits,
            )
        return pairs, Support(
            "experimental",
            f"The registered {DOSE_RESPONSE_STUDY} study measured this band at "
            f"{DOSE_RESPONSE_BAND_DRAWS:,} multiplier draws, and this band uses "
            f"{n_replicates:,}.",
            limits=band_limits,
        )
    band = Support(
        "experimental",
        "The registered dose-response study measures the simultaneous band on a binary outcome "
        "with the logistic fluctuation and no strata only.",
        limits=band_limits,
    )
    return pairs, band


def _pair_support(configured: Support, below_floor: bool) -> Support:
    """A pair's support: the configuration's, made experimental below the support floor."""
    if not below_floor:
        return configured
    record = STATUS_RECORDS["low_dose_support_plugin"]
    assert record.shown_reason is not None and record.reopened_by is not None
    reasons = (configured.reason,) if configured.label == "experimental" else ()
    evidence = configured.evidence if configured.label == "experimental" else ()
    return Support(
        "experimental",
        " ".join([*reasons, record.shown_reason]),
        tuple(dict.fromkeys([*evidence, record.reopened_by])),
        limits=configured.limits,
    )


def _restricted_mechanism(data: CausalData) -> bool:
    """Whether the dose density reads a proper subset of the adjustment columns."""
    names = data.treatment_covariate_names
    return names is not None and set(names) != set(data.covariate_names)


def _experimental_notes(data: CausalData, *, cross_fit: bool) -> list[str]:
    """Name the accepted compositions that no registered study has measured."""
    notes = []
    if _restricted_mechanism(data):
        notes.append(
            "experimental: a declared treatment-mechanism subset; no registered study measures "
            "a restricted dose density"
        )
    if not cross_fit:
        notes.append(
            "experimental: an in-sample fit; the registered study measures cross-fitted fits only"
        )
    if not np.allclose(data.weights, data.weights[0]):
        notes.append(
            "experimental: observation weights; no registered study measures a weighted curve"
        )
    return notes


class DoseResponseTMLE:
    """CV-TMLE of a kernel-smoothed dose-response curve at declared bandwidths and doses.

    The estimand at each pair is the smoothed curve of
    :class:`~cleverly.dose_response.DoseResponse`, not the curve at the dose itself.  The
    interval of each pair needs both nuisances consistent, with the product of their errors
    small next to that pair's standard error, which is about :math:`(nh)^{-1/2}`.

    Parameters
    ----------
    curve : DoseResponse
        The declaration.
    outcome_learner : estimator or None
        The outcome regression, fitted with the dose as a feature.  ``None`` takes the
        package default library.
    treatment_learner : estimator or None
        The classifier behind the pooled-hazard conditional density.  ``None`` takes the
        package default library.
    cross_fit : bool
        Fit the nuisances out of fold.
    n_folds : int
        The cross-fitting folds.
    learner_folds : int
        The folds of a Super Learner's inner split.
    density_bins : int or None
        The bins of the conditional density, or ``None`` for the package default.
    fluctuation : {"logistic", "linear"}
        The submodel on the scaled outcome.
    q_bounds : tuple of float or None
        The assumed outcome range of a continuous outcome, or ``None`` for the sample range.
        A cross-fitted fit of a continuous outcome needs it, as every cross-fitted fit does.
    alpha : float
        The level of the intervals and of the band.
    n_replicates : int, default=10_000
        Multiplier draws behind the band.
    multiplier_kind : {"mammen", "rademacher", "normal"}, default="mammen"
        The multiplier distribution behind the band.  A band other than the Mammen band reads
        ``experimental``.
    band_reference : {"normal", "t"}, default="normal"
        The reference of the band's critical values
        (:func:`~cleverly.inference.multiplier.simultaneous_bands`).  The ``"t"`` reference
        reads ``experimental``.
    random_state : int or None
        Seed of the split, the learners and the band.
    n_jobs : int
        Parallel jobs for the nuisance fits.
    threads_per_fit : int or None, default=None
        Native threads each nuisance-model fit may use (its BLAS, OpenMP and torch pools), in
        this process and in every job ``n_jobs`` starts. ``None`` keeps the setting in force:
        :func:`cleverly.learners.set_thread_limit`, or an enclosing
        :func:`cleverly.learners.thread_limit` block.
    max_memory_bytes : int or None
        The memory the fit may use, in bytes.  Once the folds are drawn and before any
        learner, the fit predicts its two phases and refuses when either exceeds the
        budget: the treatment density's fit (its largest hazard table, once per fold fitted
        at the same time, or its reading after the fold loop,
        :func:`~cleverly.learners.density.density_fit_memory`), and the node pass that
        follows it (:func:`node_memory`, beside what the fitted density keeps).  ``None``
        reads the memory available when the fit starts; where the platform reports none,
        nothing is checked.  The budget sets how a fit runs, never what it returns.
    run_id : str or None
        A label the result's provenance records.
    keep_learners : bool, default=False
        Keep each fold's fitted nuisance learner on the result, as
        ``result.fitted_learners`` (:class:`~cleverly.learners.kept.FittedLearners`).
        Keeping changes no reported number.
    """

    def __init__(
        self,
        curve: DoseResponse,
        *,
        outcome_learner: Any = None,
        treatment_learner: Any = None,
        cross_fit: bool = True,
        n_folds: int = 5,
        learner_folds: int = 5,
        density_bins: int | None = None,
        fluctuation: Literal["logistic", "linear"] = "logistic",
        q_bounds: tuple[float, float] | None = None,
        alpha: float = 0.05,
        n_replicates: int = DEFAULT_N_REPLICATES,
        multiplier_kind: MultiplierKind = DEFAULT_KIND,
        band_reference: BandReference = DEFAULT_BAND_REFERENCE,
        random_state: int | None = None,
        n_jobs: int = 1,
        threads_per_fit: int | None = None,
        max_memory_bytes: int | None = None,
        run_id: str | None = None,
        keep_learners: bool = False,
    ) -> None:
        if not isinstance(curve, DoseResponse):
            raise DataError("curve must be a cleverly.dose_response.DoseResponse")
        if fluctuation not in ("logistic", "linear"):
            raise DataError('fluctuation must be "logistic" or "linear"')
        # The band reads these at the end of the fit, so they are checked here, before any
        # learner (X158-F3).
        if multiplier_kind not in get_args(MultiplierKind):
            raise DataError(
                f"multiplier_kind must be one of {list(get_args(MultiplierKind))}; "
                f"got {multiplier_kind!r}"
            )
        if isinstance(alpha, bool) or not (
            isinstance(alpha, (int, float, np.floating)) and 0.0 < float(alpha) < 1.0
        ):
            raise DataError(f"alpha must lie in (0, 1); got {alpha!r}")
        if (
            isinstance(n_replicates, bool)
            or not isinstance(n_replicates, (int, np.integer))
            or n_replicates < 1
        ):
            raise DataError(f"n_replicates must be a positive integer; got {n_replicates!r}")
        # Then the draw floor: enough draws for the band's quantile at this alpha.
        check_band_draws(n_replicates, alpha)
        self.curve = curve
        self.outcome_learner = outcome_learner
        self.treatment_learner = treatment_learner
        self.cross_fit = cross_fit
        self.n_folds = n_folds
        self.learner_folds = learner_folds
        self.density_bins = density_bins
        self.fluctuation = fluctuation
        self.q_bounds = q_bounds
        self.alpha = alpha
        self.n_replicates = n_replicates
        self.multiplier_kind = multiplier_kind
        self.band_reference = band_reference
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.threads_per_fit = check_threads_per_fit(threads_per_fit)
        self.max_memory_bytes = check_max_memory_bytes(max_memory_bytes)
        self.run_id = run_id
        self.keep_learners = check_keep_learners(keep_learners)

    def _engine(self) -> Any:
        from .tmle import TMLE

        engine = TMLE(
            outcome_learner=self.outcome_learner,
            treatment_learner=self.treatment_learner,
            cross_fit=self.cross_fit,
            n_folds=self.n_folds,
            learner_folds=self.learner_folds,
            density_bins=self.density_bins,
            q_bounds=self.q_bounds,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        )
        engine._exempt_fold_floor = True  # its nuisances serve another correction
        return engine

    @fits_a_copy
    @keeps_learners
    @records_fit
    @carries_threads
    @cost_checked()
    def fit(
        self,
        data: Any,
        *,
        outcome: str | None = None,
        treatment: str | None = None,
        covariates: Sequence[str] | None = None,
        weights: str | None = None,
        id: str | None = None,
        strata: Sequence[str] | None = None,
    ) -> DoseResponseResult:
        """Fit the curve.

        Parameters
        ----------
        data : Any
            A pandas or polars dataframe, or a prepared :class:`~cleverly.data.CausalData`
            with a continuous treatment.
        outcome : str or None
            The outcome column, when ``data`` is a dataframe.
        treatment : str or None
            The dose column, when ``data`` is a dataframe.
        covariates : Sequence[str] or None
            The covariate columns, when ``data`` is a dataframe.
        weights : str or None
            The observation-weight column. Only positive-weight rows supply the 20
            distinct doses, observed range, density grid and support readings.
            All rows remain in the influence curve.
        id : str or None
            The cluster column.
        strata : Sequence[str] or None
            Baseline strata columns, which must also be covariates.  Each stratum gets its own
            curve, :math:`E\\{\\int_D w(a)\\bar Q(a, W)\\,da \\mid V = v\\}`, from the same
            nuisance fits.

        Returns
        -------
        DoseResponseResult
            The curve, its intervals and its band.
        """
        engine, prepared, quadrature = self._prepared(
            data,
            outcome=outcome,
            treatment=treatment,
            covariates=covariates,
            weights=weights,
            id=id,
            strata=strata,
        )
        return self._fit_prepared(engine, prepared, quadrature)

    def _planned_fits(
        self,
        data: Any,
        *,
        outcome: str | None = None,
        treatment: str | None = None,
        covariates: Sequence[str] | None = None,
        weights: str | None = None,
        id: str | None = None,
        strata: Sequence[str] | None = None,
    ) -> PlannedFits:
        """The learner fits :meth:`fit` would make on the same arguments, counted unfitted.

        It runs every check :meth:`fit` runs before its first learner, draws the folds as the
        fit draws them, and counts the outcome regression and the dose density of each fold.

        Parameters
        ----------
        data : Any
            As :meth:`fit` takes it.
        outcome : str or None
            As :meth:`fit` takes it.
        treatment : str or None
            As :meth:`fit` takes it.
        covariates : Sequence[str] or None
            As :meth:`fit` takes it.
        weights : str or None
            As :meth:`fit` takes it.
        id : str or None
            As :meth:`fit` takes it.
        strata : Sequence[str] or None
            As :meth:`fit` takes it.

        Returns
        -------
        PlannedFits
            One row per nuisance model.
        """
        engine, prepared, (n_bins, _, rule, fine) = self._prepared(
            data,
            outcome=outcome,
            treatment=treatment,
            covariates=covariates,
            weights=weights,
            id=id,
            strata=strata,
        )
        folds = engine._folds(prepared, self.random_state)
        state: Literal["realized", "one draw"] = (
            "realized" if self.random_state is not None else "one draw"
        )
        refuse_classifier_outcome(self.outcome_learner, prepared.family)
        outcome_task = "classification" if prepared.family == "binomial" else "regression"
        treatment_learner = engine._resolve_learner(self.treatment_learner, task="classification")
        self._preflight_memory(
            prepared,
            folds,
            treatment_learner,
            n_bins=n_bins,
            n_nodes=rule.n_nodes + fine.n_nodes,
            rule_nodes=max(rule.n_nodes, fine.n_nodes),
        )
        roles = plan_nuisances(
            prepared,
            outcome_learner=engine._resolve_learner(self.outcome_learner, task=outcome_task),
            treatment_learner=treatment_learner,
            missingness_learner=None,
            intermediate_learner=None,
            folds=folds,
            density_bins=n_bins,
            seed_fixed=state == "realized",
            n_jobs=self.n_jobs,
        )
        labels = {
            "outcome_learner": learner_name(self.outcome_learner),
            "treatment_learner": learner_name(self.treatment_learner),
        }
        builder = PlanBuilder()
        for item in roles:
            builder.add(item.role, f"{item.what}, per fold", labels[item.role], item.count)
        return builder.build(state, shape=point_shapes(prepared), threads=fit_threads(self))

    def _prepared(
        self,
        data: Any,
        *,
        outcome: str | None,
        treatment: str | None,
        covariates: Sequence[str] | None,
        weights: str | None,
        id: str | None,
        strata: Sequence[str] | None,
    ) -> tuple[Any, CausalData, tuple[int, FloatArray, QuadratureRule, QuadratureRule]]:
        """The engine, the prepared data and the quadrature, after every pre-learner check."""
        engine = self._engine()
        prepared = engine._prepare(
            data,
            outcome=outcome,
            treatment=treatment,
            covariates=covariates,
            delta=None,
            weights=weights,
            id=id,
            intermediate=None,
            strata=strata,
            treatment_kind=None if isinstance(data, CausalData) else "continuous",
        )
        refuse_design_estimator(prepared)
        dose_response_preflight(prepared, self.curve)
        if self.cross_fit:
            engine._refuse_unbounded_cross_fitted_scale(prepared)
        return engine, prepared, self._quadrature(prepared)

    def _quadrature(
        self, data: CausalData
    ) -> tuple[int, FloatArray, QuadratureRule, QuadratureRule]:
        """The density bins, their edges and the two quadrature rules."""
        doses = _positive_doses(data)
        n_bins = (
            default_density_bins(doses.size) if self.density_bins is None else self.density_bins
        )
        edges = bin_edges(doses, n_bins, name=data.treatment_name)
        # The density is log-linear between a bin edge and a bin centre, so both break the
        # rule and every piece integrates a smooth integrand.
        breaks = density_breaks(edges)
        rule = self.curve.quadrature(breaks)
        fine = self.curve.quadrature(breaks, refine=2)
        return n_bins, edges, rule, fine

    def _fit_prepared(
        self,
        engine: Any,
        data: CausalData,
        quadrature: tuple[int, FloatArray, QuadratureRule, QuadratureRule],
    ) -> DoseResponseResult:
        curve = self.curve
        n_bins, edges, rule, fine = quadrature
        nodes = np.concatenate([rule.nodes, fine.nodes])
        folds = engine._folds(data, self.random_state)
        scaler = engine._scaler(data)
        refuse_classifier_outcome(self.outcome_learner, data.family)
        outcome_task = "classification" if data.family == "binomial" else "regression"
        treatment_learner = engine._resolve_learner(self.treatment_learner, task="classification")
        self._preflight_memory(
            data,
            folds,
            treatment_learner,
            n_bins=n_bins,
            n_nodes=rule.n_nodes + fine.n_nodes,
            rule_nodes=max(rule.n_nodes, fine.n_nodes),
        )
        with keeping_draw(folds, self) as kept:
            nuisance = fit_nuisances(
                data,
                outcome_learner=engine._resolve_learner(self.outcome_learner, task=outcome_task),
                treatment_learner=treatment_learner,
                missingness_learner=None,
                intermediate_learner=None,
                folds=folds,
                scaler=scaler,
                density_bins=n_bins,
                dose_nodes=tuple(float(dose) for dose in nodes),
                n_jobs=self.n_jobs,
            )
        density = nuisance.density
        if not isinstance(density, ConditionalDensity) or not np.allclose(density.edges, edges):
            raise RuntimeError(
                "the fitted density does not use the bin edges the rule was built on"
            )
        floor = resolve_dose_floor(
            nuisance.scaler.scale(data.outcome),
            np.asarray(nuisance.outcome.observed, dtype=float),
            np.asarray(data.weights, dtype=float),
            data.strata,
        )
        configured, band_configured = dose_response_support(
            outcome="binary" if data.family == "binomial" else "continuous",
            fluctuation=self.fluctuation,
            strata=data.strata is not None,
            n_folds=int(folds.n_folds),
            weighted=not np.allclose(data.weights, data.weights[0]),
            n_replicates=self.n_replicates,
            restricted_mechanism=_restricted_mechanism(data),
            multiplier_kind=self.multiplier_kind,
            band_reference=self.band_reference,
            kernel=curve.kernel,
            support_floor=curve.support_floor,
            few_events=(
                few_event_reason([floor], near=f"{BOUND:g}")
                if self.fluctuation == "logistic"
                else None
            ),
        )
        coarse, refined = self._target(
            data, nuisance, [(rule, 0), (fine, rule.n_nodes)], configured, floor
        )
        estimates, supports, scores = coarse
        shift = max(
            abs(estimates[name].psi - refined[0][name].psi)
            / max(estimates[name].std_error, np.finfo(float).tiny)
            for name in estimates
        )
        band = simultaneous_bands(
            estimates,
            alpha=self.alpha,
            n_replicates=self.n_replicates,
            kind=self.multiplier_kind,
            random_state=self.random_state,
            cluster=data.cluster,
            band_reference=self.band_reference,
        )
        # simultaneous_bands() leaves the band unclassified.  With every pair supported, the band
        # reads its own measured configuration; otherwise it joins the pairs' reasons.  The
        # limits stay the band's own: the pairs' cells describe pointwise intervals.
        pair_support = combine_support(estimate.support for estimate in estimates.values())
        band = replace(
            band,
            support=(
                band_configured
                if pair_support.label == "supported"
                else replace(
                    combine_support([pair_support, band_configured]),
                    limits=band_configured.limits,
                )
            ),
        )
        past = _past_band(estimates, band, [cell.name for cell in supports])
        if past:
            assert band.support is not None
            band = replace(
                band,
                support=replace(
                    band.support, limits=(*band.support.limits, _shortfall_limit(past))
                ),
            )
        # After the band's label: combine_support() reads records with different limits as two
        # support rows, so these limits would turn a measured band experimental.
        estimates = {
            name: replace(
                estimate,
                support=replace(
                    estimate.support, limits=(*estimate.support.limits, _few_rows_limit(estimate))
                ),
            )
            if _few_rows(estimate)
            else estimate
            for name, estimate in estimates.items()
        }
        notes: list[str] = []
        if shift > QUADRATURE_TOLERANCE:
            notes.append(
                f"doubling the quadrature nodes moves an estimate by {shift:.3f} standard errors; "
                "raise nodes_per_piece"
            )
            warn(notes[-1], DataWarning, stacklevel=3)
        notes.extend(_experimental_notes(data, cross_fit=self.cross_fit))
        low = [s.name for s in supports if s.below_floor]
        if low:
            notes.append(
                f"{len(low)} pair(s) have a node Kish effective size, or a window row count, below "
                f"{curve.support_floor:g}; "
                "their intervals are labelled low_dose_support_plugin"
            )
            warn(notes[-1], DataWarning, stacklevel=3)
        return DoseResponseResult(
            curve=curve,
            estimates=estimates,
            band=band,
            pair_support=supports,
            quadrature_shift=float(shift),
            scores=scores,
            n_nodes=rule.n_nodes,
            alpha=self.alpha,
            nuisance_record=DoseNuisanceRecord(
                predictions=np.asarray(nuisance.outcome.observed, dtype=float),
                outcome=np.asarray(data.outcome, dtype=float),
                weights=np.asarray(data.weights, dtype=float),
                folds=np.asarray(nuisance.folds.assignment, dtype=np.int64),
                cross_fitted=not nuisance.folds.is_single,
                family=str(data.family),
                scaler=nuisance.scaler,
                learner_diagnostics=nuisance.diagnostics.get("outcome"),
                constant_folds=tuple(nuisance.outcome_constant_folds),
            ),
            fitted_learners=None if kept is None else kept.learners,
            warnings=tuple(notes),
            backend=data.backend,
            provenance=record(
                data, folds, random_state=self.random_state, run_id=self.run_id, learners=(self,)
            ),
        )

    def _preflight_memory(
        self,
        data: CausalData,
        folds: Folds,
        treatment_learner: Learner,
        *,
        n_bins: int,
        n_nodes: int,
        rule_nodes: int,
    ) -> None:
        """Refuse the fit before its first learner when a phase's predicted peak exceeds the budget.

        The budget is ``max_memory_bytes``, or the memory available now when that is ``None``;
        where the platform reports none, nothing is checked.  The two phases run one after the
        other, composed as the point guard composes them
        (:func:`cleverly.estimators._memory.mechanism_bytes`):

        - the density: ``MARGIN max(k M, reading + 2 kept)``, with ``M`` the largest fold's hazard
          table and its vectors, ``k`` the fold fits running at once, ``reading`` the knot
          reading after the fold loop and ``kept`` what the fitted density keeps
          (:func:`~cleverly.learners.density.density_fit_memory`), and
          :data:`~cleverly.estimators._memory.MARGIN` the point guard's margin on its
          mechanism phase, which covers the learner's copies of the table's records;
        - the nodes: ``kept`` plus :func:`node_memory`.
        """
        explicit = self.max_memory_bytes is not None
        budget = self.max_memory_bytes if explicit else memory.available_memory()
        if budget is None:
            return
        cells = len(self.curve.pairs) * (1 if data.strata is None else int(data.n_strata))
        node_counts = {
            "n": data.n,
            "n_nodes": n_nodes,
            "rule_nodes": rule_nodes,
            "width": data.covariates.shape[1] + 1,
            "cells": cells,
            "n_folds": int(self.n_folds) if self.cross_fit else 1,
        }
        nodes = node_memory(**node_counts, n_jobs=int(self.n_jobs))
        mechanism, reading, kept = density_fit_memory(
            treatment_learner,
            np.asarray(data.treatment, dtype=float),
            [folds],
            int(data.mechanism_covariates.shape[1]),
            n_bins=n_bins,
            mask=positive_rows(data.weights),
            clustered=data.cluster is not None,
            name=data.treatment_name,
        )
        # Margined as the point guard margins its mechanism phase (X142 9z D2): the table's
        # learner works on copies of its records that no count holds.
        parallel = _concurrent_folds(folds, int(self.n_jobs))
        tables = parallel * mechanism
        density = math.ceil(MARGIN * max(tables, reading + 2 * kept))
        after = kept + nodes
        if max(density, after) <= budget:
            return
        source = "the budget max_memory_bytes sets" if explicit else "the memory available now"
        failures = []
        # Bins set the density's table and the breaks of the node rule, so they help both phases.
        advice = ["Fewer density bins can reduce this memory but change the fitted model."]
        if density > budget:
            allocation = (
                f"hazard tables and vectors, concurrent folds: {parallel}"
                if tables >= reading + 2 * kept
                else "knot reading plus two copies of the fitted density"
            )
            failures.append(
                f"the treatment density's fit needs about {density / 1024**3:.2f} GiB "
                f"({allocation}, {n_bins} bins at {data.n} rows)"
            )
            if parallel > 1 and tables > reading + 2 * kept:
                advice.append("Fewer concurrent folds (n_jobs) reduce the space for hazard tables.")
        if after > budget:
            failures.append(
                f"the quadrature nodes need about {after / 1024**3:.2f} GiB "
                f"({n_nodes} nodes at {data.n} rows, beside the fitted density)"
            )
            advice.append(
                "For the node pass, fewer pairs change which estimates you request. "
                "Fewer nodes_per_piece can reduce quadrature accuracy."
            )
            if node_memory(**node_counts, n_jobs=1) < nodes:
                advice.append("Fewer concurrent folds (n_jobs) reduce the node predictions held.")
        advice.append(
            "Raise max_memory_bytes= (in bytes) only if enough RAM is available."
            if explicit
            else "Free RAM before retrying. Use max_memory_bytes= only for a budget you can supply."
        )
        raise DataError(
            f"{' and '.join(failures)}, above the {budget / 1024**3:.2f} GiB of {source}. "
            f"{' '.join(advice)} {LEARNERS}"
        )

    def _target(
        self,
        data: CausalData,
        nuisance: NuisanceEstimates,
        rules: Sequence[tuple[QuadratureRule, int]],
        configured: Support,
        floor: OutcomeFloor,
    ) -> list[tuple[dict[str, ParameterEstimate], tuple[PairSupport, ...], dict[str, float]]]:
        """Every pair in every stratum, on each of ``rules`` (a rule and its first node).

        The fluctuation reads the observed dose only, so each cell's :math:`\\varepsilon` is
        solved once and serves every rule.  The nodes are then read in row tiles from the
        per-fold predictions (:func:`_node_pass`), never as an ``(n, K)`` matrix.  The cells
        refuse in the order a rule-by-rule pass met them: for each rule, for each stratum and
        pair, a zero density at an observed dose, then at a used node, then an unsolved
        fluctuation.
        """
        curve = self.curve
        density = nuisance.density
        nodes = nuisance.node_predictions
        assert density is not None and nodes is not None
        scaler = nuisance.scaler
        y = scaler.scale(data.outcome)
        q_obs = np.asarray(nuisance.outcome.observed, dtype=float)
        q_start = starting_regression(q_obs, self.fluctuation, floor)
        g_obs = density.density_at(data.treatment)
        if data.strata is None:
            labels: list[str | None] = [None]
            codes = np.zeros(data.n, dtype=np.int64)
        else:
            labels = [data.stratum_label(code) for code in range(data.n_strata)]
            codes = np.asarray(data.strata, dtype=np.int64)
        cells = [
            _Cell(p, h, a0, label, s)
            for s, label in enumerate(labels)
            for p, (h, a0) in enumerate(curve.pairs)
        ]
        for index, cell in enumerate(cells):
            cell.index = index
        for cell in cells:
            rows = _CellRows.of(cell, curve, data, codes, g_obs)
            cell.observed_zero = bool(
                np.any((data.weights > 0) & (g_obs <= 0.0) & (rows.weight_obs != 0.0))
            )
            if cell.observed_zero:
                continue
            score_weight, cell.capped = cap_score_weight(rows.h_obs, rows.omega)
            cell.epsilon, cell.score, cell.converged = solve_fluctuation(
                y,
                q_obs,
                score_weight,
                rows.weight_obs,
                rows.omega,
                floor=floor,
                fluctuation=self.fluctuation,
            )
            del rows
        observing = _untargeted_observer is not None
        passes = [
            _node_pass(
                curve,
                density,
                nodes,
                rule,
                offset,
                cells,
                np.where(data.weights > 0, codes, len(labels)),
                len(labels),
                floor=floor,
                fluctuation=self.fluctuation,
                observe=observing,
            )
            for rule, offset in rules
        ]
        out = []
        for (rule, _), found in zip(rules, passes, strict=True):
            estimates: dict[str, ParameterEstimate] = {}
            supports: list[PairSupport] = []
            scores: dict[str, float] = {}
            for cell in cells:
                h, a0, label = cell.h, cell.a0, cell.label
                name = _pair_cell_name(h, a0, label)
                weights = rule.weights[cell.pair]
                if cell.observed_zero:
                    if np.any(data.weights == 0):
                        raise DataError(
                            f"{name}: the fitted density is zero at an observed dose "
                            "with positive observation weight and nonzero kernel weight"
                        )
                    raise DataError(
                        f"{name}: the fitted density is zero at an observed dose with positive "
                        "weight"
                    )
                used = weights != 0.0
                if np.any(found.zero[used]):
                    bad = rule.nodes[used & found.zero]
                    raise DataError(
                        f"{name}: the fitted density is zero at doses {np.round(bad, 6).tolist()} "
                        "inside the kernel's support; narrow the dose interval"
                    )
                rows = _CellRows.of(cell, curve, data, codes, g_obs)
                if observing:
                    assert _untargeted_observer is not None
                    _untargeted_observer(found.untargeted[cell.index], rows.row_weights)
                if not cell.converged:
                    # A data error, not a programming one: the Newton steps ran out on this
                    # sample, and a repeated-sampling study records the draw
                    # (cleverly.validation._failures).
                    raise DataError(
                        f"{name}: the fluctuation did not solve its score on this sample "
                        f"(score {cell.score:.3g}); the score weights w(A)/g(A | W) are too uneven "
                        "for the Newton steps, so widen the bandwidth or narrow the dose interval"
                    )
                integral = found.integral[cell.index]
                omega = rows.omega
                psi = float(np.mean(omega * integral))
                # The residual at the regression the fluctuation started from: the targeted
                # residual's variance runs short when the fluctuation moves the regression far.
                score_weight, _ = cap_score_weight(rows.h_obs, omega)
                influence = influence_curve(y, q_start, score_weight, integral, psi, omega)
                inside = rows.mask > 0.0
                minimum = found.minimum[cell.stratum, used]
                report = support_from(
                    rows.h_obs[inside],
                    g_obs[inside],
                    rows.weight_obs[inside],
                    float(minimum.min()) if minimum.size and inside.any() else None,
                    node_kish(
                        int(inside.sum()), weights, float(found.inverse[cell.stratum, cell.pair])
                    ),
                )
                # The effective size cannot exceed the rows the window loads; the node Kish
                # reads only the fitted density, which can promise rows the sample lacks.
                below = report.kish < curve.support_floor or report.rows < curve.support_floor
                supports.append(
                    PairSupport(
                        name,
                        h,
                        a0,
                        label,
                        report.rows,
                        report.kish,
                        report.sample_kish,
                        report.min_density,
                        report.max_covariate,
                        cell.capped,
                        below,
                    )
                )
                scores[name] = cell.score
                estimates[name] = make_estimate(
                    name,
                    scaler.unscale_level(psi),
                    influence * scaler.range,
                    n=data.n,
                    positive_count=int(np.count_nonzero(data.weights)),
                    cluster=data.cluster,
                    scale="level",
                    alpha=self.alpha,
                    inference="low_dose_support_plugin" if below else "influence_curve",
                    support=_pair_support(configured, below),
                    # Each pair's fluctuation solves its score or the fit refuses (above).
                    rule_widened=False,
                    # A boundary pair's kernel weight is signed, so its target has no (0, 1)
                    # range for a logit; the skew-widened t needs none (X290).
                    skew_interval=True,
                )
            out.append((estimates, tuple(supports), scores))
        return out
