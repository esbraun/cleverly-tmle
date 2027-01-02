"""Repeated-sampling property studies: the machinery, not the claims.

A property study asks whether a complete estimator behaves the way its source theory says
it does when applied to samples from a known law.  The cells, laws and learners are the
study's; the sampling loop, the replication accounting, the per-cell verdicts and the rate
estimator are shared, because every method that gets an evidence row needs the same four.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from cleverly.validation import (
    CoverageStudy,
    EstimandSummary,
    ReplicationFailure,
)
from cleverly.validation._seeds import sample_seed_streams, validate_sample_seeds
from tests.studies.evidence.inference import (
    BOOTSTRAP_BLOCK_ELEMENTS,
    Interval,
    clopper_pearson,
    once_per_input,
    percentile_interval,
    standardized_bias_verdict,
)
from tests.studies.evidence.replication import _Recorded, fit_properties, release_memory
from tests.studies.evidence.schema import CONSTANT_LEVELS, reported_inference, reported_pvalue

REPLICATE_COLUMNS = (
    "property",
    "cell",
    "role",
    "replicate",
    "n",
    "requested_replicates",
    "failed_replicates",
    "truth",
    "estimate",
    "std_error",
    "covered",
    "rejected",
)


def bootstrap_draw_blocks(values: np.ndarray, *, replicates: int, rng: np.random.Generator) -> Any:
    """Yield resampled blocks of ``values`` that together form ``replicates`` draws.

    ``rng.integers`` fills its output in C order, so drawing the index matrix in row blocks
    consumes exactly the stream one ``(replicates, n)`` call consumes.  Every block is
    therefore bit-identical to the corresponding rows of the single allocation this
    replaces, and no published interval moves.

    Blocking is what makes the cells with 40,000 replications affordable.  A ``(10,000 x
    40,000)`` index matrix and the ``(10,000 x 40,000 x 2)`` gather it feeds cost about 9.6
    GB together, which is fine alone and exhausts the machine once the test session runs
    sixteen workers at a time.

    Parameters
    ----------
    values : ndarray
        Rows to resample, either one-dimensional or one row per observation.
    replicates : int
        Total bootstrap replicates to draw.
    rng : numpy.random.Generator
        Generator that supplies the index draws.

    Yields
    ------
    ndarray
        One block of resampled draws, indexed by replicate first. Each column of a block is
        contiguous along the resampled rows, the axis every caller reduces, so a reduction
        does not stride over the other columns.
    """
    rows = len(values)
    width = max(1, values.size // max(1, rows))
    columns = np.ascontiguousarray(np.moveaxis(values, 0, -1))
    for index in bootstrap_index_blocks(rows, width, replicates=replicates, rng=rng):
        if values.ndim == 1:
            yield np.take(columns, index)
        else:
            # ``(*columns, replicate, row)`` in memory, read as ``(replicate, row, *columns)``.
            yield np.moveaxis(np.take(columns, index, axis=-1), (-2, -1), (0, 1))


def bootstrap_index_blocks(
    rows: int, width: int, *, replicates: int, rng: np.random.Generator
) -> Iterator[np.ndarray]:
    """The index blocks behind :func:`bootstrap_draw_blocks`, for ``rows`` rows of ``width``.

    A caller that reduces each column apart gathers each column from these indices itself,
    which skips the strided copy of a gather of every column at once. The blocks and the
    stream they consume are the ones :func:`bootstrap_draw_blocks` uses.

    Parameters
    ----------
    rows : int
        Rows to resample.
    width : int
        Values per row, which sets the block size.
    replicates : int
        Total bootstrap replicates to draw.
    rng : numpy.random.Generator
        Generator that supplies the index draws.

    Yields
    ------
    ndarray
        One ``(count, rows)`` block of row indices.
    """
    block = max(1, BOOTSTRAP_BLOCK_ELEMENTS // max(1, rows * width))
    drawn = 0
    while drawn < replicates:
        count = min(block, replicates - drawn)
        yield rng.integers(0, rows, size=(count, rows))
        drawn += count


@dataclass(frozen=True)
class ReplicationSpec:
    """One repeated-sampling configuration before it expands into seeded replications.

    ``seed_key`` names the sample stream when it differs from ``cell``.  Two cells that share
    one key draw identical samples, which is how a paired comparison holds the data fixed.
    """

    property: str
    cell: str
    n: int
    replicates: int
    configuration: str
    seed_key: str | None = None


def finite_support_sample(
    probs: np.ndarray,
    support: Sequence[Sequence[float | int]],
    n: int,
    seed: int,
    *,
    columns: Sequence[str],
    kind_axis: int | None = None,
    unobserved: int | None = None,
) -> pd.DataFrame:
    """Draw rows from a finite law, with optional missing-outcome recoding."""
    rng = np.random.default_rng(seed)
    cells = rng.choice(len(support), size=n, p=np.asarray(probs).reshape(-1))
    values = np.asarray(support, dtype=float)[cells]
    if kind_axis is None:
        return pd.DataFrame(values, columns=columns)
    if unobserved is None:
        raise ValueError("unobserved is required when kind_axis is set")
    observed_axes = [axis for axis in range(values.shape[1]) if axis != kind_axis]
    if len(columns) != len(observed_axes):
        raise ValueError("columns must name every support axis except kind_axis")
    frame = pd.DataFrame(values[:, observed_axes], columns=columns)
    kind = values[:, kind_axis]
    frame["Y"] = np.where(kind == unobserved, np.nan, kind)
    frame["Delta"] = np.where(kind == unobserved, 0.0, 1.0)
    return frame


def property_role(
    configuration: str,
    *,
    controls: Collection[str],
    property_name: str,
    n: int,
    rate_sizes: Sequence[int],
) -> str:
    """Classify a property row from its nuisance configuration and rate rung."""
    if property_name == "root_n_and_efficiency" and n == min(rate_sizes):
        return "control"
    return "control" if configuration in controls else "positive"


def replication_payloads(
    record: Any,
    specs: Sequence[ReplicationSpec],
) -> list[tuple[tuple[str, str, int, int, int, int, str]]]:
    """Expand property specifications into the tuple shape used by parallel workers."""
    from tests.studies.evidence.seeds import stream_seed

    out: list[tuple[tuple[str, str, int, int, int, int, str]]] = []
    for spec in specs:
        for replicate in range(spec.replicates):
            seed = stream_seed(
                record,
                "property_sample",
                spec.property,
                spec.cell if spec.seed_key is None else spec.seed_key,
                replicate,
            )
            payload = (
                spec.property,
                spec.cell,
                replicate,
                spec.n,
                spec.replicates,
                seed,
                spec.configuration,
            )
            out.append((payload,))
    return out


def payload_cell(key: Sequence[Any]) -> str:
    """The ``property/cell`` of a :func:`replication_payloads` key, for the systematic prefix."""
    return f"{key[0][0]}/{key[0][1]}"


def payload_replicate(key: Sequence[Any]) -> int:
    """The replicate index of a :func:`replication_payloads` key."""
    return int(key[0][2])


#: The absolute floor a property truth is read back at, beside a relative tolerance.
#:
#: A relative tolerance alone cannot read a truth that is zero by construction, such as a
#: sharp-null contrast.  Its two computations land on float noise of order ``1e-16``,
#: and that noise differs across numpy versions, so ``atol=0`` failed CI on Python 3.11 and
#: 3.12 for a truth of ``-7.25e-16`` read against ``-6.70e-16``.  The floor is three orders
#: above that noise and far below any displacement a deliberate-mutation control applies.
TRUTH_ABSOLUTE_FLOOR = 1e-13


@dataclass(frozen=True)
class PropertyCell:
    """One repeated-sampling cell: a law, a nuisance configuration, a size, a seed.

    ``role`` is what stops a control from being read as a claim.  A cell fit with both
    nuisances wrong, or with deliberately in-sample predictions, is *supposed* to fail; its
    verdict records that it failed in the required direction.  Published without the
    distinction, a ``passed`` column says the same word about a valid estimator and about
    one that was broken on purpose, and the rule printed beside it is the positive cell's.
    """

    property: str
    cell: str
    dgp: Any
    outcome_learner: Callable[[], Any]
    treatment_learner: Callable[[], Any]
    n: int
    replicates: int
    seed: int
    #: ``"positive"`` for a cell whose rule asserts the estimator behaved, ``"control"`` for
    #: one whose rule asserts it broke in the direction the property predicts.
    role: str = "positive"
    estimand: str = "ate"
    fit_kwargs: dict[str, Any] = field(default_factory=lambda: {"outcome": "Y", "treatment": "A"})


@dataclass(frozen=True)
class PropertyBatch:
    """One actual sampling call, including the factory shared by full and sparse runs."""

    name: str
    cells: tuple[PropertyCell, ...]
    estimator: Callable[[PropertyCell], Callable[[], Any]]
    #: Each base cell's derived controls as ``property/cell`` names (``DERIVED_CELLS``).
    derived: Mapping[str, Sequence[str]] = field(default_factory=dict)

    def run(self, *, n_jobs: int) -> pd.DataFrame:
        """Run the complete declared batch."""
        return run_cells(
            self.cells,
            self.estimator,
            n_jobs=n_jobs,
            label=f"properties/{self.name}",
            derived=self.derived,
        )


@dataclass(frozen=True)
class _CellFit:
    """Fit one replicate of one cell and return its row with the alpha it reported."""

    estimator: Callable[[PropertyCell], Callable[[], Any]]

    def __call__(
        self, key: tuple[PropertyCell, int, int], drawn: Any
    ) -> tuple[dict[str, Any], float]:
        cell, replicate, seed = key
        study = CoverageStudy(
            dgp=cell.dgp,
            estimator=self.estimator(cell),
            n=cell.n,
            n_replicates=cell.replicates,
            estimands=(cell.estimand,),
            fit_kwargs=dict(cell.fit_kwargs),
            seed=cell.seed,
            n_jobs=1,
        )
        outcome = study.run_replication(replicate, seed)
        if isinstance(outcome, ReplicationFailure):
            raise _Recorded(outcome)
        (record,) = [record for record in outcome if record.estimand == cell.estimand]
        row = {
            "property": cell.property,
            "cell": cell.cell,
            "role": cell.role,
            "replicate": record.replicate,
            "n": cell.n,
            "requested_replicates": cell.replicates,
            "failed_replicates": 0,
            "truth": record.truth,
            "estimate": record.estimate,
            "std_error": record.std_error,
            "covered": int(record.covered),
            "rejected": int(record.rejected),
        }
        return row, record.alpha


@dataclass(frozen=True)
class _CellDraw:
    """Draw one replicate's sample of one cell, outside the fit's classification.

    ``CoverageStudy.run_replication`` draws the same sample again from the same seed, so the
    rows do not move.  The separate draw puts a defect of the law outside the classifier
    (RM39b2 F5) and gives the failure accounting a sample to compute the study's
    ``PROPERTY_WITNESS`` on without a fit.
    """

    estimator: Callable[[PropertyCell], Callable[[], Any]]

    def __call__(self, key: tuple[PropertyCell, int, int]) -> Any:
        cell, _, seed = key
        study = CoverageStudy(
            dgp=cell.dgp,
            estimator=self.estimator(cell),
            n=cell.n,
            n_replicates=cell.replicates,
            estimands=(cell.estimand,),
            fit_kwargs=dict(cell.fit_kwargs),
            seed=cell.seed,
            n_jobs=1,
        )
        return study._draw(int(validate_sample_seeds((seed,), 1)[0]))


def run_cells(
    cells: Sequence[PropertyCell],
    estimator: Callable[[PropertyCell], Callable[[], Any]],
    *,
    n_jobs: int,
    label: str = "properties",
    derived: Mapping[str, Sequence[str]] | None = None,
) -> pd.DataFrame:
    """Run every cell and return the per-replication rows.

    One :func:`~tests.studies.evidence.replication.fit_properties` call fits every
    ``(cell, replicate, seed)`` key, so the whole core budget feeds one replication loop
    rather than several cells at once each with a slice.  Two levels of process pool over
    the same cores oversubscribe every one of them; a single level with a few hundred
    independent fits already keeps every worker fed.

    ``requested_replicates`` and ``failed_replicates`` travel on every row.  A replication
    whose fit raises a recordable error costs that cell one replicate: inside the regeneration
    driver the loss is recorded and the driver stamps ``failed_replicates``; elsewhere it
    stops the run.  The rows write ``failed_replicates = 0``, because the driver is the one
    writer of the column.  Recording the count is what lets the verdicts refuse to be computed
    on a study that quietly shrank.

    Distinct root seeds receive distinct sample seeds across the cells.  Equal roots share
    one prefix, including when their budgets differ, to retain intentionally paired draws.
    Planning by replication index preserves the old prefix when a rung budget increases.

    Parameters
    ----------
    cells : Sequence of PropertyCell
        The cells to fit, in the order their rows are published.
    estimator : Callable
        Maps a cell to the zero-argument factory of its estimator.
    n_jobs : int
        Worker processes.
    label : str
        The loop's label in the run's records and checkpoints.
    derived : Mapping or None
        Each base cell's derived controls as ``property/cell`` names.  A record of a base
        replicate names its controls as well, because the controls lose the replicate with it.

    Returns
    -------
    pandas.DataFrame
        One row per surviving replication, with the columns of ``REPLICATE_COLUMNS``.

    Raises
    ------
    RuntimeError
        If every replication of a cell failed, or if the replications of a cell report more
        than one alpha.
    """
    budgets: dict[int, int] = {}
    for cell in cells:
        budgets[cell.seed] = max(budgets.get(cell.seed, 0), cell.replicates)
    sample_seeds = sample_seed_streams(budgets)
    keys: list[tuple[PropertyCell, int, int]] = []
    for cell in cells:
        seeds = validate_sample_seeds(sample_seeds[cell.seed][: cell.replicates], cell.replicates)
        keys.extend((cell, replicate, int(seed)) for replicate, seed in enumerate(seeds))
    values = fit_properties(
        keys,
        _CellFit(estimator),
        cells_of=_CellsOf(dict(derived or {})),
        cell_of=_cell_of,
        replicate_of=_replicate_of,
        n_jobs=n_jobs,
        label=label,
        draw=_CellDraw(estimator),
        rows_at=0,
        derived=derived,
        seed_of=_seed_of,
    )
    rows = pd.DataFrame([row for row, _ in values])
    alphas: dict[tuple[str, str], set[float]] = {}
    for row, alpha in values:
        alphas.setdefault((row["property"], row["cell"]), set()).add(alpha)
    for cell in cells:
        name = (cell.property, cell.cell)
        if name not in alphas:
            raise RuntimeError(f"every replication of {cell.property}/{cell.cell} failed")
        if len(alphas[name]) != 1:
            raise RuntimeError(
                f"replications returned inconsistent alpha levels: {sorted(alphas[name])}"
            )
    return rows.loc[:, list(REPLICATE_COLUMNS)]


def _cell_of(key: tuple[PropertyCell, int, int]) -> str:
    return f"{key[0].property}/{key[0].cell}"


@dataclass(frozen=True)
class _CellsOf:
    """The cells a ``(cell, replicate, seed)`` key writes: its own and its derived controls."""

    derived: Mapping[str, Sequence[str]]

    def __call__(self, key: tuple[PropertyCell, int, int]) -> tuple[str, ...]:
        name = _cell_of(key)
        return (name, *self.derived.get(name, ()))


def _replicate_of(key: tuple[PropertyCell, int, int]) -> int:
    return key[1]


def _seed_of(key: tuple[PropertyCell, int, int]) -> int:
    return key[2]


def coverage_gain_interval(
    positive: pd.DataFrame,
    control: pd.DataFrame,
    *,
    replicates: int,
    confidence_level: float,
    seed: int,
) -> tuple[float, float]:
    """Resampling interval for the coverage a positive cell buys over its paired control.

    Paired on ``replicate``, because the two cells are run on the same draws precisely so
    this difference is not two independent rates subtracted.  :func:`paired` reads the
    replications both cells kept.  Shared rather than owned by
    one study family: two of them now make a claim about a pair of cells, and a statistic
    written twice is a statistic that can be changed once.
    """
    positive, control = paired(positive, control)
    paired_rows = positive[["replicate", "covered"]].merge(
        control[["replicate", "covered"]], on="replicate", suffixes=("_positive", "_control")
    )
    differences = paired_rows["covered_positive"].to_numpy(dtype=float) - paired_rows[
        "covered_control"
    ].to_numpy(dtype=float)
    interval = mean_difference_interval(
        differences, replicates=replicates, confidence_level=confidence_level, seed=seed
    )
    return interval.low, interval.high


def mean_difference_interval(
    differences: np.ndarray, *, replicates: int, confidence_level: float, seed: int
) -> Interval:
    """The percentile-bootstrap interval of the mean of paired differences.

    The statistic behind :func:`coverage_gain_interval`, kept apart so the failure accounting
    can evaluate it on imputed differences with the verdict's own seed.

    Parameters
    ----------
    differences : numpy.ndarray
        One paired difference per replication, in the order the pair was merged.
    replicates : int
        Bootstrap replicates.
    confidence_level : float
        Two-sided level of the interval.
    seed : int
        The resampling seed.

    Returns
    -------
    Interval
        The interval of the mean difference.
    """

    def interval() -> Interval:
        rng = np.random.default_rng(seed)
        means = np.concatenate(
            [
                block.mean(axis=1)
                for block in bootstrap_draw_blocks(differences, replicates=replicates, rng=rng)
            ]
        )
        return percentile_interval(means, confidence_level=confidence_level)

    settings = (replicates, confidence_level, seed)
    return once_per_input("mean difference", [differences], settings, interval)


def count_withheld(summary: pd.DataFrame, rows: pd.DataFrame) -> None:
    """Leave previously recorded summaries intact when the draw record had no flag."""
    if "withheld" in rows:
        held = rows["withheld"]
        if (
            not held.isin((0, 1)).all()
            or not rows.loc[held == 1, ["covered", "rejected"]].eq(0).all().all()
        ):
            raise ValueError("withheld draws must be recorded as misses and non-rejections")
        counts = rows.groupby(["property", "cell"])["withheld"].sum()
        summary["withheld_replicates"] = counts.reindex(
            pd.MultiIndex.from_frame(summary[["property", "cell"]])
        ).to_numpy(dtype=int)


def shown_intervals(group: pd.DataFrame) -> np.ndarray:
    """Before withholding was recorded every row had a shown interval."""
    if "withheld" in group:
        return group["withheld"].eq(0).to_numpy(dtype=bool)
    return np.ones(len(group), dtype=bool)


def replicate_row(
    *,
    property_name: str,
    cell: str,
    role: str,
    replicate: int,
    n: int,
    requested: int,
    truth: float,
    estimate: Any,
    alpha: float,
    diagnostic: bool = False,
    strict: bool = False,
    withheld_statuses: tuple[str, ...] = CONSTANT_LEVELS,
) -> dict[str, Any]:
    """One :data:`REPLICATE_COLUMNS` row, off an estimate that carries its own interval.

    Shared with :func:`run_cells`, which builds the same row from a
    :class:`~cleverly.validation.ReplicationRecord`.  A study whose fit reports several
    parameters per replication cannot use ``run_cells`` yet and assembles its rows itself, so
    this is the piece both paths need: the schema in one place rather than one copy per study
    that hand-rolls its loop.

    The interval, the standard error and the p-value are read through
    :func:`~tests.studies.evidence.schema.reported_inference` and
    :func:`~tests.studies.evidence.schema.reported_pvalue`, so a row is written under any
    inference status and an inferential row keeps its numbers bit for bit.
    A diagnostic opts into the retained limits and test. Strict studies also
    record the withheld flag and stop on other unavailable inference.
    """
    std_error, low, high = reported_inference(
        estimate, diagnostic=diagnostic, strict=strict, withheld_statuses=withheld_statuses
    )
    held = strict and estimate.inference in withheld_statuses
    pvalue = np.nan if held else reported_pvalue(estimate, diagnostic=diagnostic)
    if strict and not held and not np.isfinite(pvalue):
        raise RuntimeError("non-finite p-value")
    return {
        "property": property_name,
        "cell": cell,
        "role": role,
        "replicate": replicate,
        "n": n,
        "requested_replicates": requested,
        "failed_replicates": 0,
        "truth": truth,
        "estimate": float(estimate.psi),
        "std_error": std_error,
        "covered": int(low <= truth <= high),
        "rejected": int(pvalue < alpha),
        **({"withheld": int(held)} if strict else {}),
    }


#: The columns a small-sample row records beside :data:`REPLICATE_COLUMNS`, so that every
#: reference and every withheld count a summary reads is recomputed from the rows.
SMALL_SAMPLE_COLUMNS = (
    "df",
    "curve_kurtosis",
    "carrying_rows",
    "interval_scale",
    "outcome_family",
    "withheld",
)

#: The withheld triggers a small-sample row can record; ``""`` is a shown interval.
WITHHELD_TRIGGERS = ("", "constant_cell", "out_of_range")


def small_sample_columns(
    estimate: Any, *, outcome_family: str | None, interval_scale: str, withheld: str
) -> dict[str, Any]:
    r"""The :data:`SMALL_SAMPLE_COLUMNS` of one estimate under a declared outcome family.

    ``df`` is the estimate's :attr:`~cleverly.inference.ParameterEstimate.effective_df` with
    ``outcome_family`` recorded on it, and ``inf`` for the normal reference.
    ``curve_kurtosis`` is the sample kurtosis :math:`m \sum u^4 / (\sum u^2)^2` of the curve
    over its ``carrying_rows``, the ``m`` rows where it is not 0, centred there under the
    ``"centered"`` covariance rule.  ``interval_scale`` and ``withheld`` are the caller's: the
    scale of the interval it reads and its trigger, one of :data:`WITHHELD_TRIGGERS`.

    Parameters
    ----------
    estimate : Any
        A :class:`~cleverly.inference.ParameterEstimate`.
    outcome_family : {"binomial", "gaussian"} or None
        The outcome family the caller declares for the estimate.
    interval_scale : str
        The scale of the interval the row records.
    withheld : str
        The withheld trigger, ``""`` when the interval is shown.

    Returns
    -------
    dict
        One value per :data:`SMALL_SAMPLE_COLUMNS` entry.
    """
    from cleverly.inference import kish_count

    if withheld not in WITHHELD_TRIGGERS:
        raise ValueError(f"unknown withheld trigger {withheld!r}")
    declared = dataclasses.replace(estimate, outcome_family=outcome_family)
    curve = np.asarray(estimate.influence_curve, dtype=float).reshape(-1)
    rows = curve != 0.0
    carrying = int(rows.sum())
    # The terms the estimate's own df reads: centred under the centred rule, uncentred under
    # the second-moment and fold-evaluated rules, each row's deviation from its fold's mean
    # under the fold-centred form (X148-F7, F11).
    terms = estimate._carrying_curve()
    count = (
        kish_count(curve, rows=rows, centered=estimate.covariance_rule == "centered")
        if terms is None
        else kish_count(terms[0], rows=terms[1], centered=terms[2])
    )
    effective = declared.effective_df
    return {
        "df": math.inf if effective is None else float(effective),
        "curve_kurtosis": carrying / count if 0.0 < count < math.inf else math.nan,
        "carrying_rows": carrying,
        "interval_scale": interval_scale,
        "outcome_family": "" if outcome_family is None else outcome_family,
        "withheld": withheld,
    }


def control_row(
    *,
    property_name: str,
    cell: str,
    replicate: int,
    n: int,
    requested: int,
    truth: float,
    estimate: float,
    standard_error: float,
    critical: float,
    role: str = "control",
    withheld: bool | None = None,
) -> dict[str, Any]:
    """Build a control row from an explicit point estimate and standard error.

    An unfluctuated plug-in and a survivor-only recursion are numbers, not fits: neither has
    an influence curve to report, and inventing one would make the control a claim about
    inference where it is a claim about bias. Those callers supply the paired positive arm's
    standard error, and their families gate on bias alone. An inference control can instead
    supply a second variance calculation for the same point estimate and gate the resulting
    coverage and standard-error ratio.

    ``role`` is here because a family may read one statistic at two points and gate on the
    pair, rather than pairing a fit against a control.  ``correction_necessity`` reads the
    DR-TMLE correction score before and after the cycle, so its "after" arm is the positive
    one; without the argument its caller patched the returned dictionary, which put the
    schema's meaning in the caller rather than here.

    A bias-only caller has no scale to supply either, and passes a unit placeholder.  The
    consequence is on the record rather than hidden: ``mean_std_error``, ``se_ratio``,
    ``coverage`` and ``rejection_rate`` are then arithmetic on that placeholder and mean
    nothing. Renderers and verdicts select on the family, so they do not publish those values.
    """
    half = critical * standard_error
    return {
        "property": property_name,
        "cell": cell,
        "role": role,
        "replicate": replicate,
        "n": n,
        "requested_replicates": requested,
        "failed_replicates": 0,
        "truth": truth,
        "estimate": estimate,
        "std_error": standard_error,
        "covered": int(not withheld and estimate - half <= truth <= estimate + half),
        "rejected": int(not withheld and abs(estimate / standard_error) > critical),
        **({"withheld": int(withheld)} if withheld is not None else {}),
    }


def spread_values(group: pd.DataFrame, *, truth_varies: bool) -> np.ndarray:
    """The values whose spread a statistic reads: the estimates, or each row's error.

    A record with one truth reads the estimates, bit for bit as before.  A record whose truth
    varies by replication (:attr:`StudyRecord.truth_varies_by_replicate`) reads the error
    ``estimate - truth`` of each row, because the spread of the estimate then also carries
    the spread of the target.
    """
    estimates = group["estimate"].to_numpy(dtype=float)
    if not truth_varies:
        return estimates
    return estimates - group["truth"].to_numpy(dtype=float)


def cell_groups(rows: pd.DataFrame, family: str) -> dict[str, pd.DataFrame]:
    """Each cell of one property and its rows, as a mask on the property and the cell selects them.

    The rows keep their order and their index.  One pass replaces a mask over every row per
    cell, which dominated the summary of a study with a million rows.
    """
    selected = rows.loc[rows["property"] == family]
    return {str(cell): group for cell, group in selected.groupby("cell", sort=False)}


def summary_interval(summary: pd.DataFrame, index: Any, prefix: str) -> Interval:
    """One already-computed interval, read back off a summary row by column prefix."""
    return Interval(
        float(summary.loc[index, f"{prefix}_ci_lower"]),
        float(summary.loc[index, f"{prefix}_ci_upper"]),
    )


def paired_displacement(
    rows: pd.DataFrame, family: str, left: str, right: str, *, truth_varies: bool = False
) -> float:
    """How far ``right``'s mean sits from ``left``'s, in ``left``'s empirical spread.

    ``truth_varies`` reads each arm's error instead of its estimate, each arm subtracting its
    own truth, as :func:`spread_values` does.

    The statistic a necessity family's *joint* claim is made of.  Each row's own endpoint says
    the positive arm's bias is inside the margin and the control's is outside it, and a step
    that did nothing at all would satisfy neither arm's rule in a way that distinguishes it --
    because the control would then simply be the estimate.  So the pair needs a statement of
    its own, and this is it.

    Refuses arms that are not aligned on ``replicate`` rather than subtracting two means that
    came off different draws, which is the whole reason the two arms are emitted from one
    replication.  Arms that a recorded failure shortened read the replications both kept
    (:func:`paired`).
    """
    family_rows = rows.loc[rows["property"] == family]
    selected = [family_rows.loc[family_rows["cell"] == cell] for cell in (left, right)]
    try:
        kept = paired(*selected)
    except ValueError as error:
        raise ValueError(
            f"the {family} arms {left} and {right} are not paired on replication: {error}"
        ) from error
    arms = {
        name: arm.sort_values("replicate")
        for name, arm in zip(("left", "right"), kept, strict=True)
    }
    if truth_varies:
        values = {
            name: pd.Series(spread_values(arm, truth_varies=True)) for name, arm in arms.items()
        }
    else:
        values = {name: arm["estimate"] for name, arm in arms.items()}
    spread = float(values["left"].std(ddof=1))
    moved = float(values["right"].mean() - values["left"].mean())
    return abs(moved) / spread


def _count(value: Any, *, field: str, name: str) -> int:
    try:
        numeric = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} has a non-integer {field}: {value!r}") from error
    if not np.isfinite(numeric) or not numeric.is_integer() or numeric < 0:
        raise ValueError(f"{name} has a non-integer {field}: {value!r}")
    return int(numeric)


def _accounted_cell(group: pd.DataFrame, name: str) -> tuple[int, int]:
    """One cell's ``(requested, failed)``, refused unless its stamp explains every gap."""
    counts = []
    for column, label in (
        ("requested_replicates", "requested replication count"),
        ("failed_replicates", "failed replication count"),
    ):
        values = group[column].unique()
        if len(values) != 1:
            raise ValueError(
                f"{name} has inconsistent {label.split()[0]} replication counts: "
                f"{sorted(int(value) for value in values)}"
            )
        counts.append(_count(values[0], field=label, name=name))
    requested, failed = counts
    if len(group) + failed != requested:
        raise ValueError(
            f"{name} has {len(group)} of {requested} replications and {failed} recorded "
            f"failures; a cell whose gap its failure records do not explain cannot be "
            f"summarised"
        )
    if failed and len(group) < 2:
        raise ValueError(
            f"{name} kept {len(group)} of {requested} replications; a cell that lost "
            f"replications needs two survivors for a spread"
        )
    ids = group["replicate"].to_numpy()
    as_float = ids.astype(float)
    whole = np.isfinite(as_float).all() and bool(np.all(as_float == np.round(as_float)))
    if (
        not whole
        or len(np.unique(as_float)) != len(ids)
        or (len(ids) and (as_float.min() < 0 or as_float.max() > requested - 1))
    ):
        raise ValueError(
            f"{name} has duplicate or missing replicate ids; expected each of "
            f"0..{requested - 1} at most once"
        )
    return requested, failed


def each_cell(rows: pd.DataFrame) -> Iterator[tuple[tuple[Any, Any], pd.DataFrame]]:
    """``rows.groupby(["property", "cell"], sort=True)``, iterated without its copy of ``rows``.

    Iterating a ``groupby`` takes a sorted copy of every row before it yields the first group,
    which doubles the memory of a study of tens of millions of rows.  This yields the same
    keys in the same order, and each group as the same rows with the same index, one copy of
    one group at a time.

    Parameters
    ----------
    rows : pandas.DataFrame
        The replication rows.

    Yields
    ------
    tuple
        ``(property, cell)`` and the group's rows.
    """
    grouped = rows.groupby(["property", "cell"], sort=True).indices
    release_memory()
    for key, positions in grouped.items():
        yield key, rows.iloc[positions]


def require_accounted(rows: pd.DataFrame) -> None:
    """Refuse a property table whose lost replications its failure records do not explain.

    Every verdict below standardizes by a spread or a rate estimated from these rows, so a
    cell that silently lost replications is not merely noisier -- for a bias claim it is
    *easier*, because the interval it has to sit inside is estimated from the same shrunken
    sample.  A cell may be short only by its stamped ``failed_replicates``, which the
    regeneration driver writes from the failure records (RM39 part b2).  Per cell, the
    requested and failed counts are each one integer, the replicate ids are unique and in
    range, and ``replicates + failed == requested``.  A cell that lost replications keeps at
    least two.  The failure accounting then judges the complete-case verdict
    (:mod:`tests.studies.evidence.property_failures`).

    Parameters
    ----------
    rows : pandas.DataFrame
        The replication rows, with ``property``, ``cell``, ``replicate``,
        ``requested_replicates`` and ``failed_replicates``.

    Raises
    ------
    ValueError
        When a cell breaks any of the rules above.
    """
    for (property_name, cell), group in each_cell(rows):
        _accounted_cell(group, f"{property_name}/{cell}")


def paired(left: pd.DataFrame, right: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The replications two arms of a paired statistic both kept, each in its own order.

    Arms that carry ``requested_replicates`` and ``failed_replicates`` are each checked by
    :func:`require_accounted` and must request the same budget.  A recorded failure may then
    cost the two arms different replications, and the pair reads the ones both kept.  Arms
    without those columns must hold the same replication ids exactly once.  A misalignment
    that no stamp explains is refused either way.

    Parameters
    ----------
    left : pandas.DataFrame
        One arm's rows, with a ``replicate`` column.
    right : pandas.DataFrame
        The other arm's rows, with a ``replicate`` column.

    Returns
    -------
    tuple of pandas.DataFrame
        ``left`` and ``right`` restricted to the shared replications, rows in their own order.

    Raises
    ------
    ValueError
        When the arms are not paired on replication.
    """
    stamps = {"requested_replicates", "failed_replicates"}
    if stamps <= set(left.columns) and stamps <= set(right.columns):
        budgets = []
        for name, arm in (("left", left), ("right", right)):
            if arm.empty:
                raise ValueError(f"the {name} arm holds no replication to pair")
            label = (
                f"{arm['property'].iloc[0]}/{arm['cell'].iloc[0]}"
                if {"property", "cell"} <= set(arm.columns)
                else f"the {name} arm"
            )
            budgets.append(_accounted_cell(arm, label)[0])
        if budgets[0] != budgets[1]:
            raise ValueError(
                f"the two arms are not paired on replication: they request {budgets[0]} and "
                f"{budgets[1]} replications"
            )
        shared = np.intersect1d(left["replicate"].to_numpy(), right["replicate"].to_numpy())
        return (
            left.loc[left["replicate"].isin(shared)],
            right.loc[right["replicate"].isin(shared)],
        )
    ids = [np.sort(arm["replicate"].to_numpy()) for arm in (left, right)]
    if not np.array_equal(ids[0], ids[1]) or len(np.unique(ids[0])) != len(ids[0]):
        raise ValueError("the two arms are not paired on replication")
    return left, right


def error_summary(
    errors: np.ndarray,
    std_errors: np.ndarray,
    covered: np.ndarray,
    rejected: np.ndarray,
    *,
    n: int,
    alpha: float,
) -> Any:
    """The canonical summary of a cell, computed on its errors rather than its estimates.

    Each record carries its error as the estimate and a truth of zero, so the canonical
    bias, spread, SE ratio and RMSE are the error's.  The caller publishes the mean estimate
    and the mean truth itself, because this summary's are the error's mean and zero.
    """
    return cell_summary(
        errors, np.zeros(len(errors)), std_errors, covered, rejected, n=n, alpha=alpha
    )


def _flags(values: Any) -> np.ndarray:
    """Validate each scalar before any conversion to floats."""
    from .reading import bit

    if type(values) is np.ndarray and values.ndim == 1 and values.dtype.kind in "biuf":
        if not ((values == 0) | (values == 1)).all():
            raise ValueError("Invalid coverage at observation: flag.")
        return values.astype(float)
    return np.fromiter(map(bit, values), dtype=float, count=len(values))


def cell_summary(
    estimates: Any,
    truths: Any,
    std_errors: Any,
    covered: Any,
    rejected: Any,
    *,
    n: int,
    alpha: float,
) -> EstimandSummary:
    """:func:`~cleverly.validation.summarize_replications` of one cell's records, from columns.

    Each record of a cell has the estimand ``"cell"``, its estimate on the inference scale,
    and the default status and support of
    :class:`~cleverly.validation.ReplicationRecord`.  So the summary of the records is built
    here from the cell's columns, value for value, without a record per row, which dominated
    the summary of a study with a million rows.  ``tests/unit/test_evidence_framework.py``
    checks that the two agree.
    """
    estimates = np.asarray(estimates, dtype=float)
    columns = (truths, std_errors, covered, rejected)
    if any(len(column) != len(estimates) for column in columns):
        raise ValueError("the columns of a cell have different lengths")
    if not len(estimates):
        raise ValueError("no successful replication records for estimand 'cell'")
    del alpha  # A record carries it, and no summary statistic reads it.
    return EstimandSummary(
        estimand="cell",
        truth=float(np.mean(np.asarray(truths, dtype=float))),
        n=n,
        n_replicates=len(estimates),
        estimates=estimates,
        std_errors=np.asarray(std_errors, dtype=float),
        covered=_flags(covered),
        rejected=_flags(rejected),
        inference_estimates=None if np.array_equal(estimates, estimates) else estimates.copy(),
        inference="influence_curve",
        support="experimental",
    )


def summarize_cells(
    rows: pd.DataFrame,
    *,
    margin: float,
    confidence_level: float,
    alpha: float,
    truth_varies: bool = False,
) -> pd.DataFrame:
    """Descriptive summary plus the per-cell interval verdicts, one row per cell.

    ``truth_varies`` is :attr:`StudyRecord.truth_varies_by_replicate`.  Given it, the bias,
    the spread, the SE ratio and the RMSE read each row's error, ``truth`` publishes the mean
    truth, and ``truth_min`` and ``truth_max`` follow it.
    """
    require_accounted(rows)
    records: list[dict[str, Any]] = []
    for (property_name, cell), group in each_cell(rows):
        estimates = group["estimate"].to_numpy(dtype=float)
        replicates = len(group)
        if truth_varies:
            truths = group["truth"].to_numpy(dtype=float)
            truth = float(np.mean(truths))
            errors = estimates - truths
            canonical = error_summary(
                errors,
                group["std_error"].to_numpy(dtype=float),
                group["covered"].to_numpy(),
                group["rejected"].to_numpy(),
                n=int(group["n"].iloc[0]),
                alpha=alpha,
            )
        else:
            truth = float(group["truth"].iloc[0])
            errors = estimates - truth
            canonical = cell_summary(
                estimates,
                group["truth"].to_numpy(),
                group["std_error"].to_numpy(),
                group["covered"].to_numpy(),
                group["rejected"].to_numpy(),
                n=int(group["n"].iloc[0]),
                alpha=alpha,
            )
        bias = standardized_bias_verdict(errors, margin=margin, confidence_level=confidence_level)
        coverage = clopper_pearson(
            int(group["covered"].sum()), replicates, confidence_level=confidence_level
        )
        rejection = clopper_pearson(
            int(group["rejected"].sum()), replicates, confidence_level=confidence_level
        )
        empirical_se = bias.scale
        records.append(
            {
                "property": property_name,
                "cell": cell,
                "role": str(group["role"].iloc[0]),
                "n": int(group["n"].iloc[0]),
                "replicates": replicates,
                "failed_replicates": int(group["failed_replicates"].iloc[0]),
                "truth": truth,
                **(
                    {"truth_min": float(np.min(truths)), "truth_max": float(np.max(truths))}
                    if truth_varies
                    else {}
                ),
                "mean_estimate": float(np.mean(estimates))
                if truth_varies
                else canonical.mean_estimate,
                "bias": canonical.bias,
                "bias_se": canonical.bias_se,
                "bias_ci_lower": bias.interval.low,
                "bias_ci_upper": bias.interval.high,
                "bias_margin": bias.margin,
                "standardized_bias": bias.standardized,
                "bias_equivalent": bias.equivalent,
                "bias_discriminated": bias.discriminated,
                "root_n_bias": canonical.root_n_bias,
                "empirical_se": empirical_se,
                "mean_std_error": canonical.mean_std_error,
                "se_ratio": canonical.se_ratio,
                "coverage": canonical.coverage,
                "coverage_ci_lower": coverage.low,
                "coverage_ci_upper": coverage.high,
                "rejection_rate": canonical.rejection_rate,
                "rejection_ci_lower": rejection.low,
                "rejection_ci_upper": rejection.high,
                "nominal_size": alpha,
            }
        )
    return pd.DataFrame.from_records(records)


def ratio_intervals(
    group: pd.DataFrame,
    *,
    replicates: int,
    confidence_level: float,
    seed: int,
    bound: float | None = None,
    truth_varies: bool = False,
) -> dict[str, Interval]:
    """Every spread ratio a calibration cell reports, off **one** set of draws.

    ``truth_varies`` reads the spread of each row's error, as :func:`spread_values` does.

    Always returns ``se_ratio``: mean reported SE over the empirical spread of the estimates.
    That point ratio is a quotient of two statistics of the same replications, so its Monte
    Carlo error is dominated by the standard deviation in the denominator and is not available
    in closed form.  Resampling the replications jointly keeps numerator and denominator on the
    same draws, which is what makes the interval an interval for the ratio rather than for two
    unrelated quantities.

    ``bound`` is a study's independently computed efficiency bound -- on a finite-support law,
    :math:`\\sqrt{E_P[D^*(O)^2]}` taken from a Gateaux derivative rather than from anything the
    estimator reports.  Given one, two more intervals come back: ``efficiency_empirical`` for
    :math:`\\sqrt{n}` times the sampling spread over the bound, and ``efficiency_reported`` for
    the same over the mean reported standard error.

    All three ride the *same* index draws, and deliberately.  Resampled apart they would each
    be valid alone while disagreeing about their own arithmetic: ``se_ratio`` is
    ``efficiency_reported / efficiency_empirical`` replication by replication, and three
    independent seeds leave three intervals that no single resampled world produces.  Sharing
    the draws also costs a third of the work, which is what a ``(10,000 x 2,400)`` gather makes
    worth counting.
    """

    def intervals() -> tuple[tuple[str, Interval], ...]:
        draws = ratio_draws(
            group, replicates=replicates, seed=seed, bound=bound, truth_varies=truth_varies
        )
        return tuple(
            (name, percentile_interval(values, confidence_level=confidence_level))
            for name, values in draws.items()
        )

    read = [_ratio_errors(group, truth_varies), group["std_error"].to_numpy(dtype=float)]
    # The draws read ``n`` only to scale by the bound.
    size = None if bound is None else int(group["n"].iloc[0])
    settings = (replicates, confidence_level, seed, bound, size)
    return dict(once_per_input("spread ratios", read, settings, intervals))


def _ratio_errors(group: pd.DataFrame, truth_varies: bool) -> np.ndarray:
    """The values whose spread :func:`ratio_draws_each` reads."""
    if truth_varies:
        return np.asarray(spread_values(group, truth_varies=True), dtype=float)
    return group["estimate"].to_numpy(dtype=float)


def ratio_intervals_each(
    groups: Sequence[pd.DataFrame],
    *,
    replicates: int,
    confidence_level: float,
    seed: int,
    bound: float | None = None,
    truth_varies: bool = False,
) -> list[dict[str, Interval]]:
    """:func:`ratio_intervals` of several frames of one length, on one seed (:func:`ratio_draws_each`)."""
    return [
        {
            name: percentile_interval(values, confidence_level=confidence_level)
            for name, values in draws.items()
        }
        for draws in ratio_draws_each(
            groups, replicates=replicates, seed=seed, bound=bound, truth_varies=truth_varies
        )
    ]


def ratio_draws(
    group: pd.DataFrame,
    *,
    replicates: int,
    seed: int,
    bound: float | None = None,
    truth_varies: bool = False,
) -> dict[str, np.ndarray]:
    """The bootstrap draws behind :func:`ratio_intervals`, one array per ratio.

    A caller that compares two independent cells needs the draws rather than the intervals,
    because the interval of a difference is read off the draw-by-draw difference.
    :func:`ratio_intervals` takes its percentiles from exactly these arrays.

    ``truth_varies`` resamples each row's error and its SE together, by row.
    """
    (draws,) = ratio_draws_each(
        [group], replicates=replicates, seed=seed, bound=bound, truth_varies=truth_varies
    )
    return draws


def ratio_draws_each(
    groups: Sequence[pd.DataFrame],
    *,
    replicates: int,
    seed: int,
    bound: float | None = None,
    truth_varies: bool = False,
) -> list[dict[str, np.ndarray]]:
    """:func:`ratio_draws` of several frames of one length, on one seed.

    Each frame's draws are those ``ratio_draws(frame, ...)`` returns: the index blocks depend
    only on the seed and the length, so the frames share them and each block is drawn once
    rather than once a frame.  A column whose values equal an earlier frame's is gathered once
    a block, as the candidate fills of a lost cell share their SE column.

    Parameters
    ----------
    groups : Sequence of pandas.DataFrame
        The frames, all of one length.
    replicates : int
        Bootstrap replicates.
    seed : int
        The seed every frame's draws use.
    bound : float or None
        The efficiency bound, as :func:`ratio_draws` takes it.
    truth_varies : bool
        Whether the spread reads each row's error.

    Returns
    -------
    list of dict
        Each frame's draws, in order.
    """
    if not groups:
        return []
    if len({len(group) for group in groups}) != 1:
        raise ValueError("ratio_draws_each takes frames of one length")
    # Each column is gathered on its own from the shared indices: the same values, reduced
    # along a contiguous axis, which is the same pairwise sum as the strided column of one
    # gather of both, and a third faster on the studies of thousands of replications.
    columns: list[np.ndarray] = []
    pairs: list[tuple[int, int]] = []

    def column(values: np.ndarray) -> int:
        for index, seen in enumerate(columns):
            # Equal bytes, not equal values: a shared column must give the same draws exactly.
            if seen.dtype == values.dtype and seen.tobytes() == values.tobytes():
                return index
        columns.append(np.ascontiguousarray(values))
        return len(columns) - 1

    for group in groups:
        errors = _ratio_errors(group, truth_varies)
        pairs.append((column(errors), column(group["std_error"].to_numpy(float))))
    spread_of = {pair[0] for pair in pairs}
    reported_of = {pair[1] for pair in pairs}
    rng = np.random.default_rng(seed)
    spreads: dict[int, list[np.ndarray]] = {index: [] for index in spread_of}
    reporteds: dict[int, list[np.ndarray]] = {index: [] for index in reported_of}
    for index in bootstrap_index_blocks(len(groups[0]), 2, replicates=replicates, rng=rng):
        for at in spread_of:
            spreads[at].append(np.take(columns[at], index).std(axis=1, ddof=1))
        for at in reported_of:
            reporteds[at].append(np.take(columns[at], index).mean(axis=1))
    out = []
    for group, (spread_at, reported_at) in zip(groups, pairs, strict=True):
        spread = np.concatenate(spreads[spread_at])
        reported = np.concatenate(reporteds[reported_at])
        draws = {"se_ratio": reported / spread}
        if bound is not None:
            scale = float(np.sqrt(int(group["n"].iloc[0]))) / bound
            draws["efficiency_empirical"] = spread * scale
            draws["efficiency_reported"] = reported * scale
        out.append(draws)
    return out


def se_ratio_interval(
    group: pd.DataFrame,
    *,
    replicates: int,
    confidence_level: float,
    seed: int,
    truth_varies: bool = False,
) -> Interval:
    """Just the reported-over-empirical ratio of :func:`ratio_intervals`.

    Kept as its own name because most studies claim nothing about an efficiency bound, and a
    caller that wants one number should not have to know that two more are available or index
    a dictionary to say so.
    """
    return ratio_intervals(
        group,
        replicates=replicates,
        confidence_level=confidence_level,
        seed=seed,
        truth_varies=truth_varies,
    )["se_ratio"]


def se_ratio_deficit_interval(
    subject: pd.DataFrame,
    reference: pd.DataFrame,
    *,
    replicates: int,
    confidence_level: float,
    seed: int,
) -> Interval:
    """Resampling interval for one cell's SE ratio *minus* a paired cell's.

    Both cells are run on the same draws, so the two ratios are resampled on one shared
    set of replication indices rather than independently.  That is what makes the interval
    an interval for the difference: the Monte Carlo error common to both -- the empirical
    spread of a shared sampling distribution -- cancels instead of being added twice, and a
    deficit of a few percent is resolvable at replication counts where each ratio on its own
    is not.

    Negative values mean ``subject`` reports a smaller standard error, relative to its own
    spread, than ``reference`` does.  Cells that a recorded failure shortened read the
    replications both kept (:func:`paired`).
    """
    subject, reference = paired(subject, reference)
    merged = subject[["replicate", "estimate", "std_error"]].merge(
        reference[["replicate", "estimate", "std_error"]],
        on="replicate",
        suffixes=("_subject", "_reference"),
    )
    if len(merged) != len(subject) or len(merged) != len(reference):
        raise ValueError("the two cells are not paired on replication")
    values = merged[
        ["estimate_subject", "std_error_subject", "estimate_reference", "std_error_reference"]
    ].to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    gaps = np.concatenate(
        [
            draws[:, :, 1].mean(axis=1) / draws[:, :, 0].std(axis=1, ddof=1)
            - draws[:, :, 3].mean(axis=1) / draws[:, :, 2].std(axis=1, ddof=1)
            for draws in bootstrap_draw_blocks(values, replicates=replicates, rng=rng)
        ]
    )
    return percentile_interval(gaps, confidence_level=confidence_level)


@dataclass(frozen=True)
class PairedSpreadRatio:
    """A paired ratio, of spreads or of mean standard errors, and its percentile interval."""

    ratio: float
    interval: Interval


def paired_spread_ratio_interval(
    numerator: pd.DataFrame,
    denominator: pd.DataFrame,
    *,
    replicates: int,
    confidence_level: float,
    seed: int,
) -> PairedSpreadRatio:
    """Bootstrap one ratio of paired across-replication standard deviations.

    The two inputs must contain each replication exactly once and must have identical
    replication keys, or carry failure stamps that explain the replications one of them lost
    (:func:`paired`). The bootstrap samples paired rows with one shared index matrix. This
    preserves any dependence between the two estimates instead of resampling two marginal
    spreads independently.

    A zero denominator is undefined. The helper refuses it in either the observed statistic
    or a resampled draw instead of dropping that draw and changing the bootstrap law.
    """
    required = {"replicate", "estimate"}
    for label, frame in (("numerator", numerator), ("denominator", denominator)):
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"the {label} is missing required columns {sorted(missing)}")
        if frame["replicate"].duplicated().any():
            raise ValueError(f"the {label} contains duplicate replication keys")

    numerator, denominator = paired(numerator, denominator)
    ordered_numerator = numerator.sort_values("replicate")
    ordered_denominator = denominator.sort_values("replicate")
    numerator_keys = ordered_numerator["replicate"].to_numpy()
    denominator_keys = ordered_denominator["replicate"].to_numpy()
    if not np.array_equal(numerator_keys, denominator_keys):
        raise ValueError("the numerator and denominator are not paired on replication")
    if len(numerator_keys) < 2:
        raise ValueError("a spread ratio needs at least two paired replications")

    values = np.column_stack(
        [
            ordered_numerator["estimate"].to_numpy(dtype=float),
            ordered_denominator["estimate"].to_numpy(dtype=float),
        ]
    )
    if not np.isfinite(values).all():
        raise ValueError("the paired estimates must all be finite")
    observed_spreads = values.std(axis=0, ddof=1)
    if observed_spreads[1] <= 0.0:
        raise ValueError("the observed denominator spread is zero")

    rng = np.random.default_rng(seed)
    spreads = np.concatenate(
        [
            draws.std(axis=1, ddof=1)
            for draws in bootstrap_draw_blocks(values, replicates=replicates, rng=rng)
        ]
    )
    if np.any(spreads[:, 1] <= 0.0):
        raise ValueError("a bootstrap draw has zero denominator spread")
    ratios = spreads[:, 0] / spreads[:, 1]
    return PairedSpreadRatio(
        ratio=float(observed_spreads[0] / observed_spreads[1]),
        interval=percentile_interval(ratios, confidence_level=confidence_level),
    )


def paired_se_ratio_interval(
    numerator: pd.DataFrame,
    denominator: pd.DataFrame,
    *,
    replicates: int,
    confidence_level: float,
    seed: int,
) -> PairedSpreadRatio:
    """Bootstrap the ratio of two arms' mean standard errors, paired on replication.

    ``mean(numerator SE) / mean(denominator SE)`` over the replications both arms kept. The
    bootstrap draws paired rows with one shared index matrix, as
    :func:`paired_spread_ratio_interval` does, so a draw keeps the dependence between the two
    SEs of one fit. The few-cluster IID control reads the IID SE over the cluster SE of the same
    fits (``few_cluster_reference_verdicts``).

    Parameters
    ----------
    numerator : pandas.DataFrame
        One arm's rows, with ``replicate`` and ``std_error``.
    denominator : pandas.DataFrame
        The other arm's rows, with the same columns.
    replicates : int
        Bootstrap replicates.
    confidence_level : float
        The interval's coverage.
    seed : int
        The resampling seed.

    Returns
    -------
    PairedSpreadRatio
        The point ratio and its percentile-bootstrap interval.

    Raises
    ------
    ValueError
        When the arms are not paired, a standard error is not finite and positive, or fewer
        than two replications pair.
    """
    for label, frame in (("numerator", numerator), ("denominator", denominator)):
        missing = {"replicate", "std_error"}.difference(frame.columns)
        if missing:
            raise ValueError(f"the {label} is missing required columns {sorted(missing)}")
        if frame["replicate"].duplicated().any():
            raise ValueError(f"the {label} contains duplicate replication keys")
    numerator, denominator = paired(numerator, denominator)
    ordered_numerator = numerator.sort_values("replicate")
    ordered_denominator = denominator.sort_values("replicate")
    if not np.array_equal(
        ordered_numerator["replicate"].to_numpy(), ordered_denominator["replicate"].to_numpy()
    ):
        raise ValueError("the numerator and denominator are not paired on replication")
    if len(ordered_numerator) < 2:
        raise ValueError("a paired SE ratio needs at least two paired replications")
    values = np.column_stack(
        [
            ordered_numerator["std_error"].to_numpy(dtype=float),
            ordered_denominator["std_error"].to_numpy(dtype=float),
        ]
    )
    if not (np.isfinite(values).all() and (values > 0.0).all()):
        raise ValueError("the paired standard errors must all be finite and positive")

    def interval() -> Interval:
        rng = np.random.default_rng(seed)
        means = np.concatenate(
            [
                draws.mean(axis=1)
                for draws in bootstrap_draw_blocks(values, replicates=replicates, rng=rng)
            ]
        )
        return percentile_interval(means[:, 0] / means[:, 1], confidence_level=confidence_level)

    observed = values.mean(axis=0)
    settings = (replicates, confidence_level, seed)
    return PairedSpreadRatio(
        ratio=float(observed[0] / observed[1]),
        interval=once_per_input("paired SE ratio", [values], settings, interval),
    )


@dataclass(frozen=True)
class Rate:
    """A fitted ``log(quantity) ~ log(n)`` slope with a bootstrap interval."""

    slope: float
    interval: Interval

    def equivalent_to(self, expected: float, margin: float) -> bool:
        """The whole interval lies within ``margin`` of ``expected`` -- the accept verdict.

        Margin-bounded rather than a containment test, for the reason the package docstring
        gives: ``interval.contains(expected)`` is a test against a point, so it gets *harder*
        as replications are added and eventually fails any estimator whose fitted rate is not
        exactly the asymptotic one.  :meth:`consistent_with` below is that rule, kept because
        :mod:`tests.unit.test_evidence_framework` holds the two side by side and asserts which
        way each one moves.
        """
        return self.interval.within(expected - margin, expected + margin)

    def consistent_with(self, expected: float) -> bool:
        """Does the interval contain ``expected``?  The rule :meth:`equivalent_to` replaced."""
        return self.interval.contains(expected)

    def excludes(self, value: float) -> bool:
        return not self.interval.contains(value)


def _positive(values: Any) -> Any:
    """Floor a magnitude away from zero so its logarithm stays finite.

    A bootstrap draw of an absolute bias can land on exactly zero, and one ``-inf`` would take
    the whole fitted slope with it.  The floor is far below any bias a study of this size can
    resolve -- a bias of ``1e-300`` and a bias of ``0`` are the same statement -- so it changes
    no verdict and removes a failure mode that has nothing to do with the estimator.
    """
    return np.maximum(values, np.finfo(float).tiny)


def _columns(value: Any, depth: int = 0) -> list[np.ndarray]:
    """Every numeric column of a drawn sample, found by walking its containers."""
    if depth > 6 or value is None or isinstance(value, str | bytes | float | int | bool):
        return []
    if isinstance(value, pd.DataFrame):
        numeric = value.select_dtypes(include=["number", "bool"])
        return [numeric[name].to_numpy(dtype=float) for name in numeric.columns]
    if isinstance(value, pd.Series):
        return _columns(value.to_numpy(), depth + 1)
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in "biuf" or value.ndim == 0:
            return []
        if value.ndim == 1:
            return [value.astype(float)]
        flat = value.reshape(value.shape[0], -1).astype(float)
        return [flat[:, j] for j in range(flat.shape[1])]
    if isinstance(value, Mapping):
        return [column for item in value.values() for column in _columns(item, depth + 1)]
    if isinstance(value, list | tuple):
        return [column for item in value for column in _columns(item, depth + 1)]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return [
            column
            for item in dataclasses.fields(value)
            for column in _columns(getattr(value, item.name), depth + 1)
        ]
    return []


def largest_standardized_value(drawn: Any) -> float:
    """The most extreme observation of a drawn sample, in its column's standard deviations.

    The property phase's informative-failure witness (RM39b2 rev 3, D3'f).  It reads the
    sample alone, with no fit, so the accounting can compute it for a replicate whose fit
    raised.  Every numeric column of the draw counts: a data frame's columns, an array's
    columns, and the arrays of a data container such as
    :class:`~cleverly.data.CausalData`, found by walking tuples, mappings and dataclass fields.
    A binary column with minority share ``p`` reads ``sqrt((1 - p) / p)``, so a draw with a
    nearly empty arm is as extreme as a continuous outlier.

    Parameters
    ----------
    drawn : object
        One key's drawn sample, as a study's ``draw`` returns it.

    Returns
    -------
    float
        ``max |x - mean| / sd`` over every column with a positive spread, or ``nan`` when no
        column has one.
    """
    largest = math.nan
    for column in _columns(drawn):
        finite = column[np.isfinite(column)]
        if len(finite) < 2:
            continue
        spread = float(np.std(finite, ddof=1))
        if not spread > 0.0:
            continue
        value = float(np.max(np.abs(finite - float(np.mean(finite)))) / spread)
        largest = value if math.isnan(largest) else max(largest, value)
    return largest


def standardized_bias(errors: np.ndarray) -> float:
    """``mean / sd`` of a cell's errors, the per-rung statistic of a bias-growth row.

    Parameters
    ----------
    errors : numpy.ndarray
        The cell's errors.

    Returns
    -------
    float
        The standardized bias.
    """
    errors = np.asarray(errors, dtype=float)
    return float(np.mean(errors) / np.std(errors, ddof=1))


def standardized_bias_draws(errors: np.ndarray, *, replicates: int, seed: int) -> np.ndarray:
    """Bootstrap draws of :func:`standardized_bias`, resampling the cell's replicates.

    Parameters
    ----------
    errors : numpy.ndarray
        The cell's errors.
    replicates : int
        The bootstrap draws.
    seed : int
        The rung's own stream.

    Returns
    -------
    numpy.ndarray
        One standardized bias per draw.
    """
    rng = np.random.default_rng(seed)
    return np.concatenate(
        [
            block.mean(axis=1) / block.std(axis=1, ddof=1)
            for block in bootstrap_draw_blocks(
                np.asarray(errors, dtype=float), replicates=replicates, rng=rng
            )
        ]
    )


def absolute_bias_bound(bias: float, bias_se: float) -> float:
    """``|bias| + 2 bias_se``: a cell's absolute-bias bound, read against a tolerance.

    Parameters
    ----------
    bias : float
        The cell's mean error.
    bias_se : float
        Its Monte Carlo standard error.

    Returns
    -------
    float
        The bound.
    """
    return float(abs(bias) + 2.0 * bias_se)


def log_slope(sizes: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Least-squares slope of ``values`` on ``log(sizes)``, vectorised over leading axes."""
    x = np.log(sizes)
    centred = x - x.mean()
    return (values * centred).sum(axis=-1) / (centred**2).sum()


def rate(
    rows: pd.DataFrame,
    *,
    property_name: str,
    statistic: str = "spread",
    bootstrap_replicates: int,
    confidence_level: float,
    seed: int,
    truth_varies: bool = False,
) -> Rate:
    """How fast the sampling distribution contracts as ``n`` grows.

    ``truth_varies`` reads each row's error in place of its estimate, so ``spread`` is the
    log SD of the error and ``bias`` the log absolute mean error.  ``reported`` is unchanged.

    ``statistic="spread"`` regresses the log *empirical* standard deviation of the estimates
    on log ``n``; root-n asymptotics predict a slope of :math:`-1/2`.  This is a property of
    the estimator's sampling distribution and can come out wrong.

    ``statistic="reported"`` does the same for the mean reported standard error.  That one is
    close to arithmetic -- an influence-curve standard error is
    :math:`\\hat\\sigma/\\sqrt{n}`, so any estimator that divides by the right power of ``n``
    produces :math:`-1/2` whether or not it is consistent.  It is kept because it does catch
    a standard error carrying the wrong power of ``n``, and labelled so it is not mistaken
    for evidence of root-n consistency.

    ``statistic="bias"`` regresses the log *absolute bias* on log ``n``, and it is the one
    that separates the two ways a level test can come out red.  A bias that is a second-order
    remainder contracts at :math:`n^{-1}` and one that is first order at :math:`n^{-1/2}`;
    both leave the standardized bias vanishing and the Wald interval eventually valid.  An
    inconsistent estimator's bias does not contract at all, so its slope is zero.  A single
    cell at a single ``n`` cannot tell those apart, which is why a red level cell used to be
    unreadable: the number said the margin was exceeded and nothing said whether that was a
    finite-sample remainder or a broken estimator.

    The bias is taken against the ``truth`` column, which every replication row carries.  It
    is a *signed* mean before the absolute value, so a cell whose bias is genuinely near zero
    produces a log of something near zero and a slope dominated by noise -- correctly, since
    there is no rate to estimate when there is no bias.  Read the slope beside the level cell
    rather than instead of it.
    """
    subset = rows.loc[rows["property"] == property_name]
    grouped = [(int(group["n"].iloc[0]), group) for _, group in subset.groupby("cell", sort=True)]
    grouped.sort(key=lambda item: item[0])
    if len(grouped) < 3:
        raise ValueError(
            f"{property_name} has {len(grouped)} sizes; a rate needs at least three so the "
            f"slope is estimated rather than read off one ratio"
        )
    sizes = np.array([size for size, _ in grouped], dtype=float)
    samples, truths = rate_samples([group for _, group in grouped], statistic, truth_varies)
    point = log_slope(
        sizes,
        np.array(
            [
                rate_observed(values, truth, statistic)
                for values, truth in zip(samples, truths, strict=True)
            ]
        ),
    )

    draws = np.empty((bootstrap_replicates, len(sizes)), dtype=float)
    # A separate stream per size: the sizes are independent runs, and resampling them with
    # shared indices would pretend they were paired.  Spawned rather than ``seed + index``,
    # which only *looks* separate: two callers whose base seeds differ by one -- which is
    # exactly what the two published rate rows had -- then share every stream but the first.
    children = np.random.SeedSequence(seed).spawn(len(samples))
    for index, values in enumerate(samples):
        draws[:, index] = rate_draws(
            values,
            truths[index],
            statistic,
            replicates=bootstrap_replicates,
            seed=children[index],
        )
    return Rate(
        slope=float(point),
        interval=percentile_interval(log_slope(sizes, draws), confidence_level=confidence_level),
    )


def rate_samples(
    groups: Sequence[pd.DataFrame], statistic: str, truth_varies: bool
) -> tuple[list[np.ndarray], list[float]]:
    """The values and the truth each rung of a :func:`rate` ladder reads.

    Parameters
    ----------
    groups : Sequence of pandas.DataFrame
        The rungs' rows, in ascending ``n``.
    statistic : str
        ``spread``, ``reported`` or ``bias``.
    truth_varies : bool
        Whether the rungs read each row's error.

    Returns
    -------
    tuple
        One value array and one truth per rung.
    """
    if statistic != "reported" and truth_varies:
        # Each row's error, whose truth is zero by construction.
        return [spread_values(group, truth_varies=True) for group in groups], [0.0] * len(groups)
    column = "std_error" if statistic == "reported" else "estimate"
    # One truth per rung.  Read per rung rather than once, because a ladder is entitled to a
    # size-dependent truth and reading the first rung's would silently bias the others.
    return (
        [group[column].to_numpy(dtype=float) for group in groups],
        [float(group["truth"].iloc[0]) for group in groups],
    )


def rate_observed(values: np.ndarray, truth: float, statistic: str) -> float:
    """One rung's log statistic, the quantity :func:`rate` regresses on ``log(n)``.

    Parameters
    ----------
    values : numpy.ndarray
        The rung's values (:func:`rate_samples`).
    truth : float
        The rung's truth; read by ``bias`` only.
    statistic : str
        ``spread``, ``reported`` or ``bias``.

    Returns
    -------
    float
        The log statistic.
    """
    if statistic == "spread":
        return float(np.log(np.std(values, ddof=1)))
    if statistic == "bias":
        return float(np.log(_positive(abs(values.mean() - truth))))
    return float(np.log(values.mean()))


def rate_draws(
    values: np.ndarray,
    truth: float,
    statistic: str,
    *,
    replicates: int,
    seed: np.random.SeedSequence,
) -> np.ndarray:
    """One rung's bootstrap draws of its log statistic, from the rung's own stream.

    Parameters
    ----------
    values : numpy.ndarray
        The rung's values (:func:`rate_samples`).
    truth : float
        The rung's truth; read by ``bias`` only.
    statistic : str
        ``spread``, ``reported`` or ``bias``.
    replicates : int
        Bootstrap replicates.
    seed : numpy.random.SeedSequence
        The rung's spawned stream.

    Returns
    -------
    numpy.ndarray
        The ``replicates`` draws.
    """
    rng = np.random.default_rng(seed)
    out = np.empty(replicates, dtype=float)
    filled = 0
    for resampled in bootstrap_draw_blocks(values, replicates=replicates, rng=rng):
        stop = filled + len(resampled)
        if statistic == "spread":
            out[filled:stop] = np.log(resampled.std(axis=1, ddof=1))
        elif statistic == "bias":
            out[filled:stop] = np.log(_positive(np.abs(resampled.mean(axis=1) - truth)))
        else:
            out[filled:stop] = np.log(resampled.mean(axis=1))
        filled = stop
    return out


def within_cluster_df(reported: float | None, structural: int) -> bool:
    r"""Whether a clustered estimate's ``reported`` t df is one the few-cluster rule can give.

    Since X151 F1 the rule (:func:`cleverly.inference.cluster.cluster_reference_df`) reads
    :math:`\max(K_{df} - 2, 1)` from the estimate's own effective cluster counts, with
    :math:`K_{df} \le J`, so on unequal cluster masses the df lies below ``structural``
    (:math:`J - 2`, or :math:`J - V` when fold-evaluated); the F5 leverage cap can only lower it
    further. The df must lie in ``[1, structural]``; ``None``, the normal reference, fails. The
    exact value is the library's to compute, and the study's own unit tests pin it on
    designed draws.
    """
    return reported is not None and 1.0 <= float(reported) <= float(structural)
