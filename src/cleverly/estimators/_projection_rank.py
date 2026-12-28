"""Whether the rows of a fit identify a working model's projection and its targeting updates.

A fit with ``msm=`` or ``effect_modification=`` reports the coefficients of a known basis.  Two
statements about the basis alone decide whether that report depends on how a feature is coded:

- **The projection.**  The rows of positive weight must identify every coefficient.
- **The update.**  Each targeting step fits its coefficient on the rows with an observed outcome
  at a level the target reads, and then moves the prediction of every row at every such level.
  The coefficient may be non-unique.  Its prediction is unique when each predicted row of the
  basis lies in the span of the fitted rows, because any two minimizers of the convex loss agree
  there.  Otherwise the moved prediction, and so the reported coefficient, reads the solver's
  choice among the minimizers, which the units of the basis decide.

Both are checked before any learner, from the design and never from the outcome's values.

One validation fold can miss a feature that the whole sample holds.  Its update is still identified
when its predictions are, but it has no projection of its own: :func:`folds_without_projection`
finds those folds, whose coefficients the fold-evaluated report leaves out.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .._typing import BoolArray, FloatArray, IntArray
from ..data.causal_data import CausalData
from ..effect_modification import EffectModificationSet
from ..exceptions import _UnidentifiedProjectionError
from ..learners.crossfit import Folds
from ..msm import (
    _MIN_RCOND,
    MSM,
    MSMSet,
    _arm_design,
    _arm_weights,
    _covariate_frame,
    lazy_frame,
)


def unidentified_terms(gram: FloatArray) -> tuple[int, ...]:
    """The columns a Gram matrix does not identify, empty when it identifies every one.

    The matrix is scaled to a unit diagonal first, so the answer does not read the units of the
    columns, and a reciprocal condition number below ``_MIN_RCOND`` is singular.  A column
    is named when a direction the matrix does not see loads on it.

    Parameters
    ----------
    gram : ndarray
        ``(p, p)`` weighted Gram matrix of the design.

    Returns
    -------
    tuple of int
        The unidentified columns, ascending.
    """
    scale = np.sqrt(np.clip(np.diag(gram), 0.0, None))
    zero = scale == 0.0
    scale = np.where(zero, 1.0, scale)
    values, vectors = np.linalg.eigh(gram / np.outer(scale, scale))
    null = vectors[:, values <= _MIN_RCOND * values[-1]]
    return tuple(int(j) for j in np.flatnonzero(np.max(np.abs(null), axis=1, initial=0.0) > 1e-6))


def unidentified_update(
    fitted: FloatArray, predicted: Callable[[], Iterator[FloatArray]]
) -> tuple[int, tuple[int, ...]] | None:
    """The first block of predictions that a fluctuation's rows do not determine, or ``None``.

    A fluctuation fitted on the rows ``fitted`` has a unique prediction at a row exactly when
    that row lies in their span, whether or not its coefficient is unique.  Each column is
    scaled to unit mean square over both sets of rows.  A singular value below 1e-10 of the
    largest counts as zero, and a predicted row lies in the span when the part of it outside is
    at most 1e-6 of its length.

    Parameters
    ----------
    fitted : ndarray
        ``(m, p)`` design rows the coefficient is fitted on.
    predicted : callable
        Returns an iterator over the blocks of predicted design rows.  It is called only when
        the fitted rows do not identify every coefficient.

    Returns
    -------
    tuple or None
        The index of the block, and the columns its undetermined part loads on.
    """
    p = fitted.shape[1]
    if fitted.shape[0] >= p and not unidentified_terms(fitted.T @ fitted):
        return None
    square, count = np.square(fitted).sum(axis=0), fitted.shape[0]
    for block in predicted():
        square, count = square + np.square(block).sum(axis=0), count + block.shape[0]
    scale = np.sqrt(square / max(count, 1))
    scale = np.where(scale > 0.0, scale, 1.0)
    _, singular, right = np.linalg.svd(fitted / scale, full_matrices=False)
    basis = right[singular > 1e-10 * np.max(singular, initial=0.0)]
    for index, block in enumerate(predicted()):
        rows = block / scale
        length = np.linalg.norm(rows, axis=1)
        rows = rows[length > 0.0] / length[length > 0.0, None]
        outside = rows - (rows @ basis.T) @ basis
        size = np.linalg.norm(outside, axis=1)
        failed = size > 1e-6
        if np.any(failed):
            # Read on the direction, so that a part just past the line still names its terms.
            loads = np.max(np.abs(outside[failed] / size[failed, None]), axis=0) > 1e-6
            return index, tuple(int(j) for j in np.flatnonzero(loads))
    return None


def dependent_columns(fitted: FloatArray) -> bool:
    """Whether the rows a fluctuation is fitted on leave its columns linearly dependent.

    The cut is that of :func:`unidentified_update`, on the singular values of the columns scaled to
    unit length.  It is finer than the cut of :func:`unidentified_terms` on a Gram matrix, whose
    condition number is the square, so a direction that few digits identify still gets its update.

    Parameters
    ----------
    fitted : ndarray
        ``(m, p)`` rows the coefficient is fitted on, each times the root of its weight.

    Returns
    -------
    bool
        ``True`` when some direction of the coefficient is not identified.
    """
    if fitted.shape[0] < fitted.shape[1]:
        return True
    scale = np.linalg.norm(fitted, axis=0)
    singular = np.linalg.svd(fitted / np.where(scale > 0.0, scale, 1.0), compute_uv=False)
    return bool(singular[-1] <= 1e-10 * singular[0])


def independent_columns(gram: FloatArray) -> tuple[int, ...]:
    """The first columns that span what every column of the design spans.

    Parameters
    ----------
    gram : ndarray
        ``(p, p)`` weighted Gram matrix of the design.

    Returns
    -------
    tuple of int
        Every column when the matrix identifies each one.  Otherwise each column, in order, that
        the ones kept before it do not already span.
    """
    if not unidentified_terms(gram):
        return tuple(range(gram.shape[0]))
    kept: list[int] = []
    for j in range(gram.shape[0]):
        columns = [*kept, j]
        if not unidentified_terms(gram[np.ix_(columns, columns)]):
            kept = columns
    return tuple(kept)


__all__ = [
    "ProjectionRows",
    "dependent_columns",
    "folds_without_projection",
    "independent_columns",
    "projection_rows",
    "refuse_unidentified_projection",
]


@dataclass(frozen=True)
class ProjectionRows:
    """A working model's basis where a fit observes it and where a fit predicts it.

    Parameters
    ----------
    terms : tuple of str
        One name per coefficient.
    received : ndarray
        ``(n, p)`` basis at the level each row received.
    informative : ndarray
        ``(n,)`` whether the row's received level is recorded and enters the projection with
        positive weight.
    levels : tuple of str
        Where each block of predictions is made, as a message names it.
    at : callable
        ``at(j)`` is the ``(n, p)`` basis and the ``(n,)`` projection weight at level ``j``.
        A continuous dose evaluates one quadrature node per call, so no caller holds them all.
    checks_projection : bool
        Whether the projection itself still needs its check over the rows of positive weight.
        A conditional contrast makes that check where its basis is evaluated.
    """

    terms: tuple[str, ...]
    received: FloatArray
    informative: BoolArray
    levels: tuple[str, ...]
    at: Callable[[int], tuple[FloatArray, FloatArray]]
    checks_projection: bool

    @classmethod
    def of(cls, model: MSMSet | EffectModificationSet, data: CausalData) -> ProjectionRows:
        """The rows of an evaluated model on discrete arms.

        Parameters
        ----------
        model : MSMSet or EffectModificationSet
            The evaluated basis.
        data : CausalData
            The rows it was evaluated on.

        Returns
        -------
        ProjectionRows
            The basis at the received arm and at every arm the target reads.
        """
        treatment = np.asarray(data.treatment, dtype=float)
        recorded = np.asarray(data.treatment_recorded, dtype=bool)
        if isinstance(model, EffectModificationSet):
            # Either contrasted arm's covariate is a nonzero multiple of the same basis row.
            t, r = model.pair
            pair = f"{data.arm_label(t)!r} and {data.arm_label(r)!r}"
            ones = np.ones(model.n)
            return cls(
                terms=model.terms,
                received=model.design,
                informative=recorded & np.isin(treatment, model.pair),
                levels=(f"at the contrasted arms {pair}",),
                at=lambda _: (model.design, ones),
                checks_projection=False,
            )
        received = np.zeros((model.n, model.n_terms))
        informative = np.zeros(model.n, dtype=bool)
        for j, arm in enumerate(model.arms):
            rows = recorded & (treatment == arm)
            received[rows] = model.design[rows, j]
            informative[rows] = model.weights[rows, j] > 0.0
        return cls(
            terms=model.terms,
            received=received,
            informative=informative,
            levels=tuple(f"at arm {data.arm_label(arm)!r}" for arm in model.arms),
            at=lambda j: (model.design[:, j], model.weights[:, j]),
            checks_projection=True,
        )

    @classmethod
    def over_doses(cls, msm: MSM, data: CausalData, density_bins: int | None) -> ProjectionRows:
        """The rows of a working model over a continuous dose, one quadrature node at a time.

        The nodes are those of the coarse rule, which the reported coefficients sum over.

        Parameters
        ----------
        msm : MSM
            The declared working model.
        data : CausalData
            The prepared data.
        density_bins : int or None
            The fit's ``density_bins``, which sets the nodes.

        Returns
        -------
        ProjectionRows
            The basis at the received dose and at every node.
        """
        rule = MSMSet.precheck(msm, data, density_bins=density_bins)
        frame = lazy_frame(lambda: _covariate_frame(data))
        dose = np.asarray(data.treatment, dtype=float)
        weights = _arm_weights(msm, data.treatment, frame, data.n)

        def at(j: int) -> tuple[FloatArray, FloatArray]:
            node = float(rule.nodes[j])
            return (
                _arm_design(msm, node, frame, data.n),
                _arm_weights(msm, node, frame, data.n) * float(rule.mass[j]),
            )

        return cls(
            terms=tuple(msm.terms),
            received=_arm_design(msm, data.treatment, frame, data.n),
            informative=(weights > 0.0) & (dose >= msm.doses[0]) & (dose <= msm.doses[-1]),
            levels=tuple(f"at dose {node:g}" for node in rule.nodes),
            at=at,
            checks_projection=True,
        )

    def gram(self, weights: FloatArray, rows: BoolArray) -> FloatArray:
        """The weighted Gram matrix the projection inverts, over ``rows``."""
        total = np.zeros((len(self.terms), len(self.terms)))
        for j in range(len(self.levels)):
            design, h = self.at(j)
            block = design[rows]
            total += block.T @ (block * (h * weights)[rows, None])
        return total


def _names(terms: Sequence[str], columns: Sequence[int]) -> list[str]:
    return [terms[j] for j in columns]


def refuse_unidentified_projection(
    rows: ProjectionRows,
    data: CausalData,
    folds: Sequence[Folds],
    *,
    by_fold: bool,
    levels: Sequence[float] = (),
) -> None:
    """Refuse a fit whose projection, or one of whose targeting updates, is not identified.

    A block of rows solves one update: each validation fold under fold targeting, each baseline
    stratum of a stratified fit, and otherwise the whole sample.

    Parameters
    ----------
    rows : ProjectionRows
        The basis at the received and at the predicted levels.
    data : CausalData
        The prepared data.
    folds : sequence of Folds
        The realized split of every repeat.
    by_fold : bool
        Whether each validation fold solves its own update.
    levels : sequence of float
        The levels of the intermediate the fit targets, empty without one.

    Raises
    ------
    DataError
        If the rows of positive weight do not identify the projection, or if a block does not
        identify its update at a row and level that the update predicts.
    """
    weights = np.asarray(data.weights, dtype=float)
    positive = weights > 0.0
    if data.has_strata:
        assert data.strata is not None
        blocks: list[tuple[int | None, BoolArray]] = [
            (code, data.strata == code) for code in range(data.n_strata)
        ]
    else:
        blocks = [(None, np.ones(data.n, dtype=bool))]

    def inside(code: int | None) -> str:
        return "" if code is None else f" inside baseline stratum {data.stratum_label(code)}"

    if rows.checks_projection:
        for code, block in blocks:
            gap = unidentified_terms(rows.gram(weights, block))
            if gap:
                raise _UnidentifiedProjectionError(
                    f"the rows of positive weight do not identify the terms "
                    f"{_names(rows.terms, gap)}{inside(code)}, so the projection they define is "
                    "not a single coefficient vector.",
                    alternative="Drop the term, or give weight to rows where it varies.",
                )

    fitted = positive & rows.informative & np.asarray(data.observed, dtype=bool)

    def gap_in(block: BoolArray, usable: BoolArray) -> tuple[str, list[str]] | None:
        predicted = positive & block

        def predictions() -> Iterator[FloatArray]:
            for j in range(len(rows.levels)):
                design, h = rows.at(j)
                yield design[predicted & (h > 0.0)]

        found = unidentified_update(rows.received[usable & block], predictions)
        if found is None:
            return None
        return rows.levels[found[0]], _names(rows.terms, found[1])

    for level in levels or (None,):
        usable, held = fitted, ""
        if level is not None:
            assert data.intermediate is not None
            usable = fitted & (np.asarray(data.intermediate, dtype=float) == float(level))
            held = f" and {data.intermediate_name or 'Z'} at {data.intermediate_label(level)}"
        for code, block in blocks:
            found = gap_in(block, usable)
            if found is not None:
                raise _UnidentifiedProjectionError(
                    f"the outcome regression cannot be updated {found[0]}{inside(code)}: the rows "
                    f"with an observed outcome{held} and positive weight do not identify the terms "
                    f"{found[1]} there, so the estimate would depend on how they are coded.",
                    alternative=(
                        "Merge the rare level of the modifier into another, or drop the term."
                    ),
                )
        if not by_fold:
            continue
        for repeat, draw in enumerate(folds):
            if draw.is_single:
                continue
            for index, (_, test) in enumerate(draw):
                found = gap_in(_mask(test, data.n), usable)
                if found is None:
                    continue
                fold = f"validation fold {index}"
                if len(folds) > 1:
                    fold += f" of repeat {repeat}"
                raise _UnidentifiedProjectionError(
                    "targeting_scheme='fold' updates the outcome regression inside every "
                    f"validation fold, and {fold} cannot update it {found[0]}: its rows with an "
                    f"observed outcome{held} and positive weight do not identify the terms "
                    f"{found[1]} there, so the estimate would depend on how they are coded.",
                    alternative=(
                        "Use one pooled fluctuation (targeting_scheme='pooled'), merge the rare "
                        "level of the modifier into another, or drop the term."
                    ),
                )


def folds_without_projection(
    model: MSMSet | EffectModificationSet,
    weights: FloatArray,
    folds: Sequence[IntArray],
    repeat: int | None = None,
) -> dict[int, str]:
    """The validation folds whose own rows do not identify the projection, and why.

    Parameters
    ----------
    model : MSMSet or EffectModificationSet
        The evaluated basis of the whole sample.
    weights : ndarray
        ``(n,)`` observation weights.
    folds : sequence of ndarray
        The rows of each validation fold.
    repeat : int or None
        The draw the folds belong to, named in each reason when the fit has several.

    Returns
    -------
    dict
        The reason by fold, as a clause that names the fold, and empty when every fold
        identifies every coefficient.
    """
    if isinstance(model, EffectModificationSet):
        n_levels = 1

        def at(j: int, rows: IntArray) -> tuple[FloatArray, FloatArray]:
            return model.design[rows], np.ones(rows.size)

    else:
        n_levels = model.coarse

        def at(j: int, rows: IntArray) -> tuple[FloatArray, FloatArray]:
            level = slice(j, j + 1)
            return model.design_tile(rows, level)[:, 0], model.weights_tile(rows, level)[:, 0]

    out: dict[int, str] = {}
    for index, test in enumerate(folds):
        fold = f"validation fold {index}" + ("" if repeat is None else f" of repeat {repeat}")
        rows = test[weights[test] > 0.0]
        if not rows.size:
            out[index] = f"{fold} holds no row of positive weight"
            continue
        gram = np.zeros((len(model.terms), len(model.terms)))
        low, high = np.full(len(model.terms), np.inf), np.full(len(model.terms), -np.inf)
        for j in range(n_levels):
            design, h = at(j, rows)
            read = design[h > 0.0]
            gram += read.T @ (read * (h * weights[rows])[h > 0.0, None])
            low = np.minimum(low, read.min(axis=0, initial=np.inf))
            high = np.maximum(high, read.max(axis=0, initial=-np.inf))
        gap = unidentified_terms(gram)
        if gap:
            # A constant column of the model is not what the fold is missing.
            still = [k for k in gap if low[k] == high[k] and not _constant(model, k)]
            where = fold if rows.size == test.size else f"the rows of positive weight of {fold}"
            verb = "does" if len(still) == 1 else "do"
            out[index] = (
                f"{_names(model.terms, still)} {verb} not vary in {where}"
                if still
                else f"{_names(model.terms, gap)} are collinear in {where}"
            )
            continue
        try:
            # The model's own rule reads its columns unscaled, and slicing it raises that refusal.
            model.subset(test)
        except _UnidentifiedProjectionError:
            out[index] = f"the scales of {list(model.terms)} are too far apart in {fold}"
    return out


def _constant(model: MSMSet | EffectModificationSet, term: int) -> bool:
    column = model.design[..., term]
    return bool(np.all(column == column.flat[0]))


def _mask(rows: IntArray, n: int) -> BoolArray:
    out = np.zeros(n, dtype=bool)
    out[rows] = True
    return out


def projection_rows(estimator: Any, data: CausalData) -> ProjectionRows | None:
    """The rows of the working model ``estimator`` declares, or ``None`` when it has none.

    Parameters
    ----------
    estimator : TMLE
        The estimator, whose ``msm`` or ``effect_modification`` names the basis.
    data : CausalData
        The prepared data.

    Returns
    -------
    ProjectionRows or None
        The basis evaluated on ``data``.
    """
    if estimator.effect_modification is not None:
        return ProjectionRows.of(
            EffectModificationSet.evaluate(estimator.effect_modification, data), data
        )
    if estimator.msm is None:
        return None
    if data.is_continuous_treatment:
        return ProjectionRows.over_doses(estimator.msm, data, estimator.density_bins)
    return ProjectionRows.of(MSMSet.evaluate(estimator.msm, data), data)
