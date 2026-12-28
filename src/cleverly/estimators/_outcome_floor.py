"""The groups of rows that set the outcome floor of a point-treatment targeting step.

Logistic targeting keeps its outcome predictions inside an interval.  Under
``submodel_alpha="auto"`` the interval follows the outcome
(:func:`~cleverly.utils.bounds.resolve_outcome_floor`), and it must be small against the
rarest mean the fit reports.  A **group** is therefore a set of scored rows that carries one
reported mean.  The observed arms are always groups.  The followers of a rule, a baseline
stratum and a level of a discrete modifier are smaller sets inside a common arm, and a floor
that pooled them with the rest of the arm would bias their means.

The solver does not see the treatment, so the groups are built here, once for every route.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from .._typing import BoolArray, FloatArray, IntArray
from ..inference.influence import constant_outcome_cells
from ..utils.bounds import OUTCOME_FLOOR_CAP, OutcomeFloor, resolve_outcome_floor
from .direct_effect import targeted_rows

if TYPE_CHECKING:
    from ..data.causal_data import CausalData
    from ..fluctuation.submodel import TargetGroup
    from ._nuisance import NuisanceEstimates

__all__ = ["FloorSource", "constant_arm_rows", "design_levels", "floor_source", "split_groups"]

#: The most distinct values a working model's column may take and still split an arm into
#: groups.  A column with more is continuous: no level has a reported mean of its own.  Also the
#: most cells of the discrete columns together that are groups, unless the columns fit each cell.
_MOST_LEVELS = 20


@dataclass(frozen=True)
class FloorSource:
    """What a targeting step needs to resolve its outcome floor, for all rows or some.

    Parameters
    ----------
    alpha : float or "auto"
        The ``submodel_alpha`` of the fit.
    outcome : ndarray
        The outcome on the solver's scale.
    initial : ndarray
        The initial predictions at the observed treatment, before any clip.
    weights : ndarray
        The observation weights.
    scored : ndarray of bool
        The rows whose residual enters the score.
    groups : tuple of ndarray
        One mask or non-negative weight per row for each reported mean.
    continues : bool
        Whether the solve starts at a fit that was already targeted, so that it keeps the
        floor of the first call and clips nothing at its start.
    constant : ndarray of bool, optional
        The rows of the arms of a yes/no outcome that hold one value.  Every estimate that
        reads such an arm takes ``"constant_arm_cell_plugin"``, so the arm does not count as
        a group with few events.
    """

    alpha: float | str
    outcome: FloatArray
    initial: FloatArray
    weights: FloatArray
    scored: BoolArray
    groups: tuple[FloatArray | BoolArray, ...]
    continues: bool = False
    constant: BoolArray | None = None

    def at(self, rows: IntArray | None = None) -> OutcomeFloor:
        """The floor of a solve on ``rows``, resolved from those rows alone."""
        index = np.flatnonzero(self.scored) if rows is None else rows[self.scored[rows]]
        floor = resolve_outcome_floor(
            self.alpha,
            self.outcome[index],
            self.initial[index],
            self.weights[index],
            groups=[group[index] for group in self.groups],
            withheld=None if self.constant is None else self.constant[index],
            cap=OUTCOME_FLOOR_CAP,
        )
        return floor.continued() if self.continues else floor


def floor_source(
    data: CausalData,
    nuisance: NuisanceEstimates,
    group: TargetGroup,
    alpha: float | str,
    *,
    intermediate_value: float | None = None,
) -> FloorSource:
    """The inputs of the outcome floor of one target group.

    Parameters
    ----------
    data : CausalData
        The data the targeting step reads.
    nuisance : NuisanceEstimates
        The fit's nuisances, whose evaluated rules, policies, tilts and working model name
        the reported means.
    group : str
        The target group the step solves.
    alpha : float or "auto"
        The ``submodel_alpha`` of the fit.
    intermediate_value : float, optional
        The level of a controlled direct effect, which scores only the rows at that level.

    Returns
    -------
    FloorSource
        The inputs, for all rows.
    """
    first = nuisance.outcome if nuisance.floor_outcome is None else nuisance.floor_outcome
    scored = np.asarray(targeted_rows(data, intermediate_value), dtype=bool)
    outcome = nuisance.scaler.scale(np.asarray(data.outcome, dtype=float))
    return FloorSource(
        alpha=alpha,
        outcome=outcome,
        initial=np.asarray(first.observed, dtype=float),
        weights=np.asarray(data.weights, dtype=float),
        scored=scored,
        groups=tuple(_groups(data, nuisance, group)),
        continues=nuisance.floor_outcome is not None,
        constant=constant_arm_rows(data, scored),
    )


def constant_arm_rows(data: CausalData, scored: BoolArray) -> BoolArray | None:
    """The rows of the arms of a yes/no outcome whose scored outcomes all hold one value.

    Every estimate that reads such an arm withholds its interval.  That is not so for a
    continuous outcome.  Its effect among the treated has one score column over both arms, so
    it keeps an interval when the control arm costs nothing, and that interval is too short.

    Parameters
    ----------
    data : CausalData
        The data the targeting step reads.
    scored : ndarray of bool
        The rows whose residual enters the score.

    Returns
    -------
    ndarray of bool or None
        One entry per row, or ``None`` when no arm is constant.  A dose and a vector
        treatment have no arms.
    """
    if data.family != "binomial":
        return None
    if data.treatment_kind == "vector" or data.is_continuous_treatment:
        return None
    treatment = np.asarray(data.treatment, dtype=float)
    cells = constant_outcome_cells(
        data.outcome, treatment, scored, weights=data.weights, observed=data.observed
    )
    return np.isin(treatment, list(cells)) if cells else None


def split_groups(
    groups: list[FloatArray | BoolArray], levels: list[BoolArray]
) -> list[FloatArray | BoolArray]:
    """Each group within each level; the groups themselves when there are no levels."""
    if not levels:
        return groups
    return [group * level for group in groups for level in levels]


def _groups(
    data: CausalData, nuisance: NuisanceEstimates, group: TargetGroup
) -> list[FloatArray | BoolArray]:
    everyone: list[FloatArray | BoolArray] = [np.ones(data.n, dtype=bool)]
    if (
        group == "natural_course"
        or data.treatment_kind == "vector"
        or data.is_continuous_treatment
        or not nuisance.arms
    ):
        # No arm has a mean of its own on a dose, and the natural course reports one mean.
        found = everyone
    else:
        treatment = np.asarray(data.treatment, dtype=float)
        arms: list[FloatArray | BoolArray] = [treatment == level for level in nuisance.arms]
        found = arms + _policy_groups(nuisance, treatment, group)
        design: Any = None
        if group == "msm" and nuisance.msm is not None and nuisance.msm.design_by_row:
            design = np.asarray(nuisance.msm.design, dtype=float)
        elif nuisance.effect_modification is not None and group in (
            "effect_modification",
            "effect_modification_ratio",
            "effect_modification_ratio_strata",
        ):
            design = np.asarray(nuisance.effect_modification.design, dtype=float)
        if design is not None:
            found = found + split_groups(arms, design_levels(design))
    if data.has_strata:
        assert data.strata is not None
        found = split_groups(found, [data.strata == code for code in range(data.n_strata)])
    return found


def _policy_groups(
    nuisance: NuisanceEstimates, treatment: FloatArray, group: TargetGroup
) -> list[FloatArray | BoolArray]:
    """One weight per rule, policy or tilt: its probability of the arm each row received.

    For a rule this marks its followers.  No inverse propensity enters.  A row whose treatment
    is missing received no arm, so its weight is zero.
    """
    arms = np.asarray(nuisance.arms, dtype=float)
    seen = np.isin(treatment, arms)
    column = np.searchsorted(arms, np.where(seen, treatment, arms[0]))
    row = np.arange(treatment.shape[0])
    if group == "regime" and nuisance.regimes is not None:
        chance = np.asarray(nuisance.regimes.values, dtype=float)[row, column]
    elif group == "ipsi" and nuisance.incremental is not None:
        chance = np.asarray(nuisance.incremental.values, dtype=float)[row, column]
    elif group == "mtp" and nuisance.policies is not None and nuisance.policies.is_discrete:
        fitted = np.asarray(nuisance.propensity.values, dtype=float)[row, column]
        chance = np.asarray(nuisance.policies.policy_ratio, dtype=float) * fitted[:, None]
    else:
        return []
    return [np.where(seen, np.maximum(chance[:, r], 0.0), 0.0) for r in range(chance.shape[1])]


def design_levels(design: FloatArray) -> list[BoolArray]:
    """The rows at each level of the discrete columns of a working model's design.

    The levels of one column miss the level that a set of indicators leaves out, whose mean is
    the intercept.  So the rows that agree in every discrete column, a **cell**, are groups as
    well.  Many cells hold few rows each, and a model without all products reports no mean of one
    cell.  Past :data:`_MOST_LEVELS` cells they are therefore groups only when the columns fit
    each cell its own mean.

    Parameters
    ----------
    design : ndarray
        The design evaluated at each row, ``(n, ...)``.  The columns of an arm-wise design
        that repeat one modifier give the same rows, which are kept once.

    Returns
    -------
    list of ndarray of bool
        One mask per distinct set of rows.  Empty when no column splits the rows.
    """
    flat = np.asarray(design, dtype=float).reshape(design.shape[0], -1)
    levels: list[BoolArray] = []
    seen: set[bytes] = set()
    discrete: list[int] = []

    def add(mask: BoolArray) -> None:
        key = np.packbits(mask).tobytes()
        if key not in seen:
            seen.add(key)
            levels.append(mask)

    for j in range(flat.shape[1]):
        column = flat[:, j]
        if np.unique(column[:1000]).size > _MOST_LEVELS:
            continue
        values = np.unique(column)
        if values.size > _MOST_LEVELS or values.size == 1:
            continue
        discrete.append(j)
        for value in values:
            add(column == value)
    if len(discrete) > 1:
        cells, of_row = np.unique(flat[:, discrete], axis=0, return_inverse=True)
        if len(cells) <= _MOST_LEVELS or _saturated(cells):
            for cell in range(len(cells)):
                add(of_row.reshape(-1) == cell)
    return levels


def _saturated(cells: FloatArray) -> bool:
    """Whether the columns and an intercept fit every cell, one per row, its own mean."""
    if len(cells) > cells.shape[1] + 1:
        return False
    design = np.column_stack([np.ones(len(cells)), cells / np.max(np.abs(cells), axis=0)])
    return int(np.linalg.matrix_rank(design)) == len(cells)
