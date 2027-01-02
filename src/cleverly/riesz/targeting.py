"""The stage-group fluctuation of the Riesz engine: the pre-solve guard, the solve, the routing.

One stage group is the members of a stack whose stage reads one fitted regression, such as the
arms of a point ATE or the policies of a modified treatment policy effect. The group is
fluctuated jointly, one column per member, with one pooled coefficient per column
(Balkus, Testa and Hejazi 2026, Algorithm 1, lines 5 and 6).

:func:`check_direction` raises before the solve when a column of the observed representer
``omega_observed`` gives no direction to solve along: a non-finite entry, a column that is zero
on every residual row, or a logistic score with no root inside the solver's clip. The solve is
the shipped :func:`~cleverly.fluctuation.iterative.solve_fluctuation`. ``submodel="weighted"``
takes its weighted form, which keeps the sign of the representer as the regressor and moves its
magnitude into the loss weight. :func:`route_failure` reads the shipped failure classification
of a solve that did not converge: a degenerate direction raises, and a solve that stopped short
warns and leaves the fit's interval withheld (``riesz_score_unsolved``).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final, Literal

import numpy as np

from .._typing import BoolArray, FloatArray
from .._warnings import warn as _warn
from ..data.weighting import positive_rows
from ..exceptions import CleverlyError, ConvergenceWarning
from ..fluctuation import iterative
from ..fluctuation.iterative import Fluctuation, InitialFit
from ..fluctuation.submodel import Submodel
from ..utils.bounds import OutcomeFloor

__all__ = [
    "RAISED_FAILURES",
    "UNSOLVED_FAILURES",
    "StageName",
    "check_direction",
    "route_failure",
    "solve_stage",
]

#: The failures of the shipped classification that mark a degenerate direction. The guard
#: should have excluded each, so the engine raises instead of reporting the fit.
RAISED_FAILURES: Final[tuple[str, ...]] = (
    "singular_hessian",
    "nonfinite_step",
    "separation_suspected",
)

#: The failures of a solve that stopped short of the root. The engine warns, keeps the point
#: estimate, and withholds the interval under ``riesz_score_unsolved``.
UNSOLVED_FAILURES: Final[tuple[str, ...]] = (
    "bounds_pinned",
    "line_search_exhausted",
    "max_iter_reached",
)


class StageName:
    """How an error or a warning names one stage of one member.

    Parameters
    ----------
    stage : int
        The stored index, counted from the innermost stage.
    n_stages : int
        The number of stages of the member, which gives the paper index ``J - stage``.
    """

    def __init__(self, stage: int, n_stages: int) -> None:
        self.stage = int(stage)
        self.paper_index = int(n_stages) - int(stage)

    def text(self, member: str) -> str:
        """The phrase ``member 'm' at stage j (paper stage t)``.

        Parameters
        ----------
        member : str
            The member's label.

        Returns
        -------
        str
            The phrase.
        """
        return f"member {member!r} at stage {self.stage} (paper stage {self.paper_index})"


def _degenerate(stage: StageName, member: str, condition: str) -> CleverlyError:
    return CleverlyError(
        f"the Riesz fluctuation of {stage.text(member)} has no direction to solve along: "
        f"{condition}. The fluctuation would leave this stage's score equation unsolved, so "
        "the fit stops instead of reporting epsilon = 0.",
        alternative=(
            "Check overlap of the treatment arms or policies, the outcome on the residual "
            "rows, and the representer of this stage."
        ),
    )


def check_direction(
    columns: FloatArray,
    outcome: FloatArray,
    weights: FloatArray,
    rows: BoolArray,
    *,
    members: Sequence[str],
    stage: StageName,
    kind: Literal["logistic", "linear"],
    floor: OutcomeFloor,
) -> None:
    """Raise when a column of ``omega_observed`` gives the solve no direction with a root.

    On the residual rows ``R_j``, a column must be finite everywhere and nonzero somewhere.
    Under the logistic fluctuation with an outcome that is not constant on ``R_j``, the
    clipped score of each column must change sign between ``epsilon = -inf`` and
    ``epsilon = +inf``, where the edges ``[l, u]`` of the solve hold the limits (the clip of
    an explicit ``submodel_alpha``, and the guard of ``logit`` otherwise):

    .. code-block:: text

        s(+inf) = sum_{omega>0} w omega (Z - u) + sum_{omega<0} w omega (Z - l)
        s(-inf) = sum_{omega>0} w omega (Z - l) + sum_{omega<0} w omega (Z - u)

    and the column has no root when ``s(+inf) >= 0`` or ``s(-inf) <= 0``. The limits read
    one column with the others held, which is the joint score's limit along that column when
    no row carries two nonzero columns. Columns that share rows (the policies of one effect)
    are checked one by one only for finiteness and support, and a joint score without a root
    is left to the solver's classification (:func:`route_failure`).

    Parameters
    ----------
    columns : ndarray of shape (n, k)
        The observed representer of each member of the stage group.
    outcome : ndarray of shape (n,)
        The stage's residual source on the fluctuation's ``[0, 1]`` scale.
    weights : ndarray of shape (n,)
        The mean-one observation weights.
    rows : ndarray of bool, shape (n,)
        The residual rows ``R_j``.
    members : sequence of str
        The label of each column's member.
    stage : StageName
        The stage, for the message.
    kind : {"logistic", "linear"}
        The fluctuation's link.
    floor : OutcomeFloor
        The interval of the solve, the object :func:`solve_stage` receives.

    Raises
    ------
    CleverlyError
        Naming the member, the stage and the failing condition.
    """
    rows = positive_rows(weights, rows)
    omega = np.asarray(columns, dtype=float)[rows]
    z = np.asarray(outcome, dtype=float)[rows]
    w = np.asarray(weights, dtype=float)[rows]
    for column, member in enumerate(members):
        values = omega[:, column]
        if not np.all(np.isfinite(values)):
            raise _degenerate(stage, member, "its representer is not finite on a residual row")
        if not np.any(values != 0.0):
            raise _degenerate(stage, member, "its representer is zero on every residual row")
    if kind != "logistic" or z.size == 0 or np.all(z == z[0]):
        return
    disjoint = bool(np.all(np.count_nonzero(omega, axis=1) <= 1))
    if not disjoint:
        return
    low, high = floor.edges
    for column, member in enumerate(members):
        values = omega[:, column]
        positive, negative = values > 0.0, values < 0.0
        weighted = w * values
        upper = float(
            np.sum(weighted[positive] * (z[positive] - high))
            + np.sum(weighted[negative] * (z[negative] - low))
        )
        lower = float(
            np.sum(weighted[positive] * (z[positive] - low))
            + np.sum(weighted[negative] * (z[negative] - high))
        )
        if upper >= 0.0 or lower <= 0.0:
            side = "+inf" if upper >= 0.0 else "-inf"
            value = upper if upper >= 0.0 else lower
            raise _degenerate(
                stage,
                member,
                f"its logistic score has no root inside the clip [{low:g}, {high:g}]: "
                f"the clipped score at epsilon = {side} is {value:.6g}, of the sign it has at "
                "epsilon = 0 or zero",
            )


def solve_stage(
    outcome: FloatArray,
    initial: InitialFit,
    submodel: Submodel,
    weights: FloatArray,
    rows: BoolArray,
    *,
    form: Literal["covariate", "weighted"],
    kind: Literal["logistic", "linear"],
    floor: OutcomeFloor,
    max_iter: int,
    tol: float,
) -> Fluctuation:
    """Solve one stage group's pooled fluctuation.

    Parameters
    ----------
    outcome : ndarray of shape (n,)
        The residual source on the ``[0, 1]`` scale.
    initial : InitialFit
        The stage regression at the observed state and at each member's intervention state.
    submodel : Submodel
        ``omega_observed`` as the observed covariate and each member's ``omega_plugin`` block.
    weights : ndarray of shape (n,)
        The mean-one observation weights.
    rows : ndarray of bool, shape (n,)
        The residual rows ``R_j``.
    form : {"covariate", "weighted"}
        The clever-covariate regression, or its weighted form.
    kind : {"logistic", "linear"}
        The fluctuation's link.
    floor : OutcomeFloor
        The interval of the logistic submodel.
    max_iter : int
        The most Newton steps.
    tol : float
        The tolerance on the relative score.

    Returns
    -------
    Fluctuation
        The shipped solver's record. Its warning is left to :func:`route_failure`, which
        names the stage.
    """
    return iterative.solve_fluctuation(
        outcome,
        initial,
        submodel,
        weights,
        rows,
        kind=kind,
        target_weights=form == "weighted",
        floor=floor,
        max_iter=max_iter,
        tol=tol,
        warn=False,
    )


def route_failure(
    fluctuation: Fluctuation, *, members: Sequence[str], stage: StageName, tol: float
) -> bool:
    """Raise, warn, or pass on a solved stage group, by the shipped failure classification.

    Parameters
    ----------
    fluctuation : Fluctuation
        The solve's record. Its ``failure`` comes from the shipped classification.
    members : sequence of str
        The labels of the group's members.
    stage : StageName
        The stage, for the message.
    tol : float
        The solver's tolerance, for the message.

    Returns
    -------
    bool
        ``True`` when the score equation is solved, ``False`` when the solve stopped short
        and a :class:`~cleverly.exceptions.ConvergenceWarning` was issued.

    Raises
    ------
    CleverlyError
        When the failure is one of :data:`RAISED_FAILURES`.
    """
    if fluctuation.converged:
        return True
    failure = fluctuation.failure
    named = ", ".join(stage.text(member) for member in members)
    explanation = fluctuation.describe_failure() if failure is not None else "cause not identified"
    if failure in RAISED_FAILURES:
        raise CleverlyError(
            f"the Riesz fluctuation of {named} failed with {failure}: {explanation}. The "
            "direction is degenerate, so the fit stops instead of reporting the stage.",
            alternative=(
                "Check overlap of the treatment arms or policies and the representer of this stage."
            ),
        )
    _warn(
        f"the Riesz fluctuation of {named} stopped with {failure} before driving the relative "
        f"score below {tol:g}: {explanation}. The point estimate stands; its interval, p-value "
        "and band are withheld (riesz_score_unsolved).",
        ConvergenceWarning,
        stacklevel=2,
    )
    return False
