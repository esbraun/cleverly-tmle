"""The fitted artifacts of the Riesz engine: one record per member and stage, and the result.

A :class:`RieszStageFit` keeps the arrays one stage of one member was targeted with: the rows
it reads, its representer at the observed and at the intervention state, the stage
regression before and after the fluctuation, and the solver's record. The influence curve
of the member is recomputed from them,

.. code-block:: text

    D = w * (omega_observed * 1(R) * (Z - Q*_observed) + P* - psi*)

on the fluctuation's ``[0, 1]`` scale, and :class:`RieszResult` reports it through the shipped
point-treatment result.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from .._typing import BoolArray, FloatArray, IntArray
from ..estimators.base import TMLEResult
from ..fluctuation.iterative import Fluctuation
from .contracts import STORAGE

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .diagnostics import StageDiagnostics
    from .direct import DirectRepresenter
    from .representers import Component

__all__ = ["RieszResult", "RieszStageFit", "stack_curve"]


@dataclass(frozen=True)
class RieszStageFit:
    """The arrays one stage of one member of a Riesz fit was targeted with.

    Parameters
    ----------
    member : str
        The member's label: the arm, or the policy, whose parameter the member reports.
    stage : int
        The stored index, counted from the innermost stage.
    paper_index : int
        The stage's index in Balkus, Testa and Hejazi (2026, Theorem 2), counted from the
        outermost stage.
    group : str
        The stage group the member was fluctuated in, jointly with the other members of
        the group.
    column : int
        The member's column of the stage group's fluctuation.
    moment_rows : ndarray of bool
        The rows ``A_j`` the stage regression is fitted on.
    residual_rows : ndarray of bool
        The rows ``R_j`` whose residual enters the score.
    residual_source : ndarray of float
        The stage's pseudo-outcome ``Z`` on the fluctuation's ``[0, 1]`` scale.
    alpha : ndarray of float
        The stage representer at the observed state.
    alpha_star : ndarray of float
        The stage representer at the member's intervention state: shape ``(n,)``, or
        ``(n, S)`` with one column per term when the stage map has ``S > 1`` terms.
    omega_observed : ndarray of float
        The product of the stage representers that multiplies the stage's residual.
    omega_plugin : ndarray of float
        Shape ``(n, k)``: every column of the stage group's representer at this member's
        intervention state, which moves the member's plug-in. Column :attr:`column` is the
        member's own product at that state. A member fluctuated alone (the generic
        recursion) has one column per term of its stage map.
    initial_observed : ndarray of float
        The stage regression at the observed state, before the fluctuation.
    initial_plugin : ndarray of float
        The stage map of the regression before the fluctuation: the regression at the
        intervention state, or the weighted sum of its terms.
    targeted_observed : ndarray of float
        The targeted regression at the observed state.
    targeted_plugin : ndarray of float
        The targeted plug-in ``P*``, the stage map of the targeted regression, which is the
        next stage's residual source.
    fluctuation : Fluctuation
        The solver's record of the stage group, shared by its members: ``epsilon``,
        ``converged`` and ``failure``.
    folds : ndarray of int
        The validation fold of each row.
    representer : {"analytic", "direct", "provided"}
        The strategy the representer came from.
    level : float or None
        The member's level in the stage group: its arm code or its policy component code.
    direct : DirectRepresenter or None
        A direct fit's stored folds, dictionaries, scales and coefficients, shared by the
        members of the group, from which ``alpha`` and ``alpha_star`` are recomputed bit for
        bit; ``None`` for another strategy.
    diagnostics : StageDiagnostics or None
        The stored validation of the member and stage (plan 6.5).
    components : tuple of Component
        The factors whose product is ``alpha`` and ``alpha_star``: the treatment and, with
        a missing outcome, the observation factor of an analytic representer; one
        ``"direct"`` factor for a learned one, and the treatment and censoring factors of
        an analytic regimen node.
    """

    member: str
    stage: int
    paper_index: int
    group: str
    column: int
    moment_rows: BoolArray
    residual_rows: BoolArray
    residual_source: FloatArray
    alpha: FloatArray
    alpha_star: FloatArray
    omega_observed: FloatArray
    omega_plugin: FloatArray
    initial_observed: FloatArray
    initial_plugin: FloatArray
    targeted_observed: FloatArray
    targeted_plugin: FloatArray
    fluctuation: Fluctuation
    folds: IntArray
    representer: Literal["analytic", "direct", "provided"]
    level: float | None = None
    direct: DirectRepresenter | None = None
    diagnostics: StageDiagnostics | None = None
    components: tuple[Component, ...] = ()

    @property
    def epsilon(self) -> FloatArray:
        """The stage group's pooled fluctuation coefficients, one per member."""
        return np.asarray(self.fluctuation.epsilon, dtype=float)

    def score(self, weights: FloatArray) -> float:
        """The member's score ``mean(w * omega_observed * 1(R) * (Z - Q*))`` at this stage.

        Parameters
        ----------
        weights : ndarray of float
            The fit's mean-one observation weights.

        Returns
        -------
        float
            The score, which the fluctuation drives to zero up to the solver's tolerance.
        """
        return float(np.mean(np.asarray(weights, dtype=float) * self._weighted_residual()))

    def curve(self, weights: FloatArray, psi: float) -> FloatArray:
        """The member's influence curve recomputed from the stored arrays.

        Parameters
        ----------
        weights : ndarray of float
            The fit's mean-one observation weights.
        psi : float
            The member's targeted estimate on the fluctuation's ``[0, 1]`` scale.

        Returns
        -------
        ndarray of float
            ``w * (omega_observed * 1(R) * (Z - Q*) + P* - psi)``, on the ``[0, 1]`` scale.
        """
        w = np.asarray(weights, dtype=float)
        return w * (self._weighted_residual() + self.targeted_plugin - psi)

    def _weighted_residual(self) -> FloatArray:
        residual = np.where(self.residual_rows, self.residual_source - self.targeted_observed, 0.0)
        return np.where(self.residual_rows, self.omega_observed * residual, 0.0)


def stack_curve(stages: Sequence[RieszStageFit], weights: FloatArray, psi: float) -> FloatArray:
    """One member's influence curve recomputed from its stored stages (plan 2.3).

    .. code-block:: text

        D = w * (P*_{J-1} + sum_j omega_observed[j] * 1(R_j) * (Z*_j - Q*_j) - psi*)

    Parameters
    ----------
    stages : sequence of RieszStageFit
        The member's records, innermost first.
    weights : ndarray of float
        The fit's mean-one observation weights.
    psi : float
        The member's targeted estimate on the fluctuation's ``[0, 1]`` scale.

    Returns
    -------
    ndarray of float
        The curve on the ``[0, 1]`` scale. A residual is zero off its stage's residual rows
        before it is multiplied, so a missing value is never read.
    """
    w = np.asarray(weights, dtype=float)
    total = np.asarray(stages[-1].targeted_plugin, dtype=float) - psi
    for stage in stages:
        total = total + stage._weighted_residual()
    return w * total


@dataclass(frozen=True, repr=False)
class RieszResult(TMLEResult):
    """A fitted Riesz-representer TMLE of a point-treatment effect.

    It is the shipped point-treatment result, with the arrays each stage was targeted with.
    Every estimate, its influence curve and its interval are read as on
    :class:`~cleverly.TMLEResult`.

    Parameters
    ----------
    estimates : dict of str to ParameterEstimate
        Estimates keyed by stable parameter alias.
    repeats : tuple of RepeatFit
        One record per draw of the cross-fitting split, with the nuisances and the
        fluctuations.
    data : CausalData
        Validated study data.
    config : TMLEConfig
        Normalized implementation configuration.
    estimator : Any or None
        The engine that produced this result.
    provenance : Provenance or None
        Runtime, dependency, and data fingerprints.
    simultaneous : SimultaneousBands or None
        Joint confidence bands for multi-parameter fits.
    bootstrap : BootstrapResult or None
        Always ``None``: the Riesz engine refuses the bootstrap.
    intermediate_value : float or None
        Always ``None``: the Riesz engine refuses an intermediate variable.
    extra : dict
        Method-specific fitted artifacts.
    identified_effect : IdentifiedEffect or None
        Causal question and identifying assumptions.
    method : RieszTMLEMethod or None
        Typed public method configuration.
    parameter_keys : dict of str to ParameterKey
        Structured identities for reported aliases.
    fitted_method : str
        ``"riesz_tmle"``.
    solved_corrections : bool
        Always ``False``.
    fit_warnings : tuple of FitWarning
        The package warnings the fit raised.
    stacks : tuple of tuple of RieszStageFit
        One tuple per draw of the split, holding a record per member and stage, stored
        innermost first.
    strategy : {"analytic", "direct", "provided"}
        Where each stage's representer came from.
    submodel : {"covariate", "weighted"}
        The fluctuation submodel.
    storage : str
        ``"innermost_first"``, the stage order of :attr:`stacks`.

    Attributes
    ----------
    assessment_cache : AssessmentCache
        Saved diagnostic and sensitivity outputs.

    See Also
    --------
    cleverly.RieszTMLEMethod : The method that fits it.
    cleverly.TMLEResult : The result whose estimates and operations it shares.
    """

    stacks: tuple[tuple[RieszStageFit, ...], ...] = ()
    strategy: Literal["analytic", "direct", "provided"] = "analytic"
    submodel: Literal["covariate", "weighted"] = "covariate"
    storage: str = STORAGE

    def _validate_loaded(self) -> None:
        """Run the post-load validity check of :mod:`cleverly.riesz.persistence` on this result."""
        from .persistence import validate_loaded

        validate_loaded(self)

    @classmethod
    def from_fit(
        cls,
        result: TMLEResult,
        stacks: Sequence[Sequence[RieszStageFit]],
        *,
        strategy: Literal["analytic", "direct", "provided"],
        submodel: Literal["covariate", "weighted"],
    ) -> RieszResult:
        """The Riesz result of a fitted point-treatment result and its stage records.

        Parameters
        ----------
        result : TMLEResult
            The result the engine's shared assembly built.
        stacks : sequence of sequence of RieszStageFit
            The stage records of each draw.
        strategy : {"analytic", "direct", "provided"}
            The representer strategy.
        submodel : {"covariate", "weighted"}
            The fluctuation submodel.

        Returns
        -------
        RieszResult
            The same estimates and artifacts, with the stage records.
        """
        shared: dict[str, Any] = {
            item.name: getattr(result, item.name) for item in fields(TMLEResult) if item.init
        }
        return cls(
            **shared,
            stacks=tuple(tuple(draw) for draw in stacks),
            strategy=strategy,
            submodel=submodel,
        )
