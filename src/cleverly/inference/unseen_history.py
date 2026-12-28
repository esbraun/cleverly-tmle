r"""How far an error in treatment histories that no unit has can move an estimate.

A stochastic policy can send units to a treatment that no unit received after a given treatment
history. The outcome regression extrapolates there. No residual enters the influence curve for
such a history, so an error of the regression moves the estimate and leaves its standard error
alone.

A longitudinal fit gives each of its means :math:`c` the shift :math:`b_c = U_c\sigma_c`: the
share :math:`U_c` of the policy's population that is in such histories, times one standard
deviation of the outcome (:mod:`cleverly.longitudinal.unseen_history`). To first order, an
estimate with gradient :math:`\lambda` over the means can move by

.. math::

    \sum_c |\lambda_c|\, b_c .

Its interval is withheld, under ``"unseen_history_plugin"``, when that sum is at least
:data:`UNSEEN_HISTORY_BIAS` of its own analytic standard error. The absolute values are added
because nothing says that the errors of two means cancel.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, Final

import numpy as np

from .._inference_status import UNSEEN_HISTORY_STATUS, InferenceStatus, precedent_status
from .._typing import FloatArray

__all__ = [
    "UNSEEN_HISTORY_BIAS",
    "UnseenShift",
    "UnseenShifts",
    "with_unseen",
]

#: The share of a standard error at which a possible shift withholds the interval. A chosen
#: tolerance: for a normal estimate with a right standard error, a fixed bias of half a standard
#: error leaves a 95% interval with 92% coverage, and a bias of one with 83%.
UNSEEN_HISTORY_BIAS: Final[float] = 0.5


@dataclass(frozen=True, eq=False)
class UnseenShifts:
    """The possible shift of every mean, or every coefficient, of one fit.

    Parameters
    ----------
    names : tuple of str
        The names of the fit's means, or of its working-model coefficients.
    shifts : ndarray
        ``(k,)`` the possible shift of each on the outcome's scale. Zero where the policy uses no
        unseen history, and infinite where it uses one and the outcome's standard deviation is
        estimated as zero.
    """

    names: tuple[str, ...]
    shifts: FloatArray

    def same_as(self, other: UnseenShifts) -> bool:
        """Whether ``other`` holds the shifts of the same fit.

        Parameters
        ----------
        other : UnseenShifts
            The shifts another estimate carries.

        Returns
        -------
        bool
            ``True`` when the names and the shifts agree.
        """
        return other is self or (
            other.names == self.names and bool(np.array_equal(other.shifts, self.shifts))
        )


@dataclass(frozen=True, eq=False)
class UnseenShift:
    r"""The possible shift of one estimate, through its gradient over the means of its fit.

    Parameters
    ----------
    record : UnseenShifts
        The fit's shared shifts.
    gradient : ndarray
        ``(k,)`` :math:`\lambda`, the estimate's gradient on its inference scale with respect to
        the names of :attr:`record`.

    Attributes
    ----------
    shift : float
    """

    record: UnseenShifts
    gradient: FloatArray

    @property
    def shift(self) -> float:
        r""":math:`\sum_c|\lambda_c|\,b_c`, on the estimate's inference scale."""
        # A zero weight leaves a mean out, an infinite shift included.
        read = self.gradient != 0.0
        return float(np.sum(np.abs(self.gradient[read]) * self.record.shifts[read]))

    def withholds(self, variance: float) -> bool:
        """Whether the shift is too large for an interval at this variance.

        Parameters
        ----------
        variance : float
            The estimate's analytic variance, on its inference scale.

        Returns
        -------
        bool
            ``False`` when the shift is zero. Otherwise ``True`` unless the shift is below
            :data:`UNSEEN_HISTORY_BIAS` of the standard error, so a zero or undefined standard
            error withholds.
        """
        shift = self.shift
        return shift > 0.0 and not shift < UNSEEN_HISTORY_BIAS * float(np.sqrt(variance))


def with_unseen(
    estimate: Any,
    unseen: UnseenShift,
    variance: float,
    support_of: Callable[[InferenceStatus], Any],
) -> Any:
    """``estimate`` carrying ``unseen``, and withheld where that shift is too large.

    Parameters
    ----------
    estimate : ParameterEstimate
        A finished estimate: its variance, its status and its reference are final.
    unseen : UnseenShift
        Its possible shift.
    variance : float
        Its analytic variance, before a jackknife or a replicate refit replaces it.
    support_of : callable
        The support record of the estimate at a status.

    Returns
    -------
    ParameterEstimate
        The estimate with :attr:`~cleverly.inference.ParameterEstimate.unseen` set. A withheld one
        takes the status ``"unseen_history_plugin"``, unless a status that comes first already
        withholds it, and keeps the status it had as
        :attr:`~cleverly.inference.ParameterEstimate.design_status`.
    """
    carried = replace(estimate, unseen=unseen)
    if not unseen.withholds(variance):
        return carried
    status = precedent_status((estimate.inference, UNSEEN_HISTORY_STATUS))
    if status == estimate.inference:
        return carried
    return replace(
        carried,
        inference=status,
        design_status=estimate.inference,
        reference_df=None,
        deciding_df=None,
        support=support_of(status),
    )
