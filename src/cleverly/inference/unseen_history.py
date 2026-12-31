r"""How far an error in treatment histories that no unit has can move an estimate.

A stochastic policy can send units to a treatment that no unit following it received after a given
treatment history. The outcome regression extrapolates there. No outcome residual enters the
influence curve for such a history, so the standard error does not measure the error of the
regression there, which moves the estimate.

A longitudinal fit gives each of its means :math:`c` the shift :math:`b_c = U_c\sigma_c`: the
share :math:`U_c` of the policy's population that is in such histories, times one standard
deviation of the outcome (:mod:`cleverly.longitudinal.unseen_history`). To first order, an
estimate with gradient :math:`\lambda` over the means can move by

.. math::

    \sum_c |\lambda_c|\, b_c .

Its interval is withheld, under ``"unseen_history_plugin"``, when that sum is at least
:data:`UNSEEN_HISTORY_BIAS` of its own analytic standard error, in which a node with no event
counts by its binomial part alone (:mod:`cleverly.inference.node_variance`). The absolute values
are added because nothing says that the errors of two means cancel. The horizon's own visit is
the exception: there the outcome regressions of all policies predict one quantity, so an error in
a history that several of them use is shared (:class:`LastVisitErrors`).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any, Final

import numpy as np

from .._inference_status import UNSEEN_HISTORY_STATUS, InferenceStatus, precedent_status
from .._typing import FloatArray, IntArray

__all__ = [
    "UNSEEN_HISTORY_BIAS",
    "LastVisitErrors",
    "UnseenShift",
    "UnseenShifts",
    "with_status_of",
    "with_unseen",
]

#: The share of a standard error at which a possible shift withholds the interval. A chosen
#: tolerance: for a normal estimate with a right standard error, a fixed bias of half a standard
#: error leaves a 95% interval with 92% coverage, and a bias of one with 83%.
UNSEEN_HISTORY_BIAS: Final[float] = 0.5

#: The part of a sum of shifts below which what is left of it is rounding.
_ROUNDING: Final[float] = 1e-12


@dataclass(frozen=True, eq=False)
class LastVisitErrors:
    """What an error of the outcome regression at the horizon's own visit does to one mean.

    Parameters
    ----------
    index : ndarray
        ``(q,)`` the sorted position ``row * n_levels + level`` of each unit and unseen level that
        the mean uses at that visit.
    mass : ndarray
        ``(q,)`` how far the mean moves per unit of error there.
    prediction : ndarray
        ``(q,)`` what the mean's own regression predicts there.
    sd : float
        One standard deviation of the outcome.
    """

    index: IntArray
    mass: FloatArray
    prediction: FloatArray
    sd: float


def _shared_saving(gradient: FloatArray, errors: Sequence[LastVisitErrors]) -> float:
    r"""How much less than the sum of absolute values the means of one horizon can move together.

    At a unit and a level that several means use, their regressions predict the same quantity.
    With masses :math:`m_c` (the gradient times the mass), errors :math:`e_c`, predictions
    :math:`p_c` and the mean ``o`` of the largest :math:`|m_c|`,

    .. math::

        \Bigl|\sum_c m_c e_c\Bigr| \le \sigma_o\Bigl|\sum_c m_c\Bigr|
        + \sum_c |m_c|\,|p_c - p_o| ,

    because :math:`e_c - e_o = p_c - p_o`, which the fit knows.
    """
    shared = np.unique(np.concatenate([item.index for item in errors]))
    mass, prediction = np.zeros((2, len(errors), shared.size))
    for row, (slope, item) in enumerate(zip(gradient, errors, strict=True)):
        at = np.searchsorted(shared, item.index)
        mass[row, at] = slope * item.mass
        prediction[row, at] = item.prediction
    sd = np.array([item.sd for item in errors])
    first = np.argmax(np.abs(mass), axis=0)
    own = np.take_along_axis(prediction, first[None], axis=0)
    apart = sd @ np.abs(mass)
    together = sd[first] * np.abs(mass.sum(axis=0))
    together += np.sum(np.abs(mass) * np.abs(prediction - own), axis=0)
    return float(np.sum(np.maximum(apart - together, 0.0)))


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
        estimated as zero, or where how much it uses is not known.
    last : tuple of LastVisitErrors or None
        What the horizon's own visit adds to each shift, for the means where it is known.
    horizons : tuple
        The cause and the horizon of each mean.  Two means with the same entry have the same
        outcome at their last visit.
    """

    names: tuple[str, ...]
    shifts: FloatArray
    last: tuple[LastVisitErrors | None, ...] = ()
    horizons: tuple[object, ...] = ()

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
        r""":math:`\sum_c|\lambda_c|\,b_c`, on the estimate's inference scale.

        Less what the means of one cause and horizon share at that horizon's own visit.
        """
        # A zero weight leaves a mean out, an infinite shift included.
        read = self.gradient != 0.0
        apart = float(np.sum(np.abs(self.gradient[read]) * self.record.shifts[read]))
        if not np.isfinite(apart):
            return apart
        saving = 0.0
        together: dict[object, list[int]] = {}
        for position, item in enumerate(self.record.last):
            if item is not None and read[position]:
                together.setdefault(self.record.horizons[position], []).append(position)
        for positions in together.values():
            if len(positions) > 1:
                errors = [e for p in positions if (e := self.record.last[p]) is not None]
                saving += _shared_saving(self.gradient[positions], errors)
        # Two policies that agree cancel up to rounding, which must not read as a shift.
        return 0.0 if apart - saving <= _ROUNDING * apart else apart - saving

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


def with_status_of(part: Any, judged: Any) -> Any:
    """A mean that a contrast records, with the status the rule gave to that mean.

    Parameters
    ----------
    part : ParameterEstimate
        The mean as the contrast recorded it, before the rule.
    judged : ParameterEstimate
        The same mean in the report.

    Returns
    -------
    ParameterEstimate
        ``part`` with the shift, and withheld where ``judged`` is.
    """
    if judged.inference != UNSEEN_HISTORY_STATUS:
        return replace(part, unseen=judged.unseen)
    return replace(
        part,
        unseen=judged.unseen,
        inference=judged.inference,
        design_status=judged.design_status,
        reference_df=None,
        deciding_df=None,
        support=judged.support._ordinary,
    )
