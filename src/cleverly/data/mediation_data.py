"""The data container of a mediation study: a point treatment, its mediators and a confounder.

:class:`MediationData` is a :class:`~cleverly.data.CausalData` with two more roles: the
mediators ``M`` (one or more columns, of any type, encoded as the covariates are) and an
optional binary mediator-outcome confounder ``Z`` that the treatment affects.  The base
container holds the outcome, the discrete treatment and the baseline covariates ``W``, so
every reader of a point treatment reads a mediation container unchanged.

A confounder with more than two values refuses here, before any learner: the targeting step of
Díaz, Hejazi, Rudolph and van der Laan (2021) tilts ``P(Z = 1 | A, W)`` along one logistic
submodel and is derived for a binary ``Z`` only (roadmap F43).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, fields, replace
from typing import Any

import narwhals as nw
import numpy as np

from .._typing import FloatArray
from ..exceptions import DataError, RefusalReason
from ..utils.frames import as_frame, column_array, has_nulls
from .causal_data import CategoricalEncoding, CausalData, _encode_covariates
from .validate import MAX_TREATMENT_LEVELS, encode_binary

__all__ = ["MediationData"]


def _refuse_undiscrete_treatment(frame: nw.DataFrame[Any], treatment: Any) -> None:
    """Refuse a treatment with more levels than a discrete one may have, a dose above all.

    :meth:`~cleverly.data.CausalData.from_frame` would refuse it too, with advice to pass
    ``treatment_kind='continuous'``, which no mediation design takes. A column that is absent
    or has a missing value is left to that method's own refusals.
    """
    if not isinstance(treatment, str) or treatment not in frame.columns:
        return
    if has_nulls(frame, treatment):
        return
    values = frame[treatment].to_numpy()
    if values.dtype.kind == "f" and not np.isfinite(values).all():
        return
    try:
        distinct = int(np.unique(values).size)
    except TypeError:  # labels that do not sort
        return
    if distinct <= MAX_TREATMENT_LEVELS:
        return
    alternative = (
        f"Declare a treatment with at most {MAX_TREATMENT_LEVELS} levels, defined before the "
        "analysis; cleverly does not group the values itself."
    )
    # The kinds the continuous point design reads: a Decimal column is numeric to narwhals only.
    if values.dtype.kind in "fiu":
        alternative += (
            f" If {treatment!r} is a dose, PointTreatment(treatment_kind='continuous') "
            "estimates effects of the dose, which do not split into direct and indirect effects."
        )
    raise DataError(
        f"a mediation design needs a discrete treatment, and {treatment!r} has {distinct} "
        f"distinct levels, above the limit of {MAX_TREATMENT_LEVELS}.",
        reason=RefusalReason.INVALID_DECLARATION,
        alternative=alternative,
    )


def _empty() -> FloatArray:
    return np.zeros((0, 0))


@dataclass(frozen=True, repr=False)
class MediationData(CausalData):
    """A point-treatment container with mediators and an optional binary confounder.

    Parameters
    ----------
    mediators : ndarray
        ``(n, p)`` encoded mediator design: numeric columns as they are, a categorical
        column as drop-first indicators, as :class:`~cleverly.data.CausalData` encodes the
        covariates.
    mediator_names : tuple of str
        The names of the encoded mediator columns.
    mediator_columns : tuple of str
        The declared mediator columns.
    mediator_encodings : tuple of CategoricalEncoding
        The encoding of each categorical mediator column.
    confounder : ndarray or None
        ``(n,)`` the binary confounder coded 0 and 1, or ``None`` without one.
    confounder_name : str or None
        The confounder's column.
    confounder_levels : tuple
        The confounder's two levels in code order.
    """

    mediators: FloatArray = field(default_factory=_empty)
    mediator_names: tuple[str, ...] = ()
    mediator_columns: tuple[str, ...] = ()
    mediator_encodings: tuple[CategoricalEncoding, ...] = ()
    confounder: FloatArray | None = None
    confounder_name: str | None = None
    confounder_levels: tuple[Any, ...] = ()

    @classmethod
    def from_design(
        cls,
        data: Any,
        *,
        outcome: str,
        treatment: str,
        covariates: Sequence[str],
        mediators: Sequence[str],
        confounder: str | None,
        family: str = "auto",
    ) -> MediationData:
        """Validate a dataframe and encode the mediation roles.

        Parameters
        ----------
        data : dataframe
            A pandas or polars dataframe.
        outcome : str
            The outcome column.
        treatment : str
            The discrete treatment column.
        covariates : sequence of str
            The baseline adjustment columns ``W``.
        mediators : sequence of str
            The mediator columns ``M``.
        confounder : str or None
            The binary mediator-outcome confounder ``Z``, or ``None``.
        family : {"auto", "gaussian", "binomial"}
            The outcome family.

        Returns
        -------
        MediationData
            The container.

        Raises
        ------
        DataError
            When the treatment has more than 20 levels, a mediator or the confounder has a
            missing value, the confounder is not binary (roadmap F43), or a role column is
            also another role.
        """
        frame = as_frame(data)
        mediators = tuple(mediators)
        if confounder is not None:
            column_array(frame, confounder, dtype=object)  # refuses a missing column
            distinct = int(frame[confounder].drop_nulls().n_unique())
            if distinct > 2:
                raise DataError(
                    f"confounder {confounder!r} takes {distinct} values. The targeting step "
                    "of Díaz et al. (2021) tilts P(Z = 1 | A, W) along one logistic submodel, "
                    "derived for a binary mediator-outcome confounder only.",
                    reason=RefusalReason.IMPLEMENTATION_GAP,
                    alternative="Declare a binary confounder.",
                    roadmap="F43",
                )
        _refuse_undiscrete_treatment(frame, treatment)
        base = CausalData.from_frame(
            data,
            outcome=outcome,
            treatment=treatment,
            covariates=list(covariates),
            family=family,
        )
        encoded, names, encodings = _encode_covariates(frame, mediators)
        if not np.all(np.isfinite(encoded)):
            raise DataError(
                f"the mediators {list(mediators)} hold a missing or non-finite value; a "
                "mediation fit reads every mediator on every row"
            )
        z: FloatArray | None = None
        levels: tuple[Any, ...] = ()
        if confounder is not None:
            raw = frame[confounder].to_numpy()
            z, levels = encode_binary(np.asarray(raw), confounder)
            if not np.all(np.isfinite(z)):
                raise DataError(f"confounder {confounder!r} holds a missing value")
        kept = {item.name: getattr(base, item.name) for item in fields(CausalData)}
        return cls(
            **kept,
            mediators=np.asarray(encoded, dtype=float),
            mediator_names=tuple(names),
            mediator_columns=mediators,
            mediator_encodings=encodings,
            confounder=None if z is None else np.asarray(z, dtype=float),
            confounder_name=confounder,
            confounder_levels=tuple(levels),
        )

    @property
    def has_confounder(self) -> bool:
        """Whether a confounder ``Z`` is declared."""
        return self.confounder is not None

    def subset(self, index: Any) -> MediationData:
        """A copy holding only the selected rows, mediators and confounder included.

        Parameters
        ----------
        index : array-like
            Row positions or a boolean mask.

        Returns
        -------
        MediationData
            The selected rows.
        """
        idx = np.asarray(index)
        if idx.dtype == bool:
            idx = np.flatnonzero(idx)
        base = CausalData.subset(self, idx)
        kept = {item.name: getattr(base, item.name) for item in fields(CausalData)}
        return replace(
            self,
            **kept,
            mediators=self.mediators[idx],
            confounder=None if self.confounder is None else self.confounder[idx],
        )
