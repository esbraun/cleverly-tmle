"""The contracts of the Riesz engine: a stage, a nested functional and a stack of them.

A :class:`NestedFunctional` is a chain of :class:`FunctionalStage` objects stored innermost
first: stored stage ``j`` is paper stage ``t = J - j`` of Balkus, Testa and Hejazi (2026,
Theorem 2). Each stage regresses its residual source on its regressors over the moment rows
``A_j``, sums its score over the residual rows ``R_j``, and passes its plug-in, a finite linear
combination of evaluations of its regression with known weights, outward as the next stage's
residual source. A :class:`FunctionalStack` holds the members one fit targets jointly.

Every declaration is checked at construction, and :meth:`NestedFunctional.validate` checks the
row sets, the states and the weights against a frame before any learner runs.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Final, Literal

import numpy as np

from ..exceptions import CapabilityError, DataError
from ._refusals import R_X6

__all__ = [
    "STORAGE",
    "Evaluation",
    "FunctionalStack",
    "FunctionalStage",
    "NestedFunctional",
    "StageRows",
]

#: The stage order every Riesz artifact is stored in.
STORAGE: Final[str] = "innermost_first"


@dataclass(frozen=True)
class Evaluation:
    """One term ``c(O) f(x(O))`` of a stage map: a known weight times the regression at a state.

    Parameters
    ----------
    state : callable
        Takes the observed frame and returns the frame of regressor values ``x(O)`` at which the
        stage regression is evaluated, one row per observed row.
    weight : float or callable, default 1.0
        The known weight ``c(O)``: a number, or a callable that takes the observed frame and
        returns one finite weight per row.

    Raises
    ------
    CapabilityError
        When ``state`` or ``weight`` is not of these kinds.
    """

    state: Callable[[Any], Any]
    weight: float | Callable[[Any], Any] = 1.0

    def __post_init__(self) -> None:
        if not callable(self.state):
            raise CapabilityError.from_refusal(R_X6)
        if callable(self.weight):
            return
        if isinstance(self.weight, bool) or not isinstance(self.weight, (int, float)):
            raise CapabilityError.from_refusal(R_X6)
        if not np.isfinite(self.weight):
            raise DataError(f"an evaluation's weight must be finite; got {self.weight!r}")
        object.__setattr__(self, "weight", float(self.weight))


@dataclass(frozen=True)
class StageRows:
    """The two row sets of one stage on one frame.

    Parameters
    ----------
    moment : ndarray of bool
        ``A_j``: the rows of the stage's at-risk law, over which the stage functional averages.
    residual : ndarray of bool
        ``R_j``: the rows whose residual is defined and over which the score is summed. A
        subset of ``moment``.
    """

    moment: np.ndarray
    residual: np.ndarray


@dataclass(frozen=True)
class FunctionalStage:
    """One stage of a nested linear functional.

    Parameters
    ----------
    name : str
        The stage's name, unique within its functional.
    regressors : tuple of str
        The columns of ``X_j``: the stage history and the current treatment or observation.
    plugin_map : tuple of Evaluation
        The stage map as a finite linear combination ``sum_s c_s(O) f(x_s(O))`` of evaluations
        of the stage regression ``f`` with known weights. Any other map is refused: a
        nonlinear functional of the regression has no Riesz representer.
    moment_rows : callable
        Takes the observed frame and returns the boolean mask ``A_j``.
    residual_rows : callable
        Takes the observed frame and returns the boolean mask ``R_j``, inside ``A_j``.
    residual_source : {"outcome", "previous_stage"}
        ``"outcome"`` for stored stage 0, whose residual reads the outcome column, and
        ``"previous_stage"`` for every later stage, whose residual reads the targeted plug-in
        of the stage stored before it.
    outcome : str or None, default None
        The outcome column of stored stage 0, and ``None`` for every later stage.
    learner : estimator or None, default None
        The stage regression's learner. ``None`` takes the method's learner.
    identification : mapping of str to str, default {}
        What identifies the stage map, recorded with the fit.

    Raises
    ------
    CapabilityError
        When ``plugin_map`` is not a non-empty tuple of :class:`Evaluation`.
    DataError
        When a name, a column list or a residual source is malformed.
    """

    name: str
    regressors: tuple[str, ...]
    plugin_map: tuple[Evaluation, ...]
    moment_rows: Callable[[Any], Any]
    residual_rows: Callable[[Any], Any]
    residual_source: Literal["outcome", "previous_stage"]
    outcome: str | None = None
    learner: Any = None
    identification: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise DataError("a functional stage needs a non-empty name")
        if isinstance(self.regressors, str) or not all(
            isinstance(column, str) for column in tuple(self.regressors)
        ):
            raise DataError(f"stage {self.name!r}: regressors is a tuple of column names")
        regressors = tuple(self.regressors)
        if not regressors or len(set(regressors)) != len(regressors):
            raise DataError(f"stage {self.name!r}: regressors names distinct columns")
        object.__setattr__(self, "regressors", regressors)
        terms = self.plugin_map
        if isinstance(terms, Evaluation):
            terms = (terms,)
        if (
            callable(terms)
            or not isinstance(terms, (tuple, list))
            or not terms
            or not all(isinstance(term, Evaluation) for term in terms)
        ):
            raise CapabilityError.from_refusal(R_X6)
        object.__setattr__(self, "plugin_map", tuple(terms))
        for name in ("moment_rows", "residual_rows"):
            if not callable(getattr(self, name)):
                raise DataError(f"stage {self.name!r}: {name} takes the frame and returns a mask")
        if self.residual_source not in ("outcome", "previous_stage"):
            raise DataError(
                f"stage {self.name!r}: residual_source is 'outcome' or 'previous_stage'; got "
                f"{self.residual_source!r}"
            )
        if (self.residual_source == "outcome") != (self.outcome is not None):
            raise DataError(
                f"stage {self.name!r}: a stage whose residual reads the outcome names its outcome "
                "column, and a stage that reads the previous stage names none"
            )
        object.__setattr__(self, "identification", MappingProxyType(dict(self.identification)))

    def rows(self, frame: Any) -> StageRows:
        """Evaluate and check the two row sets on ``frame``.

        Parameters
        ----------
        frame : dataframe
            The observed data, one row per unit.

        Returns
        -------
        StageRows
            ``A_j`` and ``R_j``, read-only.

        Raises
        ------
        DataError
            When a mask is not boolean of one entry per row, ``A_j`` is empty, or ``R_j`` holds
            a row outside ``A_j``.
        """
        n = len(frame)
        masks = []
        for label, builder in (
            ("moment_rows", self.moment_rows),
            ("residual_rows", self.residual_rows),
        ):
            mask = np.asarray(builder(frame))
            if mask.dtype != bool or mask.shape != (n,):
                raise DataError(
                    f"stage {self.name!r}: {label} returns a boolean mask of {n} rows; got "
                    f"dtype {mask.dtype} and shape {mask.shape}"
                )
            mask = mask.copy()
            mask.setflags(write=False)
            masks.append(mask)
        moment, residual = masks
        if not moment.any():
            raise DataError(f"stage {self.name!r}: the moment rows A_j hold no row")
        if np.any(residual & ~moment):
            raise DataError(
                f"stage {self.name!r}: the residual rows R_j hold "
                f"{int(np.count_nonzero(residual & ~moment))} row(s) outside the moment rows A_j"
            )
        return StageRows(moment, residual)

    def check_states(self, frame: Any) -> None:
        """Evaluate every term of the stage map on ``frame`` and check its state and weight.

        Parameters
        ----------
        frame : dataframe
            The observed data, one row per unit.

        Raises
        ------
        DataError
            When a state misses a regressor column or changes the row count, or a weight is
            not one finite number per row.
        """
        n = len(frame)
        for index, term in enumerate(self.plugin_map):
            state = term.state(frame)
            missing = [
                column for column in self.regressors if column not in getattr(state, "columns", ())
            ]
            if missing:
                raise DataError(
                    f"stage {self.name!r}: term {index} returns a state without the regressor "
                    f"column(s) {missing}"
                )
            if len(state) != n:
                raise DataError(
                    f"stage {self.name!r}: term {index} returns a state of {len(state)} rows "
                    f"for {n} observed rows"
                )
            if callable(term.weight):
                weight = np.asarray(term.weight(frame), dtype=float)
                if weight.shape != (n,) or not np.all(np.isfinite(weight)):
                    raise DataError(
                        f"stage {self.name!r}: term {index}'s weight returns one finite number "
                        f"per row; got shape {weight.shape}"
                    )


@dataclass(frozen=True)
class NestedFunctional:
    """A scalar linear functional of a chain of regressions, stored innermost first.

    A custom functional carries a statistical label only: it has no causal reading and no
    evidence id, and a fit of it is experimental.

    Parameters
    ----------
    name : str
        The parameter's name.
    stages : tuple of FunctionalStage
        The stages, innermost first: stored stage 0 regresses the outcome, and stored stage
        ``j`` regresses the plug-in of stage ``j - 1``.
    parameter_key : str or None, default None
        The parameter key the estimate reports under. ``None`` takes ``name``.
    evidence_id : str or None, default None
        The registry id of the evidence behind a built-in functional, and ``None`` for a
        custom one.

    Attributes
    ----------
    storage : str
    paper_index : tuple of int

    Raises
    ------
    DataError
        When there is no stage, a stage name repeats, or a residual source is out of order.

    Examples
    --------
    >>> import numpy as np
    >>> from cleverly.riesz import Evaluation, FunctionalStage, NestedFunctional
    >>> stage = FunctionalStage(
    ...     name="outcome",
    ...     regressors=("A", "W"),
    ...     plugin_map=(Evaluation(lambda frame: frame.assign(A=1.0)),),
    ...     moment_rows=lambda frame: np.ones(len(frame), dtype=bool),
    ...     residual_rows=lambda frame: np.ones(len(frame), dtype=bool),
    ...     residual_source="outcome",
    ...     outcome="Y",
    ... )
    >>> functional = NestedFunctional("mean under A=1", (stage,))
    >>> functional.storage, functional.paper_index
    ('innermost_first', (1,))
    """

    name: str
    stages: tuple[FunctionalStage, ...]
    parameter_key: str | None = None
    evidence_id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise DataError("a nested functional needs a non-empty name")
        stages = tuple(self.stages)
        if not stages or not all(isinstance(stage, FunctionalStage) for stage in stages):
            raise DataError(
                f"functional {self.name!r}: stages is a non-empty tuple of FunctionalStage"
            )
        names = [stage.name for stage in stages]
        if len(set(names)) != len(names):
            raise DataError(f"functional {self.name!r}: stage names repeat: {names}")
        if stages[0].residual_source != "outcome":
            raise DataError(
                f"functional {self.name!r}: stored stage 0, the innermost, regresses the outcome"
            )
        later = [stage.name for stage in stages[1:] if stage.residual_source != "previous_stage"]
        if later:
            raise DataError(
                f"functional {self.name!r}: every stage after the innermost regresses the "
                f"previous stage's plug-in; {later} read the outcome"
            )
        for inner, outer in itertools.pairwise(stages):
            extra = [column for column in outer.regressors if column not in inner.regressors]
            if extra:
                raise DataError(
                    f"functional {self.name!r}: the regressors of stage {outer.name!r} are a "
                    f"history of the stage stored before it, {inner.name!r}, whose regressors "
                    f"lack {extra}; the representer products need nested histories"
                )
        object.__setattr__(self, "stages", stages)
        if self.parameter_key is None:
            object.__setattr__(self, "parameter_key", self.name)

    @property
    def storage(self) -> str:
        """The stage order: ``"innermost_first"``."""
        return STORAGE

    @property
    def paper_index(self) -> tuple[int, ...]:
        """The paper's stage index ``t = J - j`` of each stored stage ``j``."""
        count = len(self.stages)
        return tuple(count - stored for stored in range(count))

    def validate(self, frame: Any) -> tuple[StageRows, ...]:
        """Check every stage's row sets, states and weights on ``frame``.

        Parameters
        ----------
        frame : dataframe
            The observed data, one row per unit.

        Returns
        -------
        tuple of StageRows
            The row sets of each stored stage.

        Raises
        ------
        DataError
            When a stage's declaration does not hold on ``frame``; the outcome column of
            stored stage 0 is absent; the outermost stage's moment rows are not every row;
            a stage's residual rows leave the moment rows of the stage stored before it,
            whose plug-in is its residual source; or a term's state changes the regressors
            of an outer stage, which the representer products read at the observed state.
        """
        outcome = self.stages[0].outcome
        if outcome not in getattr(frame, "columns", ()):
            raise DataError(
                f"functional {self.name!r}: the frame has no outcome column {outcome!r}"
            )
        rows = []
        for stage in self.stages:
            rows.append(stage.rows(frame))
            stage.check_states(frame)
        if not rows[-1].moment.all():
            raise DataError(
                f"functional {self.name!r}: the outermost stage {self.stages[-1].name!r} "
                "averages over every row, so its moment rows are every row"
            )
        for index in range(1, len(self.stages)):
            outside = rows[index].residual & ~rows[index - 1].moment
            if outside.any():
                raise DataError(
                    f"functional {self.name!r}: stage {self.stages[index].name!r} reads the "
                    f"plug-in of stage {self.stages[index - 1].name!r} on "
                    f"{int(np.count_nonzero(outside))} residual row(s) outside that stage's "
                    "moment rows"
                )
        for index, stage in enumerate(self.stages):
            outer = sorted({c for later in self.stages[index + 1 :] for c in later.regressors})
            if not outer:
                continue
            moment = rows[index].moment
            observed = np.asarray(frame[outer], dtype=float)[moment]
            for term, evaluation in enumerate(stage.plugin_map):
                state = np.asarray(evaluation.state(frame)[outer], dtype=float)[moment]
                if not np.array_equal(state, observed, equal_nan=True):
                    raise DataError(
                        f"functional {self.name!r}: term {term} of stage {stage.name!r} "
                        f"changes the outer-stage regressor(s) {outer}; a stage's state sets "
                        "its own variables and keeps the history the outer stages read"
                    )
        return tuple(rows)


@dataclass(frozen=True)
class FunctionalStack:
    """The members one fit targets jointly, on one frame and one fold plan.

    The point engine fluctuates stored stage ``j`` of every member jointly, one pooled
    coefficient per member, because its members read one fitted regression. The generic
    recursion of :mod:`cleverly.riesz.nested` gives each member its own regressions, so
    each member's stage is fluctuated alone.

    Parameters
    ----------
    members : tuple of NestedFunctional
        The members, each with its own parameter key and the same number of stages.

    Raises
    ------
    DataError
        When there is no member, a parameter key repeats, or the stage counts differ.
    """

    members: tuple[NestedFunctional, ...]

    def __post_init__(self) -> None:
        members = tuple(self.members)
        if not members or not all(isinstance(member, NestedFunctional) for member in members):
            raise DataError("a functional stack is a non-empty tuple of NestedFunctional")
        keys = [member.parameter_key for member in members]
        if len(set(keys)) != len(keys):
            raise DataError(f"a functional stack's parameter keys repeat: {keys}")
        counts = {len(member.stages) for member in members}
        if len(counts) != 1:
            raise DataError(
                "the members of a functional stack have the same number of stages; got "
                f"{sorted(counts)}"
            )
        object.__setattr__(self, "members", members)

    @property
    def n_groups(self) -> int:
        """The number of stage groups: the stage count every member shares."""
        return len(self.members[0].stages)

    def group(self, stored: int) -> tuple[FunctionalStage, ...]:
        """The stages of stored index ``stored`` across members, in member order.

        Parameters
        ----------
        stored : int
            The stored stage index, from 0 (innermost).

        Returns
        -------
        tuple of FunctionalStage
            One stage per member.
        """
        return tuple(member.stages[stored] for member in self.members)
