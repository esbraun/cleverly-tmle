"""The container of a continuous-time survival design, and its link to the study API."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from decimal import Decimal
from numbers import Real
from typing import Any, Final

import narwhals as nw
import numpy as np

from .._refusal import Refusal, RefusalReason
from .._typing import FloatArray
from ..exceptions import CapabilityError, DataError, MethodConfigurationError
from ..utils.frames import freeze_arrays

__all__ = ["ContinuousSurvivalData", "continuous_kwargs", "static_arms"]

ROADMAP: Final = "X6"
_ALTERNATIVE: Final = (
    "Declare grid= on TimeToEvent for the binned survival estimators, or estimate with "
    "TMLEMethod on the continuous design."
)
#: Why every method other than the one-step TMLE refuses a continuous follow-up time.
CONTINUOUS_METHOD_REFUSAL: Final = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "on TimeToEvent(grid='continuous') only the one-step TMLE has a continuous-time form.",
    alternative=_ALTERNATIVE,
    roadmap=ROADMAP,
)


@dataclass(frozen=True)
class ContinuousSurvivalData:
    """One row per unit with a follow-up time that is not binned.

    Parameters
    ----------
    time : ndarray
        ``(n,)`` positive finite follow-up times.
    event : ndarray
        ``(n,)`` event codes, ``0`` for censored.
    treatment : ndarray
        ``(n,)`` the baseline treatment.
    baseline : ndarray
        ``(n, p)`` baseline covariates.
    names : tuple of str
        ``(time, event, treatment, *baseline)`` column names.
    causes : dict of int to str or None
        The label of each nonzero event code, as declared.
    backend : str or None
        The dataframe library the frame arrived in, so results come back in it.
    """

    time: np.ndarray
    event: np.ndarray
    treatment: np.ndarray
    baseline: np.ndarray
    names: tuple[str, ...]
    causes: dict[int, str] | None
    backend: str | None = None

    def __post_init__(self) -> None:
        freeze_arrays(self)

    @property
    def n(self) -> int:
        """The number of units."""
        return int(self.time.size)

    @property
    def baseline_names(self) -> tuple[str, ...]:
        """The baseline covariate names."""
        return self.names[3:]

    @classmethod
    def from_frame(
        cls,
        data: Any,
        *,
        time: str,
        event: str,
        treatment: str,
        baseline: Sequence[str],
        causes: Mapping[int, str] | None = None,
    ) -> ContinuousSurvivalData:
        """Validate a frame and hold its columns.

        Parameters
        ----------
        data : DataFrame
            A pandas or polars frame with one row per unit.
        time : str
            The follow-up time column.
        event : str
            The event-code column.
        treatment : str
            The baseline treatment column.
        baseline : sequence of str
            The baseline covariates, at least one.
        causes : mapping of int to str, or None
            The label of each nonzero event code.

        Returns
        -------
        ContinuousSurvivalData
            The container.
        """
        from ..utils.frames import as_frame, backend_of, is_dataframe

        if not is_dataframe(data):
            raise DataError("TimeToEvent(grid='continuous') expects a pandas or polars DataFrame")
        frame = as_frame(data)
        names = (str(time), str(event), str(treatment), *(str(b) for b in baseline))
        missing = [name for name in names if name not in frame.columns]
        if missing:
            raise DataError(f"columns {missing} are not in the data")
        if len(names) < 4:
            raise DataError("TimeToEvent names at least one baseline covariate")
        L = baseline_matrix(frame, names[3:])
        T, D = time_and_event(frame, names[0], names[1])
        codes = sorted({int(c) for c in D if c != 0})
        if not codes:
            raise DataError("the event column holds no event")
        if causes is not None and set(codes) - set(causes):
            raise DataError(
                f"event codes {sorted(set(codes) - set(causes))} are not named by causes"
            )
        A = np.array(frame[names[2]].to_numpy())
        return cls(
            T,
            D.astype(int),
            A,
            L,
            names,
            None if causes is None else {int(k): str(v) for k, v in causes.items()},
            backend_of(frame),
        )


def time_and_event(frame: Any, time: str, event: str) -> tuple[FloatArray, FloatArray]:
    """The follow-up times and event codes of a continuous-time fit, as floats.

    Parameters
    ----------
    frame : narwhals.DataFrame
        The frame, which holds both columns.
    time : str
        The follow-up time column.
    event : str
        The event-code column.

    Returns
    -------
    tuple of ndarray
        ``(n,)`` positive finite times and ``(n,)`` non-negative whole codes.

    Raises
    ------
    DataError
        Naming the column, for one that does not hold numbers, or that holds a missing or
        out-of-range value.
    """
    from ..utils.frames import numeric_column

    T = numeric_column(frame, time, "time")
    D = numeric_column(frame, event, "event")
    if not np.all(np.isfinite(T)) or np.any(T <= 0):
        raise DataError(
            "every follow-up time is a positive finite number, and the time column "
            f"{time!r} holds a value that is not"
        )
    if not np.all(np.isfinite(D)):
        raise DataError(
            f"the event column {event!r} holds missing or non-finite values, and every event "
            "code is a non-negative integer, 0 for censored"
        )
    refuse_event_codes(D, event)
    return T, D


def refuse_event_codes(codes: FloatArray, event: str) -> None:
    """Refuse finite event codes that are negative or not whole, naming the column.

    Parameters
    ----------
    codes : ndarray
        The finite codes.
    event : str
        The event-code column.

    Raises
    ------
    DataError
        For the first check that fails.
    """
    if np.any(codes < 0) or np.any(codes % 1):
        raise DataError(
            "every event code is a non-negative integer, 0 for censored, and the event column "
            f"{event!r} holds a value that is not"
        )


def baseline_matrix(frame: Any, names: Sequence[str]) -> FloatArray:
    """The baseline covariates of a continuous-time fit, one numeric column each.

    Parameters
    ----------
    frame : narwhals.DataFrame
        The frame, which holds every column of ``names``.
    names : sequence of str
        The baseline columns.

    Returns
    -------
    ndarray
        ``(n, len(names))`` finite floats.

    Raises
    ------
    DataError
        Naming the column, for a text, category or date column, and for one that holds a
        missing or non-finite value. An object column of numbers or booleans is read as
        numbers.
    """
    from ..utils.frames import column_array, refuse_non_numeric

    columns = []
    for name in names:
        values = _untyped_numbers(frame[name])
        if values is None:
            refuse_non_numeric(frame, [name], "a continuous-time survival fit")
            values = column_array(frame, name)
        columns.append(values)
    matrix = np.column_stack(columns)
    finite = np.isfinite(matrix).all(axis=0)
    bad = [name for name, good in zip(names, finite, strict=True) if not good]
    if bad:
        raise DataError(
            f"baseline covariates are finite numbers, and {bad} hold missing or non-finite values"
        )
    return matrix


def _untyped_numbers(column: nw.Series[Any]) -> FloatArray | None:
    """A column of numbers whose dtype does not say so, as floats, or ``None`` for any other.

    Only an object column, or one of a dtype narwhals does not know, such as a pandas sparse
    one, can qualify. It does when NumPy reads it as numbers, or when its non-null values are
    all real numbers or booleans that fit a float; a null then reads as ``NaN``. The cast is
    NumPy's, because a polars object column has no cast to float.
    """
    if column.dtype not in (nw.Unknown, nw.Object):
        return None
    native = column.to_numpy()
    if native.dtype.kind in "fiub":
        return native.astype(float)
    if native.dtype.kind != "O":
        return None
    values = np.array(native, dtype=object)
    try:
        values[column.is_null().to_numpy().astype(bool)] = np.nan
        if not all(isinstance(value, Real | Decimal | np.bool_) for value in values):
            return None
        return values.astype(float)
    # An integer past the float range, or a signalling NaN.
    except (ArithmeticError, ValueError):
        return None


def static_arms(regimens: Any, levels: Sequence[Any]) -> dict[str, Any]:
    """Read two static arms from a regimen declaration, or refuse.

    Parameters
    ----------
    regimens : mapping or sequence
        ``{label: level}``, ``{label: Static(level)}`` or a sequence of levels.
    levels : sequence
        The observed treatment levels.

    Returns
    -------
    dict of str to level
        Two labels, each mapped to a distinct observed level.
    """
    from ..interventions.base import Static

    if isinstance(regimens, Mapping):
        items = list(regimens.items())
    elif isinstance(regimens, Sequence) and not isinstance(regimens, (str, bytes)):
        items = [(str(getattr(v, "level", v)), v) for v in regimens]
    else:
        items = []
    arms: dict[str, Any] = {}
    for label, value in items:
        level = value.level if isinstance(value, Static) else value
        if (
            isinstance(level, (Mapping, Sequence, np.ndarray)) and not isinstance(level, str)
        ) or callable(level):
            arms = {}
            break
        arms[str(label)] = level
    observed = set(np.asarray(levels).tolist())
    if len(arms) != 2 or len(set(arms.values())) != 2 or set(arms.values()) != observed:
        raise CapabilityError(
            "TimeToEvent(grid='continuous') estimates two static arms that set the binary "
            "baseline treatment to each of its two observed levels, such as "
            "RegimeContrast({'treated': 1, 'control': 0}, reference='control'). A dynamic "
            "rule, a stochastic policy or more than two levels has no continuous-time study "
            f"yet (roadmap {ROADMAP}).",
            reason=RefusalReason.IMPLEMENTATION_GAP,
            alternative=_ALTERNATIVE,
            roadmap=ROADMAP,
        )
    return arms


#: The method settings the continuous-time engine reads, as ``(group, field)``.
_READ: Final = frozenset(
    {
        ("cross_fitting", "enabled"),
        ("cross_fitting", "n_folds"),
        ("cross_fitting", "learner_folds"),
        ("models", "treatment_learner"),
        ("models", "hazard_library"),
        ("models", "censoring_library"),
        ("targeting", "g_bounds"),
        ("targeting", "norm"),
        ("targeting", "max_iter"),
        ("targeting", "step_size"),
        ("targeting", "tol"),
        ("inference", "alpha"),
        ("inference", "simultaneous"),
        ("inference", "n_multiplier"),
        ("inference", "multiplier_kind"),
        ("inference", "band_scale"),
        ("inference", "n_bootstrap"),
        ("inference", "bootstrap_interval"),
        ("inference", "variance"),
        ("runtime", "random_state"),
        ("runtime", "run_id"),
        ("runtime", "n_jobs"),
        ("runtime", "threads_per_fit"),
        ("runtime", "max_memory_bytes"),
    }
)
_GROUPS: Final = ("models", "cross_fitting", "targeting", "inference", "runtime")


def continuous_kwargs(method: Any) -> dict[str, Any]:
    r"""Translate a :class:`~cleverly.TMLEMethod` for the continuous-time engine.

    Parameters
    ----------
    method : TMLEMethod
        The normalized method.

    Returns
    -------
    dict of str to Any
        :class:`~cleverly.survival.ContinuousSurvivalTMLE` keyword arguments and the band
        settings.

    Notes
    -----
    ``max_iter``, ``step_size`` and ``tol`` at :class:`~cleverly.TMLEMethod`'s defaults, which
    belong to the binned walk, read as the one-step walk's own defaults: 500 steps from a
    first step of 0.1, stopped by item 10's rule :math:`1 / (\sqrt n \log n)`.  A value equal
    to the binned default cannot be told apart from it, so ``tol=1e-10`` given explicitly
    also reads as item 10's rule; pass any other value to set the cutoff.

    ``variance`` and ``norm`` left at ``None`` read as the engine's defaults, ``"switched"`` and
    ``"covariance"``. ``hazard_library`` and ``censoring_library`` left at ``None`` take the
    default library of three Cox models.
    """
    from ..learners._keeping import CONTINUOUS_REFUSAL, refuse_keeping
    from ..methods import SHORTCUTS, TMLEMethod, _differs_from_default

    if type(method) is not TMLEMethod:
        raise CapabilityError(
            f"{type(method).__name__} has no continuous-time form; on "
            "TimeToEvent(grid='continuous') only TMLEMethod (the one-step TMLE of Rytgaard and "
            f"van der Laan 2024) runs (roadmap {ROADMAP}).",
            reason=RefusalReason.IMPLEMENTATION_GAP,
            alternative=_ALTERNATIVE,
            roadmap=ROADMAP,
        )
    if method.runtime.keep_learners:
        refuse_keeping(CONTINUOUS_REFUSAL.format(cls="ContinuousSurvivalTMLE"))
    defaults = TMLEMethod()
    refused = []
    for group in _GROUPS:
        public = {attribute: shortcut for shortcut, attribute in SHORTCUTS.get(group, {}).items()}
        for item in fields(getattr(method, group)):
            if (group, item.name) in _READ:
                continue
            value = getattr(getattr(method, group), item.name)
            default = getattr(getattr(defaults, group), item.name)
            if _differs_from_default(value, default):
                refused.append(public.get(item.name, item.name))
    if refused:
        raise MethodConfigurationError(
            f"TimeToEvent(grid='continuous') cannot apply {sorted(refused)}: the one-step "
            "continuous-time TMLE reads cross_fit, n_folds, learner_folds, treatment_learner, "
            "hazard_library, censoring_library, g_bounds, max_iter, step_size, tol, norm, "
            "alpha, variance, the band settings, n_bootstrap, bootstrap_interval and the "
            f"runtime settings only (roadmap {ROADMAP}).",
            reason=RefusalReason.INVALID_DECLARATION,
        )
    inference = method.inference
    if inference.variance == "policy_weighted":
        raise MethodConfigurationError(
            "variance='policy_weighted' reads a modified treatment policy's density ratio at "
            "each row's policy dose, and the continuous-time TMLE contrasts two static arms. It "
            "takes variance='switched' (the default) or 'influence_curve'.",
            reason=RefusalReason.INVALID_DECLARATION,
        )
    targeting = method.targeting
    g_bounds = targeting.g_bounds
    if g_bounds != "auto":
        if isinstance(g_bounds, Sequence):
            low, high = (float(v) for v in g_bounds)
            if high < 1.0:
                raise MethodConfigurationError(
                    f"g_bounds={tuple(g_bounds)!r} caps the treatment probability at {high:g}; "
                    "the continuous-time TMLE bounds only pi * S_c(u-) from below, so pass a "
                    "lower bound alone or a pair whose upper bound is 1."
                )
            g_bounds = low
        else:
            g_bounds = float(g_bounds)
    optional = {
        name: value
        for name, value in (("variance", inference.variance), ("norm", targeting.norm))
        if value is not None
    }
    return {
        "cross_fit": method.cross_fitting.enabled,
        "n_folds": method.cross_fitting.n_folds,
        "learner_folds": method.cross_fitting.learner_folds,
        "treatment_learner": method.models.treatment_learner,
        "g_bounds": g_bounds,
        # The defaults belong to the binned walk; the one-step walk's own are 500 steps
        # from a first step of 0.1 (`concrete`'s MaxUpdateIter and OneStepEps).
        "max_iter": 500
        if targeting.max_iter == defaults.targeting.max_iter
        else targeting.max_iter,
        "step_size": (
            0.1 if targeting.step_size == defaults.targeting.step_size else targeting.step_size
        ),
        "tol": None if targeting.tol == defaults.targeting.tol else targeting.tol,
        "alpha": inference.alpha,
        # None is the package default: a band whenever a fit reports several parameters,
        # which this one always does.
        "simultaneous": True if inference.simultaneous is None else bool(inference.simultaneous),
        "n_multiplier": int(inference.n_multiplier),
        "multiplier_kind": inference.multiplier_kind,
        "band_scale": inference.band_scale,
        "random_state": method.runtime.random_state,
        "run_id": method.runtime.run_id,
        # The walk's threads, and the bootstrap's worker processes; a study driver's processes
        # multiply them.
        "n_jobs": method.runtime.n_jobs,
        "threads_per_fit": method.runtime.threads_per_fit,
        "n_bootstrap": int(inference.n_bootstrap),
        "bootstrap_interval": inference.bootstrap_interval,
        "max_memory_bytes": method.runtime.max_memory_bytes,
        "hazard_library": method.models.hazard_library,
        "censoring_library": method.models.censoring_library,
        **optional,
    }
