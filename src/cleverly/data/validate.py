"""Input checks applied when a :class:`~cleverly.data.CausalData` is built.

Every check here exists because violating it produces a *silently wrong*
estimate rather than a crash: a non-binary treatment quietly redefines the
estimand, missing outcomes without a missingness indicator bias ``Q``, and
constant covariates make the treatment model's design matrix singular.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .._typing import BoolArray, FloatArray, IntArray
from .._warnings import warn as _warn
from ..exceptions import NO_ALTERNATIVE, DataError, DataWarning, RefusalReason

__all__ = [
    "MAX_TREATMENT_LEVELS",
    "MIN_CONTINUOUS_LEVELS",
    "MIN_OBSERVATIONS",
    "MISSING_OUTCOME_DECLARATION",
    "MISSING_TREATMENT_DECLARATION",
    "RANDOMIZED_INTERCEPT",
    "arm_indicators",
    "atom_block",
    "check_binary",
    "check_covariates",
    "check_delta",
    "check_outcome",
    "check_weights",
    "encode_binary",
    "encode_continuous_treatment",
    "encode_treatment",
    "encode_vector_treatment",
    "infer_family",
    "missing_values",
    "resolve_family",
]

#: The one covariate column ``cleverly`` supplies itself, for
#: ``PointTreatment(randomized=True, adjustment=())`` -- an identification claim of *no*
#: adjustment, which still needs a well-formed design for learners that fit their own
#: intercept.  Producer and consumer live in different packages, so the name is defined
#: once here rather than written out at both ends: it was a bare literal in
#: ``cleverly.study`` and another in :func:`check_covariates`, where it is the only thing
#: standing between the column and ``drop_constant``.  Renaming one of the two would have
#: dropped the column and left an unadjusted randomized fit with no covariates at all.
RANDOMIZED_INTERCEPT = "__cleverly_randomized_intercept__"

#: How a caller declares the response indicator, in both spellings.  :func:`check_outcome`
#: raises from ``CausalData``, which a study design and a direct fit both build, so the
#: sentence cannot know which one the caller wrote.  The two sensitivity refusals of a fit
#: with no missing outcome send the caller to the same declaration.
MISSING_OUTCOME_DECLARATION = (
    "missingness=<column> on PointTreatment, or delta=<column> on fit() or CausalData"
)

#: How a caller declares the treatment observation indicator, in both spellings.  The
#: data-layer refusal of an undeclared missing treatment names it, and so does the
#: estimator gate that refuses a declared one outside the supported compositions.
MISSING_TREATMENT_DECLARATION = (
    "treatment_missingness=<column> on PointTreatment, or treatment_delta=<column> on fit() "
    "or CausalData"
)

#: Most treatment levels the estimator will accept.  Each level costs a counterfactual
#: mean, a clever-covariate column and a row/column of the Newton solve, and positivity
#: degrades quickly as the arms multiply, so a treatment with more levels than this is
#: almost always one that should be collapsed or modelled as continuous.  The limit is a
#: guard against a mis-typed column silently becoming a 200-arm fit, not a statistical
#: threshold.
MAX_TREATMENT_LEVELS = 20

#: Fewest rows either container will build from.  A guard against a sample so small that
#: no nuisance fit and no cross-fitting split is meaningful, not a power calculation.
#: Producer and consumer live in different packages, so the number is defined once here
#: rather than written out at both ends: it was a private literal in
#: :mod:`cleverly.data.causal_data` and another in :mod:`cleverly.longitudinal.data`, and
#: the two carried the same refusal message.  Moving one alone would have let one
#: container accept a sample the other refuses.
MIN_OBSERVATIONS = 10


def check_binary(values: FloatArray, name: str) -> FloatArray:
    """Validate a 0/1 indicator, returning it as floats."""
    arr = np.asarray(values, dtype=float).reshape(-1)
    if not np.all(np.isfinite(arr)):
        raise DataError(f"{name} contains missing or non-finite values")
    unique = np.unique(arr)
    if not np.all(np.isin(unique, (0.0, 1.0))):
        raise DataError(
            f"{name} must be coded 0/1; found values {unique[:6].tolist()}"
            + (" ..." if unique.size > 6 else "")
        )
    if unique.size < 2:
        raise DataError(f"{name} takes only the value {unique[0]:.0f}; both levels must be present")
    return arr


def encode_binary(values: np.ndarray, name: str) -> tuple[FloatArray, tuple[object, object]]:
    """Map a two-level column onto 0/1, returning the level order used.

    Numeric 0/1 columns pass through untouched.  Anything else with exactly two
    distinct levels is encoded with the *sorted* levels, so the mapping is
    reproducible and reported back to the caller rather than guessed at.
    """
    arr = np.asarray(values).reshape(-1)
    if arr.dtype.kind in "fiu":
        numeric = np.asarray(arr, dtype=float)
        unique = np.unique(numeric[np.isfinite(numeric)])
        if np.all(np.isin(unique, (0.0, 1.0))):
            return check_binary(numeric, name), (0, 1)
        if unique.size == 2:
            low, high = float(unique[0]), float(unique[1])
            encoded = np.where(numeric == high, 1.0, 0.0)
            return check_binary(encoded, name), (low, high)
        raise DataError(
            f"{name} must be binary; found {unique.size} distinct values. "
            "A multi-valued intermediate variable is not supported.",
            reason=RefusalReason.IMPLEMENTATION_GAP,
            alternative="Declare a binary intermediate variable.",
            roadmap="X63",
        )

    unique_obj = np.unique(arr)
    if unique_obj.size != 2:
        raise DataError(
            f"{name} must be binary; found {unique_obj.size} distinct values "
            f"({unique_obj[:6].tolist()})."
        )
    levels = (unique_obj[0], unique_obj[1])
    encoded = np.where(arr == levels[1], 1.0, 0.0)
    return check_binary(encoded, name), levels


def encode_treatment(
    values: np.ndarray,
    name: str,
    *,
    min_per_arm: int = 1,
    remedy: str | None = None,
    recorded: BoolArray | None = None,
) -> tuple[FloatArray, tuple[object, ...]]:
    """Map a ``K``-level treatment onto codes ``0 .. K-1``, returning the level order.

    The generalisation of :func:`encode_binary` to more than two arms, and a strict
    superset of it: a two-level column is encoded to exactly the same codes and reported
    with exactly the same ``levels`` tuple, including the numeric ``0/1`` pass-through
    that leaves the caller's array untouched.  That equality is what keeps a binary fit
    bit-for-bit identical, and ``tests/unit/test_causal_data.py`` asserts it directly
    rather than trusting the reading.

    The returned ``levels`` are the caller's *original* labels in sorted order, and the
    code for a row is that label's index.  Everything user-facing -- parameter names,
    positivity tables, error messages -- is written in terms of the labels, so a fit on
    ``{"low", "medium", "high"}`` never makes the analyst translate to ``2.0``.

    Parameters
    ----------
    min_per_arm:
        Reject a level with fewer rows than this.  A near-empty arm is not a positivity
        problem to be reported later; its counterfactual mean is not estimable at all,
        and a cross-fit would hand some fold no rows in that arm.
    remedy:
        What to tell the caller to do when the column has more levels than the estimator
        accepts.  The default names ``treatment_kind='continuous'``, which is the answer
        for a :class:`~cleverly.data.CausalData`; a caller that does not offer that
        keyword must pass its own, since an error naming a keyword the entry point does
        not take is worse than no suggestion at all.
    recorded:
        The rows whose treatment was recorded, for a treatment declared missing at random.
        Levels, the binary pass-through and the per-arm minimum then read those rows only,
        and every other row gets the code ``NaN`` whatever value it holds.  A level that
        occurs only on an unrecorded row is not a level.  ``None`` reads every row, and it
        keeps every existing caller, the longitudinal container included, unchanged.
    """
    arr = np.asarray(values).reshape(-1)
    if recorded is not None:
        mask = np.asarray(recorded, dtype=bool).reshape(-1)
        if mask.shape != arr.shape:
            raise DataError(f"{name}'s recorded-row mask has {mask.size} rows, expected {arr.size}")
        sub_codes, levels = encode_treatment(
            arr[mask], name, min_per_arm=min_per_arm, remedy=remedy
        )
        codes = np.full(arr.shape[0], np.nan)
        codes[mask] = sub_codes
        return codes, levels

    if arr.dtype.kind in "fiu":
        numeric = np.asarray(arr, dtype=float)
        if not np.all(np.isfinite(numeric)):
            raise DataError(f"{name} contains missing or non-finite values")
        unique = np.unique(numeric)
        # The binary 0/1 pass-through, preserved exactly: same array, same ``(0, 1)``.
        if unique.size == 2 and np.all(np.isin(unique, (0.0, 1.0))):
            return _check_arms(numeric, (0, 1), name, min_per_arm), (0, 1)
        levels_num: tuple[object, ...] = tuple(float(v) for v in unique)
        _reject_arm_count(len(levels_num), name, remedy)
        codes = np.searchsorted(unique, numeric).astype(float)
        return _check_arms(codes, levels_num, name, min_per_arm), levels_num

    unique_obj = np.unique(arr)
    levels_obj: tuple[object, ...] = tuple(unique_obj.tolist())
    _reject_arm_count(len(levels_obj), name, remedy)
    codes = np.searchsorted(unique_obj, arr).astype(float)
    return _check_arms(codes, levels_obj, name, min_per_arm), levels_obj


def encode_vector_treatment(
    values: np.ndarray, name: str, *, what: str = "vector treatment", remedy: str | None = None
) -> tuple[FloatArray, tuple[object, ...]]:
    """Encode the tuples of a categorical vector treatment as one level per observed tuple.

    A vector of categorical components is one categorical treatment over the observed tuples
    of its components (a finite partition), so the level limit of a categorical treatment
    applies to the tuples.  The levels are the tuples in sorted order, and a row's code is its
    tuple's index.

    Parameters
    ----------
    values : ndarray
        ``(n,)`` object array, one tuple of component labels per row.
    name : str
        The treatment's name, for the refusals.
    what : str
        What the refusals call the treatment.
    remedy : str or None
        What to suggest when the tuples exceed :data:`MAX_TREATMENT_LEVELS`.  ``None``
        suggests :data:`VECTOR_REMEDY`, since a vector refuses ``treatment_kind=``.

    Returns
    -------
    tuple
        The ``(n,)`` float codes and the tuple levels.

    Raises
    ------
    DataError
        If the rows take more than :data:`MAX_TREATMENT_LEVELS` tuples, or one tuple only.
    """
    observed = list(np.asarray(values, dtype=object).reshape(-1).tolist())
    try:
        levels = tuple(sorted(set(observed)))
    except TypeError:
        levels = tuple(sorted(set(observed), key=repr))
    if len(levels) > MAX_TREATMENT_LEVELS:
        raise DataError(
            f"{what} {name!r} takes {len(levels)} distinct tuples, more than the "
            f"{MAX_TREATMENT_LEVELS} levels a categorical node accepts. "
            + (VECTOR_REMEDY if remedy is None else remedy)
        )
    if len(levels) < 2:
        raise DataError(f"{what} {name!r} takes a single tuple {levels!r}")
    lookup = {level: float(code) for code, level in enumerate(levels)}
    return np.asarray([lookup[value] for value in observed], dtype=float), levels


#: Below this many distinct values, a treatment declared continuous is *probably* a set of
#: arms the caller forgot to declare -- so it warns.  It does not refuse, because a
#: coarse support is not an obstacle to the estimator: the density on a handful of points
#: is a probability mass function with unit-width bins, and a shift along an ordered
#: discrete dose is a perfectly well-defined modified treatment policy.  (That case is not
#: hypothetical -- it is what ``tests/discrete_law_shift.py`` uses to check the influence
#: curve against a numerically differentiated one, which needs finite support.)  Well below
#: :data:`MAX_TREATMENT_LEVELS`, so the two readings overlap and the choice stays the
#: caller's.
MIN_CONTINUOUS_LEVELS = 10


def encode_continuous_treatment(values: np.ndarray, name: str) -> FloatArray:
    """Validate a numeric treatment that is to be modelled on a continuum.

    Unlike :func:`encode_treatment` this returns the values *themselves* rather than
    codes: there are no arms to code, and the numbers carry the spacing that a shift
    intervention moves along.  Nothing here is sorted, binned or relabelled -- the
    binning that the conditional density estimator does is a property of that estimator
    and of the fold it was fit on, not of the data container.
    """
    arr = np.asarray(values).reshape(-1)
    if arr.dtype.kind not in "fiu":
        raise DataError(
            f"{name} is not numeric ({arr.dtype}), so it cannot be treated as continuous. "
            "A continuous treatment is a quantity a shift can move along; a categorical "
            "column is a set of arms, and needs treatment_kind='discrete'."
        )
    numeric = np.asarray(arr, dtype=float)
    if not np.all(np.isfinite(numeric)):
        raise DataError(f"{name} contains missing or non-finite values")
    distinct = int(np.unique(numeric).size)
    if distinct < 2:
        raise DataError(
            f"{name} takes only one value; a treatment needs at least two for a "
            "counterfactual contrast to be defined"
        )
    if distinct < MIN_CONTINUOUS_LEVELS:
        _warn(
            f"{name} was declared continuous but takes only {distinct} distinct values. "
            "That is estimable: the density becomes a probability mass function and a "
            "shift moves along the ordered values, but if those values are the arms of "
            "a categorical treatment, dropping treatment_kind='continuous' gives the "
            "per-arm estimands instead, which are what most analyses of a few levels "
            "want.",
            DataWarning,
            stacklevel=3,
        )
    return numeric


#: Two doses are the same declared atom when they agree to this tolerance, relative to the
#: atom.  :func:`cleverly.interventions.policy._atom_index` reads the same value.
ATOM_TOLERANCE = 1e-12


def atom_block(dose: np.ndarray, atoms: Sequence[float]) -> FloatArray:
    """A dose as a design block: the dose, then the indicator of each declared atom.

    **The one place a declared atom enters a design matrix**, for a dose of one column and
    for each continuous component of a vector.  The indicators are read from the values
    given, so a counterfactual design reads the assigned dose.  A regression on a
    positive-mass cell can then differ from its limit beside the atom, and a classifier
    can represent the jump of the odds there.  Without atoms the block is the dose as one
    column.

    Parameters
    ----------
    dose : ndarray
        ``(n,)`` doses.
    atoms : sequence of float
        The declared atoms of the dose.

    Returns
    -------
    ndarray
        ``(n, 1 + K)`` block, with ``K`` the number of declared atoms.
    """
    values = np.asarray(dose, dtype=float).reshape(-1)
    columns = [values]
    for atom in atoms:
        tolerance = ATOM_TOLERANCE * max(1.0, abs(float(atom)))
        columns.append((np.abs(values - float(atom)) <= tolerance).astype(float))
    return np.column_stack(columns)


def component_dose_layout(
    component_levels: Sequence[Sequence[Any]],
    component_names: Sequence[str],
    atoms: Mapping[str, Sequence[float]],
) -> tuple[tuple[int, ...], tuple[tuple[int, ...], ...]]:
    """Where a vector's continuous doses and their atom indicators sit in its design block.

    The block is the one ``component_design`` builds: a continuous component is its dose and
    then the indicator of each declared atom (:func:`atom_block`), a categorical component its
    drop-first indicators (:func:`arm_indicators`).

    Parameters
    ----------
    component_levels : sequence of sequence
        Each component's labels; empty for a continuous component.
    component_names : sequence of str
        Each component's name.
    atoms : mapping of str to sequence of float
        Declared atoms by component name.

    Returns
    -------
    tuple
        The positions of the continuous doses, and for each the positions of its atom
        indicators.
    """
    doses: list[int] = []
    owned: list[tuple[int, ...]] = []
    offset = 0
    for name, levels in zip(component_names, component_levels, strict=True):
        if not levels:
            count = len(tuple(atoms.get(name, ())))
            doses.append(offset)
            owned.append(tuple(range(offset + 1, offset + 1 + count)))
            offset += 1 + count
        else:
            offset += max(len(levels) - 1, 1)
    return tuple(doses), tuple(owned)


def arm_indicators(codes: np.ndarray, n_levels: int) -> FloatArray:
    r"""Drop-first indicators for arm codes ``0 .. n_levels-1``: ``(n, n_levels-1)``.

    **The one place a treatment enters a design matrix.**  Every design that conditions
    on an arm goes through here -- :meth:`~cleverly.data.CausalData.treatment_block` for
    a point treatment, and
    :meth:`~cleverly.longitudinal.data.LongitudinalData.history_design` for each earlier
    node of a longitudinal mechanism -- so the encoding is one decision with one
    implementation rather than a convention two modules happen to share.  The invariant
    is recorded in ``docs/architecture-invariants.md``.

    **Two arms return the single 0/1 code column itself**, which is exactly the design
    the binary estimators have always been handed.  That is not a shortcut: it is what
    keeps a binary fit bit for bit what it was, and ``K - 1`` is one column at ``K = 2``
    anyway, so the general rule and the compatibility guarantee are the same statement.

    With more than two arms a *single numeric column* would be wrong, not merely crude:
    it would impose a linear dose-response, forcing
    :math:`\bar Q(2, W) - \bar Q(1, W) = \bar Q(1, W) - \bar Q(0, W)` for any learner
    linear in its design, and so shrink the very contrasts the fit exists to estimate.
    On a longitudinal mechanism the same column would force
    :math:`g_2(\cdot \mid H_2, A_1)` to move monotonically in :math:`A_1`.  Indicators
    leave the arms unconstrained.

    The first arm is dropped rather than one-hot encoding all ``K``, so an unregularised
    model with an intercept has a full-rank design.  Which arm is dropped is a property
    of the design only and does not privilege any arm in the estimand: counterfactual
    means are all evaluated by prediction, and the reference used for *contrasts* is a
    separate, caller-chosen thing.
    """
    c = np.asarray(codes, dtype=float).reshape(-1)
    if n_levels < 2:
        raise DataError(
            f"an arm-coded design needs at least two levels; got {n_levels}. A treatment "
            "with one arm has no counterfactual contrast to encode."
        )
    if n_levels == 2:
        return c.reshape(-1, 1)
    block = np.column_stack([(c == float(level)).astype(float) for level in range(1, n_levels)])
    # An unrecorded treatment has no arm.  Its row is ``NaN`` rather than all zeros, which
    # a learner would read as the dropped first arm; two arms keep the code itself, so a
    # ``NaN`` code is already a ``NaN`` row there.
    block[~np.isfinite(c)] = np.nan
    return block


#: What to suggest when the tuples of a point vector treatment exceed the level limit.  A
#: vector refuses ``treatment_kind=``, so this names what a vector accepts instead.
VECTOR_REMEDY = (
    "Collapse the columns' levels into fewer combinations, or, if a column holds a dose, name "
    "it in continuous_treatment=[...] and fit policies of JointPolicy(...) declarations: "
    "ModifiedTreatmentPolicy or ModifiedTreatmentPolicyEffect on a study, "
    "TMLE(policies=[...]) on CausalData."
)


#: What to suggest when an arm-coded column has more levels than the estimator accepts and
#: the caller offers ``treatment_kind=``.  Kept beside :func:`_reject_arm_count` rather than
#: inlined into it, because a caller without that keyword has to supply its own.
CONTINUOUS_REMEDY = (
    "Collapse the levels into the contrast you actually want to report, or, if the "
    "treatment is really continuous, pass treatment_kind='continuous', which models it "
    "with a conditional density and reports shift interventions rather than a mean per arm."
)


def _reject_arm_count(k: int, name: str, remedy: str | None = None) -> None:
    if k < 2:
        raise DataError(
            f"{name} takes only one value; a treatment needs at least two levels for a "
            "counterfactual contrast to be defined"
        )
    if k > MAX_TREATMENT_LEVELS:
        raise DataError(
            f"{name} has {k} distinct levels, above the limit of {MAX_TREATMENT_LEVELS}. "
            + (CONTINUOUS_REMEDY if remedy is None else remedy)
        )


def _check_arms(
    codes: FloatArray, levels: tuple[object, ...], name: str, min_per_arm: int
) -> FloatArray:
    """Every declared level must be present, with enough rows to estimate its mean."""
    counts = np.bincount(np.asarray(codes, dtype=np.int64), minlength=len(levels))
    thin = [
        (levels[i], int(counts[i])) for i in range(len(levels)) if counts[i] < max(min_per_arm, 1)
    ]
    if thin:
        detail = ", ".join(f"{level!r}: {count} row(s)" for level, count in thin)
        raise DataError(
            f"{name} has too few observations in {len(thin)} of its {len(levels)} levels "
            f"({detail}); each level needs at least {max(min_per_arm, 1)} for its "
            "counterfactual mean to be estimable"
        )
    return np.asarray(codes, dtype=float)


def check_outcome(
    y: np.ndarray,
    name: str,
    observed: BoolArray | None,
) -> FloatArray:
    """Validate the outcome, allowing missing values only where unobserved."""
    arr = np.asarray(y, dtype=float).reshape(-1)
    missing = ~np.isfinite(arr)
    infinite = np.isinf(arr) if observed is None else np.isinf(arr) & observed
    if infinite.any():
        raise DataError(
            f"{name} has {int(infinite.sum())} infinite value(s); an outcome must be finite, "
            "and NaN, not inf, marks a missing outcome"
        )
    if observed is None:
        if missing.any():
            raise DataError(
                f"{name} has {int(missing.sum())} missing value(s) but no missingness "
                "indicator was supplied. Declare one (1 = outcome observed) with "
                f"{MISSING_OUTCOME_DECLARATION}, so the missingness mechanism is estimated "
                "and enters the clever covariate."
            )
        return arr

    unexpected = missing & observed
    if unexpected.any():
        raise DataError(
            f"{name} is missing for {int(unexpected.sum())} row(s) flagged as observed "
            "by the missingness indicator"
        )
    # Values at unobserved rows never enter any regression; normalise them so
    # downstream arithmetic cannot propagate NaN through a multiply-by-zero.
    cleaned = np.where(observed, arr, 0.0)
    return np.asarray(cleaned, dtype=float)


def infer_family(y: FloatArray, observed: BoolArray | None) -> str:
    """``"binomial"`` for a 0/1 outcome, ``"gaussian"`` otherwise."""
    values = y if observed is None else y[observed]
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        raise DataError("outcome has no observed values")
    unique = np.unique(finite)
    if unique.size <= 2 and np.all(np.isin(unique, (0.0, 1.0))):
        return "binomial"
    return "gaussian"


def resolve_family(y: FloatArray, observed: BoolArray, family: str) -> str:
    """Settle the outcome family a container will fit, refusing what it cannot fit.

    ``"auto"`` defers to :func:`infer_family`; any other value is taken as declared and
    checked.  A declared ``"binomial"`` is checked against the *observed* rows only,
    because an unobserved row's outcome never enters a regression.  What such a row
    holds differs by container, so neither the check nor the inference reads it.

    Both containers resolve the family this way, and the check is the reason: declaring
    ``"binomial"`` over a continuous outcome fits a logistic loss to values outside
    ``[0, 1]``, which is a different estimand rather than a worse fit of the same one.
    """
    resolved = infer_family(y, observed) if family == "auto" else family
    if resolved not in ("binomial", "gaussian"):
        raise DataError(f"family must be 'binomial', 'gaussian' or 'auto'; got {family!r}")
    if resolved == "binomial":
        values = np.unique(y[observed])
        if not np.all(np.isin(values, (0.0, 1.0))):
            raise DataError(
                f"family='binomial' requires a 0/1 outcome; observed values {values[:6].tolist()}"
            )
    return resolved


def check_delta(delta: np.ndarray, name: str, *, role: str = "outcome") -> BoolArray:
    """Validate an observation indicator: the outcome's, or the treatment's.

    ``role`` names what the indicator records in the one message that says what is
    missing.  The two indicators take the same rules, so a treatment indicator is not held
    to a stricter standard than the outcome indicator it mirrors.
    """
    arr = np.asarray(delta, dtype=float).reshape(-1)
    if not np.all(np.isfinite(arr)):
        raise DataError(f"{name} contains missing values; it must be 1 (observed) or 0 (missing)")
    unique = np.unique(arr)
    if not np.all(np.isin(unique, (0.0, 1.0))):
        raise DataError(f"{name} must be coded 0/1; found values {unique[:6].tolist()}")
    if not np.any(arr == 1.0):
        raise DataError(f"{name} is 0 everywhere: no {role}s are observed")
    return np.asarray(arr == 1.0, dtype=bool)


def missing_values(values: np.ndarray) -> BoolArray:
    """Which entries of a raw column are missing, for a numeric or a label column.

    A numeric column marks a missing value as ``NaN`` (or any non-finite value).  A label
    column read from a dataframe can carry ``None``, a float ``NaN`` or the pandas ``NA``
    scalar, and this recognises each one without importing pandas.

    Parameters
    ----------
    values : numpy.ndarray
        The raw column, as a dataframe's ``to_numpy`` or a caller's array gives it.

    Returns
    -------
    numpy.ndarray
        A boolean mask, ``True`` where the entry is missing.
    """
    arr = np.asarray(values).reshape(-1)
    if arr.dtype.kind in "fiu":
        return np.asarray(~np.isfinite(np.asarray(arr, dtype=float)), dtype=bool)
    if arr.dtype.kind == "b":
        return np.zeros(arr.shape[0], dtype=bool)
    if arr.dtype.kind in "mM":
        return np.asarray(np.isnat(arr), dtype=bool)
    return np.array([_is_missing_label(value) for value in arr], dtype=bool)


def _is_missing_label(value: object) -> bool:
    if value is None or type(value).__name__ == "NAType":
        return True
    return isinstance(value, float | np.floating) and not np.isfinite(value)


def check_weights(weights: np.ndarray | None, n: int, name: str = "weights") -> FloatArray:
    """Validate observation weights and normalise them to mean one.

    Normalising keeps the influence curve, and therefore the variance estimate,
    on the same scale as the unweighted case, so weighted and unweighted fits
    are directly comparable.  It also makes the fit invariant to the scale of the
    supplied weights, which is the right behaviour for the tilt they encode --
    see :mod:`cleverly.data.weighting` for what that tilt means and for the
    readings of "weight" this does *not* implement.

    Zero weights are allowed: such a row contributes nothing to the estimate but
    still counts towards ``n``, which is what the i.i.d.-weights model calls for.
    """
    if weights is None:
        return np.ones(n, dtype=float)
    arr = np.asarray(weights, dtype=float).reshape(-1)
    if arr.size != n:
        raise DataError(f"{name} has length {arr.size}, expected {n}")
    if not np.all(np.isfinite(arr)):
        raise DataError(f"{name} contains missing or non-finite values")
    if np.any(arr < 0):
        raise DataError(f"{name} contains negative values")
    total = arr.sum()
    if total <= 0:
        raise DataError(f"{name} sums to zero")
    return np.asarray(arr * (n / total), dtype=float)


def check_covariates(
    w: FloatArray,
    names: Sequence[str],
    *,
    drop_constant: bool = True,
    owned: bool = False,
) -> tuple[FloatArray, list[str], list[str], dict[str, str]]:
    """Validate the covariate matrix, dropping degenerate columns.

    Returns the retained matrix, the retained names, the names dropped, and each column
    dropped as an exact duplicate mapped to the retained column it copies.
    Constant and exactly duplicated columns are dropped (with a warning) because
    they make the design matrix singular without carrying information; missing
    values are an error, since silently imputing them would change the estimand.
    A duplicate carries its twin's information, so a selection that names it has to read
    the twin; a constant column carries none and has no twin.

    The retained matrix is Fortran-ordered. It is a new array unless ``owned`` is true,
    which says that ``w`` was built for this call and nobody else holds it: then, when it
    is already a Fortran-ordered float array and no column is dropped, it is returned
    itself rather than copied (X136 B1). A caller's own array is always copied, so writing
    to it later does not change the data.
    """
    matrix = np.asarray(w, dtype=float)
    if matrix.ndim == 1:
        matrix = matrix.reshape(-1, 1)
    if matrix.shape[1] != len(names):
        raise DataError(
            f"covariate matrix has {matrix.shape[1]} columns but {len(names)} names were given"
        )
    if matrix.shape[1] == 0:
        raise DataError(
            "no covariates supplied. TMLE needs at least one covariate to adjust for. "
            "For a randomised trial with no baseline covariates, a simple difference in "
            "means is the route outside this package.",
            reason=RefusalReason.IMPLEMENTATION_GAP,
            alternative=NO_ALTERNATIVE,
            roadmap="X63",
        )

    # One reduction per column serves both checks: a column holding a NaN or an infinity
    # has a non-finite minimum or maximum, and a constant column has equal ones. No
    # n x p mask is built (X136 B1).
    lowest = matrix.min(axis=0)
    highest = matrix.max(axis=0)
    non_finite = ~(np.isfinite(lowest) & np.isfinite(highest))
    if non_finite.any():
        bad = [names[j] for j in np.flatnonzero(non_finite).tolist()]
        raise DataError(
            f"covariates {bad} contain missing or non-finite values, and the fit needs a "
            "finite value there. cleverly does not impute these columns, and adding a "
            "missingness-indicator column leaves their values as they are. How to handle them "
            "is a choice to make before the fit."
        )

    keep = np.ones(matrix.shape[1], dtype=bool)
    dropped: list[str] = []

    # ``PointTreatment(randomized=True, adjustment=())`` supplies one reserved zero
    # column so ordinary learners can fit their own intercept.  It is not an adjustment
    # variable and must remain constant: replacing it by row position would silently
    # introduce a data-order-dependent nuisance model for an unadjusted randomized effect.
    # Kept per column rather than by comparing the whole list, so the exemption still
    # applies -- and still means the same thing -- if the reserved column ever travels
    # alongside another one.
    if drop_constant:
        # One reduction over the whole matrix: a per-column ``np.ptp`` walks a row-major
        # matrix with a stride of a whole row, once per column (X147-F12).
        constant = lowest == highest
        for j in np.flatnonzero(constant).tolist():
            if names[j] == RANDOMIZED_INTERCEPT:
                continue
            keep[j] = False
            dropped.append(names[j])

    # A fixed-size digest finds candidate duplicates without retaining every column's bytes
    # (about 8 * n * p of them); a digest match is confirmed byte for byte, so the test stays
    # exact, keeps signed zeros apart and keeps the first of each duplicated set.
    seen: dict[int, list[int]] = {}
    twin_of: dict[str, str] = {}
    for j in range(matrix.shape[1]):
        if not keep[j]:
            continue
        column = np.ascontiguousarray(matrix[:, j]).tobytes()
        digest = _column_digest(column)
        kept = seen.setdefault(digest, [])
        twin = next((k for k in kept if column == _column_bytes(matrix, k)), None)
        if twin is not None:
            keep[j] = False
            dropped.append(names[j])
            twin_of[names[j]] = names[twin]
        else:
            kept.append(j)

    if dropped:
        _warn(
            f"dropped {len(dropped)} constant or duplicated covariate(s): {dropped}",
            DataWarning,
            stacklevel=3,
        )

    retained = [name for name, flag in zip(names, keep, strict=True) if flag]
    if not retained:
        raise DataError("all covariates were constant or duplicated; nothing left to adjust for")
    if owned and keep.all() and matrix.flags.f_contiguous:
        return matrix, retained, dropped, twin_of
    return matrix[:, keep], retained, dropped, twin_of


def _column_digest(column: bytes) -> int:
    """A fixed-size digest of a column's bytes; equal bytes give equal digests."""
    return hash(column)


def _column_bytes(matrix: FloatArray, j: int) -> bytes:
    """The bytes of column ``j``, so ``0.0`` and ``-0.0`` differ."""
    return np.ascontiguousarray(matrix[:, j]).tobytes()


def encode_clusters(values: np.ndarray, name: str) -> IntArray:
    """Map cluster identifiers onto contiguous integer codes.

    A missing identifier (``NaN``, ``NaT``, ``None``, ``pd.NA`` or a non-finite number) is
    refused. ``np.unique`` folds every NaN into one level, so a
    missing id in a numeric column would otherwise become one more cluster, holding every
    row whose cluster is unknown, and the cluster variance, the grouped folds and the
    cluster floors would count it as an independent unit.
    """
    arr = np.asarray(values).reshape(-1)
    missing = missing_values(arr)
    if missing.any():
        raise DataError(
            f"cluster column {name!r} has {int(missing.sum())} missing or non-finite value(s). "
            "A row whose cluster is unknown cannot be assigned to an independent unit, "
            "so it is not read as a cluster of its own. Fill in the identifiers or drop "
            "those rows."
        )
    _, codes = np.unique(arr, return_inverse=True)
    if np.unique(codes).size == 1:
        raise DataError(f"{name} identifies a single cluster; cluster-robust variance is undefined")
    return np.asarray(codes, dtype=np.int64)
