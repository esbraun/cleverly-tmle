"""The post-load validity check of a Riesz result (plan 6.6).

:func:`cleverly.load` and :func:`cleverly.estimators.serialize.loads` unpickle a saved result
with cloudpickle and then call :func:`validate_loaded` on it. For a
:class:`~cleverly.riesz.RieszResult`, and for a longitudinal result fitted with
``method="riesz_tmle"``, it checks the stored stage records against the invariants the fit
wrote them under, and raises :class:`~cleverly.exceptions.CleverlyError` naming the first one
that fails:

- the stage tree holds only numpy arrays and scalars, builtins, and the dataclasses of
  ``cleverly.riesz``, ``cleverly.fluctuation.iterative`` and ``cleverly.bases``;
- the result's ``storage`` is ``"innermost_first"``, and each member's stages are stored with
  indices ``0, 1, ..., J-1`` and paper indices ``J, J-1, ..., 1``;
- each stage carries every declared array with its shape, both row sets, ``alpha_star``, and
  its components, with the residual rows inside the moment rows;
- the products recomputed from the stored stage representers equal the stored
  ``omega_observed`` and ``omega_plugin``, and the components multiply to the stage
  representer where the fit formed it from them;
- each stage score recomputed from the stored arrays equals the score stored at fit, and each
  member's recomputed curve equals the stored curve (longitudinal) or has the mean its
  stored scores give (point).

This is a validity check of the current format, run after the stream has executed. It is not
an allowlist decoder and not a security boundary: cloudpickle has already run whatever the
file held, so a result loads safely only from a trusted source. It reads no older format and
backfills nothing.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator, Sequence
from typing import Any, Final

import numpy as np

from ..exceptions import CleverlyError
from .contracts import STORAGE
from .result import RieszResult, RieszStageFit, stack_curve

__all__ = ["CHECKED_MODULES", "stage_groups", "validate_loaded"]

#: The modules whose dataclasses a stage tree may hold, beside numpy values and builtins.
CHECKED_MODULES: Final[tuple[str, ...]] = (
    "cleverly.riesz.",
    "cleverly.fluctuation.iterative",
    "cleverly.bases",
)

#: The relative tolerance of a recomputed product (plan 6.6).
PRODUCT_RTOL: Final[float] = 1e-12

#: The tolerance of a recomputed score or curve, relative to the scale of its terms.
SCORE_RTOL: Final[float] = 1e-10

_BUILTINS: Final[tuple[type, ...]] = (type(None), bool, int, float, complex, str, bytes)

#: The arrays of one row each that every stage record carries.
_VECTORS: Final[tuple[str, ...]] = (
    "moment_rows",
    "residual_rows",
    "residual_source",
    "alpha",
    "omega_observed",
    "initial_observed",
    "initial_plugin",
    "targeted_observed",
    "targeted_plugin",
    "folds",
)


@dataclasses.dataclass(frozen=True)
class _Group:
    """The stage records one draw (point) or one regimen fit (longitudinal) stored."""

    label: str
    stages: tuple[RieszStageFit, ...]
    weights: np.ndarray
    composed_from_components: bool
    curve: tuple[float, np.ndarray] | None = None


def _fail(label: str, text: str) -> CleverlyError:
    return CleverlyError(
        f"the loaded Riesz result fails its post-load validity check: {label}: {text}. The "
        "artifact does not hold the arrays the fit stored; load a file written by "
        "result.save() from a trusted source.",
    )


def _riesz_regimen_fits(result: Any) -> Iterator[tuple[str, Any]]:
    from .longitudinal import RieszRegimenFit

    for draw, repeat in enumerate(getattr(result, "repeats", ()) or ()):
        for regimen, fit in (getattr(repeat, "fits", None) or {}).items():
            if isinstance(fit, RieszRegimenFit):
                yield f"draw {draw}, regimen {regimen!r}", fit


def stage_groups(result: Any) -> tuple[_Group, ...]:
    """The stage records of a Riesz result, one group per draw or per regimen fit.

    Parameters
    ----------
    result : object
        A loaded result.

    Returns
    -------
    tuple
        Empty for a result that holds no Riesz stage record.
    """
    if isinstance(result, RieszResult):
        weights = np.asarray(result.data.weights, dtype=float)
        return tuple(
            _Group(f"draw {draw}", tuple(stages), weights, composed_from_components=True)
            for draw, stages in enumerate(result.stacks)
        )
    if getattr(result, "fitted_method", None) != "riesz_tmle":
        return ()
    weights = np.asarray(result.data.weights, dtype=float)
    return tuple(
        _Group(
            label,
            tuple(fit.stages),
            weights,
            # An analytic regimen fit declares its products cumulatively and derives its
            # stage factors from them, so its components need not multiply to the derived
            # factor where a bound on the cumulative product binds (C5).
            composed_from_components=fit.strategy == "direct",
            curve=(float(fit.psi_scaled), np.asarray(fit.influence_curve_scaled, dtype=float)),
        )
        for label, fit in _riesz_regimen_fits(result)
    )


def _walk(value: Any, path: str, seen: set[int]) -> None:
    """Refuse a value of the stage tree outside the checked set."""
    if isinstance(value, (*_BUILTINS, np.generic)):
        return
    if id(value) in seen:
        return
    seen.add(id(value))
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise _fail(path, f"an array of dtype {value.dtype} is outside the checked set")
        return
    if isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            _walk(item, f"{path}[{index}]", seen)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            _walk(key, f"{path} key", seen)
            _walk(item, f"{path}[{key!r}]", seen)
        return
    kind = type(value)
    module = kind.__module__
    if (
        dataclasses.is_dataclass(value)
        and not isinstance(value, type)
        and (module.startswith(CHECKED_MODULES[0]) or module in CHECKED_MODULES[1:])
    ):
        for item in dataclasses.fields(value):
            _walk(getattr(value, item.name), f"{path}.{item.name}", seen)
        return
    raise _fail(path, f"a {module}.{kind.__qualname__} is outside the checked set")


def _members(stages: Sequence[RieszStageFit]) -> dict[str, list[RieszStageFit]]:
    members: dict[str, list[RieszStageFit]] = {}
    for stage in stages:
        members.setdefault(stage.member, []).append(stage)
    return members


def _close(stored: np.ndarray, recomputed: np.ndarray, rtol: float) -> bool:
    if stored.shape != recomputed.shape:
        return False
    scale = max(1.0, float(np.max(np.abs(recomputed), initial=0.0)))
    return bool(np.allclose(stored, recomputed, rtol=rtol, atol=rtol * scale))


def _check_arrays(stage: RieszStageFit, n: int, where: str) -> None:
    for name in _VECTORS:
        value = getattr(stage, name, None)
        if not isinstance(value, np.ndarray) or value.shape != (n,):
            shape = getattr(value, "shape", None)
            raise _fail(where, f"{name} is not an array of {n} rows (got {shape})")
    for name in ("moment_rows", "residual_rows"):
        if getattr(stage, name).dtype != bool:
            raise _fail(where, f"{name} is not a boolean row set")
    if np.any(stage.residual_rows & ~stage.moment_rows):
        raise _fail(where, "a residual row lies outside the moment rows")
    alpha_star = getattr(stage, "alpha_star", None)
    if not isinstance(alpha_star, np.ndarray) or alpha_star.ndim not in (1, 2):
        raise _fail(where, "alpha_star is missing")
    if alpha_star.shape[0] != n:
        raise _fail(where, f"alpha_star has {alpha_star.shape[0]} rows, not {n}")
    plugin = getattr(stage, "omega_plugin", None)
    if not isinstance(plugin, np.ndarray) or plugin.ndim != 2 or plugin.shape[0] != n:
        raise _fail(where, "omega_plugin is not an (n, k) array")
    if not 0 <= stage.column < plugin.shape[1]:
        raise _fail(where, f"column {stage.column} lies outside omega_plugin")
    if not stage.components:
        raise _fail(where, "the stage records no component")
    if stage.diagnostics is None:
        raise _fail(where, "the stage's stored diagnostics are missing")


def _check_products(stage: RieszStageFit, outer: np.ndarray, composed: bool, where: str) -> None:
    if not _close(stage.omega_observed, stage.alpha * outer, PRODUCT_RTOL):
        raise _fail(where, "omega_observed is not alpha times the outer stages' product")
    if stage.alpha_star.ndim == 1:
        stored, recomputed = stage.omega_plugin[:, stage.column], stage.alpha_star * outer
    else:
        stored, recomputed = stage.omega_plugin, stage.alpha_star * outer[:, None]
    if not _close(stored, recomputed, PRODUCT_RTOL):
        raise _fail(where, "omega_plugin is not alpha_star times the outer stages' product")
    if not composed:
        return
    observed = np.ones_like(stage.alpha)
    intervention = np.ones((len(stage.alpha), stage.components[0].intervention.shape[1]))
    for component in stage.components:
        observed = observed * component.observed
        intervention = intervention * component.intervention
    star = stage.alpha_star if stage.alpha_star.ndim == 2 else stage.alpha_star[:, None]
    if not _close(stage.alpha, observed, PRODUCT_RTOL):
        raise _fail(where, "the components do not multiply to alpha")
    if not _close(star, intervention, PRODUCT_RTOL):
        raise _fail(where, "the components do not multiply to alpha_star")


def _scale(stage: RieszStageFit, weights: np.ndarray) -> float:
    residual = np.where(stage.residual_rows, stage.residual_source - stage.targeted_observed, 0.0)
    terms = weights * np.where(stage.residual_rows, stage.omega_observed * residual, 0.0)
    return max(1.0, float(np.mean(np.abs(terms))))


def _check_group(group: _Group) -> None:
    n = len(group.weights)
    for member, stages in _members(group.stages).items():
        count = len(stages)
        for position, stage in enumerate(stages):
            where = f"{group.label}, member {member!r}, stored stage {position}"
            if stage.stage != position or stage.paper_index != count - position:
                raise _fail(
                    where,
                    f"the stages are out of order: stage {stage.stage} with paper index "
                    f"{stage.paper_index} where innermost-first storage puts stage {position} "
                    f"with paper index {count - position}",
                )
            _check_arrays(stage, n, where)
        outer = np.ones(n)
        for position in range(count - 1, -1, -1):
            stage = stages[position]
            where = f"{group.label}, member {member!r}, stored stage {position}"
            _check_products(stage, outer, group.composed_from_components, where)
            outer = stage.omega_observed
            assert stage.diagnostics is not None
            recomputed = stage.score(group.weights)
            tolerance = SCORE_RTOL * _scale(stage, group.weights)
            if abs(recomputed - stage.diagnostics.score) > tolerance:
                raise _fail(
                    where,
                    f"the recomputed score {recomputed:.6g} differs from the stored score "
                    f"{stage.diagnostics.score:.6g}",
                )
        where = f"{group.label}, member {member!r}"
        if group.curve is not None:
            psi, stored = group.curve
            recomputed_curve = stack_curve(stages, group.weights, psi)
            if not _close(stored, recomputed_curve, SCORE_RTOL):
                raise _fail(where, "the recomputed curve differs from the stored curve")
            continue
        psi = float(np.average(stages[-1].targeted_plugin, weights=group.weights))
        mean = float(np.mean(stack_curve(stages, group.weights, psi)))
        stored_mean = float(
            sum(stage.diagnostics.score for stage in stages if stage.diagnostics is not None)
        )
        tolerance = SCORE_RTOL * max(_scale(stage, group.weights) for stage in stages)
        if abs(mean - stored_mean) > tolerance:
            raise _fail(
                where,
                f"the recomputed curve mean {mean:.6g} differs from the stored scores' sum "
                f"{stored_mean:.6g}",
            )


def validate_loaded(result: Any) -> None:
    """Check a loaded result's Riesz stage records against the invariants of their format.

    A result that holds no Riesz stage record passes unchanged.

    Parameters
    ----------
    result : object
        The result :func:`cleverly.load` unpickled.

    Raises
    ------
    CleverlyError
        When a check of the module docstring fails, naming the draw, member and stage.
    """
    if isinstance(result, RieszResult) and result.storage != STORAGE:
        raise _fail("result", f"storage is {result.storage!r}, not {STORAGE!r}")
    groups = stage_groups(result)
    if getattr(result, "fitted_method", None) == "riesz_tmle" and not groups:
        raise _fail("result", "a riesz_tmle result holds no stage record")
    seen: set[int] = set()
    for group in groups:
        _walk(group.stages, group.label, seen)
        if not group.stages:
            raise _fail(group.label, "the group holds no stage record")
    for group in groups:
        _check_group(group)
