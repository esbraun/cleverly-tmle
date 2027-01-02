"""The representer rows of a Riesz fit's nuisance report (plan 6.2, 6.5).

``result.diagnostics.nuisance_models()`` reports the regressions of a ``riesz_tmle`` fit as it
reports those of a TMLE fit, and the mechanisms of an analytic fit. Its representer rows,
built here from the stage records the fit stored, describe each stage's representer: the
tails of the weight that multiplies the residual, the shares at a bound, and for a direct fit
the held-out Riesz loss, the held-out balance and the tuning. A direct fit fits no mechanism,
so these rows are its whole report on the weights.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import Any, Final

from ..utils.frames import emit_frame
from .result import RieszStageFit

__all__ = ["REPRESENTER_OMISSION", "RepresenterRow", "representer_frame", "representer_rows"]

#: Why a direct fit's report has no treatment, censoring or missingness model.
REPRESENTER_OMISSION: Final[str] = (
    "a direct Riesz representer is learned without a treatment, censoring or missingness model"
)


@dataclass(frozen=True)
class RepresenterRow:
    """The stored checks of one member and stage of a Riesz fit.

    Parameters
    ----------
    regimen : str or None
        The regimen of a longitudinal fit, ``None`` on a point fit.
    member : str
        The arm, policy or regimen the member reports.
    stage : int
        The stored stage index, counted from the innermost stage.
    paper_index : int
        The stage's index counted from the outermost stage.
    strategy : str
        ``"analytic"``, ``"direct"`` or ``"provided"``.
    components : tuple of str
        The factors whose product is the stage representer.
    score : float
        The stage score the fluctuation solved.
    converged : bool
        Whether the stage's fluctuation met its tolerance.
    max_abs : float
        The largest ``|omega|`` on the residual rows.
    p99 : float
        Its 99th percentile.
    ess_share : float
        The Kish effective share of the member's cell rows.
    leverage : float
        The largest single row's share of the squared weight mass.
    extreme : bool
        Whether the tails meet the extreme-weight flag.
    clipped_observed : float
        The share of targeted observed predictions at a bound of the solver.
    clipped_plugin : float
        The share of targeted plug-in predictions at a bound.
    clipped_outcome : float
        The share of outcomes the outcome scaler maps to a bound.
    loss_fitted : float or None
        A direct fit's held-out Riesz loss at its coefficients.
    loss_zero : float or None
        The held-out loss of the zero representer.
    loss_cell : float or None
        The held-out loss of the fit on the cell column alone.
    loss_improved : bool or None
        Whether the fitted loss is below both baselines.
    balance : float or None
        The largest standardized held-out moment imbalance over the dictionary's columns.
    dictionary : str or None
        The dictionary's kind.
    columns : int or None
        The dictionary's largest column count over the folds.
    tuning : str or None
        ``"theorem"`` or ``"appendix"``.
    c1 : str or None
        The chosen penalty constant of each fold.
    penalty : str or None
        The penalty level ``r`` of each fold.
    inflation : str or None
        The factor ``l(n)`` of each fold.
    active : str or None
        The active columns of each fold.
    solved : bool or None
        Whether every fold's minimum-distance solve met its stopping rule.
    """

    regimen: str | None
    member: str
    stage: int
    paper_index: int
    strategy: str
    components: tuple[str, ...]
    score: float
    converged: bool
    max_abs: float
    p99: float
    ess_share: float
    leverage: float
    extreme: bool
    clipped_observed: float
    clipped_plugin: float
    clipped_outcome: float
    loss_fitted: float | None = None
    loss_zero: float | None = None
    loss_cell: float | None = None
    loss_improved: bool | None = None
    balance: float | None = None
    dictionary: str | None = None
    columns: int | None = None
    tuning: str | None = None
    c1: str | None = None
    penalty: str | None = None
    inflation: str | None = None
    active: str | None = None
    solved: bool | None = None


def _joined(values: tuple[Any, ...]) -> str:
    return ", ".join(f"{value:.4g}" if isinstance(value, float) else str(value) for value in values)


def _row(stage: RieszStageFit, regimen: str | None) -> RepresenterRow:
    checks = stage.diagnostics
    assert checks is not None, "every stored Riesz stage carries its diagnostics"
    row = RepresenterRow(
        regimen=regimen,
        member=stage.member,
        stage=stage.stage,
        paper_index=stage.paper_index,
        strategy=stage.representer,
        components=tuple(component.name for component in stage.components),
        score=float(checks.score),
        converged=bool(stage.fluctuation.converged),
        max_abs=checks.tails.max_abs,
        p99=checks.tails.p99,
        ess_share=checks.tails.ess_share,
        leverage=checks.tails.leverage,
        extreme=checks.tails.extreme,
        clipped_observed=checks.clipping.observed,
        clipped_plugin=checks.clipping.plugin,
        clipped_outcome=checks.clipping.outcome,
    )
    direct = checks.direct
    if direct is None:
        return row
    return _with_direct(row, direct)


def _with_direct(row: RepresenterRow, direct: Any) -> RepresenterRow:
    return replace(
        row,
        loss_fitted=direct.loss.fitted,
        loss_zero=direct.loss.zero,
        loss_cell=direct.loss.cell,
        loss_improved=direct.loss.improved,
        balance=direct.balance,
        dictionary=str(direct.kind),
        columns=int(max(direct.columns)),
        tuning=direct.tuning,
        c1=_joined(direct.c1),
        penalty=_joined(direct.level),
        inflation=_joined(direct.inflation),
        active=_joined(direct.active),
        solved=direct.converged,
    )


def representer_rows(result: Any) -> tuple[RepresenterRow, ...]:
    """The representer rows of a Riesz fit's first draw, or ``()`` for another fit.

    Parameters
    ----------
    result : RieszResult or LongitudinalResult
        A fitted result.

    Returns
    -------
    tuple of RepresenterRow
        One row per member and stage, innermost first within a member.
    """
    if getattr(result, "fitted_method", None) != "riesz_tmle":
        return ()
    stacks = getattr(result, "stacks", None)
    if stacks:
        return tuple(_row(stage, None) for stage in stacks[0])
    repeats = getattr(result, "_repeats", ()) or ()
    if not repeats:
        return ()
    return tuple(
        _row(stage, str(regimen))
        for regimen, fit in (getattr(repeats[0], "fits", None) or {}).items()
        for stage in getattr(fit, "stages", ())
    )


def representer_frame(
    rows: tuple[RepresenterRow, ...], data: Any = None, backend: str | None = None
) -> Any:
    """The representer rows as a dataframe in the input backend.

    Parameters
    ----------
    rows : tuple of RepresenterRow
        The rows.
    data : Any
        A dataframe or fitted container whose backend to match.
    backend : str or None
        The backend when ``data`` is ``None``.

    Returns
    -------
    dataframe
        One row per member and stage, one column per field.
    """
    payload: dict[str, list[Any]] = {
        item.name: [
            ", ".join(value) if isinstance(value := getattr(row, item.name), tuple) else value
            for row in rows
        ]
        for item in fields(RepresenterRow)
    }
    return emit_frame(payload, data, backend=backend)
