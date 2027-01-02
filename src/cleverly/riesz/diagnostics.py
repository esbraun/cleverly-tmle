"""The cheap validation a Riesz fit stores for each member and stage (plan 6.5).

Every fit records its stage score, the tails of the representer that multiplies the residual,
and how much of the targeted regression and of the outcome sits at a bound. A direct fit adds
what its minimum-distance fit can be checked by without a mechanism: the held-out Riesz loss
against the zero representer and against the cell column alone, the held-out moment balance
of every dictionary column, and the tuning record of each fold. Nothing here reads a
propensity: the tails are read off the representer itself.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np

from .._typing import BoolArray, FloatArray, IntArray
from .._warnings import warn as _warn
from ..data.weighting import positive_rows
from ..exceptions import PositivityWarning
from ..utils.bounds import OutcomeFloor
from ._moments import block_rows, row_blocks
from .dictionary import DictionaryKind
from .direct import DirectRepresenter, _columns

__all__ = [
    "TAIL_ESS_SHARE",
    "TAIL_LEVERAGE",
    "Clipping",
    "DirectDiagnostics",
    "HeldOutLoss",
    "StageDiagnostics",
    "Tails",
    "clipping",
    "direct_diagnostics",
    "held_out_balance",
    "held_out_loss",
    "tails",
    "warn_extreme_tails",
]

#: A representer is flagged extreme when the Kish effective share of its cell rows (the
#: residual rows where it is nonzero) that its weights keep falls below this.
TAIL_ESS_SHARE: Final[float] = 0.1

#: ... or when one row carries more than this share of the representer's squared mass.
TAIL_LEVERAGE: Final[float] = 0.05


@dataclass(frozen=True)
class Tails:
    """The tails of a stage's observed representer on its residual rows.

    Parameters
    ----------
    max_abs : float
        The largest ``|omega|``.
    p99 : float
        The 99th percentile of ``|omega|``.
    ess_share : float
        The Kish effective sample size of the weights ``w |omega|``, as a share of the
        member's cell rows: the residual rows where ``omega != 0``. An arm member is zero off
        its arm, so a share of all residual rows would read the arm's prevalence.
    leverage : float
        The largest single row's share of ``sum (w omega)^2``. A cell of fewer than
        ``1 / TAIL_LEVERAGE`` rows always exceeds the threshold.
    extreme : bool
        Whether ``ess_share`` is below :data:`TAIL_ESS_SHARE` or ``leverage`` above
        :data:`TAIL_LEVERAGE`.
    """

    max_abs: float
    p99: float
    ess_share: float
    leverage: float
    extreme: bool


def tails(omega: FloatArray, rows: BoolArray, weights: FloatArray) -> Tails:
    """The tails of ``omega_observed`` on the member's cell rows of ``R_j``.

    The observed state is the one the residual is multiplied at, so a tail there moves the
    curve; the intervention-state representer does not show it. The summaries read the rows
    with positive weight where ``omega != 0``, so an arm with a constant representer reads no tail.

    Parameters
    ----------
    omega : ndarray of shape (n,)
        The observed representer.
    rows : ndarray of bool
        The residual rows.
    weights : ndarray of shape (n,)
        The mean-one weights.

    Returns
    -------
    Tails
        The summaries and the flag.
    """
    omega = np.asarray(omega, dtype=float)
    mask = positive_rows(weights, np.asarray(rows, dtype=bool) & (omega != 0.0))
    values = np.abs(omega[mask])
    mass = values * np.asarray(weights, dtype=float)[mask]
    squared = float(np.sum(mass**2))
    if values.size == 0 or squared == 0.0:
        return Tails(0.0, 0.0, 0.0, 0.0, True)
    ess = float(np.sum(mass)) ** 2 / squared / values.size
    leverage = float(np.max(mass**2)) / squared
    return Tails(
        max_abs=float(np.max(values)),
        p99=float(np.quantile(values, 0.99)),
        ess_share=ess,
        leverage=leverage,
        extreme=ess < TAIL_ESS_SHARE or leverage > TAIL_LEVERAGE,
    )


def warn_extreme_tails(draws: Sequence[Iterable[Any]], *, stacklevel: int = 2) -> None:
    """Warn once per fit when a direct representer's tails meet the extreme-weight flag.

    A direct fit fits no treatment model, so the shipped propensity truncation, which warns
    with :class:`~cleverly.exceptions.PositivityWarning`, never runs. The learned
    representer's :class:`Tails` flag is the direct fit's overlap check (study
    ``riesz-weak-overlap``); this warning brings it to the reader as the shipped warning
    does (X155-F6). It names each flagged member and stage, with its draw when the fit has
    several, and the stage's largest weight, Kish share and leverage.

    Parameters
    ----------
    draws : sequence of iterables of RieszStageFit
        Each cross-fitting draw's stage records. Only direct records with diagnostics are
        read.
    stacklevel : int, default 2
        Passed to the warning.
    """
    parts = []
    for draw, records in enumerate(draws):
        for record in records:
            if not (
                record.representer == "direct"
                and record.diagnostics is not None
                and record.diagnostics.tails.extreme
            ):
                continue
            tail = record.diagnostics.tails
            where = f"draw {draw}, " if len(draws) > 1 else ""
            parts.append(
                f"{where}member {record.member!r} at stage {record.stage} (largest |weight| "
                f"{tail.max_abs:.3g}, Kish share {tail.ess_share:.2f}, leverage "
                f"{tail.leverage:.2f})"
            )
    if not parts:
        return
    _warn(
        "the learned weights of the direct representer have extreme tails: "
        f"{'; '.join(parts)}. The estimate leans on few rows (flag: Kish share below "
        f"{TAIL_ESS_SHARE:g}, or one row above {TAIL_LEVERAGE:g} of the squared weight). This "
        "is the sign of weak overlap of the treatment, regimen or policy, of a rare observed "
        "state, or of a cell with few rows. Read "
        "result.diagnostics.nuisance_models().representer_frame(), and on a binary treatment "
        "check the overlap with method='tmle' and plotting.overlap.",
        PositivityWarning,
        stacklevel=stacklevel,
    )


@dataclass(frozen=True)
class Clipping:
    """How much of a stage sits at a bound.

    Parameters
    ----------
    observed : float
        The share of targeted predictions at the observed state on the residual rows at the
        ends of the solver's interval or beyond.
    plugin : float
        The share of targeted plug-ins at the intervention state at the clip.
    outcome : float
        The share of residual-row outcomes the outcome scaler maps to 0 or 1.
    """

    observed: float
    plugin: float
    outcome: float


def clipping(
    targeted_observed: FloatArray,
    targeted_plugin: FloatArray,
    outcome: FloatArray,
    rows: BoolArray,
    floor: OutcomeFloor,
    *,
    positive: BoolArray | None = None,
) -> Clipping:
    """The clipping shares of one stage.

    Parameters
    ----------
    targeted_observed : ndarray of shape (n,)
        The targeted regression at the observed state.
    targeted_plugin : ndarray of shape (n,)
        The targeted plug-in.
    outcome : ndarray of shape (n,)
        The residual source on the ``[0, 1]`` scale.
    rows : ndarray of bool
        The residual rows.
    floor : OutcomeFloor
        The interval of the solve.
    positive : ndarray of bool or None
        Positive full-sample rows, before selecting residuals.

    Returns
    -------
    Clipping
        The three shares.
    """
    mask = np.asarray(rows, dtype=bool)
    if positive is not None:
        mask = mask & positive
        targeted_plugin = targeted_plugin[positive]
    low, high = floor.lower, floor.upper

    def at_clip(values: FloatArray) -> float:
        array = np.asarray(values, dtype=float)
        return float(np.mean((array <= low) | (array >= high))) if array.size else 0.0

    scaled = np.asarray(outcome, dtype=float)[mask]
    return Clipping(
        observed=at_clip(np.asarray(targeted_observed)[mask]),
        plugin=at_clip(targeted_plugin),
        outcome=float(np.mean((scaled <= 0.0) | (scaled >= 1.0))) if scaled.size else 0.0,
    )


@dataclass(frozen=True)
class HeldOutLoss:
    """The held-out Riesz loss of a direct representer and of two baselines.

    Parameters
    ----------
    fitted : float
        ``mean w (alpha^2 - 2 alpha_star)`` at the out-of-fold representer.
    zero : float
        The loss of the zero representer, 0.
    cell : float
        The loss of each fold's unpenalized fit on the cell column alone.
    improved : bool
        Whether ``fitted`` lies below both baselines. ``False`` flags a fit that learned
        nothing the moment can see.
    """

    fitted: float
    zero: float
    cell: float
    improved: bool


def _loss(alpha: FloatArray, star: FloatArray, weights: FloatArray) -> float:
    w = np.asarray(weights, dtype=float)
    return float(np.sum(w * (alpha**2 - 2.0 * star)) / np.sum(w))


def held_out_loss(
    alpha: FloatArray,
    alpha_star: FloatArray,
    cell: FloatArray,
    cell_star: FloatArray,
    weights: FloatArray,
) -> HeldOutLoss:
    """The held-out loss record of out-of-fold arrays.

    Parameters
    ----------
    alpha : ndarray of shape (n,)
        The representer at the observed state.
    alpha_star : ndarray of shape (n,)
        The representer at the intervention state.
    cell : ndarray of shape (n,)
        The cell-column fit at the observed state.
    cell_star : ndarray of shape (n,)
        The cell-column fit at the intervention state.
    weights : ndarray of shape (n,)
        The mean-one weights.

    Returns
    -------
    HeldOutLoss
        The losses and the flag.
    """
    fitted = _loss(alpha, alpha_star, weights)
    baseline = _loss(cell, cell_star, weights)
    return HeldOutLoss(fitted, 0.0, baseline, fitted < min(0.0, baseline))


def held_out_balance(
    observed: FloatArray, intervened: FloatArray, alpha: FloatArray, weights: FloatArray
) -> float:
    """``max_k |mean (bt_k(X*) - alpha bt_k(X))| / sd`` over held-out rows.

    Parameters
    ----------
    observed : ndarray of shape (m, p)
        The scaled dictionary at the observed state on the held-out rows.
    intervened : ndarray of shape (m, p)
        The scaled dictionary at the intervention state there.
    alpha : ndarray of shape (m,)
        The representer at the observed state there.
    weights : ndarray of shape (m,)
        The weights there.

    Returns
    -------
    float
        The largest standardized moment imbalance; 0 when every column is constant.
    """
    w = np.asarray(weights, dtype=float)
    term = np.asarray(intervened, dtype=float) - alpha[:, None] * np.asarray(observed, dtype=float)
    mean = (w @ term) / float(np.sum(w))
    sd = np.sqrt((w @ (term - mean) ** 2) / float(np.sum(w)))
    keep = sd > 0.0
    return float(np.max(np.abs(mean[keep]) / sd[keep])) if np.any(keep) else 0.0


def _streamed_balance(
    representer: DirectRepresenter,
    fold: int,
    level: float,
    test: IntArray,
    alpha: FloatArray,
    weights: FloatArray,
) -> float:
    """:func:`held_out_balance` of one fold's held-out rows, read a block at a time.

    Two passes: the weighted means of ``bt*_k - alpha bt_k``, then their spread about them.
    Each pass evaluates a history once per block: an arm's two states read the same one.
    """
    fit = representer.member(level).fits[fold]
    dictionary, history = representer.dictionaries[fold]._working(), representer.history
    size = block_rows(dictionary.n_columns)

    def terms() -> Iterator[tuple[IntArray, FloatArray]]:
        for block in row_blocks(test, size):
            evaluated: dict[int, FloatArray] = {}
            observed = _columns(dictionary, history, level, None, block, evaluated) / fit.scales
            star = _columns(dictionary, history, level, level, block, evaluated) / fit.scales
            observed *= alpha[block][:, None]
            star -= observed
            yield block, star

    total = float(np.sum(weights[test]))
    mean = np.zeros(fit.scales.shape[0])
    for block, term in terms():
        mean += weights[block] @ term
    mean /= total
    spread = np.zeros_like(mean)
    for block, term in terms():
        term -= mean
        term **= 2
        spread += weights[block] @ term
    sd = np.sqrt(spread / total)
    keep = sd > 0.0
    return float(np.max(np.abs(mean[keep]) / sd[keep])) if np.any(keep) else 0.0


@dataclass(frozen=True)
class DirectDiagnostics:
    """What a direct member's fit can be checked by, and how it was tuned.

    Parameters
    ----------
    loss : HeldOutLoss
        The held-out Riesz loss and its baselines.
    balance : float
        The largest standardized held-out moment imbalance over every fold and column.
    kind : {"sieve", "saturated", "fixed"}
        The dictionary's kind.
    terms : tuple of int or None
        ``J`` of each fold's default dictionary, or ``None`` for a user dictionary.
    columns : tuple of int
        ``p`` of each fold's dictionary.
    tuning : str
        The penalty tuning.
    c1 : tuple of float
        The chosen penalty scale of each fold.
    level : tuple of float
        ``r`` of each fold.
    inflation : tuple of float
        ``l(n)`` of each fold.
    active : tuple of int
        The nonzero coefficients of each fold.
    converged : bool
        Whether every fold's solves met the stopping rule.
    """

    loss: HeldOutLoss
    balance: float
    kind: DictionaryKind
    terms: tuple[int, ...] | None
    columns: tuple[int, ...]
    tuning: str
    c1: tuple[float, ...]
    level: tuple[float, ...]
    inflation: tuple[float, ...]
    active: tuple[int, ...]
    converged: bool


def direct_diagnostics(
    representer: DirectRepresenter, level: float, weights: FloatArray
) -> DirectDiagnostics:
    """The diagnostics of one member of a direct fit, from its stored folds.

    Parameters
    ----------
    representer : DirectRepresenter
        The fit's direct representer.
    level : float
        The member's level.
    weights : ndarray of shape (n,)
        The mean-one weights.

    Returns
    -------
    DirectDiagnostics
        The held-out checks and the tuning record.
    """
    w = np.asarray(weights, dtype=float)
    member = representer.member(level)
    n = w.shape[0]
    cell, cell_star = np.zeros(n), np.zeros(n)
    balance = 0.0
    seen = representer.history.cells[level]
    for fold in range(len(member.fits)):
        test = np.flatnonzero(positive_rows(w, representer.folds == fold))
        if not test.size:
            continue
        train = representer.train_rows[fold]
        # The unpenalized fit on the cell column alone, on the fold's training rows. The
        # dictionary's column 0 is 1, so the column is the cell at the observed state and 1
        # at the member's own intervention state.
        gram = float(np.sum(w[train] * seen[train] ** 2))
        moment = float(np.sum(w[train]))
        coefficient = moment / gram if gram > 0.0 else 0.0
        cell[test] = coefficient * seen[test]
        cell_star[test] = coefficient
        balance = max(balance, _streamed_balance(representer, fold, level, test, member.alpha, w))
    dictionaries = representer.dictionaries
    terms = tuple(int(d.terms) for d in dictionaries if d.terms is not None)
    return DirectDiagnostics(
        loss=held_out_loss(member.alpha, member.alpha_star, cell, cell_star, w),
        balance=balance,
        kind=representer.kind,
        terms=terms or None,
        columns=tuple(d.n_columns for d in dictionaries),
        tuning=representer.tuning,
        c1=tuple(fit.c1 for fit in member.fits),
        level=tuple(fit.level for fit in member.fits),
        inflation=tuple(fit.inflation for fit in member.fits),
        active=tuple(fit.active for fit in member.fits),
        converged=all(fit.converged for fit in member.fits),
    )


@dataclass(frozen=True)
class StageDiagnostics:
    """The stored validation of one member and stage.

    Parameters
    ----------
    score : float
        The stage score ``mean(w omega (Z - Q*))`` on the residual rows.
    tails : Tails
        The tails of the observed representer.
    clipping : Clipping
        The shares at a bound.
    direct : DirectDiagnostics or None
        A direct fit's held-out checks and tuning; ``None`` for another strategy.
    """

    score: float
    tails: Tails
    clipping: Clipping
    direct: DirectDiagnostics | None = None
