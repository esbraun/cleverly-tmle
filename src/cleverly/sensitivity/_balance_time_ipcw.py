r"""The null bands of a continuous-time survival fit's balance over time.

Roadmap X132, Part C (plan section 2.3). The table has three kinds of row on the baseline
covariates. A ``confounding`` row weights every unit by :math:`1/\max(\pi, f)`; under the null
that the arm follows the fitted propensity its labels are independent draws from it, so Part B's
exact redraw applies with one stratum. A ``joint`` row at target time :math:`h` compares the arms
among the units whose status at :math:`h` is known, :math:`K = 1\{C \ge \min(T, h)\}`, weighted
by :math:`w = 1/\max(\pi S_c(\tau^-), f)` with :math:`\tau = \min(T, h)`; a ``censoring`` row
compares, within one arm, the status-known units weighted by :math:`1/\max(S_c(\tau^-), f)` with
the whole arm. A unit censored before :math:`\tau` does not show :math:`T`, so these rows cannot
be redrawn, and their band is normal:

- **Centre.** The weighted Hajek means with each weighted known indicator :math:`1\{A = a\} K
  w` replaced by its mean given :math:`(L, T)`, :math:`m_a = \pi_a S_a w_a`. Where the floor
  binds at neither the propensity nor the retention, :math:`m_a = 1` and the means are the
  plain means of every row, so the centre is zero. Where it binds on the propensity alone
  (:math:`S = 1`) the term :math:`m^0_a = \pi_a / \max(\pi_a, f)` is read on every row.  The
  rest, :math:`m_a - m^0_a`, needs :math:`S_a(\tau^-)`, so it is summed over the known rows
  reweighted by :math:`K / S_A(\tau^-)` (inverse probability of censoring weighting), which needs
  no unobserved :math:`T`.
- **Variance.** The SMD less its estimated centre is linearized in each row's weighted known
  indicator with the coefficients of the Hajek means, :math:`c_a = \pm (x - \mu_a) / (D_a s)`,
  the spread held observed. The centre's reweighted part enters the same sum, so a joint row
  adds :math:`K h_A` less its mean :math:`\sum_a m^0_a c_a`, with :math:`h_a = w_a c_a - g /
  S_a` and :math:`g = \sum_a (m_a - m^0_a) c_a`. Its variance given :math:`(L, T)` is
  :math:`\sum_a \pi_a S_a h_a^2 - (\sum_a m^0_a c_a)^2`, whose first term is reweighted over
  the known rows. Off the floor this is Part A's null-form term plus the censoring term
  :math:`\sum_a (1 - S_a) c_a^2 / (\pi_a S_a)`; on the floor :math:`g` restores the
  unfloored weight, because the centre's reweighted part carries it. A censoring row adds
  :math:`(K / S - 1) c`, with variance :math:`(1 - S) c^2 / S`. Both need censoring
  independent of the event given the arm and the covariates.
- **Floored share.** The share of the known rows on the floor, in the same reweighted form over
  both arms. Above :data:`FLOORED_SHARE_LIMIT` the centre rests on the reweighted part alone and
  the row has no band and stays out of the family, as a small-stratum row does.

The family is Part B's: the score-eligible rows of the call after the ``e_min`` rule, the joint
and censoring rows counted with the confounding rows. Their expected group counts are the
reweighted known counts.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal

import numpy as np

from .._typing import BoolArray, FloatArray, IntArray
from ._balance_bands import BALANCE_ALPHA, critical_value, normal_p
from ._balance_time_bands import SMALL_STRATUM, TimeBands, time_bands

if TYPE_CHECKING:
    from .balance_time import TimeBalanceRow, _Exposure

__all__ = [
    "FLOORED_SHARE_LIMIT",
    "IPCW_INDEPENDENT_CENSORING",
    "IpcwForm",
    "censoring_form",
    "continuous_bands",
    "joint_form",
]

#: The largest share of a row's known units on the floor at which its band is printed.
FLOORED_SHARE_LIMIT: Final = 0.05

#: The band note's sentence on what the joint and censoring bands assume.
IPCW_INDEPENDENT_CENSORING: Final = (
    "The joint and censoring rows' bands are normal, centred at the plug-in null mean in "
    "inverse-probability-of-censoring form, with a linearized standard error whose censoring "
    "part assumes censoring independent of the event given the arm and the covariates"
)

#: Per row kind, ``"gated"`` prints the normal bands and findings and ``"descriptive"`` prints the
#: SE alone. The X132 pilot P0-C measured both kinds' bands above their Bonferroni share (joint
#: 0.057 and censoring 0.74 family-wise against shares 0.015 and 0.03 on a heavy-censoring law;
#: 0.024 and 0.20 on a mild one, worst at late target times and on the covariate the censoring
#: hazard reads), so both print the SE alone.
_IPCW_FORM: dict[Literal["joint", "censoring"], Literal["gated", "descriptive"]] = {
    "joint": "descriptive",
    "censoring": "descriptive",
}


@dataclass(frozen=True)
class IpcwForm:
    """The normal reference of one joint or censoring row.

    Parameters
    ----------
    centre : float
        The plug-in null mean of the weighted SMD.
    se : float
        Its linearized standard error.
    share : float
        The reweighted share of the known units on the floor.
    expected : float
        The smaller reweighted expected count of the row's two groups.
    """

    centre: float
    se: float
    share: float
    expected: float


def joint_form(
    x: FloatArray,
    known: BoolArray,
    arm: IntArray,
    p1: FloatArray,
    retention: FloatArray,
    floor: float,
    spread: float,
) -> IpcwForm:
    r"""The normal reference of a ``joint`` row on one covariate.

    Parameters
    ----------
    x : ndarray
        ``(n,)`` the covariate on the rows where it is finite.
    known : ndarray
        ``(n,)`` whether each row's status at the target time is known.
    arm : ndarray
        ``(n,)`` arm codes.
    p1 : ndarray
        ``(n,)`` the unbounded propensity of arm 1.
    retention : ndarray
        ``(n, 2)`` :math:`S_c(\tau^-)` at each arm, read on the known rows.
    floor : float
        The fit's weight floor.
    spread : float
        The row's spread.

    Returns
    -------
    IpcwForm
        The row's centre, SE, floored share and expected count.
    """
    x = np.asarray(x, dtype=float)
    arm = np.asarray(arm, dtype=np.int64)
    n = x.size
    rows = np.arange(n)
    pi = np.column_stack([1.0 - p1, p1]).astype(float)
    S = np.where(known[:, None], retention, 1.0)
    product = pi * S
    w = 1.0 / np.maximum(product, floor)
    m = product * w
    m0 = pi / np.maximum(pi, floor)
    S_own = S[rows, arm]
    r = np.where(known, 1.0 / S_own, 0.0)
    w_own = w[rows, arm]
    totals = np.array([np.sum(known * (arm == a) * w_own) for a in (0, 1)])
    means = np.array([np.sum(known * (arm == a) * w_own * x) / totals[a] for a in (0, 1)])
    c = np.column_stack(
        [-(x - means[0]) / (totals[0] * spread), (x - means[1]) / (totals[1] * spread)]
    )
    excess = r[:, None] * (m - m0)
    numerator = (m0 * x[:, None]).sum(axis=0) + (excess * x[:, None]).sum(axis=0)
    denominator = m0.sum(axis=0) + excess.sum(axis=0)
    centre = float((numerator[1] / denominator[1] - numerator[0] / denominator[0]) / spread)

    # The SMD less its estimated centre is, to first order, the sum over rows of
    # sum_a (1{A = a} K w_a - m_a) c_a - (K / S_A - 1) g, with g = sum_a (m_a - m0_a) c_a the
    # centre's reweighted part. Given (L, T) that is K h_A less its mean sum_a m0_a c_a, with
    # h_a = w_a c_a - g / S_a, so its variance is sum_a pi_a S_a h_a^2 - (sum_a m0_a c_a)^2.
    # The first term needs S at tau, so it is reweighted over the known rows; the second is
    # read on every row. Off the floor h_a = c_a / (pi_a S_a), which adds Part A's treatment
    # term and the censoring term sum_a (1 - S_a) c_a^2 / (pi_a S_a); where the floor binds,
    # g restores the unfloored weight, because the centre's reweighted part carries it.
    g = np.where(known, ((m - m0) * c).sum(axis=1), 0.0)
    h = w * c - g[:, None] / S
    variance = float(np.sum(r * (product * h**2).sum(axis=1)) - np.sum(((m0 * c).sum(axis=1)) ** 2))
    floored = product < floor
    expected_known = (r[:, None] * product).sum(axis=0)
    share = float(np.sum(r[:, None] * product * floored) / max(expected_known.sum(), 1e-300))
    return IpcwForm(
        centre=centre,
        se=math.sqrt(variance) if variance > 0 else float("nan"),
        share=share,
        expected=float(expected_known.min()),
    )


def censoring_form(
    x: FloatArray, known: BoolArray, retention: FloatArray, floor: float, spread: float
) -> IpcwForm:
    r"""The normal reference of a ``censoring`` row on one covariate, within one arm.

    Parameters
    ----------
    x : ndarray
        ``(n_a,)`` the covariate on the arm's rows where it is finite.
    known : ndarray
        ``(n_a,)`` whether each row's status at the target time is known.
    retention : ndarray
        ``(n_a,)`` :math:`S_c(\tau^-)` at the arm, read on the known rows.
    floor : float
        The fit's weight floor.
    spread : float
        The row's spread.

    Returns
    -------
    IpcwForm
        The row's centre, SE, floored share and expected count.
    """
    x = np.asarray(x, dtype=float)
    S = np.where(known, retention, 1.0)
    w = 1.0 / np.maximum(S, floor)
    m = S * w
    r = np.where(known, 1.0 / S, 0.0)
    total = float(np.sum(known * w))
    mean = float(np.sum(known * w * x) / total)
    c = (x - mean) / (total * spread)
    numerator = float(x.sum() + np.sum(r * (m - 1.0) * x))
    denominator = float(x.size + np.sum(r * (m - 1.0)))
    centre = (numerator / denominator - float(x.mean())) / spread
    # The SMD less its estimated centre is, to first order, sum_i (K w - m) c - (K / S - 1)
    # (m - 1) c = (K / S - 1) c: the centre's reweighted part restores the unfloored weight.
    # Given (L, T) its variance is (1 - S) c^2 / S, reweighted over the known rows.
    variance = float(np.sum(known * (1.0 - S) * c**2 / S**2))
    count = int(known.sum())
    share = float(np.sum(known & (floor > S)) / count) if count else 0.0
    return IpcwForm(
        centre=centre,
        se=math.sqrt(variance) if variance > 0 else float("nan"),
        share=share,
        expected=float(count),
    )


@dataclass(frozen=True)
class _Candidate:
    key: int
    form: IpcwForm
    constant: bool
    kind: Literal["joint", "censoring"]


def _ipcw_candidates(
    rows: Sequence[TimeBalanceRow],
    *,
    time: FloatArray,
    event: FloatArray,
    arm: IntArray,
    covariates: Sequence[tuple[str, FloatArray]],
    treatment: str,
    arm_labels: tuple[str, str],
    p1: FloatArray,
    retention_before: FloatArray,
    retention_at_time: FloatArray,
    retention_at_time_other: FloatArray,
    weight_floor: float,
    horizons: Sequence[float],
) -> list[_Candidate]:
    index = {
        (row.diagnostic, row.exposure, row.contrast, row.covariate): position
        for position, row in enumerate(rows)
    }
    n = int(time.shape[0])
    units = np.arange(n)
    contrast = f"{treatment} = {arm_labels[1]} vs {treatment} = {arm_labels[0]}"
    out: list[_Candidate] = []
    for k, horizon in enumerate(horizons):
        known = ((event > 0) & (time <= horizon)) | (time >= horizon)
        followed = time >= horizon
        own = np.where(followed, retention_before[arm, units, k], retention_at_time)
        other = np.where(followed, retention_before[1 - arm, units, k], retention_at_time_other)
        retention = np.empty((n, 2))
        retention[units, arm] = own
        retention[units, 1 - arm] = other
        exposure = f"status known at {horizon:g}"
        for name, column in covariates:
            key = index.get(("joint", exposure, contrast, name))
            if key is None:
                continue
            finite = np.isfinite(column)
            read = finite & known
            constant = bool(np.ptp(column[read]) == 0.0) if read.any() else True
            form = joint_form(
                column[finite],
                known[finite],
                arm[finite],
                p1[finite],
                retention[finite],
                weight_floor,
                float(rows[key].spread),
            )
            out.append(_Candidate(key, form, constant, "joint"))
        for code in (0, 1):
            words = f"known at {horizon:g} vs all, {treatment} = {arm_labels[code]}"
            inside = arm == code
            for name, column in covariates:
                key = index.get(("censoring", exposure, words, name))
                if key is None:
                    continue
                chosen = inside & np.isfinite(column)
                values = column[chosen]
                constant = bool(np.ptp(values) == 0.0) if values.size else True
                form = censoring_form(
                    values, known[chosen], own[chosen], weight_floor, float(rows[key].spread)
                )
                out.append(_Candidate(key, form, constant, "censoring"))
    return out


def continuous_bands(
    rows: Sequence[TimeBalanceRow],
    confounding: _Exposure,
    *,
    time: FloatArray,
    event: FloatArray,
    arm: IntArray,
    covariates: Sequence[tuple[str, FloatArray]],
    treatment: str,
    arm_labels: tuple[str, str],
    p1: FloatArray,
    retention_before: FloatArray,
    retention_at_time: FloatArray,
    retention_at_time_other: FloatArray,
    weight_floor: float,
    horizons: Sequence[float],
    draws: int | None,
    seed_of: Callable[[], int],
) -> TimeBands:
    """The band columns of a continuous-time survival fit's table.

    Parameters
    ----------
    rows : sequence of TimeBalanceRow
        The table's rows.
    confounding : _Exposure
        The confounding rows' exposure, with the arm's law and bounded denominators.
    time : ndarray
        ``(n,)`` observed times.
    event : ndarray
        ``(n,)`` event codes, ``0`` when censored.
    arm : ndarray
        ``(n,)`` arm codes.
    covariates : sequence of tuple
        ``(name, values)`` of each baseline covariate.
    treatment : str
        The treatment's name.
    arm_labels : tuple of str
        ``(reference, treated)``.
    p1 : ndarray
        ``(n,)`` the unbounded propensity of arm 1.
    retention_before : ndarray
        ``(2, n, K)`` the retention just before each target time at each arm.
    retention_at_time : ndarray
        ``(n,)`` the retention just before each row's own time at its arm.
    retention_at_time_other : ndarray
        ``(n,)`` the same at the other arm.
    weight_floor : float
        The fit's weight floor.
    horizons : sequence of float
        The target times.
    draws : int or None
        ``draws=``.
    seed_of : callable
        Resolves the seed of the confounding rows' redraws.

    Returns
    -------
    TimeBands
        The columns, keyed by table index; the reference is ``"randomization_ipcw"`` when the
        confounding rows were redrawn.
    """
    arm = np.asarray(arm, dtype=np.int64)
    candidates = _ipcw_candidates(
        rows,
        time=np.asarray(time, dtype=float),
        event=np.asarray(event, dtype=float),
        arm=arm,
        covariates=covariates,
        treatment=treatment,
        arm_labels=arm_labels,
        p1=np.asarray(p1, dtype=float),
        retention_before=np.asarray(retention_before, dtype=float),
        retention_at_time=np.asarray(retention_at_time, dtype=float),
        retention_at_time_other=np.asarray(retention_at_time_other, dtype=float),
        weight_floor=float(weight_floor),
        horizons=horizons,
    )

    def usable(candidate: _Candidate) -> bool:
        se = candidate.form.se
        return (
            not candidate.constant
            and math.isfinite(se)
            and se > 0
            and candidate.form.share <= FLOORED_SHARE_LIMIT
            and _IPCW_FORM[candidate.kind] == "gated"
        )

    pool = [candidate for candidate in candidates if usable(candidate)]

    def eligible(e_min: float) -> int:
        return sum(1 for candidate in pool if candidate.form.expected >= e_min)

    bands = time_bands(
        [confounding],
        rows,
        base=np.ones(arm.size),
        cluster=None,
        draws=draws,
        seed_of=seed_of,
        omitted={},
        extra=(len(pool), eligible),
    )
    se = dict(bands.se)
    for candidate in candidates:
        if math.isfinite(candidate.form.se):
            se[candidate.key] = candidate.form.se
    notes = list(bands.notes)
    for kind in ("joint", "censoring"):
        if _IPCW_FORM[kind] != "gated" and any(c.kind == kind for c in candidates):
            notes.append(
                f"The {kind} rows print their standard error with no band: the normal band of "
                "that row kind missed its size in the pilot."
            )
    floored = [c for c in candidates if not c.constant and c.form.share > FLOORED_SHARE_LIMIT]
    if floored:
        worst = max(c.form.share for c in floored)
        notes.append(
            f"{len(floored)} joint or censoring rows: no band, because the floor binds on up "
            f"to {100 * worst:.0f}% of the known rows, where the band's centre rests on the "
            "inverse-probability-of-censoring form only."
        )
    if bands.reference != "randomization" or bands.e_min is None:
        return TimeBands(
            se=se,
            family=bands.family,
            reference=bands.reference,
            e_min=bands.e_min,
            notes=tuple(notes),
        )
    small = sum(1 for c in pool if c.form.expected < bands.e_min)
    if small:
        notes.append(
            f"{small} joint or censoring rows: {SMALL_STRATUM}, so left out of the family."
        )
    low, high, p, finding = dict(bands.low), dict(bands.high), dict(bands.p), dict(bands.finding)
    family = bands.family
    z = critical_value(family)
    for candidate in pool:
        if candidate.form.expected < bands.e_min:
            continue
        form, key = candidate.form, candidate.key
        observed = float(rows[key].smd_weighted)
        low[key] = form.centre - z * form.se
        high[key] = form.centre + z * form.se
        value = float(
            normal_p(np.array([observed]), np.array([form.centre]), np.array([form.se]))[0]
        )
        p[key] = value
        finding[key] = bool(math.isfinite(observed) and value < BALANCE_ALPHA / family)
    if pool:
        notes.append(f"{IPCW_INDEPENDENT_CENSORING}.")
    return TimeBands(
        se=se,
        low=low,
        high=high,
        p=p,
        finding=finding,
        family=family,
        reference="randomization_ipcw",
        draws=bands.draws,
        seed=bands.seed,
        e_min=bands.e_min,
        notes=tuple(notes),
    )
