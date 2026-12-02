r"""Cell moments: the additive record of the X54 (l) few-cluster studies (plan 5.7, rev 6).

S-l1 has about 32,600 estimate cells at 8,000 draws, about a billion per-draw rows, which
cannot be committed. Every rule of plan 5.0 reads a cell through sums over its draws, except
the two ratio intervals, so a shard writes, per estimate cell and block, the sums below, and the
study's record is their sum over shards (:func:`combine`). The verdicts read only these sums
(:func:`summarize`).

One estimate cell is one ``(configuration, option, estimand, law, count)``; its arms share the
point, so one moment row carries every arm. With :math:`e = \hat\psi - \psi` (the per-draw truth
for the learned-rule kinds), :math:`s_c` the cluster SE (the positive ``t_reference`` arm) and
:math:`s_i` the IID SE (the ``iid_t_control`` arm) of the same fit:

- *counts*: ``present`` (draws whose fit returned the estimate), ``withheld`` (present draws
  without an interval), and per arm ``hits__<arm>`` (shown draws whose interval covers) and
  ``rejections__<arm>``;
- *bias set* (every present draw with a finite estimate): ``nb``, ``be1``, ``be2``;
- *positive shown set* (``pf.shown_mask`` of the positive arm): ``np``, ``pe1`` to ``pe4``,
  ``ps1``, ``ps2``, ``pse1`` (:math:`\sum s_c e`), ``pse2`` (:math:`\sum s_c e^2`);
- *paired set* (both arms shown): ``nq``, ``qi1``, ``qi2``, ``qc1``, ``qc2``, ``qic``;
- per arm, the shown count ``shown__<arm>`` and the shown half-width sum ``half__<arm>``; and the truth's ``truth_min``,
  ``truth_max`` and ``truth_sum`` over present draws.

A lost draw (the fit raised) adds nothing but is counted by the record's requested draws, so
under G1 it is a miss, as a withheld draw is.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Final

import numpy as np
import pandas as pd
from scipy.stats import norm

from tests.studies.evidence.inference import clopper_pearson, student_interval

#: The two arms whose standard errors the moments carry.
POSITIVE_ARM: Final[str] = "t_reference"
CONTROL_ARM: Final[str] = "iid_t_control"
#: Every sum column, in a fixed order (counts first).
SET_COLUMNS: Final[tuple[str, ...]] = (
    "present",
    "withheld",
    "nb",
    "be1",
    "be2",
    "np",
    "pe1",
    "pe2",
    "pe3",
    "pe4",
    "ps1",
    "ps2",
    "pse1",
    "pse2",
    "nq",
    "qi1",
    "qi2",
    "qc1",
    "qc2",
    "qic",
    "truth_sum",
)
#: The columns that combine by sum (the per-arm ones are added per study).
COUNT_COLUMNS: Final[frozenset[str]] = frozenset({"present", "withheld", "nb", "np", "nq"})


def arm_columns(arms: Sequence[str]) -> tuple[str, ...]:
    """The per-arm sum columns of a study's arms."""
    return tuple(
        f"{stem}__{arm}" for arm in arms for stem in ("shown", "hits", "rejections", "half")
    )


def block_of(replicate: int, audit: int) -> int:
    """The audit block (0) holds replicates below ``audit``; block 1 the rest (plan 5.7)."""
    return 0 if replicate < audit else 1


def wide(rows: pd.DataFrame, *, arms: Sequence[str]) -> pd.DataFrame:
    """One record per (estimate cell, draw) from per-draw arm rows (``<cell>__<arm>`` names).

    A draw that lacks one of ``arms`` is dropped (it counts as lost in every arm). The columns
    are ``cell``, ``replicate``, ``truth``, ``estimate``, and per arm ``std_error``,
    ``withheld``, ``covered``, ``rejected`` and ``half_width`` suffixed ``__<arm>``.
    """
    stems = rows["cell"].str.rsplit("__", n=1)
    frame = rows.assign(_stem=stems.str[0], _arm=stems.str[1])
    frame = frame.loc[frame["_arm"].isin(arms)]
    keys = ["_stem", "replicate"]
    out = None
    for arm in arms:
        part = frame.loc[frame["_arm"] == arm, [*keys, "truth", "estimate", *ARM_FIELDS]]
        part = part.rename(columns={f: f"{f}__{arm}" for f in ARM_FIELDS})
        if out is None:
            out = part
        else:
            out = out.merge(part.drop(columns=["truth", "estimate"]), on=keys, how="inner")
    assert out is not None
    return out.rename(columns={"_stem": "cell"}).reset_index(drop=True)


#: The per-arm fields a wide record carries.
ARM_FIELDS: Final[tuple[str, ...]] = ("std_error", "withheld", "covered", "rejected", "half_width")


def _shown_of(frame: pd.DataFrame, arm: str) -> np.ndarray:
    se = frame[f"std_error__{arm}"].to_numpy(dtype=float)
    withheld = pd.to_numeric(frame[f"withheld__{arm}"], errors="coerce").fillna(1).to_numpy()
    return np.asarray((withheld == 0) & np.isfinite(se) & (se > 0.0), dtype=bool)


def moments(records: pd.DataFrame, *, arms: Sequence[str], audit: int) -> pd.DataFrame:
    """The moments of wide records (:func:`wide`), one row per ``(cell, block)``."""
    arms = tuple(arms)
    if POSITIVE_ARM not in arms or CONTROL_ARM not in arms:
        raise ValueError("the moments need the positive and the control arm")
    psi = records["estimate"].to_numpy(dtype=float)
    truth = records["truth"].to_numpy(dtype=float)
    e = psi - truth
    finite = np.isfinite(psi)
    positive = _shown_of(records, POSITIVE_ARM)
    paired = positive & _shown_of(records, CONTROL_ARM)
    sc = records[f"std_error__{POSITIVE_ARM}"].to_numpy(dtype=float)
    si = records[f"std_error__{CONTROL_ARM}"].to_numpy(dtype=float)

    def masked(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
        return np.where(mask, values, 0.0)

    ep = masked(e, positive)
    scp = masked(sc, positive)
    siq, scq = masked(si, paired), masked(sc, paired)
    columns: dict[str, np.ndarray] = {
        "present": np.ones(len(records)),
        "withheld": pd.to_numeric(records[f"withheld__{POSITIVE_ARM}"]).to_numpy(dtype=float),
        "nb": finite.astype(float),
        "be1": masked(e, finite),
        "be2": masked(e * e, finite),
        "np": positive.astype(float),
        "pe1": ep,
        "pe2": ep**2,
        "pe3": ep**3,
        "pe4": ep**4,
        "ps1": scp,
        "ps2": scp**2,
        "pse1": scp * ep,
        "pse2": scp * ep**2,
        "nq": paired.astype(float),
        "qi1": siq,
        "qi2": siq**2,
        "qc1": scq,
        "qc2": scq**2,
        "qic": siq * scq,
        "truth_sum": truth,
    }
    for arm in arms:
        shown = _shown_of(records, arm)
        half = records[f"half_width__{arm}"].to_numpy(dtype=float)
        columns[f"shown__{arm}"] = shown.astype(float)
        columns[f"hits__{arm}"] = records[f"covered__{arm}"].to_numpy(dtype=float)
        columns[f"rejections__{arm}"] = records[f"rejected__{arm}"].to_numpy(dtype=float)
        columns[f"half__{arm}"] = np.where(shown & np.isfinite(half), half, 0.0)
    replicate = records["replicate"].to_numpy()
    frame = pd.DataFrame(
        {"cell": records["cell"].to_numpy(), "block": np.where(replicate < audit, 0, 1)}
        | columns
        | {"truth_min": truth, "truth_max": truth}
    )
    sums = list(columns)
    grouped = frame.groupby(["cell", "block"], sort=True)
    # math.fsum: the correctly rounded sum of the cell's values, independent of their order.
    # A cell never spans shards (plan 5.7), so the record's sums are these.
    out = grouped[sums].agg(lambda values: math.fsum(values.to_numpy()))
    out["truth_min"] = grouped["truth_min"].min()
    out["truth_max"] = grouped["truth_max"].max()
    return out.reset_index()


def combine(frames: Iterable[pd.DataFrame], *, blocks: bool = True) -> pd.DataFrame:
    """The sum of moment frames per cell (and block, unless ``blocks`` is false).

    Sums in a fixed (sorted) order with :func:`math.fsum`, so the result does not depend on
    the order of the frames beyond the last bit.
    """
    joined = pd.concat(list(frames), ignore_index=True)
    keys = ["cell", "block"] if blocks else ["cell"]
    sums = [c for c in joined.columns if c not in ("cell", "block", "truth_min", "truth_max")]
    grouped = joined.groupby(keys, sort=True)
    out = grouped[sums].agg(lambda values: math.fsum(sorted(values)))
    out["truth_min"] = grouped["truth_min"].min()
    out["truth_max"] = grouped["truth_max"].max()
    return out.reset_index()


def from_rows(rows: pd.DataFrame, *, arms: Sequence[str], audit: int = 0) -> pd.DataFrame:
    """The moments of committed per-draw arm rows, for test 14 and the audit block's check."""
    return moments(wide(rows, arms=arms), arms=arms, audit=audit)


# --------------------------------------------------------------------------------- readings


@dataclasses.dataclass(frozen=True)
class Ratio:
    """A ratio with its log-scale delta-method interval."""

    ratio: float
    low: float
    high: float


def _log_interval(log_ratio: float, variance: float, n: float, level: float) -> Ratio:
    if not (n >= 2 and math.isfinite(log_ratio) and math.isfinite(variance) and variance >= 0):
        return Ratio(math.nan, math.nan, math.nan)
    z = float(norm.ppf(0.5 + level / 2.0))
    half = z * math.sqrt(variance / n)
    return Ratio(math.exp(log_ratio), math.exp(log_ratio - half), math.exp(log_ratio + half))


def se_ratio(row: Mapping[str, float], level: float) -> Ratio:
    r"""The positive's SE ratio :math:`\bar s_c/\mathrm{sd}(e)` on its shown set.

    Delta method on the log scale: with :math:`v` and :math:`m_4` the second and fourth central
    moments of :math:`e` and :math:`c = \mathrm{cov}(s_c, (e-\bar e)^2)`,
    :math:`n\,\mathrm{var}(\log r) = \sigma_s^2/\bar s^2 + (m_4/v^2 - 1)/4 - c/(\bar s v)`.
    The ratio itself uses the ``ddof=1`` spread, as the bootstrap's point does.
    """
    n = float(row["np"])
    if n < 2:
        return Ratio(math.nan, math.nan, math.nan)
    mean_e = row["pe1"] / n
    m2 = row["pe2"] / n - mean_e**2
    m4 = (
        row["pe4"] / n
        - 4 * mean_e * row["pe3"] / n
        + 6 * mean_e**2 * row["pe2"] / n
        - 3 * mean_e**4
    )
    mean_s = row["ps1"] / n
    var_s = row["ps2"] / n - mean_s**2
    # E[s (e - ē)^2] - E[s] m2
    cov = row["pse2"] / n - 2 * mean_e * row["pse1"] / n + mean_e**2 * mean_s - mean_s * m2
    if not (m2 > 0 and mean_s > 0):
        return Ratio(math.nan, math.nan, math.nan)
    sd = math.sqrt(m2 * n / (n - 1))
    variance = var_s / mean_s**2 + (m4 / m2**2 - 1) / 4 - cov / (mean_s * m2)
    return _log_interval(math.log(mean_s / sd), variance, n, level)


def paired_ratio(row: Mapping[str, float], level: float) -> Ratio:
    r"""The control's paired ratio :math:`\bar s_i/\bar s_c` on the draws both arms show."""
    n = float(row["nq"])
    if n < 2:
        return Ratio(math.nan, math.nan, math.nan)
    mi, mc = row["qi1"] / n, row["qc1"] / n
    vi, vc = row["qi2"] / n - mi**2, row["qc2"] / n - mc**2
    cic = row["qic"] / n - mi * mc
    if not (mi > 0 and mc > 0):
        return Ratio(math.nan, math.nan, math.nan)
    variance = vi / mi**2 + vc / mc**2 - 2 * cic / (mi * mc)
    return _log_interval(math.log(mi / mc), variance, n, level)


def bias_reading(row: Mapping[str, float], *, margin: float, level: float) -> dict[str, float]:
    """G2 from the bias set's sums: the mean error, its Student interval, the spread, and
    whether the interval lies inside ``margin`` spreads (the shared summary's own rule)."""
    n = float(row["nb"])
    if n < 2:
        return {
            "bias": math.nan,
            "bias_ci_lower": math.nan,
            "bias_ci_upper": math.nan,
            "empirical_se": math.nan,
            "bias_equivalent": False,
        }
    mean = row["be1"] / n
    variance = max(row["be2"] - n * mean**2, 0.0) / (n - 1)
    sd = math.sqrt(variance)
    interval = student_interval_from(mean, sd, int(n), level)
    return {
        "bias": mean,
        "bias_ci_lower": interval[0],
        "bias_ci_upper": interval[1],
        "empirical_se": sd,
        "bias_margin": margin * sd,
        "standardized_bias": mean / sd if sd > 0 else math.nan,
        "bias_equivalent": bool(-margin * sd <= interval[0] and interval[1] <= margin * sd),
    }


def student_interval_from(mean: float, sd: float, n: int, level: float) -> tuple[float, float]:
    """:func:`~tests.studies.evidence.inference.student_interval` from a mean and a spread."""
    from scipy.stats import t

    half = float(t.ppf(0.5 + level / 2.0, n - 1) * sd / math.sqrt(n))
    return mean - half, mean + half


def coverage_reading(hits: float, requested: int, level: float) -> tuple[float, float, float]:
    """All-draw coverage (lost and withheld draws are misses) with its exact interval."""
    interval = clopper_pearson(round(hits), int(requested), confidence_level=level)
    return hits / requested, interval.low, interval.high


__all__ = [
    "CONTROL_ARM",
    "POSITIVE_ARM",
    "Ratio",
    "arm_columns",
    "bias_reading",
    "block_of",
    "combine",
    "coverage_reading",
    "from_rows",
    "moments",
    "paired_ratio",
    "se_ratio",
    "student_interval",
    "student_interval_from",
    "wide",
]
