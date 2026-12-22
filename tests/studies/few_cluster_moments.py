r"""Cell moments: the committed cross-check of the X54 (l) few-cluster studies (plan 5.7, rev 6.1).

S-l1 has about 22,500 estimate cells at 8,000 draws, about a billion per-draw arm rows, which
cannot be committed. Each shard takes whole draw keys and runs the registered summary on complete
rows; it also writes these moments, per estimate cell and block (block 0 holds the audit
replicates), which the fast suite reads to recompute G1 and G2 exactly and to check the committed
ratio ends against the delta method (test 17).

One estimate cell is one ``(configuration, option, estimand, law, count)``; its arms share the
point, so one moment row carries every arm. With :math:`e = \hat\psi - \psi` (against each
draw's truth), :math:`s_c` the cluster SE (the positive ``t_reference`` arm) and :math:`s_i` the
IID SE (the ``iid_t_control`` arm) of the same fit:

- *counts*: ``present`` (kept draws), ``withheld``, ``nonfinite`` (kept draws with a non-finite
  estimate, which fail G2 as the shared summary does), and per arm ``shown__<arm>``,
  ``hits__<arm>``, ``rejections__<arm>`` and the shown half-width sum ``half__<arm>``;
- *kept set*: ``nb``, ``be1``, ``be2``, ``emin``, ``emax``, ``psi_sum``, ``truth_sum``,
  ``truth_min``, ``truth_max``;
- *positive shown set*: ``np``, ``pe1`` to ``pe4``, ``ps1``, ``ps2``, ``pse1``
  (:math:`\sum s_c e`), ``pse2`` (:math:`\sum s_c e^2`), ``scmin``, ``scmax``, and ``pd1`` to
  ``pd4``, the powers of :math:`s_c - c` with :math:`c` the cell's ``shift`` (the mean of its
  shown :math:`s_c` over block 0, or over every draw when block 0 has none);
- *paired set*: ``nq``, ``qi1``, ``qi2``, ``qc1``, ``qc2``, ``qic``, ``sitmax``;
- *checksum*: ``rid1`` and ``rid2``, the sums of the kept replicate ids and their squares.

A lost draw (the fit raised) adds nothing; the summary's requested draws count it as a miss.
Every sum is :func:`math.fsum` over the cell's values, correctly rounded and independent of their
order; a cell never spans shards.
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
    replicate = records["replicate"].to_numpy()
    block = np.where(replicate < audit, 0, 1)
    cell = records["cell"].to_numpy()
    # The cell's shift for the SE powers: the mean shown s_c over block 0, else over all.
    shown_sc = pd.Series(np.where(positive, sc, np.nan))
    early = shown_sc.where(block == 0)
    shift = early.groupby(cell).transform("mean")
    shift = shift.fillna(shown_sc.groupby(cell).transform("mean")).fillna(0.0).to_numpy()

    def masked(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
        return np.where(mask, values, 0.0)

    ep = masked(e, positive)
    scp = masked(sc, positive)
    dp = masked(sc - shift, positive)
    siq, scq = masked(si, paired), masked(sc, paired)
    columns: dict[str, np.ndarray] = {
        "present": np.ones(len(records)),
        "withheld": pd.to_numeric(records[f"withheld__{POSITIVE_ARM}"]).to_numpy(dtype=float),
        "nonfinite": (~finite).astype(float),
        "nb": finite.astype(float),
        "be1": masked(e, finite),
        "be2": masked(e * e, finite),
        "psi_sum": masked(psi, finite),
        "truth_sum": truth,
        "np": positive.astype(float),
        "pe1": ep,
        "pe2": ep**2,
        "pe3": ep**3,
        "pe4": ep**4,
        "ps1": scp,
        "ps2": scp**2,
        "pse1": scp * ep,
        "pse2": scp * ep**2,
        "pd1": dp,
        "pd2": dp**2,
        "pd3": dp**3,
        "pd4": dp**4,
        "nq": paired.astype(float),
        "qi1": siq,
        "qi2": siq**2,
        "qc1": scq,
        "qc2": scq**2,
        "qic": siq * scq,
        "rid1": replicate.astype(float),
        "rid2": replicate.astype(float) ** 2,
    }
    for arm in arms:
        shown = _shown_of(records, arm)
        half = records[f"half_width__{arm}"].to_numpy(dtype=float)
        columns[f"shown__{arm}"] = shown.astype(float)
        columns[f"hits__{arm}"] = records[f"covered__{arm}"].to_numpy(dtype=float)
        columns[f"rejections__{arm}"] = records[f"rejected__{arm}"].to_numpy(dtype=float)
        columns[f"half__{arm}"] = np.where(shown & np.isfinite(half), half, 0.0)
    extremes = {
        "emin": np.where(finite, e, np.inf),
        "emax": np.where(finite, e, -np.inf),
        "truth_min": truth,
        "truth_max": truth,
        "scmin": np.where(positive, sc, np.inf),
        "scmax": np.where(positive, sc, -np.inf),
        "sitmax": np.where(_shown_of(records, CONTROL_ARM), si, -np.inf),
    }
    frame = pd.DataFrame({"cell": cell, "block": block} | columns | extremes | {"shift": shift})
    grouped = frame.groupby(["cell", "block"], sort=True)
    out = grouped[list(columns)].agg(lambda values: math.fsum(values.to_numpy()))
    for name in extremes:
        out[name] = grouped[name].min() if name.endswith("min") else grouped[name].max()
    out["shift"] = grouped["shift"].first()
    return out.reset_index()


#: The extremum columns, which combine by min or max, and the per-cell shift.
EXTREMA: Final[tuple[str, ...]] = (
    "emin",
    "emax",
    "truth_min",
    "truth_max",
    "scmin",
    "scmax",
    "sitmax",
    "shift",
)


def combine(frames: Iterable[pd.DataFrame], *, blocks: bool = True) -> pd.DataFrame:
    """The moments of a cell's blocks summed (unless ``blocks``): sums by :func:`math.fsum`,
    extrema by min or max, the shift kept (it is per cell)."""
    joined = pd.concat(list(frames), ignore_index=True)
    keys = ["cell", "block"] if blocks else ["cell"]
    sums = [c for c in joined.columns if c not in ("cell", "block", *EXTREMA)]
    grouped = joined.groupby(keys, sort=True)
    out = grouped[sums].agg(lambda values: math.fsum(values.to_numpy()))
    for name in EXTREMA:
        if name in joined:
            if name == "shift":
                out[name] = grouped[name].first()
            elif name.endswith("min"):
                out[name] = grouped[name].min()
            else:
                out[name] = grouped[name].max()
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
    return Ratio(math.exp(log_ratio), _exp(log_ratio - half), _exp(log_ratio + half))


def _exp(value: float) -> float:
    """``math.exp``, infinite past the largest float: one kept draw with every lost one imputed at
    its error has a spread of rounding noise, so its ratio's interval can be that wide."""
    try:
        return math.exp(value)
    except OverflowError:
        return math.inf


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
