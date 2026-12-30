r"""Sequential looks for the X54 (l) S-l2 and S-l3 property runs (plan rev 7.3, 5.8; test 18).

A *fit configuration* (one family, mechanism, design, size law and count, and on S-l3 one link)
runs look by look at :data:`LOOKS` replicates and stops once every gated cell it feeds is
decided. A cell is one estimate cell of the configuration; its moments row
(:mod:`tests.studies.few_cluster_moments`) carries every arm. Its gated *components* are

- ``G1``: all-draw coverage of the positive arm against 0.90 (lost and withheld draws are
  misses), the exact Clopper-Pearson bound at the look's level;
- ``G2-`` and ``G2+``: the two one-sided halves of the bias equivalence against 0.25 of the
  spread, the normal bound of the bias SE;
- ``C1``: the control's paired IID-to-cluster SE ratio against 0.80, on licensed laws only;
- ``C2``: the positive's shown-only SE ratio against 1.20.

The two ratio clauses read the normal bound on the log ratio with the moments' delta-method SE
(:func:`~tests.studies.few_cluster_moments.se_ratio`, :func:`~...paired_ratio`) at every look.

The *availability* of a cell, its share of lost draws against 0.01, is read beside them.

At looks 1 to 4 a cell passes when every component's one-sided bound at :data:`Z_INTERIM` clears
its threshold, with the lost draws imputed over their unfavourable candidates, and the exact upper
bound of its lost share at the same level is at most 0.01. A cell with heavy-tailed standard
errors (:data:`HEAVY_KURTOSIS` on its own draws, or flagged by the pilot) passes at the final
look only: an early look can miss the rare draws that decide its ratios. From the 3,000 look a
cell fails when any component's bound at :data:`Z_FAIL` lies wholly on the failing side, or when
the exact lower bound of its lost share exceeds 0.01. The final look takes the registered
allowance, ``floor(0.01 n)`` lost draws, as a fixed-R study does. At the final look the pass level is :data:`Z_FINAL`, set so that a component's total
pass probability at its threshold over the five looks is 0.005 (:func:`final_z`), and a cell
that does not pass is red. A cell's verdict is the one decided at its first deciding look.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence
from typing import Final

import numpy as np
from scipy.signal import fftconvolve
from scipy.stats import norm

from tests.studies import few_cluster_moments as fm
from tests.studies.evidence.inference import clopper_pearson

#: The looks, in replicates of the configuration, each a multiple of the 200-draw checkpoint.
LOOKS: Final[tuple[int, ...]] = (1_000, 2_000, 3_000, 5_000, 8_000)
#: The first look at which a cell can fail (guide/studies.md "Coverage readings").
FIRST_FAIL_LOOK: Final[int] = 3_000
#: The one-sided pass bound at looks 1 to 4 (level 0.00005).
Z_INTERIM: Final[float] = 3.89
#: The one-sided fail bound from the 3,000 look on (level 0.0005).
Z_FAIL: Final[float] = 3.29
#: The final look's pass bound, :func:`final_z` pinned (test 18 (a)).
Z_FINAL: Final[float] = 2.584
#: The registered pass error of one component at its threshold.
PASS_ERROR: Final[float] = 0.005
#: The registered lost-fit allowance, a share of the look's requested draws.
LOST_SHARE: Final[float] = 0.01

#: The SE sample kurtosis above which a cell's ratio readings are heavy-tailed (plan 5.7).
HEAVY_KURTOSIS: Final[float] = 20.0

COVERAGE_FLOOR: Final[float] = 0.90
BIAS_MARGIN: Final[float] = 0.25
IID_CEILING: Final[float] = 0.80
SE_CEILING: Final[float] = 1.20

PASS: Final = "pass"
FAIL: Final = "fail"
OPEN: Final = "open"

#: The gated components, in reading order.
COMPONENTS: Final[tuple[str, ...]] = ("G1", "G2-", "G2+", "C1", "C2")


# ------------------------------------------------------------------------------ boundaries


def pass_probability(
    final: float, *, drift: float = 0.0, interim: bool = True, step: float = 0.001
) -> float:
    r"""One component's probability of a pass over the five looks, at its threshold by default.

    ``drift`` is the distance past the threshold in per-draw standard deviations, times
    :math:`\sqrt{1000}`. ``interim=False`` drops the interim passes: the probability of never
    crossing the fail boundary and clearing the final bound. A cell whose components each do
    that passes whatever its interim looks read, so one minus the sum of the components'
    complements bounds a cell's pass probability from below, their dependence included.

    At the threshold the component's standardized statistic is Brownian in information:
    :math:`Z_k = S_k/\sqrt{n_k}` with independent Gaussian increments of variance
    :math:`n_{k+1} - n_k`. A pass at looks 1 to 4 is :math:`Z_k \ge` :data:`Z_INTERIM`, a fail
    from the 3,000 look is :math:`Z_k \le -`:data:`Z_FAIL`, and a pass at the last look is
    :math:`Z_5 \ge` ``final``. The density of the continuing paths is carried on a grid of
    ``step`` in :math:`S` (in units of :math:`\sqrt{1000}` draws) by convolution.
    """
    units = [n / LOOKS[0] for n in LOOKS]
    reach = 9.0 * math.sqrt(units[-1]) + abs(drift) * units[-1]
    grid = np.arange(-reach, reach + step / 2, step)
    density = norm.pdf(grid, loc=drift, scale=math.sqrt(units[0])) * step
    total = 0.0
    for k, n in enumerate(units):
        z = grid / math.sqrt(n)
        if k == len(units) - 1:
            return total + float(density[z >= final].sum())
        if interim:
            total += float(density[z >= Z_INTERIM].sum())
            density = np.where(z >= Z_INTERIM, 0.0, density)
        if LOOKS[k] >= FIRST_FAIL_LOOK:
            density = np.where(z <= -Z_FAIL, 0.0, density)
        gap = units[k + 1] - n
        spread, mean = math.sqrt(gap), drift * gap
        half = math.ceil((8 * spread + abs(mean)) / step)
        kernel = norm.pdf(np.arange(-half, half + 1) * step, loc=mean, scale=spread) * step
        density = fftconvolve(density, kernel, mode="same")
    raise AssertionError("unreachable")  # pragma: no cover


def final_z(*, step: float = 0.001) -> float:
    """The final look's bound that holds the pass error at :data:`PASS_ERROR` (bisection)."""
    low, high = 2.3, 3.0
    for _ in range(40):
        mid = (low + high) / 2
        if pass_probability(mid, step=step) > PASS_ERROR:
            low = mid
        else:
            high = mid
    return (low + high) / 2


def cell_pass_bound(drifts: Sequence[float], *, step: float = 0.002) -> float:
    """A lower bound on one cell's pass probability from its components' ``drifts``
    (:func:`pass_probability`, ``interim=False``; Bonferroni over the components)."""
    misses = sum(
        max(1.0 - pass_probability(Z_FINAL, drift=d, interim=False, step=step), 0.0) for d in drifts
    )
    return max(1.0 - misses, 0.0)


def _level(z: float) -> float:
    """The one-sided level of a bound ``z``."""
    return float(norm.sf(z))


# ------------------------------------------------------------------------------ components


@dataclasses.dataclass(frozen=True)
class Bound:
    """One component's one-sided bound at a look: the bound toward a pass, toward a fail, and
    the point."""

    point: float
    toward_pass: float
    toward_fail: float


def _with_points(
    row: Mapping[str, float], k: int, e: float, sc: float, si: float
) -> dict[str, float]:
    """``row``'s sums with ``k`` imputed draws at error ``e``, cluster SE ``sc`` and IID SE ``si``,
    each shown in both arms (an imputed draw is the unfavourable candidate, never withheld)."""
    out = dict(row)
    if k == 0:
        return out
    d = sc - float(row.get("shift", 0.0))
    for name, value in (
        ("nb", 1.0),
        ("be1", e),
        ("be2", e * e),
        ("np", 1.0),
        ("pe1", e),
        ("pe2", e**2),
        ("pe3", e**3),
        ("pe4", e**4),
        ("ps1", sc),
        ("ps2", sc**2),
        ("pse1", sc * e),
        ("pse2", sc * e**2),
        ("pd1", d),
        ("pd2", d**2),
        ("pd3", d**3),
        ("pd4", d**4),
        ("nq", 1.0),
        ("qi1", si),
        ("qi2", si**2),
        ("qc1", sc),
        ("qc2", sc**2),
        ("qic", si * sc),
    ):
        out[name] = float(row.get(name, 0.0)) + k * value
    return out


def _two_sided(z: float) -> float:
    return 1.0 - 2.0 * _level(z)


def coverage_bound(row: Mapping[str, float], requested: int, z: float) -> Bound:
    """G1: the positive's all-draw coverage and its exact one-sided ends at ``z``."""
    hits = float(row[f"hits__{fm.POSITIVE_ARM}"])
    interval = clopper_pearson(round(hits), int(requested), confidence_level=_two_sided(z))
    return Bound(hits / requested, interval.low, interval.high)


def bias_bounds(
    row: Mapping[str, float], z: float, *, scale: float | None = None
) -> tuple[Bound, Bound]:
    """G2's halves as standardized bias: ``(lower half, upper half)``. The lower half passes
    when the lower bound of the bias exceeds ``-margin``, the upper half when its upper bound is
    below ``+margin``; both are returned on the scale of the spread (``scale``, the complete-case
    spread, held fixed under imputation)."""
    n = float(row["nb"])
    if n < 2:
        nan = Bound(math.nan, math.nan, math.nan)
        return nan, nan
    mean = row["be1"] / n
    sd = math.sqrt(max(row["be2"] - n * mean**2, 0.0) / (n - 1))
    scale = sd if scale is None else scale
    if not scale > 0:
        nan = Bound(math.nan, math.nan, math.nan)
        return nan, nan
    half = z * sd / math.sqrt(n)
    point = mean / scale
    lower = Bound(point, (mean - half) / scale, (mean + half) / scale)
    upper = Bound(point, (mean + half) / scale, (mean - half) / scale)
    return lower, upper


def ratio_bound(row: Mapping[str, float], z: float, *, paired: bool) -> Bound:
    """C1 (``paired``) or C2: the ratio with its log-scale delta-method ends at ``z``; both
    pass below their ceilings, so the pass end is the upper one."""
    reading = (fm.paired_ratio if paired else fm.se_ratio)(row, _two_sided(z))
    return Bound(reading.ratio, reading.high, reading.low)


def _clears(component: str, value: float) -> bool:
    """Whether ``value`` (a bound) lies on the passing side of ``component``'s threshold."""
    if not math.isfinite(value):
        return False
    if component == "G1":
        return value >= COVERAGE_FLOOR
    if component == "G2-":
        return value >= -BIAS_MARGIN
    if component == "G2+":
        return value <= BIAS_MARGIN
    if component == "C1":
        return value < IID_CEILING
    return value <= SE_CEILING


def _fails(component: str, value: float) -> bool:
    """Whether a bound toward a fail lies wholly on the failing side of the threshold."""
    if not math.isfinite(value):
        return False
    return not _clears(component, value)


def component_bounds(
    row: Mapping[str, float], requested: int, z: float, components: Sequence[str]
) -> dict[str, Bound]:
    """Every listed component's bound at ``z`` on one moments row (complete case)."""
    out: dict[str, Bound] = {}
    lower, upper = bias_bounds(row, z)
    for component in components:
        if component == "G1":
            out[component] = coverage_bound(row, requested, z)
        elif component == "G2-":
            out[component] = lower
        elif component == "G2+":
            out[component] = upper
        else:
            out[component] = ratio_bound(row, z, paired=component == "C1")
    return out


def imputed_bounds(
    row: Mapping[str, float], requested: int, lost: int, z: float, components: Sequence[str]
) -> dict[str, float]:
    """Every component's least favourable bound toward a pass at ``z``, over the candidate values
    of the ``lost`` draws (``failures.py``): G1 counts them as misses (the requested
    denominator); G2 takes every split between the surviving least and greatest error with the
    spread held at its complete-case value; the ratios take every vertex of the surviving error
    and SE ranges (with the mean error). A component with a candidate that has no finite bound
    reads ``nan``, which clears nothing."""
    n = float(row["nb"])
    mean = row["be1"] / n if n > 0 else math.nan
    sd = math.sqrt(max(row["be2"] - n * mean**2, 0.0) / (n - 1)) if n > 1 else math.nan
    emin, emax = float(row.get("emin", math.nan)), float(row.get("emax", math.nan))
    if lost and not (math.isfinite(emin) and math.isfinite(emax)):
        return dict.fromkeys(components, math.nan)
    values: dict[str, list[float]] = {component: [] for component in components}
    if "G1" in components:
        values["G1"].append(coverage_bound(row, requested, z).toward_pass)
    for j in range(lost + 1):
        split = dict(row)
        split["nb"] = n + lost
        split["be1"] = float(row["be1"]) + j * emin + (lost - j) * emax if lost else row["be1"]
        split["be2"] = (
            float(row["be2"]) + j * emin**2 + (lost - j) * emax**2 if lost else row["be2"]
        )
        for component, bound in zip(("G2-", "G2+"), bias_bounds(split, z, scale=sd), strict=True):
            if component in components:
                values[component].append(bound.toward_pass)
    ratios = [c for c in ("C1", "C2") if c in components]
    if ratios:
        scmin, scmax = float(row.get("scmin", math.nan)), float(row.get("scmax", math.nan))
        simax = float(row.get("sitmax", math.nan))
        vertices = [(0.0, 0.0, 0.0)]
        if lost:
            vertices = [(e, sc, simax) for e in (emin, emax, mean) for sc in (scmin, scmax)]
        for e, sc, si in vertices:
            readable = not lost or all(math.isfinite(v) for v in (e, sc, si))
            imputed = _with_points(row, lost, e, sc, si) if readable else row
            for component in ratios:
                bound = ratio_bound(imputed, z, paired=component == "C1").toward_pass
                values[component].append(bound if readable else math.nan)
    # G1 and the lower half pass from above, the others from below.
    return {
        component: (min if component in ("G1", "G2-") else max)(own)
        if all(math.isfinite(v) for v in own)
        else math.nan
        for component, own in values.items()
    }


def imputed_pass(
    row: Mapping[str, float], requested: int, lost: int, z: float, components: Sequence[str]
) -> dict[str, bool]:
    """Every component's pass at ``z`` with the ``lost`` draws imputed: whether it passes at
    every unfavourable candidate, its least favourable one (:func:`imputed_bounds`)."""
    bounds = imputed_bounds(row, requested, lost, z, components)
    return {component: _clears(component, value) for component, value in bounds.items()}


# --------------------------------------------------------------------------------- decision


@dataclasses.dataclass(frozen=True)
class Decision:
    """One cell's reading at one look."""

    decision: str
    look: int
    lost: int
    allowance: int
    statistics: dict[str, float]


def allowance(requested: int) -> int:
    """The lost-fit allowance at ``requested`` draws."""
    return math.floor(LOST_SHARE * requested + 1e-9)


def lost_bounds(lost: int, requested: int) -> tuple[float, float]:
    """The lost share's exact one-sided ends: the lower at :data:`Z_FAIL`, the upper at
    :data:`Z_INTERIM`. No loss in 1,000 draws is the most a 1,000 look can clear."""
    low = clopper_pearson(int(lost), int(requested), confidence_level=_two_sided(Z_FAIL)).low
    high = clopper_pearson(int(lost), int(requested), confidence_level=_two_sided(Z_INTERIM)).high
    return low, high


def se_kurtosis(row: Mapping[str, float]) -> float:
    """The sample kurtosis of the positive arm's shown SEs, off the shifted power sums
    (``nan`` with no spread)."""
    n = float(row["np"])
    if n < 2:
        return math.nan
    d1, d2, d3, d4 = (float(row[f"pd{k}"]) / n for k in range(1, 5))
    m2 = d2 - d1**2
    # A spread at the rounding of the sums is a constant SE.
    if not m2 > 1e-12 * max(d2, (float(row["ps1"]) / n) ** 2):
        return math.nan
    return (d4 - 4 * d1 * d3 + 6 * d1**2 * d2 - 3 * d1**4) / m2**2


def heavy_tailed(row: Mapping[str, float]) -> bool:
    """Whether the cell's own draws read heavy-tailed SEs."""
    return se_kurtosis(row) > HEAVY_KURTOSIS


def components_of(*, licensed: bool) -> tuple[str, ...]:
    """The gated components of a cell: C1 gates on a licensed law only (reported otherwise)."""
    return tuple(c for c in COMPONENTS if licensed or c != "C1")


def decide(
    row: Mapping[str, float],
    *,
    look: int,
    lost: int,
    licensed: bool,
    heavy: bool = False,
    final: bool | None = None,
    components: Sequence[str] | None = None,
) -> Decision:
    """One cell's decision at ``look`` from its cumulative moments ``row`` and its ``lost``
    draws (requested is the look's count; lost draws add nothing to the moments). ``heavy`` is
    the pilot's flag of heavy-tailed SEs. ``final``
    defaults to ``look`` being the last of :data:`LOOKS`. ``components`` reads the decision of
    part of the cell, one arm's row; it defaults to every gated component."""
    components = components_of(licensed=licensed) if components is None else tuple(components)
    final = look == LOOKS[-1] if final is None else final
    z_pass = Z_FINAL if final else Z_INTERIM
    bounds = component_bounds(row, look, z_pass, COMPONENTS)
    stats: dict[str, float] = {}
    for name, bound in bounds.items():
        stats[f"{name}_point"] = bound.point
        stats[f"{name}_pass_bound"] = bound.toward_pass
    allowed = allowance(look)
    # A non-finite estimate fails G2, as in the shared summary.
    finite = float(row.get("nonfinite", 0.0)) == 0
    lost_low, lost_high = lost_bounds(lost, look)
    stats |= {"lost_fail_bound": lost_low, "lost_pass_bound": lost_high}
    stats["se_kurtosis"] = se_kurtosis(row)
    if final:
        within = finite and lost <= allowed
    else:
        within = finite and lost_high <= LOST_SHARE and not (heavy or heavy_tailed(row))
    passes = within and all(imputed_pass(row, look, lost, z_pass, components).values())
    if passes:
        return Decision(PASS, look, lost, allowed, stats)
    if final:
        return Decision(FAIL, look, lost, allowed, stats)
    if look >= FIRST_FAIL_LOOK:
        fail_bounds = component_bounds(row, look, Z_FAIL, components)
        for name, bound in fail_bounds.items():
            stats[f"{name}_fail_bound"] = bound.toward_fail
        if (
            not finite
            or lost_low > LOST_SHARE
            or any(_fails(c, b.toward_fail) for c, b in fail_bounds.items())
        ):
            return Decision(FAIL, look, lost, allowed, stats)
    return Decision(OPEN, look, lost, allowed, stats)


def locked(decisions: Sequence[Decision]) -> Decision | None:
    """A cell's verdict: its first deciding look's (the lock), or ``None`` while open."""
    for decision in decisions:
        if decision.decision != OPEN:
            return decision
    return None


def configuration_open(verdicts: Mapping[str, Decision | None]) -> bool:
    """A configuration continues while any of its gated cells is undecided."""
    return any(v is None for v in verdicts.values())


__all__ = [
    "COMPONENTS",
    "FAIL",
    "HEAVY_KURTOSIS",
    "LOOKS",
    "OPEN",
    "PASS",
    "Z_FAIL",
    "Z_FINAL",
    "Z_INTERIM",
    "Decision",
    "allowance",
    "cell_pass_bound",
    "component_bounds",
    "components_of",
    "configuration_open",
    "decide",
    "final_z",
    "heavy_tailed",
    "imputed_bounds",
    "imputed_pass",
    "locked",
    "lost_bounds",
    "pass_probability",
    "se_kurtosis",
]
