r"""Evidence for clustered SNMM intervals that a few clusters decide (``snmm-clustered-thin``, X318).

The subject is the reported interval of :class:`~cleverly.longitudinal.StructuralNestedMean` with
``id=``. Each estimate reads a Student t at the degrees of freedom of the clusters that decide it
(:func:`cleverly.inference.cluster.deciding_clusters_df`), where fewer than 40 do. The study asks
whether the 95% interval of an estimate that five or six clusters decide covers 0.95, with a gate
narrow enough that the fit-wide reference, which covers about 0.90 there, fails it.

**Laws.** Cluster ``g`` has ``P(W = 1)`` of 0.3 or 0.7 with equal chance. ``A1`` is Bernoulli
``0.3 + 0.4 W``, ``L2 = 0.5 W + 0.5 A1 + N(0, 1)``, and ``A2`` is Bernoulli 0.5 where ``A1 = 0``.
Where ``A1 = 1`` it is Bernoulli 0.5 in a dense cell, and in a thin cell it takes one level except in
the thin rows, which are drawn among the rows with ``A1 = 1`` after ``W``, ``A1`` and ``L2``. The
outcome is ``W + 0.8 L2 + A1 + (0.4 + 0.6 A1) A2 + u_g + e``. The thin rows never depend on the
noise, so the truths are exact.

============  ===============================  =========================================  =======
cell          clusters, SD of ``u_g``          thin rows                                  kept
============  ===============================  =========================================  =======
``spread0``   250 of 8, 0.5                    A2 = 0, six or more, scattered             60,000
``spread1``   250 of 8, 0.5                    A2 = 1, six or more, scattered             60,000
``sizes``     50 of 24 and 100 of 8, 0.5       A2 = 0, six or more, scattered             60,000
``packed``    200 of 10, 1                     A2 = 0, in four clusters (4, 2, 2, 2)      60,000
``dense``     50 of 24 and 100 of 8, 0.5       none                                       20,000
``dense40``   40 of 50, 0.5                    none                                       160,000
``uneven``    200 of 10, 1                     A2 = 0, in five clusters (6, 2, 2, 2, 1)   10,000
``mid``       250 of 8, 0.5                    A2 = 0, 20 rows, scattered                 10,000
``few``       30 of 40, 0.5                    A2 = 0, 10 rows, scattered                 10,000
``weighted``  as ``spread0``                   as ``spread0``, lognormal weights          10,000
``skewed``    as ``spread0``                   as ``spread0``, centred exponential noise  10,000
============  ===============================  =========================================  =======

"Six or more" is Binomial(2,000, 0.000514) given at least six. A packed cell reads its clusters in
random order and gives each count to the next cluster that holds as many rows with ``A1 = 1``.

**Fits.** One split of five folds, a Gaussian outcome and ``GLM`` nuisances, which are correct at both
nodes. A *kept fit* returns and shows every interval. Replicate ``r`` of a cell draws attempts
``0, 1, ...`` from its own stream until one is kept, so coverage is conditional on that event, and
``attempts.csv`` publishes what it leaves out. About half the attempts of ``spread1`` refuse, because
the treatment ``GLM`` of a fold separates when a level is that rare. That refusal reads treatments and
histories only.

**Gates** (:func:`gate_table`, published as ``gates.csv``), fixed in the plan.

* *coverage*: the exact 99% interval lies inside :data:`COVERAGE_BANDS`, [0.94, 0.97] for the thin
  estimates and [0.935, 0.965] for the four targets of ``dense`` and ``dense40``.
* *se_ratio*: the 99% bootstrap interval of the root-mean-square SE over the SD of the estimate lies
  inside :data:`SE_RATIO_BAND`, for the same estimates.
* *control*: on the same fits the fit-wide reference fails the coverage gate of each thin estimate,
  with its interval wholly below 0.95 and its coverage below the shipped one.
* *moment*: the same on ``packed`` for a t at the moment-matched degrees of freedom of the cluster
  totals, with a floor of 5. The study can then tell the shipped count from the obvious alternative.
* *width*: each gated dense interval is on average less than 0.5% wider than at the fit-wide
  reference.
* *withheld*: at most :data:`WITHHELD_LIMIT` of a gated cell's attempts are withheld, or refuse for
  a reason no entry names.

Everything else is reported with no verdict. ``references.csv`` publishes, for each estimate, the
count of clusters that decide it, the share of fits below 3.8, the share that reads a t, and the share
of fits that lose their simultaneous band because one of their estimates reads a t.

**Size.** An interval that covers 0.945 passes one thin gate with probability 0.996 and one that covers
0.92 with probability below 1e-100. At the values of the excluded pilots every gate and the primary phase
pass together with probability above 0.99, with the modifier of ``dense40`` or without it
(``tests/unit/test_snmm_clustered_thin_design.py``). That estimate sets the size of its cell. It has
39.99 deciding clusters, which round to the switch at 40, so it reads the normal reference and covers
about 0.939. The library read the same interval before this rule, and the switch belongs to every clustered
estimate, so the gate keeps its band and the cell takes 160,000 fits. At 60,000 the gate would pass
with probability 0.95.

**Red reading,** declared before the run. Thin coverage red with a green SE ratio points at the degrees
of freedom. ``packed`` alone points at the within-cluster correlation of the thin rows. A red SE ratio
points at the leverage correction under correlation, which this rule does not change. The level of
(1, 1) alone points at the own term of a level, which the correction leaves out. A red width means the
count reads thin noise in an estimate that does not rest on it. ``dense40`` points at the switch at 40,
and for its modifier at the normal reference it reads there. A control that passes means the study
cannot see the defect. No red gate moves a band, a size, a law or a seed.
"""

from __future__ import annotations

import dataclasses
import functools
import math
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import pandas as pd
from scipy.stats import binom

from cleverly.exceptions import CleverlyError
from cleverly.inference.influence import satterthwaite_df
from cleverly.longitudinal import StructuralNestedMean
from cleverly.longitudinal.estimator import _cluster_reference
from tests.parallel import STUDY_JOBS
from tests.studies import snmm_cell_floor as floor
from tests.studies import snmm_near_floor as near
from tests.studies.evidence import replication
from tests.studies.evidence.inference import Interval, clopper_pearson
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS, reported_inference, reported_pvalue
from tests.studies.evidence.seeds import draw_replicate, replicate_seed, stream_seed

SEED: Final[int] = 2026122331
RESAMPLING_SEED: Final[int] = 2026122332
#: The root of the property draws; :func:`sample_rng` spawns every attempt from it.
PROPERTY_SEED: Final[int] = 2026122333
#: The root of a smoke's property draws, so a smoke never draws a declared sample.
SMOKE_SEED: Final[int] = 2026122334
#: The root of the sizing pilot, which is no part of the evidence.
PILOT_SEED: Final[int] = 2026122335

SUBJECT: Final[str] = "cleverly-snmm-clustered-thin"
FAMILY: Final[str] = "clustered_thin_calibration"
N_FOLDS: Final[int] = 5

# ---- the laws ------------------------------------------------------------------------------------

#: The least thin rows of a scattered cell, and the chance that a row is one before conditioning.
LEAST_ROWS: Final[int] = 6
THIN_MASS: Final[float] = 0.000514
#: The SD of the log weights.
LOG_WEIGHT_SD: Final[float] = 0.5

ESTIMATES: Final[Mapping[str, str]] = {
    "first": "blip[A1:1:intercept]",
    "second": "blip[A2:1:intercept]",
    "modifier": "blip[A2:1:A1]",
    "contrast": "ate_regimen[a vs n]",
    "level_n": "ey_reference",
    "level_a": "ey_regimen[a]",
}
TARGETS: Final[tuple[str, ...]] = ("first", "second", "modifier", "contrast")
#: E[W] = 1/2, so the level under (0, 0) is 1/2 + 0.8/4 and under (1, 1) it adds 2.4.
TRUTHS: Final[Mapping[str, float]] = {
    "first": 1.4,
    "second": 0.4,
    "modifier": 0.6,
    "contrast": 2.4,
    "level_n": 0.7,
    "level_a": 3.1,
}

EIGHTS: Final[tuple[int, ...]] = (8,) * 250
TENS: Final[tuple[int, ...]] = (10,) * 200
UNEQUAL: Final[tuple[int, ...]] = (24,) * 50 + (8,) * 100


@dataclass(frozen=True)
class Cell:
    """One fit set.

    Parameters
    ----------
    name : str
        The cell.
    kind : {"thin", "dense", "reported"}
        What the cell is for.
    code : int
        Its seed key.
    kept : int
        Its kept fits.
    sizes : tuple of int
        Rows of each cluster.
    shared : float
        The SD of the clusters' shared outcome term.
    rare : int or None
        The level of A2 that the thin rows take where A1 = 1, ``None`` for a dense law.
    thin : tuple of int, int or None
        The thin rows: the counts of a packed cell's clusters, one fixed count to scatter, or
        ``None`` for the conditioned binomial count.
    gated : tuple of str
        The estimates whose coverage and SE ratio are gated.
    widths : tuple of str
        The estimates whose width is gated against the fit-wide reference.
    moment : bool
        Whether the gated estimates are also read at the moment degrees of freedom.
    weighted, skewed : bool
        Whether the rows carry lognormal weights, and the outcome centred exponential noise.
    """

    name: str
    kind: str
    code: int
    kept: int
    sizes: tuple[int, ...]
    shared: float = 0.5
    rare: int | None = 0
    thin: tuple[int, ...] | int | None = None
    gated: tuple[str, ...] = ()
    widths: tuple[str, ...] = ()
    moment: bool = False
    weighted: bool = False
    skewed: bool = False

    @property
    def n(self) -> int:
        """Rows of one sample."""
        return sum(self.sizes)

    def replicates(self, estimate: str) -> int:
        """Kept fits that report ``estimate``: an ungated one reads the first :data:`REPORTED`."""
        return self.kept if estimate in self.gated else min(self.kept, REPORTED)


THIN_KEPT: Final[int] = 60_000
#: The modifier of ``dense40`` covers about 0.939, near the edge of its band.
SWITCH_KEPT: Final[int] = 160_000
DENSE_KEPT: Final[int] = 20_000
REPORTED: Final[int] = 10_000
_EARLY: Final = ("first", "modifier")
_LATE: Final = ("second", "contrast")

CELLS: Final[Mapping[str, Cell]] = {
    cell.name: cell
    for cell in (
        Cell("spread0", "thin", 1, THIN_KEPT, EIGHTS, gated=_EARLY, widths=_LATE),
        Cell(
            "spread1",
            "thin",
            2,
            THIN_KEPT,
            EIGHTS,
            rare=1,
            gated=("modifier", "contrast", "level_a"),
            widths=("first", "second"),
        ),
        Cell("sizes", "thin", 3, THIN_KEPT, UNEQUAL, gated=_EARLY, widths=_LATE),
        Cell(
            "packed",
            "thin",
            4,
            THIN_KEPT,
            TENS,
            shared=1.0,
            thin=(4, 2, 2, 2),
            gated=_EARLY,
            widths=_LATE,
            moment=True,
        ),
        Cell("dense", "dense", 5, DENSE_KEPT, UNEQUAL, rare=None, gated=TARGETS, widths=TARGETS),
        Cell("dense40", "dense", 6, SWITCH_KEPT, (50,) * 40, rare=None, gated=TARGETS),
        Cell("uneven", "reported", 7, REPORTED, TENS, shared=1.0, thin=(6, 2, 2, 2, 1)),
        Cell("mid", "reported", 8, REPORTED, EIGHTS, thin=20),
        Cell("few", "reported", 9, REPORTED, (40,) * 30, thin=10),
        Cell("weighted", "reported", 10, REPORTED, EIGHTS, weighted=True),
        Cell("skewed", "reported", 11, REPORTED, EIGHTS, skewed=True),
    )
}

COVERAGE_BANDS: Final[Mapping[str, tuple[float, float]]] = {
    "thin": (0.94, 0.97),
    "dense": (0.935, 0.965),
}
SE_RATIO_BAND: Final[tuple[float, float]] = near.SE_RATIO_BAND
NOMINAL: Final[float] = 0.95
WIDTH_LIMIT: Final[float] = 1.005
WITHHELD_LIMIT: Final[float] = 0.01
#: The floor of the moment control's degrees of freedom.
MOMENT_FLOOR: Final[float] = 5.0
#: A fit whose estimate has fewer deciding clusters than this is published as a share.
LOW_COUNT: Final[float] = 3.8

#: The readings of a fit: the shipped reference, the fit-wide one and the moment match.
SHIPPED: Final[str] = "deciding"
FIT_WIDE: Final[str] = "fit_wide"
MOMENT: Final[str] = "moment"


def thin_rows(cell: Cell, rng: np.random.Generator, code: np.ndarray, a: np.ndarray) -> np.ndarray:
    """The indices of the thin rows, drawn from the clusters and A1 alone."""
    if isinstance(cell.thin, tuple):
        held = np.bincount(code, weights=a, minlength=len(cell.sizes))
        pool = list(rng.permutation(len(cell.sizes)))
        chosen = []
        for count in cell.thin:
            cluster = next(g for g in pool if held[g] >= count)
            pool.remove(cluster)
            rows = np.flatnonzero((code == cluster) & (a == 1))
            chosen.append(rng.choice(rows, count, replace=False))
        return np.concatenate(chosen)
    if cell.thin is None:
        below = binom.cdf(LEAST_ROWS - 1, cell.n, THIN_MASS)
        drawn = int(binom.ppf(rng.uniform(below, 1.0), cell.n, THIN_MASS))
        count = max(drawn, LEAST_ROWS)
    else:
        count = cell.thin
    return np.asarray(rng.choice(np.flatnonzero(a == 1), count, replace=False))


def outcome_mean(w: Any, a: Any, l2: Any, b: Any) -> Any:
    """The outcome without its cluster term and noise."""
    return w + 0.8 * l2 + a + (0.4 + 0.6 * a) * b


def draw(cell: Cell, rng: np.random.Generator) -> pd.DataFrame:
    """One sample of the cell's law."""
    clusters, n = len(cell.sizes), cell.n
    code = np.repeat(np.arange(clusters), cell.sizes)
    share = np.where(rng.random(clusters) < 0.5, 0.3, 0.7)
    w = (rng.random(n) < share[code]).astype(float)
    a = (rng.random(n) < 0.3 + 0.4 * w).astype(int)
    l2 = 0.5 * w + 0.5 * a + rng.normal(size=n)
    b = (rng.random(n) < 0.5).astype(int)
    if cell.rare is not None:
        b[a == 1] = 1 - cell.rare
        b[thin_rows(cell, rng, code, a)] = cell.rare
    noise = rng.exponential(size=n) - 1.0 if cell.skewed else rng.normal(size=n)
    shared = cell.shared * rng.normal(size=clusters)
    y = outcome_mean(w, a, l2, b) + shared[code] + noise
    frame = pd.DataFrame({"W": w, "A1": a, "L2": l2, "A2": b, "Y": y, "id": code})
    if cell.weighted:
        frame["weight"] = rng.lognormal(0.0, LOG_WEIGHT_SD, n)
    return frame


# ---- the property cells --------------------------------------------------------------------------


def property_cell(cell: str, estimate: str, reading: str = SHIPPED) -> str:
    """The published name of one reading of one estimate."""
    return f"{cell}__{estimate}__{reading}"


def readings_of(cell: Cell) -> tuple[tuple[str, str], ...]:
    """The ``(estimate, reading)`` pairs of a cell, in published order.

    The fit-wide reference is read on each target, so a reader sees what the rule changed, and on a
    level only where it is gated.
    """
    wide = [name for name in ESTIMATES if name in {*TARGETS, *cell.gated}]
    return (
        *((name, SHIPPED) for name in ESTIMATES),
        *((name, FIT_WIDE) for name in wide),
        *((name, MOMENT) for name in cell.gated if cell.moment),
    )


def role_of(cell: Cell, estimate: str, reading: str) -> str:
    """``positive`` for a gated row, ``control`` for a gated control, else ``diagnostic``."""
    if reading == SHIPPED:
        return "positive" if estimate in {*cell.gated, *cell.widths} else "diagnostic"
    return "control" if cell.kind == "thin" and estimate in cell.gated else "diagnostic"


PROPERTY_CELLS: Final[Mapping[str, tuple[str, ...]]] = {
    FAMILY: tuple(
        property_cell(cell.name, *reading)
        for cell in CELLS.values()
        for reading in readings_of(cell)
    )
}

# ---- one kept fit --------------------------------------------------------------------------------

#: Every reason an attempt is not kept: the refusals of ``snmm-near-floor``, and ``withheld`` for a
#: fit that returns without one of its intervals.
LOST: Final[tuple[str, ...]] = (*near.REFUSALS, "unclassified", "withheld")
#: Attempts after which a replicate stops the run. ``spread1`` keeps about half of its attempts.
MAX_ATTEMPTS: Final[int] = 400


def sample_rng(cell: str, replicate: int, attempt: int, root: int = PROPERTY_SEED) -> Any:
    """The generator of one attempt: a function of its key alone, 128 bits wide."""
    sequence = np.random.SeedSequence(
        entropy=root, spawn_key=(CELLS[cell].code, replicate, attempt)
    )
    return np.random.default_rng(sequence)


def fit(frame: pd.DataFrame, random_state: int, n_folds: int = N_FOLDS) -> Any:
    """The fit, at the declared fold count by default, with its warnings raised to the caller."""
    model = StructuralNestedMean(
        {"a": 1, "n": 0},
        reference="n",
        blip_features={1: [], 2: ["A1"]},
        n_folds=n_folds,
        random_state=random_state,
        simultaneous=False,
        **floor.learners("glm"),
    )
    return model.fit(
        frame,
        family="gaussian",
        outcome="Y",
        treatment=["A1", "A2"],
        baseline=["W"],
        time_varying=[[], ["L2"]],
        id="id",
        weights="weight" if "weight" in frame else None,
    )


def fit_wide(result: Any, name: str) -> Any:
    """The estimate at the reference of the whole fit's clusters: the deliberate mutation.

    The estimate, its curve and its variance stay. The degrees of freedom are those the library's
    own reference gives without the counts of the deciding clusters.
    """
    estimate = result[name]
    reference = _cluster_reference(result.data)
    if reference is None:
        raise AssertionError("the fit has no clusters")
    curve = np.asarray(estimate.influence_curve)
    return dataclasses.replace(estimate, reference_df=reference.reference_df(name, curve))


def moment(result: Any, name: str) -> Any:
    """The estimate at the moment-matched df of its nonzero cluster totals, at least 5."""
    estimate = result[name]
    _, code = np.unique(np.asarray(result.data.cluster), return_inverse=True)
    totals = np.bincount(code, weights=np.asarray(estimate.influence_curve))
    df = satterthwaite_df(totals[totals != 0.0])
    return dataclasses.replace(estimate, reference_df=max(df, MOMENT_FLOOR))


@dataclass(frozen=True)
class Kept:
    """One kept fit: its readings, its counts, its attempts and what they were lost to."""

    readings: Mapping[tuple[str, str], Mapping[str, float]]
    deciding: Mapping[str, float]
    thin: int
    warned: bool
    band_lost: bool
    attempts: int
    lost: Mapping[str, int]


def _reading(estimate: Any) -> dict[str, float]:
    std_error, low, high = reported_inference(estimate)
    df = estimate.reference_df
    return {
        "estimate": float(estimate.psi),
        "std_error": std_error,
        "low": low,
        "high": high,
        "pvalue": reported_pvalue(estimate),
        "df": math.nan if df is None else float(df),
    }


def kept_fit(cell: Cell, rngs: Any) -> Kept:
    """The first attempt that is kept, with a count of the attempts lost before it.

    Parameters
    ----------
    cell : Cell
        The fit set.
    rngs : Callable
        ``rngs(attempt)`` is the generator of that attempt.

    Raises
    ------
    AssertionError
        After :data:`MAX_ATTEMPTS`, which stops the run.
    """
    lost = dict.fromkeys(LOST, 0)
    for attempt in range(MAX_ATTEMPTS):
        rng = rngs(attempt)
        frame = draw(cell, rng)
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                result = fit(frame, int(rng.integers(2**31)))
        except CleverlyError as error:
            lost[near.refusal_kind(error)] += 1
            continue
        if not all(result[name].supplies_inference for name in ESTIMATES.values()):
            lost["withheld"] += 1
            continue
        arms: dict[str, Any] = {
            SHIPPED: lambda name, result=result: result[name],
            FIT_WIDE: functools.partial(fit_wide, result),
            MOMENT: functools.partial(moment, result),
        }
        readings = {
            (short, arm): _reading(arms[arm](ESTIMATES[short])) for short, arm in readings_of(cell)
        }
        record = result._repeats[0].reference_design
        return Kept(
            readings=readings,
            deciding={
                short: record.deciding_df({name: 1.0}) + 1.0 for short, name in ESTIMATES.items()
            },
            thin=0
            if cell.rare is None
            else int(((frame["A1"] == 1) & (frame["A2"] == cell.rare)).sum()),
            warned=any("worth of information" in str(entry.message) for entry in caught),
            band_lost=any(result[name].reference_df is not None for name in ESTIMATES.values()),
            attempts=attempt + 1,
            lost=lost,
        )
    raise AssertionError(f"{cell.name}: no attempt of {MAX_ATTEMPTS} was kept; lost {lost}")


# ---- the gates and the readings ------------------------------------------------------------------

GATE_COLUMNS: Final[tuple[str, ...]] = near.GATE_COLUMNS


def split_name(cell: str) -> tuple[Cell, str, str]:
    """The cell, estimate and reading of a published property cell."""
    name, estimate, reading = cell.split("__")
    return CELLS[name], estimate, reading


def gate_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Every declared gate on the property rows: one row per gate and property cell.

    Parameters
    ----------
    rows : pandas.DataFrame
        The property rows, with the side columns of the properties module.

    Returns
    -------
    pandas.DataFrame
        :data:`GATE_COLUMNS`. ``cell`` is the property cell the gate decides.
    """
    level = STUDY.margins.confidence_level
    groups = dict(tuple(rows.groupby("cell", sort=False)))
    out: list[tuple[Any, ...]] = []

    def coverage(name: str) -> tuple[float, Interval]:
        hits = groups[name]["covered"].to_numpy()
        interval = clopper_pearson(int(hits.sum()), len(hits), confidence_level=level)
        return float(hits.mean()), interval

    for name, group in groups.items():
        cell, estimate, reading = split_name(str(name))
        role = role_of(cell, estimate, reading)
        if role == "diagnostic":
            continue
        if role == "control":
            low, high = COVERAGE_BANDS[cell.kind]
            value, interval = coverage(str(name))
            shipped, _ = coverage(property_cell(cell.name, estimate))
            passed = not interval.within(low, high) and interval.high < NOMINAL and value < shipped
            gate = "moment" if reading == MOMENT else "control"
            out.append((gate, name, value, interval.low, interval.high, low, high, passed))
            continue
        if estimate in cell.gated:
            low, high = COVERAGE_BANDS[cell.kind]
            value, interval = coverage(str(name))
            passed = interval.within(low, high)
            out.append(("coverage", name, value, interval.low, interval.high, low, high, passed))
            psi, se = group["estimate"].to_numpy(float), group["std_error"].to_numpy(float)
            ratio = near.rms_ratio_interval(
                psi, se, seed=stream_seed(STUDY, "rms_ratio", str(name))
            )
            out.append(
                ("se_ratio", name, near.rms_ratio(psi, se), ratio.low, ratio.high, *SE_RATIO_BAND,
                 ratio.within(*SE_RATIO_BAND))
            )  # fmt: skip
            attempts = float(group["fit_attempts"].sum())
            share = float((group["lost_withheld"] + group["lost_unclassified"]).sum()) / attempts
            out.append(
                ("withheld", name, share, math.nan, math.nan, math.nan, WITHHELD_LIMIT,
                 share <= WITHHELD_LIMIT)
            )  # fmt: skip
        if estimate in cell.widths:
            plain = groups[property_cell(cell.name, estimate, FIT_WIDE)]
            pair = group[["replicate", "width"]].merge(
                plain[["replicate", "width"]], on="replicate", suffixes=("", "_plain")
            )
            width = float((pair["width"] / pair["width_plain"]).mean())
            out.append(
                ("width", name, width, math.nan, math.nan, math.nan, WIDTH_LIMIT,
                 width < WIDTH_LIMIT)
            )  # fmt: skip
    return pd.DataFrame(out, columns=list(GATE_COLUMNS))


def _share(record: dict[str, Any], name: str, count: float, total: int) -> None:
    value = count / total
    record[f"share_{name}"] = value
    record[f"se_{name}"] = math.sqrt(value * (1 - value) / total)


def attempt_table(rows: pd.DataFrame) -> pd.DataFrame:
    """What each fit set's coverage leaves out, one row per fit set.

    ``share_<reason>`` is over the attempts, and ``warned`` and ``band_lost`` over the kept fits; each
    ``se_`` column is the binomial Monte Carlo error of its share.
    """
    out = []
    for cell in CELLS.values():
        widest = max(readings_of(cell), key=lambda pair: cell.replicates(pair[0]))
        group = rows.loc[rows["cell"] == property_cell(cell.name, *widest)]
        if group.empty:
            raise RuntimeError(f"no rows for {cell.name}")
        kept, attempts = len(group), int(group["fit_attempts"].sum())
        record: dict[str, Any] = {"cell": cell.name, "kept": kept, "attempts": attempts}
        _share(record, "kept", kept, attempts)
        for reason in LOST:
            _share(record, reason, int(group[f"lost_{reason}"].sum()), attempts)
        _share(record, "warned", int(group["warned"].sum()), kept)
        _share(record, "band_lost", int(group["band_lost"].sum()), kept)
        record["mean_thin_rows"] = float(group["thin_rows"].mean())
        out.append(record)
    return pd.DataFrame(out)


def reference_table(rows: pd.DataFrame) -> pd.DataFrame:
    """The clusters that decide each estimate and the reference it reads, one row per estimate."""
    out = []
    groups = dict(tuple(rows.groupby("cell", sort=False)))
    for cell in CELLS.values():
        for estimate in ESTIMATES:
            group = groups[property_cell(cell.name, estimate)]
            count, df = group["deciding"], group["reference_df"]
            record: dict[str, Any] = {"cell": cell.name, "estimate": estimate, "kept": len(group)}
            record["least_count"] = float(count.min())
            record["median_count"] = float(count.median())
            _share(record, "low_count", int((count < LOW_COUNT).sum()), len(group))
            _share(record, "t_reference", int(df.notna().sum()), len(group))
            record["median_t_df"] = float(df.median())
            out.append(record)
    return pd.DataFrame(out)


# ---- the record and the primary phase ------------------------------------------------------------

#: The primary phase: the four targets of each gated cell, on this study's replicate seeds. It reads
#: the shared truth gates (bias, a 0.90 coverage floor), as every study does.
PRIMARY_CELLS: Final[tuple[str, ...]] = tuple(name for name, c in CELLS.items() if c.gated)
PRIMARY_REPLICATES: Final[int] = 2_000
PRIMARY_N: Final[int] = 2_000
GATES_FILE: Final[str] = "gates.csv"
ATTEMPTS_FILE: Final[str] = "attempts.csv"
REFERENCES_FILE: Final[str] = "references.csv"
SCENARIOS: Final[Mapping[str, tuple[str, ...]]] = {
    name: tuple(ESTIMATES[target] for target in TARGETS) for name in PRIMARY_CELLS
}

STUDY = StudyRecord(
    name="structural nested mean model with few deciding clusters",
    slug="snmm-clustered-thin",
    artifacts=ROOT / "tests" / "canonical" / "snmm_clustered_thin",
    document="docs/technical-reference/method-evidence/snmm-clustered-thin.md",
    anchor="structural-nested-mean-model-with-few-deciding-clusters",
    scenarios=SCENARIOS,
    replicates=PRIMARY_REPLICATES,
    n=PRIMARY_N,
    seed=SEED,
    resampling_seed=RESAMPLING_SEED,
    margins=Margins(),
    implementation=SUBJECT,
    reference=None,
    failure_bound={SUBJECT: 0.0},
    calibration_efficiency_ratio=False,
    modules=(
        "tests/studies/snmm_clustered_thin.py",
        "tests/studies/snmm_clustered_thin_properties.py",
        "tests/studies/snmm_near_floor.py",
        "tests/studies/snmm_cell_floor.py",
        "tests/studies/known_sample_weights_law.py",
        "tests/studies/known_sample_weights_pilot.py",
        "tests/studies/repeated_sizing.py",
    ),
    runner_module="tests.studies.snmm_clustered_thin",
    properties_module="tests.studies.snmm_clustered_thin_properties",
    property_cells=PROPERTY_CELLS,
    property_artifacts=(GATES_FILE, ATTEMPTS_FILE, REFERENCES_FILE),
    publication_policy="gated",
)

CONFIGURATION: Final[Mapping[str, Any]] = {
    "fit": f"StructuralNestedMean, id=, n_folds={N_FOLDS}, one split, gaussian outcome, "
    "simultaneous=False",
    "learners": "GLM outcome and treatment",
    "kept_fit": "the first attempt of the replicate's stream that returns with every interval",
    "control": "the same fit at the reference of the whole fit's clusters",
    "moment": f"the same fit at the moment df of its cluster totals, at least {MOMENT_FLOOR:g}",
    "cells": {
        cell.name: {
            "clusters": len(cell.sizes),
            "n": cell.n,
            "kept": cell.kept,
            "gated": list(cell.gated),
            "widths": list(cell.widths),
        }
        for cell in CELLS.values()
    },
    "coverage_bands": {kind: list(band) for kind, band in COVERAGE_BANDS.items()},
    "se_ratio_band": list(SE_RATIO_BAND),
    "width_limit": WIDTH_LIMIT,
    "withheld_limit": WITHHELD_LIMIT,
}


def _primary_rng(seed: int, attempt: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence(entropy=seed, spawn_key=(attempt,)))


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """The first attempt's sample under one replicate seed, and the scenario's truths.

    A replicate whose first attempt refuses goes on to the attempts that :func:`primary_rows`
    spawns from the same seed.
    """
    cell = CELLS[scenario]
    if n != cell.n:
        raise ValueError(f"{scenario} is declared at n = {cell.n}, not {n}")
    return draw(cell, _primary_rng(seed, 0)), {ESTIMATES[name]: TRUTHS[name] for name in TARGETS}


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """The first attempt of primary replication ``replicate``, from this study's seed."""
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def primary_rows(scenario: str, replicate: int) -> list[dict[str, Any]]:
    """The replication rows of one primary kept fit."""
    cell = CELLS[scenario]
    seed = replicate_seed(STUDY, scenario, replicate)
    kept = kept_fit(cell, functools.partial(_primary_rng, seed))
    rows = []
    for name in TARGETS:
        reading, truth = kept.readings[name, SHIPPED], TRUTHS[name]
        rows.append(
            {
                "implementation": SUBJECT,
                "scenario": scenario,
                "replicate": replicate,
                "n": cell.n,
                "estimand": ESTIMATES[name],
                "truth": truth,
                "estimate": reading["estimate"],
                "inference_estimate": reading["estimate"],
                "std_error": reading["std_error"],
                "ci_lower": reading["low"],
                "ci_upper": reading["high"],
                "inference_scale": "identity",
                "covered": int(reading["low"] <= truth <= reading["high"]),
                "initial_estimate": math.nan,
            }
        )
    return rows


def _primary_draw(key: tuple[str, int, int]) -> pd.DataFrame:
    """The first attempt's sample, drawn outside the fit so that a defect of the law stops the run."""
    return draw_from_seed(key[0], key[2], replicate_seed(STUDY, key[0], key[1]))[0]


def _primary_fit(key: tuple[str, int, int], drawn: Any) -> list[dict[str, Any]]:
    return primary_rows(key[0], key[1])


def draw_and_fit(*, replicates: int, n: int, n_jobs: int = STUDY_JOBS) -> replication.PhaseResult:
    """Fit every declared primary replication, one checkpoint per key."""
    if n != PRIMARY_N:
        raise ValueError(f"the study is declared at n = {PRIMARY_N}, not {n}")
    outcomes = replication.fit_primary(
        [(scenario, index, n) for scenario in SCENARIOS for index in range(replicates)],
        _primary_fit,
        draw=_primary_draw,
        rows_at=None,
        n_jobs=n_jobs,
        implementation=SUBJECT,
        seed_of=lambda key: replicate_seed(STUDY, key[0], key[1]),
    )
    rows = pd.DataFrame([row for records in outcomes.kept for row in records])
    return replication.result(outcomes, rows.loc[:, list(REPLICATE_COLUMNS)])


__all__ = [
    "CELLS",
    "PROPERTY_CELLS",
    "STUDY",
    "attempt_table",
    "draw_and_fit",
    "gate_table",
    "reference_table",
]
