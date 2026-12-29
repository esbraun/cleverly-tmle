r"""Evidence for projection intervals that few rows or clusters decide (``projection-thin-cells``, X319).

The subject is the reported interval of a coefficient, contrast or curve point of a projection: the
difference and log-ratio projections and ``msm=`` of :class:`~cleverly.estimators.TMLE`, ``msm=`` of
:class:`~cleverly.longitudinal.LTMLE` with a mean or a hazard outcome, and
:class:`~cleverly.longitudinal.BlipProjection`. Its influence curve carries a leverage correction, and it
reads a Student t at the degrees of freedom of the rows or clusters that decide it, where fewer than 40
do. The study asks whether the 95% interval covers 0.95 where 30 to 60 scattered rows, or whole
clusters that hold 44 to 80 rows, decide the coefficient, and whether the joint Wald test keeps its
level. The first-order interval on the same fits covers 0.84 to 0.90 in the packed cells.

**Laws.** :mod:`tests.studies.projection_thin_cells_law` states them. A sample has 2,000 rows unless the
table says otherwise. Every contrast varies with a covariate that is not a feature of the projection.
Without that the projection's own piece of the influence curve would vanish at the truth, and no gate
could see an error in it.

====================  =============================  ==================================  =======
cell                  estimator                      units and thin rows                 kept
====================  =============================  ==================================  =======
``rows_binary``       difference, binary, one        rows, 30                            60,000
                      outcome regression an arm
``rows_difference``   difference                     rows, 30                            60,000
``rows_msm``          working model on A, V, A V     rows, 40                            60,000
``rows_ltmle``        ``LTMLE(msm=)``                rows, 60                            60,000
``rows_hazard``       hazard ``LTMLE(msm=)``         rows, 60                            160,000
``rows_competing``    the same with two causes       rows, 60                            60,000
``rows_blip``         ``BlipProjection``             rows, 40 a feature                  60,000
``blip_censored``     the same, 15% censored         rows, 48 a feature                  60,000
``packed``            difference                     200 of 10: 44 in five clusters      60,000
``packed_joint``      difference, six features       200 of 10: 44 a thin feature        60,000
``packed_weighted``   difference, lognormal weights  200 of 10: eight clusters           60,000
``packed_ratio``      log-ratio, binary              200 of 10: six clusters             60,000
``packed_msm``        working model on A, V, A V     200 of 10: 44 in five clusters      60,000
``packed_ltmle``      ``LTMLE(msm=)``                200 of 10: eight clusters           200,000
``packed_blip``       ``BlipProjection``             200 of 10: 44 a feature             60,000
``dense_joint``       difference, six features       60 of 20: none                      60,000
``dense50_ltmle``     ``LTMLE(msm=)``                50 of 24: none                      160,000
``dense50_*``         the three other families       50 of 24: none                      60,000
``dense100_*``        four families                  100 of 8: none                      20,000
                                                                                         to 60,000
``dense_hazard``      hazard ``LTMLE(msm=)``         rows: none                          20,000
====================  =============================  ==================================  =======

A sizing pilot of 20,000 fits a cell set the sizes above the first ones of 60,000 and 20,000
(:data:`SIZED`). 44 rows in five clusters are 10, 10, 9, 8 and 7. The reported cells keep 10,000 fits and have no verdict:
``labelled_*`` (12 thin rows), ``in_sample_*`` (24, 40, 80 and 200 thin rows in 200 clusters),
``estimated_g_*`` (a ``GLM`` propensity), ``rows_ratio_*``, ``rows_sdr``, ``rows_logit`` and
``regimen_gap``, where a regimen can have no thin follower.

**Fits.** One split of five folds, with outcome regressions on the terms of the law. The hazard cells
fit in sample, as the supported hazard rows do. A *kept fit* returns and shows every interval of its
gated coefficients. Replicate ``r`` of a cell draws attempts ``0, 1, ...`` from its own stream until one
is kept, so coverage is conditional on that event, and ``attempts.csv`` publishes what it leaves out.
The library withholds a coefficient that only cells of one outcome value set, so such an attempt counts
as ``withheld``. In 1 of 2,000 fits of ``rows_competing`` no treated thin row has an event of one cause.
In ``regimen_gap`` the cells of one row are more common, and the fits without them cover better, so read
its ``share_withheld`` before its coverage.

**Readings.** ``corrected`` is the shipped interval or p-value. ``first_order`` is the same estimate of
the same fit on the curve without the correction and at the reference of the whole fit, which is what
the library reported before X319: the declared mutation.

**Gates** (:func:`gate_table`, published as ``gates.csv``), fixed in the plan.

* *coverage*: the exact 99% interval lies in [0.94, 0.97] for a thin coefficient or curve point and in
  [0.935, 0.965] for a dense coefficient. ``packed_ratio`` is read from below alone, because a thin
  log ratio is known to run wide: it publishes as "covers at least 0.94".
* *se_ratio*: the 99% bootstrap interval of the root-mean-square SE over the SD of the estimate lies in
  [0.93, 1.07], for the same estimates.
* *joint*: the exact 99% interval of the rejection rate of the true coefficients at 0.05 lies in
  [0.03, 0.06], in ``rows_difference``, ``packed``, ``packed_joint`` and ``dense_joint``.
* *control*: in every packed cell with a gated coefficient the first-order interval fails the coverage
  gate, with its interval wholly below 0.95.
* *joint_control*: in ``packed``, ``packed_joint`` and ``dense_joint`` the first-order chi-square test
  fails the joint gate, with its interval wholly above 0.05.
* *width*: each dense coefficient, and the intercept of each thin cell, is on average less than 0.5%
  wider than its first-order interval.
* *withheld*: at most :data:`WITHHELD_LIMIT` of a gated cell's attempts are withheld or refuse for a
  reason no entry names.

``counts.csv`` splits each thin coefficient's coverage by its deciding row count, below 24 (where the
estimate reads ``experimental``) and from 24.

**Red reading,** declared before the run. An SE ratio that is low in one family points at that family's
pull or map, and one that is low in every packed cell at the correlation within clusters. Low coverage
with a green SE ratio points at the degrees of freedom, or at the skew of a binary outcome in
``rows_binary`` and ``packed_ratio``. ``blip_censored`` alone points at the pre-node approximation: its
coefficients then take the label at every count below 40. ``rows_hazard`` or ``rows_competing`` alone
points at the hazard walk's covariate or the covariance of the causes, and a joint test alone at its
reference law. ``packed_ltmle`` alone points at empty regimen cells (read ``regimen_gap``). A red width
means the correction reaches coefficients that do not rest on the thin rows. A red ``withheld`` points at
the rules that withhold an interval, not at the correction. A control that passes means
the study cannot see the defect. No red gate moves a band, a size, a law or a seed.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import math
import warnings
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import pandas as pd

from cleverly import effect_curves
from cleverly.exceptions import CleverlyError
from cleverly.inference import _projection_leverage as leverage
from cleverly.inference import influence
from cleverly.inference.cluster import influence_variance
from cleverly.inference.results import estimate_covariance
from tests.parallel import STUDY_JOBS
from tests.studies import projection_thin_cells_law as laws
from tests.studies import snmm_near_floor as near
from tests.studies.evidence import replication
from tests.studies.evidence.inference import Interval, clopper_pearson
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS, reported_inference, reported_pvalue
from tests.studies.evidence.seeds import draw_replicate, replicate_seed, stream_seed
from tests.studies.projection_thin_cells_law import Law

SEED: Final[int] = 2026122431
RESAMPLING_SEED: Final[int] = 2026122432
#: The root of the property draws; :func:`sample_rng` spawns every attempt from it.
PROPERTY_SEED: Final[int] = 2026122433
#: The root of a smoke's property draws, so a smoke never draws a declared sample.
SMOKE_SEED: Final[int] = 2026122434
#: The root of the sizing pilot, which is no part of the evidence.
PILOT_SEED: Final[int] = 2026122435

SUBJECT: Final[str] = "cleverly-projection-thin-cells"
FAMILY: Final[str] = "thin_projection_calibration"

# ---- the cells -----------------------------------------------------------------------------------

THIN_KEPT: Final[int] = 60_000
DENSE_KEPT: Final[int] = 20_000
REPORTED: Final[int] = 10_000
#: The cells whose size the pilot set, so that the predicted misses of all gates sum below 0.10.
SIZED: Final[Mapping[str, int]] = {
    "rows_hazard": 160_000,
    "packed_ltmle": 200_000,
    "dense50_difference": 60_000,
    "dense50_msm": 60_000,
    "dense50_ltmle": 160_000,
    "dense50_blip": 60_000,
    "dense100_msm": 40_000,
    "dense100_ltmle": 40_000,
    "dense100_blip": 60_000,
}

#: 44 thin rows in five clusters of 10, and whole clusters.
PACKED: Final[tuple[int, ...]] = (10, 10, 9, 8, 7)
WHOLE8: Final[tuple[int, ...]] = (10,) * 8
WHOLE6: Final[tuple[int, ...]] = (10,) * 6

#: The two readings that are no coefficient: the curve at :data:`~laws.CURVE_POINT` and the joint test.
CURVE: Final[str] = "curve"
JOINT: Final[str] = "joint"

SHIPPED: Final[str] = "corrected"
FIRST_ORDER: Final[str] = "first_order"
READINGS: Final[tuple[str, ...]] = (SHIPPED, FIRST_ORDER)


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
    law : Law
        What it draws and fits.
    gated : tuple of str
        The coefficients and the curve point whose coverage and SE ratio are gated.
    joint : bool
        Whether the joint test's level is gated.
    control, joint_control : bool
        Whether the first-order reading must fail the gates of the coefficients and of the test.
    widths : tuple of str
        The coefficients whose width is gated against the first-order interval.
    reported : tuple of str
        The coefficients read with no verdict.
    from_below : bool
        Whether the coverage gate reads its lower limit alone.
    """

    name: str
    kind: str
    code: int
    kept: int
    law: Law
    gated: tuple[str, ...] = ()
    joint: bool = False
    control: bool = False
    joint_control: bool = False
    widths: tuple[str, ...] = ()
    reported: tuple[str, ...] = ()
    from_below: bool = False

    @property
    def n(self) -> int:
        """Rows of one sample."""
        return self.law.rows

    @property
    def targets(self) -> tuple[str, ...]:
        """Every target the cell reads, in published order."""
        own = dict.fromkeys((*self.gated, *self.widths, *self.reported))
        return (*own, JOINT) if self.joint else tuple(own)

    def replicates(self, target: str) -> int:
        """Kept fits that report ``target``: one with no level or SE gate stops at 10,000."""
        gated = target in self.gated or (target == JOINT and self.joint)
        return self.kept if gated else min(self.kept, REPORTED)

    def band(self, target: str) -> tuple[float, float]:
        """The band the coverage interval of a gated target must lie in."""
        low, high = COVERAGE_BANDS[self.kind]
        return low, 1.0 if self.from_below else high

    @property
    def pairs(self) -> tuple[tuple[str, str], ...]:
        """The ``(target, reading)`` pairs of the cell, in published order."""
        return tuple((target, reading) for reading in READINGS for target in self.targets)

    def role(self, target: str, reading: str) -> str:
        """``positive`` for a gated row, ``control`` for a gated control, else ``diagnostic``."""
        if reading == SHIPPED:
            return "diagnostic" if self.kind == "reported" else "positive"
        if target == JOINT:
            return "control" if self.joint_control else "diagnostic"
        return "control" if self.control and target in self.gated else "diagnostic"


def _thin(name: str, code: int, law: Law, gated: tuple[str, ...], **more: Any) -> Cell:
    packed = law.clusters is not None
    settings: dict[str, Any] = {"control": packed and bool(gated), "widths": ("one",)} | more
    return Cell(name, "thin", code, THIN_KEPT, law, gated, **settings)


def _cells() -> dict[str, Cell]:
    thin, tens = ("V", CURVE), laws.TENS
    causes = ("V_1", "a_V_1", "V_2", "a_V_2")
    blips, blip_widths = ("V_1", "R_2"), ("one_1", "one_2")
    cells = [
        _thin("rows_binary", 1, Law("difference", 30, binary=True, by_arm=True), ("V",)),
        _thin("rows_difference", 2, Law("difference", 30), thin, joint=True),
        _thin("rows_msm", 3, Law("msm", 40), ("V", "a_V")),
        _thin("rows_ltmle", 4, Law("ltmle", 60), ("V", "d_V")),
        _thin("rows_hazard", 5, Law("hazard", 60, cross_fit=False), ("V", "a_V")),
        _thin(
            "rows_competing",
            6,
            Law("hazard", 60, causes=2, cross_fit=False),
            causes,
            widths=("one_1", "one_2"),
        ),
        _thin("rows_blip", 7, Law("blip", 40), blips, widths=blip_widths),
        _thin("blip_censored", 8, Law("blip", 48, censored=True), blips, widths=blip_widths),
        _thin(
            "packed", 9, Law("difference", PACKED, tens), thin, joint=True, joint_control=True
        ),
        _thin("packed_joint", 10, Law("six", PACKED, tens), (), joint=True, joint_control=True),
        _thin("packed_weighted", 11, Law("difference", WHOLE8, tens, weighted=True), ("V",)),
        _thin(
            "packed_ratio", 12, Law("ratio", WHOLE6, tens, binary=True), ("V",), from_below=True
        ),
        _thin("packed_msm", 13, Law("msm", PACKED, tens), ("V", "a_V")),
        _thin("packed_ltmle", 14, Law("ltmle", WHOLE8, tens), ("V", "d_V")),
        _thin("packed_blip", 15, Law("blip", PACKED, tens), blips, widths=blip_widths),
        Cell(
            "dense_joint", "dense", 16, THIN_KEPT, Law("six", None, (20,) * 60),
            joint=True, joint_control=True,
        ),
    ]  # fmt: skip
    code = 20
    for name, clusters in (("dense50", (24,) * 50), ("dense100", (8,) * 100)):
        for family in ("difference", "msm", "ltmle", "blip"):
            law = Law(family, None, clusters)
            every = tuple(laws.truths(law))
            cells.append(
                Cell(f"{name}_{family}", "dense", code, DENSE_KEPT, law, every, widths=every)
            )
            code += 1
    hazard = Law("hazard", None, cross_fit=False)
    every = tuple(laws.truths(hazard))
    cells.append(Cell("dense_hazard", "dense", code, DENSE_KEPT, hazard, every, widths=every))
    reported: list[tuple[str, Law, tuple[str, ...]]] = [
        ("labelled_rows", Law("difference", 12), ("V",)),
        ("labelled_clusters", Law("difference", 12, tens), ("V",)),
    ]
    for count in (24, 40, 80, 200):
        for family, read in (("difference", ("V",)), ("msm", ("V", "a_V"))):
            law = Law(family, count, tens, cross_fit=False)
            reported.append((f"in_sample_{family}_{count}", law, read))
    for count in (24, 48):
        reported.append((f"estimated_g_{count}", Law("difference", count, estimated=True), ("V",)))
    for count in (32, 60):
        reported.append((f"rows_ratio_{count}", Law("ratio", count, binary=True), ("V",)))
    reported += [
        ("rows_sdr", Law("sdr", 40), ("V", "d_V")),
        ("rows_logit", Law("logit_msm", 40, binary=True), ("V", "a_V")),
        ("regimen_gap", Law("ltmle", 12), ("V", "d_V")),
    ]
    cells += [
        Cell(name, "reported", 40 + index, REPORTED, law, reported=read)
        for index, (name, law, read) in enumerate(reported)
    ]
    return {
        cell.name: dataclasses.replace(cell, kept=SIZED.get(cell.name, cell.kept)) for cell in cells
    }


CELLS: Final[Mapping[str, Cell]] = _cells()

COVERAGE_BANDS: Final[Mapping[str, tuple[float, float]]] = {
    "thin": (0.94, 0.97),
    "dense": (0.935, 0.965),
}
SE_RATIO_BAND: Final[tuple[float, float]] = near.SE_RATIO_BAND
JOINT_BAND: Final[tuple[float, float]] = (0.03, 0.06)
NOMINAL: Final[float] = 0.95
ALPHA: Final[float] = 0.05
WIDTH_LIMIT: Final[float] = 1.005
WITHHELD_LIMIT: Final[float] = 0.01
#: The rows under which a cross-fitted estimate reads ``experimental``.
ROW_FLOOR: Final[float] = 24.0


# ---- the property cells --------------------------------------------------------------------------


def property_cell(cell: str, target: str, reading: str = SHIPPED) -> str:
    """The published name of one reading of one target."""
    return f"{cell}__{target}__{reading}"


PROPERTY_CELLS: Final[Mapping[str, tuple[str, ...]]] = {
    FAMILY: tuple(
        property_cell(cell.name, *reading) for cell in CELLS.values() for reading in cell.pairs
    )
}

# ---- one kept fit --------------------------------------------------------------------------------

#: Every reason an attempt is not kept: the refusals of ``snmm-near-floor``, and ``withheld`` for a
#: fit that returns without one of its intervals.
LOST: Final[tuple[str, ...]] = (*near.REFUSALS, "unclassified", "withheld")
#: Attempts after which a replicate stops the run.
MAX_ATTEMPTS: Final[int] = 200

#: The modules that call :func:`cleverly.inference._projection_leverage.correct` by their own name.
_CORRECTED: Final[tuple[Any, ...]] = (leverage, influence, effect_curves)


def sample_rng(cell: str, replicate: int, attempt: int, root: int = PROPERTY_SEED) -> Any:
    """The generator of one attempt: a function of its key alone, 128 bits wide."""
    sequence = np.random.SeedSequence(
        entropy=root, spawn_key=(CELLS[cell].code, replicate, attempt)
    )
    return np.random.default_rng(sequence)


@dataclass(frozen=True)
class _Curves:
    """The corrected and the first-order curves of one coefficient vector."""

    design: Any
    corrected: np.ndarray
    first_order: np.ndarray


@contextlib.contextmanager
def _recorded() -> Iterator[list[_Curves]]:
    """Record both curves of every correction a fit makes. The fit itself is unchanged."""
    shipped = leverage.correct
    kept: list[_Curves] = []

    def correct(pieces: Any, jacobian: Any, n: int, *, fixed: Any = None, **settings: Any) -> Any:
        out = shipped(pieces, jacobian, n, fixed=fixed, **settings)
        plain = leverage.first_order_curve(pieces, jacobian, n, fixed)
        kept.append(_Curves(out.design, out.curve, plain))
        return out

    for module in _CORRECTED:
        module.correct = correct
    try:
        yield kept
    finally:
        for module in _CORRECTED:
            module.correct = shipped


def _uncorrected(estimate: Any, curves: list[_Curves], frame: pd.DataFrame) -> Any:
    """The estimate on its first-order curve, at the reference of the whole fit."""
    (part,) = estimate.deciding
    record = next(item for item in curves if item.design is part.design)
    corrected = record.corrected @ part.coefficients
    curve = np.asarray(estimate.influence_curve, dtype=float)
    # A reported curve is on the outcome's own scale, and the recorded ones may not be.
    scale = float(curve @ corrected) / float(corrected @ corrected)
    if not np.allclose(curve - curve.mean(), scale * (corrected - corrected.mean())):
        raise AssertionError(f"{estimate.name}: the recorded curve is not the reported one")
    plain = scale * (record.first_order @ part.coefficients)
    return dataclasses.replace(
        estimate,
        influence_curve=plain,
        variance=_variance(plain, frame),
        deciding=(),
        deciding_df=None,
        reference_df=estimate.design_df,
        score_offset=0.0,
    )


def _variance(curve: np.ndarray, frame: pd.DataFrame) -> float:
    cluster = frame["id"].to_numpy() if "id" in frame else None
    centring = frame["weight"].to_numpy() if "weight" in frame and cluster is not None else None
    return float(influence_variance(curve, cluster, centring=centring))


def _short_names(cell: Cell, estimates: Mapping[str, Any]) -> dict[str, str]:
    """The library's name of each coefficient, by the study's short name."""
    return dict(zip(laws.truths(cell.law), estimates, strict=True))


@dataclass(frozen=True)
class Kept:
    """One kept fit: its readings, its counts, its attempts and what they were lost to."""

    readings: Mapping[tuple[str, str], Mapping[str, float]]
    units: Mapping[str, float]
    rows: Mapping[str, float]
    followers: int
    attempts: int
    lost: Mapping[str, int]


def reading_of(estimate: Any) -> dict[str, float]:
    """The numbers a study keeps of one reported estimate."""
    std_error, low, high = reported_inference(estimate)
    df = estimate.stamped_df
    return {
        "estimate": float(estimate.psi),
        "std_error": std_error,
        "low": low,
        "high": high,
        "pvalue": reported_pvalue(estimate),
        "df": math.nan if df is None else float(df),
    }


def _point(model: Any) -> dict[str, float]:
    """The curve at :data:`~laws.CURVE_POINT` as a reading."""
    grid = {name: np.array([value]) for name, value in laws.CURVE_POINT.items()}
    low, high = model.interval(grid)
    df = float(model.references(grid).df[0]) if model.deciding else math.inf
    return {
        "estimate": float(model.predict(grid)[0]),
        "std_error": float(model.std_error(grid)[0]),
        "low": float(low[0]),
        "high": float(high[0]),
        "pvalue": math.nan,
        "df": df if math.isfinite(df) else math.nan,
    }


def _first_order_curve(model: Any, plain: list[Any], frame: pd.DataFrame) -> Any:
    """The curve of the projection on the first-order coefficients."""
    names = [estimate.name for estimate in plain]
    cluster = frame["id"].to_numpy() if "id" in frame else None
    covariance = estimate_covariance(dict(zip(names, plain, strict=True)), names, cluster=cluster)
    return dataclasses.replace(
        model,
        influence=np.column_stack([estimate.influence_curve for estimate in plain]),
        covariance=np.asarray(covariance, dtype=float),
        deciding=(),
        scores=None,
    )


def joint_reading(
    result: Any, estimates: Mapping[str, Any], truth: Mapping[str, float]
) -> dict[str, Any]:
    """The joint test of the non-constant coefficients at their true values."""
    moved = {
        name: dataclasses.replace(estimate, psi=estimate.psi - truth[name])
        for name, estimate in estimates.items()
    }
    test = dataclasses.replace(result, estimates=moved).heterogeneity_test()
    return {
        "estimate": float(test.statistic),
        # A statistic has no standard error, and the replicate schema asks for a finite one.
        "std_error": 1.0,
        "low": math.nan,
        "high": math.nan,
        "pvalue": float(test.p_value),
        "df": math.nan,
    }


def followers(cell: Cell, frame: pd.DataFrame) -> int:
    """The fewest rows with ``V = 1`` on one regimen or arm, -1 for a blip."""
    held = frame["V"] == 1.0
    if cell.law.family in ("ltmle", "sdr"):
        paths = [(0, 0), (1, 0), (1, 1)]
        own = [int((held & (frame["A1"] == a) & (frame["A2"] == b)).sum()) for a, b in paths]
        return min(own)
    if cell.law.family == "blip":
        return -1
    return min(int((held & (frame["A"] == a)).sum()) for a in (0, 1))


def read_fit(cell: Cell, result: Any, curves: list[_Curves], frame: pd.DataFrame) -> Any:
    """Every reading of a fit, and the units and rows that decide each target."""
    estimates = dict(result.estimates)
    names = _short_names(cell, estimates)
    plain = {name: _uncorrected(item, curves, frame) for name, item in estimates.items()}
    readings: dict[tuple[str, str], Mapping[str, float]] = {}
    units, rows = {}, {}
    for target in cell.targets:
        if target in names:
            name = names[target]
            (part,) = estimates[name].deciding
            units[target], rows[target] = part.deciding_df + 1.0, part.row_count
            readings[target, SHIPPED] = reading_of(estimates[name])
            readings[target, FIRST_ORDER] = reading_of(plain[name])
        elif target == CURVE:
            model = result.effect_curve().model
            grid = {name: np.array([value]) for name, value in laws.CURVE_POINT.items()}
            phi = model.design(grid)[0]
            design = estimates[names["V"]].deciding[0].design
            units[target] = float(design.deciding_dfs(phi[None, :])[0]) + 1.0
            rows[target] = float(design.row_counts(phi[None, :])[0])
            readings[target, SHIPPED] = _point(model)
            readings[target, FIRST_ORDER] = _point(
                _first_order_curve(model, list(plain.values()), frame)
            )
        else:
            truth = {names[short]: value for short, value in laws.truths(cell.law).items()}
            units[target] = rows[target] = math.nan
            readings[target, SHIPPED] = joint_reading(result, estimates, truth)
            readings[target, FIRST_ORDER] = joint_reading(result, plain, truth)
    return readings, units, rows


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
        frame = laws.draw(cell.law, rngs(attempt))
        try:
            with warnings.catch_warnings(), _recorded() as curves:
                warnings.simplefilter("ignore")
                result = laws.fit(cell.law, frame)
        except CleverlyError as error:
            lost[near.refusal_kind(error)] += 1
            continue
        if not all(estimate.supplies_inference for estimate in result.estimates.values()):
            lost["withheld"] += 1
            continue
        readings, units, rows = read_fit(cell, result, curves, frame)
        return Kept(readings, units, rows, followers(cell, frame), attempt + 1, lost)
    raise AssertionError(f"{cell.name}: no attempt of {MAX_ATTEMPTS} was kept; lost {lost}")


def truth_of(cell: Cell, target: str) -> float:
    """The truth of a coefficient or curve point, and the tested terms of a joint test."""
    own = laws.truths(cell.law)
    if target == JOINT:
        return float(len(own) - 1)
    if target == CURVE:
        return own["one"] + sum(own[name] * value for name, value in laws.CURVE_POINT.items())
    return float(own[target])


# ---- the gates and the readings ------------------------------------------------------------------

GATE_COLUMNS: Final[tuple[str, ...]] = near.GATE_COLUMNS


def split_name(cell: str, cells: Mapping[str, Any] = CELLS) -> tuple[Any, str, str]:
    """The cell, target and reading of a published property cell."""
    name, target, reading = cell.split("__")
    return cells[name], target, reading


def coverage_passes(cell: Cell, target: str, interval: Interval) -> bool:
    """Whether the coverage interval of a target meets its band."""
    return interval.within(*cell.band(target))


def joint_passes(interval: Interval) -> bool:
    """Whether a rejection-rate interval meets :data:`JOINT_BAND`."""
    return interval.within(*JOINT_BAND)


def gate_table(
    rows: pd.DataFrame, cells: Mapping[str, Any] = CELLS, record: StudyRecord | None = None
) -> pd.DataFrame:
    """Every declared gate on the property rows: one row per gate and property cell.

    Parameters
    ----------
    rows : pandas.DataFrame
        The property rows, with the side columns of the properties module.
    cells : Mapping of str to Cell
        The declared cells, of this study or of one that shares its gates.
    record : StudyRecord or None
        The study whose confidence level and bootstrap streams the gates read, ``None`` for this one.

    Returns
    -------
    pandas.DataFrame
        :data:`GATE_COLUMNS`. ``cell`` is the property cell the gate decides.
    """
    record = STUDY if record is None else record
    level = record.margins.confidence_level
    groups = dict(tuple(rows.groupby("cell", sort=False)))
    out: list[tuple[Any, ...]] = []

    def rate(name: str, column: str) -> tuple[float, Interval]:
        hits = groups[name][column].to_numpy()
        interval = clopper_pearson(int(hits.sum()), len(hits), confidence_level=level)
        return float(hits.mean()), interval

    def add(gate: str, name: str, value: float, interval: Any, band: Any, passed: bool) -> None:
        out.append((gate, name, value, *interval, *band, bool(passed)))

    none = (math.nan, math.nan)
    for label, group in groups.items():
        name = str(label)
        cell, target, reading = split_name(name, cells)
        role = cell.role(target, reading)
        if role == "diagnostic":
            continue
        if target == JOINT:
            value, interval = rate(name, "rejected")
            ends = (interval.low, interval.high)
            if role == "control":
                passed = not joint_passes(interval) and interval.low > ALPHA
                add("joint_control", name, value, ends, JOINT_BAND, passed)
                continue
            add("joint", name, value, ends, JOINT_BAND, joint_passes(interval))
        elif target in cell.gated:
            psi, se = group["estimate"].to_numpy(float), group["std_error"].to_numpy(float)
            if role == "control" and reading != FIRST_ORDER:
                # A correction that counts the leverage twice reports too large a standard error.
                ratio = near.rms_ratio_interval(
                    psi, se, seed=stream_seed(record, "rms_ratio", name)
                )
                passed = not ratio.within(*SE_RATIO_BAND) and ratio.low > 1.0
                ends = (ratio.low, ratio.high)
                add("se_control", name, near.rms_ratio(psi, se), ends, SE_RATIO_BAND, passed)
                continue
            value, interval = rate(name, "covered")
            ends = (interval.low, interval.high)
            passed = coverage_passes(cell, target, interval)
            if role == "control":
                passed = not passed and interval.high < NOMINAL
                add("control", name, value, ends, cell.band(target), passed)
                continue
            add("coverage", name, value, ends, cell.band(target), passed)
            ratio = near.rms_ratio_interval(psi, se, seed=stream_seed(record, "rms_ratio", name))
            passed = ratio.within(*SE_RATIO_BAND)
            ends = (ratio.low, ratio.high)
            add("se_ratio", name, near.rms_ratio(psi, se), ends, SE_RATIO_BAND, passed)
        if target in cell.widths:
            plain = groups[property_cell(cell.name, target, FIRST_ORDER)]
            pair = group[["replicate", "width"]].merge(
                plain[["replicate", "width"]], on="replicate", suffixes=("", "_plain")
            )
            width = float(pair["width"].mean() / pair["width_plain"].mean())
            limit = (math.nan, WIDTH_LIMIT)
            add("width", name, width, none, limit, width < WIDTH_LIMIT)
        if target == JOINT or target in cell.gated:
            attempts = float(group["fit_attempts"].sum())
            share = float((group["lost_withheld"] + group["lost_unclassified"]).sum()) / attempts
            limit = (math.nan, WITHHELD_LIMIT)
            add("withheld", name, share, none, limit, share <= WITHHELD_LIMIT)
    return pd.DataFrame(out, columns=list(GATE_COLUMNS))


def share(record: dict[str, Any], name: str, count: float, total: int) -> None:
    """Add a share and its binomial Monte Carlo error to a row of a table."""
    value = count / total if total else math.nan
    record[f"share_{name}"] = value
    record[f"se_{name}"] = math.sqrt(value * (1 - value) / total) if total else math.nan


def attempt_table(rows: pd.DataFrame, cells: Mapping[str, Any] = CELLS) -> pd.DataFrame:
    """What each fit set's coverage leaves out, one row per fit set.

    ``share_<reason>`` is over the attempts, and each ``se_`` column is the binomial Monte Carlo error
    of its share.
    """
    out = []
    for cell in cells.values():
        widest = max(cell.targets, key=cell.replicates)
        group = rows.loc[rows["cell"] == property_cell(cell.name, widest)]
        if group.empty:
            raise RuntimeError(f"no rows for {cell.name}")
        kept, attempts = len(group), int(group["fit_attempts"].sum())
        record: dict[str, Any] = {"cell": cell.name, "kept": kept, "attempts": attempts}
        share(record, "kept", kept, attempts)
        for reason in LOST:
            share(record, reason, int(group[f"lost_{reason}"].sum()), attempts)
        out.append(record)
    return pd.DataFrame(out)


def count_table(rows: pd.DataFrame, cells: Mapping[str, Any] = CELLS) -> pd.DataFrame:
    """What decides each target, and its coverage by that count.

    One row per coefficient or curve point, with the median of the deciding rows or clusters (units), the
    share of fits that read a t and the coverage below and from :data:`ROW_FLOOR` deciding rows.
    A joint test has its rejection rates at 0.05 and 0.01. A cell of ``LTMLE(msm=)`` also gives the
    coverage where a regimen has no thin follower.
    """
    out = []
    groups = dict(tuple(rows.groupby("cell", sort=False)))
    for cell in cells.values():
        for target in cell.targets:
            for reading in [own for name, own in cell.pairs if name == target]:
                group = groups[property_cell(cell.name, target, reading)]
                size = len(group)
                record: dict[str, Any] = {
                    "cell": cell.name, "target": target, "reading": reading, "kept": size,
                    "median_units": float(group["units"].median()),
                    "median_rows": float(group["deciding_rows"].median()),
                }  # fmt: skip
                share(record, "t_reference", int(group["reference_df"].notna().sum()), size)
                if target == JOINT:
                    share(record, "rejected_05", int(group["rejected"].sum()), size)
                    share(record, "rejected_01", int((group["pvalue"] < 0.01).sum()), size)
                else:
                    share(record, "covered", int(group["covered"].sum()), size)
                    few = group["deciding_rows"] < ROW_FLOOR
                    for name, part in (("below", group[few]), ("from", group[~few])):
                        record[f"kept_{name}_floor"] = len(part)
                        share(
                            record, f"covered_{name}_floor", int(part["covered"].sum()), len(part)
                        )
                    gap = group[group["followers"] == 0]
                    record["kept_no_follower"] = len(gap)
                    share(record, "covered_no_follower", int(gap["covered"].sum()), len(gap))
                out.append(record)
    return pd.DataFrame(out)


# ---- the record and the primary phase ------------------------------------------------------------

#: The primary phase: the gated coefficients of the thin cells, on this study's replicate seeds. It
#: reads the shared truth gates (bias, a 0.90 coverage floor), as every study does.
PRIMARY_REPLICATES: Final[int] = 2_000
PRIMARY_N: Final[int] = 2_000
GATES_FILE: Final[str] = "gates.csv"
#: The columns of the property rows that :func:`gate_table` reads.
GATE_READS: Final[tuple[str, ...]] = (
    "cell",
    "replicate",
    "estimate",
    "std_error",
    "covered",
    "rejected",
    "width",
    "fit_attempts",
    "lost_withheld",
    "lost_unclassified",
)
ATTEMPTS_FILE: Final[str] = "attempts.csv"
COUNTS_FILE: Final[str] = "counts.csv"


def _coefficients(cell: Cell) -> tuple[str, ...]:
    return tuple(name for name in cell.gated if name != CURVE)


SCENARIOS: Final[Mapping[str, tuple[str, ...]]] = {
    name: _coefficients(cell)
    for name, cell in CELLS.items()
    if cell.kind == "thin" and _coefficients(cell)
}

STUDY = StudyRecord(
    name="projection coefficients with few deciding rows",
    slug="projection-thin-cells",
    artifacts=ROOT / "tests" / "canonical" / "projection_thin_cells",
    document="docs/technical-reference/method-evidence/projection-thin-cells.md",
    anchor="projection-coefficients-with-few-deciding-rows",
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
        "tests/studies/projection_thin_cells.py",
        "tests/studies/projection_thin_cells_law.py",
        "tests/studies/projection_thin_cells_properties.py",
        "tests/studies/snmm_near_floor.py",
        "tests/studies/snmm_cell_floor.py",
        "tests/studies/known_sample_weights_law.py",
        "tests/studies/known_sample_weights_pilot.py",
        "tests/studies/repeated_sizing.py",
    ),
    runner_module="tests.studies.projection_thin_cells",
    properties_module="tests.studies.projection_thin_cells_properties",
    property_cells=PROPERTY_CELLS,
    property_artifacts=(GATES_FILE, ATTEMPTS_FILE, COUNTS_FILE),
    # ``rows_hazard`` and ``rows_competing`` read red since X343, as declared before their rerun.
    publication_policy="reporting",
)

CONFIGURATION: Final[Mapping[str, Any]] = {
    "fit": f"one split of {laws.N_FOLDS} folds (the hazard cells in sample), simultaneous=False",
    "learners": "outcome regressions on the terms of the law; the treatment mechanism declared",
    "kept_fit": "the first attempt of the replicate's stream that returns with every interval",
    "control": "the same fit on its first-order curve, at the reference of the whole fit",
    "cells": {
        cell.name: {
            "clusters": 0 if cell.law.clusters is None else len(cell.law.clusters),
            "n": cell.n,
            "thin_rows": cell.law.rows * cell.law.share,
            "kept": cell.kept,
            "gated": list(cell.gated),
            "joint": cell.joint,
            "widths": list(cell.widths),
        }
        for cell in CELLS.values()
    },
    "coverage_bands": {kind: list(band) for kind, band in COVERAGE_BANDS.items()},
    "joint_band": list(JOINT_BAND),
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
    truths = {name: truth_of(cell, name) for name in SCENARIOS[scenario]}
    return laws.draw(cell.law, _primary_rng(seed, 0)), truths


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """The first attempt of primary replication ``replicate``, from this study's seed."""
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def primary_row(
    subject: str,
    cell: Cell,
    replicate: int,
    estimand: str,
    truth: float,
    reading: Mapping[str, float],
) -> dict[str, Any]:
    """One replication row: the shipped reading of one estimand of a primary kept fit."""
    return {
        "implementation": subject,
        "scenario": cell.name,
        "replicate": replicate,
        "n": cell.n,
        "estimand": estimand,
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


def primary_rows(scenario: str, replicate: int) -> list[dict[str, Any]]:
    """The replication rows of one primary kept fit."""
    cell = CELLS[scenario]
    seed = replicate_seed(STUDY, scenario, replicate)
    kept = kept_fit(cell, functools.partial(_primary_rng, seed))
    rows = []
    for name in SCENARIOS[scenario]:
        reading, truth = kept.readings[name, SHIPPED], truth_of(cell, name)
        rows.append(primary_row(SUBJECT, cell, replicate, name, truth, reading))
    return rows


def _primary_draw(key: tuple[str, int, int]) -> pd.DataFrame:
    """The first attempt's sample, drawn outside the fit so that a defect of the law stops the run."""
    return draw_from_seed(key[0], key[2], replicate_seed(STUDY, key[0], key[1]))[0]


def _primary_fit(key: tuple[str, int, int], drawn: Any) -> list[dict[str, Any]]:
    return primary_rows(key[0], key[1])


def shard_keys(
    replicates: int,
    shard: tuple[int, int] | None = None,
    scenarios: Sequence[str] = tuple(SCENARIOS),
) -> list[tuple[str, int]]:
    """The ``(scenario, replicate)`` keys of a run, or of one shard of it (:func:`in_shard`)."""
    return [
        (scenario, index)
        for scenario in scenarios
        for index in range(replicates)
        if replication.in_shard(index, shard)
    ]


def draw_and_fit(
    *,
    replicates: int,
    n: int,
    n_jobs: int = STUDY_JOBS,
    shard: tuple[int, int] | None = None,
    scenarios: Sequence[str] = tuple(SCENARIOS),
) -> replication.PhaseResult:
    """Fit every declared primary replication, or one shard of them, one checkpoint per key."""
    if n != PRIMARY_N:
        raise ValueError(f"the study is declared at n = {PRIMARY_N}, not {n}")
    outcomes = replication.fit_primary(
        [(scenario, index, n) for scenario, index in shard_keys(replicates, shard, scenarios)],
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
    "count_table",
    "draw_and_fit",
    "gate_table",
    "shard_keys",
]
