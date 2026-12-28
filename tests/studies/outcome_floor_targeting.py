r"""Evidence for the targeting floor of the outcome scale (``outcome-floor-targeting``, X337).

A targeting step moves predictions on the logit scale, so it keeps them inside a pair
``[lower, upper]`` of the unit interval. A fixed pair of .0005 and .9995 does no harm to a mean
near one half. It replaces most predictions where the outcome's declared range is a thousand times its
values, or where the event is rare, and the estimate is then biased by up to a standard deviation.
``submodel_alpha="auto"`` lowers the floor with the events and the residuals of the sample
(:func:`~cleverly.utils.bounds.resolve_outcome_floor`). The study asks whether that floor removes the bias,
keeps the interval calibrated, and stays high enough to hold a learner that memorizes.

:mod:`tests.studies.outcome_floor_targeting_law` states the laws and the fits.

================  ==============================================  =======  ========  ===============
cell              law and fit                                     n        kept      gate
================  ==============================================  =======  ========  ===============
``cost``          cost up to 1,000,000, true outcome function     5,000    4,000     bias
``cost_fitted``   the same with two fitted models                 20,000   12,800    calibration
``rare``          risks .0001 and .02, true risks                 20,000   4,000     bias
``hazard``        six visits, true hazards, risks 1 and 6         20,000   4,000     bias
``hazard_fitted`` the same with two fitted models                 20,000   6,400     calibration
``tree_1000``     tree hazards, six visits, few events            1,000    3,000     stability
``tree_2000``     the same                                        2,000    3,000     stability
``tree_4000``     the same with hazards e² times lower            4,000    3,000     stability
``tree_early``    tree hazards, first hazard .001, then .05       12,000   3,000     stability
``tree_onestep``  the same at .0015, one walk for all risks       8,000    3,000     stability
``tree_causes``   two causes and the separable walk               6,000    3,000     stability
``cost_visits``   ``cost`` with no effect and two visits          5,000    4,000     bias
``msm_arm``       working model, arm risks .002 and .3            50,000   4,000     bias
``near_4000``     1-nearest-neighbour risks, .005 in one arm      4,000    2,000     spread
``near_20000``    the same at .001                                20,000   2,000     spread
``near_fixed``    risks .0002 and .9998, true risks               100,000  9,000     bias
``pricing_2``     law P of ``mtp-pricing``, two nodes             5,000    3,600     policy variance
``pricing_5``     the same, five nodes                            5,000    6,000     policy variance
``visits_tree``   two visits, unpruned trees                      4,000    1,000     none
``visits_near``   two visits, 1-nearest-neighbour regressions     4,000    1,000     none
``visits_fixed``  ``near_fixed`` with two visits                  20,000   1,000     none
================  ==============================================  =======  ========  ===============

**Readings.** One sample of a cell is fitted once for each floor. ``auto`` is the shipped rule.
``fixed`` is the pair of .0005 and .9995, clipped after every step. ``tiny`` is the pair at 1e-9.
``no_residual`` is the rule without its residual term. ``start`` is the untargeted plug-in of the fit
at ``auto``, for a walk that stops where it started. ``wald``, ``narrow`` and ``wide`` are the intervals
of the pricing cells on the influence-curve standard error, and on the policy-weighted one times .60
and 1.40.

**The rule under test** is frozen with this declaration, and a later change of it needs new draws. The
pair is that of :func:`~cleverly.utils.bounds.resolve_outcome_floor` and
:func:`~cleverly.utils.bounds.resolve_hazard_floors`, at most .0005 from either end. A hazard walk may end at a
loss of up to .1% above that of its start, and a step past that limit is refused
(:func:`frozen_rule`).

**Gates** (:func:`gate_table`, published as ``gates.csv``), fixed in the plan. Every interval has 99%
confidence.

* *bias*: the interval of the mean error over the SD of the estimate lies inside ±.15, for each arm mean
  and the difference (``ey0`` alone in ``msm_arm``, the difference alone in ``near_fixed``). The
  treatment model is wrong in these cells on purpose, so no coverage is claimed for them.
* *bias_control*: the same interval at the declared control lies wholly outside ±.15.
* *se_ratio* and *coverage*: the interval of the mean SE over the SD of the estimate lies in
  [.93, 1.07], and that of the coverage in [.92, .98]. A withheld interval is a miss.
* *runaway*: a fit that raises, or that puts any risk above .5, is a runaway. The one-sided upper limit
  of its rate is at most 1%.
* *converged_runaway*: the same limit for runaways that report convergence is at most .5%.
* *converged_share*: the one-sided lower limit of the share that converges, minus the share at
  ``fixed`` on the same samples, is above -.05.
* *mean_difference*: at the last horizon the interval of the mean difference from ``fixed``, over the SD
  at ``fixed``, lies inside ±.35. It reads the samples where neither fit runs away, so a runaway at
  ``fixed`` cannot widen the SD and loosen the gate.
* *start_control*: a walk that returns its start fails *mean_difference* at one named risk (the
  untreated risk, and in ``tree_causes`` the untreated risk of relapse), with that interval wholly
  outside its limits. The convergence of such a walk is not read, so the control shows that the mean
  sees it.
* *spread*: the SD over the SD at ``fixed`` on the same samples has an upper end of at most 1.10
  (``near_4000``) and 1.25 (``near_20000``).
* *bias_difference*: the interval of the mean difference from ``fixed``, over the SD at ``fixed``, lies
  inside ±.25.
* *spread_control*: at ``tiny`` the lower end of the SD ratio is above the limit of *spread*.
* *policy_bias*, *policy_coverage*, *policy_se_ratio*, *policy_nominal*: the gates of
  ``mtp-policy-variance`` on its option rows: a bias inside ±.25 SD, a coverage of at least .90, a lower
  end of the SE ratio in [.93, 1.25], and at five nodes a coverage interval that reaches .95.
* *policy_coverage_control*, *policy_wald_control*, *policy_ratio_control*: ``narrow`` covers less than
  .90, and at five nodes ``wald`` covers less than .95 and ``wide`` has an SE ratio above 1.25.

**What the cells cannot show.** In ``near_4000`` the low arm has about six events, so the pair of the rule
is mostly at the cap. That cell reads what the rule changes there, which is the clip after each step
that it drops. ``near_20000`` reads the lower floor. In ``tree_early`` few walks converge at either
floor, and in ``tree_causes`` hardly any, so there the two gates on convergence show little. The evidence of
those cells is *runaway* and *mean_difference*.

A fit that raises is a runaway in the tree hazard cells. Elsewhere it is a failure, and no failure is
allowed.

**Red reading,** declared before the run. A red *bias* with a red control says that the law does not
show the defect. A red *bias* alone says that the floor is still too high: read ``lower`` in
``readings.csv``. A red *runaway*, or a red *spread* in ``near_20000``, says that the floor is too low for a
learner that memorizes. A red *spread* in ``near_4000`` says that such a learner needs the clip after each
step. A red *converged_share* with a green *runaway* points at the likelihood check of the hazard walk
and not at the floor. Red calibration in ``hazard_fitted`` with green *bias* in ``hazard`` points at the
number of events. No red gate moves a band, a size, a law or a seed.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Final

import numpy as np
import pandas as pd

from cleverly.longitudinal import hazard
from cleverly.utils.bounds import OUTCOME_FLOOR_CAP
from cleverly.validation._failures import recordable
from tests.parallel import STUDY_JOBS
from tests.studies import outcome_floor_targeting_law as laws
from tests.studies.evidence import replication
from tests.studies.evidence.inference import Interval, clopper_pearson, student_interval
from tests.studies.evidence.properties import paired_spread_ratio_interval, ratio_intervals
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS
from tests.studies.evidence.seeds import draw_replicate, replicate_seed, stream_seed
from tests.studies.outcome_floor_targeting_law import Law

SEED: Final[int] = 2026122501
RESAMPLING_SEED: Final[int] = 2026122502
#: The root of the property draws; :func:`sample_rng` spawns every sample from it.
PROPERTY_SEED: Final[int] = 2026122503
#: The root of a smoke's property draws, so a smoke never draws a declared sample.
SMOKE_SEED: Final[int] = 2026122504
#: The root of the size pilot, which is no part of the evidence.
PILOT_SEED: Final[int] = 2026122505

SUBJECT: Final[str] = "cleverly-outcome-floor-targeting"
FAMILY: Final[str] = "outcome_floor"

# ---- the cells -----------------------------------------------------------------------------------

AUTO: Final[str] = "auto"
FIXED: Final[str] = "fixed"
TINY: Final[str] = "tiny"
NO_RESIDUAL: Final[str] = "no_residual"
START: Final[str] = "start"
WALD: Final[str] = "wald"
NARROW: Final[str] = "narrow"
WIDE: Final[str] = "wide"
#: What ``narrow`` and ``wide`` multiply the policy-weighted standard error by.
FACTORS: Final[Mapping[str, float]] = {NARROW: 0.60, WIDE: 1.40}
#: The target of a tree hazard cell that is no risk: its estimate is the largest risk of the fit.
FIT: Final[str] = "fit"
#: The estimate of every risk of a fit that raised.
RAISED: Final[float] = 1.0
RUNAWAY: Final[float] = 0.5

ARMS: Final[tuple[str, ...]] = ("ey1", "ey0", "ate")
REPORTED: Final[int] = 1_000


@dataclass(frozen=True)
class Cell:
    """One set of samples, each fitted once for every floor.

    Parameters
    ----------
    name : str
        The cell.
    kind : {"bias", "calibration", "stability", "spread", "policy", "reported"}
        Which gates read it.
    code : int
        Its seed key.
    n, kept : int
        Rows of a sample, and samples.
    law : Law
        What it draws and fits.
    gated : tuple of str
        The targets the gates read at ``auto``.
    controls : Mapping
        The targets that must fail, by reading.
    other : Mapping
        The further readings, each with its samples: a control can need few and be slow to fit.
    limit : float
        The limit of the *spread* gate.
    """

    name: str
    kind: str
    code: int
    n: int
    kept: int
    law: Law
    gated: tuple[str, ...] = ()
    controls: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    other: Mapping[str, int] = field(default_factory=dict)
    limit: float = math.nan

    @functools.cached_property
    def truths(self) -> dict[str, float]:
        """The truth of every target; the largest risk for :data:`FIT`."""
        own = self.law.truths()
        return {**own, FIT: max(own.values())} if self.kind == "stability" else own

    @property
    def targets(self) -> tuple[str, ...]:
        return tuple(self.truths)

    @property
    def readings(self) -> tuple[str, ...]:
        """Every reading, ``auto`` first."""
        return (AUTO, *self.other)

    @property
    def floors(self) -> tuple[str, ...]:
        """The readings that are a fit of their own."""
        return tuple(name for name in self.readings if name in laws.ALPHA)

    def samples(self, reading: str) -> int:
        """The samples that carry ``reading``."""
        return self.kept if reading == AUTO else self.other[reading]


def _bias(
    name: str,
    code: int,
    n: int,
    kept: int,
    law: Law,
    controls: Mapping[str, tuple[str, ...]] | None = None,
    *,
    gated: tuple[str, ...] = ARMS,
    samples: int | None = None,
) -> Cell:
    controls = controls or {}
    other = dict.fromkeys(controls, kept if samples is None else samples)
    return Cell(name, "bias", code, n, kept, law, gated, controls, other)


def _stable(name: str, code: int, n: int, law: Law) -> Cell:
    last = max(law.horizons)  # type: ignore[attr-defined]
    gated = tuple(x for x in law.truths() if x.endswith(f"_t{last}") and not x.startswith("ate"))
    shown = f"ey0_t{last}" if f"ey0_t{last}" in gated else f"a0_relapse_t{last}"
    return Cell(
        name, "stability", code, n, 3_000, law, (FIT, *gated), {START: (shown,)},
        {FIXED: 3_000, START: 3_000},
    )  # fmt: skip


def _policy(name: str, code: int, kept: int, nodes: int) -> Cell:
    targets = ("ey", "ate")
    controls = {NARROW: targets} | ({WALD: targets, WIDE: targets} if nodes == 5 else {})
    other = dict.fromkeys((WALD, NARROW, WIDE), kept)
    return Cell(name, "policy", code, 5_000, kept, laws.Pricing(nodes), targets, controls, other)


def _survival(first: float, later: float, hazards: Any) -> Law:
    return laws.Survival(
        visits=6, horizons=(1, 6), first=first, later=later, slope=1.3, effect=0.5, cap=1.0,
        hazards=hazards,
    )  # fmt: skip


def _trees(level: float) -> Law:
    base = math.exp(level)
    return laws.Survival(
        visits=6, horizons=(6,), first=base, later=base, slope=1.3, effect=0.5, cap=0.5,
        hazards="tree",
    )  # fmt: skip


def _early(first: float, **settings: Any) -> Law:
    return laws.Survival(
        visits=4, horizons=(1, 4), first=first, later=0.05, slope=0.8, effect=0.3, cap=0.6,
        hazards="tree", **settings,
    )  # fmt: skip


#: The step of the one-step and the separable walks. At the library's .001 a walk of tree hazards can
#: reach its limit of 20,000 steps.
STEP_SIZE: Final[float] = 0.01
_RARE_BASE: Final[float] = math.exp(-8.0)
_RISKS: Final[tuple[str, ...]] = tuple(f"{arm}_t{t}" for t in (1, 6) for arm in ARMS)


def _cells() -> dict[str, Cell]:
    pairs = {FIXED: 2_000, TINY: 2_000}
    cells = (
        _bias("cost", 1, 5_000, 4_000, laws.PointCost(), {FIXED: ("ey0", "ate")}),
        Cell("cost_fitted", "calibration", 2, 20_000, 12_800, laws.PointCost(fitted=True), ARMS),
        _bias("rare", 3, 20_000, 4_000, laws.RARE, {FIXED: ("ey1", "ate")}),
        _bias(
            "hazard", 4, 20_000, 4_000, _survival(5 * _RARE_BASE, _RARE_BASE, "true"),
            {FIXED: ("ey0_t6",)}, gated=_RISKS, samples=100,
        ),
        Cell(
            "hazard_fitted", "calibration", 5, 20_000, 6_400,
            _survival(5 * _RARE_BASE, _RARE_BASE, "fitted"), _RISKS,
        ),
        _stable("tree_1000", 6, 1_000, _trees(-5.0)),
        _stable("tree_2000", 7, 2_000, _trees(-5.0)),
        _stable("tree_4000", 8, 4_000, _trees(-7.0)),
        _stable("tree_early", 9, 12_000, _early(0.001)),
        _stable("tree_onestep", 10, 8_000, _early(0.0015, walk="one_step", step_size=STEP_SIZE)),
        _stable("tree_causes", 11, 6_000, laws.Competing(step_size=STEP_SIZE)),
        _bias("cost_visits", 12, 5_000, 4_000, laws.TwoVisits("cost"), {FIXED: ("ey0",)}),
        _bias(
            "msm_arm", 13, 50_000, 4_000, laws.PointArms(0.3, 0.002, neighbours=False),
            gated=("intercept",),
        ),
        Cell(
            "near_4000", "spread", 14, 4_000, 2_000, laws.PointArms(0.05, 0.005, neighbours=True),
            ("ey0",), {TINY: ("ey0",)}, pairs, 1.10,
        ),
        Cell(
            "near_20000", "spread", 15, 20_000, 2_000,
            laws.PointArms(0.05, 0.001, neighbours=True), ("ey0",), {TINY: ("ey0",)}, pairs, 1.25,
        ),
        _bias(
            "near_fixed", 16, 100_000, 9_000, laws.NEAR_FIXED, {NO_RESIDUAL: ("ate",)},
            gated=("ate",),
        ),
        _policy("pricing_2", 17, 3_600, 2),
        _policy("pricing_5", 18, 6_000, 5),
        *(
            Cell(name, "reported", code, n, REPORTED, laws.TwoVisits(law), other=other)  # type: ignore[arg-type]
            for name, code, n, law, other in (
                ("visits_tree", 19, 4_000, "tree", dict.fromkeys(pairs, REPORTED)),
                ("visits_near", 20, 4_000, "neighbour", dict.fromkeys(pairs, REPORTED)),
                ("visits_fixed", 21, 20_000, "near_fixed", {NO_RESIDUAL: REPORTED}),
            )
        ),
    )  # fmt: skip
    return {cell.name: cell for cell in cells}


CELLS: Final[Mapping[str, Cell]] = _cells()

# ---- the limits ----------------------------------------------------------------------------------

BIAS_BAND: Final[tuple[float, float]] = (-0.15, 0.15)
SE_RATIO_BAND: Final[tuple[float, float]] = (0.93, 1.07)
COVERAGE_BAND: Final[tuple[float, float]] = (0.92, 0.98)
RUNAWAY_LIMIT: Final[float] = 0.01
CONVERGED_RUNAWAY_LIMIT: Final[float] = 0.005
CONVERGED_SLACK: Final[float] = -0.05
MEAN_BAND: Final[tuple[float, float]] = (-0.35, 0.35)
SPREAD_BIAS_BAND: Final[tuple[float, float]] = (-0.25, 0.25)
POLICY_BIAS_BAND: Final[tuple[float, float]] = (-0.25, 0.25)
POLICY_COVERAGE: Final[float] = 0.90
POLICY_RATIO_BAND: Final[tuple[float, float]] = (0.93, 1.25)
NOMINAL: Final[float] = 0.95

# ---- the property cells --------------------------------------------------------------------------


def property_cell(cell: str, target: str, reading: str = AUTO) -> str:
    """The published name of one reading of one target."""
    return f"{cell}__{target}__{reading}"


def readings_of(cell: Cell) -> tuple[tuple[str, str], ...]:
    """The ``(target, reading)`` pairs of a cell, in published order."""
    return tuple((target, reading) for reading in cell.readings for target in cell.targets)


def role_of(cell: Cell, target: str, reading: str) -> str:
    """``positive`` for a gated row, ``control`` for a gated control, else ``diagnostic``."""
    if reading == AUTO and target in cell.gated:
        return "positive"
    return "control" if target in cell.controls.get(reading, ()) else "diagnostic"


def split_name(cell: str) -> tuple[Cell, str, str]:
    """The cell, target and reading of a published property cell."""
    name, target, reading = cell.split("__")
    return CELLS[name], target, reading


PROPERTY_CELLS: Final[Mapping[str, tuple[str, ...]]] = {
    FAMILY: tuple(
        property_cell(cell.name, *pair) for cell in CELLS.values() for pair in readings_of(cell)
    )
}


def frozen_rule() -> dict[str, float]:
    """The constants of the rule that the declaration freezes, as the library holds them."""
    return {"cap": OUTCOME_FLOOR_CAP, "loss_slack": hazard._LOSS_SLACK}


# ---- one sample ----------------------------------------------------------------------------------


def sample_rng(cell: str, replicate: int, root: int = PROPERTY_SEED) -> np.random.Generator:
    """The generator of one sample: a function of its key alone, 128 bits wide."""
    key = (CELLS[cell].code, replicate)
    return np.random.default_rng(np.random.SeedSequence(entropy=root, spawn_key=key))


#: What a row says of its fit, beside the shared columns.
SIDE_COLUMNS: Final[tuple[str, ...]] = (
    "withheld", "raised", "converged", "limited", "runaway", "steps", "lower", "upper", "few_events",
)  # fmt: skip


def _row(psi: float, truth: float, se: float, low: float, high: float) -> dict[str, float]:
    return {
        "estimate": psi,
        "std_error": se,
        "covered": int(low <= truth <= high),
        "rejected": int(not low <= 0.0 <= high),
    }


def _fit_columns(read: laws.Reading | None, runaway: bool) -> dict[str, Any]:
    if read is None:
        none = {"steps": 0, "lower": math.nan, "upper": math.nan, "few_events": 0}
        return {"raised": 1, "converged": 0, "limited": 0, "runaway": 1, **none}
    return {
        "raised": 0,
        "converged": int(read.converged),
        "limited": int(read.limited),
        "runaway": int(runaway),
        "steps": read.steps,
        "lower": read.lower,
        "upper": read.upper,
        "few_events": int(read.few_events),
    }


def _bare(psi: float) -> dict[str, float]:
    """A value that has no interval. The replicate schema asks for a finite standard error."""
    return {"estimate": psi, "std_error": 1.0, "covered": 0, "rejected": 0, "withheld": 0}


def _library(cell: Cell, read: laws.Reading) -> dict[str, dict[str, float]]:
    """The library's estimate and interval of each target. A withheld interval covers nothing."""
    out = {}
    for target, (psi, se, low, high, supplied) in read.estimates.items():
        if supplied:
            row = {**_row(psi, cell.truths[target], se, low, high), "withheld": 0}
        else:
            row = {**_bare(psi), "std_error": math.nan, "withheld": 1}
        out[target] = row
    return out


def _risks(values: Mapping[str, float]) -> dict[str, float]:
    """Every risk of a stability cell, and the largest one as :data:`FIT`."""
    return {**values, FIT: max(x for name, x in values.items() if not name.startswith("ate"))}


def _with_contrasts(cell: Cell, start: Mapping[str, float]) -> dict[str, float]:
    out = dict(start)
    for target in cell.law.truths():
        if target.startswith("ate_"):
            out[target] = start[target.replace("ate", "ey1")] - start[target.replace("ate", "ey0")]
    return out


def _stability_rows(cell: Cell, frame: pd.DataFrame, readings: tuple[str, ...]) -> dict[Any, Any]:
    out: dict[Any, Any] = {}
    shipped: laws.Reading | None = None
    for floor in cell.floors:
        if floor not in readings:
            continue
        try:
            read: laws.Reading | None = cell.law.fit(frame, floor)
        except Exception as error:
            if not recordable(error):
                raise
            read = None
        if read is not None and not all(math.isfinite(x[0]) for x in read.estimates.values()):
            read = None
        shipped = read if floor == AUTO else shipped
        if read is None:
            values = {name: _bare(RAISED) for name in cell.targets}
        else:
            values = _library(cell, read)
            values[FIT] = _bare(_risks({k: v[0] for k, v in read.estimates.items()})[FIT])
        side = _fit_columns(read, runaway=values[FIT]["estimate"] > RUNAWAY)
        out |= {(name, floor): {**values[name], **side} for name in cell.targets}
    if START in readings:
        # A walk that stops where it started reports that it did not converge.
        start = None if shipped is None else _risks(_with_contrasts(cell, shipped.start))
        side = _fit_columns(shipped, runaway=start is not None and start[FIT] > RUNAWAY)
        side["converged"] = 0
        out |= {
            (name, START): {**_bare(RAISED if start is None else start[name]), **side}
            for name in cell.targets
        }
    return out


def _policy_rows(cell: Cell, frame: pd.DataFrame, readings: tuple[str, ...]) -> dict[Any, Any]:
    read = cell.law.fit(frame, AUTO)
    side = _fit_columns(read, runaway=False)
    rows = {(name, AUTO): {**row, **side} for name, row in _library(cell, read).items()}
    for reading in readings:
        if reading == AUTO:
            continue
        for name, (psi, se, _, _, supplied) in read.estimates.items():
            own = read.start[name] if reading == WALD else FACTORS[reading] * se
            half = laws.policy_variance.CRITICAL * own
            row = _row(psi, cell.truths[name], own, psi - half, psi + half)
            rows[name, reading] = {**row, "withheld": int(not supplied), **side}
    return rows


def fit_sample(
    cell: Cell, frame: pd.DataFrame, readings: tuple[str, ...] | None = None
) -> dict[tuple[str, str], dict[str, Any]]:
    """Every row of one sample by ``(target, reading)``, with :data:`SIDE_COLUMNS`.

    A fit that raises in a stability cell is a runaway there. Elsewhere its error is the caller's.
    """
    readings = cell.readings if readings is None else readings
    if cell.kind == "stability":
        return _stability_rows(cell, frame, readings)
    if cell.kind == "policy":
        return _policy_rows(cell, frame, readings)
    out = {}
    for floor in readings:
        read = cell.law.fit(frame, floor)
        side = _fit_columns(read, runaway=False)
        out |= {(name, floor): {**row, **side} for name, row in _library(cell, read).items()}
    return out


# ---- the gates -----------------------------------------------------------------------------------

GATE_COLUMNS: Final[tuple[str, ...]] = (
    "gate", "cell", "value", "ci_lower", "ci_upper", "limit_low", "limit_high", "passed",
)  # fmt: skip
#: The gates that must fail their limits, each with its interval wholly outside them.
CONTROL_GATES: Final[frozenset[str]] = frozenset(
    {
        "bias_control",
        "start_control",
        "spread_control",
        "policy_coverage_control",
        "policy_wald_control",
        "policy_ratio_control",
    }
)
#: The gates that read the lower end of the interval alone against both limits.
LOWER_END_GATES: Final[frozenset[str]] = frozenset({"policy_se_ratio"})
#: The gates whose value is a rate, read by exact limits.
RATE_GATES: Final[frozenset[str]] = frozenset(
    {
        "coverage",
        "runaway",
        "converged_runaway",
        "policy_coverage",
        "policy_nominal",
        "policy_coverage_control",
        "policy_wald_control",
    }
)


def verdict(gate: str, interval: Interval, limits: tuple[float, float]) -> bool:
    """Whether an interval meets a gate. An open limit is NaN.

    ``limits`` of a control are those that it must miss. *policy_nominal* alone reads the upper end of the
    interval against a lower limit.
    """
    low, high = limits
    if not (math.isfinite(interval.low) and math.isfinite(interval.high)):
        return False
    if gate == "policy_nominal":
        return interval.high >= low
    if gate in LOWER_END_GATES:
        return low <= interval.low <= high
    if gate in CONTROL_GATES:
        return bool(interval.high < low or interval.low > high)
    return not (interval.low < low or interval.high > high)


@dataclass(frozen=True)
class Gate:
    """One gate on one property cell."""

    gate: str
    cell: str
    value: float
    interval: Interval
    limits: tuple[float, float]

    @property
    def passed(self) -> bool:
        return verdict(self.gate, self.interval, self.limits)


def _level() -> float:
    return STUDY.margins.confidence_level


def _one_sided() -> float:
    """The two-sided level whose ends are one-sided limits at the study's level."""
    return 2.0 * _level() - 1.0


def _standardized(errors: np.ndarray, spread: float, level: float) -> tuple[float, Interval]:
    """The mean of ``errors`` over ``spread``, with its interval. A cell with no spread is NaN."""
    if not spread > 0.0:
        return math.nan, Interval(math.nan, math.nan)
    own = student_interval(errors, confidence_level=level)
    return float(errors.mean()) / spread, Interval(own.low / spread, own.high / spread)


def _spread(values: np.ndarray) -> float:
    # np.std of a constant array can return a last-bit residue in place of zero. A cell whose every
    # interval is withheld has no value, and no spread either.
    if len(values) == 0 or np.ptp(values) == 0.0:
        return 0.0
    return float(np.std(values, ddof=1))


class _Rows:
    """The property rows by published cell."""

    def __init__(self, rows: pd.DataFrame) -> None:
        self.groups = {
            str(name): group.sort_values("replicate")
            for name, group in rows.groupby("cell", sort=False)
        }

    def of(self, cell: Cell, target: str, reading: str = AUTO) -> pd.DataFrame:
        return self.groups[property_cell(cell.name, target, reading)]

    def pair(self, cell: Cell, target: str, reading: str) -> pd.DataFrame:
        """``reading`` beside ``fixed``, on the samples that carry both."""
        keep = ["replicate", "estimate", "converged", "runaway"]
        own, fixed = self.of(cell, target, reading), self.of(cell, target, FIXED)
        return own[keep].merge(fixed[keep], on="replicate", suffixes=("", "_fixed"))


def _bias_gate(name: str, gate: str, group: pd.DataFrame, band: tuple[float, float]) -> Gate:
    psi = group["estimate"].to_numpy(float)
    value, interval = _standardized(psi - group["truth"].to_numpy(float), _spread(psi), _level())
    return Gate(gate, name, value, interval, band)


def _rate_gate(
    name: str, gate: str, hits: np.ndarray, limits: tuple[float, float], level: float
) -> Gate:
    interval = clopper_pearson(int(hits.sum()), len(hits), confidence_level=level)
    return Gate(gate, name, float(hits.mean()), interval, limits)


def _ratio_gate(name: str, gate: str, group: pd.DataFrame, limits: tuple[float, float]) -> Gate:
    shown = group.loc[group["withheld"] == 0]
    if len(shown) < 2:
        # No spread, so no ratio: the gate fails.
        return Gate(gate, name, math.nan, Interval(math.nan, math.nan), limits)
    interval = ratio_intervals(
        shown,
        replicates=STUDY.margins.bootstrap_replicates,
        confidence_level=_level(),
        seed=stream_seed(STUDY, "se_ratio", name),
    )["se_ratio"]
    spread = _spread(shown["estimate"].to_numpy(float))
    value = float(shown["std_error"].mean()) / spread if spread else math.nan
    return Gate(gate, name, value, interval, limits)


def _difference_gate(name: str, gate: str, pair: pd.DataFrame, limits: tuple[float, float]) -> Gate:
    fixed = pair["estimate_fixed"].to_numpy(float)
    moved = pair["estimate"].to_numpy(float) - fixed
    value, interval = _standardized(moved, _spread(fixed), _level())
    return Gate(gate, name, value, interval, limits)


def _mean_gate(rows: _Rows, cell: Cell, target: str, reading: str = AUTO) -> Gate:
    pair = rows.pair(cell, target, reading)
    calm = pair.loc[(pair["runaway"] == 0) & (pair["runaway_fixed"] == 0)]
    gate = "mean_difference" if reading == AUTO else "start_control"
    return _difference_gate(property_cell(cell.name, target, reading), gate, calm, MEAN_BAND)


def _share_gate(rows: _Rows, cell: Cell) -> Gate:
    pair = rows.pair(cell, FIT, AUTO)
    moved = (pair["converged"] - pair["converged_fixed"]).to_numpy(float)
    interval = student_interval(moved, confidence_level=_one_sided())
    name = property_cell(cell.name, FIT)
    return Gate("converged_share", name, float(moved.mean()), interval, (CONVERGED_SLACK, math.nan))


def _stability_gates(rows: _Rows, cell: Cell) -> list[Gate]:
    name, group = property_cell(cell.name, FIT), rows.of(cell, FIT)
    runaway = group["runaway"].to_numpy(int)
    converged = runaway * group["converged"].to_numpy(int)
    level = _one_sided()
    return [
        _rate_gate(name, "runaway", runaway, (math.nan, RUNAWAY_LIMIT), level),
        _rate_gate(name, "converged_runaway", converged, (math.nan, CONVERGED_RUNAWAY_LIMIT), level),
        _share_gate(rows, cell),
        *(_mean_gate(rows, cell, target) for target in cell.gated if target != FIT),
        *(_mean_gate(rows, cell, target, START) for target in cell.controls[START]),
    ]  # fmt: skip


def _spread_gate(rows: _Rows, cell: Cell, target: str, reading: str) -> Gate:
    name = property_cell(cell.name, target, reading)
    # The pair of the samples that both hold: a lost sample breaks the failure bound of the study, and
    # must not stop the summary before that bound is read.
    pair = rows.pair(cell, target, reading)
    read = paired_spread_ratio_interval(
        pair[["replicate", "estimate"]],
        pair[["replicate", "estimate_fixed"]].rename(columns={"estimate_fixed": "estimate"}),
        replicates=STUDY.margins.bootstrap_replicates,
        confidence_level=_level(),
        seed=stream_seed(STUDY, "spread_ratio", name),
    )
    gate = "spread" if reading == AUTO else "spread_control"
    return Gate(gate, name, read.ratio, read.interval, (math.nan, cell.limit))


def _policy_gates(cell: Cell, target: str, reading: str, group: pd.DataFrame) -> list[Gate]:
    name = property_cell(cell.name, target, reading)
    covered = group["covered"].to_numpy(int)
    if reading == NARROW:
        floor = (POLICY_COVERAGE, math.nan)
        return [_rate_gate(name, "policy_coverage_control", covered, floor, _level())]
    if reading == WALD:
        nominal = (NOMINAL, math.nan)
        return [_rate_gate(name, "policy_wald_control", covered, nominal, _level())]
    if reading == WIDE:
        limits = (math.nan, POLICY_RATIO_BAND[1])
        return [_ratio_gate(name, "policy_ratio_control", group, limits)]
    gates = [
        _bias_gate(name, "policy_bias", group, POLICY_BIAS_BAND),
        _rate_gate(name, "policy_coverage", covered, (POLICY_COVERAGE, math.nan), _level()),
        _ratio_gate(name, "policy_se_ratio", group, POLICY_RATIO_BAND),
    ]
    if WALD in cell.controls:
        gates.append(_rate_gate(name, "policy_nominal", covered, (NOMINAL, math.nan), _level()))
    return gates


def _gates(rows: _Rows, cell: Cell) -> list[Gate]:
    if cell.kind == "stability":
        return _stability_gates(rows, cell)
    judged = [(target, AUTO) for target in cell.gated]
    judged += [(target, reading) for reading, own in cell.controls.items() for target in own]
    out: list[Gate] = []
    for target, reading in judged:
        name, group = property_cell(cell.name, target, reading), rows.of(cell, target, reading)
        if cell.kind == "bias":
            gate = "bias" if reading == AUTO else "bias_control"
            out.append(_bias_gate(name, gate, group, BIAS_BAND))
        elif cell.kind == "calibration":
            covered = group["covered"].to_numpy(int)
            out.append(_ratio_gate(name, "se_ratio", group, SE_RATIO_BAND))
            out.append(_rate_gate(name, "coverage", covered, COVERAGE_BAND, _level()))
        elif cell.kind == "spread":
            out.append(_spread_gate(rows, cell, target, reading))
            if reading == AUTO:
                pair = rows.pair(cell, target, AUTO)
                out.append(_difference_gate(name, "bias_difference", pair, SPREAD_BIAS_BAND))
        else:
            out += _policy_gates(cell, target, reading, group)
    return out


def gate_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Every declared gate on the property rows: one row per gate and property cell.

    Parameters
    ----------
    rows : pandas.DataFrame
        The property rows, with :data:`SIDE_COLUMNS`. A study cell with no rows is left out.

    Returns
    -------
    pandas.DataFrame
        :data:`GATE_COLUMNS`. ``cell`` is the property cell the gate decides. An open limit is NaN.
        The limits of a control are those that it must miss.
    """
    held = _Rows(rows)
    present = {name.split("__")[0] for name in held.groups}
    gates = [gate for name, cell in CELLS.items() if name in present for gate in _gates(held, cell)]
    return pd.DataFrame(
        [
            (g.gate, g.cell, g.value, g.interval.low, g.interval.high, *g.limits, g.passed)
            for g in gates
        ],
        columns=list(GATE_COLUMNS),
    )


def reading_table(rows: pd.DataFrame) -> pd.DataFrame:
    """What each reading of each target did, one row each, with no verdict.

    ``share_under_cap`` is the share of fits whose pair lies under the fixed floor, and ``shift`` the
    mean difference from ``fixed`` over the SD at ``fixed`` where the cell has that reading.
    """
    held, out = _Rows(rows), []
    for name, group in held.groups.items():
        cell, target, reading = split_name(name)
        psi = group["estimate"].to_numpy(float)
        spread = _spread(psi)
        error = float((psi - group["truth"].to_numpy(float)).mean())
        record = {
            "cell": cell.name,
            "target": target,
            "reading": reading,
            "samples": len(group),
            "truth": float(group["truth"].iloc[0]),
            "mean": float(psi.mean()),
            "sd": spread,
            "standardized_bias": error / spread if spread else math.nan,
            "coverage": float(group["covered"].mean()),
            "share_under_cap": float((group["lower"] < OUTCOME_FLOOR_CAP).mean()),
            "median_lower": float(group["lower"].median()),
            "median_steps": float(group["steps"].median()),
            "shift": math.nan,
        }
        for column in ("few_events", "withheld", "raised", "converged", "limited", "runaway"):
            record[f"share_{column}"] = float(group[column].mean())
        if FIXED in cell.readings and target != FIT:
            pair = held.pair(cell, target, reading)
            base = pair["estimate_fixed"].to_numpy(float)
            if _spread(base):
                record["shift"] = float((pair["estimate"] - base).mean()) / _spread(base)
        out.append(record)
    return pd.DataFrame(out)


# ---- the record and the primary phase ------------------------------------------------------------

#: The primary phase: ``cost_fitted`` on this study's replicate seeds, read by the shared truth gates.
PRIMARY_CELL: Final[str] = "cost_fitted"
PRIMARY_REPLICATES: Final[int] = 2_000
PRIMARY_N: Final[int] = 20_000
GATES_FILE: Final[str] = "gates.csv"
READINGS_FILE: Final[str] = "readings.csv"
SCENARIOS: Final[Mapping[str, tuple[str, ...]]] = {PRIMARY_CELL: ARMS}

STUDY = StudyRecord(
    name="the targeting floor of the outcome scale",
    slug="outcome-floor-targeting",
    artifacts=ROOT / "tests" / "canonical" / "outcome_floor_targeting",
    document="docs/technical-reference/method-evidence/outcome-floor-targeting.md",
    anchor="the-targeting-floor-of-the-outcome-scale",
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
        "tests/studies/outcome_floor_targeting.py",
        "tests/studies/outcome_floor_targeting_law.py",
        "tests/studies/outcome_floor_targeting_properties.py",
        "tests/discrete_law_longitudinal.py",
        "tests/discrete_law_longitudinal_multivalue.py",
        "tests/law_q_tuned.py",
        "tests/studies/canonical_categorical_ltmle.py",
        "tests/studies/canonical_ltmle.py",
        "tests/studies/canonical_mtp_boundaries.py",
        "tests/studies/canonical_mtp_policy_variance.py",
        "tests/studies/canonical_mtp_pricing.py",
        "tests/studies/canonical_mtp_tuning.py",
        "tests/studies/categorical_longitudinal_common.py",
        "tests/studies/fractional_glm.py",
        "tests/studies/mtp_boundaries_common.py",
        "tests/studies/mtp_pricing_common.py",
        "tests/studies/mtp_pricing_properties.py",
        "tests/studies/mtp_study_tools.py",
        "tests/studies/oracle_density_bins.py",
    ),
    runner_module="tests.studies.outcome_floor_targeting",
    properties_module="tests.studies.outcome_floor_targeting_properties",
    property_cells=PROPERTY_CELLS,
    property_artifacts=(GATES_FILE, READINGS_FILE),
    publication_policy="reporting",
)

CONFIGURATION: Final[Mapping[str, Any]] = {
    "fit": "the public estimators, simultaneous=False, random_state=0",
    "floors": {name: str(alpha) for name, alpha in laws.ALPHA.items()},
    "step_size": STEP_SIZE,
    "cells": {
        cell.name: {
            "kind": cell.kind,
            "n": cell.n,
            "samples": {reading: cell.samples(reading) for reading in cell.readings},
            "gated": list(cell.gated),
            "controls": {reading: list(own) for reading, own in cell.controls.items()},
        }
        for cell in CELLS.values()
    },
    "limits": {
        "bias": list(BIAS_BAND),
        "se_ratio": list(SE_RATIO_BAND),
        "coverage": list(COVERAGE_BAND),
        "runaway": RUNAWAY_LIMIT,
        "converged_runaway": CONVERGED_RUNAWAY_LIMIT,
        "converged_share": CONVERGED_SLACK,
        "mean_difference": list(MEAN_BAND),
        "spread": {cell.name: cell.limit for cell in CELLS.values() if cell.kind == "spread"},
        "bias_difference": list(SPREAD_BIAS_BAND),
        "policy_bias": list(POLICY_BIAS_BAND),
        "policy_coverage": POLICY_COVERAGE,
        "policy_se_ratio": list(POLICY_RATIO_BAND),
        "policy_nominal": NOMINAL,
    },
}


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """The sample under one replicate seed, and the scenario's truths."""
    cell = CELLS[scenario]
    if n != cell.n:
        raise ValueError(f"{scenario} is declared at n = {cell.n}, not {n}")
    truths = {name: cell.truths[name] for name in SCENARIOS[scenario]}
    return cell.law.draw(n, np.random.default_rng(seed)), truths


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """The sample of primary replication ``replicate``, from this study's seed."""
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def primary_rows(scenario: str, replicate: int, frame: pd.DataFrame) -> list[dict[str, Any]]:
    """The replication rows of one primary sample."""
    cell = CELLS[scenario]
    read = cell.law.fit(frame, AUTO)
    rows = []
    for name in SCENARIOS[scenario]:
        psi, se, low, high, supplied = read.estimates[name]
        if not supplied:
            raise ZeroDivisionError(f"{scenario}: the interval of {name} is withheld")
        truth = cell.truths[name]
        rows.append(
            {
                "implementation": SUBJECT,
                "scenario": scenario,
                "replicate": replicate,
                "n": cell.n,
                "estimand": name,
                "truth": truth,
                "estimate": psi,
                "inference_estimate": psi,
                "std_error": se,
                "ci_lower": low,
                "ci_upper": high,
                "inference_scale": "identity",
                "covered": int(low <= truth <= high),
                "initial_estimate": math.nan,
            }
        )
    return rows


def _primary_draw(key: tuple[str, int, int]) -> pd.DataFrame:
    return draw_from_seed(key[0], key[2], replicate_seed(STUDY, key[0], key[1]))[0]


def _primary_fit(key: tuple[str, int, int], frame: pd.DataFrame) -> list[dict[str, Any]]:
    return primary_rows(key[0], key[1], frame)


def shard_keys(replicates: int, shard: tuple[int, int] | None = None) -> list[tuple[str, int]]:
    """The ``(scenario, replicate)`` keys of a run, or of one shard of it (:func:`in_shard`)."""
    return [
        (scenario, index)
        for scenario in SCENARIOS
        for index in range(replicates)
        if replication.in_shard(index, shard)
    ]


def draw_and_fit(
    *,
    replicates: int,
    n: int,
    n_jobs: int = STUDY_JOBS,
    shard: tuple[int, int] | None = None,
) -> replication.PhaseResult:
    """Fit every declared primary replication, or one shard of them, one checkpoint per key."""
    if n != PRIMARY_N:
        raise ValueError(f"the study is declared at n = {PRIMARY_N}, not {n}")
    outcomes = replication.fit_primary(
        [(scenario, index, n) for scenario, index in shard_keys(replicates, shard)],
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
    "draw_and_fit",
    "fit_sample",
    "gate_table",
    "reading_table",
    "shard_keys",
]
