r"""The declaration of the cell-floor study: where :data:`CELL_INFORMATION_FLOOR` should sit.

``StructuralNestedMean`` refuses a discrete node whose weakest cell contrast holds fewer than
:data:`~cleverly.longitudinal.structural.CELL_INFORMATION_FLOOR` rows' worth of information
(``k_eff``, :func:`~cleverly.longitudinal.structural._node_cell_information`).  This study fixes
the floor as the smallest candidate in :data:`CANDIDATES` above which the shipped interval is
calibrated on every law, and checks that the boundary sits there: below the chosen floor, at
least one law reads below nominal, confirmed on fresh draws.

Design:

* **Hook.** Every study fit sets ``structural._ENFORCE_CELL_FLOOR = False`` (:func:`fit_arm`), so
  a rep below the candidate floor still fits.  The positivity cell rule and the training-fold
  check stay on.  Every rep records its ``k_eff`` (the minimum over discrete nodes), and its band
  is read from that value, never from the tuning parameter.
* **Interval read.** Every rep records the shipped interval of its target: ``ci_lower``,
  ``ci_upper``, ``effective_df`` and ``interval_scale`` from ``result.to_frame()``.  For this
  gaussian outcome that is the skew-widened t at ``max(Satterthwaite df, 5)``
  (``interval_scale`` ``"skew_t"``).  Coverage is read from it (:func:`shipped_covered`).  The
  Wald interval ``psi +- 1.96 std_err`` and the ``t`` interval at ``k_eff - 1`` df are
  descriptive columns only (:func:`wald_covered`, :func:`t_covered`); the ``k_eff - 1`` df has
  no derivation and duplicates the shipped Satterthwaite df, so it is reported beside shipped
  coverage and gates nothing.
* **Laws** (:data:`LAWS`): ``r04`` (binary, weak cell at ``A1 = 1``, the treated level rare),
  ``complement`` (weak cell at ``A1 = 0``, tuned over ``c >= 0`` so the *untreated* level is
  rare, the other sign from every other logit law), ``three_level`` (a node of three levels with
  a thin reference level), ``product`` (a product feature ``A1*V``), ``additive`` (an additive
  design whose joint cell ``A1 = V = 1`` is empty) and ``balanced`` (a product cell of about
  ``4 k_eff`` rows split 50/50 on average).  Each law has one target, the coefficient its weak cell
  identifies, and one tuning parameter ``c``: a logit shift, or for ``balanced`` the expected
  rows of the cell.  Every node-2 treatment logit is linear in the history columns the learners
  see: ``product`` carries ``A1V = A1*V`` and ``balanced`` carries ``A1V``, as node-2
  time-varying columns, and ``balanced`` shifts its cell's logit by a constant rather than
  flattening it, so no column a few cell rows could separate on is needed.  So both arms'
  treatment learners are correctly specified, and the design test checks that the target is
  unbiased at thick cells (:func:`thick_readings`).  ``additive`` is not identified through
  additivity: ``V`` occurs only at ``A1 = 0``, so its target is the contrast of cell
  ``(A1, V) = (0, 1)`` against ``(0, 0)``, read directly; it is r04's question in another
  coding, and is kept as that.
* **Records:** :data:`RECORDS`, n = 500 and n = 2,000.
* **Arms** (:data:`ARMS`): ``GLM``, and an unpenalized ``LogisticRegression`` on an additive
  spline basis with linear extrapolation (outcome on the same basis with
  ``LinearRegression``), each cross-fitted at ``n_folds`` 2 and 10, plus an in-sample ``GLM``
  arm.  Every arm of a draw fits the same data (common random numbers).
* **Bands.** A band ``[K', 2K')`` is read for each ``K' >= K`` at the candidate under test, and
  the boundary band ``[K/2, K)`` of the candidate chosen.  ``c`` is tuned per (law, record,
  band) (:func:`tune_choice`) so that at least :data:`TUNE_LOWER_SHARE` of in-band draws lie in
  the lower half ``[K', 1.5 K')`` while the in-band mass is largest.  ``k_eff`` is
  ``(1/n1 + 1/n0)^-1``, strictly below the minority count (5 against 250 reads 4.90), so the
  band ``[2.5, 5)`` holds minority counts 3 to 5 and K = 5 means a count of at least 6; read a
  count table with that shift.
* **Kept fits** (:func:`kept_rows`).  A kept fit is a rep whose ``k_eff`` lies in its band and
  whose arm returned an estimate.  A rep outside its band is credited to the declared band of
  the same cell with the largest lower edge that contains it.  Every rep, own or credited, is
  admitted in canonical order only if it keeps the cell's lower-half share at least
  :data:`LOWER_SHARE`; the admission reads ``k_eff`` only, so it selects on no error.  Draws run
  in lockstep rounds of :data:`CHUNK_DRAWS`, and a cell stops at the first round that brings it
  :math:`R` kept fits (truncated to the first :math:`R` in canonical order) or at its draw cap
  (:func:`draw_cap`); a capped cell is reported short and fails.
* **Refusals and failures.** Refusals are counted by kind (:func:`refusal_kind`).  The cell
  rule's and the training-fold check's refusals do not count against :data:`FAILURE_BOUND`; every
  other ``DataError`` (``data_error``, for example a singular information matrix), a fit with no
  finite estimate or interval (``no_estimate``) and a crash do, per cell over its own in-band
  draws (:data:`FAILURE_STATUSES`), in every ``[K, 2K)`` band of a candidate.  A boundary band
  below them (``[2.5, 5)``, ``[3, 6)``, ``[4, 8)``) reports its failures and is not gated:
  there the shipped floor refuses the fit, and ``GLM`` refuses at separation in
  ``balanced``'s cell of about ten rows (about 5% of ``glm_k2`` fits at ``[2.5, 5)``,
  n = 500), so the boundary's coverage is read over the fits that return.  At
  ``n_folds = 2`` the training-fold check refuses clumped splits, so coverage there is
  conditional on that check passing.  A floor refusal in a study fit means the hook failed, and
  the run stops.
* **Readings:** shipped coverage per (law, record, arm, band) with its exact 99% interval,
  shipped coverage of own and of credited kept fits separately (credited reps come from another
  band's ``c``), coverage at the lowest integer ``k_eff`` of the band, the realized lower-half
  share, the median ``effective_df``, and descriptive columns: Wald coverage, the Wald SE ratio
  ``mean(std_err) / SD`` with its bootstrap 99% interval, the interval-scale ratio
  ``mean(half width / t_df) / SD``, ``t``-reference coverage, bias over SD, and refusal,
  failure and crash counts.
* **Rule** (:func:`cell_passes`, :func:`chosen_floor`, :func:`boundary_holds`).  A cell passes
  when it is not short, its lower-half share is at least :data:`LOWER_SHARE`, and the exact 99%
  interval of its shipped coverage lies inside the guide's band [0.92, 0.98]: two-sided, so
  over-coverage fails as under-coverage does.  The Wald SE ratio is reported and gates nothing:
  ``std_err`` is anti-conservative at small df by design and the skew-t interval makes up for
  it.  :func:`se_gate` is the one place an interval-scale SE gate would be added.  K is the
  smallest candidate whose ``[K', 2K')`` cells for every ``K' >= K`` all pass.  If K is 10 or
  none passes, the plan returns to review (and K = 10 triggers the ``SP`` n = 500 rerun of
  ``structural-nested-mean``).
* **Boundary** (:func:`boundary_holds`).  Each ``[K/2, K)`` cell is screened at
  :data:`BOUNDARY_KEPT` kept fits.  A screened cell that reads below nominal (the upper end of
  its exact 99% coverage interval below 0.95) is confirmed on the fresh stream
  :data:`BOUNDARY_CONFIRM_SEED` at :data:`BOUNDARY_CONFIRM_KEPT` kept fits, disjoint from the
  screen, as the guide requires before an under-coverage reading is narrated; screened cells are
  confirmed one generating unit at a time, lowest screened coverage first, until one confirms.
  The boundary holds when a confirmation reads below nominal on its own draws.  The screen alone
  would read a calibrated boundary below nominal by chance on some of 60 correlated cells with
  chance up to about 0.17 (0.003 per cell, as if the 60 were independent); a confirmation does
  so with chance under 0.005 per cell.  If the boundary does not hold, the plan returns to review.
* **Sizing** (:func:`sizing`).  The pilot reads :data:`PILOT_KEPT` kept fits of every
  ``[K', 2K')`` cell at K = 5.  The family is every cell the rule reads jointly
  (:func:`family_cells`, 240 at K = 5).  The per-cell pass probability is the coverage half's
  (:func:`cell_pass_probability`).  The arm-pooled predictive rule pools each arm's pilot
  coverage over its 48 cells (:func:`arm_pool`) and sizes the family at the smallest multiple of
  400 kept fits whose predictive family-wise pass probability is at least 0.95; pooling keeps
  one noisy cell from stopping the study.  When an arm's pooled predictive SD of coverage is at
  least :data:`FALLBACK_SD` (a quarter of the coverage band; a calibrated single cell at 400 kept
  fits has 0.011 and a pooled arm about 0.0016, so the fallback does not fire on calibration) or
  no size up to :data:`REPLICATE_CAP` reaches 0.95, the guide's fallback applies: every cell is
  sized at target (coverage 0.95, family product at least 0.95; 2,800) and every cell whose
  plug-in pass at that size is below 0.90 has its pilot extended to :data:`PILOT_EXTENSION` kept
  fits, pooled with its pilot fits and drawn only for the named arms of the named units.
* **Sizing caveats.** The designed false-pass chance (:func:`false_pass`) is per cell and is
  stated at a true coverage of 0.92: about 0.005 at every R from 1,200.  It rises above 0.92: at
  a true coverage of 0.925 it is about 0.025 at 1,200, 0.051 at 2,800 and 0.13 at 6,400.  A unit
  no tuning value reaches with mass :data:`TUNE_MIN_MASS` draws nothing and its cells are short;
  with :data:`TUNE_DRAWS` draws only the ``[3, 6)`` band of ``r04``, ``complement`` and
  ``three_level`` at n = 500 (the boundary band of K = 6) went untuned, and the pilot refuses
  fewer than 240 cells.
  The draw cap (:func:`draw_cap`) reads the tuned mass, which is biased upward because the tuner
  maximizes it, discounted by :data:`FOLD_LOSS` for the training-fold refusals near the floor at
  ``n_folds = 2``; the realized mass per unit is written to ``units.csv``.

Budget, from the smoke run's seconds per fit (:data:`SMOKE_SECONDS`) and the declared tuning's
in-band masses (:func:`cpu_hours`): tuning about 0.3 CPU-h, the pilot about 7 CPU-h (about 37 if
the fallback extends every cell), the primary about 51 CPU-h at R = 2,800, 74 at 4,000 and 118 at
6,400, plus about 5 for the ``[2.5, 5)`` screen it always reads and 3 to 5 for any other boundary
band screened.  A confirmed unit costs 0.06 to 0.5 CPU-h per screened arm at 3,000 kept fits (up
to about 4 with all five arms).

Seed streams (:data:`STREAMS`) are distinct: tuning, pilot, extension, primary, confirmation,
bootstrap and the design test never share a draw.  The driver is
:mod:`tests.studies.snmm_cell_floor_run`; the design test is
``tests/unit/test_snmm_cell_floor_design.py``.
"""

from __future__ import annotations

import math
import warnings
import zlib
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import binom, norm, t

from cleverly.exceptions import DataError
from cleverly.learners import GLM
from cleverly.longitudinal import StructuralNestedMean, structural
from tests.studies import known_sample_weights_pilot as calibration
from tests.studies.evidence.inference import clopper_pearson
from tests.studies.evidence.properties import se_ratio_interval
from tests.studies.evidence.registry import Margins

# ---------------------------------------------------------------- constants
#: The candidate floors, in the order the search tries them.
CANDIDATES: Final[tuple[int, ...]] = (5, 6, 8, 10)
#: The two records (sample sizes).
RECORDS: Final[tuple[int, ...]] = (500, 2_000)
#: The declared failure bound, per cell over its own in-band draws.
FAILURE_BOUND: Final[float] = 0.01
#: The statuses that count against :data:`FAILURE_BOUND`.  The cell rule's and the
#: training-fold check's refusals do not.
FAILURE_STATUSES: Final[tuple[str, ...]] = ("crash", "data_error", "no_estimate")
#: The guide's margins: coverage in [0.92, 0.98] at 99%.
MARGINS: Final[Margins] = Margins()
#: Nominal coverage, and the level of the readings' intervals.
NOMINAL: Final[float] = 0.95
LEVEL: Final[float] = 0.99

#: Kept fits per pilot cell, and per extended pilot cell (pilot fits included) under the fallback.
PILOT_KEPT: Final[int] = 400
PILOT_EXTENSION: Final[int] = 2_000
#: Kept fits per boundary ``[K/2, K)`` cell in the screen, and per confirmed cell.
BOUNDARY_KEPT: Final[int] = 600
BOUNDARY_CONFIRM_KEPT: Final[int] = 3_000
#: The step, floor and cap of the primary's kept fits per family cell.
REPLICATE_STEP: Final[int] = 400
REPLICATE_FLOOR: Final[int] = 1_200
REPLICATE_CAP: Final[int] = 12_000
#: The family-wise pass probability the sizing must reach.
FAMILY_PASS: Final[float] = 0.95
#: The plug-in pass below which the fallback extends a cell's pilot.
EXTEND_BELOW: Final[float] = 0.90
#: The predictive SD of an arm's pooled coverage at which the fallback applies: a quarter of the
#: coverage band's width.
FALLBACK_SD: Final[float] = (MARGINS.calibration_coverage[1] - MARGINS.calibration_coverage[0]) / 4
#: The true coverage at which the declaration states the designed false-pass chance.
FALSE_PASS_COVERAGE: Final[float] = 0.92
#: The true coverage at which the boundary screen must read below nominal with
#: :data:`BOUNDARY_POWER`, and the one at which a confirmation must (the design test checks both).
BOUNDARY_COVERAGE: Final[float] = 0.90
BOUNDARY_CONFIRM_COVERAGE: Final[float] = 0.92
BOUNDARY_POWER: Final[float] = 0.90

#: Draws per checkpoint chunk; every active generating unit draws one chunk per round.
CHUNK_DRAWS: Final[int] = 20
#: A cell's draw cap is this multiple of R over its expected kept fits per draw.
CAP_SLACK: Final[float] = 2.0
#: The share of in-band draws the cap assumes the training-fold check refuses near the floor.
FOLD_LOSS: Final[float] = 0.25
#: Tuning: draws per grid value, the lower-half share it targets, the least in-band mass.
TUNE_DRAWS: Final[int] = 200
TUNE_LOWER_SHARE: Final[float] = 0.55
TUNE_MIN_MASS: Final[float] = 0.25
#: The lower-half share every admission keeps, and a cell must show to be read.
LOWER_SHARE: Final[float] = 0.5

#: The design test's thick-cell bias check: the record, the draws per law, the bias over SD it
#: bounds, and each law's tuning value there (``k_eff`` far above every band).
THICK_N: Final[int] = 2_000
THICK_DRAWS: Final[int] = 80
THICK_BIAS: Final[float] = 0.1
THICK_CHOICE: Final[dict[str, float]] = {
    "r04": -1.0,
    "complement": 1.0,
    "three_level": -1.0,
    "product": -1.0,
    "additive": -1.0,
    "balanced": 300.0,
}

#: The named seed streams.  No two stages share one, and no other study holds these roots.
TUNE_SEED: Final[int] = 2026120901
PILOT_SEED: Final[int] = 2026120902
PILOT_EXTENSION_SEED: Final[int] = 2026120903
PRIMARY_SEED: Final[int] = 2026120904
BOOTSTRAP_SEED: Final[int] = 2026120905
BOUNDARY_CONFIRM_SEED: Final[int] = 2026120906
DESIGN_SEED: Final[int] = 2026120907
STREAMS: Final[dict[str, int]] = {
    "tune": TUNE_SEED,
    "pilot": PILOT_SEED,
    "pilot_extension": PILOT_EXTENSION_SEED,
    "primary": PRIMARY_SEED,
    "bootstrap": BOOTSTRAP_SEED,
    "boundary_confirm": BOUNDARY_CONFIRM_SEED,
    "design": DESIGN_SEED,
}

#: Seconds per fit measured by the driver's smoke run (n = 500 and 2,000), per arm.  The
#: CPU-hour estimates (:func:`cpu_hours`) read them.
SMOKE_SECONDS: Final[dict[tuple[str, int], float]] = {
    ("glm_k2", 500): 0.044,
    ("glm_k10", 500): 0.073,
    ("glm_k1", 500): 0.042,
    ("spline_k2", 500): 0.097,
    ("spline_k10", 500): 0.326,
    ("glm_k2", 2_000): 0.099,
    ("glm_k10", 2_000): 0.152,
    ("glm_k1", 2_000): 0.098,
    ("spline_k2", 2_000): 0.151,
    ("spline_k10", 2_000): 0.413,
}
#: Seconds per ``k_eff`` evaluation and per draw of the data, measured by the smoke run.
SMOKE_KEFF_SECONDS: Final[float] = 0.005


# ---------------------------------------------------------------- bands
@dataclass(frozen=True, order=True)
class Band:
    """A half-open band ``[low, high)`` of ``k_eff``; ``high`` is twice ``low``."""

    low: float

    @property
    def high(self) -> float:
        return 2.0 * self.low

    @property
    def name(self) -> str:
        return f"{self.low:g}-{self.high:g}"

    @property
    def lower_half(self) -> tuple[float, float]:
        """The lower half ``[low, 1.5 low)`` the mass rule reads."""
        return (self.low, 1.5 * self.low)

    @property
    def lowest_integer(self) -> tuple[float, float]:
        """The reps at the band's lowest integer ``k_eff``: ``[low, floor(low) + 1)``."""
        return (self.low, math.floor(self.low) + 1.0)

    def contains(self, value: float) -> bool:
        return bool(self.low <= value < self.high)

    def in_lower_half(self, value: float) -> bool:
        low, high = self.lower_half
        return bool(low <= value < high)


def family_bands(candidate: int) -> tuple[Band, ...]:
    """The ``[K', 2K')`` bands the rule reads jointly at ``candidate``: every ``K' >= K``."""
    return tuple(Band(float(k)) for k in CANDIDATES if k >= candidate)


def boundary_band(candidate: int) -> Band:
    """The ``[K/2, K)`` band of ``candidate``."""
    return Band(candidate / 2.0)


def all_bands() -> tuple[Band, ...]:
    """Every band any stage can read, by lower edge: the family bands and every boundary band."""
    bands = {Band(float(k)) for k in CANDIDATES} | {boundary_band(k) for k in CANDIDATES}
    return tuple(sorted(bands))


def band_named(name: str) -> Band:
    """The band whose :attr:`Band.name` is ``name``."""
    for band in all_bands():
        if band.name == name:
            return band
    raise KeyError(name)


# ---------------------------------------------------------------- laws
@dataclass(frozen=True)
class Law:
    """One law: its draw, its fit arguments, its target and its tuning grid."""

    name: str
    draw: Callable[[int, float, np.random.Generator], pd.DataFrame]
    regimens: Mapping[str, list[float]] | None
    reference: str | None
    blip_features: Mapping[int, list[Any]]
    baseline: tuple[str, ...]
    time_varying: tuple[tuple[str, ...], ...]
    target: str
    truth: float
    grid: Callable[[int], np.ndarray]
    #: The weak cell, for the record.
    weak_cell: str = ""
    fit_kwargs: Mapping[str, Any] = field(default_factory=dict)

    def columns(self) -> dict[str, Any]:
        """The column arguments of ``fit`` and of ``_node_cell_information``."""
        return {
            "outcome": "Y",
            "treatment": ["A1", "A2"],
            "baseline": list(self.baseline),
            "time_varying": [list(v) for v in self.time_varying],
        }


_STATIC = {"a": [1.0, 1.0], "n": [0.0, 0.0]}


def _logit_grid(n: int) -> np.ndarray:
    """The logit-shift grid of the laws whose rare level is treated: -9 to 0 by 0.1."""
    return np.round(np.arange(-9.0, 0.001, 0.1), 2)


def _positive_logit_grid(n: int) -> np.ndarray:
    """The logit-shift grid of ``complement``, whose rare level is untreated: 0 to 9 by 0.1."""
    return np.round(np.arange(0.0, 9.001, 0.1), 2)


def _rows_grid(n: int) -> np.ndarray:
    """The expected-cell-rows grid of ``balanced``: 4 to 160 by 2."""
    return np.arange(4.0, 161.0, 2.0)


def _history(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    w = rng.normal(size=n)
    a1 = rng.binomial(1, expit(w))
    l2 = w + a1 + rng.normal(size=n)
    return w, a1.astype(float), l2


def _draw_r04(n: int, c: float, rng: np.random.Generator) -> pd.DataFrame:
    w, a1, l2 = _history(n, rng)
    a2 = rng.binomial(1, expit(0.5 * l2 + c * a1)).astype(float)
    y = w + l2 + a1 + (0.5 + 0.7 * a1) * a2 + rng.normal(size=n)
    return pd.DataFrame({"W": w, "A1": a1, "L2": l2, "A2": a2, "Y": y})


def _draw_complement(n: int, c: float, rng: np.random.Generator) -> pd.DataFrame:
    w, a1, l2 = _history(n, rng)
    a2 = rng.binomial(1, expit(0.5 * l2 + c * (1.0 - a1))).astype(float)
    y = w + l2 + a1 + (0.5 + 0.7 * a1) * a2 + rng.normal(size=n)
    return pd.DataFrame({"W": w, "A1": a1, "L2": l2, "A2": a2, "Y": y})


def _draw_three_level(n: int, c: float, rng: np.random.Generator) -> pd.DataFrame:
    w, a1, l2 = _history(n, rng)
    logits = np.column_stack([np.full(n, c), 0.5 * l2, np.zeros(n)])
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    a2 = (rng.random(n)[:, None] > np.cumsum(p, axis=1)).sum(axis=1).astype(float)
    y = w + l2 + a1 + 0.5 * (a2 == 1) + 0.8 * (a2 == 2) + rng.normal(size=n)
    return pd.DataFrame({"W": w, "A1": a1, "L2": l2, "A2": a2, "Y": y})


def _draw_product(n: int, c: float, rng: np.random.Generator) -> pd.DataFrame:
    # ``A1V`` is a node-2 history column, so the A2 logit is linear in what the learners see.
    w, a1, l2 = _history(n, rng)
    v = rng.binomial(1, 0.5, size=n).astype(float)
    a1v = a1 * v
    a2 = rng.binomial(1, expit(0.5 * l2 + c * a1v)).astype(float)
    y = w + l2 + a1 + (0.5 + 0.7 * a1v) * a2 + rng.normal(size=n)
    return pd.DataFrame({"W": w, "V": v, "A1": a1, "L2": l2, "A1V": a1v, "A2": a2, "Y": y})


def _draw_additive(n: int, c: float, rng: np.random.Generator) -> pd.DataFrame:
    w, a1, l2 = _history(n, rng)
    v = (1.0 - a1) * rng.binomial(1, 0.4, size=n)
    a2 = rng.binomial(1, expit(0.5 * l2 + c * v)).astype(float)
    y = w + l2 + a1 + (0.5 + 0.7 * a1 + 0.4 * v) * a2 + rng.normal(size=n)
    return pd.DataFrame({"W": w, "A1": a1, "L2": l2, "V": v, "A2": a2, "Y": y})


def _draw_balanced(n: int, c: float, rng: np.random.Generator) -> pd.DataFrame:
    # ``c`` is the expected rows of the cell A1 * V = 1; P(A1 = 1) = 1/2 by symmetry of W.  The
    # cell's logit ``0.5 L2 - 0.7`` puts its A2 at 50/50 on average (E[L2 | A1 = 1] is about
    # 1.42).  ``A1V`` is a node-2 history column, so the logit is linear in what the learners
    # see, with no per-cell slope a few rows could separate.
    w, a1, l2 = _history(n, rng)
    v = rng.binomial(1, min(2.0 * c / n, 1.0), size=n).astype(float)
    cell = a1 * v
    a2 = rng.binomial(1, expit(0.5 * l2 - 0.7 * cell)).astype(float)
    y = w + l2 + a1 + (0.5 + 0.7 * cell) * a2 + rng.normal(size=n)
    return pd.DataFrame({"W": w, "V": v, "A1": a1, "L2": l2, "A1V": cell, "A2": a2, "Y": y})


LAWS: Final[dict[str, Law]] = {
    law.name: law
    for law in (
        Law(
            "r04", _draw_r04, _STATIC, "n", {1: [], 2: ["A1"]}, ("W",), ((), ("L2",)),
            "blip[A2:1:A1]", 0.7, _logit_grid, "A1 = 1",
        ),
        Law(
            "complement", _draw_complement, _STATIC, "n", {1: [], 2: ["A1"]}, ("W",),
            ((), ("L2",)), "blip[A2:1:intercept]", 0.5, _positive_logit_grid,
            "A1 = 0, A2 = 0 rare",
        ),
        Law(
            "three_level", _draw_three_level, _STATIC, "n", {1: [], 2: []}, ("W",),
            ((), ("L2",)), "blip[A2:1:intercept]", 0.5, _logit_grid, "A2 = 0 (reference)",
        ),
        Law(
            "product", _draw_product, _STATIC, "n", {1: [], 2: [("A1", "V")]}, ("W", "V"),
            ((), ("L2", "A1V")), "blip[A2:1:A1*V]", 0.7, _logit_grid, "A1 * V = 1",
        ),
        Law(
            "additive", _draw_additive, None, None, {1: [], 2: ["A1", "V"]}, ("W",),
            ((), ("L2", "V")), "blip[A2:1:V]", 0.4, _logit_grid, "A1 = 0, V = 1 (A1 = V = 1 empty)",
        ),
        Law(
            "balanced", _draw_balanced, _STATIC, "n", {1: [], 2: [("A1", "V")]}, ("W", "V"),
            ((), ("L2", "A1V")), "blip[A2:1:A1*V]", 0.7, _rows_grid,
            "A1 * V = 1, A2 50/50 on average",
        ),
    )
}  # fmt: skip


# ---------------------------------------------------------------- arms
@dataclass(frozen=True)
class Arm:
    """One fitting arm: a learner pair and an outer fold count."""

    name: str
    learner: str
    n_folds: int


ARMS: Final[tuple[Arm, ...]] = (
    Arm("glm_k2", "glm", 2),
    Arm("glm_k10", "glm", 10),
    Arm("spline_k2", "spline", 2),
    Arm("spline_k10", "spline", 10),
    Arm("glm_k1", "glm", 1),
)


def learners(kind: str) -> dict[str, Any]:
    """The outcome and treatment learners of an arm kind.

    The spline kind is additive: a cubic B-spline basis of each history column with linear
    extrapolation (the default, constant, flattens the tails a test fold reaches past the
    training range), and an unpenalized logistic regression, so the treatment fit is not shrunk
    toward the mean in a weak cell.
    """
    if kind == "glm":
        return {"outcome_learner": GLM(), "treatment_learner": GLM(family="binomial")}
    from sklearn.linear_model import LinearRegression, LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import SplineTransformer

    def basis() -> SplineTransformer:
        return SplineTransformer(n_knots=5, degree=3, extrapolation="linear")

    return {
        "outcome_learner": make_pipeline(basis(), LinearRegression()),
        "treatment_learner": make_pipeline(
            basis(), LogisticRegression(penalty=None, max_iter=2_000)
        ),
    }


# ---------------------------------------------------------------- family
def family_cells(candidate: int) -> list[tuple[str, int, str, str]]:
    """Every ``(law, n, arm, band)`` cell the rule reads jointly at ``candidate``."""
    return [
        (law, n, arm.name, band.name)
        for band in family_bands(candidate)
        for n in RECORDS
        for law in LAWS
        for arm in ARMS
    ]


# ---------------------------------------------------------------- seeds
def stream_seed(stream: str, law: str, n: int, band: str, draw: int) -> np.random.SeedSequence:
    """The seed of one draw of one generating unit ``(law, n, band)`` on a named stream."""
    label = f"{law}/n{n}/{band}"
    return np.random.SeedSequence([STREAMS[stream], zlib.crc32(label.encode()), draw])


def draw_data(
    stream: str, law: str, n: int, band: str, draw: int, c: float
) -> tuple[pd.DataFrame, int]:
    """One draw's data and the fold seed every arm of it shares."""
    data_seed, fold_seed = stream_seed(stream, law, n, band, draw).spawn(2)
    data = LAWS[law].draw(n, c, np.random.default_rng(data_seed))
    return discrete(data), int(fold_seed.generate_state(1)[0])


def discrete(data: pd.DataFrame) -> pd.DataFrame:
    """Integer treatment and feature columns, so the estimands read ``blip[A2:1:...]``."""
    for column in ("A1", "A2", "V"):
        if column in data:
            data[column] = data[column].astype(int)
    return data


def tune_seed(law: str, n: int, value: float, draw: int) -> np.random.SeedSequence:
    """The seed of one tuning draw: the tuning stream, the law, the record and the grid value."""
    label = f"{law}/n{n}/c{value:g}"
    return np.random.SeedSequence([STREAMS["tune"], zlib.crc32(label.encode()), draw])


# ---------------------------------------------------------------- k_eff and fits
def node_information(law: str, data: pd.DataFrame) -> dict[int, float]:
    """``k_eff`` of every discrete node of one draw (the floor's own reading).

    A draw of ``balanced`` with an empty cell has a constant ``A1V``; the reading's
    warning that it drops it is silenced.
    """
    spec = LAWS[law]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return structural._node_cell_information(
            data, blip_features=dict(spec.blip_features), **spec.columns()
        )


def information(law: str, data: pd.DataFrame) -> float:
    """The rep's ``k_eff``: the least over its discrete nodes; 0 if the reading refuses."""
    try:
        values = node_information(law, data)
    except DataError:
        return 0.0
    return float(min(values.values())) if values else math.inf


def refusal_kind(error: BaseException) -> str:
    """The kind of a refusal or crash, from its type and message."""
    message = str(error)
    if isinstance(error, DataError):
        if "rows' worth of information" in message:
            return "floor"
        if message.startswith("the training rows of fold"):
            return "fold_check"
        if "positivity fails" in message:
            return "cell_rule"
        return "data_error"
    return "crash"


#: The per-rep reading of a fit: the estimate, its SE and the shipped interval.
READING: Final[tuple[str, ...]] = (
    "estimate", "std_error", "ci_lower", "ci_upper", "effective_df", "interval_scale",
)  # fmt: skip


def fit_arm(
    law: str, arm: Arm, data: pd.DataFrame, fold_seed: int, *, spec: Law | None = None
) -> dict[str, Any]:
    """Fit one arm on one draw with the floor off; returns the reading or the refusal.

    The reading holds ``psi`` and ``std_err`` and the shipped interval of the target:
    ``ci_lower``, ``ci_upper``, ``effective_df`` and ``interval_scale``.  ``spec`` replaces the
    declared law's fit arguments (the design test's mutation control).
    """
    structural._ENFORCE_CELL_FLOOR = False
    spec = LAWS[law] if spec is None else spec
    model = StructuralNestedMean(
        dict(spec.regimens) if spec.regimens is not None else None,
        reference=spec.reference,
        blip_features=dict(spec.blip_features),
        n_folds=arm.n_folds,
        random_state=fold_seed,
        **learners(arm.learner),
    )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = model.fit(data, family="gaussian", **spec.columns(), **spec.fit_kwargs)
        row = result.to_frame().set_index("estimand").loc[spec.target]
        values: dict[str, float] = {
            "estimate": float(row["psi"]),
            "std_error": float(row["std_err"]),
            "ci_lower": float(row["ci_lower"]),
            "ci_upper": float(row["ci_upper"]),
            "effective_df": math.nan if row["effective_df"] is None else float(row["effective_df"]),
        }
        scale = str(row["interval_scale"])
    except Exception as error:
        return {"status": refusal_kind(error), "error": type(error).__name__,
                "message": str(error)[:160]}  # fmt: skip
    finite = all(np.isfinite(values[k]) for k in ("estimate", "std_error", "ci_lower", "ci_upper"))
    if not (finite and values["std_error"] > 0):
        return {"status": "no_estimate", "error": "", "message": ""}
    return {"status": "ok", **values, "interval_scale": scale, "error": "", "message": ""}


def shipped_covered(rows: pd.DataFrame) -> np.ndarray:
    """Whether each rep's shipped interval ``[ci_lower, ci_upper]`` covers the truth."""
    truth = rows["truth"].to_numpy(dtype=float)
    lower, upper = rows["ci_lower"].to_numpy(dtype=float), rows["ci_upper"].to_numpy(dtype=float)
    return (lower <= truth) & (truth <= upper)


def wald_covered(rows: pd.DataFrame) -> np.ndarray:
    """Whether each rep's Wald interval ``psi +- z_{0.975} std_err`` covers the truth."""
    half = norm.ppf(0.5 + NOMINAL / 2.0) * rows["std_error"].to_numpy(dtype=float)
    error = rows["estimate"].to_numpy(dtype=float) - rows["truth"].to_numpy(dtype=float)
    return np.abs(error) <= half


def t_covered(rows: pd.DataFrame) -> np.ndarray:
    """Whether each rep's ``t`` interval at ``k_eff - 1`` df covers the truth (descriptive)."""
    df = np.maximum(rows["k_eff"].to_numpy(dtype=float) - 1.0, 1.0)
    half = t.ppf(0.5 + NOMINAL / 2.0, df) * rows["std_error"].to_numpy(dtype=float)
    error = rows["estimate"].to_numpy(dtype=float) - rows["truth"].to_numpy(dtype=float)
    return np.abs(error) <= half


def interval_scale_se(rows: pd.DataFrame) -> np.ndarray:
    """Each rep's SE on its interval's own scale: half the shipped width over ``t_df``."""
    df = rows["effective_df"].to_numpy(dtype=float)
    quantile = np.where(
        np.isfinite(df), t.ppf(0.5 + NOMINAL / 2.0, np.where(np.isfinite(df), df, 1.0)),
        norm.ppf(0.5 + NOMINAL / 2.0),
    )  # fmt: skip
    width = rows["ci_upper"].to_numpy(dtype=float) - rows["ci_lower"].to_numpy(dtype=float)
    return width / (2.0 * quantile)


# ---------------------------------------------------------------- tuning
def tune_choice(k_effs: Mapping[float, np.ndarray], band: Band) -> dict[str, float]:
    """The tuning value of one (law, record, band) from each grid value's ``k_eff`` draws.

    Among the grid values whose in-band draws put at least :data:`TUNE_LOWER_SHARE` in the
    lower half, the one with the largest in-band mass; ties go to the first.  A band no value
    reaches with mass :data:`TUNE_MIN_MASS` is returned with ``ok = 0``.
    """
    best: dict[str, float] = {"c": math.nan, "mass": 0.0, "lower_share": math.nan, "ok": 0.0}
    for value, draws in k_effs.items():
        draws = np.asarray(draws, dtype=float)
        inside = (draws >= band.low) & (draws < band.high)
        mass = float(inside.mean())
        if not inside.any():
            continue
        low, high = band.lower_half
        share = float(((draws >= low) & (draws < high))[inside].mean())
        if share >= TUNE_LOWER_SHARE and mass > best["mass"]:
            best = {"c": float(value), "mass": mass, "lower_share": share, "ok": 0.0}
    best["ok"] = float(best["mass"] >= TUNE_MIN_MASS)
    return best


def kept_per_draw(mass: float, lower_share: float = 1.0) -> float:
    """Expected kept fits per own draw of a unit, as the cap and the budget read it.

    The tuned in-band mass, times the share the lower-half admission keeps (all of it when the
    in-band lower-half share is at least :data:`LOWER_SHARE`, else twice that share), times
    ``1 - FOLD_LOSS``.
    """
    admitted = min(1.0, lower_share / LOWER_SHARE) if np.isfinite(lower_share) else 1.0
    return max(mass, TUNE_MIN_MASS) * admitted * (1.0 - FOLD_LOSS)


def draw_cap(replicates: int, mass: float, lower_share: float = 1.0) -> int:
    """A cell's cap on own draws: :data:`CAP_SLACK` times R over :func:`kept_per_draw`."""
    return math.ceil(CAP_SLACK * replicates / kept_per_draw(mass, lower_share))


# ---------------------------------------------------------------- kept fits
def kept_rows(
    rows: pd.DataFrame, bands: Mapping[str, int], *, through: int | None = None
) -> pd.DataFrame:
    """The kept fits of every ``(law, n, arm, band)`` cell of a stage.

    Parameters
    ----------
    rows : pandas.DataFrame
        Every rep row: ``law, n, arm, gen_band, chunk, draw, k_eff, status`` and the reading.
    bands : mapping
        The stage's bands by name, each with its target kept fits.
    through : int, optional
        Read only chunks up to this index.

    Returns
    -------
    pandas.DataFrame
        The kept rows, with a ``band`` column (the receiving band) and ``credited`` (1 when the
        rep came from another band's draws).  In canonical order (chunk, own draws before
        credited ones, generating band, draw), a rep is admitted only if it keeps the cell's
        lower-half share at least :data:`LOWER_SHARE`, own and credited reps alike, and each
        cell holds at most its target.
    """
    if through is not None:
        rows = rows.loc[rows["chunk"] <= through]
    stage = sorted((band_named(name) for name in bands), key=lambda b: b.low)
    ok = rows.loc[rows["status"] == "ok"].copy()
    own = np.zeros(len(ok), dtype=bool)
    receiving = np.full(len(ok), "", dtype=object)
    k_eff = ok["k_eff"].to_numpy(dtype=float)
    gen = ok["gen_band"].to_numpy()
    for i in range(len(ok)):
        home = band_named(gen[i])
        if home.contains(k_eff[i]) and gen[i] in bands:
            own[i], receiving[i] = True, gen[i]
            continue
        landing = [b for b in stage if b.contains(k_eff[i])]
        if landing:
            receiving[i] = landing[-1].name
    ok["band"], ok["credited"] = receiving, (~own).astype(int)
    ok = ok.loc[ok["band"] != ""]
    ok = ok.sort_values(["chunk", "credited", "gen_band", "draw"], kind="stable")
    out = []
    for (_, _, _, band_name), group in ok.groupby(["law", "n", "arm", "band"], sort=True):
        band, target = band_named(band_name), bands[band_name]
        lower = total = 0
        keep = []
        for index, value in zip(group.index, group["k_eff"].to_numpy(), strict=True):
            if total >= target:
                break
            is_lower = band.in_lower_half(float(value))
            if not is_lower and (lower / (total + 1)) < LOWER_SHARE:
                continue
            keep.append(index)
            total += 1
            lower += int(is_lower)
        out.append(group.loc[keep])
    columns = [*rows.columns, "band", "credited"]
    return pd.concat(out) if out else pd.DataFrame(columns=columns)


# ---------------------------------------------------------------- readings
def _share(values: pd.Series, bounds: tuple[float, float]) -> float:
    return float(((values >= bounds[0]) & (values < bounds[1])).mean())


def cell_reading(group: pd.DataFrame, band: Band, *, seed: int) -> dict[str, Any]:
    """Shipped coverage with its 99% interval, and the descriptive readings, of one cell."""
    covered = int(group["covered"].sum())
    kept = len(group)
    coverage = clopper_pearson(covered, kept, confidence_level=LEVEL)
    frame = group[["estimate", "std_error", "truth"]].reset_index(drop=True)
    frame["replicate"] = np.arange(kept)
    ratio = se_ratio_interval(
        frame, replicates=MARGINS.bootstrap_replicates, confidence_level=LEVEL, seed=seed
    )
    estimate = frame["estimate"].to_numpy()
    sd = float(estimate.std(ddof=1))
    low, high = band.lowest_integer
    at_lowest = group.loc[(group["k_eff"] >= low) & (group["k_eff"] < high)]
    own = group.loc[group["credited"] == 0]
    credited = group.loc[group["credited"] == 1]
    return {
        "kept": kept,
        "coverage": covered / kept,
        "coverage_low": coverage.low,
        "coverage_high": coverage.high,
        "own_kept": len(own),
        "own_coverage": float(own["covered"].mean()) if len(own) else math.nan,
        "credited": len(credited),
        "credited_coverage": float(credited["covered"].mean()) if len(credited) else math.nan,
        "lower_share": _share(group["k_eff"], band.lower_half),
        "lowest_integer_kept": len(at_lowest),
        "lowest_integer_coverage": float(at_lowest["covered"].mean()) if len(at_lowest) else math.nan,
        "median_effective_df": float(group["effective_df"].median()),
        "wald_coverage": float(wald_covered(group).mean()),
        "t_keff_coverage": float(t_covered(group).mean()),
        "se_ratio": float(frame["std_error"].mean()) / sd,
        "se_ratio_low": ratio.low,
        "se_ratio_high": ratio.high,
        "interval_se_ratio": float(interval_scale_se(group).mean()) / sd,
        "ratio_spread": calibration.ratio_spread(estimate, frame["std_error"].to_numpy()),
        "bias_over_sd": float(estimate.mean() - frame["truth"].iloc[0]) / sd,
        "mean_k_eff": float(group["k_eff"].mean()),
    }  # fmt: skip


def se_gate(reading: Mapping[str, Any]) -> bool:
    """The SE half of the rule: none.  Every cell passes it.

    The Wald SE ratio ``mean(std_err) / SD`` is reported and gates nothing: ``std_err`` is
    anti-conservative at small df by design, and the shipped skew-t interval makes up for it,
    so a Wald SE gate would reject cells whose shipped interval covers.  An interval-scale SE
    gate (for example on ``interval_se_ratio``) goes here, with its pass probability in
    :func:`cell_pass_probability`.
    """
    return True


def cell_passes(reading: Mapping[str, Any], target: int) -> bool:
    """The guide's coverage rule, two-sided, and the cell is neither short nor off its shape.

    The exact 99% interval of the shipped coverage lies inside [0.92, 0.98], so under- and
    over-coverage both fail; the cell holds its target kept fits and a lower-half share of at
    least :data:`LOWER_SHARE`; and :func:`se_gate` passes.
    """
    c_low, c_high = MARGINS.calibration_coverage
    return bool(
        reading["kept"] >= target
        and reading["lower_share"] >= LOWER_SHARE
        and c_low <= reading["coverage_low"]
        and reading["coverage_high"] <= c_high
        and se_gate(reading)
    )


def below_nominal(reading: Mapping[str, Any]) -> bool:
    """A boundary reading below nominal: the exact 99% coverage interval's upper end < 0.95."""
    return bool(reading["coverage_high"] < NOMINAL)


def chosen_floor(passed: Mapping[str, bool]) -> int | None:
    """The smallest candidate whose ``[K', 2K')`` bands all pass for every ``K' >= K``.

    ``passed`` maps a family band's name to whether every cell of it passed.
    """
    chosen = None
    for candidate in reversed(CANDIDATES):
        if passed.get(Band(float(candidate)).name, False):
            chosen = candidate
        else:
            break
    return chosen


def screened_below(boundary: pd.DataFrame) -> pd.DataFrame:
    """The screened boundary cells that read below nominal, lowest coverage first."""
    if not len(boundary):
        return boundary
    below = boundary.loc[boundary.apply(below_nominal, axis=1)]
    return below.sort_values(["coverage_high", "law", "n", "arm"], kind="stable")


def boundary_holds(confirmed: pd.DataFrame) -> bool:
    """Some confirmation cell (fresh draws, :data:`BOUNDARY_CONFIRM_KEPT` kept fits) reads below
    nominal."""
    if not len(confirmed):
        return False
    full = confirmed.loc[confirmed["kept"] >= confirmed["target"]]
    return bool(full.apply(below_nominal, axis=1).any()) if len(full) else False


def returns_to_review(floor: int | None, boundary: bool, failures_ok: bool = True) -> list[str]:
    """Every reason the plan returns to review."""
    reasons = []
    if floor is None:
        reasons.append("no candidate passes")
    elif floor == CANDIDATES[-1]:
        reasons.append("K = 10: rerun SP n = 500 of structural-nested-mean")
    if floor is not None and not boundary:
        reasons.append("no [K/2, K) cell reads below nominal on its confirmation draws")
    if not failures_ok:
        reasons.append(f"a cell's failures exceed FAILURE_BOUND = {FAILURE_BOUND}")
    return reasons


def failure_shares(rows: pd.DataFrame) -> pd.DataFrame:
    """Per cell, the share of its own in-band draws whose status counts against the bound.

    ``gated`` marks the cells the bound applies to: those of a ``[K, 2K)`` band of some
    candidate.  A boundary band below every candidate's ``[K, 2K)`` is reported only.
    """
    if not len(rows):
        columns = ["law", "n", "arm", "gen_band", "draws", "failures", "share", "gated"]
        return pd.DataFrame(columns=columns)
    k_eff = rows["k_eff"].to_numpy(dtype=float)
    inside = np.array(
        [band_named(b).contains(k) for b, k in zip(rows["gen_band"], k_eff, strict=True)]
    )
    own = rows.loc[inside].assign(failed=lambda f: f["status"].isin(FAILURE_STATUSES).astype(int))
    out = (
        own.groupby(["law", "n", "arm", "gen_band"])
        .agg(draws=("failed", "size"), failures=("failed", "sum"))
        .reset_index()
    )
    out["share"] = out["failures"] / out["draws"]
    family = {Band(float(k)).name for k in CANDIDATES}
    out["gated"] = out["gen_band"].isin(family)
    return out


# ---------------------------------------------------------------- sizing
_NODES, _WEIGHTS = np.polynomial.hermite_e.hermegauss(31)
_WEIGHTS = _WEIGHTS / _WEIGHTS.sum()


def cell_pass_probability(replicates: int, coverage: float) -> float:
    """A cell's pass probability at ``replicates`` kept fits and true ``coverage``.

    The coverage half of the guide's rule; :func:`se_gate` adds no factor.
    """
    return calibration.coverage_half_pass(MARGINS, replicates, coverage)


def predictive_pass(replicates: int, coverage: float, kept: int) -> float:
    """:func:`cell_pass_probability` averaged over the binomial noise of a pilot coverage."""
    sd = math.sqrt(max(coverage * (1.0 - coverage), 1e-6) / kept)
    values = np.clip(coverage + sd * _NODES, 0.0, 1.0)
    return float(np.sum(_WEIGHTS * [cell_pass_probability(replicates, v) for v in values]))


def arm_pool(cells: pd.DataFrame) -> pd.DataFrame:
    """Each arm's pilot coverage pooled over its cells, its kept fits, cells and predictive SD."""
    covered = (cells["coverage"] * cells["kept"]).groupby(cells["arm"]).sum()
    pooled = pd.DataFrame(
        {"kept": cells.groupby("arm")["kept"].sum(), "cells": cells.groupby("arm").size()}
    )
    pooled["coverage"] = covered / pooled["kept"]
    pooled["predictive_sd"] = np.sqrt(
        pooled["coverage"] * (1 - pooled["coverage"]) / pooled["kept"]
    )
    return pooled


def predictive_family_pass(cells: pd.DataFrame, replicates: int) -> float:
    """The product over cells of each cell's predictive pass, at its arm's pooled coverage."""
    log = 0.0
    for _, arm in arm_pool(cells).iterrows():
        p = predictive_pass(replicates, float(arm["coverage"]), int(arm["kept"]))
        if p <= 0.0:
            return 0.0
        log += int(arm["cells"]) * math.log(p)
    return math.exp(log)


def arm_pooled_replicates(cells: pd.DataFrame) -> int | None:
    """The arm-pooled predictive rule: the smallest multiple of 400 with family pass >= 0.95."""
    for replicates in range(REPLICATE_FLOOR, REPLICATE_CAP + 1, REPLICATE_STEP):
        if predictive_family_pass(cells, replicates) >= FAMILY_PASS:
            return replicates
    return None


def at_target_replicates(cells: int) -> int | None:
    """The fallback size: coverage 0.95, family product of ``cells`` >= 0.95."""
    per_cell = FAMILY_PASS ** (1.0 / cells)
    for replicates in range(REPLICATE_FLOOR, REPLICATE_CAP + 1, REPLICATE_STEP):
        if cell_pass_probability(replicates, NOMINAL) >= per_cell:
            return replicates
    return None


def fallback_applies(cells: pd.DataFrame) -> bool:
    """Whether some arm's pooled predictive SD of coverage is at least :data:`FALLBACK_SD`."""
    return bool((arm_pool(cells)["predictive_sd"] >= FALLBACK_SD).any())


def fallback_replicates(cells: pd.DataFrame) -> tuple[int | None, list[int]]:
    """The fallback's at-target size, and the rows whose pilot it extends.

    A cell whose plug-in pass at that size, at its own pilot coverage, is below
    :data:`EXTEND_BELOW` has its pilot extended.
    """
    replicates = at_target_replicates(len(family_cells(CANDIDATES[0])))
    size = replicates if replicates is not None else REPLICATE_CAP
    extend = [
        int(index)
        for index, row in cells.iterrows()
        if cell_pass_probability(size, float(row["coverage"])) < EXTEND_BELOW
        and int(row["kept"]) < PILOT_EXTENSION
    ]
    return replicates, extend


def sizing(cells: pd.DataFrame) -> dict[str, Any]:
    """The mechanical sizing of the primary from the pilot's cell readings."""
    if cells.empty:
        return {"rule": "none", "replicates": None, "extend": [], "family_pass": math.nan}
    pooled = arm_pool(cells).reset_index().to_dict("records")
    if not fallback_applies(cells):
        replicates = arm_pooled_replicates(cells)
        if replicates is not None:
            return {"rule": "arm_pooled", "replicates": replicates, "extend": [],
                    "family_pass": predictive_family_pass(cells, replicates),
                    "arms": pooled}  # fmt: skip
    replicates, extend = fallback_replicates(cells)
    return {"rule": "fallback", "replicates": replicates, "extend": extend,
            "family_pass": math.nan, "arms": pooled}  # fmt: skip


def false_pass(replicates: int, coverage: float = FALSE_PASS_COVERAGE) -> float:
    """The designed chance that a cell of true coverage ``coverage`` passes the coverage rule."""
    return cell_pass_probability(replicates, coverage)


def boundary_power(replicates: int, coverage: float) -> float:
    """P(the exact 99% coverage interval's upper end < 0.95) at true ``coverage``."""
    hits = np.arange(replicates + 1)
    upper = np.array(
        [clopper_pearson(int(h), replicates, confidence_level=LEVEL).high for h in hits]
    )
    below = hits[upper < NOMINAL]
    return float(binom.cdf(below.max(), replicates, coverage)) if len(below) else 0.0


# ---------------------------------------------------------------- thick-cell bias
def thick_bias_limit(draws: int) -> float:
    """The largest ``|bias| / SD`` reading consistent with :data:`THICK_BIAS` at ``draws``.

    The check fails only when the reading's 99% interval lies wholly beyond the bound: the bound
    plus ``z_{0.995} / sqrt(draws)``.
    """
    return THICK_BIAS + float(norm.ppf(0.5 + LEVEL / 2.0)) / math.sqrt(draws)


def thick_readings(
    law: str,
    draws: int = THICK_DRAWS,
    *,
    arms: Sequence[Arm] = ARMS,
    n: int = THICK_N,
    spec: Law | None = None,
    value: float | None = None,
) -> dict[str, dict[str, float]]:
    """Bias over SD, shipped coverage and kept fits of each arm at the law's thick cell.

    ``draws`` draws of the design stream at :data:`THICK_CHOICE` (or ``value``), every arm on
    the same data.  ``spec`` replaces the law's fit arguments, for the mutation control.
    """
    value = THICK_CHOICE[law] if value is None else value
    estimates: dict[str, list[float]] = {arm.name: [] for arm in arms}
    covered: dict[str, list[bool]] = {arm.name: [] for arm in arms}
    k_effs = []
    for draw in range(draws):
        data, fold_seed = draw_data("design", law, n, "thick", draw, value)
        k_effs.append(information(law, data))
        for arm in arms:
            reading = fit_arm(law, arm, data, fold_seed, spec=spec)
            if reading["status"] != "ok":
                continue
            estimates[arm.name].append(reading["estimate"])
            truth = LAWS[law].truth
            covered[arm.name].append(reading["ci_lower"] <= truth <= reading["ci_upper"])
    out = {}
    for arm in arms:
        values = np.asarray(estimates[arm.name])
        sd = float(values.std(ddof=1)) if len(values) > 2 else math.nan
        out[arm.name] = {
            "kept": float(len(values)),
            "bias_over_sd": float(values.mean() - LAWS[law].truth) / sd,
            "coverage": float(np.mean(covered[arm.name])) if len(values) else math.nan,
            "min_k_eff": float(min(k_effs)),
        }
    return out


# ---------------------------------------------------------------- budget
def draws_per_kept(mass: float, lower_share: float = 1.0) -> float:
    """Draws per kept fit at a tuned in-band mass (:func:`kept_per_draw`)."""
    return 1.0 / kept_per_draw(mass, lower_share)


def cpu_hours(
    kept: Mapping[str, int],
    masses: Iterable[tuple[str, int, str, float]],
    arms: Sequence[str] | None = None,
) -> float:
    """CPU hours of a stage: ``kept`` fits per band name, over each generating unit's mass.

    ``masses`` lists ``(law, n, band, mass)``; every draw of a unit fits ``arms`` (all five by
    default) and reads ``k_eff`` once.
    """
    names = [arm.name for arm in ARMS] if arms is None else list(arms)
    seconds = 0.0
    for _law, n, band, mass in masses:
        if band not in kept:
            continue
        per_draw = SMOKE_KEFF_SECONDS + sum(SMOKE_SECONDS[(name, n)] for name in names)
        seconds += kept[band] * draws_per_kept(mass) * per_draw
    return seconds / 3_600.0


def stage_bands(stage: str, candidate: int = CANDIDATES[0], replicates: int = 0) -> dict[str, int]:
    """The bands of a stage with their target kept fits."""
    if stage == "pilot":
        return {band.name: PILOT_KEPT for band in family_bands(CANDIDATES[0])}
    bands = {band.name: replicates for band in family_bands(candidate)}
    bands[boundary_band(candidate).name] = BOUNDARY_KEPT
    return bands


def units(bands: Sequence[str]) -> list[tuple[str, int, str]]:
    """Every generating unit ``(law, n, band)`` of a stage."""
    return [(law, n, band) for band in bands for n in RECORDS for law in LAWS]
