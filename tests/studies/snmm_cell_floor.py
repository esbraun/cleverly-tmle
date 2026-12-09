r"""The declaration of the X165-F10 study: where :data:`CELL_INFORMATION_FLOOR` should sit.

``StructuralNestedMean`` refuses a discrete node whose weakest cell contrast holds fewer than
:data:`~cleverly.longitudinal.structural.CELL_INFORMATION_FLOOR` rows' worth of information
(``k_eff``, :func:`~cleverly.longitudinal.structural._node_cell_information`).  This study fixes
the floor as the smallest candidate in :data:`CANDIDATES` above which the shipped interval is
calibrated on every law, and checks that the boundary sits there: below the chosen floor, at
least one law reads below nominal.

Design (F10 plan rev 4, "Study"):

* **Hook.** Every study fit sets ``structural._ENFORCE_CELL_FLOOR = False`` (:func:`fit_arm`), so
  a rep below the candidate floor still fits.  F1's cell rule and the training-fold check stay
  on.  Every rep records its ``k_eff`` (the minimum over discrete nodes), and its band is read
  from that value, never from the tuning parameter.
* **Laws** (:data:`LAWS`): ``r04`` (binary, weak cell at ``A1 = 1``), ``complement`` (weak cell
  at ``A1 = 0``), ``three_level`` (a node of three levels with a thin reference level),
  ``product`` (a product feature ``A1*V``), ``additive`` (an additive design whose joint cell
  ``A1 = V = 1`` is empty) and ``balanced`` (a product cell of about ``4 k_eff`` rows split
  near 50/50).  Each law has one target, the coefficient its weak cell identifies, and one
  tuning parameter ``c``: a logit shift, or for ``balanced`` the expected rows of the cell.
* **Records:** :data:`RECORDS`, n = 500 and n = 2,000.
* **Arms** (:data:`ARMS`): ``GLM`` and a spline-basis ``LogisticRegression`` (outcome on a
  spline-basis ``LinearRegression``), each cross-fitted at ``n_folds`` 2 and 10, plus an
  in-sample ``GLM`` arm.  Every arm of a draw fits the same data (common random numbers).
* **Bands.** A band ``[K', 2K')`` is read for each ``K' >= K`` at the candidate under test, and
  the boundary band ``[K/2, K)`` of the candidate chosen.  ``c`` is tuned per (law, record,
  band) (:func:`tune_choice`) so that at least :data:`TUNE_LOWER_SHARE` of in-band draws lie in
  the lower half ``[K', 1.5 K')`` while the in-band mass is largest.
* **Kept fits** (:func:`kept_rows`).  A kept fit is a rep whose ``k_eff`` lies in its band and
  whose arm returned an estimate.  A rep outside its band is credited to the declared band of
  the same cell with the largest lower edge that contains it, if admitting it keeps that
  band's lower-half share at least 0.5; otherwise it is discarded.  Draws run in lockstep rounds
  of :data:`CHUNK_DRAWS`, and a cell stops at the first round that brings it :math:`R` kept
  fits (truncated to the first :math:`R` in canonical order) or at its draw cap
  (:func:`draw_cap`); a capped cell is reported short and fails.
* **Refusals** are counted by kind (:func:`refusal_kind`) and never count against
  :data:`FAILURE_BOUND`.  At ``n_folds = 2`` the training-fold check refuses clumped splits,
  so coverage there is conditional on that check passing.  A floor refusal in a study fit means
  the hook failed, and the run stops.
* **Readings:** coverage and SE/SD per (law, record, arm, band) with their 99% intervals,
  coverage at the lowest integer ``k_eff`` of the band, the realized lower-half share, the
  ``t`` reference (``k_eff - 1`` df) on the boundary band, and refusal and crash counts.
* **Rule** (:func:`chosen_floor`, :func:`boundary_holds`).  A cell passes the guide's
  calibration rule (:func:`cell_passes`).  K is the smallest candidate whose ``[K', 2K')`` cells
  for every ``K' >= K`` all pass.  The boundary holds when, on at least one law, a ``[K/2, K)``
  cell reads below nominal: the upper end of its exact 99% coverage interval is below 0.95.  If
  not, or if K is 10 or none passes, the plan returns to review (and K = 10 triggers the ``SP``
  n = 500 rerun of ``structural-nested-mean``).
* **Sizing** (:func:`arm_pooled_replicates`, :func:`fallback_replicates`).  The pilot reads
  :data:`PILOT_KEPT` kept fits of every ``[K', 2K')`` cell at K = 5.  The family is every cell
  the rule reads jointly (:func:`family_cells`, 240 at K = 5), sized at the smallest multiple
  of 400 kept fits whose predictive family-wise pass probability is at least 0.95.  When a
  cell's predictive SD of the SE ratio is at least :data:`FALLBACK_SD` (half the band's half
  width) or no size up to :data:`REPLICATE_CAP` reaches 0.95, the guide's fallback applies:
  every cell is sized at target (SE ratio 1, coverage 0.95, family product at least 0.95) and
  every cell whose plug-in pass is below 0.90 has its pilot extended to
  :data:`PILOT_EXTENSION` kept fits.  The boundary cells take :data:`BOUNDARY_KEPT` kept fits,
  sized to show failure (:func:`boundary_power`).

Budget, from the smoke run's seconds per fit (:data:`SMOKE_SECONDS`; a draw fits all five arms,
about 0.46 CPU-s at n = 500 and 0.83 at n = 2,000) and the smoke tuning's in-band masses:
tuning about 0.4 CPU-h, the pilot about 5.4 CPU-h (27 if the fallback extends every cell), the
primary about 36 CPU-h at R = 2,400, 57 at 4,000 and 90 at 6,400, plus about 3.4 per boundary
band.  The designed false-pass chance of a cell of true coverage 0.92 is about 0.005 at every
R from 1,200 (:func:`false_pass`).

Seed streams (:data:`STREAMS`) are distinct: tuning, pilot and primary never share a draw.  The
driver is :mod:`tests.studies.snmm_cell_floor_run`; the design test is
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
from scipy.stats import binom, t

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
#: The declared failure bound: crashes (not refusals) over draws.
FAILURE_BOUND: Final[float] = 0.01
#: The guide's margins: SE ratio in [0.93, 1.07], coverage in [0.92, 0.98], both at 99%.
MARGINS: Final[Margins] = Margins()
#: Nominal coverage, and the level of the readings' intervals.
NOMINAL: Final[float] = 0.95
LEVEL: Final[float] = 0.99

#: Kept fits per pilot cell, and per extended pilot cell under the fallback.
PILOT_KEPT: Final[int] = 400
PILOT_EXTENSION: Final[int] = 2_000
#: Kept fits per boundary ``[K/2, K)`` cell.
BOUNDARY_KEPT: Final[int] = 600
#: The step, floor and cap of the primary's kept fits per family cell.
REPLICATE_STEP: Final[int] = 400
REPLICATE_FLOOR: Final[int] = 1_200
REPLICATE_CAP: Final[int] = 12_000
#: The family-wise pass probability the sizing must reach.
FAMILY_PASS: Final[float] = 0.95
#: The plug-in pass below which the fallback extends a cell's pilot.
EXTEND_BELOW: Final[float] = 0.90
#: The predictive SD of the SE ratio at which the fallback applies: half the band's half width.
FALLBACK_SD: Final[float] = (MARGINS.calibration_se_ratio[1] - MARGINS.calibration_se_ratio[0]) / 4
#: The true coverage at which the declaration states the designed false-pass chance.
FALSE_PASS_COVERAGE: Final[float] = 0.92
#: The true coverage at which the boundary cells must read below nominal with
#: :data:`BOUNDARY_POWER` (the design test checks it).
BOUNDARY_COVERAGE: Final[float] = 0.90
BOUNDARY_POWER: Final[float] = 0.90

#: Draws per checkpoint chunk; every active generating unit draws one chunk per round.
CHUNK_DRAWS: Final[int] = 20
#: A cell's draw cap is this multiple of R over the tuned in-band mass.
CAP_SLACK: Final[float] = 2.0
#: Tuning: draws per grid value, the lower-half share it targets, the least in-band mass.
TUNE_DRAWS: Final[int] = 200
TUNE_LOWER_SHARE: Final[float] = 0.55
TUNE_MIN_MASS: Final[float] = 0.25
#: The realized lower-half share a cell must keep to be read.
LOWER_SHARE: Final[float] = 0.5

#: The named seed streams.  No two stages share one, and no other study holds these roots.
TUNE_SEED: Final[int] = 2026120901
PILOT_SEED: Final[int] = 2026120902
PILOT_EXTENSION_SEED: Final[int] = 2026120903
PRIMARY_SEED: Final[int] = 2026120904
BOOTSTRAP_SEED: Final[int] = 2026120905
STREAMS: Final[dict[str, int]] = {
    "tune": TUNE_SEED,
    "pilot": PILOT_SEED,
    "pilot_extension": PILOT_EXTENSION_SEED,
    "primary": PRIMARY_SEED,
    "bootstrap": BOOTSTRAP_SEED,
}

#: Seconds per fit measured by the driver's smoke run (n = 500 and 2,000), per arm.  The
#: CPU-hour estimates (:func:`cpu_hours`) read them.
SMOKE_SECONDS: Final[dict[tuple[str, int], float]] = {
    ("glm_k2", 500): 0.044,
    ("glm_k10", 500): 0.072,
    ("glm_k1", 500): 0.042,
    ("spline_k2", 500): 0.074,
    ("spline_k10", 500): 0.230,
    ("glm_k2", 2_000): 0.096,
    ("glm_k10", 2_000): 0.149,
    ("glm_k1", 2_000): 0.096,
    ("spline_k2", 2_000): 0.133,
    ("spline_k10", 2_000): 0.356,
}
#: Seconds per ``k_eff`` evaluation and per draw of the data, measured by the smoke run.
SMOKE_KEFF_SECONDS: Final[float] = 0.006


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
    """The logit-shift grid of every law but ``balanced``: -9 to 0 by 0.1."""
    return np.round(np.arange(-9.0, 0.001, 0.1), 2)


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
    w, a1, l2 = _history(n, rng)
    v = rng.binomial(1, 0.5, size=n).astype(float)
    a2 = rng.binomial(1, expit(0.5 * l2 + c * a1 * v)).astype(float)
    y = w + l2 + a1 + (0.5 + 0.7 * a1 * v) * a2 + rng.normal(size=n)
    return pd.DataFrame({"W": w, "V": v, "A1": a1, "L2": l2, "A2": a2, "Y": y})


def _draw_additive(n: int, c: float, rng: np.random.Generator) -> pd.DataFrame:
    w, a1, l2 = _history(n, rng)
    v = (1.0 - a1) * rng.binomial(1, 0.4, size=n)
    a2 = rng.binomial(1, expit(0.5 * l2 + c * v)).astype(float)
    y = w + l2 + a1 + (0.5 + 0.7 * a1 + 0.4 * v) * a2 + rng.normal(size=n)
    return pd.DataFrame({"W": w, "A1": a1, "L2": l2, "V": v, "A2": a2, "Y": y})


def _draw_balanced(n: int, c: float, rng: np.random.Generator) -> pd.DataFrame:
    # ``c`` is the expected rows of the cell A1 * V = 1; P(A1 = 1) = 1/2 by symmetry of W.
    w, a1, l2 = _history(n, rng)
    v = rng.binomial(1, min(2.0 * c / n, 1.0), size=n).astype(float)
    cell = a1 * v
    a2 = rng.binomial(1, expit(0.5 * l2 * (1.0 - cell))).astype(float)
    y = w + l2 + a1 + (0.5 + 0.7 * cell) * a2 + rng.normal(size=n)
    return pd.DataFrame({"W": w, "V": v, "A1": a1, "L2": l2, "A2": a2, "Y": y})


LAWS: Final[dict[str, Law]] = {
    law.name: law
    for law in (
        Law(
            "r04", _draw_r04, _STATIC, "n", {1: [], 2: ["A1"]}, ("W",), ((), ("L2",)),
            "blip[A2:1:A1]", 0.7, _logit_grid, "A1 = 1",
        ),
        Law(
            "complement", _draw_complement, _STATIC, "n", {1: [], 2: ["A1"]}, ("W",),
            ((), ("L2",)), "blip[A2:1:intercept]", 0.5, _logit_grid, "A1 = 0",
        ),
        Law(
            "three_level", _draw_three_level, _STATIC, "n", {1: [], 2: []}, ("W",),
            ((), ("L2",)), "blip[A2:1:intercept]", 0.5, _logit_grid, "A2 = 0 (reference)",
        ),
        Law(
            "product", _draw_product, _STATIC, "n", {1: [], 2: [("A1", "V")]}, ("W", "V"),
            ((), ("L2",)), "blip[A2:1:A1*V]", 0.7, _logit_grid, "A1 * V = 1",
        ),
        Law(
            "additive", _draw_additive, None, None, {1: [], 2: ["A1", "V"]}, ("W",),
            ((), ("L2", "V")), "blip[A2:1:V]", 0.4, _logit_grid, "A1 = 0, V = 1 (A1 = V = 1 empty)",
        ),
        Law(
            "balanced", _draw_balanced, _STATIC, "n", {1: [], 2: [("A1", "V")]}, ("W", "V"),
            ((), ("L2",)), "blip[A2:1:A1*V]", 0.7, _rows_grid, "A1 * V = 1, A2 near 50/50",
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
    """The outcome and treatment learners of an arm kind."""
    if kind == "glm":
        return {"outcome_learner": GLM(), "treatment_learner": GLM(family="binomial")}
    from sklearn.linear_model import LinearRegression, LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import SplineTransformer

    return {
        "outcome_learner": make_pipeline(
            SplineTransformer(n_knots=5, degree=3), LinearRegression()
        ),
        "treatment_learner": make_pipeline(
            SplineTransformer(n_knots=5, degree=3), LogisticRegression(max_iter=2_000)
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
    """``k_eff`` of every discrete node of one draw (the floor's own reading)."""
    spec = LAWS[law]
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


def fit_arm(law: str, arm: Arm, data: pd.DataFrame, fold_seed: int) -> dict[str, Any]:
    """Fit one arm on one draw with the floor off; returns the reading or the refusal."""
    structural._ENFORCE_CELL_FLOOR = False
    spec = LAWS[law]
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
        estimate, std_error = float(row["psi"]), float(row["std_err"])
    except Exception as error:
        return {"status": refusal_kind(error), "error": type(error).__name__,
                "message": str(error)[:160]}  # fmt: skip
    if not (np.isfinite(estimate) and np.isfinite(std_error) and std_error > 0):
        return {"status": "no_estimate", "error": "", "message": ""}
    return {"status": "ok", "estimate": estimate, "std_error": std_error, "error": "",
            "message": ""}  # fmt: skip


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


def draw_cap(replicates: int, mass: float) -> int:
    """A cell's cap on own draws: :data:`CAP_SLACK` times R over the tuned in-band mass."""
    return math.ceil(CAP_SLACK * replicates / max(mass, TUNE_MIN_MASS))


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
        rep came from another band's draws).  Each cell holds at most its target, the first in
        canonical order: chunk, own draws before credited ones, generating band, draw.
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
        if home.contains(k_eff[i]):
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
        for index, value, credited in zip(
            group.index, group["k_eff"].to_numpy(), group["credited"].to_numpy(), strict=True
        ):
            if total >= target:
                break
            is_lower = band.in_lower_half(float(value))
            if credited and not is_lower and (lower / (total + 1)) < LOWER_SHARE:
                continue
            keep.append(index)
            total += 1
            lower += int(is_lower)
        out.append(group.loc[keep])
    columns = [*rows.columns, "band", "credited"]
    return pd.concat(out) if out else pd.DataFrame(columns=columns)


# ---------------------------------------------------------------- readings
def cell_reading(group: pd.DataFrame, band: Band, *, seed: int) -> dict[str, Any]:
    """Coverage, SE ratio and their 99% intervals for one cell's kept fits."""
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
    lower = band.lower_half
    return {
        "kept": kept,
        "coverage": covered / kept,
        "coverage_low": coverage.low,
        "coverage_high": coverage.high,
        "se_ratio": float(frame["std_error"].mean()) / sd,
        "se_ratio_low": ratio.low,
        "se_ratio_high": ratio.high,
        "ratio_spread": calibration.ratio_spread(estimate, frame["std_error"].to_numpy()),
        "bias_over_sd": float(estimate.mean() - frame["truth"].iloc[0]) / sd,
        "lower_share": float(((group["k_eff"] >= lower[0]) & (group["k_eff"] < lower[1])).mean()),
        "lowest_integer_kept": len(at_lowest),
        "lowest_integer_coverage": float(at_lowest["covered"].mean()) if len(at_lowest) else math.nan,
        "credited": int(group["credited"].sum()),
        "mean_k_eff": float(group["k_eff"].mean()),
    }  # fmt: skip


def t_covered(rows: pd.DataFrame) -> np.ndarray:
    """Whether each rep's ``t`` interval (``k_eff - 1`` df) covers the truth."""
    df = np.maximum(rows["k_eff"].to_numpy(dtype=float) - 1.0, 1.0)
    half = t.ppf(0.5 + NOMINAL / 2.0, df) * rows["std_error"].to_numpy()
    return np.abs(rows["estimate"].to_numpy() - rows["truth"].to_numpy()) <= half


def cell_passes(reading: Mapping[str, Any], target: int) -> bool:
    """The guide's calibration rule, and the cell is neither short nor off its band's shape."""
    low, high = MARGINS.calibration_se_ratio
    c_low, c_high = MARGINS.calibration_coverage
    return bool(
        reading["kept"] >= target
        and reading["lower_share"] >= LOWER_SHARE
        and low <= reading["se_ratio_low"]
        and reading["se_ratio_high"] <= high
        and c_low <= reading["coverage_low"]
        and reading["coverage_high"] <= c_high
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


def boundary_holds(boundary: pd.DataFrame) -> bool:
    """On at least one law, some ``[K/2, K)`` cell reads below nominal."""
    return bool(boundary.apply(below_nominal, axis=1).any()) if len(boundary) else False


def returns_to_review(floor: int | None, boundary: bool) -> list[str]:
    """Every reason the plan returns to review."""
    reasons = []
    if floor is None:
        reasons.append("no candidate passes")
    elif floor == CANDIDATES[-1]:
        reasons.append("K = 10: rerun SP n = 500 of structural-nested-mean")
    if floor is not None and not boundary:
        reasons.append("no [K/2, K) cell reads below nominal")
    return reasons


# ---------------------------------------------------------------- sizing
def _pass_at(replicates: int, ratio: float, coverage: float, spread: float) -> float:
    return calibration.calibration_cell_pass(MARGINS, replicates, ratio, coverage, spread)


def predictive_sd(row: Mapping[str, Any]) -> float:
    """The pilot's predictive SD of a cell's SE ratio."""
    return float(row["se_ratio"]) * float(row["ratio_spread"]) / math.sqrt(int(row["kept"]))


def predictive_family_pass(cells: pd.DataFrame, replicates: int) -> float:
    """The product over cells of each cell's predictive pass probability at ``replicates``."""
    log = 0.0
    for _, row in cells.iterrows():
        draws_row = pd.Series({**row, "draws": int(row["kept"])})
        p = calibration.predictive_calibration_pass(MARGINS, replicates, draws_row)
        if p <= 0.0:
            return 0.0
        log += math.log(p)
    return math.exp(log)


def arm_pooled_replicates(cells: pd.DataFrame) -> int | None:
    """The arm-pooled predictive rule: the smallest multiple of 400 with family pass >= 0.95."""
    for replicates in range(REPLICATE_FLOOR, REPLICATE_CAP + 1, REPLICATE_STEP):
        if predictive_family_pass(cells, replicates) >= FAMILY_PASS:
            return replicates
    return None


def at_target_replicates(cells: int, spread: float) -> int | None:
    """The fallback size: SE ratio 1 and coverage 0.95, family product of ``cells`` >= 0.95."""
    per_cell = FAMILY_PASS ** (1.0 / cells)
    for replicates in range(REPLICATE_FLOOR, REPLICATE_CAP + 1, REPLICATE_STEP):
        if _pass_at(replicates, 1.0, NOMINAL, spread) >= per_cell:
            return replicates
    return None


def fallback_applies(cells: pd.DataFrame) -> bool:
    """Whether some cell's predictive SD of the SE ratio is at least :data:`FALLBACK_SD`."""
    return bool(any(predictive_sd(row) >= FALLBACK_SD for _, row in cells.iterrows()))


def fallback_replicates(cells: pd.DataFrame) -> tuple[int | None, list[int]]:
    """The fallback's size at the pooled spread, and the rows whose pilot it extends.

    The size reads the largest pilot ``ratio_spread`` among cells (conservative); a cell whose
    plug-in pass at that size is below :data:`EXTEND_BELOW` has its pilot extended.
    """
    spread = float(cells["ratio_spread"].max())
    replicates = at_target_replicates(len(cells), spread)
    size = replicates if replicates is not None else REPLICATE_CAP
    extend = [
        int(index)
        for index, row in cells.iterrows()
        if _pass_at(size, float(row["se_ratio"]), float(row["coverage"]), float(row["ratio_spread"]))
        < EXTEND_BELOW and int(row["kept"]) < PILOT_EXTENSION
    ]  # fmt: skip
    return replicates, extend


def sizing(cells: pd.DataFrame) -> dict[str, Any]:
    """The mechanical sizing of the primary from the pilot's cell readings."""
    if cells.empty:
        return {"rule": "none", "replicates": None, "extend": [], "family_pass": math.nan}
    if not fallback_applies(cells):
        pooled = arm_pooled_replicates(cells)
        if pooled is not None:
            return {"rule": "arm_pooled", "replicates": pooled, "extend": [],
                    "family_pass": predictive_family_pass(cells, pooled)}  # fmt: skip
    replicates, extend = fallback_replicates(cells)
    return {"rule": "fallback", "replicates": replicates, "extend": extend,
            "family_pass": math.nan}  # fmt: skip


def false_pass(replicates: int, coverage: float = FALSE_PASS_COVERAGE) -> float:
    """The designed chance that a cell of true coverage ``coverage`` passes the coverage half."""
    return calibration.coverage_half_pass(MARGINS, replicates, coverage)


def boundary_power(replicates: int, coverage: float) -> float:
    """P(the exact 99% coverage interval's upper end < 0.95) at true ``coverage``."""
    hits = np.arange(replicates + 1)
    upper = np.array(
        [clopper_pearson(int(h), replicates, confidence_level=LEVEL).high for h in hits]
    )
    below = hits[upper < NOMINAL]
    return float(binom.cdf(below.max(), replicates, coverage)) if len(below) else 0.0


# ---------------------------------------------------------------- budget
def draws_per_kept(mass: float) -> float:
    """Draws per kept fit at a tuned in-band mass."""
    return 1.0 / max(mass, TUNE_MIN_MASS)


def cpu_hours(kept: Mapping[str, int], masses: Iterable[tuple[str, int, str, float]]) -> float:
    """CPU hours of a stage: ``kept`` fits per band name, over each generating unit's mass.

    ``masses`` lists ``(law, n, band, mass)``; every draw of a unit fits all five arms and reads
    ``k_eff`` once.
    """
    seconds = 0.0
    for _law, n, band, mass in masses:
        if band not in kept:
            continue
        per_draw = SMOKE_KEFF_SECONDS + sum(SMOKE_SECONDS[(arm.name, n)] for arm in ARMS)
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
