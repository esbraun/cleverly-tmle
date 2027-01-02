r"""The declaration of the few-fold study: is a structural fit on few folds calibrated?

``StructuralNestedMean`` refuses a cross-fitted fit that realizes two to four folds unless it
combines at least :data:`~cleverly.longitudinal.structural._MIN_REPEATS` splits
(:func:`~cleverly.longitudinal.structural._refuse_few_fold_split`).  The floor of one split,
:data:`~cleverly.longitudinal.structural._MIN_SINGLE_SPLIT_FOLDS` (5), rests on Chernozhukov et
al. (2018, Remark 3.1) and on the cell-floor study's 10-fold arms; the repeated route (2 folds,
``repeats >= 11``, the median rule of their equation 3.14) carries the experimental label.  This
study measures both: the single split at 5 folds, and 2-fold fits that combine 11 splits.

Design (plan X165-F10b rev 3, section 5):

* **Laws, records, bands, tuning.**  The six laws of the cell-floor study
  (:data:`tests.studies.snmm_cell_floor.LAWS`), n = 500 and 2,000, and its family bands at its
  registered floor K = 5: ``[5, 10)``, ``[6, 12)``, ``[8, 16)`` and ``[10, 20)``.  The tuning
  values are the cell-floor study's committed ``tune/tuning.csv`` (:data:`TUNING`, pinned by
  :data:`TUNING_SHA256`): tuning reads ``k_eff`` only, no learner, so the same laws are drawn
  at the same ``c``, on this study's own seed streams.  The kept-fit admission, the crediting,
  the draw cap (with its :data:`~tests.studies.snmm_cell_floor.FOLD_LOSS`), the cell reading and
  the three-outcome cell rule are the cell-floor study's, imported unchanged.  The registered
  floor sits at the lowest candidate, so no boundary band is read: the boundary below K = 5 is
  the cell-floor study's.
* **Arms** (:data:`ARMS`, one draw's data shared by every arm, so arms are paired):

  ================  ===========  =========================================================
  arm               role         what it measures
  ================  ===========  =========================================================
  glm_k5            gated        one split at the shipped single-split floor
  spline_k5         gated
  glm_k2_r11        gated        2 folds, 11 splits, median rule (eq. 3.14), as shipped
  spline_k2_r11     gated
  glm_k10           reference    the same-learner reference of G1 and G2; replicates the
  spline_k10        reference    cell-floor study's family on a fresh stream
  glm_k3            threshold    reported: locates the threshold (D2); in the primary only
  spline_k3         threshold    if the pilot predicts G2 can pass (:func:`threshold_in_primary`)
  glm_k2            witness      the refused composition, on its own kept set: must fail G2
  spline_k2         witness      (else inconclusive)
  glm_k2_strat      stratified   reported, pilot only: option A' (outer folds stratified on
  spline_k2_strat   stratified   the blip cell and the treatment level)
  ================  ===========  =========================================================

  Every fit runs inside :func:`_few_fold_hook`, which switches the cell floor off
  (``_ENFORCE_CELL_FLOOR``) and, for a single split below 5 folds, lowers the library's
  few-fold refusal to its fold count; the repeated arms pass the few-fold rule as shipped.
  The hook restores both on exit.  Every fit records its realized fold count, which must equal
  its request (no row or cluster cap at these n), and a refusal of the few-fold rule stops the
  run (the hook failed).
* **Readings of a repeated fit** (:data:`VARIANTS`, no extra fits).  Each repeated fit stores,
  beside its shipped interval, the per-split summaries it needs: the median of the split
  variances ``median_s2``, the mean and the mean-rule variance (Chernozhukov et al. 2018,
  equation 3.13), the between-split variance, the split count, the redraws of each kind, and
  the first split's own shipped interval.  The variants are virtual arms read on the repeated arm's kept
  fits (:func:`variant_rows`), with the shipped interval rescaled to the variant's variance
  (so its skew-t shape and df stay those of the shipped fit):

  - ``nospread`` (descriptive): the median point with variance ``median_s2``, no spread term.
    It says whether aggregation alone does the repair; the claim is worded from it
    (:func:`repair_credit`).
  - ``mean`` (descriptive): the mean rule (eq. 3.13).
  - ``symmetric_t`` (descriptive): the symmetric ``t`` interval at the shipped df and SE, the
    baseline of ``between_df``.
  - ``between_df`` (descriptive): the same at a Satterthwaite df that adds the between-split
    part (:func:`between_df`), the diagnostic of D5; against ``symmetric_t`` it isolates the
    df.
  - ``draw0`` (mutation witness): the first split alone, an unfixed single 2-fold split on the
    same draws (bit-identical to a shipped one-split fit at that seed).  It must fail G2; if
    not, the study is inconclusive.  It is the informative mutation, the witness that pairs
    with the repeated verdict: a library that combined nothing would ship it.
  - ``indep`` (mutation witness, a plumbing control): the median point with the
    independent-splits variance ``median_s2 / S``, an SE about 0.3 times the shipped one.  It
    must read an SE ratio below :data:`INDEP_SE_RATIO` in every cell and fail G1; if not, the
    study is inconclusive.  It checks the variant, cell, G1 and inconclusive path, and shows
    nothing about G1's sensitivity.

  The controls share the gated arms' draws, against the guide's default of their own cells
  and seeds: G2 is a paired comparison, so a witness read on other draws would add the
  between-draw noise the pairing removes, and a mutation read on the very fits of its arm
  isolates the one component it mutates.  The unfixed ``glm_k2`` and ``spline_k2`` witnesses
  keep their own kept set (the shipped composition as a user would run it).

* **Capped redraw.**  A repeated fit replaces a split whose training rows cannot identify a
  blip (``fold_redraws``), or whose nuisance learner raises a ``DataError`` on a fold's
  training rows (``learner_redraws``, for example at separation), from one pool of ``3 S``
  draws in all (``_REDRAW_FACTOR``).  Both re-randomize the partition given the data, so the
  data draw stays in the kept set; a data check (the cell rule, the declaration checks) and
  the positivity check on a split's fitted equations are never redrawn.  A fit that
  runs out is a ``fold_check`` refusal or a ``data_error`` failure.  The fits that replaced no
  split are easier draws, so each repeated cell reports, per kind, its coverage on the
  redrawn and the clean fits beside the 10-fold arm's coverage on the same draws, and their
  difference-in-differences (:func:`redraw_reading`).
* **Fold-check accounting** (:func:`fold_accounting`).  A single split whose training rows
  cannot identify a blip is refused (``fold_check``) and is not a failure
  (:data:`~tests.studies.snmm_cell_floor.FAILURE_STATUSES`).  Each cell reports its refused
  share against the draw cap's discount :data:`~tests.studies.snmm_cell_floor.FOLD_LOSS`, and
  its coverage with the refusals counted as misses and as hits
  (:func:`~tests.studies.snmm_cell_floor.refusal_bounds`).  Coverage is otherwise conditional
  on the check passing, and a G2 pair needs both arms to keep the draw.

Gates (code-readable; :func:`decide` applies them):

* **G1, the floor at the arm's folds** (:func:`g1_outcome`).  Each sized arm's cells are read by
  the cell-floor rule (:func:`~tests.studies.snmm_cell_floor.cell_status`: exact 99% coverage
  interval inside [0.92, 0.98], no SE gate, failure bound), with the conservative reading below
  for the repeated arms, and its floor ``K_arm`` is
  :func:`~tests.studies.snmm_cell_floor.chosen_floor` over its own bands.  ``K_ref`` is the
  same-learner 10-fold arm's floor.  The outcome is ``pass`` when ``K_arm <= K_ref``,
  ``fold_dependent`` when ``K_arm`` is one grid step above ``K_ref``, ``fail`` otherwise
  (``K_arm`` above that, or no candidate passes), and ``unresolved`` when a band of either arm
  is unresolved after its top-up.  Outcomes: for the 5-fold arms, ``fold_dependent`` ships a
  floor that depends on the fold count (D6) and ``fail`` raises the single-split floor to 10
  (the 10-fold arms are the evidence); for the repeated arms, ``fold_dependent`` or ``fail``
  keeps the repeated route unsupported and returns it to review.  Either reference arm reading
  a floor other than the registered 5 makes the study inconclusive.
* **G2, the offset at n = 500** (:func:`g2_reading`).  Per arm, pooled over laws and bands at
  n = 500, the paired difference of shipped coverage against the same-learner 10-fold arm on
  the draws both keep; the arm passes when the lower end of its 99% interval is at least
  :data:`G2_MARGIN` (-0.005, D4).  The gate certifies an offset above -0.005 at 99.5%
  one-sided, so at the primary's pair counts a pass needs a true offset of about -0.003 or
  better.  G2 reads the primary's kept fits only, never a top-up's: the pairs are then one
  stream's, with no cell weighted by its top-up.  At n = 2,000 the unfixed gap is about
  -0.003, so G2 has no witness there and does not read it.
* **Witnesses** (:func:`inconclusive_reasons`).  The unfixed ``glm_k2`` and ``spline_k2`` arms
  and each repeated arm's ``draw0`` variant must fail G2; each ``indep`` variant must fail G1
  with its SE ratio below :data:`INDEP_SE_RATIO` in every cell.  A witness that passes makes the
  study inconclusive, and it stops for review.
* **Conservative reading of the repeated arms** (:func:`gated_status`, declared before any run).
  The median rule is conservative by about ``+0.3 V_split``.  A repeated cell whose exact 99%
  coverage interval has its lower end at or above 0.92 and its upper end above 0.98 reads
  ``conservative`` (accepted by G1, published as conservative, never as calibrated) iff its
  paired median interval width is at most :data:`CONSERVATIVE_WIDTH` (1.10) times the
  same-learner 10-fold arm's on the same draws; otherwise the cell-floor rule reads it.  A
  single split has no conservative reading: a 5-fold cell above 0.98 is red.  Every failing
  cell records why (:func:`fail_reason`), and only an under-covering one is confirmed.
* **Scope** (:data:`CLAIM_SCOPE`).  The claims hold at n = 500 and 2,000 on these laws only.

Stages and sizing:

* **Pilot.**  :data:`~tests.studies.snmm_cell_floor.PILOT_KEPT` (400) kept fits of every cell
  of every arm, on :data:`PILOT_SEED`.
* **Sizing** (:func:`sizing`).  The family is every cell G1 reads jointly: the gated and the
  reference arms (:data:`SIZED_ARMS`), 288 cells.  The cell-floor study's arm-pooled
  predictive rule sizes it: the smallest multiple of 400 from the at-target size up with a
  predictive family final pass of at least 0.95, primaries at least 1,000; the fallback, the
  extension of binding groups (on the pilot's extension stream) and the return to review apply
  as there.  ``sizing.json`` records R before the primary, with the pilot's predictions at R
  (:func:`pre_primary`): each arm's predictive G2 pass, each sized arm's failure-bound pass
  (multiplied into the family pass), and whether the threshold arms enter the primary.  The
  plan returns to review before the primary when a single-split gated arm's predictive G2
  pass is below :data:`G2_REVIEW`, a witness's predictive chance of failing G2 is below
  :data:`WITNESS_FAIL`, the joint coverage-and-failure family pass is below
  :data:`JOINT_PASS`, or one cell's own failure-bound pass is below
  :data:`CELL_FAILURE_REVIEW`.
* **Primary** at R kept fits per cell on :data:`PRIMARY_SEED`, every arm but the stratified
  ones (:func:`primary_arms`; the witnesses at n = 500 only, the one record G2 reads).  The
  threshold arms enter only if both predict a G2 pass of at least :data:`THRESHOLD_G2`; they
  are read at R and gate nothing, and answer D2 (the floor could be 3 if both pass G1 and G2)
  as a reading.
* **Top-up.**  An unresolved sized cell that can move its arm's floor
  (:func:`decisive_unresolved`) draws once more on :data:`TOPUP_SEED` to
  :data:`~tests.studies.snmm_cell_floor.TOPUP_KEPT` kept fits and is read again pooled.
* **Confirmation.**  For each sized arm that G1 does not pass, the lowest-coverage failing cell
  below nominal is drawn again on :data:`CONFIRM_SEED` at :data:`CONFIRM_KEPT` kept fits and
  must read below nominal at the Bonferroni level over the sized arms
  (:data:`CONFIRM_LEVEL`) before the under-coverage is narrated; a fail that does not confirm
  returns the study to review.  The outcome of G1 itself is the primary's.

Seed streams (:data:`STREAMS`): pilot 2026121001 (its extension on the same root under its own
label), primary 2026121002, top-up 2026121003, confirmation 2026121004, design test 2026121005,
bootstrap 2026121006.  The driver is :mod:`tests.studies.snmm_few_folds_run`; the design test
is ``tests/unit/test_snmm_few_folds_design.py``.
"""

from __future__ import annotations

import contextlib
import hashlib
import math
import warnings
import zlib
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd
from scipy.stats import binom, norm, t

from cleverly.exceptions import DataError, MethodConfigurationError
from cleverly.learners.crossfit import make_folds
from cleverly.longitudinal import StructuralNestedMean, structural
from cleverly.utils.quantiles import beta_quantile
from tests.studies import snmm_cell_floor as floor
from tests.studies.evidence.inference import clopper_pearson

# ---------------------------------------------------------------- constants
#: The laws, records and family bands: the cell-floor study's, at its registered floor.
LAWS: Final = floor.LAWS
RECORDS: Final[tuple[int, ...]] = floor.RECORDS
#: The registered cell floor the bands are centred on (the cell-floor study's chosen K).
REGISTERED_FLOOR: Final[int] = 5
BANDS: Final[tuple[floor.Band, ...]] = floor.family_bands(REGISTERED_FLOOR)
#: The candidate grid G1 steps on.
CANDIDATES: Final[tuple[int, ...]] = floor.CANDIDATES

#: The tuning file (the cell-floor study's committed tuning) and its pinned hash.
TUNING: Final[Path] = (
    Path(__file__).resolve().parents[1] / "canonical" / "snmm_cell_floor" / "tune" / "tuning.csv"
)
TUNING_SHA256: Final[str] = "e22552d0986d2556eaadd391369c4582b69a6341d8bb56afe46e885743d624dc"

#: Splits of a repeated arm: the library's least count for 2 to 4 folds.
REPEATS: Final[int] = 11
#: The G2 margin on the lower end of the paired difference's 99% interval (D4), and the record
#: G2 reads.  The gate certifies a true offset above -0.005 at 99.5% one-sided, so at the
#: primary's pair counts a pass needs a true offset of about -0.003 or better
#: (:func:`g2_pass_probability`).
G2_MARGIN: Final[float] = -0.005
G2_RECORD: Final[int] = 500
#: The pilot's predictive G2 pass (:func:`g2_predictive_pass`) below which a single-split gated
#: arm returns the plan to review before the primary, and at or above which both threshold arms
#: must sit for the primary to fit them (:func:`threshold_in_primary`).
G2_REVIEW: Final[float] = 0.8
THRESHOLD_G2: Final[float] = 0.5
#: The joint predictive family pass (coverage times the failure bound, :func:`pre_primary`)
#: below which the plan returns to review before the primary; a sized cell whose own plug-in
#: failure-bound pass (:func:`failure_weakest`) is below :data:`CELL_FAILURE_REVIEW` returns it
#: too, as does a witness whose predictive chance of failing G2 is below
#: :data:`WITNESS_FAIL`.
JOINT_PASS: Final[float] = 0.95
CELL_FAILURE_REVIEW: Final[float] = 0.5
WITNESS_FAIL: Final[float] = 0.9
#: What the gated claims cover, as ``decision.json`` records it.
CLAIM_SCOPE: Final[str] = (
    "measured at n = 500 and 2,000 only, on the cell-floor study's six laws (discrete nodes, "
    "i.i.d. rows, unweighted, gaussian outcome) with GLM and spline nuisances: a G42.repeated "
    "row licenses only the keys these laws reach; dose, clustered and weighted repeated fits "
    "stay unsupported until measured, and the defect is larger below n = 500"
)
#: The conservative reading's width bound: a repeated cell above 0.98 is accepted as
#: conservative only if its paired median width is at most this times the 10-fold arm's.
CONSERVATIVE_WIDTH: Final[float] = 1.10
#: The ``indep`` witness must read an SE ratio below this in every cell.
INDEP_SE_RATIO: Final[float] = 0.5
#: Kept fits per confirmation, and the Bonferroni level over the sized arms.
CONFIRM_KEPT: Final[int] = 3_000
LEVEL: Final[float] = floor.LEVEL

#: Cell outcomes: the cell-floor rule's three, and the repeated arms' conservative reading.
PASS: Final[str] = floor.PASS
FAIL: Final[str] = floor.FAIL
UNRESOLVED: Final[str] = floor.UNRESOLVED
CONSERVATIVE: Final[str] = "conservative"
#: G1's outcomes beside pass, fail and unresolved.
FOLD_DEPENDENT: Final[str] = "fold_dependent"
NO_REFERENCE: Final[str] = "no_reference"

# ---------------------------------------------------------------- seeds
PILOT_SEED: Final[int] = 2026121001
PRIMARY_SEED: Final[int] = 2026121002
TOPUP_SEED: Final[int] = 2026121003
CONFIRM_SEED: Final[int] = 2026121004
DESIGN_SEED: Final[int] = 2026121005
BOOTSTRAP_SEED: Final[int] = 2026121006
#: Each stream's root and label tag.  The pilot's extension shares the pilot root under its
#: own tag, so its draws are disjoint from the pilot's.
STREAMS: Final[dict[str, tuple[int, str]]] = {
    "pilot": (PILOT_SEED, ""),
    "pilot_extension": (PILOT_SEED, "extension/"),
    "primary": (PRIMARY_SEED, ""),
    "topup": (TOPUP_SEED, ""),
    "confirm": (CONFIRM_SEED, ""),
    "design": (DESIGN_SEED, ""),
    "bootstrap": (BOOTSTRAP_SEED, ""),
}

#: CPU seconds per fit (``time.process_time``) measured by the smoke run of 2026-12-16: the
#: pilot stage with ``--smoke --kept 3 --laws r04 balanced``, two shards, four workers on four
#: cores, 3,840 fits (one 20-draw chunk of every unit, every arm).  :func:`cpu_hours` reads
#: them.
SMOKE_SECONDS: Final[dict[tuple[str, int], float]] = {
    ("glm_k5", 500): 0.084,
    ("spline_k5", 500): 0.239,
    ("glm_k10", 500): 0.107,
    ("spline_k10", 500): 0.421,
    ("glm_k3", 500): 0.071,
    ("spline_k3", 500): 0.167,
    ("glm_k2_strat", 500): 0.065,
    ("spline_k2_strat", 500): 0.133,
    ("glm_k2", 500): 0.065,
    ("spline_k2", 500): 0.130,
    ("glm_k2_r11", 500): 0.378,
    ("spline_k2_r11", 500): 1.105,
    ("glm_k5", 2_000): 0.171,
    ("spline_k5", 2_000): 0.331,
    ("glm_k10", 2_000): 0.217,
    ("spline_k10", 2_000): 0.548,
    ("glm_k3", 2_000): 0.149,
    ("spline_k3", 2_000): 0.248,
    ("glm_k2_strat", 2_000): 0.140,
    ("spline_k2_strat", 2_000): 0.208,
    ("glm_k2", 2_000): 0.136,
    ("spline_k2", 2_000): 0.202,
    ("glm_k2_r11", 2_000): 1.142,
    ("spline_k2_r11", 2_000): 1.888,
}


# ---------------------------------------------------------------- arms
@dataclass(frozen=True)
class Arm:
    """One fitting arm: a learner pair, the outer folds, the splits and the fold scheme."""

    name: str
    learner: str
    n_folds: int
    repeats: int = 1
    stratified: bool = False
    role: str = ""

    @property
    def reference(self) -> str:
        """The same-learner 10-fold arm G1 and G2 compare with."""
        return f"{self.learner}_k10"


ARMS: Final[tuple[Arm, ...]] = (
    Arm("glm_k5", "glm", 5, role="gated"),
    Arm("spline_k5", "spline", 5, role="gated"),
    Arm("glm_k2_r11", "glm", 2, REPEATS, role="gated"),
    Arm("spline_k2_r11", "spline", 2, REPEATS, role="gated"),
    Arm("glm_k10", "glm", 10, role="reference"),
    Arm("spline_k10", "spline", 10, role="reference"),
    Arm("glm_k3", "glm", 3, role="threshold"),
    Arm("spline_k3", "spline", 3, role="threshold"),
    Arm("glm_k2", "glm", 2, role="witness"),
    Arm("spline_k2", "spline", 2, role="witness"),
    Arm("glm_k2_strat", "glm", 2, stratified=True, role="stratified"),
    Arm("spline_k2_strat", "spline", 2, stratified=True, role="stratified"),
)
ARM: Final[dict[str, Arm]] = {arm.name: arm for arm in ARMS}


def role(name: str) -> tuple[str, ...]:
    """The arms of one role, in declaration order."""
    return tuple(arm.name for arm in ARMS if arm.role == name)


GATED: Final[tuple[str, ...]] = role("gated")
REFERENCE: Final[tuple[str, ...]] = role("reference")
THRESHOLD: Final[tuple[str, ...]] = role("threshold")
WITNESS: Final[tuple[str, ...]] = role("witness")
STRATIFIED: Final[tuple[str, ...]] = role("stratified")
REPEATED: Final[tuple[str, ...]] = tuple(arm.name for arm in ARMS if arm.repeats > 1)
SINGLE_SPLIT_GATED: Final[tuple[str, ...]] = tuple(a for a in GATED if a not in REPEATED)
#: The arms the sizing family holds and the top-up serves: every arm G1 reads jointly.
SIZED_ARMS: Final[tuple[str, ...]] = GATED + REFERENCE

#: The variants read on each repeated arm's kept fits: descriptives and mutation witnesses.
DESCRIPTIVES: Final[tuple[str, ...]] = ("nospread", "mean", "symmetric_t", "between_df")
MUTATIONS: Final[tuple[str, ...]] = ("draw0", "indep")
VARIANTS: Final[tuple[str, ...]] = DESCRIPTIVES + MUTATIONS

#: The Bonferroni level of a confirmation: one per sized arm at most.
CONFIRM_LEVEL: Final[float] = 1.0 - (1.0 - LEVEL) / len(SIZED_ARMS)


def variant_name(arm: str, variant: str) -> str:
    """The virtual arm of a repeated arm's variant, as ``cells.csv`` names it."""
    return f"{arm}:{variant}"


def base_arm(name: str) -> Arm:
    """The fitted arm behind a (possibly virtual) arm name."""
    return ARM[name.split(":", 1)[0]]


def pilot_arms(n: int) -> tuple[str, ...]:
    """The arms the pilot fits at record ``n``: every arm."""
    return tuple(arm.name for arm in ARMS)


def primary_arms(n: int, threshold: bool = True) -> tuple[str, ...]:
    """The arms the primary fits at record ``n``: all but the stratified ones, the witnesses
    only at :data:`G2_RECORD` (the one record G2 reads), and the threshold arms only when
    ``threshold`` (the pilot's condition, :func:`threshold_in_primary`)."""
    return tuple(
        arm.name
        for arm in ARMS
        if arm.role != "stratified"
        and (arm.role != "witness" or n == G2_RECORD)
        and (arm.role != "threshold" or threshold)
    )


def expected_cells(arm: str, laws: Sequence[str], records: Sequence[int], stage: str) -> int:
    """The cells per band a (possibly virtual) arm reads in a stage, from its role.

    Every arm reads every law at every record, but in the primary a witness reads only
    :data:`G2_RECORD`.  A band with fewer cells than this fails (a lost record is never read as
    a smaller expectation).
    """
    at = [n for n in records if base_arm(arm).name in primary_arms(n)] if stage == "primary" else (
        list(records)
    )  # fmt: skip
    return len(laws) * len(at)


def family_cells() -> list[tuple[str, int, str, str]]:
    """Every ``(law, n, arm, band)`` cell the sizing family holds: the sized arms' cells."""
    return [
        (law, n, arm, band.name)
        for band in BANDS
        for n in RECORDS
        for law in LAWS
        for arm in SIZED_ARMS
    ]


def sized(cells: pd.DataFrame) -> pd.DataFrame:
    """The rows of ``cells`` whose arm the sizing family holds (:data:`SIZED_ARMS`)."""
    return cells.loc[cells["arm"].isin(SIZED_ARMS)] if len(cells) else cells


# ---------------------------------------------------------------- seeds and draws
def stream_seed(stream: str, law: str, n: int, band: str, draw: int) -> np.random.SeedSequence:
    """The seed of one draw of one generating unit ``(law, n, band)`` on a named stream."""
    root, tag = STREAMS[stream]
    label = f"{tag}{law}/n{n}/{band}"
    return np.random.SeedSequence([root, zlib.crc32(label.encode()), draw])


def draw_data(
    stream: str, law: str, n: int, band: str, draw: int, c: float
) -> tuple[pd.DataFrame, int]:
    """One draw's data and the fold seed every arm of it shares."""
    data_seed, fold_seed = stream_seed(stream, law, n, band, draw).spawn(2)
    data = LAWS[law].draw(n, c, np.random.default_rng(data_seed))
    return floor.discrete(data), int(fold_seed.generate_state(1)[0])


def tuning_hash(path: Path = TUNING) -> str:
    """The SHA-256 of a tuning file, as :data:`TUNING_SHA256` pins it."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------- fits
@contextlib.contextmanager
def _few_fold_hook(arm: Arm) -> Iterator[None]:
    """Switch the cell floor off, and lower the library's single-split fold floor to the arm's
    folds, while one fit runs.

    Only a single split below the fold floor needs the second (the 3-fold, 2-fold and
    stratified arms); a repeated arm passes the library's rule as shipped.  Either refusal only
    stops a fit before any computation, so a fit it lets through runs the arithmetic of a
    shipped fit.  Both are restored on exit, so a test that fits an arm leaves the library's
    floors on for the next test in its worker.
    """
    floor_folds, cell_floor = structural._MIN_SINGLE_SPLIT_FOLDS, structural._ENFORCE_CELL_FLOOR
    structural._ENFORCE_CELL_FLOOR = False
    if arm.repeats == 1 and 1 < arm.n_folds < floor_folds:
        structural._MIN_SINGLE_SPLIT_FOLDS = arm.n_folds
    try:
        yield
    finally:
        structural._MIN_SINGLE_SPLIT_FOLDS = floor_folds
        structural._ENFORCE_CELL_FLOOR = cell_floor


def strata(data: pd.DataFrame, n_folds: int = 2) -> np.ndarray:
    """The stratification label of option A': the blip cell crossed with the treatment level.

    The cell is read from the discrete history columns the laws' blips use (``A1``, and ``V``
    where present), crossed with the node-2 level ``A2``.  A stratified split needs at least
    ``n_folds`` rows per label, so the labels with fewer are pooled into one, and that pool,
    if still too small, joins the largest label.
    """
    a1 = data["A1"].to_numpy(dtype=int)
    v = data["V"].to_numpy(dtype=int) if "V" in data else np.zeros(len(data), dtype=int)
    labels = a1 + 2 * v + 4 * data["A2"].to_numpy(dtype=int)
    values, counts = np.unique(labels, return_counts=True)
    rare = np.isin(labels, values[counts < n_folds])
    if rare.any():
        labels = np.where(rare, -1, labels)
        if rare.sum() < n_folds:
            values, counts = np.unique(labels[~rare], return_counts=True)
            labels = np.where(rare, values[np.argmax(counts)], labels)
    return labels.astype(float)


def refusal_kind(error: BaseException) -> str:
    """The cell-floor study's kinds, plus ``few_fold`` for the library's few-fold refusal."""
    if isinstance(error, MethodConfigurationError) and "folds" in str(error):
        return "few_fold"
    return floor.refusal_kind(error)


#: The per-rep reading of a fit: the cell-floor reading, the realized folds, and the
#: repeated fit's summaries (``nan`` on a single split).
READING: Final[tuple[str, ...]] = (
    *floor.READING, "realized_folds", "splits", "fold_redraws", "learner_redraws",
    "redrawn_splits", "median_s2",
    "mean_estimate", "mean_variance", "between_variance", "draw0_estimate", "draw0_std_error",
    "draw0_ci_lower", "draw0_ci_upper",
)  # fmt: skip


def _repeat_summary(result: Any, target: str) -> dict[str, float]:
    """The per-split summaries of a fit (the descriptives and witnesses read only these)."""
    parts = [repeat.estimates[target] for repeat in result._repeats]
    points = np.array([part.psi for part in parts], dtype=float)
    s2 = np.array([part.std_error**2 for part in parts], dtype=float)
    fold = np.array([repeat.fold_redraws for repeat in result.repeats], dtype=float)
    learner = np.array([repeat.learner_redraws for repeat in result.repeats], dtype=float)
    mean = float(points.mean())
    first = parts[0]
    low, high = first.ci
    return {
        "realized_folds": float(result.repeats[0].folds.n_folds),
        "splits": float(len(parts)),
        "fold_redraws": float(fold.sum()),
        "learner_redraws": float(learner.sum()),
        "redrawn_splits": float(((fold + learner) > 0).sum()),
        "median_s2": float(np.median(s2)),
        "mean_estimate": mean,
        # Chernozhukov et al. (2018, equation 3.13): the mean of s_r^2 + (t_r - mean)^2.
        "mean_variance": float(np.mean(s2 + (points - mean) ** 2)),
        "between_variance": float(points.var(ddof=1)) if len(parts) > 1 else 0.0,
        "draw0_estimate": float(first.psi),
        "draw0_std_error": float(first.std_error),
        "draw0_ci_lower": float(low),
        "draw0_ci_upper": float(high),
    }


def fit_arm(
    law: str, arm: Arm, data: pd.DataFrame, fold_seed: int, *, spec: floor.Law | None = None
) -> dict[str, Any]:
    """Fit one arm on one draw with the cell floor off; returns the reading or the refusal.

    The reading is the cell-floor study's (estimate, SE and the shipped interval of the target)
    plus :data:`READING`'s per-split summaries.  ``spec`` replaces the law's fit arguments.
    """
    spec = LAWS[law] if spec is None else spec
    model = StructuralNestedMean(
        dict(spec.regimens) if spec.regimens is not None else None,
        reference=spec.reference,
        blip_features=dict(spec.blip_features),
        n_folds=arm.n_folds,
        repeats=arm.repeats,
        random_state=fold_seed,
        **floor.learners(arm.learner),
    )
    try:
        if arm.stratified:
            labels = strata(data, arm.n_folds)
            folds = make_folds(len(data), arm.n_folds, stratify=labels, random_state=fold_seed)
            model._frozen_folds = (folds,)
        with warnings.catch_warnings(), _few_fold_hook(arm):
            warnings.simplefilter("ignore")
            result = model.fit(data, family="gaussian", **spec.columns(), **spec.fit_kwargs)
        row = result.to_frame().set_index("estimand").loc[spec.target]
        values: dict[str, float] = {
            "estimate": float(row["psi"]),
            "std_error": float(row["std_err"]),
            "ci_lower": float(row["ci_lower"]),
            "ci_upper": float(row["ci_upper"]),
            "effective_df": math.nan if row["effective_df"] is None else float(row["effective_df"]),
            **_repeat_summary(result, spec.target),
        }
        scale = str(row["interval_scale"])
    except (DataError, MethodConfigurationError, ValueError, ArithmeticError) as error:
        return {"status": refusal_kind(error), "error": type(error).__name__,
                "message": str(error)[:160]}  # fmt: skip
    except Exception as error:  # a crash is a counted failure, not a stop
        return {"status": "crash", "error": type(error).__name__, "message": str(error)[:160]}
    finite = all(np.isfinite(values[k]) for k in ("estimate", "std_error", "ci_lower", "ci_upper"))
    if not (finite and values["std_error"] > 0):
        return {"status": "no_estimate", "error": "", "message": ""}
    return {"status": "ok", **values, "interval_scale": scale, "error": "", "message": ""}


# ---------------------------------------------------------------- variants
def between_df(rows: pd.DataFrame) -> np.ndarray:
    """The Satterthwaite df of ``median_s2 + between_variance`` (descriptive, D5).

    The within part carries the shipped (central-curve) df, the between part ``S - 1``.
    """
    within = rows["median_s2"].to_numpy(dtype=float)
    between = rows["between_variance"].to_numpy(dtype=float)
    df = rows["effective_df"].to_numpy(dtype=float)
    splits = rows["splits"].to_numpy(dtype=float)
    total = within + between
    denominator = within**2 / df + between**2 / np.maximum(splits - 1.0, 1.0)
    return np.where(denominator > 0, total**2 / np.where(denominator > 0, denominator, 1.0), df)


def variant_rows(kept: pd.DataFrame, variant: str) -> pd.DataFrame:
    """A repeated arm's kept fits read under one variant, as the virtual arm ``arm:variant``.

    ``nospread``, ``indep`` and ``mean`` rescale the shipped interval about its estimate to the
    variant's standard error (``mean`` also moves it to the mean point), so the skew-t shape and
    df stay the shipped fit's; ``symmetric_t`` is the symmetric ``t`` interval at the shipped df
    and SE, and ``between_df`` the same at :func:`between_df`, so the two differ by the df alone
    (a missing df reads as the normal); ``draw0`` is the first split's own shipped interval.
    """
    rows = kept.loc[kept["arm"].isin(REPEATED)].copy()
    if not len(rows):
        return rows
    psi = rows["estimate"].to_numpy(dtype=float)
    se = rows["std_error"].to_numpy(dtype=float)
    low, high = rows["ci_lower"].to_numpy(dtype=float), rows["ci_upper"].to_numpy(dtype=float)
    within = rows["median_s2"].to_numpy(dtype=float)
    if variant in ("nospread", "indep", "mean"):
        variance = {
            "nospread": within,
            "indep": within / rows["splits"].to_numpy(dtype=float),
            "mean": rows["mean_variance"].to_numpy(dtype=float),
        }[variant]
        ratio = np.sqrt(variance) / se
        centre = rows["mean_estimate"].to_numpy(dtype=float) if variant == "mean" else psi
        rows["ci_lower"], rows["ci_upper"] = (
            centre + (low - psi) * ratio,
            centre + (high - psi) * ratio,
        )
        rows["estimate"], rows["std_error"] = centre, np.sqrt(variance)
    elif variant in ("symmetric_t", "between_df"):
        df = between_df(rows) if variant == "between_df" else rows["effective_df"].to_numpy(float)
        level = 0.5 + floor.NOMINAL / 2.0
        quantile = np.where(np.isfinite(df), t.ppf(level, np.where(np.isfinite(df), df, 1.0)),
                            norm.ppf(level))  # fmt: skip
        half = quantile * se
        rows["ci_lower"], rows["ci_upper"], rows["effective_df"] = psi - half, psi + half, df
    elif variant == "draw0":
        rows["estimate"] = rows["draw0_estimate"]
        rows["std_error"] = rows["draw0_std_error"]
        rows["ci_lower"], rows["ci_upper"] = rows["draw0_ci_lower"], rows["draw0_ci_upper"]
    else:
        raise ValueError(f"unknown variant {variant!r}")
    rows["arm"] = [variant_name(arm, variant) for arm in rows["arm"]]
    rows["covered"] = floor.shipped_covered(rows).astype(int)
    rows["wald_covered"] = floor.wald_covered(rows).astype(int)
    return rows


# ---------------------------------------------------------------- cell readings
#: A draw's identity: its stream (a top-up's draw indices restart at 0), unit and index.
_PAIR: Final[list[str]] = ["stream", "law", "n", "band", "gen_band", "draw"]


def paired(kept: pd.DataFrame, arm: str, other: str) -> pd.DataFrame:
    """The draws both arms keep, with ``covered_a``, ``covered_b``, ``width_a``, ``width_b``."""
    left = kept.loc[kept["arm"] == arm, [*_PAIR, "covered", "ci_lower", "ci_upper"]]
    right = kept.loc[kept["arm"] == other, [*_PAIR, "covered", "ci_lower", "ci_upper"]]
    both = left.merge(right, on=_PAIR, suffixes=("_a", "_b"))
    both["width_a"] = both["ci_upper_a"] - both["ci_lower_a"]
    both["width_b"] = both["ci_upper_b"] - both["ci_lower_b"]
    return both


def width_ratio(pairs: pd.DataFrame) -> float:
    """The paired median width ratio: median width of the arm over the reference's, on the same
    draws."""
    if not len(pairs):
        return math.nan
    return float(pairs["width_a"].median() / pairs["width_b"].median())


def gated_status(reading: Mapping[str, Any], target: int, arm: str) -> str:
    """A cell's outcome: the cell-floor rule, plus the conservative reading of a repeated arm.

    A cell of a repeated arm (not a variant) that is not short and within the failure bound,
    whose exact 99% coverage interval has its lower end at or above 0.92 and its upper end above
    0.98, reads :data:`CONSERVATIVE` when its ``width_ratio`` is at most
    :data:`CONSERVATIVE_WIDTH`.  Every other cell reads
    :func:`~tests.studies.snmm_cell_floor.cell_status`.
    """
    status = floor.cell_status(reading, target)
    if arm not in REPEATED or status == PASS:
        return status
    c_low, c_high = floor.MARGINS.calibration_coverage
    within = reading["kept"] >= target and float(reading.get("failure_share", 0.0)) <= (
        floor.FAILURE_BOUND
    )
    high_side = reading["coverage_low"] >= c_low and reading["coverage_high"] > c_high
    ratio = float(reading.get("width_ratio", math.nan))
    if within and high_side and ratio <= CONSERVATIVE_WIDTH:
        return CONSERVATIVE
    return status


#: The redraw kinds a repeated fit records, and their union.
REDRAW_KINDS: Final[dict[str, tuple[str, ...]]] = {
    "fold": ("fold_redraws",),
    "learner": ("learner_redraws",),
    "any": ("fold_redraws", "learner_redraws"),
}


def fail_reason(reading: Mapping[str, Any], target: int, arm: str) -> str:
    """Why a failing cell fails, in the cell-floor rule's order; empty for any other status.

    ``short`` (fewer kept fits than ``target``), ``failure_share`` (above the failure bound),
    ``coverage_low`` (point estimate below 0.92), ``width`` (a repeated cell on the high side
    whose paired width ratio is above :data:`CONSERVATIVE_WIDTH`: the conservative reading it
    misses) or ``coverage_high`` (point estimate above 0.98).  Only ``coverage_low`` is an
    under-coverage, the one reading a confirmation can narrate (:func:`confirm_cells`).
    """
    if reading.get("status") != FAIL:
        return ""
    c_low = floor.MARGINS.calibration_coverage[0]
    if reading["kept"] < target:
        return "short"
    if float(reading.get("failure_share", 0.0)) > floor.FAILURE_BOUND:
        return "failure_share"
    if reading["coverage"] < c_low:
        return "coverage_low"
    ratio = float(reading.get("width_ratio", math.nan))
    if arm in REPEATED and reading["coverage_low"] >= c_low and not ratio <= CONSERVATIVE_WIDTH:
        return "width"
    return "coverage_high"


def redraw_reading(group: pd.DataFrame, reference: pd.DataFrame) -> dict[str, float]:
    """A repeated cell's redraws by kind, against the reference's coverage on the same draws.

    The fits that replaced no split are the draws whose first splits all passed: easier data,
    so their own coverage is selected on the draw.  Per kind (:data:`REDRAW_KINDS`), the cell
    reports its share of redrawn fits, the coverage of the redrawn and of the clean fits, the
    same-learner 10-fold arm's coverage on those same draws, and the paired
    difference-in-differences ``(redrawn - reference) - (clean - reference)``, which separates a
    redraw effect from the difficulty of the draws that need one.
    """
    if "fold_redraws" not in group or group["fold_redraws"].isna().all():
        return {}
    ref = reference.set_index(_PAIR)["covered"] if len(reference) else pd.Series(dtype=float)
    keys = pd.MultiIndex.from_frame(group[_PAIR])
    ref_covered = ref.reindex(keys).to_numpy(dtype=float)
    covered = group["covered"].to_numpy(dtype=float)
    out: dict[str, float] = {}
    for kind, columns in REDRAW_KINDS.items():
        count = group[list(columns)].fillna(0).sum(axis=1).to_numpy(dtype=float)
        redrawn = count > 0
        out[f"{kind}_redraw_share"] = float(redrawn.mean())
        out[f"{kind}_mean_redraws"] = float(count.mean())
        parts = {}
        for name, mask in (("redrawn", redrawn), ("clean", ~redrawn)):
            both = mask & np.isfinite(ref_covered)
            parts[name] = (
                (float(covered[both].mean()), float(ref_covered[both].mean()))
                if both.any() else (math.nan, math.nan)
            )  # fmt: skip
            out[f"{kind}_{name}_kept"] = float(mask.sum())
            out[f"coverage_{kind}_{name}"] = float(covered[mask].mean()) if mask.any() else math.nan
            out[f"reference_{kind}_{name}"] = parts[name][1]
        (a, b), (c, d) = parts["redrawn"], parts["clean"]
        out[f"{kind}_redraw_did"] = (a - b) - (c - d)
    return out


# ---------------------------------------------------------------- band and G1
def band_statuses(cells: pd.DataFrame, arm: str, expected: int) -> dict[str, str]:
    """Each family band's status over one arm's cells (a conservative cell counts as a pass)."""
    out = {}
    mine = cells.loc[cells["arm"] == arm] if len(cells) else cells
    for band in BANDS:
        group = mine.loc[mine["band"] == band.name] if len(mine) else mine
        statuses = list(group["status"]) if len(group) else []
        out[band.name] = floor.band_status(statuses, len(group), expected)
    return out


def arm_floor(cells: pd.DataFrame, arm: str, expected: int) -> tuple[int | None, str | None]:
    """The arm's own floor (:func:`~tests.studies.snmm_cell_floor.chosen_floor`) and its first
    unresolved band, over its cells."""
    return floor.chosen_floor(band_statuses(cells, arm, expected))


def next_step(candidate: int) -> int | None:
    """The next candidate above ``candidate`` on the grid, or ``None`` past the top."""
    above = [k for k in CANDIDATES if k > candidate]
    return above[0] if above else None


def g1_outcome(arm: tuple[int | None, str | None], reference: tuple[int | None, str | None]) -> str:
    """G1 from the arm's and its reference's ``(floor, unresolved band)``.

    ``unresolved`` when either has an unresolved band; ``no_reference`` when the reference
    chooses no floor; ``pass`` when ``K_arm <= K_ref``; ``fold_dependent`` when ``K_arm`` is the
    next grid step above ``K_ref``; ``fail`` otherwise (including no floor for the arm).
    """
    (k_arm, open_arm), (k_ref, open_ref) = arm, reference
    if open_arm is not None or open_ref is not None:
        return UNRESOLVED
    if k_ref is None:
        return NO_REFERENCE
    if k_arm is None:
        return FAIL
    if k_arm <= k_ref:
        return PASS
    return FOLD_DEPENDENT if k_arm == next_step(k_ref) else FAIL


def decisive_unresolved(cells: pd.DataFrame, expected: int) -> pd.DataFrame:
    """The unresolved cells of sized arms whose outcome can move their arm's floor: those of
    bands above every failing band of the same arm."""
    out = []
    for arm in SIZED_ARMS:
        mine = cells.loc[cells["arm"] == arm] if len(cells) else cells
        if not len(mine):
            continue
        statuses = band_statuses(cells, arm, expected)
        top = max((floor.band_named(b).low for b, s in statuses.items() if s == FAIL), default=0.0)
        above = np.array([floor.band_named(b).low > top for b in mine["band"]], dtype=bool)
        out.append(mine.loc[above & (mine["status"] == UNRESOLVED)])
    return pd.concat(out) if out else cells.iloc[:0]


# ---------------------------------------------------------------- G2
def g2_reading(kept: pd.DataFrame, arm: str) -> dict[str, Any]:
    """G2 of one (possibly virtual) arm at :data:`G2_RECORD`, pooled over laws and bands.

    The paired difference of shipped coverage against the same-learner 10-fold arm on the draws
    both keep, its 99% normal interval (``z_{0.995}`` times the SD of the paired differences
    over the root of the pairs; the pairs number tens of thousands), and ``pass`` when the lower
    end is at least :data:`G2_MARGIN`.
    """
    reference = base_arm(arm).reference
    at = kept.loc[kept["n"] == G2_RECORD]
    pairs = paired(at, arm, reference)
    m = len(pairs)
    if m < 2:
        return {"arm": arm, "reference": reference, "pairs": m, "difference": math.nan,
                "low": math.nan, "high": math.nan, "discordant": math.nan, "pass": False}  # fmt: skip
    diff = (pairs["covered_a"] - pairs["covered_b"]).to_numpy(dtype=float)
    mean, sd = float(diff.mean()), float(diff.std(ddof=1))
    z = float(norm.ppf(0.5 + LEVEL / 2.0))
    half = z * sd / math.sqrt(m)
    return {"arm": arm, "reference": reference, "pairs": m, "difference": mean,
            "low": mean - half, "high": mean + half, "discordant": float((diff != 0).mean()),
            "pass": bool(mean - half >= G2_MARGIN)}  # fmt: skip


def g2_pass_probability(pairs: int, difference: float, discordant: float) -> float:
    """The chance G2 passes at ``pairs`` pairs, true paired ``difference`` and discordance.

    The paired difference has variance ``discordant - difference**2`` per pair; the reading is
    normal at these sizes.
    """
    sd = math.sqrt(max(discordant - difference**2, 1e-12) / pairs)
    z = float(norm.ppf(0.5 + LEVEL / 2.0))
    # Pass iff mean - z sd_hat >= margin; sd_hat is sd to first order.
    return float(norm.sf((G2_MARGIN + z * sd - difference) / sd))


def g2_predictive_pass(reading: Mapping[str, Any], pairs: int) -> float:
    """The pilot's predictive G2 pass at ``pairs`` pairs.

    :func:`g2_pass_probability` averaged over the normal sampling law of the pilot's paired
    offset (mean ``difference``, SE from its discordance and pair count), by Gauss-Hermite
    quadrature.  ``nan`` when the pilot read no pairs.
    """
    m = int(reading.get("pairs", 0))
    if m < 2 or not math.isfinite(float(reading["difference"])):
        return math.nan
    d, q = float(reading["difference"]), float(reading["discordant"])
    se = math.sqrt(max(q - d**2, 1e-12) / m)
    nodes, weights = np.polynomial.hermite_e.hermegauss(41)
    weights = weights / weights.sum()
    return float(sum(w * g2_pass_probability(pairs, d + se * x, q)
                     for x, w in zip(nodes, weights, strict=True)))  # fmt: skip


def threshold_in_primary(predictive: Mapping[str, float]) -> bool:
    """The primary fits the threshold arms iff each one's predictive G2 pass is at least
    :data:`THRESHOLD_G2` (D2 reads ``three_folds_short_pilot`` otherwise)."""
    return all(float(predictive.get(arm, math.nan)) >= THRESHOLD_G2 for arm in THRESHOLD)


def failure_bound_pass(failures: int, draws: int, future: Sequence[int]) -> float:
    """The predicted chance that cells sharing one failure rate each keep their failure share
    at or below :data:`~tests.studies.snmm_cell_floor.FAILURE_BOUND`, at ``future`` draws each.

    The rate's posterior is the Jeffreys ``Beta(f + 1/2, d - f + 1/2)`` of the pilot's
    ``failures`` in ``draws``; given the rate, each cell's count is binomial and the cells are
    independent, so the joint pass is ``E[prod_c P(Bin(D_c, p) <= bound D_c)]``.  The
    posterior is integrated at 200 equal-mass quantiles.
    """
    future = [int(d) for d in future if int(d) > 0]
    if draws <= 0 or not future:
        return 1.0
    rates = beta_quantile((np.arange(200) + 0.5) / 200, failures + 0.5, draws - failures + 0.5)
    joint = np.ones_like(rates)
    for d in future:
        joint *= binom.cdf(math.floor(floor.FAILURE_BOUND * d + 1e-9), d, rates)
    return float(joint.mean())


def failure_bound_passes(cells: pd.DataFrame, replicates: int) -> dict[str, float]:
    """Per sized arm, the predicted chance that every one of its cells stays within the failure
    bound at ``replicates`` kept fits.

    As the coverage rule pools an ``(arm, law)`` group (:func:`~tests.studies.snmm_cell_floor.
    law_arm_pool`), each group's cells share the rate its pooled pilot failures read
    (:func:`failure_bound_pass`); a cell's future draws scale its pilot draws by
    ``replicates / kept``, and groups are independent.  ``sizing.json`` reports the plug-in
    per-cell reading beside it (``failure_weakest``), which pooling cannot see.
    """
    out: dict[str, float] = {}
    for arm in SIZED_ARMS:
        mine = cells.loc[cells["arm"] == arm] if len(cells) else cells
        total = 1.0
        for _, group in mine.groupby("law") if len(mine) else []:
            draws = group["draws"].to_numpy(dtype=int)
            kept = np.maximum(group["kept"].to_numpy(dtype=int), 1)
            future = np.ceil(draws * replicates / kept).astype(int)
            total *= failure_bound_pass(int(group["failures"].sum()), int(draws.sum()), future)
        out[arm] = total
    return out


def failure_weakest(cells: pd.DataFrame, replicates: int, top: int = 10) -> list[dict[str, Any]]:
    """The sized cells with pilot failures, each with its own plug-in chance of staying within
    the failure bound at ``replicates`` kept fits (its rate read from its own draws alone)."""
    rows = []
    mine = sized(cells)
    for _, cell in mine.loc[mine["failures"] > 0].iterrows() if len(mine) else []:
        future = math.ceil(int(cell["draws"]) * replicates / max(int(cell["kept"]), 1))
        rows.append({**{k: cell[k] for k in ("law", "n", "arm", "band", "draws", "failures")},
                     "pass": failure_bound_pass(int(cell["failures"]), int(cell["draws"]),
                                                [future])})  # fmt: skip
    return sorted(rows, key=lambda r: r["pass"])[:top]


# ---------------------------------------------------------------- confirmation
def confirm_cells(cells: pd.DataFrame, g1: Mapping[str, str]) -> pd.DataFrame:
    """For each sized arm G1 does not pass (fail or fold-dependent), its under-covering cell
    (``fail_reason`` ``coverage_low``) with the lowest coverage, when that cell reads below
    nominal (exact 99% upper end below 0.95).  A cell that fails for another reason (short, the
    failure bound, over-coverage, width) is never narrated as under-coverage."""
    out = []
    for arm in SIZED_ARMS:
        if g1.get(arm) not in (FAIL, FOLD_DEPENDENT):
            continue
        mine = cells.loc[(cells["arm"] == arm) & (cells["fail_reason"] == "coverage_low")]
        below = mine.loc[mine["coverage_high"] < floor.NOMINAL]
        if len(below):
            out.append(below.sort_values(["coverage", "law", "n", "band"]).head(1))
    return pd.concat(out) if out else cells.iloc[:0]


def confirmation_high(covered: int, kept: int) -> float:
    """The upper end of a confirmation's exact interval at :data:`CONFIRM_LEVEL`."""
    return float(clopper_pearson(covered, kept, confidence_level=CONFIRM_LEVEL).high)


def confirmed(reading: Mapping[str, Any], target: int = CONFIRM_KEPT) -> bool:
    """A full confirmation reads below nominal at :data:`CONFIRM_LEVEL`."""
    if int(reading["kept"]) < target:
        return False
    return confirmation_high(int(reading["covered"]), int(reading["kept"])) < floor.NOMINAL


# ---------------------------------------------------------------- accounting
def fold_accounting(rows: pd.DataFrame) -> pd.DataFrame:
    """Per cell, the training-fold refusals over its own in-band draws against
    :data:`~tests.studies.snmm_cell_floor.FOLD_LOSS`, and the repeated arms' redraws by kind."""
    columns = ["law", "n", "arm", "gen_band", "draws", "fold_check", "fold_check_share",
               "fold_loss_assumed", "fold_redrawn_fits", "fold_redraws", "learner_redrawn_fits",
               "learner_redraws"]  # fmt: skip
    if not len(rows):
        return pd.DataFrame(columns=columns)
    k_eff = rows["k_eff"].to_numpy(dtype=float)
    inside = np.array(
        [floor.band_named(b).contains(k) for b, k in zip(rows["gen_band"], k_eff, strict=True)]
    )
    own = rows.loc[inside].assign(
        fold=lambda f: (f["status"] == "fold_check").astype(int),
        fold_count=lambda f: f["fold_redraws"].fillna(0),
        learner_count=lambda f: f["learner_redraws"].fillna(0),
        fold_redrawn=lambda f: (f["fold_count"] > 0).astype(int),
        learner_redrawn=lambda f: (f["learner_count"] > 0).astype(int),
    )
    out = (
        own.groupby(["law", "n", "arm", "gen_band"])
        .agg(draws=("fold", "size"), fold_check=("fold", "sum"),
             fold_redrawn_fits=("fold_redrawn", "sum"), fold_redraws=("fold_count", "sum"),
             learner_redrawn_fits=("learner_redrawn", "sum"),
             learner_redraws=("learner_count", "sum"))
        .reset_index()
    )  # fmt: skip
    out["fold_check_share"] = out["fold_check"] / out["draws"]
    out["fold_loss_assumed"] = floor.FOLD_LOSS
    return out[columns]


# ---------------------------------------------------------------- decision
def inconclusive_reasons(
    g1: Mapping[str, str],
    floors: Mapping[str, tuple[int | None, str | None]],
    g2: Mapping[str, Mapping[str, Any]],
    cells: pd.DataFrame,
) -> list[str]:
    """Every reason the study is inconclusive and stops for review.

    A reference arm whose floor is not the registered one, an unfixed witness or a ``draw0``
    mutation that passes G2, and an ``indep`` mutation that passes G1 or reads an SE ratio at or
    above :data:`INDEP_SE_RATIO` in some cell.
    """
    reasons = []
    for arm in REFERENCE:
        k, open_band = floors.get(arm, (None, None))
        if open_band is not None or k != REGISTERED_FLOOR:
            reasons.append(f"reference {arm} reads floor {k} (open band {open_band}), "
                           f"not the registered {REGISTERED_FLOOR}")  # fmt: skip
    for arm in [*WITNESS, *(variant_name(a, "draw0") for a in REPEATED)]:
        reading = g2.get(arm)
        if reading is None or reading["pass"]:
            reasons.append(f"witness {arm} does not fail G2: {reading}")
    for arm in REPEATED:
        name = variant_name(arm, "indep")
        mine = cells.loc[cells["arm"] == name] if len(cells) else cells
        if g1.get(name) in (PASS, None) or not len(mine):
            reasons.append(f"witness {name} does not fail G1 ({g1.get(name)})")
        elif float(mine["se_ratio"].max()) >= INDEP_SE_RATIO:
            reasons.append(f"witness {name} reads an SE ratio of {mine['se_ratio'].max():.3f}")
    return reasons


def repair_credit(
    g1: Mapping[str, str], g2: Mapping[str, Mapping[str, Any]], cells: pd.DataFrame
) -> str:
    """The claim wording for the repeated route, from the ``nospread`` descriptive.

    * ``aggregation``: both learners' no-spread variants pass G1 and G2, so aggregation alone
      repairs the 2-fold split and the spread term is conservative insurance;
    * ``spread_term``: a no-spread variant fails G2, or does not pass G1 with a cell whose exact
      99% upper end is below 0.95, so the spread term is needed;
    * ``undetermined`` otherwise (a variant is never topped up, so an unresolved one says
      nothing).  The plan's wording for the last two is "credited to aggregation plus eq. 3.14
      as reported".
    """
    names = [variant_name(arm, "nospread") for arm in REPEATED]
    if all(g1.get(n) == PASS and g2.get(n, {}).get("pass", False) for n in names):
        return "aggregation"
    for name in names:
        reading = g2.get(name)
        if reading is not None and reading.get("pairs", 0) >= 2 and not reading["pass"]:
            return "spread_term"
        mine = cells.loc[cells["arm"] == name] if len(cells) else cells
        below = len(mine) and bool((mine["coverage_high"] < floor.NOMINAL).any())
        if g1.get(name) in (FAIL, FOLD_DEPENDENT) and below:
            return "spread_term"
    return "undetermined"


def actions(
    g1: Mapping[str, str], g2: Mapping[str, Mapping[str, Any]], threshold: bool = True
) -> dict[str, str]:
    """The declared outcome of each composition from G1 and G2 of its gated arms.

    * single split at 5 folds: ``floor_5_measured`` when both arms pass G1 and G2;
      ``fold_dependent_floor`` (D6) when G2 passes and some G1 is fold-dependent and none fails;
      ``review`` when some G1 is unresolved; ``raise_single_split_floor_to_10`` otherwise.
    * 2 folds with 11 splits: ``repeats_supported`` (a ``G42.repeated`` row) when both pass;
      ``review`` when some G1 is unresolved; ``repeats_unsupported`` otherwise (the repeated
      route stays experimental and returns to review).
    * D2 (a reading: no top-up serves the threshold arms): ``three_folds_short_pilot`` when the
      pilot kept them out of the primary (:func:`threshold_in_primary`); else
      ``three_folds_pass`` when both pass G1 and G2, ``three_folds_unresolved`` when neither
      fails G2 and some G1 is unresolved, and ``three_folds_short`` otherwise.
    """

    def read(arms: Sequence[str]) -> tuple[list[str], bool]:
        return [g1.get(a, FAIL) for a in arms], all(g2.get(a, {}).get("pass", False) for a in arms)

    single, single_g2 = read(SINGLE_SPLIT_GATED)
    if UNRESOLVED in single:
        single_action = "review"
    elif single_g2 and all(s == PASS for s in single):
        single_action = "floor_5_measured"
    elif single_g2 and all(s in (PASS, FOLD_DEPENDENT) for s in single):
        single_action = "fold_dependent_floor"
    else:
        single_action = "raise_single_split_floor_to_10"
    repeated, repeated_g2 = read(REPEATED)
    if UNRESOLVED in repeated:
        repeated_action = "review"
    elif repeated_g2 and all(s == PASS for s in repeated):
        repeated_action = "repeats_supported"
    else:
        repeated_action = "repeats_unsupported"
    three, three_g2 = read(THRESHOLD)
    if not threshold:
        d2 = "three_folds_short_pilot"
    elif three_g2 and all(s == PASS for s in three):
        d2 = "three_folds_pass"
    elif three_g2 and UNRESOLVED in three and FAIL not in three:
        d2 = "three_folds_unresolved"
    else:
        d2 = "three_folds_short"
    return {"single_split": single_action, "repeated": repeated_action, "d2": d2}


# ---------------------------------------------------------------- sizing
def at_target_replicates() -> int | None:
    """The at-target size of the 288-cell family (:func:`family_cells`)."""
    return floor.at_target_replicates(len(family_cells()))


def pooled_replicates(cells: pd.DataFrame) -> int | None:
    """The arm-pooled predictive rule over the sized arms' pilot cells: the smallest multiple of
    400, from the at-target size up to the cap, with predictive family final pass >= 0.95."""
    start = at_target_replicates() or floor.REPLICATE_CAP
    for replicates in range(start, floor.REPLICATE_CAP + 1, floor.REPLICATE_STEP):
        if floor.predictive_family_pass(cells, replicates) >= floor.FAMILY_PASS:
            return replicates
    return None


def fallback_replicates(cells: pd.DataFrame) -> tuple[int | None, list[int]]:
    """The fallback: the at-target size, and the rows whose plug-in pass there is below 0.90."""
    replicates = at_target_replicates()
    size = replicates if replicates is not None else floor.REPLICATE_CAP
    extend = [
        int(index)
        for index, row in cells.iterrows()
        if floor.cell_pass_probability(size, float(row["coverage"])) < floor.EXTEND_BELOW
        and int(row["kept"]) < floor.PILOT_EXTENSION
    ]
    return replicates, extend


def sizing(cells: pd.DataFrame) -> dict[str, Any]:
    """The mechanical sizing of the primary from the pilot's cells: the cell-floor study's rule
    (``pooled``, ``fallback``, ``extend`` or ``review``) over the sized arms' cells.

    The other arms' pooled readings are reported (``reported_groups``) and size nothing.
    """
    reported = cells.loc[~cells["arm"].isin(SIZED_ARMS)] if len(cells) else cells
    reported_groups = (
        floor.law_arm_pool(reported).reset_index().to_dict("records") if len(reported) else []
    )
    cells = sized(cells)
    target = at_target_replicates()
    family = len(family_cells())
    base = {"family_cells": family, "at_target_replicates": target,
            "at_target_family_pass": floor.at_target_family_pass(
                target or floor.REPLICATE_CAP, family),
            "reported_groups": reported_groups}  # fmt: skip
    if not len(cells):
        return {"rule": "none", "replicates": None, "extend": [], "family_pass": 0.0, **base}
    departed: list[tuple[str, str]] = []
    if floor.fallback_applies(cells):
        replicates, extend = fallback_replicates(cells)
        rule = "fallback"
    else:
        departed = floor.departed_groups(cells)
        replicates, extend = (None if departed else pooled_replicates(cells)), []
        rule = "pooled" if replicates is not None else "review"
        if rule == "review" and not departed:
            extend = floor.binding_cells(cells)
            rule = "extend" if extend else "review"
    size = replicates or floor.REPLICATE_CAP
    plugin = floor.plugin_final_passes(cells, size)
    pooled = floor.law_arm_pool(cells)
    unresolved = sum(
        floor.predictive_pass(size, float(g["coverage"]), int(g["kept"]), "unresolved")
        * int(g["cells"])
        for _, g in pooled.iterrows()
    )
    return {"rule": rule, "replicates": replicates, "extend": extend,
            "family_pass": floor.predictive_family_pass(cells, size),
            "departed": [list(g) for g in departed],
            "expected_topped_cells": float(unresolved),
            "plugin_family_pass": float(np.prod(plugin["pass_final"])),
            "plugin_weakest": plugin.head(10).to_dict("records"),
            "groups": pooled.reset_index().to_dict("records"),
            "false_pass_at_0.92": floor.false_pass(size), **base}  # fmt: skip


def pre_primary(
    cells: pd.DataFrame,
    g2: Mapping[str, Mapping[str, Any]],
    replicates: int,
    pilot_kept: int,
    family_pass: float = 1.0,
) -> dict[str, Any]:
    """The pilot's predictions at R that decide whether, and with which arms, the primary runs.

    * ``g2_predictive``: each gated, threshold and witness arm's predictive G2 pass, and each
      repeated arm's ``draw0`` variant's (:func:`g2_predictive_pass`), at its pilot pair count
      scaled by ``replicates / pilot_kept``;
    * ``failure_bound_pass``: each sized arm's chance that every cell stays within the failure
      bound (:func:`failure_bound_passes`), their product, and the joint
      ``family_pass_with_failures``: the coverage rule's predictive ``family_pass`` at R times
      that product;
    * ``threshold_in_primary`` (:func:`threshold_in_primary`);
    * ``review_before_primary``: a single-split gated arm whose predictive G2 pass is below
      :data:`G2_REVIEW`; a witness (``glm_k2``, ``spline_k2``, each ``draw0``) whose predictive
      chance of failing G2 is below :data:`WITNESS_FAIL` (the study would end inconclusive);
      a joint family pass below :data:`JOINT_PASS`; or a sized cell whose own plug-in
      failure-bound pass is below :data:`CELL_FAILURE_REVIEW` (a hot cell the law pooling
      hides).  Any of them returns the plan to review before the primary (the options there,
      such as accepting the risk or reconsidering D4, are Eric's), and ``primary`` refuses to
      start.
    """
    witnesses = [*WITNESS, *(variant_name(a, "draw0") for a in REPEATED)]
    arms = [*GATED, *THRESHOLD, *witnesses]
    pairs = {a: round(int(g2.get(a, {}).get("pairs", 0)) * replicates / pilot_kept) for a in arms}
    predictive = {a: g2_predictive_pass(g2.get(a, {"pairs": 0}), pairs[a]) for a in arms}
    failure = failure_bound_passes(cells, replicates)
    failure_family = float(np.prod(list(failure.values()))) if failure else 1.0
    weakest = failure_weakest(cells, replicates) if "failures" in cells else []
    reasons = [
        f"{a}: predictive G2 pass {predictive[a]:.3f} < {G2_REVIEW}"
        for a in SINGLE_SPLIT_GATED
        if not predictive[a] >= G2_REVIEW
    ]
    reasons += [
        f"witness {a}: predictive chance of failing G2 {1.0 - predictive[a]:.3f} < {WITNESS_FAIL}"
        for a in witnesses
        if not 1.0 - predictive[a] >= WITNESS_FAIL
    ]
    joint = family_pass * failure_family
    if not joint >= JOINT_PASS:
        reasons.append(f"joint family pass {joint:.3f} (coverage {family_pass:.3f} x "
                       f"failure bound {failure_family:.3f}) < {JOINT_PASS}")  # fmt: skip
    reasons += [
        f"cell {c['arm']} {c['law']} n={c['n']} {c['band']}: failure-bound pass "
        f"{c['pass']:.3f} < {CELL_FAILURE_REVIEW}"
        for c in weakest
        if c["pass"] < CELL_FAILURE_REVIEW
    ]
    return {"g2_pairs_at_R": pairs, "g2_predictive": predictive, "failure_bound_pass": failure,
            "failure_bound_family_pass": failure_family, "family_pass_with_failures": joint,
            "failure_weakest": weakest,
            "threshold_in_primary": threshold_in_primary(predictive),
            "review_before_primary": reasons}  # fmt: skip


# ---------------------------------------------------------------- budget
def cpu_hours(
    kept: int,
    tuning: pd.DataFrame,
    arms_at: Mapping[int, Sequence[str]],
    seconds: Mapping[tuple[str, int], float] = SMOKE_SECONDS,
) -> float:
    """CPU hours of a stage at ``kept`` fits per family cell, from the tuned yields.

    Every draw of a unit fits ``arms_at[n]`` and reads ``k_eff`` once; draws per kept fit are the
    cell-floor study's (:func:`~tests.studies.snmm_cell_floor.draws_per_kept`).
    """
    bands = {band.name for band in BANDS}
    total = 0.0
    for _, row in tuning.iterrows():
        if row["band"] not in bands or not bool(row["ok"]):
            continue
        n = int(row["n"])
        per_draw = floor.SMOKE_KEFF_SECONDS + sum(seconds[(a, n)] for a in arms_at[n])
        total += (
            kept * floor.draws_per_kept(float(row["mass"]), float(row["lower_share"])) * per_draw
        )
    return total / 3_600.0


def units(
    laws: Iterable[str] = LAWS, records: Iterable[int] = RECORDS
) -> list[tuple[str, int, str]]:
    """Every generating unit ``(law, n, band)`` of a stage."""
    return [(law, n, band.name) for band in BANDS for n in records for law in laws]


def shard_of(law: str, n: int, shards: int) -> int:
    """The shard (1-based) that draws every unit of ``(law, n)``.

    A unit's kept fits credit other bands of the same ``(law, n, arm)``, so every band of a
    ``(law, n)`` stays on one shard, and a shard's draws equal the unsharded run's.
    """
    groups = [(law_, n_) for n_ in RECORDS for law_ in LAWS]
    return groups.index((law, n)) % shards + 1
