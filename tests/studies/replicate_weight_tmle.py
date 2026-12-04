r"""Declared evidence for survey replicate-weight variances of the point TMLE (X2 S1).

**Status: declared and sized, not yet run.** The record is not registered, and every
replicate fit reads ``experimental`` until the declared run registers it. The pilot
(:mod:`tests.studies.replicate_weight_tmle_pilot`) is committed beside the driver and read
(:data:`PILOT_READ`): every gated cell is ``sized``, and :data:`SIZED_REPLICATES` holds its
counts (plan rev 6 section 5.1).

The subject is :class:`~cleverly.estimators.TMLE` on a two-stage survey sample
(:mod:`tests.studies.replicate_weight_laws`) declared through
:class:`cleverly.ReplicateDesign`, under the linearized replicate variance (L), the default,
and the refitted one (R), ``replicate_variance="refit"``. The replicate columns are built by
:mod:`tests.studies.replicate_weight_designs`.

**Configurations** (:func:`estimator`).

* **A**: in sample, the correctly specified linear outcome regression per arm
  (``outcome_by_arm=True``) and logistic treatment model. Both nuisances are correct.
* **A_mis**: as A, with the outcome learner :class:`ColumnSubsetLinear` omitting :math:`W_1`;
  it declares ``cleverly_learner_family = "parametric"``, so (R)'s learner rule admits it.
* **B**: cross-fitted, ``n_folds=5`` with ``strata=`` declared, so the package reduces the
  folds to :math:`V = \min(5, \min_h n_h)` balanced within strata, with a fixed cross-fitted
  ensemble (:func:`estimator`) and ``q_bounds=(-B, B)``. The arm certifies no learner (X129
  Path B), and its rows key the configuration, never a learner; the package's default library
  cost 7 to 17 times as much per fit on these cells, so it is not used. ``q_bounds`` takes
  :math:`B` = :data:`~tests.studies.replicate_weight_laws.Q_BOUND` from the law.
* **UW**: config A with no weights and no replicates (the bias control).

**Cells** (:data:`CELLS`; :math:`m = 20` rows per PSU). Each draw is read by one key per
*part* (:func:`parts`): the ``linearized`` part fits once and stamps every (L) arm and control
off that fit's curves through the package's own operator
(:func:`cleverly.inference.replicate.replicate_estimates`); each ``refit_<type>`` part is one
``replicate_variance="refit"`` fit. A part that raises costs its own arms one draw.

**Gates on every positive arm** (:mod:`tests.studies.replicate_weight_tmle_properties`):
G0, the shown draws' SE-ratio 99% bootstrap interval inside :math:`[0.93, 1.07]`; G1, the
exact 99% lower end of all-draw coverage at :math:`t(\nu)` at least 0.90, with a withheld
refit or a lost draw a miss; G2, the bias inside 0.25 empirical SD. The paired controls and
the bias control are in :data:`CONTROLS`. :data:`RED_READING` is the declared reading.

**Sizing** (design review B1). A correct arm's SE ratio does not centre at c4: under this law's
heavy-tailed PSU totals the oracle ratio is about 0.972, 0.985 and 0.987 at df 15, 31 and 63,
and fitted arms move from there. The pilot measures each gated positive's centre with the
oracle as a control variate (the oracle Monte Carlo's ratio, :func:`oracle_summary`, times the
arm's paired fit factors on its pilot draws), and :func:`size_cells` sizes each cell at those
centres. The band :math:`[0.93, 1.07]` is not moved: a centre of 0.95 is the estimator's
finite-sample SE ratio, and it stays visible in the report. The sizing is predictive (design
review 2): it folds each centre's pilot SE into the SD, the pilot's plan
(:data:`PILOT_PLAN`) brings the binding centres to about 0.004, a cell whose centre SE is
above its plan extends, and a cell the cap cannot size runs at the cap with its gate and its
designed pass stated, unless a fit factor lies outside its allowance, which stops the pilot for
diagnosis (:data:`PILOT_ROUTE`, design review 3).

**Shards** (design review 3, S2). The property phase splits into :data:`SHARDS` declared shards
by cell (:data:`SHARD_PLAN`). A draw's seed is a function of its cell, replicate and stream, so
the shards' seed streams are disjoint and a merged run is the unsharded run, byte for byte
(``tests/canonical/replicate_weight_tmle/regenerate.py``).

**Evidence on the replicate constants.** The constants and centring of each type are the
package's replicate-weight tests (``tests/unit/test_replicate_weights.py``, t1 to t4) and this
study's closed-form design test. The mutation controls are arithmetic witnesses of the named
swaps, not evidence on the constants; the evidence page says so.
"""

from __future__ import annotations

import hashlib
import math
import warnings
from collections.abc import Collection, Mapping
from dataclasses import dataclass, replace
from typing import Any, Final, Literal

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import gammaln
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly import ReplicateDesign
from cleverly.data import CausalData
from cleverly.data.replicates import ReplicateWeights
from cleverly.estimators import TMLE
from cleverly.inference.cluster import influence_variance
from cleverly.inference.multiplier import simultaneous_bands
from cleverly.inference.replicate import replicate_estimates, replicate_variance
from cleverly.learners import SuperLearner
from cleverly.utils.quantiles import beta_quantile
from tests.parallel import STUDY_JOBS
from tests.studies import replicate_weight_designs as designs
from tests.studies import replicate_weight_laws as laws
from tests.studies.evidence import replication
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS
from tests.studies.evidence.seeds import draw_replicate, replicate_seed, stream_seed
from tests.studies.point_study_helpers import primary_rows

IMPLEMENTATION: Final[str] = "cleverly"
SLUG: Final[str] = "replicate-weight-tmle"
SEED: Final[int] = 20260201
RESAMPLING_SEED: Final[int] = 2026020101
FAMILY: Final[str] = "replicate_variance"
FAILURE_BOUND: Final[float] = 0.01

#: The smallest replication count of a gated cell (plan rev 6 section 5.1), the reporting cell
#: R0 and the bias control UW. Each gated cell's own count is :data:`SIZED_REPLICATES`: from
#: this floor by :data:`R_STEP` until the cell's G0 pass, at its arms' SE-ratio centres, reaches
#: :data:`CELL_TARGET`, and then the weakest cell by :data:`R_STEP` until the family's false-red
#: chance is at most :data:`FAMILY_FALSE_RED_CEILING` (:func:`size_cells`, review B1).
PROPERTY_REPLICATES: Final[int] = 5_600
R0_REPLICATES: Final[int] = 3_200
UW_REPLICATES: Final[int] = 2_000
R_STEP: Final[int] = 400
#: The largest gated count (design review 3, S1): 60,000 leaves A15 and A31m headroom above
#: their planned 40,000, so a correct estimator's pilot rarely reads them unsizable.
R_CAP: Final[int] = 60_000
CELL_TARGET: Final[float] = 0.90
#: The declared ceiling on the chance that a correct estimator turns at least one of the ten
#: gated cells red on G0 at the sized counts (review B1; 0.10 by design review 2, S3). It is
#: the predictive chance: read at the centres, not at c4, and over the centres' own pilot SE.
FAMILY_FALSE_RED_CEILING: Final[float] = 0.10
#: A pilot cell extends when an arm's centre SE exceeds its cell's planned SE
#: (:data:`PLANNED_CENTRE_SES`) by more than this factor (design review 3, N2). The trigger reads
#: the SE alone, never where the centre sits, so an extension cannot favour a cell read low.
EXTENSION_SE_TOLERANCE: Final[float] = 1.25
#: Each gated cell's replication count. Before the pilot it is :func:`size_cells` at
#: :data:`PLANNED_CENTRES`; the commit that reads the pilot replaces it with :func:`size_cells`
#: at the pilot's plug-in centres, and the design test recomputes it from the committed files.
SIZED_REPLICATES: Final[dict[str, int]] = {
    "A15": 12_000,
    "A31": 6_000,
    "A63": 5_600,
    "B15": 11_200,
    "B31": 5_600,
    "B63": 5_600,
    "A31m": 11_600,
    "S3": 8_000,
    "U": 5_600,
    "P": 5_600,
}
#: The pilot's base draws per part of every cell, on the ``"pilot"`` stream.
PILOT_DRAWS: Final[int] = 400
#: The parts the pilot fits past :data:`PILOT_DRAWS` (design review 2, B1), to bring each gated
#: arm's centre SE to its :data:`PLANNED_CENTRE_SES` where the sizing binds. In the A cells (R)
#: and (L) share the point estimate, so each cell's variance factor reads its cheap shared-point
#: ``linearized`` draws (A31m's diagnostic-free (L) fit at 0.04 s); A31m's (R) parts carry its
#: SE factors; the B, S3, U and P cells' single part carries both.
PILOT_PLAN: Final[dict[str, dict[str, int]]] = {
    "A15": {"linearized": 4_000},
    "A31": {"linearized": 4_000},
    "A63": {"linearized": 4_000},
    "A31m": {"linearized": 40_000, "refit_brr": 2_000, "refit_fay": 2_000, "refit_jkn": 2_000},
    "B15": {"linearized": 1_600},
    "B31": {"linearized": 1_600},
    "B63": {"linearized": 1_600},
    "S3": {"linearized": 1_600},
    "U": {"linearized": 1_600},
    "P": {"linearized": 1_600},
}
#: An extension (:data:`PILOT_ROUTE`) fits at most this multiple of a part's planned draws.
EXTENSION_FACTOR_CAP: Final[int] = 4
#: The declared route of a pilot cell that cannot be sized (design review 2, S2), and the rule
#: that merges an extension's rows, fixed before the pilot runs.
PILOT_ROUTE: Final[dict[str, str]] = {
    "statuses": (
        "each gated cell is diagnose (a fit factor's 99% interval wholly outside its class "
        "allowance), else extend (an arm's centre SE above EXTENSION_SE_TOLERANCE times its "
        "cell's planned SE, with a part below its extension cap, whether or not the cell is "
        "sized), else sized (it meets the sizing rule), else power_fallback (it misses the rule "
        "at R_CAP or at its shard's work ceiling with every fit factor inside its allowance)"
    ),
    "extend": (
        "an extend cell's parts are refitted on the same pilot stream from their fitted count, "
        "doubling it (--extend DIR --cells CELL), never past EXTENSION_FACTOR_CAP times the "
        "planned draws; the merged rows are one draw sequence per part and are analysed again"
    ),
    "diagnose": (
        "a diagnose cell stops the declaration: no declared run starts, and the cell is a "
        "defect suspect until a diagnosis finds the defect (fixed under a fresh declaration) or "
        "finds none, when the declaration states that arm's G0 row as reporting-only with its "
        "designed pass, or raises R_CAP for it with the budget stated"
    ),
    "power_fallback": (
        "a power_fallback cell runs at its sized count with its G0 gate kept as a gate; the "
        "declaration and the report state its designed predictive pass and the family's "
        "false-red chance with it, and its red G0 row is read by RED_READING's power_fallback "
        "clause; in a fallback cell, each counted arm whose own designed pass is below "
        "POWER_FALLBACK_FLOOR (and that arm's identity rows) has its G0 row reporting-only from "
        "the start (G0_REPORTING_ONLY): only G0's inside-the-band requirement is waived, and "
        "the row is still red, a defect suspect, when its SE-ratio interval lies wholly outside "
        "[oracle (1 - a), oracle (1 + a)] or wholly outside [0.93, 1.07]; the arm runs at its "
        "cell's count, and the family's false red is stated without those arms' G0"
    ),
    "shards": (
        "if the sized counts carry a shard past ONE_RUNNER_WORK_CEILING (the first sizing stage "
        "alone can), SHARD_PLAN is rebalanced by cell before the brief, or SHARDS grows by one "
        "when no rebalance fits; neither moves a count or a seed, and no cell falls back for it"
    ),
    "merge": (
        "every extension is fitted and merged before SIZED_REPLICATES is set from the pilot; "
        "the sizing is then fixed before the primary or the property phase starts, no pilot "
        "row is read after a declared row is, and the property stream is never a pilot's"
    ),
}
#: The most work that one 4-vCPU runner finishes inside 24 hours with its hour of setup
#: (design review 2), checked per shard (design review 3, S2).
ONE_RUNNER_WORK_CEILING: Final[float] = 90.0
#: The declared run's shards (design review 3, S2): two 4-vCPU cloud runners.
SHARDS: Final[int] = 2
#: Each cell's shard, by cell so that each shard's seed stream is its own cells' draws. The
#: split balances the work at :data:`SIZED_REPLICATES` by the pilot's measured seconds per key
#: (``pilot-timing.csv``): about 24.6 and 24.4 CPU-h. The primary fits in the merge.
SHARD_PLAN: Final[dict[str, int]] = {
    "A63": 1,
    "B63": 1,
    "U": 1,
    "R0": 1,
    "A15": 2,
    "A31": 2,
    "A31m": 2,
    "B15": 2,
    "B31": 2,
    "S3": 2,
    "P": 2,
    "UW": 2,
}
#: The designed predictive G0 pass of each cell the pilot routed to ``power_fallback``, and the
#: family's false-red chance with them at their counts (design review 3, S1). Empty and ``None``
#: before the pilot and when every cell is sized; the commit that reads the pilot states them,
#: and the design test recomputes them from the committed files.
POWER_FALLBACK_PASSES: Final[dict[str, float]] = {}
STATED_FAMILY_FALSE_RED: Final[float | None] = None
#: The floor on a fallback arm's own designed pass (design reviews 4 and 5, N2 and S1). Below
#: it the arm's G0 row is reporting-only from the start: a band test whose red is likely carries
#: no evidence. Its defect clause (:func:`g0_defect`) still gates.
POWER_FALLBACK_FLOOR: Final[float] = 0.5
#: Each reporting-only positive, keyed ``cell__arm``, with its arm's designed pass
#: (:func:`reporting_only_arms`). Empty before the pilot; the commit that reads the pilot fills
#: it, and the design test recomputes it.
G0_REPORTING_ONLY: Final[dict[str, float]] = {}
#: Whether the committed pilot has been read into this declaration. A declared run refuses
#: while it is ``False``; the commit that reads the pilot sets the levers, R and this flag.
PILOT_READ: Final[bool] = True
#: The primary: (L) BRR on the A31 layout, its own seeds, 1,000 replications (the project's
#: floor for a primary). The plan names no primary; this is the study's lead arm on its middle
#: layout.
PRIMARY_SCENARIO: Final[str] = "a31_linearized_brr"
PRIMARY_REPLICATES: Final[int] = 1_000
PRIMARY_ESTIMANDS: Final[tuple[str, ...]] = ("ey0", "ey1", "ate")

#: The (R) withheld-refit pilot rule (plan rev 6 section 5.1; design review S3): an (R) type
#: stays a declared positive of a cell unless its pilot count of draws with a withheld refit
#: exceeds the one-sided 99% binomial quantile at this rate (:func:`withheld_allowance`). G1
#: still passes with probability above 0.93 at coverage 0.93 with this share withheld
#: (:func:`g1_pass`), so the rule withdraws an arm only on evidence that its rate exceeds what
#: G1 tolerates, where a zero-tolerance upper end at 400 draws withdrew it on one hit.
WITHHELD_RATE: Final[float] = 0.015
#: The paired controls' thresholds.
IID_CONTROL_CEILING: Final[float] = 0.80
CLUSTER_WITNESS_FLOOR: Final[float] = 1.05
FAY_MUTATION_CEILING: Final[float] = 0.80
#: The Fay (1 - rho) swap's ceiling: the swap reads sqrt(1 - rho) = 0.707 of a correct Fay.
FAY_RHO_SWAP_CEILING: Final[float] = 0.80
#: The refit-path witness's floor: on A31m (L) under the misspecified outcome reads about 1.36
#: of (R) BRR, so a refit that froze the full-sample nuisances (and so read like (L)) is red.
REFIT_PATH_FLOOR: Final[float] = 1.20
JKN_MUTATION_FLOOR: Final[float] = 1.20
RECALIBRATION_FLOOR: Final[float] = 1.20
#: The bias control's floor on the 99% lower end of |bias|/SD.
UNWEIGHTED_BIAS_FLOOR: Final[float] = 0.5

#: The declared run's budget (CPU-hours, one thread, the pilot excluded): the larger of
#: :func:`budget_cpu_hours` of the smoke's measured seconds per key (:data:`FIT_SECONDS`) and
#: the same margin on the pilot's measured work (``pilot-timing.csv`` and the primary), at
#: :data:`SIZED_REPLICATES`, rounded up; the design test recomputes both. The pilot's own cost
#: is :data:`PILOT_CPU_HOURS`.
BUDGET_CPU_HOURS: Final[float] = 62.0
PILOT_CPU_HOURS: Final[float] = 17.4

TRUTHS: Final[dict[str, float]] = laws.truths()
TARGET: Final[str] = "ate"
BAND_ESTIMANDS: Final[tuple[str, ...]] = ("ey0", "ey1", "ate")
#: Gaussian draws of the reported simultaneous band.
BAND_DRAWS: Final[int] = 4_000
ALPHA: Final[float] = 0.05


# ------------------------------------------------------------------------------- learners


class ColumnSubsetLinear(BaseEstimator, RegressorMixin):
    """Least squares on a fixed subset of the covariate columns (config A_mis).

    A fixed-dimension model that selects nothing from the data, so it declares itself
    parametric and stays inside (R)'s learner rule. The default drops column 0, :math:`W_1`.
    """

    cleverly_learner_family = "parametric"

    def __init__(self, columns: tuple[int, ...] = (1, 2, 3)) -> None:
        self.columns = columns

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> ColumnSubsetLinear:
        self.model_ = LinearRegression().fit(
            np.asarray(X)[:, list(self.columns)], y, sample_weight=sample_weight
        )
        return self

    def predict(self, X: Any) -> np.ndarray:
        return np.asarray(self.model_.predict(np.asarray(X)[:, list(self.columns)]))


Config = Literal["A", "A_mis", "B", "UW"]


def estimator(config: Config, seed: int, *, refit: bool = False) -> TMLE:
    """The declared estimator of a configuration; ``refit`` sets ``replicate_variance="refit"``."""
    treatment = LogisticRegression(max_iter=1000)
    common: dict[str, Any] = {"outcome_by_arm": True, "random_state": seed}
    if refit:
        common["replicate_variance"] = "refit"
    if config in ("A", "UW"):
        return TMLE(
            outcome_learner=LinearRegression(),
            treatment_learner=treatment,
            cross_fit=False,
            **common,
        )
    if config == "A_mis":
        return TMLE(
            outcome_learner=ColumnSubsetLinear(),
            treatment_learner=treatment,
            cross_fit=False,
            **common,
        )
    # Config B's fixed ensemble: the arm certifies no learner, and the record keys the
    # configuration only (X129 Path B; plans guide/studies.md, #1107). The package's default
    # library costs 7 to 17 times as much per fit on these cells, so it is not used.
    return TMLE(
        outcome_learner=SuperLearner(
            [LinearRegression(), HistGradientBoostingRegressor(max_depth=2, max_iter=50)]
        ),
        treatment_learner=treatment,
        cross_fit=True,
        n_folds=5,
        q_bounds=(-laws.Q_BOUND, laws.Q_BOUND),
        **common,
    )


# ---------------------------------------------------------------------------------- cells

LINEARIZED: Final[tuple[str, ...]] = (
    "linearized_brr",
    "linearized_fay",
    "linearized_jkn",
    "linearized_bootstrap",
)
REFIT: Final[tuple[str, ...]] = ("refit_brr", "refit_fay", "refit_jkn")
#: Each paired control: the positive arm it pairs with, the side of its rule and the threshold.
CONTROLS: Final[dict[str, tuple[str, Literal["below", "at_least", "above"], float]]] = {
    "iid_control": ("linearized_brr", "below", IID_CONTROL_CEILING),
    "cluster_ic_witness": ("linearized_brr", "at_least", CLUSTER_WITNESS_FLOOR),
    "fay_with_brr_constants": ("linearized_fay", "below", FAY_MUTATION_CEILING),
    "fay_with_one_minus_rho": ("linearized_fay", "below", FAY_RHO_SWAP_CEILING),
    "jkn_with_jk1_constants": ("linearized_jkn", "above", JKN_MUTATION_FLOOR),
    "p_not_recalibrated": ("linearized_brr", "above", RECALIBRATION_FLOOR),
    "linearized_under_misspecification": ("refit_brr", "above", REFIT_PATH_FLOOR),
}
#: The bias control's arm.
UNWEIGHTED_ARM: Final[str] = "unweighted_bias_control"
POSITIVE: Final[str] = "positive"
CONTROL: Final[str] = "control"
DIAGNOSTIC: Final[str] = "diagnostic"


@dataclass(frozen=True)
class Cell:
    """One design cell: its layout, configuration, arms and replication count."""

    name: str
    layout: Literal["stratified", "unstratified"]
    strata: int
    per_stratum: int
    config: Config
    arms: tuple[tuple[str, str], ...]
    replicates: int
    #: The primary type the ``linearized`` part fits with; the other (L) arms read its curves.
    primary: str = "BRR"
    #: Whether the designs declare ``strata=`` (R0 does not).
    design_strata: bool = True
    post_stratified: bool = False
    gated: bool = True

    @property
    def psus(self) -> int:
        return self.strata * self.per_stratum

    @property
    def n(self) -> int:
        return self.psus * laws.SAMPLED

    @property
    def design_df(self) -> int:
        """The structural df every non-bootstrap arm reads: PSUs minus strata."""
        return self.psus - self.strata

    @property
    def folds(self) -> int:
        """:math:`V` of a config-B fit: ``min(5, min_h n_h)`` under ``strata=``, else 5."""
        return min(5, self.per_stratum) if self.design_strata else 5

    def arm_names(self, role: str | None = None) -> tuple[str, ...]:
        return tuple(arm for arm, r in self.arms if role is None or r == role)


def _positives(*arms: str) -> tuple[tuple[str, str], ...]:
    return tuple((arm, POSITIVE) for arm in arms)


_A31_CONTROLS = tuple(
    (arm, CONTROL)
    for arm in (
        "iid_control",
        "cluster_ic_witness",
        "fay_with_brr_constants",
        "fay_with_one_minus_rho",
        "jkn_with_jk1_constants",
    )
)


def _cells() -> tuple[Cell, ...]:
    out: list[Cell] = []
    configs: tuple[tuple[Config, bool], ...] = (("A", True), ("B", False))
    for config, refit in configs:
        for strata in (15, 31, 63):
            arms = _positives(*LINEARIZED, *(REFIT if refit else ()))
            if strata == 31:
                arms += _A31_CONTROLS
            out.append(
                Cell(
                    f"{config}{strata}",
                    "stratified",
                    strata,
                    2,
                    config,
                    arms,
                    SIZED_REPLICATES[f"{config}{strata}"],
                )
            )
    out.append(
        Cell(
            "A31m",
            "stratified",
            31,
            2,
            "A_mis",
            (*_positives(*REFIT), ("linearized_under_misspecification", CONTROL)),
            SIZED_REPLICATES["A31m"],
        )
    )
    out.append(
        Cell(
            "S3",
            "stratified",
            10,
            3,
            "B",
            _positives("linearized_jkn", "linearized_bootstrap"),
            SIZED_REPLICATES["S3"],
            primary="JKn",
        )
    )
    out.append(
        Cell(
            "U",
            "unstratified",
            1,
            31,
            "B",
            _positives("linearized_jk1", "linearized_bootstrap"),
            SIZED_REPLICATES["U"],
            primary="JK1",
        )
    )
    out.append(
        Cell(
            "P",
            "stratified",
            31,
            2,
            "B",
            (("linearized_brr", POSITIVE), ("p_not_recalibrated", CONTROL)),
            SIZED_REPLICATES["P"],
            post_stratified=True,
        )
    )
    out.append(
        Cell(
            "R0",
            "stratified",
            31,
            2,
            "B",
            (("linearized_brr", DIAGNOSTIC), ("linearized_jkn", DIAGNOSTIC)),
            R0_REPLICATES,
            design_strata=False,
            gated=False,
        )
    )
    out.append(
        Cell(
            "UW",
            "stratified",
            31,
            2,
            "UW",
            ((UNWEIGHTED_ARM, CONTROL),),
            UW_REPLICATES,
            gated=False,
        )
    )
    return tuple(out)


CELLS: Final[dict[str, Cell]] = {cell.name: cell for cell in _cells()}
#: The ten gated cells of the family-wise sizing (plan rev 6 section 5.1).
GATED_CELLS: Final[tuple[str, ...]] = tuple(name for name, cell in CELLS.items() if cell.gated)


#: The replicate type each non-positive arm reads (its pair's, or the fit's).
_ARM_TYPES: Final[dict[str, str]] = {
    "iid_control": "BRR",
    "cluster_ic_witness": "BRR",
    "fay_with_brr_constants": "Fay",
    "fay_with_one_minus_rho": "Fay",
    "jkn_with_jk1_constants": "JKn",
    "p_not_recalibrated": "BRR",
    "linearized_under_misspecification": "BRR",
}


def arm_type(arm: str) -> str:
    """The replicate type an arm reads: ``BRR``, ``Fay``, ``JKn``, ``JK1`` or ``bootstrap``."""
    if arm in _ARM_TYPES:
        return _ARM_TYPES[arm]
    suffix = arm.rsplit("_", 1)[-1]
    return {"brr": "BRR", "fay": "Fay", "jkn": "JKn", "jk1": "JK1", "bootstrap": "bootstrap"}[
        suffix
    ]


def bootstrap_df(df: float, replicates: int = designs.BOOTSTRAP_REPLICATES) -> float:
    r""":math:`\nu_{\rm eff} = 1/(1/\nu + 1/(R_{\rm boot} - 1))` of a bootstrap arm."""
    return 1.0 / (1.0 / df + 1.0 / (replicates - 1))


def declared_df(cell: Cell, arm: str) -> float:
    """The df an arm of ``cell`` must report (the design test checks the package's)."""
    if arm == UNWEIGHTED_ARM:
        return math.inf
    df = float(cell.design_df)
    return bootstrap_df(df) if arm_type(arm) == "bootstrap" else df


def cell_name(cell: str, arm: str) -> str:
    """The published name of one property cell."""
    return f"{cell}__{arm}"


def parts(cell: Cell) -> tuple[str, ...]:
    """The keys of one draw: ``linearized`` (or ``unweighted``), then one per (R) type."""
    if cell.config == "UW":
        return ("unweighted",)
    refits = tuple(arm for arm in cell.arm_names() if arm.startswith("refit_"))
    return ("linearized", *refits)


def part_arms(cell: Cell, part: str) -> tuple[tuple[str, str], ...]:
    """The arms one part of a draw writes."""
    if part in ("linearized", "unweighted"):
        return tuple((arm, role) for arm, role in cell.arms if not arm.startswith("refit_"))
    return tuple((arm, role) for arm, role in cell.arms if arm == part)


def requested(cell: Cell, budget: int | None = None) -> int:
    """The replicates a cell requests, capped by a pilot's or a smoke's ``budget``."""
    return cell.replicates if budget is None else min(cell.replicates, budget)


# ---------------------------------------------------------------------------------- draws


def draw_seed(cell: str, replicate: int, stream: str = "property") -> int:
    """The seed of one draw: ``stream_seed(STUDY, stream, cell, replicate)``."""
    return stream_seed(STUDY, stream, cell, replicate)


def draw(cell: Cell, seed: int) -> pd.DataFrame:
    """One sample of ``cell``'s layout (UW draws the A31 layout on its own stream)."""
    if cell.layout == "unstratified":
        return laws.draw_unstratified(cell.per_stratum, seed)
    return laws.draw_stratified(cell.strata, cell.per_stratum, seed)


def tertile_classes(frame: pd.DataFrame, levers: laws.Levers = laws.LEVERS) -> np.ndarray:
    r"""Each row's population tertile of :math:`W_1 \sim N(0, 1 + \sigma_c^2)` (cell P)."""
    cuts = stats.norm.ppf([1.0 / 3.0, 2.0 / 3.0]) * math.sqrt(1.0 + levers.sigma_c**2)
    return np.searchsorted(cuts, frame["W1"].to_numpy())


POPULATION_SHARES: Final[tuple[float, float, float]] = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)


@dataclass(frozen=True)
class Designs:
    """One draw's frame with every replicate column it needs, and the declarations."""

    frame: pd.DataFrame
    weights: str
    declared: Mapping[str, tuple[ReplicateDesign, dict[str, Any]]]


def build_designs(cell: Cell, frame: pd.DataFrame, bootstrap_seed: int) -> Designs:
    """The replicate columns and declarations a draw of ``cell`` reads.

    Keys are the arm types (``BRR``, ``Fay``, ``JKn``, ``JK1``, ``bootstrap``) and the
    mutations (``fay_with_brr_constants``, ``fay_with_one_minus_rho``, ``jkn_with_jk1_constants``,
    ``p_not_recalibrated``). Each value is the declaration and the extra ``from_frame``
    keywords (``id=`` for a mutation that has no zeros).
    """
    psu, stratum = frame["psu"].to_numpy(), frame["st"].to_numpy()
    w = frame["wt"].to_numpy()
    strata = "st" if cell.design_strata else None
    declared: dict[str, tuple[ReplicateDesign, dict[str, Any]]] = {}
    weights = "wt"
    pieces: list[pd.DataFrame] = []

    def add(prefix: str, columns: np.ndarray) -> tuple[str, ...]:
        names = tuple(f"{prefix}{r}" for r in range(columns.shape[1]))
        pieces.append(pd.DataFrame(columns, columns=list(names), index=frame.index))
        return names

    types = {arm_type(arm) for arm in cell.arm_names() if arm != UNWEIGHTED_ARM}
    types.add(cell.primary)
    if cell.config == "UW":
        return Designs(frame, weights, declared)
    if cell.post_stratified:
        classes = tertile_classes(frame)
        full = designs.post_stratify(w, classes, POPULATION_SHARES)
        frame = frame.assign(wps=full)
        weights = "wps"
        multipliers = designs.brr(psu, stratum)
        recalibrated = np.column_stack(
            [
                designs.post_stratify(w * multipliers[:, r], classes, POPULATION_SHARES)
                for r in range(multipliers.shape[1])
            ]
        )
        names = add("brr", recalibrated)
        declared["BRR"] = (ReplicateDesign(columns=names, type="BRR", strata=strata), {})
        names = add("raw", full[:, None] * multipliers)
        declared["p_not_recalibrated"] = (
            ReplicateDesign(columns=names, type="BRR", strata=strata),
            {},
        )
        return Designs(pd.concat([frame, *pieces], axis=1), weights, declared)
    if "BRR" in types:
        names = add("brr", w[:, None] * designs.brr(psu, stratum))
        declared["BRR"] = (ReplicateDesign(columns=names, type="BRR", strata=strata), {})
    if "Fay" in types:
        names = add("fay", w[:, None] * designs.fay(psu, stratum))
        declared["Fay"] = (
            ReplicateDesign(columns=names, type="Fay", rho=designs.FAY_RHO, strata=strata),
            {},
        )
        if "fay_with_brr_constants" in cell.arm_names():
            r = len(names)
            declared["fay_with_brr_constants"] = (
                ReplicateDesign(
                    columns=names,
                    type="other",
                    scale=1.0 / r,
                    rscales=(1.0,) * r,
                    degf=cell.design_df,
                ),
                {"id": "psu"},
            )
        if "fay_with_one_minus_rho" in cell.arm_names():
            r = len(names)
            declared["fay_with_one_minus_rho"] = (
                ReplicateDesign(
                    columns=names,
                    type="other",
                    scale=1.0 / (r * (1.0 - designs.FAY_RHO)),
                    rscales=(1.0,) * r,
                    degf=cell.design_df,
                ),
                {"id": "psu"},
            )
    if "JKn" in types:
        names = add("jkn", w[:, None] * designs.jkn(psu, stratum))
        if cell.design_strata:
            declared["JKn"] = (ReplicateDesign(columns=names, type="JKn", strata="st"), {})
        else:
            declared["JKn"] = (
                ReplicateDesign(
                    columns=names,
                    type="JKn",
                    rscales=designs.jkn_rscales(psu, stratum),
                    degf=cell.design_df,
                ),
                {},
            )
        if "jkn_with_jk1_constants" in cell.arm_names():
            r = len(names)
            declared["jkn_with_jk1_constants"] = (
                ReplicateDesign(
                    columns=names,
                    type="other",
                    scale=(r - 1.0) / r,
                    rscales=(1.0,) * r,
                    degf=cell.design_df,
                ),
                {},
            )
    if "JK1" in types:
        names = add("jk1", w[:, None] * designs.jk1(psu))
        declared["JK1"] = (ReplicateDesign(columns=names, type="JK1", strata=strata), {})
    if "bootstrap" in types:
        names = add("boot", w[:, None] * designs.rao_wu(psu, stratum, bootstrap_seed))
        declared["bootstrap"] = (
            ReplicateDesign(columns=names, type="bootstrap", strata=strata),
            {},
        )
    return Designs(pd.concat([frame, *pieces], axis=1), weights, declared)


def causal_data(built: Designs, key: str | None, *, weighted: bool = True) -> CausalData:
    """The data of one declaration (``None``: no replicates, as UW and the A31m diagnostic need none)."""
    kwargs: dict[str, Any] = {}
    replicates = None
    if key is not None:
        replicates, kwargs = built.declared[key]
    if built.weights == "wps":
        kwargs["weights_estimated"] = True
    return CausalData.from_frame(
        built.frame,
        outcome="Y",
        treatment="A",
        covariates=list(laws.COVARIATES),
        weights=built.weights if weighted else None,
        replicates=replicates,
        **kwargs,
    )


def replicates_of(built: Designs, key: str) -> ReplicateWeights:
    """The resolved design of one declaration of a draw."""
    resolved = causal_data(built, key).replicates
    assert resolved is not None
    return resolved


# --------------------------------------------------------------------------------- rows

#: The columns a property row carries beside :data:`~tests.studies.evidence.properties.REPLICATE_COLUMNS`.
EXTRA_COLUMNS: Final[tuple[str, ...]] = (
    "withheld",
    "trigger",
    "reference_df",
    "failed_refits",
    "covered_normal",
    "band_covered",
    "psus",
)
#: The pilot's timing column: the key's CPU seconds, on its first row.
TIMING_COLUMNS: Final[tuple[str, ...]] = ("cpu_seconds", "part")


def t_critical(df: float) -> float:
    """The two-sided 95% critical value at ``df`` (normal at infinity)."""
    if not math.isfinite(df):
        return float(stats.norm.ppf(1.0 - ALPHA / 2.0))
    return float(stats.t.ppf(1.0 - ALPHA / 2.0, df))


def _row(
    cell: Cell,
    arm: str,
    role: str,
    replicate: int,
    budget: int | None,
    *,
    psi: float,
    se: float,
    df: float,
    trigger: str = "",
    failed_refits: int = 0,
    band_covered: float = math.nan,
) -> dict[str, Any]:
    truth = TRUTHS[TARGET]
    shown = not trigger and math.isfinite(se) and se > 0.0
    half = t_critical(df) * se if shown else math.nan
    normal = t_critical(math.inf) * se if shown else math.nan
    return {
        "property": FAMILY,
        "cell": cell_name(cell.name, arm),
        "role": role,
        "replicate": replicate,
        "n": cell.n,
        "requested_replicates": requested(cell, budget),
        "failed_replicates": 0,
        "truth": truth,
        "estimate": float(psi),
        "std_error": float(se) if shown else math.nan,
        "covered": int(shown and abs(psi - truth) <= half),
        "rejected": int(shown and abs(psi) > half),
        "withheld": int(not shown),
        "trigger": "" if shown else (trigger or "no_standard_error"),
        "reference_df": float(df),
        "failed_refits": int(failed_refits),
        "covered_normal": int(shown and abs(psi - truth) <= normal),
        "band_covered": band_covered,
        "psus": cell.psus,
    }


def _shown(estimate: Any) -> tuple[float, float, str]:
    """The SE, df and withheld trigger of an estimate (an empty trigger when shown)."""
    se = float(estimate.std_error) if estimate.supplies_inference else math.nan
    df = math.inf if estimate.reference_df is None else float(estimate.reference_df)
    trigger = "" if estimate.supplies_inference else str(estimate.inference)
    return se, df, trigger


def _band_covered(estimates: Mapping[str, Any], seed: int) -> float:
    """Whether the t-referenced simultaneous band over (ey0, ey1, ate) covers every truth."""
    items = [estimates[name] for name in BAND_ESTIMANDS]
    if not all(item.supplies_inference for item in items):
        return 0.0
    try:
        bands = simultaneous_bands(
            dict(zip(BAND_ESTIMANDS, items, strict=True)),
            n_replicates=BAND_DRAWS,
            random_state=seed,
            band_scale="identity",
            band_reference="t",
        )
    except Exception:  # pragma: no cover - a refused band is reported as not covering
        return math.nan
    covered = True
    for name in BAND_ESTIMANDS:
        low, high = bands.bands[name]
        covered = covered and low <= TRUTHS[name] <= high
    return float(covered)


def _estimate_row(
    cell: Cell,
    arm: str,
    role: str,
    replicate: int,
    budget: int | None,
    estimates: Mapping[str, Any],
    seed: int,
) -> dict[str, Any]:
    estimate = estimates[TARGET]
    se, df, trigger = _shown(estimate)
    failed = 0
    record = getattr(estimate, "replicate", None)
    if record is not None:
        failed = len(record.failed_replicates)
    band = _band_covered(estimates, seed) if role == POSITIVE else math.nan
    return _row(
        cell,
        arm,
        role,
        replicate,
        budget,
        psi=float(estimate.psi),
        se=se,
        df=df,
        trigger=trigger,
        failed_refits=failed,
        band_covered=band,
    )


def _fit(config: Config, data: CausalData, seed: int, *, refit: bool = False) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return estimator(config, seed, refit=refit).fit(data).single()


def linearized_rows(
    cell: Cell, replicate: int, frame: pd.DataFrame, *, budget: int | None, stream: str
) -> list[dict[str, Any]]:
    """The ``linearized`` part: one fit, then every (L) arm and control off its curves."""
    seed = draw_seed(cell.name, replicate, stream)
    built = build_designs(
        cell, frame, stream_seed(STUDY, stream, cell.name, replicate, "bootstrap")
    )
    result = _fit(cell.config, causal_data(built, cell.primary), seed)
    base = dict(result.estimates)
    rows = []
    for arm, role in part_arms(cell, "linearized"):
        if arm.startswith("linearized") and arm != "linearized_under_misspecification":
            kind = arm_type(arm)
            stamped = (
                base
                if kind == cell.primary
                else replicate_estimates(base, replicates_of(built, kind))
            )
            rows.append(_estimate_row(cell, arm, role, replicate, budget, stamped, seed))
        elif arm == "linearized_under_misspecification":
            rows.append(_estimate_row(cell, arm, role, replicate, budget, base, seed))
        elif arm in ("iid_control", "cluster_ic_witness"):
            estimate = base[TARGET]
            curve = np.asarray(estimate.influence_curve, dtype=float)
            cluster = None if arm == "iid_control" else frame["psu"].to_numpy()
            se = math.sqrt(influence_variance(curve, cluster))
            rows.append(
                _row(
                    cell,
                    arm,
                    role,
                    replicate,
                    budget,
                    psi=float(estimate.psi),
                    se=se,
                    df=float(estimate.reference_df),
                )
            )
        else:  # a mutation: the same curve through a declaration with the wrong constants
            stamped = replicate_estimates(base, replicates_of(built, arm))
            rows.append(_estimate_row(cell, arm, role, replicate, budget, stamped, seed))
    return rows


def refit_rows(
    cell: Cell, replicate: int, frame: pd.DataFrame, part: str, *, budget: int | None, stream: str
) -> list[dict[str, Any]]:
    """One ``refit_<type>`` part: a ``replicate_variance="refit"`` fit on the type's design."""
    seed = draw_seed(cell.name, replicate, stream)
    built = build_designs(
        cell, frame, stream_seed(STUDY, stream, cell.name, replicate, "bootstrap")
    )
    result = _fit(cell.config, causal_data(built, arm_type(part)), seed, refit=True)
    return [_estimate_row(cell, part, POSITIVE, replicate, budget, result.estimates, seed)]


def unweighted_rows(
    cell: Cell, replicate: int, frame: pd.DataFrame, *, budget: int | None, stream: str
) -> list[dict[str, Any]]:
    """UW: the unweighted in-sample fit on its own stream, with its IID interval."""
    seed = draw_seed(cell.name, replicate, stream)
    data = causal_data(Designs(frame, "wt", {}), None, weighted=False)
    result = _fit("UW", data, seed)
    estimate = result.estimates[TARGET]
    se, df, trigger = _shown(estimate)
    return [
        _row(
            cell,
            UNWEIGHTED_ARM,
            CONTROL,
            replicate,
            budget,
            psi=float(estimate.psi),
            se=se,
            df=df,
            trigger=trigger,
        )
    ]


def fit_rows(
    cell: str,
    replicate: int,
    part: str,
    frame: pd.DataFrame,
    *,
    budget: int | None = None,
    stream: str = "property",
) -> list[dict[str, Any]]:
    """Every row one key writes."""
    spec = CELLS[cell]
    if part == "linearized":
        return linearized_rows(spec, replicate, frame, budget=budget, stream=stream)
    if part == "unweighted":
        return unweighted_rows(spec, replicate, frame, budget=budget, stream=stream)
    return refit_rows(spec, replicate, frame, part, budget=budget, stream=stream)


# ------------------------------------------------------------------------------- oracle

#: The oracle Monte Carlo's draws per layout (review B1): no fits, the law's AIPW at the true
#: nuisances read through each replicate type, on the ``"oracle"`` stream.
ORACLE_DRAWS: Final[int] = 160_000
#: The oracle Monte Carlo's chunk: its moments are committed per chunk (design review 2, N2).
ORACLE_CHUNK: Final[int] = 2_000
#: The layouts the oracle Monte Carlo reads: cells that share a layout, weights and design.
LAYOUTS: Final[dict[str, tuple[str, ...]]] = {
    "L15": ("A15", "B15"),
    "L31": ("A31", "B31", "A31m"),
    "L63": ("A63", "B63"),
    "S3": ("S3",),
    "U": ("U",),
    "P": ("P",),
}
#: The (L) rows that equal another (L) row by the linear identity on a cell of two PSUs per
#: declared stratum (review N1): there BRR, Fay and JKn give one variance of a linear curve,
#: so these rows are identities of (L) BRR, published but not separate measurements.
IDENTITY_ARMS: Final[dict[str, str]] = {
    "linearized_fay": "linearized_brr",
    "linearized_jkn": "linearized_brr",
}


def identical_to(cell: Cell, arm: str) -> str | None:
    """The arm an (L) row of ``cell`` equals by the linear identity, or ``None``."""
    twin = IDENTITY_ARMS.get(arm)
    if twin is None or cell.per_stratum != 2 or not cell.design_strata:
        return None
    return twin if twin in cell.arm_names() else None


def sized_arms(cell: Cell) -> tuple[str, ...]:
    """The positives of ``cell`` the sizing counts: every one but the identities."""
    return tuple(arm for arm in cell.arm_names(POSITIVE) if identical_to(cell, arm) is None)


def layout_of(cell: str) -> str:
    """The oracle layout of a cell."""
    for layout, cells in LAYOUTS.items():
        if cell in cells:
            return layout
    raise KeyError(cell)


def layout_types(layout: str) -> tuple[str, ...]:
    """The replicate types the positives of a layout's cells read."""
    return tuple(
        sorted(
            {arm_type(arm) for name in LAYOUTS[layout] for arm in CELLS[name].arm_names(POSITIVE)}
        )
    )


def _templates(cell: Cell, types: tuple[str, ...]) -> dict[str, ReplicateWeights] | None:
    """Each type's resolved design on one draw, when its multipliers do not vary by draw."""
    if cell.post_stratified:
        return None
    frame = draw(cell, draw_seed(cell.name, 0, "oracle-template"))
    built = build_designs(cell, frame, 0)
    return {kind: replicates_of(built, kind) for kind in types}


def oracle_values(
    cell: Cell,
    frame: pd.DataFrame,
    bootstrap_seed: int,
    types: tuple[str, ...],
    templates: Mapping[str, ReplicateWeights] | None = None,
) -> tuple[float, dict[str, float]]:
    """The oracle point and its SE under each replicate type on one draw.

    The oracle is the weighted AIPW at the true nuisances (:func:`laws.oracle_curve`, on the
    weights the cell's data declare), read through each type's design by the package's own
    :func:`~cleverly.inference.replicate.replicate_variance`. With ``templates`` (cells whose
    BRR, Fay, JKn and JK1 multipliers are fixed by the layout), the draw's design reuses the
    template's constants with the draw's own multipliers: the layout's for a fixed type, the
    draw's Rao-Wu multipliers from ``bootstrap_seed`` for the bootstrap.
    """
    psu, stratum = frame["psu"].to_numpy(), frame["st"].to_numpy()
    if templates is None:
        built = build_designs(cell, frame, bootstrap_seed)
        psi, curve = laws.oracle_curve(built.frame, built.frame[built.weights].to_numpy())
        resolved = {kind: replicates_of(built, kind) for kind in types}
    else:
        psi, curve = laws.oracle_curve(frame)
        resolved = {}
        for kind in types:
            template = templates[kind]
            if kind == "bootstrap":
                multipliers = designs.rao_wu(psu, stratum, bootstrap_seed)
                resolved[kind] = replace(template, multipliers=multipliers)
            else:
                resolved[kind] = template
    return psi, {kind: math.sqrt(replicate_variance(curve, rw)) for kind, rw in resolved.items()}


def oracle_draws(layout: str, start: int, stop: int, stream: str = "oracle") -> pd.DataFrame:
    """Draws ``start`` to ``stop`` of a layout's oracle Monte Carlo: the point and each SE."""
    cell = CELLS[LAYOUTS[layout][0]]
    types = layout_types(layout)
    templates = _templates(cell, types)
    reference = None
    out = []
    for index in range(start, stop):
        frame = draw(cell, draw_seed(layout, index, stream))
        if templates is not None:
            design = (frame["psu"].to_numpy(), frame["st"].to_numpy())
            if reference is None:
                reference = design
            # A fixed type's multipliers are the layout's only while every draw's PSU and
            # stratum codes are the template's.
            assert all(np.array_equal(a, b) for a, b in zip(design, reference, strict=True))
        psi, ses = oracle_values(
            cell, frame, stream_seed(STUDY, stream, layout, index, "bootstrap"), types, templates
        )
        out.append(
            {"layout": layout, "draw": index, "psi": psi, **{f"se_{k}": v for k, v in ses.items()}}
        )
    return pd.DataFrame(out)


def ratio_influence(se: np.ndarray, psi: np.ndarray) -> tuple[float, np.ndarray]:
    r"""The SE ratio :math:`\bar s/\mathrm{sd}(\hat\psi)` and its per-draw influence values."""
    m, mu = float(np.mean(se)), float(np.mean(psi))
    sd = float(np.std(psi, ddof=1))
    ratio = m / sd
    influence = (se - m) / sd - ratio * ((psi - mu) ** 2 - sd**2) / (2.0 * sd**2)
    return ratio, influence


def oracle_summary(per_draw: pd.DataFrame) -> pd.DataFrame:
    """Each layout and type's oracle SE ratio, its SE, and its per-draw influence SD."""
    out = []
    for layout, group in per_draw.groupby("layout", sort=True):
        psi = group["psi"].to_numpy()
        for kind in layout_types(str(layout)):
            se = group[f"se_{kind}"].to_numpy()
            ratio, influence = ratio_influence(se, psi)
            spread = float(np.std(influence, ddof=1))
            out.append(
                {
                    "layout": layout,
                    "type": kind,
                    "draws": len(group),
                    "mean_se": float(np.mean(se)),
                    "sd_psi": float(np.std(psi, ddof=1)),
                    "ratio": ratio,
                    "ratio_se": spread / math.sqrt(len(group)),
                    "influence_sd": spread,
                    "kurtosis": float(stats.kurtosis(psi, fisher=False)),
                }
            )
    return pd.DataFrame(out)


def oracle_moments(per_draw: pd.DataFrame, layout: str, start: int) -> dict[str, Any]:
    r"""One oracle chunk's raw moments: enough to rebuild :func:`oracle_summary` exactly.

    The sums are of :math:`\psi^k` (k = 1 to 4) and, per type, of :math:`s`, :math:`s^2`,
    :math:`s\psi` and :math:`s\psi^2`, with :math:`s` the draw's oracle SE.
    """
    psi = per_draw["psi"].to_numpy(dtype=float)
    out: dict[str, Any] = {"layout": layout, "start": start, "draws": len(psi)}
    for k in range(1, 5):
        out[f"psi{k}"] = float(np.sum(psi**k))
    for kind in layout_types(layout):
        se = per_draw[f"se_{kind}"].to_numpy(dtype=float)
        out[f"{kind}_se"] = float(np.sum(se))
        out[f"{kind}_se2"] = float(np.sum(se**2))
        out[f"{kind}_se_psi"] = float(np.sum(se * psi))
        out[f"{kind}_se_psi2"] = float(np.sum(se * psi**2))
    return out


def summary_from_moments(moments: pd.DataFrame) -> pd.DataFrame:
    r""":func:`oracle_summary` rebuilt from the chunks' raw moments (:func:`oracle_moments`).

    With :math:`N` draws, :math:`\mu` and :math:`s^2` the mean and unbiased variance of
    :math:`\psi`, :math:`m` the mean SE and :math:`r = m/s`, the ratio's influence value is
    :math:`(s_i - m)/s - r\,((\psi_i - \mu)^2 - s^2)/(2 s^2)`; its variance needs moments of
    :math:`\psi` up to the fourth and the SE's cross moments with :math:`\psi` and
    :math:`\psi^2`.
    """
    out = []
    for layout, group in moments.groupby("layout", sort=True):
        n = float(group["draws"].sum())
        s1, s2, s3, s4 = (float(group[f"psi{k}"].sum()) for k in range(1, 5))
        mu = s1 / n
        centred2 = s2 - n * mu**2
        centred4 = s4 - 4 * mu * s3 + 6 * mu**2 * s2 - 4 * mu**3 * s1 + n * mu**4
        var = centred2 / (n - 1.0)
        sd = math.sqrt(var)
        kurt = (centred4 / n) / (centred2 / n) ** 2
        for kind in layout_types(str(layout)):
            t1 = float(group[f"{kind}_se"].sum())
            t2 = float(group[f"{kind}_se2"].sum())
            t_psi = float(group[f"{kind}_se_psi"].sum())
            t_psi2 = float(group[f"{kind}_se_psi2"].sum())
            m = t1 / n
            ratio = m / sd
            sum_a2 = t2 - n * m**2
            sum_se_c2 = t_psi2 - 2 * mu * t_psi + mu**2 * t1
            sum_ab = sum_se_c2 - m * centred2
            sum_b2 = centred4 - 2 * var * centred2 + n * var**2
            coef = ratio / (2.0 * var)
            sum_if2 = sum_a2 / var - 2.0 * coef / sd * sum_ab + coef**2 * sum_b2
            mean_if = ratio / (2.0 * n)
            spread = math.sqrt(max(sum_if2 - n * mean_if**2, 0.0) / (n - 1.0))
            out.append(
                {
                    "layout": layout,
                    "type": kind,
                    "draws": int(n),
                    "mean_se": m,
                    "sd_psi": sd,
                    "ratio": ratio,
                    "ratio_se": spread / math.sqrt(n),
                    "influence_sd": spread,
                    "kurtosis": kurt,
                }
            )
    return pd.DataFrame(out)


# ------------------------------------------------------------------------------- sizing


#: The SE-ratio centres the declaration's R and budget read before the pilot, which replaces
#: them with its plug-in centres. Measured: the design review's paired probes on this law (the
#: oracle Monte Carlo's ratio times each arm's paired fit factors; A15 on 560 draws, A31 on
#: 300, A31m on 840, B15 on 160), with an (R) arm's point variance read off its cell's (L)
#: draws, since (R) and (L) share the point. Assumed, and marked so: the cells and arms the
#: probes did not fit, at the oracle ratio of their layout less a fit allowance.
PLANNED_CENTRES: Final[dict[str, dict[str, float]]] = {
    "A15": {
        "linearized_brr": 0.957,
        "linearized_fay": 0.957,
        "linearized_jkn": 0.957,
        "linearized_bootstrap": 0.952,
        "refit_brr": 0.978,
        "refit_fay": 0.966,
        "refit_jkn": 0.966,
    },
    "A31": {
        "linearized_brr": 0.980,
        "linearized_fay": 0.980,
        "linearized_jkn": 0.980,
        "linearized_bootstrap": 0.980,
        "refit_brr": 0.986,
        "refit_fay": 0.974,  # assumed: A15's (R) Fay and JKn sit 0.012 below its (R) BRR
        "refit_jkn": 0.974,  # assumed
    },
    # assumed: the L = 63 oracle ratio, 0.987, less 0.002
    "A63": dict.fromkeys((*LINEARIZED, *REFIT), 0.985),
    "A31m": {
        "refit_brr": 0.974,
        "refit_fay": 0.952,  # assumed: at (R) JKn's, the lower of the two probed
        "refit_jkn": 0.952,
    },
    "B15": {
        "linearized_brr": 0.991,
        "linearized_fay": 0.991,
        "linearized_jkn": 0.991,
        "linearized_bootstrap": 0.986,
    },
    "B31": dict.fromkeys(LINEARIZED, 0.980),  # assumed: the L = 31 oracle ratio less 0.005
    "B63": dict.fromkeys(LINEARIZED, 0.985),  # assumed
    "S3": dict.fromkeys(("linearized_jkn", "linearized_bootstrap"), 0.970),  # assumed
    "U": dict.fromkeys(("linearized_jk1", "linearized_bootstrap"), 0.975),  # assumed
    "P": {"linearized_brr": 0.975},  # assumed
}
#: The SE of each cell's planned centre at the extended pilot (:data:`PILOT_PLAN`), from design
#: review 2's Q3 scaled to the plan's draws: an A cell's variance factor off its shared-point
#: (L) draws, each arm's SE factor off its own, and every layout's oracle off 160,000 draws.
PLANNED_CENTRE_SES: Final[dict[str, float]] = {
    "A15": 0.004,
    "A31": 0.004,
    "A63": 0.004,
    "A31m": 0.004,
    "B15": 0.006,
    "B31": 0.006,
    "B63": 0.006,
    "S3": 0.006,
    "U": 0.006,
    "P": 0.006,
}


def planned_centre_ses() -> dict[str, dict[str, float]]:
    """:data:`PLANNED_CENTRE_SES` for every planned arm of its cell."""
    return {
        name: dict.fromkeys(arms, PLANNED_CENTRE_SES[name])
        for name, arms in PLANNED_CENTRES.items()
    }


#: The declared fit allowance of each arm class (design review 2, S1), fixed before the pilot:
#: the largest departure of an arm's fit factor, ``se_factor / sqrt(var_factor)``, from 1 that
#: the declaration reads as the estimator's finite-sample property rather than a defect.
#: Sources, all from the paired probes of design reviews 1 and 2 on this law, with their SEs
#: (design review 3, N1). Each allowance sits within about one probe SE of its largest source,
#: so it is an empirical margin, not a bound that theory gives:
#:
#: * ``in_sample`` (configs A on A15, A31, A63, (L) and (R)): A15 (L) 0.984 and (L) bootstrap
#:   0.979 +/- 0.007, read as in-sample residual shrinkage at 30 PSUs (B15's cross-fit reads
#:   1.015); (R) 0.99 to 1.01. Allowance 0.025, 0.004 past the bootstrap's probe.
#: * ``misspecified_refit`` (A31m (R)): (R) BRR 0.990 and (R) JKn 0.966 +/- 0.012; (R) Fay was
#:   not probed and is assumed at (R) JKn's. That the delete-one refits of JKn recover less of
#:   the misspecified outcome's added point variance (1.089 of the oracle's) than BRR's
#:   half-sample refits is a hypothesis, not a derivation, so an A31m (R) JKn row near 0.96 is
#:   not a theory-backed property. Allowance 0.04, 0.006 past the JKn probe.
#: * ``cross_fit`` (config B on B15 to B63, S3, U, P): B15 (L) 1.015 and its bootstrap 1.010,
#:   with no departure to diagnose; S3, U and P were not probed, and the allowance is asserted
#:   for them. Allowance 0.025.
FIT_ALLOWANCES: Final[dict[str, float]] = {
    "in_sample": 0.025,
    "misspecified_refit": 0.04,
    "cross_fit": 0.025,
}


def arm_class(cell: Cell, arm: str) -> str:
    """The fit-allowance class of a gated positive arm."""
    del arm
    if cell.config == "A_mis":
        return "misspecified_refit"
    return "in_sample" if cell.config == "A" else "cross_fit"


def c4(nu: float) -> float:
    r""":math:`c_4(\nu)`, the mean of a calibrated SE over the SD at :math:`\nu` df."""
    if not math.isfinite(nu):
        return 1.0
    return float(math.sqrt(2.0 / nu) * math.exp(gammaln((nu + 1.0) / 2.0) - gammaln(nu / 2.0)))


def se_ratio_sd(replicates: int, nu: float, kurtosis: float, *, bootstrap: bool) -> float:
    """The SD of a calibrated arm's SE ratio at ``replicates`` (plan rev 6 section 5.1)."""
    mc = 1.0 / (2.0 * designs.BOOTSTRAP_REPLICATES) if bootstrap else 0.0
    return math.sqrt(((kurtosis - 1.0) / 4.0 + 1.0 / (2.0 * nu) + mc) / replicates)


def g0_pass_at(centre: float, sd: float, centre_se: float = 0.0) -> float:
    r"""G0's predictive pass: its 99% interval inside the band, at a centre known to ``centre_se``.

    The run's interval has half-width :math:`h = z_{0.995}\,sd`; its point is centred at the
    true ratio, which the pilot knows as ``centre`` with SE ``centre_se``, so the point's
    predictive SD is :math:`\tau = \sqrt{sd^2 + se_c^2}` (design review 2, B1).
    """
    low, high = Margins().calibration_se_ratio
    half = stats.norm.ppf(0.995) * sd
    tau = math.hypot(sd, centre_se)
    return float(
        stats.norm.cdf((high - half - centre) / tau) - stats.norm.cdf((low + half - centre) / tau)
    )


def g0_pass(
    replicates: int, nu: float, kurtosis: float, *, bootstrap: bool, centre: float | None = None
) -> float:
    """G0's pass chance at the formula SD; ``centre`` defaults to :func:`c4` at ``nu``."""
    sd = se_ratio_sd(replicates, nu, kurtosis, bootstrap=bootstrap)
    return g0_pass_at(c4(nu) if centre is None else centre, sd)


def arm_sd(
    cell: Cell, arm: str, replicates: int, kurtosis: float, influence_sd: float = math.nan
) -> float:
    """An arm's SE-ratio SD at ``replicates``: the larger of the formula's and the oracle's.

    The formula understates the replicate variance's dispersion under this law's heavy PSU
    totals but overstates the ratio's, since the SE and the error are correlated (review N4);
    the oracle Monte Carlo's influence SD measures the ratio's directly. The larger is kept.
    """
    nu = declared_df(cell, arm)
    formula = se_ratio_sd(replicates, nu, kurtosis, bootstrap=arm_type(arm) == "bootstrap")
    if not math.isfinite(influence_sd):
        return formula
    return max(formula, influence_sd / math.sqrt(replicates))


def cell_pass(
    cell: Cell,
    replicates: int,
    centres: Mapping[str, float],
    kurtosis: float = 3.5,
    influence_sds: Mapping[str, float] | None = None,
    centre_ses: Mapping[str, float] | None = None,
    skip: Collection[str] = (),
) -> float:
    """A gated cell's predictive G0 pass: the product over its counted arms at their centres.

    An arm in ``skip`` (``cell__arm``, reporting-only) has no band gate and does not enter it.

    The arms share draws, so the product is a lower bound on the joint pass.
    """
    product = 1.0
    for arm in sized_arms(cell):
        if cell_name(cell.name, arm) in skip:
            continue
        product *= arm_pass(cell, arm, replicates, centres, kurtosis, influence_sds, centre_ses)
    return product


def arm_pass(
    cell: Cell,
    arm: str,
    replicates: int,
    centres: Mapping[str, float],
    kurtosis: float = 3.5,
    influence_sds: Mapping[str, float] | None = None,
    centre_ses: Mapping[str, float] | None = None,
) -> float:
    """One counted arm's predictive G0 pass at its centre."""
    spread = math.nan if influence_sds is None else influence_sds.get(arm, math.nan)
    se_c = 0.0 if centre_ses is None else centre_ses.get(arm, 0.0)
    return g0_pass_at(centres[arm], arm_sd(cell, arm, replicates, kurtosis, spread), se_c)


def reporting_only_arms(
    names: Collection[str],
    replicates: Mapping[str, int],
    centres: Mapping[str, Mapping[str, float]],
    kurtosis: Mapping[str, float] | float = 3.5,
    influence_sds: Mapping[str, Mapping[str, float]] | None = None,
    centre_ses: Mapping[str, Mapping[str, float]] | None = None,
) -> dict[str, float]:
    """The reporting-only positives of the fallback cells ``names``, with their designed pass.

    Per arm (design review 5, S1): a counted arm whose own pass is below
    :data:`POWER_FALLBACK_FLOOR`, and the identity rows of that arm. A well-powered arm of the
    same cell keeps its G0 gate.
    """
    out: dict[str, float] = {}
    for name in names:
        cell = CELLS[name]
        for arm in sized_arms(cell):
            designed = arm_pass(
                cell,
                arm,
                replicates[name],
                centres[name],
                _kurtosis_of(kurtosis, name),
                _of(influence_sds, name),
                _of(centre_ses, name),
            )
            if designed >= POWER_FALLBACK_FLOOR:
                continue
            for other in cell.arm_names(POSITIVE):
                if other == arm or identical_to(cell, other) == arm:
                    out[cell_name(name, other)] = designed
    return out


def _kurtosis_of(kurtosis: Mapping[str, float] | float, name: str) -> float:
    return float(kurtosis) if isinstance(kurtosis, (int, float)) else float(kurtosis[name])


def _of(table: Mapping[str, Mapping[str, float]] | None, name: str) -> Mapping[str, float] | None:
    return None if table is None else table.get(name)


def family_false_red(
    replicates: Mapping[str, int],
    centres: Mapping[str, Mapping[str, float]],
    kurtosis: Mapping[str, float] | float = 3.5,
    influence_sds: Mapping[str, Mapping[str, float]] | None = None,
    centre_ses: Mapping[str, Mapping[str, float]] | None = None,
    reporting_only: Collection[str] = (),
) -> float:
    """The predictive chance a correct estimator turns at least one gated cell red on G0.

    An arm in ``reporting_only`` (``cell__arm``) has no band gate and does not enter it.
    """
    product = 1.0
    for name in GATED_CELLS:
        product *= cell_pass(
            CELLS[name],
            replicates[name],
            centres[name],
            _kurtosis_of(kurtosis, name),
            _of(influence_sds, name),
            _of(centre_ses, name),
            skip=reporting_only,
        )
    return 1.0 - product


def size_cells(
    centres: Mapping[str, Mapping[str, float]],
    kurtosis: Mapping[str, float] | float = 3.5,
    influence_sds: Mapping[str, Mapping[str, float]] | None = None,
    centre_ses: Mapping[str, Mapping[str, float]] | None = None,
) -> dict[str, int]:
    """Each gated cell's R: the declared sizing rule (review B1; design review 2, B1 and S3).

    From :data:`PROPERTY_REPLICATES` by :data:`R_STEP` until the cell's predictive G0 pass
    reaches :data:`CELL_TARGET`; then, while the family's predictive false-red chance exceeds
    :data:`FAMILY_FALSE_RED_CEILING`, the cell whose :data:`R_STEP` buys the most log pass per
    CPU second (:func:`draw_seconds`) by :data:`R_STEP`. No count passes :data:`R_CAP`, and the
    family step takes no step that would carry its cell's shard past
    :data:`ONE_RUNNER_WORK_CEILING` (design review 3). A cell held at the cap below its target
    cannot be sized (:func:`unsized_cells`), and the family step does not run; the pilot routes
    it (:data:`PILOT_ROUTE`).
    """

    def passing(name: str, r: int) -> float:
        return cell_pass(
            CELLS[name],
            r,
            centres[name],
            _kurtosis_of(kurtosis, name),
            _of(influence_sds, name),
            _of(centre_ses, name),
        )

    sized: dict[str, int] = {}
    for name in GATED_CELLS:
        r = PROPERTY_REPLICATES
        while r < R_CAP and passing(name, r) < CELL_TARGET:
            r += R_STEP
        sized[name] = r
    if any(passing(name, sized[name]) < CELL_TARGET for name in GATED_CELLS):
        return sized
    while (
        family_false_red(sized, centres, kurtosis, influence_sds, centre_ses)
        > FAMILY_FALSE_RED_CEILING
    ):
        # The step that buys the most log pass per CPU second of its cell's draws.
        gains = {
            name: (
                math.log(passing(name, sized[name] + R_STEP)) - math.log(passing(name, sized[name]))
            )
            / draw_seconds(name)
            for name in GATED_CELLS
            if sized[name] < R_CAP
            and shard_work(sized, SHARD_PLAN[name]) + draw_seconds(name) * R_STEP / 3600.0
            <= ONE_RUNNER_WORK_CEILING
        }
        best = max(gains, key=lambda name: gains[name]) if gains else None
        if best is None or gains[best] <= 0.0:
            break  # the ceiling cannot be met: :func:`unsized_cells` reports it
        sized[best] += R_STEP
    return sized


def draw_seconds(name: str, seconds: Mapping[str, float] | None = None) -> float:
    """One draw's measured CPU seconds over every part of a cell."""
    table = FIT_SECONDS if seconds is None else seconds
    return sum(table[f"{name}/{part}"] for part in parts(CELLS[name]))


def shard_cells(index: int) -> tuple[str, ...]:
    """The cells of shard ``index`` of :data:`SHARDS`, in :data:`CELLS` order."""
    if not 1 <= index <= SHARDS:
        raise ValueError(f"shard {index}/{SHARDS} is not one of 1/{SHARDS} to {SHARDS}/{SHARDS}")
    return tuple(name for name in CELLS if SHARD_PLAN[name] == index)


def shard_work(
    sized: Mapping[str, int], index: int, seconds: Mapping[str, float] | None = None
) -> float:
    """Shard ``index``'s property work in CPU-hours, its gated cells at ``sized``."""
    return (
        sum(
            draw_seconds(name, seconds) * (sized[name] if name in sized else CELLS[name].replicates)
            for name in shard_cells(index)
        )
        / 3600.0
    )


def unsized_cells(
    sized: Mapping[str, int],
    centres: Mapping[str, Mapping[str, float]],
    kurtosis: Mapping[str, float] | float = 3.5,
    influence_sds: Mapping[str, Mapping[str, float]] | None = None,
    centre_ses: Mapping[str, Mapping[str, float]] | None = None,
) -> tuple[str, ...]:
    """The cells the sizing could not meet its rule for: below target, or the family over.

    When the family's ceiling is missed, every cell below the ceiling's per-cell share is named.
    """
    passes = {
        name: cell_pass(
            CELLS[name],
            sized[name],
            centres[name],
            _kurtosis_of(kurtosis, name),
            _of(influence_sds, name),
            _of(centre_ses, name),
        )
        for name in GATED_CELLS
    }
    low = tuple(name for name in GATED_CELLS if passes[name] < CELL_TARGET)
    if low:
        return low
    if family_false_red(sized, centres, kurtosis, influence_sds, centre_ses) <= (
        FAMILY_FALSE_RED_CEILING
    ):
        return ()
    share = (1.0 - FAMILY_FALSE_RED_CEILING) ** (1.0 / len(GATED_CELLS))
    return tuple(name for name in GATED_CELLS if passes[name] < share)


def g1_pass(replicates: int, coverage: float, withheld_share: float = 0.0) -> float:
    """The chance G1's exact 99% lower end clears 0.90 at an all-draw coverage."""
    rate = coverage * (1.0 - withheld_share)
    hits = np.arange(replicates + 1)
    # The exact two-sided 99% interval's lower end, as ``clopper_pearson`` computes it.
    lower = beta_quantile(0.005, hits, replicates - hits + 1)
    lower[0] = 0.0
    floor = Margins().coverage_floor
    return float(stats.binom.pmf(hits, replicates, rate)[lower >= floor].sum())


def withheld_allowance(draws: int, rate: float = WITHHELD_RATE) -> int:
    """The most pilot draws with a withheld refit an (R) type may show and stay a positive."""
    return int(stats.binom.ppf(0.99, draws, rate))


# --------------------------------------------------------------------------- red reading

#: The reading of a red row, declared before any run (plan rev 6 section 5.1, review F15;
#: design reviews 1 and 2, S1 and B1). An arm's *reference* is the oracle Monte Carlo's SE
#: ratio for its layout and type (``pilot-oracle.csv``), with its class's fit allowance
#: :math:`a` (:data:`FIT_ALLOWANCES`), declared before the pilot. The reference holds no fit of
#: the arm itself, so a defect of the arm cannot move it.
RED_READING: Final[dict[str, str]] = {
    "g0": (
        "a red G0 row is a finite-sample red only when the 99% interval of its SE ratio meets "
        "[oracle (1 - a), oracle (1 + a)], with oracle the layout and type's oracle ratio and a "
        "its arm class's declared fit allowance, the upper end of its exact coverage interval "
        "is at or above 0.95, and the diagnosis finds no defect; it then goes to reporting with "
        "an owner row in the roadmap's Red-cell owners table"
    ),
    "power_fallback": (
        "a red G0 row of a cell the pilot routed to power_fallback (pilot-sizing.csv) that is a "
        "finite-sample red by the g0 clause (its SE-ratio interval meets [oracle (1 - a), "
        "oracle (1 + a)], its exact coverage interval's upper end is at or above 0.95, and its "
        "diagnosis finds no defect) is a power-shortfall red: it goes to reporting with its "
        "designed predictive pass stated and is not a defect suspect; an interval wholly above "
        "or below that band stays a defect suspect, and the df_floor clause reads the row as "
        "it reads any other"
    ),
    "reporting_only": (
        "a reporting-only positive (G0_REPORTING_ONLY) is red, and a defect suspect, when its "
        "SE-ratio interval lies wholly outside [oracle (1 - a), oracle (1 + a)] or wholly "
        "outside [0.93, 1.07] (g0_defect), or when G1 or G2 fails; an interval that is not "
        "inside the band but meets both is reported with its designed pass, and the df_floor "
        "clause reads the row's intervals as it reads any other"
    ),
    "df_floor": (
        "a red df-15 row that is a calibration failure (its SE-ratio interval wholly below 0.93, "
        "or wholly below the reference's lower 99% bound oracle (1 - a) - 2.576 se_oracle, or "
        "the lower end of its exact coverage interval below 0.90), with green df-31 and df-63 "
        "rows of the same arm, sets REPLICATE_DF_FLOOR to 31, a declared outcome with no rerun; "
        "no green row, and no red df-15 row that is not a calibration failure, moves the floor"
    ),
    "refit": (
        "a red (R) arm with green (L) arms on the same cell, and no defect found, withdraws "
        "that type's (R) row and keeps the route experimental for it"
    ),
    "refit_misspecified": (
        "a red (R) arm on A31m, which has no (L) positive, with green (L) arms on A31 (the same "
        "layout under the correct outcome) and no defect found, withdraws that type's (R) row "
        "under a misspecified outcome and keeps the route experimental for it there"
    ),
    "control": "a red control, or any other red row, is a defect suspect",
    "fixed": (
        "no margin, sample size, replicate count, law, lever, learner, fold count, seed, "
        "allowance or reference moves after a verdict is seen"
    ),
}


def committed_oracle() -> dict[tuple[str, str], tuple[float, float]]:
    """The committed oracle ratio and its SE per layout and type, empty before the pilot."""
    path = STUDY.artifacts / "pilot-oracle.csv"
    if not path.exists():
        return {}
    table = pd.read_csv(path)
    return {
        (str(row["layout"]), str(row["type"])): (float(row["ratio"]), float(row["ratio_se"]))
        for _, row in table.iterrows()
    }


def reference_of(
    name: str, arm: str, oracle: Mapping[tuple[str, str], tuple[float, float]] | None = None
) -> tuple[float, float, float]:
    """A gated positive's reference: the oracle ratio, its SE and the arm's fit allowance."""
    table = committed_oracle() if oracle is None else oracle
    cell = CELLS[name]
    ratio, se = table.get((layout_of(name), arm_type(arm)), (math.nan, math.nan))
    return ratio, se, FIT_ALLOWANCES[arm_class(cell, arm)]


def finite_sample_red(row: Mapping[str, Any], oracle: float, allowance: float) -> bool:
    """Whether a red G0 row meets the declared reading's two measurable clauses.

    The third clause, a diagnosis that finds no defect, is the row thread's.
    """
    low, high = float(row["se_ratio_ci_lower"]), float(row["se_ratio_ci_upper"])
    meets = high >= oracle * (1.0 - allowance) and low <= oracle * (1.0 + allowance)
    return bool(meets and float(row["coverage_ci_upper"]) >= 1.0 - ALPHA)


def power_shortfall_red(
    row: Mapping[str, Any], status: str, oracle: float, allowance: float
) -> bool:
    """Whether a red G0 row meets the power_fallback clause's measurable conditions.

    Its cell's pilot status is ``power_fallback`` and it is a :func:`finite_sample_red`: the
    status adds the statement of the designed pass, never a looser interval (design review 4).
    The clause's diagnosis that finds no defect is the row thread's.
    """
    return bool(
        status == "power_fallback"
        and not bool(row["passed"])
        and finite_sample_red(row, oracle, allowance)
    )


def g0_defect(row: Mapping[str, Any], oracle: float, allowance: float) -> bool:
    """Whether a row's SE-ratio interval lies wholly outside the allowance band or the G0 band.

    The defect clause that a reporting-only positive keeps as its gate (design review 5, S1).
    An unknown oracle (``nan``) reads the G0 band alone.
    """
    low, high = float(row["se_ratio_ci_lower"]), float(row["se_ratio_ci_upper"])
    band_low, band_high = Margins().calibration_se_ratio
    return bool(
        high < oracle * (1.0 - allowance)
        or low > oracle * (1.0 + allowance)
        or high < band_low
        or low > band_high
    )


def calibration_failure(
    row: Mapping[str, Any], oracle: float, allowance: float, oracle_se: float
) -> bool:
    """Whether a row fails calibration in the df-floor clause's sense, not G0's power.

    It reads the row's intervals, never its verdict (design review 5, S1), so a reporting-only
    or a fallback row is read as any other; each condition lies beyond a shortfall inside the
    allowance. A row whose interval lies inside the G0 band with G1's coverage is never one: the
    guard states it, rather than leaving it to ``R_CAP`` keeping the interval wider than the gap
    between 0.93 and the reference's lower bound (design review 6, N1).
    """
    low, high = float(row["se_ratio_ci_lower"]), float(row["se_ratio_ci_upper"])
    band_low, band_high = Margins().calibration_se_ratio
    if (
        band_low <= low
        and high <= band_high
        and float(row["coverage_ci_lower"]) >= Margins().coverage_floor
    ):
        return False
    lower_bound = oracle * (1.0 - allowance) - stats.norm.ppf(0.995) * oracle_se
    return bool(
        high < band_low
        or high < lower_bound
        or float(row["coverage_ci_lower"]) < Margins().coverage_floor
    )


# ---------------------------------------------------------------------------- record

#: Measured CPU seconds per key, ``cell/part``: the mean of the smoke's two draws per cell
#: (``--draws 2 --stream smoke``, four single-threaded jobs on a 4-vCPU cloud machine,
#: 2026-11-29). The ``linearized`` part includes its band's Gaussian draws. On 2026-11-30 the
#: config-B parts were timed again on the same machine, against the package's default library:
#: 0.70 to 7.3 s with this ensemble, 10.1 to 37.9 s with the default library.
FIT_SECONDS: Final[dict[str, float]] = {
    "A15/linearized": 0.35,
    "A15/refit_brr": 0.24,
    "A15/refit_fay": 0.22,
    "A15/refit_jkn": 0.38,
    "A31/linearized": 0.62,
    "A31/refit_brr": 0.47,
    "A31/refit_fay": 0.43,
    "A31/refit_jkn": 0.86,
    "A63/linearized": 0.91,
    "A63/refit_brr": 1.07,
    "A63/refit_fay": 1.02,
    "A63/refit_jkn": 2.23,
    "A31m/linearized": 0.04,
    "A31m/refit_brr": 0.42,
    "A31m/refit_fay": 0.42,
    "A31m/refit_jkn": 0.84,
    "B15/linearized": 0.75,
    "B31/linearized": 2.38,
    "B63/linearized": 3.89,
    "S3/linearized": 0.96,
    "U/linearized": 1.88,
    "P/linearized": 1.74,
    "R0/linearized": 7.52,
    "UW/unweighted": 0.05,
}
#: The budget's margin over the measured work.
BUDGET_MARGIN: Final[float] = 1.25
#: Measured CPU seconds per oracle draw by layout (100 draws each, single-threaded, the same
#: machine as :data:`FIT_SECONDS`, 2026-11-29).
ORACLE_SECONDS: Final[dict[str, float]] = {
    "L15": 0.0046,
    "L31": 0.0078,
    "L63": 0.0325,
    "S3": 0.0084,
    "U": 0.0036,
    "P": 0.0198,
}


def run_cpu_hours(seconds: Mapping[str, float] = FIT_SECONDS) -> float:
    """The declared run's measured work in CPU-hours: the property phase and the primary.

    The primary fits the ``A31/linearized`` part's single fit, counted at that part's cost.
    """
    work = 0.0
    for name, cell in CELLS.items():
        for part in parts(cell):
            work += seconds[f"{name}/{part}"] * cell.replicates
    work += seconds["A31/linearized"] * PRIMARY_REPLICATES
    return work / 3600.0


def budget_cpu_hours(seconds: Mapping[str, float] = FIT_SECONDS) -> float:
    """The declared run's budget: :func:`run_cpu_hours` with :data:`BUDGET_MARGIN`."""
    return BUDGET_MARGIN * run_cpu_hours(seconds)


def pilot_count(name: str, part: str, base: int = PILOT_DRAWS) -> int:
    """A part's planned pilot draws: :data:`PILOT_PLAN` scaled by ``base`` over the declared base.

    A cell's count never exceeds its declared replication count.
    """
    planned = PILOT_PLAN.get(name, {}).get(part, PILOT_DRAWS)
    count = max(base, math.ceil(planned * base / PILOT_DRAWS))
    return min(count, CELLS[name].replicates) if not CELLS[name].gated else count


def pilot_cpu_hours(
    seconds: Mapping[str, float] = FIT_SECONDS, oracle: Mapping[str, float] = ORACLE_SECONDS
) -> float:
    """The pilot's budget: its fits at :func:`pilot_count`, the oracle Monte Carlo and the
    pilot rows' own oracle values, with :data:`BUDGET_MARGIN`."""
    work = 0.0
    for name, cell in CELLS.items():
        for part in parts(cell):
            count = pilot_count(name, part)
            work += seconds[f"{name}/{part}"] * count
            if cell.gated:
                work += oracle[layout_of(name)] * count
    work += sum(oracle[layout] for layout in LAYOUTS) * ORACLE_DRAWS
    return BUDGET_MARGIN * work / 3600.0


STUDY = StudyRecord(
    name="Survey replicate-weight variances of the point TMLE",
    slug=SLUG,
    artifacts=ROOT / "tests" / "canonical" / "replicate_weight_tmle",
    document="docs/technical-reference/method-evidence/replicate-weight-tmle.md",
    anchor="survey-replicate-weight-variances-of-the-point-tmle",
    scenarios={PRIMARY_SCENARIO: PRIMARY_ESTIMANDS},
    replicates=PRIMARY_REPLICATES,
    n=CELLS["A31"].n,
    seed=SEED,
    resampling_seed=RESAMPLING_SEED,
    margins=Margins(),
    implementation=IMPLEMENTATION,
    reference=None,
    calibration_efficiency_ratio=False,
    failure_bound={IMPLEMENTATION: FAILURE_BOUND},
    modules=(
        "tests/studies/replicate_weight_tmle.py",
        "tests/studies/replicate_weight_tmle_properties.py",
        "tests/studies/replicate_weight_laws.py",
        "tests/studies/replicate_weight_designs.py",
        "tests/studies/point_study_helpers.py",
        "src/cleverly/data/replicates.py",
        "src/cleverly/inference/replicate.py",
        "src/cleverly/inference/cluster.py",
        "src/cleverly/inference/multiplier.py",
        "src/cleverly/estimators/tmle.py",
        "tests/studies/evidence/inference.py",
        "tests/studies/evidence/properties.py",
        "tests/studies/evidence/property_verdicts.py",
        "tests/studies/evidence/schema.py",
        "tests/studies/evidence/seeds.py",
    ),
    runner_module="tests.studies.replicate_weight_tmle",
    properties_module="tests.studies.replicate_weight_tmle_properties",
    property_cells={
        FAMILY: tuple(
            cell_name(cell.name, arm) for cell in CELLS.values() for arm in cell.arm_names()
        )
    },
    publication_policy="gated",
)


def pilot_file_hashes() -> dict[str, str]:
    """The SHA-256 of each committed pilot file (``pilot-*``), empty before the pilot.

    The manifest records them through :data:`CONFIGURATION` (design review 3, N4), so a later
    rewrite of the pilot that sized a declared run shows against that run's manifest.
    """
    return {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(STUDY.artifacts.glob("pilot-*"))
    }


CONFIGURATION: Final[dict[str, Any]] = {
    "estimator": "TMLE",
    "law": {
        "levers": {
            "alpha": laws.LEVERS.alpha,
            "sigma_c": laws.LEVERS.sigma_c,
            "gamma": laws.LEVERS.gamma,
        },
        "beta": laws.LEVERS.beta,
        "tau0": laws.LEVERS.tau0,
        "units_per_psu": laws.UNITS,
        "sampled_per_psu": laws.SAMPLED,
        "q_bound": laws.Q_BOUND,
    },
    "configurations": {
        "A": "in sample; the correctly specified linear outcome regression per arm and "
        "logistic treatment model",
        "A_mis": "A with the outcome regression omitting W1 (a declared parametric model)",
        "B": "cross-fitted, n_folds=5 reduced to min(5, n_h) within strata; a fixed ensemble "
        "that the arm does not certify; q_bounds=(-B, B)",
        "UW": "A without weights or replicates",
    },
    "cells": {
        name: {
            "layout": cell.layout,
            "strata": cell.strata,
            "psus_per_stratum": cell.per_stratum,
            "n": cell.n,
            "design_df": cell.design_df,
            "config": cell.config,
            "folds": cell.folds if cell.config == "B" else None,
            "arms": dict(cell.arms),
            "replicates": cell.replicates,
            "strata_declared": cell.design_strata,
            "post_stratified": cell.post_stratified,
        }
        for name, cell in CELLS.items()
    },
    "controls": {name: list(rule) for name, rule in CONTROLS.items()},
    "fay_rho": designs.FAY_RHO,
    "bootstrap_replicates": designs.BOOTSTRAP_REPLICATES,
    "withheld_rate": WITHHELD_RATE,
    "sized_replicates": dict(SIZED_REPLICATES),
    "cell_target": CELL_TARGET,
    "family_false_red_ceiling": FAMILY_FALSE_RED_CEILING,
    "oracle_draws": ORACLE_DRAWS,
    "identities": {
        "rows": dict(IDENTITY_ARMS),
        "where": "cells of two PSUs per declared stratum: A15-A63, B15-B63 (published, not "
        "counted as separate measurements)",
        "arithmetic_witnesses": [
            "fay_with_brr_constants",
            "fay_with_one_minus_rho",
            "jkn_with_jk1_constants",
        ],
        "constant_evidence": "the package's replicate-constant tests (test_replicate_weights "
        "t1 to t4) and this study's closed-form design test, not these rows",
    },
    "pilot_cpu_hours": PILOT_CPU_HOURS,
    "pilot_plan": {name: dict(plan) for name, plan in PILOT_PLAN.items()},
    "pilot_route": dict(PILOT_ROUTE),
    "fit_allowances": dict(FIT_ALLOWANCES),
    "planned_centre_ses": dict(PLANNED_CENTRE_SES),
    "extension_se_tolerance": EXTENSION_SE_TOLERANCE,
    "r_cap": R_CAP,
    "one_runner_work_ceiling": ONE_RUNNER_WORK_CEILING,
    "shards": SHARDS,
    "shard_plan": dict(SHARD_PLAN),
    "power_fallback_passes": dict(POWER_FALLBACK_PASSES),
    "stated_family_false_red": STATED_FAMILY_FALSE_RED,
    "power_fallback_floor": POWER_FALLBACK_FLOOR,
    "g0_reporting_only": dict(G0_REPORTING_ONLY),
    "pilot_files": pilot_file_hashes(),
    "primary_replicates": PRIMARY_REPLICATES,
    "budget_cpu_hours": BUDGET_CPU_HOURS,
    "red_reading": dict(RED_READING),
    "reference": (
        "none at this declaration: the R survey 4.5 comparator of the variance arithmetic is "
        "a later, non-blocking X2 PR, which declares it pending with its runner"
    ),
}


# ----------------------------------------------------------------------------- primary


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """One draw of the primary's A31 layout with its exact truths."""
    del scenario, n
    return laws.draw_stratified(31, 2, seed), {name: TRUTHS[name] for name in PRIMARY_ESTIMANDS}


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def _primary_draw(key: tuple[str, int, int]) -> tuple[pd.DataFrame, dict[str, float]]:
    scenario, replicate, n = key
    return draw_scenario(scenario, n, replicate)


def _primary(
    key: tuple[str, int, int], drawn: tuple[pd.DataFrame, dict[str, float]]
) -> list[dict[str, Any]]:
    scenario, replicate, n = key
    frame, truth = drawn
    built = build_designs(CELLS["A31"], frame, replicate_seed(STUDY, scenario, replicate))
    result = _fit("A", causal_data(built, "BRR"), replicate_seed(STUDY, scenario, replicate))
    return primary_rows(
        result=result,
        truth=truth,
        implementation=IMPLEMENTATION,
        scenario=scenario,
        replicate=replicate,
        estimands=PRIMARY_ESTIMANDS,
        n=n,
    )


def draw_and_fit(*, replicates: int, n: int, n_jobs: int = STUDY_JOBS) -> replication.PhaseResult:
    """Every replication of the primary: (L) BRR on the A31 layout.

    At the declared count it refuses until the pilot is read (review N2), so a declared run
    stops before the primary spends its fits and leaves artifacts; a smoke's other count runs.
    """
    if replicates == PRIMARY_REPLICATES and not PILOT_READ:
        raise RuntimeError(
            f"{SLUG} is declared and not sized: the declared primary waits for the pilot "
            "(PILOT_READ) like the property phase"
        )
    outcomes = replication.fit_primary(
        [(PRIMARY_SCENARIO, replicate, n) for replicate in range(replicates)],
        _primary,
        draw=_primary_draw,
        n_jobs=n_jobs,
        implementation=IMPLEMENTATION,
        rows_at=None,
        seed_of=lambda key: replicate_seed(STUDY, key[0], key[1]),
    )
    estimates = pd.DataFrame([row for rows in outcomes.kept for row in rows])
    return replication.result(outcomes, estimates.loc[:, list(REPLICATE_COLUMNS)])


def truth_table() -> Mapping[str, Mapping[str, float]]:
    """The declared truth of every primary estimand."""
    return {PRIMARY_SCENARIO: {name: TRUTHS[name] for name in PRIMARY_ESTIMANDS}}


PRIMARY_N: Final[int] = CELLS["A31"].n

__all__ = [
    "CELLS",
    "CONFIGURATION",
    "PROPERTY_REPLICATES",
    "RED_READING",
    "STUDY",
    "draw_and_fit",
    "fit_rows",
]
