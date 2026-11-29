r"""Declared evidence for survey replicate-weight variances of the point TMLE (X2 S1).

**Status: declared, not yet run, and not sized.** The record is not registered, and every
replicate fit reads ``experimental`` until the declared run registers it. The property phase
refuses a declared run until the pilot (:mod:`tests.studies.replicate_weight_tmle_pilot`)
is committed and :data:`PILOT_READ` is set (plan rev 6 section 5.1).

The subject is :class:`~cleverly.estimators.TMLE` on a two-stage survey sample
(:mod:`tests.studies.replicate_weight_laws`) declared through
:class:`cleverly.ReplicateDesign`, under the linearized replicate variance (L), the default,
and the refitted one (R), ``replicate_variance="refit"``. The replicate columns are built by
:mod:`tests.studies.replicate_weight_designs`.

**Configurations** (:func:`estimator`).

* **A**: in sample, ``LinearRegression()`` per arm (``outcome_by_arm=True``) and
  ``LogisticRegression(max_iter=1000)``. Both nuisances are correct.
* **A_mis**: as A, with the outcome learner :class:`ColumnSubsetLinear` omitting :math:`W_1`;
  it declares ``cleverly_learner_family = "parametric"``, so (R)'s learner rule admits it.
* **B**: cross-fitted, ``n_folds=5`` with ``strata=`` declared, so the package reduces the
  folds to :math:`V = \min(5, \min_h n_h)` balanced within strata. Outcome learner
  ``SuperLearner([LinearRegression(), HistGradientBoostingRegressor(max_depth=2,
  max_iter=50)])`` per arm, logistic treatment learner, ``q_bounds=(-B, B)`` with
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
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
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
from cleverly.inference.replicate import replicate_estimates
from cleverly.learners import SuperLearner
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

#: Replications per gated cell (plan rev 6 section 5.1), the reporting cell R0 and the bias
#: control UW. Provisional until the pilot: the design test steps the gated count by
#: :data:`R_STEP` from 5,600 to at most :data:`R_CAP` until the pilot's family of ten reaches
#: :data:`FAMILY_TARGET`.
PROPERTY_REPLICATES: Final[int] = 5_600
R0_REPLICATES: Final[int] = 3_200
UW_REPLICATES: Final[int] = 2_000
R_STEP: Final[int] = 400
R_CAP: Final[int] = 8_000
FAMILY_TARGET: Final[float] = 0.95
CELL_TARGET: Final[float] = 0.90
#: The pilot's draws per cell, on the ``"pilot"`` stream.
PILOT_DRAWS: Final[int] = 400
#: Whether the committed pilot has been read into this declaration. A declared run refuses
#: while it is ``False``; the commit that reads the pilot sets the levers, R and this flag.
PILOT_READ: Final[bool] = False
#: The primary: (L) BRR on the A31 layout, its own seeds, 1,000 replications (the project's
#: floor for a primary). The plan names no primary; this is the cheapest gated arm.
PRIMARY_SCENARIO: Final[str] = "a31_linearized_brr"
PRIMARY_REPLICATES: Final[int] = 1_000
PRIMARY_ESTIMANDS: Final[tuple[str, ...]] = ("ey0", "ey1", "ate")

#: The (R) withheld-refit pilot rule (plan rev 6 section 5.1, review N2): an (R) type whose
#: pilot share of draws with at least one withheld refit has a 99% upper end above this, in a
#: cell, is not declared a positive arm there.
WITHHELD_SHARE_CEILING: Final[float] = 0.015
#: The paired controls' thresholds.
IID_CONTROL_CEILING: Final[float] = 0.80
CLUSTER_WITNESS_FLOOR: Final[float] = 1.05
FAY_MUTATION_CEILING: Final[float] = 0.80
JKN_MUTATION_FLOOR: Final[float] = 1.20
RECALIBRATION_FLOOR: Final[float] = 1.20
#: The bias control's floor on the 99% lower end of |bias|/SD.
UNWEIGHTED_BIAS_FLOOR: Final[float] = 0.5

#: The declared run's budget (CPU-hours, one thread), :func:`budget_cpu_hours` of the smoke's
#: measured seconds per key (:data:`FIT_SECONDS`) rounded up; the design test recomputes it.
BUDGET_CPU_HOURS: Final[float] = 56.0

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
    "jkn_with_jk1_constants": ("linearized_jkn", "above", JKN_MUTATION_FLOOR),
    "p_not_recalibrated": ("linearized_brr", "above", RECALIBRATION_FLOOR),
}
#: The reported pair of A31m: (L) BRR under the misspecified outcome against (R) BRR.
DIAGNOSTIC_PAIRS: Final[dict[str, str]] = {"linearized_under_misspecification": "refit_brr"}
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
                    f"{config}{strata}", "stratified", strata, 2, config, arms, PROPERTY_REPLICATES
                )
            )
    out.append(
        Cell(
            "A31m",
            "stratified",
            31,
            2,
            "A_mis",
            (*_positives(*REFIT), ("linearized_under_misspecification", DIAGNOSTIC)),
            PROPERTY_REPLICATES,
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
            PROPERTY_REPLICATES,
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
            PROPERTY_REPLICATES,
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
            PROPERTY_REPLICATES,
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
    mutations (``fay_with_brr_constants``, ``jkn_with_jk1_constants``,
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


# ------------------------------------------------------------------------------- sizing


def c4(nu: float) -> float:
    r""":math:`c_4(\nu)`, the mean of a calibrated SE over the SD at :math:`\nu` df."""
    if not math.isfinite(nu):
        return 1.0
    return float(math.sqrt(2.0 / nu) * math.exp(gammaln((nu + 1.0) / 2.0) - gammaln(nu / 2.0)))


def se_ratio_sd(replicates: int, nu: float, kurtosis: float, *, bootstrap: bool) -> float:
    """The SD of a calibrated arm's SE ratio at ``replicates`` (plan rev 6 section 5.1)."""
    mc = 1.0 / (2.0 * designs.BOOTSTRAP_REPLICATES) if bootstrap else 0.0
    return math.sqrt(((kurtosis - 1.0) / 4.0 + 1.0 / (2.0 * nu) + mc) / replicates)


def g0_pass(
    replicates: int, nu: float, kurtosis: float, *, bootstrap: bool, centre: float | None = None
) -> float:
    """The chance G0's 99% interval lies inside the band, at an SE ratio of ``centre``.

    ``centre`` defaults to :func:`c4` at ``nu``, the expectation under calibration.
    """
    sd = se_ratio_sd(replicates, nu, kurtosis, bootstrap=bootstrap)
    mu = c4(nu) if centre is None else centre
    low, high = Margins().calibration_se_ratio
    half = stats.norm.ppf(0.995) * sd
    return float(stats.norm.cdf((high - half - mu) / sd) - stats.norm.cdf((low + half - mu) / sd))


def cell_pass(cell: Cell, replicates: int, kurtosis: float) -> float:
    """A gated cell's worst arm's G0 pass probability: the arms share the draws."""
    out = []
    for arm in cell.arm_names(POSITIVE):
        nu = declared_df(cell, arm)
        out.append(g0_pass(replicates, nu, kurtosis, bootstrap=arm.endswith("bootstrap")))
    return min(out)


def family_pass(replicates: int, kurtosis: Mapping[str, float] | float = 3.5) -> float:
    """The family of the ten gated cells' joint G0 pass probability."""
    product = 1.0
    for name in GATED_CELLS:
        k = kurtosis if isinstance(kurtosis, float) else kurtosis[name]
        product *= cell_pass(CELLS[name], replicates, float(k))
    return product


def sized_replicates(kurtosis: Mapping[str, float] | float = 3.5) -> int:
    """The declared R: from 5,600 by 400 until the family reaches 0.95, capped at 8,000."""
    r = PROPERTY_REPLICATES
    while r < R_CAP and family_pass(r, kurtosis) < FAMILY_TARGET:
        r += R_STEP
    return r


def g1_pass(replicates: int, coverage: float, withheld_share: float = 0.0) -> float:
    """The chance G1's exact 99% lower end clears 0.90 at an all-draw coverage."""
    rate = coverage * (1.0 - withheld_share)
    hits = np.arange(replicates + 1)
    # The exact two-sided 99% interval's lower end, as ``clopper_pearson`` computes it.
    lower = stats.beta.ppf(0.005, hits, replicates - hits + 1)
    lower[0] = 0.0
    floor = Margins().coverage_floor
    return float(stats.binom.pmf(hits, replicates, rate)[lower >= floor].sum())


# --------------------------------------------------------------------------- red reading

#: The reading of a red row, declared before any run (plan rev 6 section 5.1, review F15).
RED_READING: Final[dict[str, str]] = {
    "g0": (
        "a red G0 row is a finite-sample red only when the 99% interval of its SE ratio "
        "contains c4(nu) at the arm's nu (nu_eff for a bootstrap arm), the upper end of its "
        "exact coverage interval is at or above 0.95, and the diagnosis finds no defect; it "
        "then goes to reporting with an owner row in the roadmap's Red-cell owners table"
    ),
    "df_floor": (
        "a red df-15 row with green df-31 and df-63 rows sets REPLICATE_DF_FLOOR to 31, a "
        "declared outcome with no rerun"
    ),
    "refit": (
        "a red (R) arm with green (L) arms on the same cell, and no defect found, withdraws "
        "that type's (R) row and keeps the route experimental for it"
    ),
    "control": "a red control, or any other red row, is a defect suspect",
    "fixed": (
        "no margin, sample size, replicate count, law, lever, learner, fold count or seed "
        "moves after a verdict is seen"
    ),
}


def finite_sample_red(row: Mapping[str, Any], nu: float) -> bool:
    """Whether a red G0 row meets the declared reading's two measurable clauses.

    The third clause, a diagnosis that finds no defect, is the row thread's.
    """
    low, high = float(row["se_ratio_ci_lower"]), float(row["se_ratio_ci_upper"])
    return bool(low <= c4(nu) <= high and float(row["coverage_ci_upper"]) >= 1.0 - ALPHA)


# ---------------------------------------------------------------------------- record

#: Measured CPU seconds per key, ``cell/part``: the mean of the smoke's two draws per cell
#: (``--draws 2 --stream smoke``, four single-threaded jobs on a 4-vCPU cloud machine,
#: 2026-11-29). The ``linearized`` part includes its band's Gaussian draws.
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


def budget_cpu_hours(seconds: Mapping[str, float] = FIT_SECONDS) -> float:
    """The declared run's CPU-hours: property phase, pilot and primary, with the margin.

    The primary fits the ``A31/linearized`` part's single fit, counted at that part's cost.
    """
    work = 0.0
    for name, cell in CELLS.items():
        for part in parts(cell):
            per_key = seconds[f"{name}/{part}"]
            work += per_key * (cell.replicates + min(cell.replicates, PILOT_DRAWS))
    work += seconds["A31/linearized"] * PRIMARY_REPLICATES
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
        "A": "in sample; LinearRegression per arm; LogisticRegression(max_iter=1000)",
        "A_mis": "A with the outcome regression omitting W1 (ColumnSubsetLinear, parametric)",
        "B": "cross-fitted, n_folds=5 reduced to min(5, n_h) within strata; SuperLearner of "
        "LinearRegression and HistGradientBoostingRegressor(max_depth=2, max_iter=50) per arm; "
        "LogisticRegression(max_iter=1000); q_bounds=(-B, B)",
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
    "withheld_share_ceiling": WITHHELD_SHARE_CEILING,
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
    """Every replication of the primary: (L) BRR on the A31 layout."""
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
