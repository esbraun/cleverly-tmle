r"""Declared evidence for survey replicate-weight variances of LTMLE (X2 S2).

**Status: registered.** The declared run passed every gate, and support rows ``G67`` cover its
configurations; every other longitudinal replicate fit reads ``experimental``. The pilot
(:func:`run_pilot`, ``python -m tests.studies.replicate_weight_ltmle --pilot DIR``) measures what
the declaration reads (:data:`PILOT_READ`), plan rev 6 section 5.2 and ``plan-pr2.md``
sections 6 and 11 in the plans repository.

The subject is :class:`~cleverly.longitudinal.LTMLE` of the always-treat versus never-treat
contrast at two binary nodes, in sample, on the two-stage survey law
:class:`~tests.studies.replicate_weight_laws.S2Law` (:math:`L = 31` strata of two PSUs, 40 rows
per PSU, :math:`n = 2{,}480`), declared through :class:`cleverly.ReplicateDesign`. Every node
is fitted by :class:`BinaryCellLogistic`, a declared parametric learner that is correctly
specified for each node of the law (the design test checks it at 1,000,000 rows). The replicate
columns are built by :mod:`tests.studies.replicate_weight_designs`.

**One cell, L31** (:data:`CELLS`). Each draw is read by three keys, its *parts*
(:func:`parts`): ``linearized`` fits once under the BRR design and stamps the (L) arms and the
controls off that fit's curves through the package's own operator
(:func:`cleverly.inference.replicate.replicate_estimates`); ``refit_brr`` and ``refit_jkn`` are
one ``replicate_variance="refit"`` fit each (32 and 62 refits). A part that raises costs its
own arms one draw.

* Positives: ``linearized_brr``, ``linearized_jkn``, ``refit_brr``, ``refit_jkn``, each gated
  on G0 (the shown draws' SE-ratio 99% bootstrap interval inside :math:`[0.93, 1.07]`), G1 (the
  exact 99% lower end of all-draw coverage at :math:`t(31)` at least 0.90, a withheld refit or a
  lost draw a miss) and G2 (the bias inside 0.25 empirical SD).
* Paired controls (:data:`CONTROLS`), on the same draws: ``iid_control`` (the curve's IID
  variance, which ignores the PSUs: its 99% upper end below 0.80 of (L) BRR's mean SE),
  ``cluster_ic_witness`` (the curve's cluster variance over 62 independent PSUs, which ignores
  the strata: its 99% lower end at least 1.10), and the mutation ``jkn_with_jk1_constants``
  (JKn columns read with JK1's constant :math:`(R-1)/R` and unit rscales, expected ratio
  :math:`\sqrt{2\cdot 61/62} = 1.40`: its lower end above 1.20).

**Sizing.** R = :data:`PROPERTY_REPLICATES` = 5,600 (plan 5.2). At df 31 and the law's bounded
curve, G0 passes with probability 0.9993 per arm at :math:`c_4(31)` (``size.py``). The pilot
(:func:`pilot_plan`) fits the ``linearized`` part on :data:`PILOT_DRAWS` draws and each refit
part on :data:`PILOT_REFIT_DRAWS`; :func:`pilot_reading` reads each (L) centre directly and each
(R) centre through its paired (R)/(L) ratio, and :func:`pilot_decision` declares, extends or
diagnoses by its declared checks. ``linearized_jkn`` is an identity of ``linearized_brr``
(:data:`IDENTITY_ARMS`) and the sizing omits it. A (R) BRR refit fails on about 1.25% of draws
(:data:`EXPECTED_WITHHELD_SHARE`), inside :func:`withheld_allowance`.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np
import pandas as pd
from scipy import stats

from cleverly import ReplicateDesign
from cleverly.data.replicates import ReplicateWeights
from cleverly.inference.cluster import influence_variance
from cleverly.inference.multiplier import simultaneous_bands
from cleverly.inference.replicate import replicate_estimates
from cleverly.learners import GLM
from cleverly.longitudinal import LTMLE, LongitudinalData
from tests.parallel import STUDY_JOBS
from tests.studies import replicate_weight_designs as designs
from tests.studies import replicate_weight_laws as laws
from tests.studies import replicate_weight_tmle as s1
from tests.studies.evidence import replication
from tests.studies.evidence.inference import clopper_pearson
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS
from tests.studies.evidence.seeds import draw_replicate, replicate_seed, stream_seed
from tests.studies.point_study_helpers import primary_rows

IMPLEMENTATION: Final[str] = "cleverly"
SLUG: Final[str] = "replicate-weight-ltmle"
SEED: Final[int] = 20261202
RESAMPLING_SEED: Final[int] = 2026120201
FAMILY: Final[str] = "replicate_variance"
FAILURE_BOUND: Final[float] = 0.01

LAW: Final[laws.S2Law] = laws.S2_LAW
REGIMENS: Final[dict[str, list[int]]] = {"always": [1, 1], "never": [0, 0]}
REFERENCE: Final[str] = "never"
MEANS: Final[dict[str, str]] = {
    "ey_regimen[always]": "ey_always",
    "ey_regimen[never]": "ey_never",
}
TARGET: Final[str] = "ate_regimen[always vs never]"
_TRUE: Final[dict[str, float]] = LAW.truths()
#: The exact truth of every reported estimate, by its package name.
TRUTHS: Final[dict[str, float]] = {
    **{name: _TRUE[key] for name, key in MEANS.items()},
    TARGET: _TRUE["ate"],
}
BAND_ESTIMANDS: Final[tuple[str, ...]] = (*MEANS, TARGET)
BAND_DRAWS: Final[int] = 4_000
ALPHA: Final[float] = 0.05
COLUMNS: Final[dict[str, Any]] = {
    "outcome": "Y",
    "treatment": ["A1", "A2"],
    "baseline": list(laws.S2_BASELINE),
    "time_varying": [[], ["L1"]],
}

#: The property phase's replication count (plan rev 6 section 5.2).
PROPERTY_REPLICATES: Final[int] = 5_600
#: The pilot's draws of the ``linearized`` part on the ``"pilot"`` stream. At 400 draws the
#: SE-ratio centre is known to about 0.036, which alone holds an exactly calibrated arm's
#: predictive G0 pass near 0.77 (design review S2, B1); at 4,000 it is about 0.011.
PILOT_DRAWS: Final[int] = 4_000
#: An ``extend`` reading doubles each part's pilot draws, once: at most this many times the
#: declared pilot draws, after which a short arm is diagnosed.
PILOT_EXTENSION_CAP: Final[int] = 2
#: The pilot's draws of each ``refit_<type>`` part: its centre is read through the paired
#: (R)/(L) ratio on these draws, whose SE is about 0.002 (the routes share the point estimate).
PILOT_REFIT_DRAWS: Final[int] = 400
#: The declared per-arm G0 pass the pilot's centre must support (S1's cell target).
ARM_TARGET: Final[float] = 0.90
#: Where the committed pilot lives (the runner's ``--pilot`` directory).
PILOT_DIR: Final[Path] = ROOT / "tests" / "canonical" / "replicate_weight_ltmle" / "pilot"
#: Whether the pilot is read into this declaration: the declared run refuses until it is.
#: Read 2026-12-02: the declared pilot read ``extend`` (the (L) centre 0.971, SE 0.011, pass
#: 0.88) and its declared extension (8,000 (L) and 800 (R) draws) reads ``declare``: centres
#: 0.984 (L), 0.994 (R) BRR and 0.985 (R) JKn, each predictive G0 pass at least 0.99; coverage
#: 0.944 to 0.953; withheld (R) BRR 9 of 800 (allowance 21), (R) JKn none; controls 0.682,
#: 1.241 and 1.403. In the declared pilot (R) JKn read a predictive pass of 0.8998, just under
#: the extend threshold, which the extension resolved. The levers, the learner and R = 5,600 stay as declared.
PILOT_READ: Final[bool] = True

#: The withheld-refit share an (R) arm may show and stay a positive (S1's rule): at most
#: :func:`withheld_allowance` of its draws.
WITHHELD_RATE: Final[float] = s1.WITHHELD_RATE
#: The (R) BRR share of draws with a withheld interval, measured before the pilot (5 of 400 on
#: a review stream): in some half-samples the always-arm followers with V = 1 all lie in S = 1
#: strata and all have Y = 1, so that refit's final outcome regression separates and the refit
#: is recorded as failed. (R) JKn withheld none of 400. The pilot measures both.
EXPECTED_WITHHELD_SHARE: Final[dict[str, float]] = {"refit_brr": 0.0125, "refit_jkn": 0.0}
IID_CONTROL_CEILING: Final[float] = 0.80
#: Above the G0 band's upper end, so a witness that passes is not a calibrated arm (measured
#: 1.24 before the pilot).
CLUSTER_WITNESS_FLOOR: Final[float] = 1.10
JKN_MUTATION_FLOOR: Final[float] = 1.20
#: The declared budget: 5,600 draws at about 0.16 s (L), 0.7 s (R) BRR and 1.4 s (R) JKn
#: (3.5 CPU-h), with about 70% margin; the pilot is 4,000 (L) and 400 of each (R) draws.
BUDGET_CPU_HOURS: Final[float] = 6.0
PILOT_CPU_HOURS: Final[float] = 0.5

PRIMARY_SCENARIO: Final[str] = "l31_linearized_brr"
PRIMARY_REPLICATES: Final[int] = 1_000
PRIMARY_ESTIMANDS: Final[tuple[str, ...]] = BAND_ESTIMANDS


# ------------------------------------------------------------------------------- learners


class BinaryCellLogistic(GLM):
    """A logistic model over binary columns: saturated for a fractional target, else main effects.

    It fits the package :class:`~cleverly.learners.GLM`, binomial family, which takes a 0/1
    label or a fraction in :math:`[0, 1]` as R's ``quasibinomial()`` does. On a fractional
    target (a sequential regression of the next node's value) with at most three columns it
    uses ``interactions=p``, every product of distinct columns, the saturated cell model; on a
    0/1 target (a treatment node or the outcome) it uses main effects. The design is fixed by
    the target's kind and the column count, so the model declares itself parametric and stays
    inside the refit route's learner rule.

    LTMLE fits each node on the rows that follow the regimen so far, so a regimen's treatment
    columns are constant there and leave the design. Each node of
    :class:`~tests.studies.replicate_weight_laws.S2Law` is then correctly specified:

    * :math:`g_1` reads :math:`(W, V, S)` and is logistic in main effects;
    * the first sequential regression reads :math:`(W, V, S)`, is a mixture over :math:`L_1`
      that only the saturated model holds, and its target is a fraction;
    * :math:`g_2` and the outcome regression read :math:`(W, V, S, L_1)` (with :math:`A_1`
      where the node keeps it) and are logistic in main effects given the regimen's arms.

    The design test checks each fitted node against its true value on every cell at 1,000,000
    rows. A saturated model of a 0/1 target would also hold, but its sparse cells separate on a
    BRR half-sample (a stratum group with one PSU of :math:`V = 1`), and a fraction strictly
    inside :math:`(0, 1)` cannot separate: a cell with no weight leaves the design as an alias.

    Parameters
    ----------
    max_iter : int, default=100
        The most Newton steps.
    tol : float, default=1e-10
        The convergence tolerance.
    """

    cleverly_learner_family = "parametric"
    #: The most columns a fractional target is fitted saturated on.
    SATURATED_COLUMNS: Final[int] = 3

    def cleverly_design_columns(self, columns: int) -> int:
        """Saturated on at most three binary columns, and additive on more."""
        return 2**columns - 1 if columns <= self.SATURATED_COLUMNS else columns

    def __init__(self, max_iter: int = 100, tol: float = 1e-10) -> None:
        super().__init__(family="binomial", interactions=1, max_iter=max_iter, tol=tol)

    def fit(self, x: Any, y: Any, sample_weight: Any = None) -> BinaryCellLogistic:
        columns = np.asarray(x).shape[1]
        target = np.asarray(y, dtype=float)
        fractional = bool(np.any((target > 0.0) & (target < 1.0)))
        saturated = fractional and columns <= self.SATURATED_COLUMNS
        self.interactions = columns if saturated else 1
        super().fit(x, y, sample_weight=sample_weight)
        return self


def estimator(seed: int, *, refit: bool = False) -> LTMLE:
    """The declared estimator; ``refit`` sets ``replicate_variance="refit"``."""
    return LTMLE(
        REGIMENS,
        reference=REFERENCE,
        outcome_learner=BinaryCellLogistic(),
        treatment_learner=BinaryCellLogistic(),
        n_folds=1,
        random_state=seed,
        simultaneous=False,
        replicate_variance="refit" if refit else "linearized",
    )


# ---------------------------------------------------------------------------------- cells

LINEARIZED: Final[tuple[str, ...]] = ("linearized_brr", "linearized_jkn")
REFIT: Final[tuple[str, ...]] = ("refit_brr", "refit_jkn")
#: Each paired control: the positive arm it pairs with, the side of its rule and the threshold.
#: The mutation ``jkn_with_jk1_constants`` is an arithmetic witness: on two PSUs per stratum
#: its ratio to (L) JKn is exactly :math:`\sqrt{2\cdot 61/62}` on every draw, so it shows the
#: constants are read, not a sampling property.
CONTROLS: Final[dict[str, tuple[str, Literal["below", "at_least", "above"], float]]] = {
    "iid_control": ("linearized_brr", "below", IID_CONTROL_CEILING),
    "cluster_ic_witness": ("linearized_brr", "at_least", CLUSTER_WITNESS_FLOOR),
    "jkn_with_jk1_constants": ("linearized_jkn", "above", JKN_MUTATION_FLOOR),
}
POSITIVE: Final[str] = "positive"
CONTROL: Final[str] = "control"
#: The (L) row that equals another (L) row by the linear identity on two PSUs per stratum: there
#: BRR and JKn give one variance of a linear curve (S1's ``IDENTITY_ARMS``), so ``linearized_jkn``
#: is published and gated but is not a separate measurement, and the sizing omits it.
IDENTITY_ARMS: Final[dict[str, str]] = {"linearized_jkn": "linearized_brr"}
#: S2 has no unweighted bias control (S1's UW covers the weighting).
UNWEIGHTED_ARM: Final[str] = "unweighted_bias_control"


@dataclass(frozen=True)
class Cell:
    """The design cell: its layout, arms and replication count."""

    name: str
    strata: int
    per_stratum: int
    arms: tuple[tuple[str, str], ...]
    replicates: int
    gated: bool = True

    @property
    def psus(self) -> int:
        return self.strata * self.per_stratum

    @property
    def n(self) -> int:
        return self.psus * laws.S2_SAMPLED

    @property
    def design_df(self) -> int:
        """The structural df of BRR and JKn: PSUs minus strata."""
        return self.psus - self.strata

    def arm_names(self, role: str | None = None) -> tuple[str, ...]:
        return tuple(arm for arm, r in self.arms if role is None or r == role)


CELLS: Final[dict[str, Cell]] = {
    "L31": Cell(
        "L31",
        laws.S2_STRATA,
        laws.S2_PER_STRATUM,
        (
            *((arm, POSITIVE) for arm in (*LINEARIZED, *REFIT)),
            *((arm, CONTROL) for arm in CONTROLS),
        ),
        PROPERTY_REPLICATES,
    )
}
GATED_CELLS: Final[tuple[str, ...]] = ("L31",)
#: No S2 positive is reporting-only on G0 (S1's oracle-referenced route is not needed: the
#: pilot's centres are read against the band directly).
G0_REPORTING_ONLY: Final[dict[str, float]] = {}

_ARM_TYPES: Final[dict[str, str]] = {
    "linearized_brr": "BRR",
    "refit_brr": "BRR",
    "iid_control": "BRR",
    "cluster_ic_witness": "BRR",
    "linearized_jkn": "JKn",
    "refit_jkn": "JKn",
    "jkn_with_jk1_constants": "JKn",
}


def identical_to(cell: Cell, arm: str) -> str | None:
    """The arm an (L) row of ``cell`` equals by the linear identity, or ``None``."""
    twin = IDENTITY_ARMS.get(arm)
    if twin is None or cell.per_stratum != 2:
        return None
    return twin if twin in cell.arm_names() else None


def sized_arms(cell: Cell) -> tuple[str, ...]:
    """The positives of ``cell`` the sizing counts: every one but the identities."""
    return tuple(arm for arm in cell.arm_names(POSITIVE) if identical_to(cell, arm) is None)


def withheld_allowance(draws: int) -> int:
    """The most draws with a withheld refit an (R) arm may show and stay a positive (S1)."""
    return s1.withheld_allowance(draws, WITHHELD_RATE)


def arm_type(arm: str) -> str:
    """The replicate type an arm reads: ``BRR`` or ``JKn``."""
    return _ARM_TYPES[arm]


def declared_df(cell: Cell, arm: str) -> float:
    """The df an arm of ``cell`` must report (the design test checks the package's)."""
    del arm
    return float(cell.design_df)


def cell_name(cell: str, arm: str) -> str:
    """The published name of one property cell."""
    return f"{cell}__{arm}"


def parts(cell: Cell) -> tuple[str, ...]:
    """The keys of one draw: ``linearized``, then one per (R) type."""
    return ("linearized", *(arm for arm in cell.arm_names() if arm.startswith("refit_")))


def part_arms(cell: Cell, part: str) -> tuple[tuple[str, str], ...]:
    """The arms one part of a draw writes."""
    if part == "linearized":
        return tuple((arm, role) for arm, role in cell.arms if not arm.startswith("refit_"))
    return tuple((arm, role) for arm, role in cell.arms if arm == part)


def requested(cell: Cell, budget: int | None = None) -> int:
    """The replicates a cell requests, capped by a pilot's or a smoke's ``budget``."""
    return cell.replicates if budget is None else min(cell.replicates, budget)


def shard_cells(index: int) -> tuple[str, ...]:
    """S2 runs unsharded: shard 1 holds the one cell."""
    if index != 1:
        raise ValueError(f"{SLUG} declares one shard; got {index}")
    return tuple(CELLS)


# ---------------------------------------------------------------------------------- draws


def draw_seed(cell: str, replicate: int, stream: str = "property") -> int:
    """The seed of one draw: ``stream_seed(STUDY, stream, cell, replicate)``."""
    return stream_seed(STUDY, stream, cell, replicate)


def draw(cell: Cell, seed: int) -> pd.DataFrame:
    """One sample of the law on ``cell``'s layout."""
    return LAW.draw(seed, per_stratum=cell.per_stratum)


@dataclass(frozen=True)
class Designs:
    """One draw's frame with its replicate columns, and the declarations by key."""

    frame: pd.DataFrame
    declared: Mapping[str, ReplicateDesign]


def build_designs(frame: pd.DataFrame) -> Designs:
    """The BRR and JKn columns of a draw, and the mutation's declaration on the JKn columns."""
    psu, stratum = frame["psu"].to_numpy(), frame["st"].to_numpy()
    w = frame["wt"].to_numpy()
    brr_frame, brr = designs.with_columns(frame, "brr", w[:, None] * designs.brr(psu, stratum))
    full, jkn = designs.with_columns(brr_frame, "jkn", w[:, None] * designs.jkn(psu, stratum))
    r = len(jkn)
    declared = {
        "BRR": ReplicateDesign(columns=brr, type="BRR", strata="st"),
        "JKn": ReplicateDesign(columns=jkn, type="JKn", strata="st"),
        "jkn_with_jk1_constants": ReplicateDesign(
            columns=jkn,
            type="other",
            scale=(r - 1.0) / r,
            rscales=(1.0,) * r,
            degf=int(len(np.unique(psu)) - len(np.unique(stratum))),
        ),
    }
    return Designs(full, declared)


def longitudinal_data(built: Designs, key: str) -> LongitudinalData:
    """The container of one declaration."""
    return LongitudinalData.from_frame(
        built.frame, weights="wt", replicates=built.declared[key], **COLUMNS
    )


def replicates_of(built: Designs, key: str) -> ReplicateWeights:
    """The resolved design of one declaration of a draw."""
    resolved = longitudinal_data(built, key).replicates
    assert resolved is not None
    return resolved


# --------------------------------------------------------------------------------- rows

EXTRA_COLUMNS: Final[tuple[str, ...]] = s1.EXTRA_COLUMNS
TIMING_COLUMNS: Final[tuple[str, ...]] = s1.TIMING_COLUMNS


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
    """Whether the t-referenced simultaneous band over both means and the contrast covers."""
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
    record = getattr(estimate, "replicate", None)
    failed = 0 if record is None else len(record.failed_replicates)
    # The band draws its multipliers on a stream of its own, not the fit's seed.
    band = (
        _band_covered(estimates, stream_seed(STUDY, "band", seed)) if role == POSITIVE else math.nan
    )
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


def _fit(data: LongitudinalData, seed: int, *, refit: bool = False) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return estimator(seed, refit=refit).fit(data)


def linearized_rows(
    cell: Cell, replicate: int, frame: pd.DataFrame, *, budget: int | None, stream: str
) -> list[dict[str, Any]]:
    """The ``linearized`` part: one BRR fit, then every (L) arm and control off its curves."""
    seed = draw_seed(cell.name, replicate, stream)
    built = build_designs(frame)
    result = _fit(longitudinal_data(built, "BRR"), seed)
    base = dict(result.estimates)
    rows = []
    for arm, role in part_arms(cell, "linearized"):
        if arm == "linearized_brr":
            rows.append(_estimate_row(cell, arm, role, replicate, budget, base, seed))
        elif arm == "linearized_jkn":
            stamped = replicate_estimates(base, replicates_of(built, "JKn"))
            rows.append(_estimate_row(cell, arm, role, replicate, budget, stamped, seed))
        elif arm in ("iid_control", "cluster_ic_witness"):
            estimate = base[TARGET]
            curve = np.asarray(estimate.influence_curve, dtype=float)
            cluster = None if arm == "iid_control" else frame["psu"].to_numpy()
            rows.append(
                _row(
                    cell,
                    arm,
                    role,
                    replicate,
                    budget,
                    psi=float(estimate.psi),
                    se=math.sqrt(influence_variance(curve, cluster)),
                    df=float(estimate.reference_df),
                )
            )
        else:  # the mutation: the same curve through a declaration with the wrong constants
            stamped = replicate_estimates(base, replicates_of(built, arm))
            rows.append(_estimate_row(cell, arm, role, replicate, budget, stamped, seed))
    return rows


def refit_rows(
    cell: Cell, replicate: int, frame: pd.DataFrame, part: str, *, budget: int | None, stream: str
) -> list[dict[str, Any]]:
    """One ``refit_<type>`` part: a ``replicate_variance="refit"`` fit on the type's design."""
    seed = draw_seed(cell.name, replicate, stream)
    built = build_designs(frame)
    result = _fit(longitudinal_data(built, arm_type(part)), seed, refit=True)
    return [_estimate_row(cell, part, POSITIVE, replicate, budget, result.estimates, seed)]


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
    return refit_rows(spec, replicate, frame, part, budget=budget, stream=stream)


# ------------------------------------------------------------------------------ sizing


def g0_pass_at_pilot(centre: float, centre_se: float, kurtosis: float) -> float:
    """A positive's predictive G0 pass at :data:`PROPERTY_REPLICATES`, from its pilot reading.

    S1's predictive rule (:func:`tests.studies.replicate_weight_tmle.g0_pass_at`) at the
    formula SD of the SE ratio at df 31, where ``kurtosis`` is the estimate's (the ratio's
    denominator is the empirical SD of the estimates).
    """
    sd = s1.se_ratio_sd(PROPERTY_REPLICATES, 31.0, kurtosis, bootstrap=False)
    return s1.g0_pass_at(centre, sd, centre_se)


def _arm(rows: pd.DataFrame, arm: str) -> pd.DataFrame:
    return rows.loc[rows["cell"] == cell_name("L31", arm)].set_index("replicate")


def _centre(se: np.ndarray, psi: np.ndarray, rng: np.random.Generator, resamples: int) -> tuple:
    centre = float(se.mean() / psi.std(ddof=1))
    boots = []
    for _ in range(resamples):
        pick = rng.integers(0, len(se), len(se))
        boots.append(se[pick].mean() / psi[pick].std(ddof=1))
    return centre, float(np.std(boots, ddof=1))


def pilot_reading(rows: pd.DataFrame, resamples: int = 500, seed: int = 0) -> pd.DataFrame:
    """Each positive's SE-ratio centre, its SE, the estimate's kurtosis and predictive pass.

    An (L) arm's centre is its shown draws' mean SE over the SD of their estimates, with a
    bootstrap SE over draws. An (R) arm's centre is the (L) BRR centre times two ratios read
    on the (R) arm's own draws: the paired ratio of mean SEs on the draws both show (the
    routes share the point estimate, so it is known to about 0.001), and the spread ratio,
    the SD of the estimates over all those draws over their SD on the draws the (R) arm
    shows, since the declared run's denominator reads the shown draws and a withheld refit
    is an extreme draw (design review S2-2, N1). The centre's SE combines the three by the
    delta method. Each row also carries the withheld count and its allowance, the all-draw
    t coverage, and the bias over the shown draws and over all draws, in units of the
    estimates' SD.
    """
    rng = np.random.default_rng(seed)
    cell = CELLS["L31"]
    linear = _arm(rows, "linearized_brr")
    linear_shown = linear.loc[linear["withheld"] == 0]
    base_psi = linear["estimate"].to_numpy(dtype=float)
    base_centre, base_se = _centre(
        linear_shown["std_error"].to_numpy(dtype=float),
        linear_shown["estimate"].to_numpy(dtype=float),
        rng,
        resamples,
    )
    kurtosis = float(stats.kurtosis(base_psi, fisher=False))
    sd = float(base_psi.std(ddof=1))
    out = []
    for arm in cell.arm_names(POSITIVE):
        group = _arm(rows, arm)
        shown = group.loc[group["withheld"] == 0]
        psi_all = group["estimate"].to_numpy(dtype=float)
        row: dict[str, Any] = {
            "arm": arm,
            "identity_of": identical_to(cell, arm) or "",
            "draws": len(group),
            "shown": len(shown),
            "withheld": len(group) - len(shown),
            "withheld_allowance": withheld_allowance(len(group)),
            "bias_shown_sd": float((shown["estimate"].mean() - TRUTHS[TARGET]) / sd),
            "bias_all_sd": float((psi_all.mean() - TRUTHS[TARGET]) / sd),
            "kurtosis": kurtosis,
            "c4": s1.c4(31.0),
            "cpu_seconds": float(group["cpu_seconds"].sum())
            if "cpu_seconds" in group
            else math.nan,
        }
        row["coverage"] = float(group["covered"].fillna(0).mean())
        if arm == "linearized_brr":
            centre, centre_se = base_centre, base_se
            row.update(paired_ratio=math.nan, paired_ratio_se=math.nan)
            row.update(spread_ratio=math.nan, spread_ratio_se=math.nan)
        elif arm in LINEARIZED:
            se = shown["std_error"].to_numpy(dtype=float)
            psi = shown["estimate"].to_numpy(dtype=float)
            centre, centre_se = _centre(se, psi, rng, resamples)
            row.update(paired_ratio=math.nan, paired_ratio_se=math.nan)
            row.update(spread_ratio=math.nan, spread_ratio_se=math.nan)
        else:
            both = shown.index.intersection(linear_shown.index)
            mine = shown.loc[both, "std_error"].to_numpy(dtype=float)
            theirs = linear_shown.loc[both, "std_error"].to_numpy(dtype=float)
            ratio = float(mine.mean() / theirs.mean())
            boots = []
            for _ in range(resamples):
                pick = rng.integers(0, len(both), len(both))
                boots.append(mine[pick].mean() / theirs[pick].mean())
            ratio_se = float(np.std(boots, ddof=1))
            every = linear.loc[group.index, "estimate"].to_numpy(dtype=float)
            kept = (group["withheld"] == 0).to_numpy()
            spread = float(every.std(ddof=1) / every[kept].std(ddof=1))
            spreads = []
            for _ in range(resamples):
                pick = rng.integers(0, len(every), len(every))
                spreads.append(every[pick].std(ddof=1) / every[pick][kept[pick]].std(ddof=1))
            spread_se = float(np.std(spreads, ddof=1))
            centre = base_centre * ratio * spread
            centre_se = centre * math.sqrt(
                (base_se / base_centre) ** 2 + (ratio_se / ratio) ** 2 + (spread_se / spread) ** 2
            )
            row.update(paired_ratio=ratio, paired_ratio_se=ratio_se)
            row.update(spread_ratio=spread, spread_ratio_se=spread_se)
        row.update(
            centre=centre,
            centre_se=centre_se,
            g0_pass=g0_pass_at_pilot(centre, centre_se, kurtosis),
        )
        out.append(row)
    return pd.DataFrame(out)


#: The all-draw coverage the declared G1 floor (0.90 at the 99% lower end over 5,600 draws)
#: needs, with a margin: a pilot whose exact 99% upper end is below it is diagnosed.
PILOT_COVERAGE_SCREEN: Final[float] = 0.92
#: Half of G2's 0.25 SD margin: a pilot bias past it is diagnosed.
PILOT_BIAS_SCREEN: Final[float] = 0.125
#: The confidence of the plausible centres a short arm is extended over.
EXTEND_CONFIDENCE: Final[float] = 0.99


def plausible_pass(row: Mapping[str, Any]) -> float:
    """A short arm's pass at its most favourable plausible centre, known exactly.

    The centre in the arm's :data:`EXTEND_CONFIDENCE` interval closest to 1; a pass at least
    :data:`ARM_TARGET` there means more draws can show the arm passes, so the pilot extends.
    """
    half = stats.norm.ppf(0.5 + EXTEND_CONFIDENCE / 2) * float(row["centre_se"])
    centre = float(np.clip(1.0, row["centre"] - half, row["centre"] + half))
    return g0_pass_at_pilot(centre, 0.0, float(row["kurtosis"]))


def pilot_decision(reading: pd.DataFrame, controls: pd.DataFrame) -> pd.DataFrame:
    """The declared reading of the pilot: one row per check and the study's next step.

    Checks, each with its own row: every sized positive's predictive G0 pass at least
    :data:`ARM_TARGET`; every positive's withheld count within :func:`withheld_allowance`;
    every paired control on its declared side; every positive's all-draw coverage and bias
    inside the screens :data:`PILOT_COVERAGE_SCREEN` and :data:`PILOT_BIAS_SCREEN`. The
    paired-control check reads the point ratio: the measured ratios (0.68, 1.24, 1.40) sit
    far from their thresholds. An ``extend`` doubles each part's draws, at most up to
    :data:`PILOT_EXTENSION_CAP` times the declared pilot. The last row, ``next``, reads ``declare``
    when every check passes; ``extend`` when only G0 passes fall short and each short arm's
    :func:`plausible_pass` reaches :data:`ARM_TARGET` (guide/studies.md: extend, then
    diagnose); and ``diagnose`` otherwise, which stops the declaration.
    """
    cell = CELLS["L31"]
    out = []
    short_g0 = []
    for _, row in reading.iterrows():
        if row["arm"] in sized_arms(cell):
            ok = bool(row["g0_pass"] >= ARM_TARGET)
            out.append({"check": f"g0_pass/{row['arm']}", "value": row["g0_pass"], "passes": ok})
            if not ok:
                short_g0.append(row)
        ok = bool(row["withheld"] <= row["withheld_allowance"])
        out.append({"check": f"withheld/{row['arm']}", "value": row["withheld"], "passes": ok})
        # G1 and G2 as screens: a coverage whose exact 99% upper end misses the level the
        # declared floor needs, or a bias past half its margin, is a defect, not noise.
        upper = clopper_pearson(
            round(row["coverage"] * row["draws"]), int(row["draws"]), confidence_level=0.99
        ).high
        ok = bool(upper >= PILOT_COVERAGE_SCREEN)
        out.append({"check": f"coverage/{row['arm']}", "value": row["coverage"], "passes": ok})
        ok = bool(abs(row["bias_all_sd"]) <= PILOT_BIAS_SCREEN)
        out.append({"check": f"bias/{row['arm']}", "value": row["bias_all_sd"], "passes": ok})
    for _, row in controls.iterrows():
        side, threshold, ratio = row["side"], row["threshold"], row["ratio"]
        ok = bool(
            ratio < threshold
            if side == "below"
            else ratio >= threshold
            if side == "at_least"
            else ratio > threshold
        )
        out.append({"check": f"control/{row['control']}", "value": ratio, "passes": ok})
    failed = [item for item in out if not item["passes"]]
    if not failed:
        step = "declare"
    elif all(item["check"].startswith("g0_pass/") for item in failed) and all(
        plausible_pass(row) >= ARM_TARGET for row in short_g0
    ):
        step = "extend"
    else:
        step = "diagnose"
    out.append({"check": "next", "value": step, "passes": step == "declare"})
    return pd.DataFrame(out)


def control_reading(rows: pd.DataFrame) -> pd.DataFrame:
    """Each control's paired mean-SE ratio over its positive on the pilot draws."""
    out = []
    for arm, (positive, side, threshold) in CONTROLS.items():
        mine = rows.loc[rows["cell"] == cell_name("L31", arm)].set_index("replicate")
        theirs = rows.loc[rows["cell"] == cell_name("L31", positive)].set_index("replicate")
        both = mine.index.intersection(theirs.index)
        ratio = float(mine.loc[both, "std_error"].mean() / theirs.loc[both, "std_error"].mean())
        out.append(
            {
                "control": arm,
                "positive": positive,
                "side": side,
                "threshold": threshold,
                "ratio": ratio,
            }
        )
    return pd.DataFrame(out)


# ------------------------------------------------------------------------- the red reading

#: The reading of a red row, declared before the declared run (guide/studies.md).
RED_READING: Final[dict[str, str]] = {
    "g0": (
        "a red G0 row is a finite-sample red only when the 99% interval of its SE ratio meets "
        "[c4(31) (1 - a), c4(31) (1 + a)] = [0.967, 1.017] with a = 0.025 (S1's fit allowance "
        "form; at R = 5,600 the interval's half-width is about 0.025, so a chance red still "
        "meets this band), the upper end of its exact coverage interval is at or above 0.95, "
        "and the diagnosis finds no defect; it then goes to reporting with an owner row in the "
        "roadmap's Red-cell owners table. A red interval wholly outside that band, or one whose "
        "diagnosis finds a defect, is a defect suspect: the defect is fixed in this row and the "
        "study rerun under a new declaration"
    ),
    "refit": (
        "a red (R) arm with a green linearized_brr row, and no defect found, withdraws that "
        "type's (R) support row and keeps the refit route experimental for it"
    ),
    "identity": (
        "linearized_jkn equals linearized_brr by the linear identity on two PSUs per stratum, "
        "so its verdict is linearized_brr's; a difference between them is a defect"
    ),
    "control": "a red control, or any other red row, is a defect suspect",
    "withheld": (
        "an (R) arm whose withheld draws exceed its declared allowance (106 of 5,600 for "
        "refit_brr at the 1.25% expected share; S1's withheld_allowance rule) is red and a "
        "defect suspect, whatever its G0 reading"
    ),
    "frozen": (
        "no margin, sample size, replicate count, law, lever, learner, seed, threshold, "
        "reference, allowance or fold count moves "
        "after a verdict is seen"
    ),
}


def pilot_file_hashes() -> dict[str, str]:
    """The SHA-256 of each committed pilot file, empty before the pilot (S1's record)."""
    return {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(PILOT_DIR.glob("pilot-*"))
    }


# ----------------------------------------------------------------------------- the record

STUDY = StudyRecord(
    name="Survey replicate-weight variances of LTMLE",
    slug=SLUG,
    artifacts=ROOT / "tests" / "canonical" / "replicate_weight_ltmle",
    document="docs/technical-reference/method-evidence/replicate-weight-ltmle.md",
    anchor="survey-replicate-weight-variances-of-ltmle",
    scenarios={PRIMARY_SCENARIO: PRIMARY_ESTIMANDS},
    replicates=PRIMARY_REPLICATES,
    n=CELLS["L31"].n,
    seed=SEED,
    resampling_seed=RESAMPLING_SEED,
    margins=Margins(),
    implementation=IMPLEMENTATION,
    reference=None,
    calibration_efficiency_ratio=False,
    failure_bound={IMPLEMENTATION: FAILURE_BOUND},
    modules=(
        "tests/studies/replicate_weight_ltmle.py",
        "tests/studies/replicate_weight_ltmle_properties.py",
        "tests/studies/replicate_weight_laws.py",
        "tests/studies/replicate_weight_designs.py",
        "tests/studies/replicate_weight_tmle.py",
        "tests/studies/point_study_helpers.py",
        "src/cleverly/data/replicates.py",
        "src/cleverly/inference/replicate.py",
        "src/cleverly/inference/cluster.py",
        "src/cleverly/inference/multiplier.py",
        "src/cleverly/longitudinal/estimator.py",
        "src/cleverly/longitudinal/sequential.py",
        "src/cleverly/longitudinal/data.py",
        "src/cleverly/learners/glm.py",
        "tests/studies/evidence/inference.py",
        "tests/studies/evidence/properties.py",
        "tests/studies/evidence/property_verdicts.py",
        "tests/studies/evidence/schema.py",
        "tests/studies/evidence/seeds.py",
    ),
    runner_module="tests.studies.replicate_weight_ltmle",
    properties_module="tests.studies.replicate_weight_ltmle_properties",
    property_cells={
        FAMILY: tuple(
            cell_name(cell.name, arm) for cell in CELLS.values() for arm in cell.arm_names()
        )
    },
    publication_policy="gated",
)

CONFIGURATION: Final[dict[str, Any]] = {
    "estimator": "LTMLE",
    "law": {
        "c_v": LAW.c_v,
        "c_s": LAW.c_s,
        "gamma": LAW.gamma,
        "strata": LAW.strata,
        "psus_per_stratum": laws.S2_PER_STRATUM,
        "units_per_psu": laws.UNITS,
        "sampled_per_psu": LAW.sampled,
        "truths": dict(TRUTHS),
    },
    "fit": "in sample (n_folds=1); BinaryCellLogistic at every node; reference 'never'",
    "cells": {
        name: {
            "strata": cell.strata,
            "psus_per_stratum": cell.per_stratum,
            "n": cell.n,
            "design_df": cell.design_df,
            "arms": dict(cell.arms),
            "replicates": cell.replicates,
        }
        for name, cell in CELLS.items()
    },
    "controls": {name: list(rule) for name, rule in CONTROLS.items()},
    "identities": {
        "rows": dict(IDENTITY_ARMS),
        "reason": "two PSUs per stratum: BRR and JKn give one variance of a linear curve",
        "arithmetic_witnesses": ["jkn_with_jk1_constants"],
        "constant_evidence": (
            "linearized_jkn rests on linearized_brr's number; that the JKn constants are read "
            "is shown by the arithmetic witness jkn_with_jk1_constants, exact on every draw"
        ),
    },
    "sized_arms": list(sized_arms(CELLS["L31"])),
    "withheld_rate": WITHHELD_RATE,
    "expected_withheld_share": dict(EXPECTED_WITHHELD_SHARE),
    "arm_target": ARM_TARGET,
    "pilot_draws": PILOT_DRAWS,
    "pilot_refit_draws": PILOT_REFIT_DRAWS,
    "pilot_dir": str(PILOT_DIR.relative_to(ROOT)),
    "extend_confidence": EXTEND_CONFIDENCE,
    "pilot_extension_cap": PILOT_EXTENSION_CAP,
    "pilot_coverage_screen": PILOT_COVERAGE_SCREEN,
    "pilot_bias_screen": PILOT_BIAS_SCREEN,
    "pilot_read": PILOT_READ,
    "pilot_files": pilot_file_hashes(),
    "red_reading": dict(RED_READING),
    "primary_replicates": PRIMARY_REPLICATES,
    "budget_cpu_hours": BUDGET_CPU_HOURS,
    "reference": (
        "none at this declaration: an R comparator follows in a later, non-blocking X2 PR"
    ),
}


# ----------------------------------------------------------------------------- primary


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """One draw of the primary's L31 layout with its exact truths."""
    del scenario, n
    return LAW.draw(seed), {name: TRUTHS[name] for name in PRIMARY_ESTIMANDS}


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
    built = build_designs(frame)
    result = _fit(longitudinal_data(built, "BRR"), replicate_seed(STUDY, scenario, replicate))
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
    """Every replication of the primary: (L) BRR on the L31 layout.

    At the declared count it refuses until the pilot is read, so a declared run stops before
    the primary spends its fits.
    """
    if replicates == PRIMARY_REPLICATES and not PILOT_READ:
        raise RuntimeError(f"{SLUG} is declared and not piloted: the primary waits for PILOT_READ")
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


PRIMARY_N: Final[int] = CELLS["L31"].n


# ------------------------------------------------------------------------------- pilot


def pilot_plan(
    draws: int = PILOT_DRAWS, refit_draws: int = PILOT_REFIT_DRAWS
) -> dict[tuple[str, str], tuple[int, int]]:
    """Each part's pilot draw range: ``linearized`` to ``draws``, each refit to ``refit_draws``."""
    return {
        ("L31", part): (0, draws if part == "linearized" else refit_draws)
        for part in parts(CELLS["L31"])
    }


def run_pilot(
    output: Path,
    *,
    draws: int = PILOT_DRAWS,
    refit_draws: int = PILOT_REFIT_DRAWS,
    n_jobs: int = STUDY_JOBS,
) -> None:
    """The pilot on the ``"pilot"`` stream (:func:`pilot_plan`), timed.

    Writes ``pilot-rows.csv.gz`` (every property row, each key's CPU seconds on its first
    row), ``pilot-reading.csv`` (:func:`pilot_reading`), ``pilot-controls.csv``
    (:func:`control_reading`) and ``pilot-decision.csv`` (:func:`pilot_decision`) into
    ``output``. A restart resumes from the checkpoints the shared runner keeps under ``output``.
    """
    from tests.studies import replicate_weight_ltmle_properties as properties
    from tests.studies.evidence import property_failures

    output.mkdir(parents=True, exist_ok=True)
    with (
        replication.checkpoints(output / "checkpoints"),
        replication.recording(IMPLEMENTATION, witness=properties.PROPERTY_WITNESS) as recorded,
    ):
        rows = properties.generate_property_rows(
            n_jobs=n_jobs, plan=pilot_plan(draws, refit_draws), stream="pilot", timed=True
        )
    records = property_failures.frame(recorded)
    if records is not None:
        records.to_csv(output / "pilot-failures.csv", index=False)
    rows = property_failures.stamp(rows, records)
    rows.to_csv(output / "pilot-rows.csv.gz", index=False)
    write_pilot_reading(rows, output)


def write_pilot_reading(rows: pd.DataFrame, output: Path) -> None:
    """The pilot's three reading files from its rows (the post-pilot test recomputes them)."""
    reading = pilot_reading(rows)
    controls = control_reading(rows)
    reading.to_csv(output / "pilot-reading.csv", index=False)
    controls.to_csv(output / "pilot-controls.csv", index=False)
    pilot_decision(reading, controls).to_csv(output / "pilot-decision.csv", index=False)


def main(argv: Sequence[str] | None = None) -> None:
    """``python -m tests.studies.replicate_weight_ltmle --pilot DIR [--draws N]
    [--refit-draws M] [--jobs J]``."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=PILOT_DRAWS)
    parser.add_argument("--refit-draws", type=int, default=PILOT_REFIT_DRAWS)
    parser.add_argument("--jobs", type=int, default=STUDY_JOBS)
    args = parser.parse_args(argv)
    run_pilot(args.pilot, draws=args.draws, refit_draws=args.refit_draws, n_jobs=args.jobs)


if __name__ == "__main__":  # pragma: no cover - the pilot's entry point
    main()


__all__ = [
    "CELLS",
    "CONFIGURATION",
    "PROPERTY_REPLICATES",
    "STUDY",
    "BinaryCellLogistic",
    "draw_and_fit",
    "fit_rows",
    "run_pilot",
]
