r"""Declared evidence for survey replicate-weight variances of LTMLE (X2 S2).

**Status: declared, not yet piloted.** The record is not registered, and every longitudinal
replicate fit reads ``experimental`` until the declared run registers it. The pilot
(:func:`run_pilot`, ``python -m tests.studies.replicate_weight_ltmle --pilot DIR``) measures what
the declaration reads (:data:`PILOT_READ`), plan rev 6 section 5.2 and ``plan-pr2.md``
section 6 in the plans repository.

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
  the strata: its 99% lower end at least 1.05), and the mutation ``jkn_with_jk1_constants``
  (JKn columns read with JK1's constant :math:`(R-1)/R` and unit rscales, expected ratio
  :math:`\sqrt{2\cdot 61/62} = 1.40`: its lower end above 1.20).

**Sizing.** R = :data:`PROPERTY_REPLICATES` = 5,600 (plan 5.2). At df 31 and the law's bounded
curve, G0 passes with probability 0.9993 per arm at :math:`c_4(31)` (``size.py``); the pilot
measures each positive's SE-ratio centre and kurtosis on its own draws, and
:func:`g0_pass_at_pilot` recomputes the pass at the pilot's centre and SE before the declared
run. A positive whose predictive pass falls below :data:`ARM_TARGET` stops the declaration for
diagnosis, as S1's ``diagnose`` route does.
"""

from __future__ import annotations

import argparse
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
#: The pilot's draws on the ``"pilot"`` stream, every part.
PILOT_DRAWS: Final[int] = 400
#: The declared per-arm G0 pass the pilot's centre must support (S1's cell target).
ARM_TARGET: Final[float] = 0.90
#: Whether the pilot is read into this declaration: the declared run refuses until it is.
PILOT_READ: Final[bool] = False

#: The withheld-refit share an (R) arm may show and stay a positive (S1's rule).
WITHHELD_RATE: Final[float] = s1.WITHHELD_RATE
IID_CONTROL_CEILING: Final[float] = 0.80
CLUSTER_WITNESS_FLOOR: Final[float] = 1.05
JKN_MUTATION_FLOOR: Final[float] = 1.20
#: The declared budget: 5,600 x (1 + 32 + 62) fits at 0.3 s, a 3 CPU-h pilot and 25% margin.
BUDGET_CPU_HOURS: Final[float] = 60.0
PILOT_CPU_HOURS: Final[float] = 3.0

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
CONTROLS: Final[dict[str, tuple[str, Literal["below", "at_least", "above"], float]]] = {
    "iid_control": ("linearized_brr", "below", IID_CONTROL_CEILING),
    "cluster_ic_witness": ("linearized_brr", "at_least", CLUSTER_WITNESS_FLOOR),
    "jkn_with_jk1_constants": ("linearized_jkn", "above", JKN_MUTATION_FLOOR),
}
POSITIVE: Final[str] = "positive"
CONTROL: Final[str] = "control"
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
    formula SD of the SE ratio at df 31 and the pilot's kurtosis of the SE.
    """
    sd = s1.se_ratio_sd(PROPERTY_REPLICATES, 31.0, kurtosis, bootstrap=False)
    return s1.g0_pass_at(centre, sd, centre_se)


def pilot_reading(rows: pd.DataFrame, resamples: int = 500, seed: int = 0) -> pd.DataFrame:
    """Each positive's SE-ratio centre, its bootstrap SE, its SE kurtosis and predictive pass.

    ``rows`` are the pilot's property rows. The centre is the shown draws' mean SE over the
    SD of their estimates; its SE is a bootstrap over draws.
    """
    rng = np.random.default_rng(seed)
    out = []
    for arm in (*LINEARIZED, *REFIT):
        group = rows.loc[rows["cell"] == cell_name("L31", arm)]
        shown = group.loc[group["withheld"] == 0]
        se = shown["std_error"].to_numpy(dtype=float)
        psi = shown["estimate"].to_numpy(dtype=float)
        if len(shown) < 3:
            out.append({"arm": arm, "draws": len(group), "shown": len(shown)})
            continue
        centre = float(se.mean() / psi.std(ddof=1))
        boots = []
        for _ in range(resamples):
            pick = rng.integers(0, len(se), len(se))
            boots.append(se[pick].mean() / psi[pick].std(ddof=1))
        centre_se = float(np.std(boots, ddof=1))
        kurtosis = float(stats.kurtosis(se, fisher=False))
        out.append(
            {
                "arm": arm,
                "draws": len(group),
                "shown": len(shown),
                "withheld_share": 1.0 - len(shown) / len(group),
                "centre": centre,
                "centre_se": centre_se,
                "c4": s1.c4(31.0),
                "kurtosis": kurtosis,
                "g0_pass": g0_pass_at_pilot(centre, centre_se, kurtosis),
                "cpu_seconds": float(group["cpu_seconds"].sum())
                if "cpu_seconds" in group
                else math.nan,
            }
        )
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
    "withheld_rate": WITHHELD_RATE,
    "arm_target": ARM_TARGET,
    "pilot_draws": PILOT_DRAWS,
    "pilot_read": PILOT_READ,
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


def run_pilot(output: Path, *, draws: int = PILOT_DRAWS, n_jobs: int = STUDY_JOBS) -> None:
    """The pilot on the ``"pilot"`` stream: every part to ``draws`` draws, timed.

    Writes ``pilot-rows.csv.gz`` (every property row, each key's CPU seconds on its first
    row), ``pilot-reading.csv`` (:func:`pilot_reading`) and ``pilot-controls.csv``
    (:func:`control_reading`) into ``output``. A restart resumes from the checkpoints the
    shared runner keeps under ``output``.
    """
    from tests.studies import replicate_weight_ltmle_properties as properties
    from tests.studies.evidence import property_failures

    output.mkdir(parents=True, exist_ok=True)
    with (
        replication.checkpoints(output / "checkpoints"),
        replication.recording(IMPLEMENTATION, witness=properties.PROPERTY_WITNESS) as recorded,
    ):
        rows = properties.generate_property_rows(
            n_jobs=n_jobs, budget=draws, stream="pilot", timed=True
        )
    records = property_failures.frame(recorded)
    if records is not None:
        records.to_csv(output / "pilot-failures.csv", index=False)
    rows = property_failures.stamp(rows, records)
    rows.to_csv(output / "pilot-rows.csv.gz", index=False)
    pilot_reading(rows).to_csv(output / "pilot-reading.csv", index=False)
    control_reading(rows).to_csv(output / "pilot-controls.csv", index=False)


def main(argv: Sequence[str] | None = None) -> None:
    """``python -m tests.studies.replicate_weight_ltmle --pilot DIR [--draws N] [--jobs J]``."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=PILOT_DRAWS)
    parser.add_argument("--jobs", type=int, default=STUDY_JOBS)
    args = parser.parse_args(argv)
    run_pilot(args.pilot, draws=args.draws, n_jobs=args.jobs)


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
