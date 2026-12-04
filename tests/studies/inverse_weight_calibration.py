r"""Evidence for the inverse-weight calibration and the balance null bands (``inverse-weight-calibration``).

The subject is not an estimator but two readings a point TMLE fit prints about its own
treatment mechanism (X132 plan rev 13, section 5, plans repository):

- :func:`cleverly.validation.inverse_weight_calibration`: per arm, the binned moments
  :math:`M_g = \sum_i w_i (1\{A_i = a\}/s_i - 1)` of the out-of-fold score in groups of the
  score, tested by a null-centred Wald statistic referred to its law under redraws of the
  indicator from the score (the chi-square reference on clustered fits and above the work
  cap), in one Bonferroni family with the calibration slopes
  (:mod:`cleverly.validation._weight_calibration`);
- the null bands of :func:`cleverly.sensitivity.covariate_balance`: each weighted SMD against
  its law under redraws of the treatment from the score, the clustered or large-call normal
  reference where the redraws do not serve (:mod:`cleverly.sensitivity._balance_bands`).

The study validates the readings, not any learner: the oracle arms return the law's
propensity, the logistic arms a correctly specified (L0) or deliberately misspecified (L1, L2)
main-terms logistic model, and the default-library arm (C5) is information only.

**Laws** (:mod:`tests.studies._inverse_weight_laws`): L0, LC (clustered), LW (weighted), L1
(omitted interaction, weak overlap), L2 (omitted interaction, moderate overlap), LH (16 null
covariates), all at ``n = 2000`` with ten-fold cross-fitting, L0 with 16 null covariates at
``n = 10^5`` for the balance large-call fallback (B2N), and L1's oracle score at ``n = 10^5``
for the inverse-weight large-call fallback (S1N, the statistic alone, no fit).

**Fit groups.** A cell reads one group of fits; several cells read the same fits, as the plan
declares (S2, C4, B1 and B2 read S1's fits; S3c and B2C read S3's; M1 and B2L read F1's; C1 and
C2 read D1's; C3b reads C3's). Each group draws from its own named stream (:data:`STREAMS`);
P0 and smokes draw from :data:`PILOT_STREAM` and :data:`SMOKE_STREAM`, which no declared group
reads.

=========  =====  =============================  ======  =========================================
group      law    treatment learner              R       cells
=========  =====  =============================  ======  =========================================
L0_oracle  L0     oracle                         16,000  S1, S2, C4, B1, B2
LC_oracle  LC     oracle, fitted with clusters   40,000  S3, S3c, B2C (m = 2 and m = 4)
LW_oracle  LW     oracle, fitted with weights    3,200   S4
L0_logit   L0     main-terms logistic            2,000   F1, M1, B2L
L1_logit   L1     main-terms logistic            1,000   D1, C1, C2
L2_logit   L2     main-terms logistic            1,000   B3
LH_logit   LH     main-terms logistic on all 18  1,000   C3, C3b
L0_flex    L0     the package default library    300     C5
large      L0H    oracle, n = 10^5, three fits   5,000   B2N (m = 4, m = 20, bound 0.05, control)
L1_large   L1     oracle score alone, n = 10^5   40,000  S1N (gated: P0-d admitted the gated form)
=========  =====  =============================  ======  =========================================

**Gates** (plan 5.3): one-sided 99% Clopper-Pearson bounds, ``beta.ppf(0.99, k + 1, R - k)`` for
a ceiling and ``beta.ppf(0.01, k, R - k + 1)`` for a floor; B1 reads the 99% percentile bootstrap
interval of the ratio of the mean null-form SE of ``W1`` to the SD of its SMD, inside
[0.93, 1.07]. A reading the fit cannot make (an untested member, a table without bands) counts
on the unfavourable side of its gate: a rejection under a ceiling, none under a floor.

**Declared state.** Declared from P0's rerun summary
(``tests/studies/inverse_weight_calibration_p0.json``, at ``a391964d``): floor 10, L1
interaction 0.8, ``sigma_b`` 2, L2 interaction 0.18 (:data:`DECLARED`); the redraw reference's
oracle size at ``0.0125`` was 0.0127 on L0 and 0.0144 on L1 (10,000 draws each, both within
P0-d's 0.01875); the large-call fallback's member rate was 0.0128 (upper bound 0.0157,
:data:`S1N_ADMISSION`), so S1N takes the gated form at R = 40,000. The sizing (plan 5.3, rev 13.3) averages each gated cell's pass probability over
the pilot's uncertainty: the beta-binomial mass of its passing counts under the Jeffreys posterior
of its P0 count, B1's over a normal law on its ratio with P0-g's bootstrap SD, and a cell exact on
the oracle score (:data:`EXACT_LIMITS`) at ``min(P0 rate, limit)``. The product of those averages
over every gated cell must reach :data:`FAMILY_PASS`. L0_oracle rises from the plan's 3,200 to
16,000 (for B1) and LC_oracle to 40,000 (for B2C at ``m = 4``, P0-h's LC count 120 of 2,000):
product 0.952. At the rev 13.2 counts (3,200 and 5,600, sized at P0's point rates) it is 0.68.
The design test (``tests/unit/test_inverse_weight_calibration_design.py``) recomputes it.

**M1** is a control of the seam between the observed statistic and its reference: the
mutation changes only the observed moment (``_observed_moment``), so M1 shows that the reading
routes its statistic through that seam and that the redraw reference is live and detects a
mismatch. A wrong arm weight used consistently in both would not show in any cell here; the
arm weight is witnessed by the unit tests in ``tests/unit/test_weight_calibration.py``
(``test_the_arm_one_denominator_is_its_own_score``,
``test_only_the_miscalibrated_arm_column_moves``,
``test_reading_the_arm_column_off_by_one_fails_the_arm_witness`` and
``test_the_report_reads_every_arms_own_column``).

**Lost fits.** A rate cell imputes lost fits exactly (every split of rejections). B1 fills them
with the shared SE-ratio candidate set (the SEs at the survivor extremes and the SMDs at their
mean or vertex splits) and passes only if every fill passes.

**The run** (``tests/canonical/inverse_weight_calibration/regenerate.py``, a
:class:`~tests.canonical.sharded_run.ShardedRun`): ``python -m
tests.canonical.inverse_weight_calibration.regenerate --output <empty dir> --jobs <n> --shard
i/4`` on four machines, then ``--merge D1 D2 D3 D4``. A shard holds the ``i``-th contiguous
block of every group; the last also fits the primary phase. Seeds are a function of the key
alone, so the split changes no row.

**The primary phase** is a sanity row, not a reading of either test: :data:`PRIMARY_REPLICATES`
fits of L0 with the oracle treatment learner, each reporting the ATE against its exact value
(:func:`primary_truth`). It shows the fits the readings read are the fits they are declared to
be; no verdict of either reading reads it.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import math
import time
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final
from unittest import mock

import numpy as np
import pandas as pd
from scipy import optimize, stats
from threadpoolctl import threadpool_limits

from cleverly.estimators import TMLE
from cleverly.sensitivity import _balance_bands, covariate_balance
from cleverly.validation import _weight_calibration as iw
from cleverly.validation.nuisance import nuisance_diagnostics
from tests.parallel import STUDY_JOBS
from tests.studies import _inverse_weight_laws as laws
from tests.studies.evidence import replication
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS
from tests.studies.evidence.seeds import draw_replicate, replicate_seed, stream_seed
from tests.studies.point_study_helpers import initial_estimates

N: Final[int] = laws.N
PRIMARY_N: Final[int] = N
N_FOLDS: Final[int] = 10
#: The level of a single reading (S1, S3, S4, S3c, C3).
LEVEL: Final[float] = 0.05
#: The joined family of a binary fit with the known outcome: two slopes, two members.
FAMILY_SIZE: Final[int] = 4
#: The member level of C4 and P0-c/P0-d, ``0.05 / 4``.
MEMBER_LEVEL: Final[float] = LEVEL / FAMILY_SIZE
SEED: Final[int] = 2026120321
RESAMPLING_SEED: Final[int] = 2026120322
#: How closely a known learner must reproduce its law on the observed rows.
KNOWN_TOLERANCE: Final[float] = 1e-12
#: The fixed bound of B2N's third fit.
FIXED_BOUND: Final[float] = 0.05

#: The tuned constants the declared run reads: P0's decisions (P0-a to P0-c, P0-e, P0-f).
DECLARED: Final[Mapping[str, float]] = {
    "L1_interaction": 0.8,
    "LC_sigma_b": 2.0,
    "L2_interaction": 0.18,
}

#: Why a declared run is refused, or ``""`` once the pre-run decisions are made.
DECLARATION_PENDING: Final[str] = ""

#: P0-d's 99% upper bound on the large-call fallback's member-level rejection at ``0.0125``
#: (128 of 10,000 L1 oracle draws at ``n = 10^5``), which sets S1N's form (plan 2.3). At most
#: 0.01875: gated at that ceiling, R = 40,000. At most 0.04: the descriptive form, gated at a
#: ceiling of 0.05, R = 10,000. Above: recorded, no gate.
S1N_ADMISSION: Final[float | None] = 0.015665577098133366
#: The admission edges and ceilings of S1N's forms.
S1N_GATED_CEILING: Final[float] = 0.01875
S1N_DESCRIPTIVE_EDGE: Final[float] = 0.04
S1N_DESCRIPTIVE_CEILING: Final[float] = 0.05


def s1n_form(admission: float | None = S1N_ADMISSION) -> tuple[str, float | None, int]:
    """S1N's ``(rule, bound, R)`` from P0-d's upper bound (plan 2.3, 5.3).

    Before P0 the gated form is declared, as the plan's first branch; P0's bound replaces it.
    """
    if admission is None or admission <= S1N_GATED_CEILING:
        return "ceiling", S1N_GATED_CEILING, 40_000
    if admission <= S1N_DESCRIPTIVE_EDGE:
        return "ceiling", S1N_DESCRIPTIVE_CEILING, 10_000
    return "reading", None, 10_000


def large_call_form(admission: float | None = S1N_ADMISSION) -> str | None:
    """The library's large-call form that P0-d's upper bound admits (plan 2.3).

    ``None`` before P0-d measures the fallback; then ``"gated"`` at or below the gated ceiling,
    ``"descriptive"`` at or below the descriptive edge, else ``"no_p_value"``. The library's
    ``_LARGE_CALL_FORM`` must equal this once the admission is set, and stays ``"descriptive"``
    until then.
    """
    if admission is None:
        return None
    if admission <= S1N_GATED_CEILING:
        return "gated"
    if admission <= S1N_DESCRIPTIVE_EDGE:
        return "descriptive"
    return "no_p_value"


# ---- fit groups ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class Group:
    """One group of fits that one or more cells read.

    Parameters
    ----------
    name : str
        The group id.
    law : str
        The law it draws (:data:`tests.studies._inverse_weight_laws.LAWS`).
    learner : str
        ``"oracle"``, ``"logistic"`` or ``"library"`` (the package default).
    replicates : int
        Its declared fits.
    balance : tuple of str
        The balance calls each fit makes (:data:`BALANCE_CALLS`).
    inverse_weight : bool
        Whether each fit reads the inverse-weight calibration.
    large : bool
        Whether a key is the large-call fallback's three fits at ``n = 10^5``.
    alone : bool
        Whether a key is the inverse-weight statistic alone at ``n = 10^5`` through the large-call
        fallback (S1N): a draw and the shipped member, no fit.
    """

    name: str
    law: str
    learner: str
    replicates: int
    balance: tuple[str, ...] = ()
    inverse_weight: bool = True
    large: bool = False
    alone: bool = False

    @property
    def n(self) -> int:
        return laws.LARGE_N if self.large or self.alone else N


#: ``call -> (functions, all covariates)``: the declared functions of each balance call. Every
#: call reads the fit's own covariates, so ``bal20`` (on LH) has 18 covariate rows.
BALANCE_CALLS: Final[Mapping[str, Mapping[str, Callable[[Any], Any]]]] = {
    "bal2": {},
    "bal3": laws.PRODUCT_ONLY,
    "bal4": laws.TWO_FUNCTIONS,
    "bal20": laws.TWO_FUNCTIONS,
    "balc2": {},
    "balc4": laws.TWO_FUNCTIONS,
}

GROUPS: Final[Mapping[str, Group]] = {
    group.name: group
    for group in (
        Group("L0_oracle", "L0", "oracle", 16_000, balance=("bal2",)),
        Group("LC_oracle", "LC", "oracle", 40_000, balance=("balc2", "balc4")),
        Group("LW_oracle", "LW", "oracle", 3_200),
        Group("L0_logit", "L0", "logistic", 2_000, balance=("bal4",)),
        Group("L1_logit", "L1", "logistic", 1_000),
        Group("L2_logit", "L2", "logistic", 1_000, balance=("bal3",), inverse_weight=False),
        Group("LH_logit", "LH", "logistic", 1_000, balance=("bal20",)),
        Group("L0_flex", "L0", "library", 300, balance=("bal2", "bal4")),
        Group("large", "L0H", "oracle", 5_000, inverse_weight=False, large=True),
        Group("L1_large", "L1", "oracle", s1n_form()[2], inverse_weight=False, alone=True),
    )
}


# ---- cells --------------------------------------------------------------------------------------

CEILING: Final = "ceiling"
FLOOR: Final = "floor"
#: A floor that the lower bound must exceed strictly (S3c: "above 0.075").
ABOVE: Final = "above"
RATIO: Final = "ratio"
READING: Final = "reading"
INVERSE_WEIGHT: Final = "inverse_weight"
BALANCE: Final = "balance"


@dataclass(frozen=True)
class Cell:
    """One declared reading.

    Parameters
    ----------
    name : str
        The cell id, ``<plan cell>`` or ``<plan cell>__<reading>``.
    family : str
        :data:`INVERSE_WEIGHT` or :data:`BALANCE`.
    group : str
        The fit group it reads.
    column : str
        The per-fit record column it reads: 1 for a rejection or finding, 0 for none, ``nan``
        when the fit cannot make the reading. B1 reads ``w1_smd`` and ``w1_se``.
    rule : str
        :data:`CEILING`, :data:`FLOOR`, :data:`ABOVE`, :data:`RATIO` or :data:`READING`.
    bound : float or None
        The ceiling or floor; for B1 the band's lower end (the upper is ``2 - bound``).
    """

    name: str
    family: str
    group: str
    column: str
    rule: str
    bound: float | None = None

    @property
    def replicates(self) -> int:
        return GROUPS[self.group].replicates

    @property
    def gated(self) -> bool:
        return self.rule != READING


#: The ceiling of every size cell, the any-finding ceiling of S2 and F1, and the floors.
SIZE_CEILING: Final[float] = 0.075
RULE_CEILING: Final[float] = 0.05
DETECTION_FLOOR: Final[float] = 0.80
CONTROL_FLOOR: Final[float] = 0.50
#: B1's band on the bootstrap interval of the SE ratio, and its bootstrap.
RATIO_BAND: Final[tuple[float, float]] = (0.93, 1.07)
RATIO_CONFIDENCE: Final[float] = 0.99
RATIO_BOOTSTRAP: Final[int] = 4_000

CELLS: Final[Mapping[str, Cell]] = {
    cell.name: cell
    for cell in (
        Cell("S1", INVERSE_WEIGHT, "L0_oracle", "p1_rej", CEILING, SIZE_CEILING),
        Cell("S2", INVERSE_WEIGHT, "L0_oracle", "iw_any", CEILING, RULE_CEILING),
        Cell("S3", INVERSE_WEIGHT, "LC_oracle", "p1_rej", CEILING, SIZE_CEILING),
        Cell("S3c", INVERSE_WEIGHT, "LC_oracle", "p1_nocross_rej", ABOVE, SIZE_CEILING),
        Cell("S4", INVERSE_WEIGHT, "LW_oracle", "p1_rej", CEILING, SIZE_CEILING),
        Cell("F1", INVERSE_WEIGHT, "L0_logit", "iw_any", CEILING, RULE_CEILING),
        Cell("M1", INVERSE_WEIGHT, "L0_logit", "iw_mut_any", FLOOR, DETECTION_FLOOR),
        Cell("D1", INVERSE_WEIGHT, "L1_logit", "iw_any", FLOOR, DETECTION_FLOOR),
        Cell("B1", BALANCE, "L0_oracle", "w1_smd", RATIO, RATIO_BAND[0]),
        Cell("B2", BALANCE, "L0_oracle", "bal2_any", CEILING, SIZE_CEILING),
        Cell("B2C__m2", BALANCE, "LC_oracle", "balc2_any", CEILING, SIZE_CEILING),
        Cell("B2C__m4", BALANCE, "LC_oracle", "balc4_any", CEILING, SIZE_CEILING),
        Cell("B2N__m4", BALANCE, "large", "lg4_any", CEILING, SIZE_CEILING),
        Cell("B2N__m20", BALANCE, "large", "lg20_any", CEILING, SIZE_CEILING),
        Cell("B2N__bound", BALANCE, "large", "lgb_any", CEILING, SIZE_CEILING),
        Cell("B2N__control", BALANCE, "large", "lgb_control", FLOOR, CONTROL_FLOOR),
        Cell("B2L", BALANCE, "L0_logit", "bal4_any", CEILING, SIZE_CEILING),
        Cell("B3", BALANCE, "L2_logit", "b3_finding", FLOOR, DETECTION_FLOOR),
        Cell("C1", INVERSE_WEIGHT, "L1_logit", "slope_finding", READING),
        Cell("C2", INVERSE_WEIGHT, "L1_logit", "unweighted_any", READING),
        Cell("C3__member", INVERSE_WEIGHT, "LH_logit", "p1_rej", READING),
        Cell("C3__rule", INVERSE_WEIGHT, "LH_logit", "iw_any", READING),
        Cell("C3__slope", INVERSE_WEIGHT, "LH_logit", "slope_any", READING),
        Cell("C3b", BALANCE, "LH_logit", "bal20_any", READING),
        Cell("C5__rule", INVERSE_WEIGHT, "L0_flex", "iw_any", READING),
        Cell("C5__balance2", BALANCE, "L0_flex", "bal2_any", READING),
        Cell("C5__balance4", BALANCE, "L0_flex", "bal4_any", READING),
        Cell("C4", INVERSE_WEIGHT, "L0_oracle", "p1_rej_member", READING),
        Cell("C4__cluster", INVERSE_WEIGHT, "LC_oracle", "p1_rej_member", READING),
        Cell("C4__learned", INVERSE_WEIGHT, "L0_logit", "p1_rej_member", READING),
        Cell("S1N", INVERSE_WEIGHT, "L1_large", "p1_large_rej", *s1n_form()[:2]),
    )
}

#: The validation-grid rows the verdict cells register (plan 5.3).
GRID_ROWS: Final[Mapping[str, tuple[str, ...]]] = {
    "point inverse-weight calibration": (
        "S1",
        "S2",
        "S3",
        "S3c",
        "S4",
        "F1",
        "D1",
        "M1",
        *(("S1N",) if s1n_form()[0] == CEILING else ()),
    ),
    "point balance bands": (
        "B1",
        "B2",
        "B2C__m2",
        "B2C__m4",
        "B2N__m4",
        "B2N__m20",
        "B2N__bound",
        "B2N__control",
        "B2L",
        "B3",
    ),
}

PROPERTY_CELLS: Final[Mapping[str, tuple[str, ...]]] = {
    family: tuple(name for name, cell in CELLS.items() if cell.family == family)
    for family in (INVERSE_WEIGHT, BALANCE)
}


def cells_of(group: str) -> tuple[Cell, ...]:
    """The cells that read one group's fits."""
    return tuple(cell for cell in CELLS.values() if cell.group == group)


def fits() -> int:
    """The declared run's fits (a large key is three fits; a statistic-alone key none)."""
    return sum(g.replicates * (3 if g.large else 0 if g.alone else 1) for g in GROUPS.values())


# ---- seeds --------------------------------------------------------------------------------------

#: The named stream of each declared group. No other group, the pilot or a smoke reads one.
STREAMS: Final[Mapping[str, str]] = {name: f"x132-{name}" for name in GROUPS}
PILOT_STREAM: Final[str] = "x132-p0"
SMOKE_STREAM: Final[str] = "x132-smoke"

PRIMARY_SCENARIO: Final[str] = "L0"
PRIMARY_ESTIMAND: Final[str] = "ate"
PRIMARY_REPLICATES: Final[int] = 1_000
SCENARIOS: Final[Mapping[str, tuple[str, ...]]] = {PRIMARY_SCENARIO: (PRIMARY_ESTIMAND,)}
SUBJECT: Final[str] = "cleverly-inverse-weight-calibration"
#: The published table of every cell's count, rate, bound and verdict (:func:`gate_verdicts`).
GATES_ARTIFACT: Final[str] = "gates.csv"

STUDY = StudyRecord(
    name="inverse-weight calibration",
    slug="inverse-weight-calibration",
    artifacts=ROOT / "tests" / "canonical" / "inverse_weight_calibration",
    document="docs/technical-reference/method-evidence/inverse-weight-calibration.md",
    anchor="inverse-weight-calibration",
    scenarios=SCENARIOS,
    replicates=PRIMARY_REPLICATES,
    n=N,
    seed=SEED,
    resampling_seed=RESAMPLING_SEED,
    margins=Margins(),
    implementation=SUBJECT,
    reference=None,
    failure_bound={SUBJECT: 0.01},
    modules=(
        "tests/studies/inverse_weight_calibration.py",
        "tests/studies/inverse_weight_calibration_properties.py",
        "tests/studies/_inverse_weight_laws.py",
        "tests/studies/evidence/properties.py",
        "tests/studies/evidence/property_verdicts.py",
        "tests/studies/evidence/schema.py",
        "tests/studies/evidence/seeds.py",
        "tests/studies/point_study_helpers.py",
    ),
    runner_module="tests.studies.inverse_weight_calibration",
    properties_module="tests.studies.inverse_weight_calibration_properties",
    property_cells=PROPERTY_CELLS,
    property_artifacts=(GATES_ARTIFACT,),
    publication_policy="gated",
)

CONFIGURATION: Final[Mapping[str, Any]] = {
    "fit": "TMLE(n_folds=10, estimands=('ate',), random_state=<fit seed>) at n = 2000 (10^5 "
    "for the large group); the outcome learner returns the known regression",
    "outcome": "Y ~ Bernoulli(expit(0.5 A + 0.5 W1 - 0.25))",
    "declared": dict(DECLARED),
    "floor": iw.IW_FLOOR,
    "groups": {
        name: {
            "law": group.law,
            "learner": group.learner,
            "replicates": group.replicates,
            "balance": list(group.balance),
            "inverse_weight": group.inverse_weight,
            "n": group.n,
        }
        for name, group in GROUPS.items()
    },
    "cells": {
        name: {"group": cell.group, "column": cell.column, "rule": cell.rule, "bound": cell.bound}
        for name, cell in CELLS.items()
    },
    "gates": "one-sided 99% Clopper-Pearson; B1 99% percentile bootstrap in [0.93, 1.07]",
    "unreadable": "a rejection under a ceiling, none under a floor",
    "streams": dict(STREAMS),
}


def _digest(*labels: str | int) -> int:
    joined = "\x1f".join(str(label) for label in labels)
    return int.from_bytes(hashlib.blake2b(joined.encode("utf-8"), digest_size=8).digest(), "big")


def sample_seed(stream: str, group: str, index: int) -> int:
    """The 64-bit draw seed of replicate ``index`` of ``group`` (a declared or pilot group)."""
    sequence = np.random.SeedSequence(
        entropy=SEED, spawn_key=(_digest("sample", stream, group, index),)
    )
    return int(sequence.generate_state(1, dtype=np.uint64)[0])


def fit_seed(stream: str, group: str, index: int) -> int:
    """The fit's ``random_state`` (its folds) for one key: a separate 32-bit stream."""
    return stream_seed(STUDY, "fit", stream, group, index)


def redraw_seed(stream: str, group: str, index: int) -> int:
    """The redraw seed of a statistic-alone key's inverse-weight members (P0-d)."""
    return stream_seed(STUDY, "redraw", stream, group, index)


def balance_seed(stream: str, group: str, index: int) -> int:
    """The ``random_state`` of a key's balance calls: their redraws, a third stream."""
    return stream_seed(STUDY, "balance", stream, group, index)


# ---- the fit ------------------------------------------------------------------------------------


def treatment_learner(law: str, learner: str, value: float) -> Any:
    """The group's treatment learner; ``None`` is the package default library."""
    if learner == "oracle":
        return laws.OracleTreatment(law, value)
    if learner == "logistic":
        return laws.MainTermsLogistic()
    if learner == "library":
        return None
    raise ValueError(f"unknown treatment learner {learner!r}")


def fit(
    law_name: str,
    learner: str,
    frame: pd.DataFrame,
    seed: int,
    value: float,
    *,
    covariates: Sequence[str] | None = None,
    g_bounds: Any = "auto",
) -> Any:
    """The declared cross-fitted TMLE of one sample, with the known outcome regression.

    Clustered laws pass the cluster as ``id``, weighted laws their weights. A known learner
    must reproduce its law on the observed rows.
    """
    law = laws.LAWS[law_name]
    chosen = list(law.covariates if covariates is None else covariates)
    options: dict[str, Any] = {}
    if law.clustered:
        options["id"] = laws.CLUSTER
    if law.weighted:
        options["weights"] = laws.WEIGHT
    # The default library (C5) fits gradient boosting and forests; one thread per worker, so
    # ``--jobs`` does not oversubscribe the cores (the declared run also holds every thread
    # variable at 1).
    threads = threadpool_limits(limits=1) if learner == "library" else contextlib.nullcontext()
    with warnings.catch_warnings(), threads:
        warnings.simplefilter("ignore")
        result = (
            TMLE(
                outcome_learner=laws.KnownOutcome(),
                treatment_learner=treatment_learner(law_name, learner, value),
                n_folds=N_FOLDS,
                estimands=("ate",),
                g_bounds=g_bounds,
                random_state=seed,
            )
            .fit(
                frame,
                outcome=laws.OUTCOME,
                treatment=laws.TREATMENT,
                covariates=chosen,
                **options,
            )
            .single()
        )
    w1 = frame["W1"].to_numpy(dtype=float)
    treatment = frame[laws.TREATMENT].to_numpy(dtype=float)
    outcome = np.asarray(result.nuisance.outcome.observed, dtype=float)
    if np.max(np.abs(outcome - laws.qbar(treatment, w1))) > KNOWN_TOLERANCE:
        raise RuntimeError("the known outcome learner does not reproduce the law's regression")
    if learner == "oracle":
        score = np.asarray(result.nuisance.propensity.arm(1.0), dtype=float)
        expected = laws.oracle_score(law, w1, frame["W2"].to_numpy(dtype=float), value)
        if np.max(np.abs(score - expected)) > KNOWN_TOLERANCE:
            raise RuntimeError("the oracle treatment learner does not reproduce the law's pi0")
    return result


# ---- one fit's reading --------------------------------------------------------------------------

#: The floor P0 and the declared run read: the shipped ``IW_FLOOR``, fixed at 10 by rev 8's
#: P0 (plan 2.2). Its fields keep the floor in their names (``p1_f10``).
FLOORS: Final[tuple[float, ...]] = (iw.IW_FLOOR,)

IW_FIELDS: Final[tuple[str, ...]] = (
    "p1",
    "p0",
    "df1",
    "p1_rej",
    "p1_rej_member",
    "iw_family",
    "iw_any",
    "slope",
    "slope_se",
    "slope_finding",
    "slope_any",
    "low1",
    "p1_nocross",
    "p1_nocross_rej",
    "iw_mut_any",
    "pu1",
    "pu0",
    "unweighted_any",
    "clipped_share",
    *(f"{name}_f{floor:g}" for floor in FLOORS for name in ("p1", "p0", "low1", "iw_any")),
)
#: S1N's fields: the large-call fallback's p-value of ``propensity[1]`` and its rejection at the
#: member level.
ALONE_FIELDS: Final[tuple[str, ...]] = ("p1_large", "p1_large_rej")
BALANCE_FIELDS: Final[tuple[str, ...]] = (
    *(f"{call}_{field}" for call in BALANCE_CALLS for field in ("any", "family", "normal_any")),
    "w1_smd",
    "w1_se",
    "b3_finding",
)
LARGE_FIELDS: Final[tuple[str, ...]] = (
    "lg4_any",
    "lg20_any",
    "lgb_any",
    "lgb_control",
    "lgb_clipped",
)
RECORD_COLUMNS: Final[tuple[str, ...]] = (
    "group",
    "law",
    "replicate",
    "stream",
    "n",
    "value",
    "sample_seed",
    "fit_seed",
    "seconds",
    *IW_FIELDS,
    *BALANCE_FIELDS,
    *LARGE_FIELDS,
    *ALONE_FIELDS,
)


def _flag(condition: bool | None) -> float:
    """1.0, 0.0, or ``nan`` when the reading cannot be made (``None``)."""
    return math.nan if condition is None else float(bool(condition))


def _below(p: float, level: float) -> float:
    return math.nan if not math.isfinite(p) else float(p < level)


def _arm_tests(reading: iw.InverseWeightCalibration) -> tuple[iw.InverseWeightTest, ...]:
    tests = {test.name: test for test in reading.tests}
    return tests["propensity[1]"], tests["propensity[0]"]


def _lowest_is_largest(test: iw.InverseWeightTest) -> float:
    largest = test.largest
    if not test.groups or largest is None:
        return math.nan
    return float(largest is test.groups[0] or largest == test.groups[0])


def read_inverse_weight(result: Any, *, mutation: bool = True) -> dict[str, float]:
    """The inverse-weight and slope fields of one binary fit (:data:`IW_FIELDS`).

    ``mutation=False`` skips M1's mutated reading, which only M1's group feeds, and records
    ``iw_mut_any`` as ``nan``; it costs one more redraw reading per fit.
    """
    report = nuisance_diagnostics(result)
    reading = report.weight_calibration
    if reading is None:
        raise RuntimeError(f"no inverse-weight reading: {report.weight_calibration_omission}")
    one, zero = _arm_tests(reading)
    tested = one.tested and zero.tested
    found = report._findings()
    propensity = report["propensity"].metrics
    slope_flags = [f for f in found if f.code == "calibration_finding"]
    data = result.data
    treatment = np.asarray(data.treatment, dtype=float)
    weights = np.asarray(data.weights, dtype=float)
    score = np.asarray(result.nuisance.propensity.arm(1.0), dtype=float)
    indicator = (treatment == 1.0).astype(float)
    slopes = len(report._calibration_tested)
    # M1, a seam control: the observed statistic with arm 1's denominator 1/(1 - s), referred
    # to the shipped redraws (same fit seed, so the same draws as the reading's). It shows the
    # statistic goes through _observed_moment and the reference is live; the arm weight itself
    # is witnessed by the unit tests in tests/unit/test_weight_calibration.py.
    mutated = None
    if mutation:
        with laws.arm_one_mutation():
            mutated = iw.members(result, treatment_role=report.treatment_role, slopes=slopes)
    nocross = laws.nocross_p(indicator, score, weights, iw.IW_FLOOR)
    level = reading.level
    unweighted = (
        laws.unweighted_p(indicator, score, iw.IW_FLOOR),
        laws.unweighted_p(1.0 - indicator, 1.0 - score, iw.IW_FLOOR),
    )
    record: dict[str, float] = {
        "p1": one.p_value if one.tested else math.nan,
        "p0": zero.p_value if zero.tested else math.nan,
        "df1": float(one.df),
        "p1_rej": _below(one.p_value if one.tested else math.nan, LEVEL),
        "p1_rej_member": _below(one.p_value if one.tested else math.nan, MEMBER_LEVEL),
        "iw_family": float(reading.family_size),
        "iw_any": _flag(any(t.finding for t in reading.tests) if tested else None),
        "slope": float(propensity["calibration_slope"]),
        "slope_se": float(propensity["calibration_slope_se"]),
        "slope_finding": float(any(f.model.name == "propensity" for f in slope_flags)),
        "slope_any": float(bool(slope_flags)),
        "low1": _lowest_is_largest(one),
        "p1_nocross": nocross,
        "p1_nocross_rej": _below(nocross, LEVEL),
        "iw_mut_any": _flag(
            any(t.finding for t in mutated.tests)
            if mutated is not None and all(t.tested for t in _arm_tests(mutated))
            else None
        ),
        "pu1": unweighted[0],
        "pu0": unweighted[1],
        "unweighted_any": _flag(
            None if not all(map(math.isfinite, unweighted)) else min(unweighted) < level
        ),
        "clipped_share": float(one.clipped_share),
    }
    (floor,) = FLOORS
    record[f"p1_f{floor:g}"] = record["p1"]
    record[f"p0_f{floor:g}"] = record["p0"]
    record[f"low1_f{floor:g}"] = record["low1"]
    record[f"iw_any_f{floor:g}"] = record["iw_any"]
    return record


def read_alone(frame: pd.DataFrame, value: float) -> dict[str, float]:
    """S1N's fields (:data:`ALONE_FIELDS`): ``propensity[1]`` of one ``n = 10^5`` draw of L1 on
    its oracle score, through the shipped member with the work cap patched so it falls back to
    the chi-square reference (``chi_square_large``, asserted)."""
    law = laws.LAWS["L1"]
    score = laws.oracle_score(law, frame["W1"].to_numpy(), frame["W2"].to_numpy(), value)
    d = frame[laws.TREATMENT].to_numpy(dtype=float)
    p = laws.large_member_p(d, score, iw.IW_FLOOR)
    return {"p1_large": p, "p1_large_rej": _below(p, MEMBER_LEVEL)}


def _normal_any(result: Any, frame: pd.DataFrame, law: laws.Law, call: str) -> float:
    """Whether the null-form normal reference (unclustered) finds any row of one call.

    Recorded for the docs beside the redraw reference (plan P0-h): the shipped plug-in centre
    and null-form SE (:func:`~cleverly.sensitivity._balance_bands.null_form`) at
    ``z_{1 - 0.05/(2m)}`` over the call's rows.
    """
    propensity = result.nuisance.propensity
    bounds = tuple(float(v) for v in result.config.g_bounds)
    raw = np.asarray(propensity.values, dtype=float)
    clipped = np.asarray(propensity.truncate(bounds).values, dtype=float)
    matrix = laws.balance_matrix(frame, law, BALANCE_CALLS[call])
    contrast = _balance_bands.Contrast(
        propensity.column_for(1.0), (propensity.column_for(0.0),), None, (0, 1)
    )
    lay = _balance_bands.layout(raw, clipped, np.ones(len(frame)), matrix, (contrast,))
    arm = propensity.columns_for(np.asarray(result.data.treatment, dtype=float)).astype(np.int8)
    observed = _balance_bands.smd(lay, arm)[0]
    form = _balance_bands.null_form(lay, arm)
    z = _balance_bands.critical_value(matrix.shape[1])
    with np.errstate(invalid="ignore"):
        return float(np.any(np.abs(observed - form.centre) > z * form.se))


def read_balance(
    result: Any, frame: pd.DataFrame, law: laws.Law, calls: Sequence[str], seed: int
) -> dict[str, float]:
    """The balance fields of one fit's calls (:data:`BALANCE_FIELDS`)."""
    record: dict[str, float] = {}
    for call in calls:
        table = covariate_balance(result, functions=dict(BALANCE_CALLS[call]), random_state=seed)
        covered = table.family_size > 0 and table.reference is not None
        expected = "normal_clustered" if call.startswith("balc") else "randomization"
        if covered and table.reference != expected:
            raise RuntimeError(f"{call} used the {table.reference} reference, not {expected}")
        record[f"{call}_family"] = float(table.family_size)
        record[f"{call}_any"] = _flag(bool(table.findings) if covered else None)
        if not call.startswith("balc"):
            record[f"{call}_normal_any"] = _normal_any(result, frame, law, call)
        if call == "bal2":
            (row,) = (r for r in table.rows if r.covariate == "W1")
            record["w1_smd"] = float(row.smd_weighted)
            record["w1_se"] = float(row.smd_weighted_se)
        if call == "bal3":
            record["b3_finding"] = _flag(
                any(r.covariate == "W1*W2" for r in table.findings) if covered else None
            )
    return record


def _large_call(result: Any, seed: int) -> Any:
    """``covariate_balance`` with the two declared functions, through the shipped path with the
    work cap patched so that the call falls back to the large-call normal reference."""
    with mock.patch.object(_balance_bands, "_WORK_CAP", 1):
        table = covariate_balance(result, functions=dict(laws.TWO_FUNCTIONS), random_state=seed)
    if table.reference != "normal_large":
        raise RuntimeError(f"the large call used {table.reference!r}, not 'normal_large'")
    return table


#: B2N's three fits of one sample: ``(field prefix, covariates, g_bounds)``. Each balance call
#: adds the two declared functions, so the first and third have ``m = 4`` rows and the second
#: ``m = 20`` (the 18 covariates and the two functions).
LARGE_FITS: Final[tuple[tuple[str, tuple[str, ...], Any], ...]] = (
    ("lg4", ("W1", "W2"), "auto"),
    ("lg20", laws.LAWS["L0H"].covariates, "auto"),
    ("lgb", ("W1", "W2"), FIXED_BOUND),
)


def read_large(frame: pd.DataFrame, seed: int, fold_seed: int) -> dict[str, float]:
    """B2N's three fits of one ``n = 10^5`` sample of ``L0H`` (:data:`LARGE_FIELDS`).

    Every fit is cross-fitted with the oracle treatment learner, so its score is a fixed
    function of ``W``. The bound-0.05 fit's control re-reads its rows centred at 0, which the
    clip shift must make fail.
    """
    record: dict[str, float] = {}
    for key, covariates, bounds in LARGE_FITS:
        result = fit("L0H", "oracle", frame, fold_seed, 0.0, covariates=covariates, g_bounds=bounds)
        table = _large_call(result, seed)
        expected = len(covariates) + len(laws.TWO_FUNCTIONS)
        if table.family_size != expected:
            raise RuntimeError(f"{key}: family {table.family_size}, expected {expected}")
        record[f"{key}_any"] = float(bool(table.findings))
        if key == "lgb":
            z = _balance_bands.critical_value(table.family_size)
            record["lgb_control"] = float(
                any(abs(r.smd_weighted) > z * r.smd_weighted_se for r in table.rows)
            )
            truncation = result.nuisance.propensity.truncate((FIXED_BOUND, 1.0 - FIXED_BOUND))
            record["lgb_clipped"] = float(np.mean(np.asarray(truncation.units, dtype=bool)))
    return record


def group_value(group: Group, values: Mapping[str, float] = DECLARED) -> float:
    """The tuned constant of a group's law (``sigma_b``, an interaction, or 0)."""
    return laws.parameter(laws.LAWS[group.law], values)


def draw(
    group: Group, index: int, stream: str, name: str | None = None, value: float | None = None
) -> pd.DataFrame:
    """One sample of ``group``'s law for replicate ``index`` on ``stream``."""
    label = group.name if name is None else name
    chosen = group_value(group) if value is None else value
    return laws.draw(group.law, group.n, sample_seed(stream, label, index), chosen)


def key_record(
    group: Group,
    index: int,
    stream: str,
    *,
    name: str | None = None,
    value: float | None = None,
    frame: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """The per-fit record of one key: draw (unless given), fit, read.

    ``name`` labels a pilot group that reuses a declared group's design under its own name
    (so its seeds differ); ``value`` overrides the tuned constant (a P0 ladder rung).
    """
    label = group.name if name is None else name
    chosen = group_value(group) if value is None else value
    if frame is None:
        frame = draw(group, index, stream, label, chosen)
    record: dict[str, Any] = dict.fromkeys(RECORD_COLUMNS, math.nan)
    record.update(
        group=label,
        law=group.law,
        replicate=index,
        stream=stream,
        n=len(frame),
        value=chosen,
        sample_seed=sample_seed(stream, label, index),
        fit_seed=fit_seed(stream, label, index),
    )
    start = time.perf_counter()
    if group.alone:
        record["fit_seed"] = math.nan
        record.update(read_alone(frame, chosen))
    elif group.large:
        record.update(read_large(frame, balance_seed(stream, label, index), record["fit_seed"]))
    else:
        result = fit(group.law, group.learner, frame, int(record["fit_seed"]), chosen)
        if group.inverse_weight:
            record.update(read_inverse_weight(result, mutation=group.name == CELLS["M1"].group))
        record.update(
            read_balance(
                result,
                frame,
                laws.LAWS[group.law],
                group.balance,
                balance_seed(stream, label, index),
            )
        )
    record["seconds"] = time.perf_counter() - start
    return record


# ---- the primary phase --------------------------------------------------------------------------


def primary_truth() -> float:
    """The exact ATE of the known outcome: ``E[expit(0.25 + 0.5 W1) - expit(-0.25 + 0.5 W1)]``."""
    nodes, weights = np.polynomial.hermite_e.hermegauss(laws.HERMITE_NODES)
    weights = weights / weights.sum()
    return float(weights @ (laws.qbar(np.ones_like(nodes), nodes) - laws.qbar(0 * nodes, nodes)))


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """One primary sample from an explicit seed, with its exact truth."""
    if scenario not in SCENARIOS:
        raise KeyError(f"{STUDY.slug} has no scenario {scenario!r}")
    return laws.draw(scenario, n, seed, 0.0), {PRIMARY_ESTIMAND: primary_truth()}


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """Replication ``replicate`` of the primary scenario, from this study's seed."""
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def primary_rows(
    frame: pd.DataFrame, truth_map: Mapping[str, float], scenario: str, replicate: int, seed: int
) -> list[dict[str, Any]]:
    """The ATE of one L0 oracle fit as a primary row."""
    result = fit(scenario, "oracle", frame, seed, 0.0)
    estimate = result[PRIMARY_ESTIMAND]
    low, high = (float(value) for value in estimate.ci)
    reference = float(truth_map[PRIMARY_ESTIMAND])
    return [
        {
            "implementation": SUBJECT,
            "scenario": scenario,
            "replicate": replicate,
            "n": int(result.n),
            "estimand": PRIMARY_ESTIMAND,
            "truth": reference,
            "estimate": float(estimate.psi),
            "inference_estimate": float(estimate.psi),
            "std_error": float(estimate.std_error),
            "ci_lower": low,
            "ci_upper": high,
            "inference_scale": "identity",
            "covered": int(low <= reference <= high),
            "initial_estimate": float(
                initial_estimates(result, (PRIMARY_ESTIMAND,))[PRIMARY_ESTIMAND]
            ),
        }
    ]


def _primary_draw(key: tuple[str, int, int]) -> tuple[pd.DataFrame, dict[str, float]]:
    scenario, index, n = key
    return draw_scenario(scenario, n, index)


def _primary_fit(
    key: tuple[str, int, int], drawn: tuple[pd.DataFrame, dict[str, float]]
) -> list[dict[str, Any]]:
    scenario, index, _ = key
    frame, truth_map = drawn
    return primary_rows(frame, truth_map, scenario, index, replicate_seed(STUDY, scenario, index))


def draw_and_fit(*, replicates: int, n: int, n_jobs: int = STUDY_JOBS) -> replication.PhaseResult:
    """Draw and fit every primary replication of the sanity row."""
    outcomes = replication.fit_primary(
        [(scenario, index, n) for scenario in STUDY.scenarios for index in range(replicates)],
        _primary_fit,
        draw=_primary_draw,
        rows_at=None,
        n_jobs=n_jobs,
        implementation=STUDY.implementation,
        seed_of=lambda key: replicate_seed(STUDY, key[0], key[1]),
    )
    built = pd.DataFrame([row for records in outcomes.kept for row in records])
    return replication.result(outcomes, built.loc[:, list(REPLICATE_COLUMNS)])


# ---- the gates ----------------------------------------------------------------------------------


#: How far ``beta.cdf`` of a returned quantile may sit from its level before it is re-solved.
_QUANTILE_CHECK: Final[float] = 1e-7


def _beta_quantile(level: float, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``beta.ppf(level, a, b)``, re-solved by bracketing wherever ``beta.cdf`` disagrees.

    SciPy's inverse incomplete beta returns isolated wrong values for some large arguments
    (``beta.ppf(0.99, 1000, 20201)`` gives 0.125 against 0.0506 under scipy 1.18), which would
    break a gate's monotone pass set and could flip a verdict. Each quantile is checked against
    ``beta.cdf`` and re-solved by ``brentq`` where it misses.
    """
    a, b = np.broadcast_arrays(np.asarray(a, dtype=float), np.asarray(b, dtype=float))
    shape = a.shape
    a, b = a.reshape(-1), b.reshape(-1)
    with np.errstate(invalid="ignore"):
        value = np.asarray(stats.beta.ppf(level, a, b), dtype=float).copy()
        valid = (a > 0) & (b > 0)
        miss = valid & (np.abs(stats.beta.cdf(value, a, b) - level) > _QUANTILE_CHECK)
    for index in np.flatnonzero(miss):
        value[index] = optimize.brentq(
            lambda x, p=float(a[index]), q=float(b[index]): stats.beta.cdf(x, p, q) - level,
            0.0,
            1.0,
            xtol=1e-15,
        )
    return value.reshape(shape)


def upper_bound(k: int | np.ndarray, r: int) -> Any:
    """The one-sided 99% Clopper-Pearson upper bound, ``beta.ppf(0.99, k + 1, R - k)`` (1 at k = R)."""
    k = np.asarray(k)
    value = _beta_quantile(0.99, k + 1, r - k)
    return np.where(k >= r, 1.0, value)


def lower_bound(k: int | np.ndarray, r: int) -> Any:
    """The one-sided 99% Clopper-Pearson lower bound, ``beta.ppf(0.01, k, R - k + 1)`` (0 at k = 0)."""
    k = np.asarray(k)
    value = _beta_quantile(0.01, k, r - k + 1)
    return np.where(k <= 0, 0.0, value)


def passes(cell: Cell, k: int, r: int) -> bool:
    """Whether ``k`` rejections of ``r`` pass a rate cell's gate."""
    if cell.rule == CEILING:
        return bool(upper_bound(k, r) <= cell.bound)
    if cell.rule == FLOOR:
        return bool(lower_bound(k, r) >= cell.bound)
    if cell.rule == ABOVE:
        return bool(lower_bound(k, r) > cell.bound)
    raise ValueError(f"{cell.name} is not a rate gate")


@functools.lru_cache(maxsize=256)
def _passing(cell: Cell, replicates: int) -> np.ndarray:
    """The counts ``0..R`` that pass a rate cell's gate."""
    k = np.arange(replicates + 1)
    if cell.rule == CEILING:
        return np.asarray(upper_bound(k, replicates) <= cell.bound)
    if cell.rule == FLOOR:
        return np.asarray(lower_bound(k, replicates) >= cell.bound)
    if cell.rule == ABOVE:
        return np.asarray(lower_bound(k, replicates) > cell.bound)
    raise ValueError(f"{cell.name} is not a rate gate")


def pass_probabilities(cell: Cell, rates: Any, r: int | None = None) -> np.ndarray:
    """``P(gate passes)`` of a rate cell at each true rate, exact binomial over every count.

    The passing counts are contiguous (a ceiling's bound rises with ``k``, a floor's too), so
    the probability is one binomial tail.
    """
    replicates = cell.replicates if r is None else r
    ok = _passing(cell, replicates)
    rates = np.asarray(rates, dtype=float)
    if not ok.any():
        return np.zeros_like(rates)
    passing = np.flatnonzero(ok)
    first, last = int(passing[0]), int(passing[-1])
    if last - first + 1 != passing.size:
        raise RuntimeError(f"{cell.name}: the passing counts are not contiguous")
    return np.asarray(
        stats.binom.cdf(last, replicates, rates) - stats.binom.cdf(first - 1, replicates, rates)
    )


def pass_probability(cell: Cell, rate: float, r: int | None = None) -> float:
    """``P(gate passes)`` of a rate cell at a true rate, exact binomial over every count."""
    return float(pass_probabilities(cell, rate, r))


def ratio_pass_probability(ratio: float, sd_at_pilot: float, pilot: int, r: int) -> float:
    """B1's pass probability: a normal ratio estimate with SD ``sd_at_pilot sqrt(pilot / r)``
    whose 99% interval (``+/- z_0.995 SD``) must lie in :data:`RATIO_BAND`."""
    sd = sd_at_pilot * math.sqrt(pilot / r)
    z = float(stats.norm.ppf(0.5 + RATIO_CONFIDENCE / 2))
    low, high = RATIO_BAND
    top = (high - z * sd - ratio) / sd
    bottom = (low + z * sd - ratio) / sd
    return float(max(0.0, stats.norm.cdf(top) - stats.norm.cdf(bottom)))


# ---- sizing -------------------------------------------------------------------------------------

#: Theory limits on the true rate of the cells that are exact on the oracle score (plan 5.3,
#: rev 13.3). A redraw member's p-value ``(1 + k)/(B + 1)`` counts ties against the finding, so
#: at the default ``B = 2000`` its size at 0.05 is at most 100/2001 (S1 and S4) and at
#: ``0.0125`` at most 25/2001; S2's two members give at most 50/2001 by Bonferroni. B2's
#: randomization band is exact per row, at most 0.05 over its two rows. The sizing reads these
#: cells at ``min(P0 rate, limit)``: the limit is a theorem, so no pilot error lies above it.
EXACT_LIMITS: Final[Mapping[str, float]] = {
    "S1": 100 / 2001,
    "S2": 50 / 2001,
    "S4": 100 / 2001,
    "B2": 0.05,
}
#: The family-wise target: the product over every gated cell of its averaged pass probability.
FAMILY_PASS: Final[float] = 0.95
#: Counts are multiples of this, and never below the plan's.
SIZING_STEP: Final[int] = 400
#: Equal-mass quantile nodes of the normal law of B1's ratio in its average.
RATIO_NODES: Final[int] = 4_000


def predictive_pass_probability(cell: Cell, k: int, n: int, r: int | None = None) -> float:
    """A rate cell's pass probability averaged over the Jeffreys posterior ``Beta(k + 1/2,
    n - k + 1/2)`` of its pilot count ``k`` of ``n``: exactly, as the beta-binomial mass of the
    gate's passing counts (no quadrature, whose error near the posterior's tail is about
    0.003 on the family at 120 nodes)."""
    replicates = cell.replicates if r is None else r
    passing = np.flatnonzero(_passing(cell, replicates))
    if passing.size == 0:
        return 0.0
    first, last = int(passing[0]), int(passing[-1])
    a, b = k + 0.5, n - k + 0.5
    law = stats.betabinom(replicates, a, b)
    return float(law.cdf(last) - (law.cdf(first - 1) if first > 0 else 0.0))


def ratio_predictive_pass_probability(
    ratio: float, sd_at_pilot: float, pilot: int, r: int
) -> float:
    """B1's pass probability averaged over ``N(ratio, sd_at_pilot^2)``, the pilot's ratio and
    its bootstrap SD, on :data:`RATIO_NODES` equal-mass quantile nodes."""
    true = ratio + sd_at_pilot * stats.norm.ppf((np.arange(RATIO_NODES) + 0.5) / RATIO_NODES)
    sd = sd_at_pilot * math.sqrt(pilot / r)
    z = float(stats.norm.ppf(0.5 + RATIO_CONFIDENCE / 2))
    low, high = RATIO_BAND
    top = stats.norm.cdf((high - z * sd - true) / sd)
    bottom = stats.norm.cdf((low + z * sd - true) / sd)
    return float(np.mean(np.maximum(0.0, top - bottom)))


def sizing_pass_probability(cell: Cell, k: int, n: int, r: int | None = None) -> float:
    """The pass probability the sizing reads for a rate cell with pilot count ``k`` of ``n``:
    at ``min(k / n, limit)`` for a cell in :data:`EXACT_LIMITS`, else
    :func:`predictive_pass_probability`."""
    if cell.name in EXACT_LIMITS:
        return pass_probability(cell, min(k / n, EXACT_LIMITS[cell.name]), r)
    return predictive_pass_probability(cell, k, n, r)


def counts(cell: Cell, values: np.ndarray) -> tuple[int, int]:
    """``(k, R)`` of a rate cell: an unreadable fit counts on the unfavourable side."""
    v = np.asarray(values, dtype=float)
    missing = ~np.isfinite(v)
    hits = (missing | (v == 1.0)) if cell.rule == CEILING else (~missing & (v == 1.0))
    return int(hits.sum()), int(v.size)


def ratio_draws(smd: np.ndarray, se: np.ndarray, seed: int) -> np.ndarray:
    """The percentile bootstrap draws of B1's ratio, resampling the fits jointly."""
    smd = np.asarray(smd, dtype=float)
    se = np.asarray(se, dtype=float)
    rng = np.random.default_rng(seed)
    draws = np.empty(RATIO_BOOTSTRAP)
    for start in range(0, RATIO_BOOTSTRAP, 500):
        stop = min(RATIO_BOOTSTRAP, start + 500)
        index = rng.integers(0, smd.size, size=(stop - start, smd.size))
        draws[start:stop] = se[index].mean(axis=1) / smd[index].std(axis=1, ddof=1)
    return draws


def ratio_interval(smd: np.ndarray, se: np.ndarray, seed: int) -> tuple[float, float, float]:
    """B1: ``(ratio, low, high)``, the mean SE over the SD of the SMD and its 99% percentile
    bootstrap interval (:func:`ratio_draws`)."""
    smd = np.asarray(smd, dtype=float)
    se = np.asarray(se, dtype=float)
    ratio = float(se.mean() / smd.std(ddof=1))
    tail = (1.0 - RATIO_CONFIDENCE) / 2
    low, high = np.quantile(ratio_draws(smd, se, seed), [tail, 1.0 - tail])
    return ratio, float(low), float(high)


def gate_verdicts(records: pd.DataFrame) -> pd.DataFrame:
    """Each cell's count, rate, bound and verdict from the run's per-fit records."""
    out = []
    for cell in CELLS.values():
        rows = records.loc[records["group"] == cell.group]
        if rows.empty:
            continue
        entry: dict[str, Any] = {"cell": cell.name, "group": cell.group, "rule": cell.rule}
        if cell.rule == RATIO:
            finite = np.isfinite(rows["w1_smd"]) & np.isfinite(rows["w1_se"])
            seed = stream_seed(STUDY, "B1", "bootstrap")
            ratio, low, high = ratio_interval(
                rows.loc[finite, "w1_smd"].to_numpy(), rows.loc[finite, "w1_se"].to_numpy(), seed
            )
            ok = bool(finite.all()) and RATIO_BAND[0] <= low and high <= RATIO_BAND[1]
            entry.update(
                replicates=len(rows),
                rejections=int((~finite).sum()),
                rate=ratio,
                low=low,
                high=high,
                verdict="pass" if ok else "red",
            )
        else:
            k, r = counts(cell, rows[cell.column].to_numpy())
            entry.update(
                replicates=r,
                rejections=k,
                rate=k / r,
                low=float(lower_bound(k, r)),
                high=float(upper_bound(k, r)),
                verdict="reading"
                if cell.rule == READING
                else ("pass" if passes(cell, k, r) else "red"),
            )
        out.append(entry)
    return pd.DataFrame(out)


__all__ = [
    "CELLS",
    "CONFIGURATION",
    "DECLARATION_PENDING",
    "DECLARED",
    "GROUPS",
    "PROPERTY_CELLS",
    "RECORD_COLUMNS",
    "STREAMS",
    "STUDY",
    "Cell",
    "Group",
    "draw_and_fit",
    "draw_from_seed",
    "draw_scenario",
    "fit",
    "gate_verdicts",
    "key_record",
    "large_call_form",
    "pass_probability",
    "primary_truth",
    "sample_seed",
]
