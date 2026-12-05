r"""Evidence for the longitudinal inverse-weight calibration and the over-time balance bands.

The subject (``inverse-weight-calibration-longitudinal``, X132 plan B section 5.3, plans
repository) is two readings a longitudinal fit prints about its own treatment, censoring and
competing mechanisms:

- the members of ``nuisance_models().weight_calibration``
  (:mod:`cleverly.validation._weight_longitudinal`): per node and factor, Part A's binned moment of
  the out-of-fold score on the rows the factor divides, and per regimen the cumulative member,
  the increments of the cumulative inverse weight in groups of the predictable cumulative weight,
  in one Bonferroni family with the fit's calibration slopes;
- the null bands of ``covariate_balance`` on a longitudinal fit
  (:mod:`cleverly.sensitivity._balance_time_bands`): each confounding, censoring and
  eliminated-cause row's weighted SMD against its law under redraws at the row's own node, and the
  clustered normal reference where redraws do not serve.

The study validates the readings, not any learner: the oracle groups declare the law's true
factors, the GLM groups fit a correctly specified main-terms logistic (LB0, LB5c) or a
deliberately misspecified one (LB1, LB4, LB5).

**Laws** (:mod:`tests.studies._inverse_weight_longitudinal_laws`): three nodes, binary treatment
and dropout, ``n = 2000`` (LB1 and the IPSI detection also at 4000). LB0 correct; LB1 node 2's ``d L_2 A_1`` that a main-
terms GLM omits (:data:`DECLARED` ``d``); LB3 heavy weights; LB3s steep scores; LB4 node 2's lagged
``c L_1`` that the projection learner omits (:data:`DECLARED` ``c``); LB5 retention reading ``A_t``
at -1.5 with a censoring learner that omits ``A_t``; LB5c an eliminated competing cause; LB6 a
stochastic policy at node 2; LBC LB0 in 200 clusters of 10 with a cluster intercept in every
treatment logit, the oracle its marginal (:func:`laws.simulate_clustered`). The IPSI groups tilt the odds by 2 at every node (plan 5.1's LB2).

**Fit groups.** A cell reads one group; several cells read the same fits. Each group draws from
its own named stream (:data:`STREAMS`); P0-B drew from ``x132-p0b`` and the probes behind the
declaration from ``x132-p0b2-probe``, ``x132-p0b3-probe`` and ``x132-p0b4-probe``, which no
declared group reads.

=============  ======  ===========================================  ==================================
group          law     fit                                          cells
=============  ======  ===========================================  ==================================
O-LB0          LB0     oracle LTMLE, ``nuisance_models()``          S-LB0 (family-wise, each member)
O-LB3          LB3     the same                                     S-LB3
O-LB5          LB5     the same                                     S-LB5
O-LB6          LB6     the same, with the stochastic plan           S-LB6
O-LB3s         LB3s    the same                                     R-LB3s (readings)
O-LBC          LBC     the same, fitted with ``id``                 S-LBC (the clustered reference),
                                                                    R-LBC (no cross term, reading)
O-LB5c         LB5c    oracle treatment and retention, 5 folds;     S-LB5c (each member exact; the
                       members read the true competing factor       family-wise cell at the fit's
                                                                    family, 29, with slopes)
O-IPSI         LB0     oracle IPSI (odds x1, x2)                    S-IPSI
T-LB0, T-LB3   LB0/3   oracle LTMLE, the cumulative members at the  T-LB0, T-LB3 (the tail the shipped
                       learned family (23)                          rule decides in)
F-LB0          LB0     cross-fitted GLM (5 folds)                   F-LB0, M-swap, M-post
D-LB1          LB1     the same                                     D-LB1 (per node), C-LB1
D-LB1-4000     LB1     the same at ``n = 4000``                     D-LB1-4000 (cumulative)
D-LB4          LB4     the same, node 2 the projection              D-LB4 (cumulative), U-LB4, C-LB4
D-LB5          LB5     the same, censoring without ``A_t``          D-LB5 (cumulative)
F-LB5c         LB5c    the same, death eliminated; the competing    F-LB5c (each competing member a
                       learner reads ``L_t`` and ``A_t``            reading)
F-IPSI         LB0     cross-fitted IPSI with GLMs                  F-IPSI
D-IPSI         LB1     the same at ``n = 4000``                     D-IPSI
B-LB0, B-LB3   LB0/3   oracle LTMLE, ``covariate_balance``          B-LB0, B-LB3 (band size)
B-F-LB0        LB0     cross-fitted GLM, ``covariate_balance``      B-F-LB0 (band size, learned)
B-LB1          LB1     cross-fitted GLM, ``covariate_balance``      B-LB1 (confounding detection)
B-LBC          LBC     oracle LTMLE with ``id``, the same           B-LBC (reading: normal bands)
=============  ======  ===========================================  ==================================

**Gates** (plan 5.3, Part A's form): one-sided 99% Clopper-Pearson bounds through
``cleverly.utils.quantiles.beta_quantile``, the quantile at 0.99 with shapes ``(k + 1, R - k)``
for a ceiling and at 0.01 with shapes ``(k, R - k + 1)`` for a floor. A tail cell (T-) is a ceiling
at ``1.5 alpha'``, ``alpha' = 0.05 / 23``, P0-B's gate (ii) without its lower end
(:data:`TAIL_CEILING`). A reading the fit cannot make counts on the unfavourable side of its gate: a
rejection under a ceiling, none under a floor; a reading cell counts only readable hits.

**Sizing** (:data:`PILOT`, the design test): each gated cell's pass probability is averaged over
the Jeffreys posterior of its pilot count (the beta-binomial mass of its passing counts), a
cell exact by construction (:func:`exact_cell`) over that posterior conditioned on a rate at most
0.05; the product
over every gated cell must reach :data:`FAMILY_PASS`, with counts in multiples of
:data:`SIZING_STEP` and gated groups at 1,000 or more.

**Seam controls** M-swap and M-post mutate only the observed statistic (the arm moment through
``_weight_calibration._observed_moment``, the ratio moment through
``_weight_longitudinal._observed_ratio_moment``), with the reference unchanged, as Part A's M1.
**U-LB4** builds the cumulative member with unit weights in place of ``M_{k-1}``, statistic and
reference both (a valid test at the truth, plan 5.3), and gates nothing. **B-LBC** records the
rate of the normal bands that a clustered fit's balance over time no longer prints: the shipped
form is descriptive (``_balance_time_bands.NORMAL_UNCALIBRATED``), and the reading reads the
gated form by patching ``_NORMAL_FORM``, so the page can state the rate the choice rests on.

**The run** (``tests/canonical/inverse_weight_calibration_longitudinal/regenerate.py``, a
:class:`~tests.canonical.sharded_run.ShardedRun`). **The primary phase** is a sanity row:
:data:`PRIMARY_REPLICATES` oracle LTMLE fits of LB0, the always-against-never contrast against its
exact value 1.6125 (:func:`primary_truth`); no verdict reads it.
"""

from __future__ import annotations

import contextlib
import functools
import math
import re
import time
import warnings
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, replace
from typing import Any, Final
from unittest import mock

import numpy as np
import pandas as pd
from scipy import stats

from cleverly.utils.quantiles import beta_quantile
from tests.parallel import STUDY_JOBS
from tests.studies import _inverse_weight_longitudinal_laws as laws
from tests.studies import inverse_weight_calibration_longitudinal_pilot as pilot
from tests.studies.evidence import replication
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS
from tests.studies.evidence.seeds import draw_replicate, replicate_seed, stream_seed

N: Final[int] = laws.N
PRIMARY_N: Final[int] = N
FOLDS: Final[int] = pilot.FOLDS
#: The family-wise error rate of the calibration family, and the level of one member's reading.
LEVEL: Final[float] = 0.05
#: The calibration family of a learned LTMLE fit of these laws: 12 slopes and 11 members.
LEARNED_FAMILY: Final[int] = pilot.LEARNED_FAMILY
#: The level the tail cells read the cumulative members at, ``0.05 / 23``.
TAIL_LEVEL: Final[float] = LEVEL / LEARNED_FAMILY
SEED: Final[int] = 2026120521
RESAMPLING_SEED: Final[int] = 2026120522

#: P0-B's decisions (``p0b-reading.md``, plans): LB1's interaction and LB4's lagged coefficient.
DECLARED: Final[Mapping[str, float]] = {"LB1_interaction": -2.0, "LB4_lagged": -2.0}

#: Why a declared run is refused, or ``""`` once the pre-run decisions are made.
DECLARATION_PENDING: Final[str] = ""

#: LBC's cluster column (the law: :func:`laws.simulate_clustered`).
CLUSTER: Final[str] = "cluster"
#: The IPSI groups' odds tilts (plan 5.1's LB2: a tilt of 2; the natural course beside it).
TILTS: Final[tuple[float, ...]] = (1.0, 2.0)

# ---- fit groups ---------------------------------------------------------------------------------

ORACLE: Final = "oracle"
TAIL: Final = "tail"
FIT: Final = "fit"
BALANCE: Final = "balance"


@dataclass(frozen=True)
class Group:
    """One group of fits that one or more cells read.

    Parameters
    ----------
    name : str
        The group id, which also labels its seeds.
    kind : str
        :data:`ORACLE` (an oracle fit's full reading), :data:`TAIL` (the cumulative members at
        the learned family), :data:`FIT` (a cross-fitted fit's reading) or :data:`BALANCE`
        (``covariate_balance``).
    law : str
        The law it draws: one of :mod:`~tests.studies._inverse_weight_longitudinal_laws`'s, or
        ``"LB5c"`` or ``"LBC"``.
    replicates : int
        Its declared fits.
    learner : str
        ``"oracle"``, ``"glm"``, ``"projection"`` (LB4) or ``"omit"`` (LB5).
    estimator : str
        ``"ltmle"`` or ``"ipsi"``.
    n : int
        The sample size.
    slopes : bool
        Whether each fit also reads ``learners()``'s calibration slopes (C- cells).
    seams : bool
        Whether each fit reads the two seam controls (M- cells).
    unit : bool
        Whether each fit reads the unit-weight cumulative member (U- cells).
    """

    name: str
    kind: str
    law: str
    replicates: int
    learner: str = "glm"
    estimator: str = "ltmle"
    n: int = N
    slopes: bool = False
    seams: bool = False
    unit: bool = False

    @property
    def oracle(self) -> bool:
        return self.learner == "oracle"

    @property
    def value(self) -> float | None:
        """The tuned constant of the group's law."""
        if self.law == "LB1":
            return DECLARED["LB1_interaction"]
        if self.law == "LB4":
            return DECLARED["LB4_lagged"]
        return None


GROUPS: Final[Mapping[str, Group]] = {
    group.name: group
    for group in (
        Group("O-LB0", ORACLE, "LB0", 3_600, learner="oracle"),
        Group("O-LB3", ORACLE, "LB3", 3_600, learner="oracle"),
        Group("O-LB5", ORACLE, "LB5", 7_200, learner="oracle"),
        Group("O-LB6", ORACLE, "LB6", 3_600, learner="oracle"),
        Group("O-LB3s", ORACLE, "LB3s", 1_000, learner="oracle"),
        Group("O-LBC", ORACLE, "LBC", 14_400, learner="oracle"),
        Group("O-LB5c", ORACLE, "LB5c", 3_600, learner="oracle"),
        Group("O-IPSI", ORACLE, "LB0", 7_200, learner="oracle", estimator="ipsi"),
        Group("T-LB0", TAIL, "LB0", 34_000, learner="oracle"),
        Group("T-LB3", TAIL, "LB3", 30_000, learner="oracle"),
        Group("F-LB0", FIT, "LB0", 1_000, seams=True),
        Group("D-LB1", FIT, "LB1", 1_000, slopes=True),
        Group("D-LB1-4000", FIT, "LB1", 1_000, n=4_000),
        Group("D-LB4", FIT, "LB4", 1_000, learner="projection", slopes=True, unit=True),
        Group("D-LB5", FIT, "LB5", 1_000, learner="omit"),
        Group("F-LB5c", FIT, "LB5c", 1_000),
        Group("F-IPSI", FIT, "LB0", 1_000, estimator="ipsi"),
        Group("D-IPSI", FIT, "LB1", 2_400, estimator="ipsi", n=4_000),
        Group("B-LB0", BALANCE, "LB0", 2_000, learner="oracle"),
        Group("B-LB3", BALANCE, "LB3", 2_000, learner="oracle"),
        Group("B-F-LB0", BALANCE, "LB0", 1_000),
        Group("B-LB1", BALANCE, "LB1", 1_000),
        Group("B-LBC", BALANCE, "LBC", 400, learner="oracle"),
    )
}

# ---- the members each fit prints ----------------------------------------------------------------


def _ltmle_members(arms: Mapping[str, int], competing: bool = False) -> tuple[str, ...]:
    out: list[str] = []
    for t in range(1, laws.NODES + 1):
        out += [f"treatment[{t}] arm {arm} ({label})" for label, arm in arms.items()]
        out.append(f"censoring[{t}] retention")
        if competing:
            out.append(f"competing[{t}] retention")
    return (*out, *(f"cumulative ({label})" for label in arms))


#: The members of each fit, as ``nuisance_models().weight_calibration`` names them (P0-B and the
#: probes): the static plans, LB6's stochastic plan, IPSI's tilt, LB5c's competing factor.
MEMBERS: Final[Mapping[str, tuple[str, ...]]] = {
    "ltmle": _ltmle_members(laws.REGIMENS),
    "competing": _ltmle_members(laws.REGIMENS, competing=True),
    "policy": (
        "treatment[1] arm 1 (always, half)",
        "treatment[1] arm 0 (never)",
        "censoring[1] retention",
        "treatment[2] arm 1 (always)",
        "treatment[2] arm 0 (never)",
        "treatment[2] arm 0 (half)",
        "treatment[2] arm 1 (half)",
        "censoring[2] retention",
        "treatment[3] arm 1 (always)",
        "treatment[3] arm 1 (half)",
        "treatment[3] arm 0 (never)",
        "censoring[3] retention",
        "cumulative (always)",
        "cumulative (never)",
        "cumulative (half)",
    ),
    "ipsi": (
        *(
            name
            for t in range(1, laws.NODES + 1)
            for name in (f"treatment[{t}] tilt (odds x2)", f"censoring[{t}] retention")
        ),
        "cumulative (natural course)",
        "cumulative (odds x2)",
    ),
}


def members_of(group: Group) -> tuple[str, ...]:
    """The members one group's fits print."""
    if group.estimator == "ipsi":
        return MEMBERS["ipsi"]
    if group.law == "LB6":
        return MEMBERS["policy"]
    if group.law == "LB5c":
        return MEMBERS["competing"]
    return MEMBERS["ltmle"]


def slug(name: str) -> str:
    """A member's record-column stem: ``"treatment[2] arm 1 (always)"`` is
    ``"treatment_2_arm_1_always"``."""
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def exact(member: str) -> bool:
    """Whether a member's redraw reference is exact on the oracle score: every per-node member
    (its labels redrawn from a fixed score); not the cumulative member, whose earlier weights
    the redraw holds fixed."""
    return not member.startswith("cumulative")


# ---- cells --------------------------------------------------------------------------------------

CEILING: Final = "ceiling"
FLOOR: Final = "floor"
READING: Final = "reading"
INVERSE_WEIGHT: Final = "inverse_weight"
BALANCE_FAMILY: Final = "balance"

#: A size cell's ceiling (P0-B gate (i), Part A's B2 form), the false-alarm ceiling of a learned
#: fit (Part A's F1), and the detection floor.
SIZE_CEILING: Final[float] = 0.075
RULE_CEILING: Final[float] = 0.05
DETECTION_FLOOR: Final[float] = 0.80
#: A tail cell's ceiling on its rate: ``1.5 alpha'`` (P0-B gate (ii)'s upper end). P0-B's lower
#: end (``0.4 alpha'``) is not declared. The validity claim of a Bonferroni-gated member is the
#: ceiling; a lower end would gate closeness to nominal, which the method does not claim (P0-B
#: read the redraw conservative at the learned family, 0.65 to 0.83 of ``alpha'``). Power at
#: this tail is what the lower end protected, and the cumulative detection floors (D-LB1-4000,
#: D-LB4, D-LB5) gate it at the learned family with the same redraw (study review B, finding 5).
TAIL_CEILING: Final[float] = 1.5 * TAIL_LEVEL


@dataclass(frozen=True)
class Cell:
    """One declared reading.

    Parameters
    ----------
    name : str
        The cell id.
    family : str
        :data:`INVERSE_WEIGHT` or :data:`BALANCE_FAMILY`.
    group : str
        The fit group it reads.
    column : str
        The per-fit record column it reads: 1 for a rejection or finding, 0 for none, ``nan``
        when the fit cannot make the reading.
    rule : str
        :data:`CEILING`, :data:`FLOOR` or :data:`READING`.
    bound : float or None
        The ceiling or floor.
    member : str or None
        The member a per-member cell reads.
    """

    name: str
    family: str
    group: str
    column: str
    rule: str
    bound: float | None = None
    member: str | None = None

    @property
    def replicates(self) -> int:
        return GROUPS[self.group].replicates

    @property
    def gated(self) -> bool:
        return self.rule != READING


def _cells() -> dict[str, Cell]:
    out: list[Cell] = []
    iw, bal = INVERSE_WEIGHT, BALANCE_FAMILY
    for name, prefix, rule in (
        ("O-LB0", "S-LB0", CEILING),
        ("O-LB3", "S-LB3", CEILING),
        ("O-LB5", "S-LB5", CEILING),
        ("O-LB6", "S-LB6", CEILING),
        ("O-LBC", "S-LBC", CEILING),
        ("O-LB5c", "S-LB5c", CEILING),
        ("O-IPSI", "S-IPSI", CEILING),
        ("O-LB3s", "R-LB3s", READING),
    ):
        bound = SIZE_CEILING if rule == CEILING else None
        out.append(Cell(f"{prefix}__any", iw, name, "any", rule, bound))
        out += [
            Cell(f"{prefix}__{slug(m)}", iw, name, f"p05__{slug(m)}", rule, bound, m)
            for m in members_of(GROUPS[name])
        ]
    # Part A's S3c: the clustered member without its within-cluster term, expected above size.
    out.append(Cell("R-LBC__nocross", iw, "O-LBC", "nocross", READING, None))
    for name in ("T-LB0", "T-LB3"):
        out += [
            Cell(f"{name}__{label}", iw, name, f"tail__{label}", CEILING, TAIL_CEILING)
            for label in laws.REGIMENS
        ]
    out += [
        Cell("F-LB0__any", iw, "F-LB0", "any", CEILING, RULE_CEILING),
        Cell("F-LB0__per_node", iw, "F-LB0", "per_node", READING),
        Cell("M-swap", iw, "F-LB0", "seam_swap", FLOOR, DETECTION_FLOOR),
        Cell("M-post", iw, "F-LB0", "seam_post", FLOOR, DETECTION_FLOOR),
        Cell("M-swap__unmutated", iw, "F-LB0", "seam_swap_base", READING),
        Cell("D-LB1__per_node", iw, "D-LB1", "per_node", FLOOR, DETECTION_FLOOR),
        Cell("D-LB1__cumulative", iw, "D-LB1", "cumulative", READING),
        Cell("C-LB1__slope", iw, "D-LB1", "slope_inside", READING),
        Cell("D-LB1-4000__cumulative", iw, "D-LB1-4000", "cumulative", FLOOR, DETECTION_FLOOR),
        Cell("D-LB1-4000__per_node", iw, "D-LB1-4000", "per_node", READING),
        Cell("D-LB4__cumulative", iw, "D-LB4", "cumulative", FLOOR, DETECTION_FLOOR),
        Cell("D-LB4__per_node", iw, "D-LB4", "per_node", READING),
        Cell("U-LB4", iw, "D-LB4", "unit_cumulative", READING),
        Cell("C-LB4__slope", iw, "D-LB4", "slope_inside", READING),
        Cell("D-LB5__cumulative", iw, "D-LB5", "cumulative", FLOOR, DETECTION_FLOOR),
        Cell("D-LB5__censoring", iw, "D-LB5", "censoring", READING),
        Cell("F-LB5c__any", iw, "F-LB5c", "any", CEILING, RULE_CEILING),
        Cell("F-LB5c__competing", iw, "F-LB5c", "competing", READING),
        *(
            Cell(f"F-LB5c__{slug(m)}", iw, "F-LB5c", f"p05__{slug(m)}", READING, None, m)
            for m in members_of(GROUPS["F-LB5c"])
            if m.startswith("competing[")
        ),
        Cell("F-IPSI__any", iw, "F-IPSI", "any", CEILING, RULE_CEILING),
        Cell("D-IPSI__any", iw, "D-IPSI", "any", FLOOR, DETECTION_FLOOR),
        Cell("D-IPSI__tilt", iw, "D-IPSI", "tilt", READING),
        Cell("B-LB0", bal, "B-LB0", "any", CEILING, SIZE_CEILING),
        Cell("B-LB3", bal, "B-LB3", "any", CEILING, SIZE_CEILING),
        # The bands' false-alarm rate on a correct cross-fitted fit, Part A's B2L (review B 4).
        Cell("B-F-LB0", bal, "B-F-LB0", "any", CEILING, SIZE_CEILING),
        Cell("B-LB1", bal, "B-LB1", "confounding", FLOOR, DETECTION_FLOOR),
        Cell("B-LBC__normal", bal, "B-LBC", "normal_any", READING),
    ]
    return {cell.name: cell for cell in out}


CELLS: Final[Mapping[str, Cell]] = _cells()

#: The validation-grid rows the verdict cells register (plan 5.3).
GRID_ROWS: Final[Mapping[str, tuple[str, ...]]] = {
    "longitudinal inverse-weight calibration": tuple(
        name for name, cell in CELLS.items() if cell.gated and cell.family == INVERSE_WEIGHT
    ),
    "longitudinal balance bands": tuple(
        name for name, cell in CELLS.items() if cell.gated and cell.family == BALANCE_FAMILY
    ),
}

PROPERTY_CELLS: Final[Mapping[str, tuple[str, ...]]] = {
    family: tuple(name for name, cell in CELLS.items() if cell.family == family)
    for family in (INVERSE_WEIGHT, BALANCE_FAMILY)
}


def cells_of(group: str) -> tuple[Cell, ...]:
    """The cells that read one group's fits."""
    return tuple(cell for cell in CELLS.values() if cell.group == group)


def fits() -> int:
    """The declared run's fits."""
    return sum(group.replicates for group in GROUPS.values())


# ---- seeds --------------------------------------------------------------------------------------

#: The named stream of each declared group. No other group, P0-B, a probe or a smoke reads one.
STREAMS: Final[Mapping[str, str]] = {name: f"x132b-{name}" for name in GROUPS}
SMOKE_STREAM: Final[str] = "x132b-smoke"

PRIMARY_SCENARIO: Final[str] = "LB0"
PRIMARY_ESTIMAND: Final[str] = "ate_regimen[always vs never]"
PRIMARY_REPLICATES: Final[int] = 1_000
SCENARIOS: Final[Mapping[str, tuple[str, ...]]] = {PRIMARY_SCENARIO: (PRIMARY_ESTIMAND,)}
SUBJECT: Final[str] = "cleverly-inverse-weight-calibration-longitudinal"
#: The published table of every cell's count, rate, bound and verdict (:func:`gate_verdicts`).
GATES_ARTIFACT: Final[str] = "gates.csv"

STUDY = StudyRecord(
    name="longitudinal inverse-weight calibration",
    slug="inverse-weight-calibration-longitudinal",
    artifacts=ROOT / "tests" / "canonical" / "inverse_weight_calibration_longitudinal",
    document="docs/technical-reference/method-evidence/inverse-weight-calibration-longitudinal.md",
    anchor="longitudinal-inverse-weight-calibration",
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
        "tests/studies/inverse_weight_calibration_longitudinal.py",
        "tests/studies/inverse_weight_calibration_longitudinal_properties.py",
        "tests/studies/inverse_weight_calibration_longitudinal_pilot.py",
        "tests/studies/_inverse_weight_longitudinal_laws.py",
        "tests/studies/evidence/properties.py",
        "tests/studies/evidence/property_verdicts.py",
        "tests/studies/evidence/schema.py",
        "tests/studies/evidence/seeds.py",
    ),
    runner_module="tests.studies.inverse_weight_calibration_longitudinal",
    properties_module="tests.studies.inverse_weight_calibration_longitudinal_properties",
    property_cells=PROPERTY_CELLS,
    property_artifacts=(GATES_ARTIFACT,),
    publication_policy="gated",
)


def sample_seed(stream: str, group: str, index: int) -> int:
    """The 64-bit draw seed of replicate ``index`` of ``group``."""
    sequence = np.random.SeedSequence(
        entropy=SEED, spawn_key=(pilot._digest("sample", stream, group, index),)
    )
    return int(sequence.generate_state(1, dtype=np.uint64)[0])


def fit_seed(stream: str, group: str, index: int) -> int:
    """The fit's ``random_state`` (its folds and its redraws): a separate 32-bit stream."""
    return stream_seed(STUDY, "fit", stream, group, index)


def balance_seed(stream: str, group: str, index: int) -> int:
    """The ``random_state`` of a key's balance call: its redraws, a third stream."""
    return stream_seed(STUDY, "balance", stream, group, index)


CONFIGURATION: Final[Mapping[str, Any]] = {
    "fit": "LTMLE or IPSI at n = 2000 (D-LB1-4000: 4000), the always and never plans (LB6 adds "
    "a stochastic plan; IPSI tilts the odds by 1 and 2); oracle fits declare the law's treatment "
    "and retention factors in sample, learned fits use main-terms GLMs with 5 folds",
    "declared": dict(DECLARED),
    "groups": {
        name: {
            "kind": g.kind,
            "law": g.law,
            "learner": g.learner,
            "estimator": g.estimator,
            "n": g.n,
            "replicates": g.replicates,
        }
        for name, g in GROUPS.items()
    },
    "cells": {
        name: {"group": c.group, "column": c.column, "rule": c.rule, "bound": c.bound}
        for name, c in CELLS.items()
    },
    "gates": "one-sided 99% Clopper-Pearson; tail cells at most 1.5 alpha', alpha' = 0.05/23",
    "unreadable": "a rejection under a ceiling, none under a floor",
    "streams": dict(STREAMS),
}


# ---- draws and fits -----------------------------------------------------------------------------


def draw(group: Group, index: int, stream: str) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """One sample of ``group``'s law for replicate ``index`` on ``stream``, with its true
    treatment and retention factors. LBC adds the cluster."""
    seed = sample_seed(stream, group.name, index)
    if group.law == "LB5c":
        return laws.simulate_competing(group.n, seed)
    if group.law == "LBC":
        frame, g, r, cluster = laws.simulate_clustered(group.n, seed)
        return frame.assign(**{CLUSTER: cluster}), g, r
    return laws.simulate(laws.law(group.law, group.value), group.n, seed)


def _columns(group: Group) -> dict[str, Any]:
    columns = dict(laws.COMPETING_COLUMNS if group.law == "LB5c" else laws.COLUMNS)
    if group.law == "LBC":
        columns["id"] = CLUSTER
    return columns


def fit(group: Group, drawn: tuple[pd.DataFrame, np.ndarray, np.ndarray], seed: int) -> Any:
    """The group's fit of one sample: oracle (declared factors, in sample) or cross-fitted."""
    from cleverly.interventions import Incremental
    from cleverly.learners import GLM
    from cleverly.longitudinal import IPSI, LTMLE

    frame, g, r = drawn
    declared = {"treatment_probabilities": g, "censoring_probabilities": r} if group.oracle else {}
    learners = pilot._learners("glm" if group.oracle else group.learner)
    if group.law == "LB5c":
        learners["outcome_learner"] = GLM(family="binomial")
        learners["competing_learner"] = laws.CurrentTerms()
    options: dict[str, Any] = {
        # O-LB5c cross-fits its learned competing factor so the members print it (the reading
        # then swaps in the true one, :func:`competing_oracle`).
        "n_folds": 1 if group.oracle and group.law != "LB5c" else FOLDS,
        "g_bounds": laws.G_BOUNDS,
        "random_state": seed,
    }
    if not group.oracle and group.law != "LB5c":
        options["q_bounds"] = laws.Q_BOUNDS
    if group.estimator == "ipsi":
        from sklearn.linear_model import LinearRegression

        estimator: Any = IPSI(
            [Incremental(t) for t in TILTS],
            pseudo_learner=LinearRegression(),
            simultaneous=False,
            **learners,
            **options,
        )
    else:
        estimator = LTMLE(laws.regimens(group.law), **learners, **options)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return estimator.fit(frame, **_columns(group), **declared)


# ---- one fit's reading --------------------------------------------------------------------------


def _flag(value: bool | None) -> float:
    return math.nan if value is None else float(bool(value))


def _family_reading(result: Any) -> tuple[Any, float]:
    reading = result.diagnostics.nuisance_models().weight_calibration
    return reading, LEVEL / max(int(reading.family_size), 1)


def _finding(test: Any, alpha: float) -> bool | None:
    """A member's finding at ``alpha``; ``None`` when it was not tested."""
    p = float(test.p_value)
    if not test.tested or not math.isfinite(p):
        return None
    return p < alpha


def _any(tests: list[Any], alpha: float) -> float:
    """1 if any of ``tests`` finds at ``alpha``; ``nan`` if none was tested and none found."""
    found = [_finding(t, alpha) for t in tests]
    if any(f is True for f in found):
        return 1.0
    return 0.0 if any(f is False for f in found) else math.nan


#: R-LBC's member: the one Part A's S3c read, on the first node.
NOCROSS_MEMBER: Final[str] = "treatment[1] arm 1 (always)"


class _Unclustered:
    """A clustered fit seen with each row its own cluster: the members' within-cluster cross
    terms vanish, and the chi-square reference with its rank is otherwise the shipped one."""

    def __init__(self, result: Any) -> None:
        self._result = result
        self.data = replace(result.data, cluster=np.arange(np.asarray(result.data.cluster).size))

    def __getattr__(self, name: str) -> Any:
        return getattr(self._result, name)


def read_nocross(result: Any, seed: int) -> float:
    """R-LBC: :data:`NOCROSS_MEMBER`'s rejection at :data:`LEVEL` without the cross term."""
    from cleverly.validation import _weight_longitudinal as wl

    reading = wl.longitudinal_members(_Unclustered(result), slopes=0, seed=seed)
    test = next((t for t in reading.tests if t.name == NOCROSS_MEMBER), None)
    return math.nan if test is None else _flag(_finding(test, LEVEL))


@contextlib.contextmanager
def competing_oracle(frame: pd.DataFrame) -> Iterator[None]:
    """O-LB5c: every member reads the law's competing factor (:func:`laws.true_competing`) in
    place of the fitted one. The engine takes no declared competing factor; the members read it
    only through ``_Scores.competing``, so the per-node competing members are exact."""
    from cleverly.validation import _weight_longitudinal as wl

    def declared(self: Any, time: int) -> Any:
        return laws.true_competing(frame, time)

    with mock.patch.object(wl._Scores, "competing", declared):
        yield


def read_oracle(
    result: Any, group: Group, seed: int, frame: pd.DataFrame | None = None
) -> dict[str, float]:
    """The full reading of an oracle fit: the family-wise finding, and each member's rejection
    at the single-reading level :data:`LEVEL`; on LBC also :func:`read_nocross`; on LB5c every
    member reads the true competing factor (:func:`competing_oracle`)."""
    if group.law == "LB5c":
        assert frame is not None
        with competing_oracle(frame):
            reading, alpha = _family_reading(result)
    else:
        reading, alpha = _family_reading(result)
    tests = {t.name: t for t in reading.tests}
    record: dict[str, float] = {"family": float(reading.family_size)}
    record["any"] = _any(list(tests.values()), alpha)
    for member in members_of(group):
        test = tests.get(member)
        record[f"p05__{slug(member)}"] = math.nan if test is None else _flag(_finding(test, LEVEL))
    if group.law == "LBC":
        record["nocross"] = read_nocross(result, seed)
    return record


def read_tail(result: Any) -> dict[str, float]:
    """Each cumulative member of an oracle fit built as in the learned family
    (:data:`LEARNED_FAMILY`, P0-B's gate (ii)), its rejection at :data:`TAIL_LEVEL`."""
    reading = pilot.cumulative_at(result, LEARNED_FAMILY)
    record: dict[str, float] = {}
    for label in laws.REGIMENS:
        entry = reading.get(f"cumulative ({label})")
        p = None if entry is None or not entry["tested"] else entry["p"]
        record[f"tail__{label}"] = math.nan if p is None else float(p < TAIL_LEVEL)
    return record


@contextlib.contextmanager
def swapped(target: str) -> Iterator[None]:
    """M-swap: the observed moment of ``target`` divides arm 1's indicator by ``1 - s`` (the
    other arm's score); the reference is the shipped one."""
    from cleverly.validation import _weight_calibration as iw

    real = iw._observed_moment

    def mutated(name: str, d: Any, s: Any, w: Any, code: Any) -> Any:
        if name != target:
            return real(name, d, s, w, code)
        count = int(np.max(code)) + 1
        return np.bincount(code, weights=w * (d / (1.0 - s) - 1.0), minlength=count)

    with mock.patch.object(iw, "_observed_moment", mutated):
        yield


@contextlib.contextmanager
def post_label() -> Iterator[None]:
    """M-post: each ratio member's observed moment is grouped by the rank of ``rho w``, a
    stratifier that reads the label; the reference keeps the shipped groups."""
    from cleverly.validation import _weight_longitudinal as wl

    real = wl._observed_ratio_moment

    def mutated(name: str, rho: Any, w: Any, code: Any) -> Any:
        count = int(np.max(code)) + 1
        order = np.argsort(rho * w, kind="stable")
        post = np.empty_like(code)
        post[order] = np.minimum(np.arange(code.size) * count // code.size, count - 1)
        return real(name, rho, w, post)

    with mock.patch.object(wl, "_observed_ratio_moment", mutated):
        yield


#: The member M-swap mutates.
SWAP_TARGET: Final[str] = "treatment[2] arm 1 (always)"


def read_seams(result: Any, family: int, seed: int) -> dict[str, float]:
    """M-swap and M-post on one fit: the members rebuilt in the fit's own family under each
    mutation (and once unmutated), the swapped member's finding and any cumulative finding."""
    from cleverly.validation import _weight_longitudinal as wl

    counted = int(wl.longitudinal_members(result, slopes=0, statistics=False).family_size)

    def members() -> dict[str, Any]:
        built = wl.longitudinal_members(result, slopes=family - counted, seed=seed)
        return {t.name: t for t in built.tests}

    alpha = LEVEL / family
    base = members()
    with swapped(SWAP_TARGET):
        swap = members()
    with post_label():
        post = members()
    cumulative = [t for name, t in post.items() if name.startswith("cumulative")]
    return {
        "seam_swap": _flag(_finding(swap[SWAP_TARGET], alpha)),
        "seam_swap_base": _flag(_finding(base[SWAP_TARGET], alpha)),
        "seam_post": _any(cumulative, alpha),
    }


def read_unit(result: Any, family: int) -> dict[str, float]:
    """U-LB4: any cumulative member's finding with unit weights in place of ``M_{k-1}`` (statistic
    and reference both), in the fit's family."""
    from cleverly.validation import _weight_longitudinal as wl

    real = wl.PairBuilder

    class UnitWeights(real):  # type: ignore[misc, valid-type]
        def step(self, rows: Any, label: Any, p: Any, r: Any, t: int) -> None:
            before = len(self.parts["w"])
            super().step(rows, label, p, r, t)
            if len(self.parts["w"]) > before:
                self.parts["w"][-1] = self.obs[np.flatnonzero(rows)]

    with mock.patch.object(wl, "PairBuilder", UnitWeights):
        reading = pilot.cumulative_at(result, family)
    hits = [
        entry["p"] < LEVEL / family
        for name, entry in reading.items()
        if name.startswith("cumulative") and entry["tested"] and entry["p"] is not None
    ]
    return {"unit_cumulative": float(any(hits)) if hits else math.nan}


def read_slope(result: Any, seed: int) -> dict[str, float]:
    """C-: whether node 2's treatment slope holds 1 inside its family interval (P0-B's
    reading), from ``learners()``'s calibration check."""
    report = result.diagnostics.learners(checks=("calibration",), random_state=seed)
    (check,) = [c for c in report.checks if c.name == "calibration"]
    values = {k: float(v) for k, v in dict(check.values).items()}
    keys = [k for k in values if k.startswith("treatment[t=2]") and k.endswith("_slope")]
    if len(keys) != 1:
        return {"slope_inside": math.nan}
    slope, se = values[keys[0]], values.get(f"{keys[0]}_se", math.nan)
    half = stats.norm.ppf(1 - LEVEL / (2 * values["family_size"])) * se
    return {"slope_inside": float(abs(slope - 1.0) <= half) if math.isfinite(half) else math.nan}


def read_fit(result: Any, group: Group, seed: int) -> dict[str, float]:
    """A cross-fitted fit's reading: any member's finding, the per-node treatment, cumulative,
    censoring, competing and tilt members' findings, and the group's controls."""
    reading, alpha = _family_reading(result)
    tests = list(reading.tests)
    family = int(reading.family_size)

    def of(prefix: str) -> list[Any]:
        return [t for t in tests if t.name.startswith(prefix)]

    record: dict[str, float] = {
        "family": float(family),
        "any": _any(tests, alpha),
        "per_node": _any([t for t in of("treatment[") if "tilt" not in t.name], alpha),
        "cumulative": _any(of("cumulative"), alpha),
        "censoring": _any(of("censoring["), alpha),
        "competing": _any(of("competing["), alpha),
        "tilt": _any([t for t in of("treatment[") if "tilt" in t.name], alpha),
    }
    if group.law == "LB5c":
        # Each competing member at the single-reading level, beside the family's finding.
        for test in of("competing["):
            record[f"p05__{slug(test.name)}"] = _flag(_finding(test, LEVEL))
    if group.seams:
        record.update(read_seams(result, family, seed))
    if group.unit:
        record.update(read_unit(result, family))
    if group.slopes:
        record.update(read_slope(result, seed))
    return record


def read_balance(result: Any, group: Group, seed: int) -> dict[str, float]:
    """``covariate_balance`` on one fit: any finding, any confounding finding, the family and
    whether the call took the clustered normal reference (``normal_any`` is ``nan`` off it)."""
    from cleverly.sensitivity import _balance_time_bands, covariate_balance

    # LBC records the rate of the normal bands the shipped descriptive form withholds.
    form = "gated" if group.law == "LBC" else _balance_time_bands._NORMAL_FORM
    with mock.patch.object(_balance_time_bands, "_NORMAL_FORM", form):
        table: Any = covariate_balance(result, random_state=seed)
    banded = [row for row in table.rows if math.isfinite(row.smd_null_low)]
    any_finding = float(any(row.finding for row in banded)) if banded else math.nan
    confounding = [row for row in banded if row.diagnostic == "confounding"]
    normal = table.reference == "normal_clustered"
    return {
        "family": float(table.family_size),
        "any": any_finding,
        "confounding": float(any(row.finding for row in confounding)) if confounding else math.nan,
        "normal": float(normal),
        "normal_any": any_finding if normal else math.nan,
    }


#: Every per-fit record column.
RECORD_COLUMNS: Final[tuple[str, ...]] = (
    "group",
    "law",
    "replicate",
    "stream",
    "n",
    "sample_seed",
    "fit_seed",
    "family",
    "any",
    *sorted(
        {f"p05__{slug(m)}" for g in GROUPS.values() if g.kind == ORACLE for m in members_of(g)}
    ),
    "nocross",
    *(f"tail__{label}" for label in laws.REGIMENS),
    "per_node",
    "cumulative",
    "censoring",
    "competing",
    "tilt",
    "seam_swap",
    "seam_swap_base",
    "seam_post",
    "unit_cumulative",
    "slope_inside",
    "confounding",
    "normal",
    "normal_any",
    "seconds",
)


def key_record(
    group: Group,
    index: int,
    stream: str,
    drawn: tuple[pd.DataFrame, np.ndarray, np.ndarray] | None = None,
) -> dict[str, Any]:
    """The per-fit record of one key: draw (unless given), fit, read."""
    if drawn is None:
        drawn = draw(group, index, stream)
    seed = fit_seed(stream, group.name, index)
    record: dict[str, Any] = dict.fromkeys(RECORD_COLUMNS, math.nan)
    record.update(
        group=group.name,
        law=group.law,
        replicate=index,
        stream=stream,
        n=len(drawn[0]),
        sample_seed=sample_seed(stream, group.name, index),
        fit_seed=seed,
    )
    start = time.perf_counter()
    result = fit(group, drawn, seed)
    if group.kind == ORACLE:
        record.update(read_oracle(result, group, seed, drawn[0]))
    elif group.kind == TAIL:
        record.update(read_tail(result))
    elif group.kind == FIT:
        record.update(read_fit(result, group, seed))
    else:
        record.update(read_balance(result, group, balance_seed(stream, group.name, index)))
    record["seconds"] = time.perf_counter() - start
    return record


# ---- the primary phase --------------------------------------------------------------------------


def primary_truth() -> float:
    """The exact always-against-never contrast of LB0: ``E[Y | always] = 0.5 E[L_4] + 1`` with
    ``E[L_4] = 0.7 (1 + 0.5 + 0.25)``, and ``E[Y | never] = 0``."""
    return 0.5 * 0.7 * (1.0 + 0.5 + 0.25) + 1.0


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """One primary sample from an explicit seed, with its exact truth (the frame carries the
    true factors in ``attrs``, which the oracle fit declares)."""
    if scenario not in SCENARIOS:
        raise KeyError(f"{STUDY.slug} has no scenario {scenario!r}")
    frame, g, r = laws.simulate(laws.law(scenario), n, seed)
    frame.attrs["factors"] = (g, r)
    return frame, {PRIMARY_ESTIMAND: primary_truth()}


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """Replication ``replicate`` of the primary scenario, from this study's seed."""
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def primary_rows(
    frame: pd.DataFrame, truth_map: Mapping[str, float], scenario: str, replicate: int, seed: int
) -> list[dict[str, Any]]:
    """The contrast of one LB0 oracle fit as a primary row."""
    from cleverly.longitudinal import LTMLE

    g, r = frame.attrs["factors"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = LTMLE(
            laws.regimens("LB0"),
            reference="never",
            **pilot._learners("glm"),
            n_folds=1,
            g_bounds=laws.G_BOUNDS,
            random_state=seed,
        ).fit(frame, **laws.COLUMNS, treatment_probabilities=g, censoring_probabilities=r)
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
            # The untargeted plug-in of the contrast: first-node initial means of each arm.
            "initial_estimate": float(
                np.mean(result.fits["always"].steps[0].initial)
                - np.mean(result.fits["never"].steps[0].initial)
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


def upper_bound(k: int | np.ndarray, r: int) -> Any:
    """The one-sided 99% Clopper-Pearson upper bound (1 at ``k = R``)."""
    k = np.asarray(k)
    return np.where(k >= r, 1.0, beta_quantile(0.99, k + 1, r - k))


def lower_bound(k: int | np.ndarray, r: int) -> Any:
    """The one-sided 99% Clopper-Pearson lower bound (0 at ``k = 0``)."""
    k = np.asarray(k)
    return np.where(k <= 0, 0.0, beta_quantile(0.01, k, r - k + 1))


def _ok(cell: Cell, k: Any, r: int) -> Any:
    if cell.bound is None:
        raise ValueError(f"{cell.name} is not a rate gate")
    if cell.rule == CEILING:
        return upper_bound(k, r) <= cell.bound
    if cell.rule == FLOOR:
        return lower_bound(k, r) >= cell.bound
    raise ValueError(f"{cell.name} is not a rate gate")


def passes(cell: Cell, k: int, r: int) -> bool:
    """Whether ``k`` rejections of ``r`` pass a rate cell's gate."""
    return bool(_ok(cell, k, r))


@functools.lru_cache(maxsize=1024)
def _passing(cell: Cell, replicates: int) -> tuple[int, int] | None:
    """The first and last passing count of a rate cell at ``replicates``, or ``None``. The
    passing counts are contiguous: each bound rises with ``k``."""
    ok = np.asarray(_ok(cell, np.arange(replicates + 1), replicates))
    passing = np.flatnonzero(ok)
    if passing.size == 0:
        return None
    first, last = int(passing[0]), int(passing[-1])
    if last - first + 1 != passing.size:
        raise RuntimeError(f"{cell.name}: the passing counts are not contiguous")
    return first, last


def pass_probability(cell: Cell, rate: float, r: int | None = None) -> float:
    """``P(gate passes)`` of a rate cell at a true rate, exact binomial over every count."""
    replicates = cell.replicates if r is None else r
    span = _passing(cell, replicates)
    if span is None:
        return 0.0
    first, last = span
    return float(
        stats.binom.cdf(last, replicates, rate) - stats.binom.cdf(first - 1, replicates, rate)
    )


def predictive_pass_probability(cell: Cell, k: int, n: int, r: int | None = None) -> float:
    """A rate cell's pass probability averaged over the Jeffreys posterior ``Beta(k + 1/2,
    n - k + 1/2)`` of its pilot count ``k`` of ``n``: the beta-binomial mass of its passing
    counts (Part A's rule)."""
    replicates = cell.replicates if r is None else r
    span = _passing(cell, replicates)
    if span is None:
        return 0.0
    first, last = span
    law = stats.betabinom(replicates, k + 0.5, n - k + 0.5)
    return float(law.cdf(last) - (law.cdf(first - 1) if first > 0 else 0.0))


#: The theory limit on the size of a member exact on the oracle score at :data:`LEVEL`: a redraw
#: p-value ``(1 + k) / (B + 1)`` counts ties against the finding, so its size is at most 0.05.
EXACT_LIMIT: Final[float] = LEVEL
#: The family-wise target: the product over every gated cell of its averaged pass probability.
FAMILY_PASS: Final[float] = 0.95
#: Counts are multiples of this; a gated group holds at least :data:`GATED_MINIMUM`.
SIZING_STEP: Final[int] = 400
GATED_MINIMUM: Final[int] = 1_000


def exact_cell(cell: Cell) -> bool:
    """Whether a cell's rate is at most ``LEVEL`` by construction: a per-member size cell exact
    on the oracle score, or a randomization-band size cell (Bonferroni over exact bands)."""
    group = GROUPS[cell.group]
    if cell.rule != CEILING or not group.oracle or group.law == "LBC":
        # A clustered fit's members take the chi-square reference with the within-cluster term.
        return False
    if group.kind == BALANCE:
        return cell.column == "any"
    return cell.member is not None and exact(cell.member)


def conditioned_pass_probability(
    cell: Cell, k: int, n: int, limit: float, r: int | None = None
) -> float:
    """A rate cell's pass probability averaged over the Jeffreys posterior of its pilot count
    conditioned on the rate being at most ``limit`` (Gauss-Legendre over ``[0, limit]``)."""
    replicates = cell.replicates if r is None else r
    span = _passing(cell, replicates)
    if span is None:
        return 0.0
    first, last = span
    posterior = stats.beta(k + 0.5, n - k + 0.5)
    nodes, weights = np.polynomial.legendre.leggauss(400)
    rate = 0.5 * limit * (nodes + 1.0)
    passes = stats.binom.cdf(last, replicates, rate) - stats.binom.cdf(first - 1, replicates, rate)
    mass = 0.5 * limit * np.sum(weights * posterior.pdf(rate) * passes)
    return float(mass / posterior.cdf(limit))


def sizing_pass_probability(cell: Cell, k: int, n: int, r: int | None = None) -> float:
    """The pass probability the sizing reads for a gated cell with pilot count ``k`` of ``n``.

    A cell exact by construction (:func:`exact_cell`) is read over its pilot's Jeffreys
    posterior conditioned on the rate being at most :data:`EXACT_LIMIT`: the theory bounds the
    rate, and the pilot says where below the bound it lies, with its error (study review B,
    finding 3). Every other cell is read over the unconditioned posterior (Part A's rule)."""
    if exact_cell(cell):
        return conditioned_pass_probability(cell, k, n, EXACT_LIMIT, r)
    return predictive_pass_probability(cell, k, n, r)


#: Each gated cell's pilot count ``(k, n, source)``: P0-B's records (``p0b/``, the committed
#: summary) and the probes on their own streams (:data:`PROBE_STREAMS`; ``rows/X132/probe-B/``,
#: plans).
PROBE_STREAMS: Final = (
    "x132-p0b2-probe",
    "x132-p0b3-probe",
    "x132-p0b4-probe",
    "x132-p0b5-probe",
    "x132-diag-competing",
)
PILOT: Final[Mapping[str, tuple[int, int, str]]] = {
    "S-LB0__any": (435, 10_000, "P0-B orc-LB0"),
    "S-LB0__treatment_1_arm_1_always": (511, 10_000, "P0-B orc-LB0"),
    "S-LB0__treatment_1_arm_0_never": (489, 10_000, "P0-B orc-LB0"),
    "S-LB0__censoring_1_retention": (510, 10_000, "P0-B orc-LB0"),
    "S-LB0__treatment_2_arm_1_always": (497, 10_000, "P0-B orc-LB0"),
    "S-LB0__treatment_2_arm_0_never": (492, 10_000, "P0-B orc-LB0"),
    "S-LB0__censoring_2_retention": (490, 10_000, "P0-B orc-LB0"),
    "S-LB0__treatment_3_arm_1_always": (498, 10_000, "P0-B orc-LB0"),
    "S-LB0__treatment_3_arm_0_never": (523, 10_000, "P0-B orc-LB0"),
    "S-LB0__censoring_3_retention": (486, 10_000, "P0-B orc-LB0"),
    "S-LB0__cumulative_always": (438, 10_000, "P0-B orc-LB0"),
    "S-LB0__cumulative_never": (406, 10_000, "P0-B orc-LB0"),
    "S-LB3__any": (426, 10_000, "P0-B orc-LB3"),
    "S-LB3__treatment_1_arm_1_always": (468, 10_000, "P0-B orc-LB3"),
    "S-LB3__treatment_1_arm_0_never": (463, 10_000, "P0-B orc-LB3"),
    "S-LB3__censoring_1_retention": (503, 10_000, "P0-B orc-LB3"),
    "S-LB3__treatment_2_arm_1_always": (452, 10_000, "P0-B orc-LB3"),
    "S-LB3__treatment_2_arm_0_never": (485, 10_000, "P0-B orc-LB3"),
    "S-LB3__censoring_2_retention": (519, 10_000, "P0-B orc-LB3"),
    "S-LB3__treatment_3_arm_1_always": (486, 10_000, "P0-B orc-LB3"),
    "S-LB3__treatment_3_arm_0_never": (516, 10_000, "P0-B orc-LB3"),
    "S-LB3__censoring_3_retention": (505, 10_000, "P0-B orc-LB3"),
    "S-LB3__cumulative_always": (461, 10_000, "P0-B orc-LB3"),
    "S-LB3__cumulative_never": (479, 10_000, "P0-B orc-LB3"),
    "S-LB5__any": (89, 2_000, "probe 4 oracle_LB5"),
    "S-LB5__treatment_1_arm_1_always": (86, 2_000, "probe 4 oracle_LB5"),
    "S-LB5__treatment_1_arm_0_never": (98, 2_000, "probe 4 oracle_LB5"),
    "S-LB5__censoring_1_retention": (109, 2_000, "probe 4 oracle_LB5"),
    "S-LB5__treatment_2_arm_1_always": (110, 2_000, "probe 4 oracle_LB5"),
    "S-LB5__treatment_2_arm_0_never": (95, 2_000, "probe 4 oracle_LB5"),
    "S-LB5__censoring_2_retention": (87, 2_000, "probe 4 oracle_LB5"),
    "S-LB5__treatment_3_arm_1_always": (110, 2_000, "probe 4 oracle_LB5"),
    "S-LB5__treatment_3_arm_0_never": (99, 2_000, "probe 4 oracle_LB5"),
    "S-LB5__censoring_3_retention": (108, 2_000, "probe 4 oracle_LB5"),
    "S-LB5__cumulative_always": (101, 2_000, "probe 4 oracle_LB5"),
    "S-LB5__cumulative_never": (78, 2_000, "probe 4 oracle_LB5"),
    "S-LB6__any": (71, 2_000, "P0-B orc-LB6"),
    "S-LB6__treatment_1_arm_1_always_half": (84, 2_000, "P0-B orc-LB6"),
    "S-LB6__treatment_1_arm_0_never": (94, 2_000, "P0-B orc-LB6"),
    "S-LB6__censoring_1_retention": (99, 2_000, "P0-B orc-LB6"),
    "S-LB6__treatment_2_arm_1_always": (85, 2_000, "P0-B orc-LB6"),
    "S-LB6__treatment_2_arm_0_never": (93, 2_000, "P0-B orc-LB6"),
    "S-LB6__treatment_2_arm_0_half": (87, 2_000, "P0-B orc-LB6"),
    "S-LB6__treatment_2_arm_1_half": (82, 2_000, "P0-B orc-LB6"),
    "S-LB6__censoring_2_retention": (93, 2_000, "P0-B orc-LB6"),
    "S-LB6__treatment_3_arm_1_always": (88, 2_000, "P0-B orc-LB6"),
    "S-LB6__treatment_3_arm_1_half": (106, 2_000, "P0-B orc-LB6"),
    "S-LB6__treatment_3_arm_0_never": (104, 2_000, "P0-B orc-LB6"),
    "S-LB6__censoring_3_retention": (100, 2_000, "P0-B orc-LB6"),
    "S-LB6__cumulative_always": (78, 2_000, "P0-B orc-LB6"),
    "S-LB6__cumulative_never": (89, 2_000, "P0-B orc-LB6"),
    "S-LB6__cumulative_half": (86, 2_000, "P0-B orc-LB6"),
    "S-LBC__any": (171, 4_000, "probe 7 O-LBC (cluster intercept in the treatment law)"),
    "S-LBC__treatment_1_arm_1_always": (
        199,
        4_000,
        "probe 7 O-LBC (cluster intercept in the treatment law)",
    ),
    "S-LBC__treatment_1_arm_0_never": (
        194,
        4_000,
        "probe 7 O-LBC (cluster intercept in the treatment law)",
    ),
    "S-LBC__censoring_1_retention": (
        203,
        4_000,
        "probe 7 O-LBC (cluster intercept in the treatment law)",
    ),
    "S-LBC__treatment_2_arm_1_always": (
        197,
        4_000,
        "probe 7 O-LBC (cluster intercept in the treatment law)",
    ),
    "S-LBC__treatment_2_arm_0_never": (
        176,
        4_000,
        "probe 7 O-LBC (cluster intercept in the treatment law)",
    ),
    "S-LBC__censoring_2_retention": (
        206,
        4_000,
        "probe 7 O-LBC (cluster intercept in the treatment law)",
    ),
    "S-LBC__treatment_3_arm_1_always": (
        218,
        4_000,
        "probe 7 O-LBC (cluster intercept in the treatment law)",
    ),
    "S-LBC__treatment_3_arm_0_never": (
        194,
        4_000,
        "probe 7 O-LBC (cluster intercept in the treatment law)",
    ),
    "S-LBC__censoring_3_retention": (
        208,
        4_000,
        "probe 7 O-LBC (cluster intercept in the treatment law)",
    ),
    "S-LBC__cumulative_always": (
        216,
        4_000,
        "probe 7 O-LBC (cluster intercept in the treatment law)",
    ),
    "S-LBC__cumulative_never": (
        180,
        4_000,
        "probe 7 O-LBC (cluster intercept in the treatment law)",
    ),
    "S-LB5c__any": (41, 2_000, "probe 7 O-LB5c"),
    "S-LB5c__treatment_1_arm_1_always": (110, 2_000, "probe 7 O-LB5c"),
    "S-LB5c__treatment_1_arm_0_never": (106, 2_000, "probe 7 O-LB5c"),
    "S-LB5c__censoring_1_retention": (105, 2_000, "probe 7 O-LB5c"),
    "S-LB5c__competing_1_retention": (104, 2_000, "probe 7 O-LB5c"),
    "S-LB5c__treatment_2_arm_1_always": (107, 2_000, "probe 7 O-LB5c"),
    "S-LB5c__treatment_2_arm_0_never": (101, 2_000, "probe 7 O-LB5c"),
    "S-LB5c__censoring_2_retention": (106, 2_000, "probe 7 O-LB5c"),
    "S-LB5c__competing_2_retention": (96, 2_000, "probe 7 O-LB5c"),
    "S-LB5c__treatment_3_arm_1_always": (102, 2_000, "probe 7 O-LB5c"),
    "S-LB5c__treatment_3_arm_0_never": (126, 2_000, "probe 7 O-LB5c"),
    "S-LB5c__censoring_3_retention": (106, 2_000, "probe 7 O-LB5c"),
    "S-LB5c__competing_3_retention": (105, 2_000, "probe 7 O-LB5c"),
    "S-LB5c__cumulative_always": (88, 2_000, "probe 7 O-LB5c"),
    "S-LB5c__cumulative_never": (87, 2_000, "probe 7 O-LB5c"),
    "S-IPSI__any": (193, 4_000, "probes 4 and 6 O-IPSI"),
    "S-IPSI__treatment_1_tilt_odds_x2": (213, 4_000, "probes 4 and 6 O-IPSI"),
    "S-IPSI__censoring_1_retention": (186, 4_000, "probes 4 and 6 O-IPSI"),
    "S-IPSI__treatment_2_tilt_odds_x2": (210, 4_000, "probes 4 and 6 O-IPSI"),
    "S-IPSI__censoring_2_retention": (181, 4_000, "probes 4 and 6 O-IPSI"),
    "S-IPSI__treatment_3_tilt_odds_x2": (201, 4_000, "probes 4 and 6 O-IPSI"),
    "S-IPSI__censoring_3_retention": (220, 4_000, "probes 4 and 6 O-IPSI"),
    "S-IPSI__cumulative_natural_course": (209, 4_000, "probes 4 and 6 O-IPSI"),
    "S-IPSI__cumulative_odds_x2": (212, 4_000, "probes 4 and 6 O-IPSI"),
    "T-LB0__always": (102, 57_500, "P0-B orc-LB0 gate (ii)"),
    "T-LB0__never": (98, 57_500, "P0-B orc-LB0 gate (ii)"),
    "T-LB3__always": (81, 57_500, "P0-B orc-LB3 gate (ii)"),
    "T-LB3__never": (103, 57_500, "P0-B orc-LB3 gate (ii)"),
    "F-LB0__any": (12, 1_000, "P0-B fit-LB0-glm"),
    "M-swap": (60, 60, "probe 2 seams"),
    "M-post": (60, 60, "probe 2 seams"),
    "D-LB1__per_node": (300, 300, "P0-B fit-LB1--2-2000"),
    "D-LB1-4000__cumulative": (296, 300, "P0-B fit-LB1--2-4000"),
    "D-LB4__cumulative": (285, 300, "P0-B fit-LB4--2-2000"),
    "D-LB5__cumulative": (287, 300, "P0-B fit-LB5"),
    "F-LB5c__any": (3, 400, "probe 7 F-LB5c (competing learner in L_t, A_t)"),
    "F-IPSI__any": (3, 460, "probes 2 and 5 F-IPSI"),
    "D-IPSI__any": (229, 260, "probes 4 and 5 D-IPSI (n = 4000)"),
    "B-LB0": (24, 500, "P0-B bal-LB0"),
    "B-LB3": (18, 500, "P0-B bal-LB3"),
    "B-F-LB0": (6, 400, "probe 7 B-F-LB0"),
    "B-LB1": (40, 40, "probe 2 band_LB1"),
}


def counts(cell: Cell, values: np.ndarray) -> tuple[int, int]:
    """``(k, R)`` of a rate cell: an unreadable fit counts on the unfavourable side."""
    v = np.asarray(values, dtype=float)
    missing = ~np.isfinite(v)
    # A reading has no unfavourable side: it counts readable hits, and the unreadable fits
    # show as the gap between R and the readable count (review B, finding 8).
    hits = (missing | (v == 1.0)) if cell.rule == CEILING else (~missing & (v == 1.0))
    return int(hits.sum()), int(v.size)


def gate_verdicts(records: pd.DataFrame) -> pd.DataFrame:
    """Each cell's count, rate, bounds and verdict from the run's per-fit records."""
    out = []
    for cell in CELLS.values():
        rows = records.loc[records["group"] == cell.group]
        if rows.empty:
            continue
        k, r = counts(cell, rows[cell.column].to_numpy())
        out.append(
            {
                "cell": cell.name,
                "group": cell.group,
                "rule": cell.rule,
                "replicates": r,
                "rejections": k,
                "rate": k / r,
                # A reading counts readable hits only; this is how many fits it could read.
                "readable": int(np.isfinite(rows[cell.column].to_numpy(dtype=float)).sum()),
                "low": float(lower_bound(k, r)),
                "high": float(upper_bound(k, r)),
                "verdict": "reading"
                if cell.rule == READING
                else ("pass" if passes(cell, k, r) else "red"),
            }
        )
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
    "draw",
    "draw_and_fit",
    "draw_from_seed",
    "draw_scenario",
    "fit",
    "gate_verdicts",
    "key_record",
    "pass_probability",
    "primary_truth",
    "sample_seed",
]
