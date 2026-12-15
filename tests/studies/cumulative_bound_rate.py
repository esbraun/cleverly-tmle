r"""Evidence for the rate-based cumulative bound of LTMLE and SDR (``cumulative-bound-rate``).

The subject (X164-F5 plan section 4, plans repository) is the shipped default ``g_bounds="auto"``
of :class:`~cleverly.longitudinal.LTMLE` and :class:`~cleverly.longitudinal.SDR`: the cumulative
probability a regimen divides by is bounded below at
:math:`b_n = \min(0.01, 5 / (\sqrt{n_\mathrm{eff}} \ln n_\mathrm{eff}))`, and a parameter whose
bound clips materially, or whose rate admits a small weight with a sparse influence curve, takes
the withheld status ``truncated_cumulative_plugin``.  Three arms run on the same draws:

* ``auto``: the default under study;
* ``old``: the former default ``(0.01, 1)``;
* ``ref``: ``(1e-8, 1)``, no truncation in effect, the reference.

**Laws** (:mod:`tests.studies._cumulative_bound_rate_law`): ``law5``, the X164 A1 law, and
``law5_nv``, its near-violation variant with a per-step floor of 0.06.  The truth is exact
(quadrature) and the same under both laws.

**Fits.**  Every key fits LTMLE and SDR with the default stack (logistic outcome, treatment and
censoring learners, a linear pseudo-outcome learner), the regimens ``always`` and ``never``,
``reference="never"``, in sample (``n_folds=1``) or with 5 folds, under each of its group's arms.
The two estimands are :data:`~tests.studies._cumulative_bound_rate_law.NEVER` and
:data:`~tests.studies._cumulative_bound_rate_law.CONTRAST`.

=====  =========  =======  ================  =====================================  =============
cell   law        n        arms              role                                   R (is / 5f)
=====  =========  =======  ================  =====================================  =============
C1     law5       32,000   auto, old, ref    in-sample gated: absolute, auto vs     2000 / 2000
                                             ref; controls; 5-fold trend
C2     law5       128,000  auto, ref         in-sample gated: absolute, bias vs     2000 / 500
                                             ref; 5-fold trend
C4     law5       8,000    auto, old, ref    in-sample gated: auto vs old           3000 / 3000
                                             (non-inferior); shown-fit readings
                                             and the T2 selectivity consequence
C5     law5       2,000    auto, ref         reported                               2000 / 2000
C6     law5_nv    8,000    auto, old, ref    the near-violation floor               1000 / 1000
C7     law5_nv    32,000   auto, old, ref    the near-violation floor               1000 / 1000
I      both       all      auto, old         identity: auto equals old on every     (free)
                                             (regimen, horizon) fit whose scored
                                             fitted cumulative g are all >= 0.01
=====  =========  =======  ================  =====================================  =============

A key is one draw of a cell and one fold setting; it fits every arm and both estimators on that
draw, so the arms are paired.  The in-sample and 5-fold groups of a cell read the same draws
(:func:`sample_seed` names the cell, not the group), and the fit seed (:func:`fit_seed`) is shared
by every fit of a key, so the 5-fold arms split the same folds.

**Gates** (:func:`gate_table`, published as :data:`GATES_ARTIFACT`), on the in-sample groups:

* absolute (C1, C2; ``auto``; each estimator and estimand): coverage at least
  :data:`COVERAGE_LINE` and the SE ratio (mean SE over the Monte Carlo SD) inside
  :data:`SE_RATIO_BAND`.  The absolute standardized bias is a reading only: the unbounded
  reference carries a finite-sample TMLE bias of about 0.08 SD at 32,000, which no bound causes;
* relative (:data:`RELATIVE_GATED`: C1 against ``ref`` on every metric, C2 against ``ref`` on the
  bias, C4 against ``old`` on every metric):
  :math:`\Delta \ge -\max(m \cdot \mathrm{MCSE}_\mathrm{pair}, \eta)` with :data:`ETA` and
  :data:`RELATIVE_MULTIPLIER` ``m``; :math:`\Delta` is ``auto`` minus the comparator for coverage
  and the SE ratio, and the comparator's absolute standardized bias minus ``auto``'s for the bias,
  so a positive :math:`\Delta` always favours ``auto``;
* controls (:data:`CONTROLS`; each estimator and estimand): ``old`` fails the SE-ratio line at C1,
  and ``ref`` passes the coverage and SE-ratio lines at C1.  A control that does not behave as
  declared is red: the design then cannot show the failure the fix addresses.  C4 has no control:
  at 8,000 even ``ref``'s SE ratio (0.89 never, 0.93 contrast in the pilot) is below the SE line,
  so ``old`` failing it there would not show the failure the fix addresses;
* the near-violation floor (C6, C7; ``auto``; each estimator and estimand): among the fits that
  show an interval, coverage at least :data:`FLOOR_COVERAGE` and the SE ratio at least
  :data:`FLOOR_SE_RATIO`, or the status withholds the interval on at least :data:`FLOOR_WITHHELD`
  of the fits.  Under ``law5_nv`` T1 withholds almost every ``auto`` and ``old`` fit, so the floor
  reads the status, not the rate; the plug-in readings of every arm there are published;
* identity (every group with ``old``; each estimator): every (regimen, horizon) level, and every
  contrast at a horizon whose two regimens qualify, whose fitted cumulative probabilities on the
  scored rows are all at least 0.01 gives ``auto`` and ``old`` the same estimate and plug-in SE,
  bit for bit (:func:`identity_counts`); red too when fewer than :data:`IDENTITY_MIN_FITS` fits
  apply;
* trigger (every in-sample group but C5; each estimator): no withheld status that T1, T2 or a
  withheld level (``inherited``, a contrast through ``precedent_status``) does not explain.

:math:`\mathrm{MCSE}_\mathrm{pair}` is the standard deviation, over the paired replicates, of the
difference of the two arms' per-replicate linearizations of the metric, over :math:`\sqrt{R}`: the
discordance for coverage, and the delta-method terms of a ratio of a mean to a standard deviation
for the SE ratio and the standardized bias.  The bias row's ``mcse`` is the MCSE of the signed
difference :math:`\hat d = \hat b_\mathrm{auto} - \hat b_\mathrm{cmp}` (:func:`relative`).  By
the reverse triangle inequality :math:`\Delta = |b_\mathrm{cmp}| - |b_\mathrm{auto}| \ge -|d|`,
so a red bias line needs :math:`|\hat d|` above the margin, and the signed difference's MCSE
bounds the false-fail rate and drives the multiplier rule.
``m`` is declared per cell (:data:`RELATIVE_MULTIPLIER`) by the pilot's rule: 3 where the pilot's
MCSE_pair, scaled to the main R, exceeds :math:`\eta / 2`, else 2.  Every other reading (the
5-fold groups, C2's coverage and SE ratio against ``ref``, C4's absolute, ``old`` and ``ref``
readings, the shown-fit readings, C5, the other arms of C6 and C7) is published with its MCSE and
gates nothing.  Coverage and the SE ratio read the interval and SE each fit computes (the plug-in
ones under the withheld status, which equal the shown ones otherwise); the floor and the shown-fit
readings read only the fits that show an interval.

**Joint pass probability** of a correct method (plan section 4, recomputed after the pilot):
about 0.96-0.98.  C1 and C2 give the plan's 0.96-0.98 (their multipliers and the C1 bias
MCSE_pair are unchanged).  C4, from ``pilot_c4`` scaled to 3,000 and SDR taken as LTMLE: at the
pilot's point estimates (``auto`` ahead of ``old`` by 0.010-0.023 in coverage and 0.044-0.054 in
the SE ratio, behind by 0.0075-0.0078 SD in the bias) the twelve relative checks fail with
probability below 1e-6; at a zero true difference on every metric they still pass jointly with
probability at least 0.9946.  C4 has no other verdict: the shown-fit comparison is a reading and
C4 has no control, so neither moves the figure.  The risk is the C4 bias against ``old``: at the
one-sided 95% lower bound of the pilot's difference (-0.018 SD) the normal approximation of
:math:`\Delta` gives each bias check a failure probability of 0.16-0.23, strongly correlated
across the four.  That is conservative by about 2x: the arms share most of their Monte Carlo
noise (about :math:`1/\sqrt{R}` = 0.018 SD), and :math:`\Delta` is near :math:`-|d|` only when
both biases fall on the side where ``auto``'s is the larger, so a simulation gives 0.08-0.12.

**Readings** (:func:`reading_table`, published as :data:`READINGS_ARTIFACT`): the clipped share
and the smallest fitted cumulative probability at both bounds, the 99th percentile of
:math:`|\hat\psi - \psi_0| / \mathrm{sd}`, the largest weight, the RMSE ratio ``auto`` over
``old`` with a paired-bootstrap 95% interval, and the status calibration of every group and arm:
coverage by clipped-share bin (:data:`CLIP_BINS`) and by the IC-Kish flag, and the
:math:`\tau_\mathrm{clip}` reading; on every group with ``ref``, ``auto``'s shown coverage
with a Clopper-Pearson interval, ``ref``'s coverage on the draws ``auto`` shows and withholds,
each with a Clopper-Pearson interval and its binomial MCSE, and their difference with its MCSE.
C1 ``auto``'s shown share is read against
:data:`C1_SHOWN_BAND`: T2 fires on the IC-Kish flag at 32,000, where plug-in coverage is nominal,
so a withheld share there is a conservatism the docs state.

**T2 selectivity, pre-registered** (:func:`t2_selectivity`, one reading per estimand).  On C4 in
sample (R = 3,000), pooled over LTMLE and SDR per estimand, T2 is **not selective** at an
effective size near 8,000 when either holds:

* ``auto``'s shown coverage has a two-sided 95% Clopper-Pearson upper bound below
  :data:`SELECTIVITY_UPPER`;
* ``ref``'s coverage on the draws ``auto`` shows minus its coverage on the draws ``auto``
  withholds is below :math:`-2` times the MCSE of that difference (:data:`SELECTIVITY_Z`).

Pooling counts each draw once per estimator, and the two estimators' fits of a draw are close, so
the pooled intervals are narrower than the draws support; that errs towards declaring T2 not
selective.  The consequence is declared before the run: when T2 is not selective, the X164 row
fixes T2 inside F5 before it merges (an n-aware T2, a new plan, a review and a rerun of this
study), and does not defer it to another row.  Otherwise the docs call the shown intervals
"not flagged", never "validated": the study does not validate them.  The first pilot did not
replicate the X164 A1 8,000 split on ``law5``: ``ref`` covered 0.82 on the 11 draws ``auto``
showed (Clopper-Pearson about 0.48-0.98) against 0.90 on the draws it withheld.

**The run** (``tests/canonical/cumulative_bound_rate/regenerate.py``, a
:class:`~tests.canonical.sharded_run.ShardedRun`).  The primary phase is a sanity row:
:data:`PRIMARY_REPLICATES` in-sample LTMLE fits of ``law5`` at 32,000 under ``ref``, the never
mean at the horizon against its exact value, declared a reported scenario; no verdict reads it.
The pilot (:mod:`tests.studies.cumulative_bound_rate_pilot`) runs first, on its own stream.
"""

from __future__ import annotations

import contextlib
import itertools
import math
import time
import warnings
from collections.abc import Iterator, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import pandas as pd

from cleverly.utils.quantiles import beta_quantile
from tests.parallel import STUDY_JOBS
from tests.studies import _cumulative_bound_rate_law as law
from tests.studies.evidence import replication
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS
from tests.studies.evidence.seeds import draw_replicate, replicate_seed, stream_seed

SEED: Final[int] = 2026164505
RESAMPLING_SEED: Final[int] = 2026164506

#: The arms, by name: the bound each passes as ``g_bounds``.
ARMS: Final[Mapping[str, Any]] = {"auto": "auto", "old": (0.01, 1.0), "ref": (1e-8, 1.0)}
#: The arm under study, and the bound every scored fitted cumulative g must reach for the
#: identity to apply.
SUBJECT_ARM: Final[str] = "auto"
IDENTITY_FLOOR: Final[float] = 0.01
ESTIMATORS: Final[tuple[str, ...]] = ("ltmle", "sdr")
#: The estimands, by the short tag a cell name carries.
ESTIMANDS: Final[Mapping[str, str]] = {"never5": law.NEVER, "ate5": law.CONTRAST}
FOLDS: Final[Mapping[str, int]] = {"is": 1, "cf": 5}

# ---- the pass lines (plan section 4) ------------------------------------------------------------

COVERAGE_LINE: Final[float] = 0.935
SE_RATIO_BAND: Final[tuple[float, float]] = (0.955, 1.07)
#: The relative tolerance ``eta`` of each metric.
ETA: Final[Mapping[str, float]] = {"coverage": 0.005, "se_ratio": 0.01, "bias": 0.02}
#: The MCSE multiplier of each relative metric, by cell: 2, or 3 where the pilot's MCSE_pair,
#: scaled to the declared run's replicates, exceeds ``eta / 2`` (the declared rule;
#: :func:`tests.studies.cumulative_bound_rate_pilot.multiplier_rule`).  ``pilot`` reads C1's
#: (C2, ``law5`` against ``ref`` at four times the size, takes C1's), and ``pilot_c4`` reads C4's:
#: its coverage MCSE_pair against ``old``, scaled to 3,000, was 0.00327, above 0.0025.  A cell
#: with no entry reads :data:`BASE_MULTIPLIERS`; it gates nothing relative.
BASE_MULTIPLIERS: Final[Mapping[str, float]] = {"coverage": 2.0, "se_ratio": 2.0, "bias": 2.0}
RELATIVE_MULTIPLIER: Final[Mapping[str, Mapping[str, float]]] = {
    "c1": BASE_MULTIPLIERS,
    "c2": BASE_MULTIPLIERS,
    "c4": {"coverage": 3.0, "se_ratio": 2.0, "bias": 2.0},
}
#: The relative lines each gated (cell, comparator) reads.  C1 gates every metric against
#: ``ref``; C2 gates only the bias against ``ref`` (its coverage and SE ratio are gated
#: absolutely); C4 gates every metric against ``old``.
RELATIVE_GATED: Final[Mapping[tuple[str, str], tuple[str, ...]]] = {
    ("c1", "ref"): ("coverage", "se_ratio", "bias"),
    ("c2", "ref"): ("bias",),
    ("c4", "old"): ("coverage", "se_ratio", "bias"),
}
#: The declared controls, by (cell, arm): ``fails_se`` when the arm's SE ratio must fall below
#: :data:`SE_RATIO_BAND`, ``passes`` when its coverage and SE ratio must meet the absolute lines.
#: C4 has none: at 8,000 ``ref``'s own SE ratio is below the SE line, so ``old`` failing it there
#: would not show the failure the fix addresses.
CONTROLS: Final[Mapping[tuple[str, str], str]] = {
    ("c1", "old"): "fails_se",
    ("c1", "ref"): "passes",
}
#: The fewest applicable (regimen, horizon) fits the identity gate of a group and estimator must
#: read; below it the gate is vacuous and red.
IDENTITY_MIN_FITS: Final[int] = 100
#: The share of C1 ``auto`` fits expected to show an interval (a reading, from 80 off-stream
#: probe fits: never 0.76, contrast 0.68; T2 fires on the IC-Kish flag at 32,000).
C1_SHOWN_BAND: Final[tuple[float, float]] = (0.55, 0.90)
FLOOR_COVERAGE: Final[float] = 0.925
FLOOR_SE_RATIO: Final[float] = 0.90
FLOOR_WITHHELD: Final[float] = 0.90
#: The arm the shown-fit readings set against ``auto`` on the same draws, and the fewest paired
#: shown fits for which the paired reading prints the line C4's relative coverage check would use.
SHOWN_COMPARATOR: Final[str] = "ref"
SHOWN_MIN_FITS: Final[int] = 10
#: The pre-registered T2 selectivity reading (:func:`t2_selectivity`): its group, the two-sided
#: 95% Clopper-Pearson upper bound of ``auto``'s pooled shown coverage below which T2 is not
#: selective, and the multiple of the MCSE by which ``ref``'s coverage on the shown draws may
#: fall below its coverage on the withheld draws.
SELECTIVITY_GROUP: Final[str] = "c4_is"
SELECTIVITY_UPPER: Final[float] = 0.925
SELECTIVITY_Z: Final[float] = 2.0
#: The status's declared thresholds, read by the calibration: the clipped share of T1 and the
#: shipped IC-Kish threshold (``variance_rel_sd``) of T2.
TAU_CLIP: Final[float] = 0.05
KISH_THRESHOLD: Final[float] = 0.125
#: The clipped-share bins of the calibration: ``0``, then ``(low, high]``.
CLIP_BINS: Final[tuple[float, ...]] = (0.0, 0.01, 0.025, 0.05)
#: The tau_clip reading: coverage at least this, with a one-sided 95% lower bound at least
#: :data:`FLOOR_COVERAGE`.
TAU_COVERAGE: Final[float] = 0.935
BOOTSTRAP: Final[int] = 2000

ABSOLUTE: Final = "absolute"
RELATIVE: Final = "relative"
FLOOR: Final = "floor"
CONTROL: Final = "control"
TRIGGER: Final = "trigger"
SHOWN: Final = "shown_coverage"
IDENTITY: Final = "identity"
FAMILY: Final = "cumulative_bound_rate"


@dataclass(frozen=True)
class CellSpec:
    """One cell of the plan's table: a law at a size, its arms and its role."""

    name: str
    law: str
    n: int
    arms: tuple[str, ...]
    role: str


CELL_SPECS: Final[Mapping[str, CellSpec]] = {
    spec.name: spec
    for spec in (
        CellSpec("c1", "law5", 32_000, ("auto", "old", "ref"), "gated"),
        CellSpec("c2", "law5", 128_000, ("auto", "ref"), "gated"),
        CellSpec("c4", "law5", 8_000, ("auto", "old", "ref"), "gated"),
        CellSpec("c5", "law5", 2_000, ("auto", "ref"), "reported"),
        CellSpec("c6", "law5_nv", 8_000, ("auto", "old", "ref"), "floor"),
        CellSpec("c7", "law5_nv", 32_000, ("auto", "old", "ref"), "floor"),
    )
}


@dataclass(frozen=True)
class Group:
    """A fit group: one cell under one fold setting, ``replicates`` keys."""

    name: str
    cell: str
    folds: str
    replicates: int

    @property
    def spec(self) -> CellSpec:
        """The group's cell."""
        return CELL_SPECS[self.cell]

    @property
    def n(self) -> int:
        """The sample size."""
        return self.spec.n

    @property
    def n_folds(self) -> int:
        """The estimator's ``n_folds``."""
        return FOLDS[self.folds]


_REPLICATES: Final[Mapping[tuple[str, str], int]] = {
    ("c1", "is"): 2000,
    ("c1", "cf"): 2000,
    ("c2", "is"): 2000,
    ("c2", "cf"): 500,
    ("c4", "is"): 3000,
    ("c4", "cf"): 3000,
    ("c5", "is"): 2000,
    ("c5", "cf"): 2000,
    ("c6", "is"): 1000,
    ("c6", "cf"): 1000,
    ("c7", "is"): 1000,
    ("c7", "cf"): 1000,
}

GROUPS: Final[Mapping[str, Group]] = {
    f"{cell}_{folds}": Group(f"{cell}_{folds}", cell, folds, count)
    for (cell, folds), count in _REPLICATES.items()
}


def cell_name(group: str, estimator: str, tag: str, arm: str) -> str:
    """The property cell of one arm, estimator and estimand of a group."""
    return f"{group}__{estimator}__{tag}__{arm}"


def cells_of(group: str) -> tuple[str, ...]:
    """Every property cell a key of ``group`` writes a row to, in a fixed order."""
    g = GROUPS[group]
    return tuple(
        cell_name(group, estimator, tag, arm)
        for estimator in ESTIMATORS
        for tag in ESTIMANDS
        for arm in g.spec.arms
    )


PROPERTY_CELLS: Final[Mapping[str, tuple[str, ...]]] = {
    FAMILY: tuple(cell for group in GROUPS for cell in cells_of(group))
}

#: The draw stream of each cell (shared by its two fold groups), the smoke's and the pilot's.
STREAMS: Final[Mapping[str, str]] = {cell: f"x164f5-{cell}" for cell in CELL_SPECS}
SMOKE_STREAM: Final[str] = "x164f5-smoke"
PILOT_STREAM: Final[str] = "x164f5-pilot"
#: The largest sample a smoke draws: a smoke reads the smoke stream at ``min(n, SMOKE_N)``, so
#: it runs every group's fits end to end in minutes and never draws a declared sample.
SMOKE_N: Final[int] = 2_000

PRIMARY_SCENARIO: Final[str] = "law5_32k_ref_ltmle"
PRIMARY_ESTIMAND: Final[str] = law.NEVER
PRIMARY_N: Final[int] = 32_000
PRIMARY_REPLICATES: Final[int] = 400
SCENARIOS: Final[Mapping[str, tuple[str, ...]]] = {PRIMARY_SCENARIO: (PRIMARY_ESTIMAND,)}
SUBJECT: Final[str] = "cleverly-cumulative-bound-rate"
GATES_ARTIFACT: Final[str] = "gates.csv"
READINGS_ARTIFACT: Final[str] = "readings.csv"

STUDY = StudyRecord(
    name="rate-based cumulative bound",
    slug="cumulative-bound-rate",
    artifacts=ROOT / "tests" / "canonical" / "cumulative_bound_rate",
    document="docs/technical-reference/method-evidence/cumulative-bound-rate.md",
    anchor="rate-based-cumulative-bound",
    scenarios=SCENARIOS,
    replicates=PRIMARY_REPLICATES,
    n=PRIMARY_N,
    seed=SEED,
    resampling_seed=RESAMPLING_SEED,
    margins=Margins(),
    implementation=SUBJECT,
    reference=None,
    failure_bound={SUBJECT: 0.01},
    reported_scenarios=frozenset({PRIMARY_SCENARIO}),
    modules=(
        "tests/studies/cumulative_bound_rate.py",
        "tests/studies/cumulative_bound_rate_properties.py",
        "tests/studies/cumulative_bound_rate_pilot.py",
        "tests/studies/_cumulative_bound_rate_law.py",
        "tests/studies/evidence/properties.py",
        "tests/studies/evidence/property_verdicts.py",
        "tests/studies/evidence/schema.py",
        "tests/studies/evidence/seeds.py",
    ),
    runner_module="tests.studies.cumulative_bound_rate",
    properties_module="tests.studies.cumulative_bound_rate_properties",
    property_cells=PROPERTY_CELLS,
    property_artifacts=(GATES_ARTIFACT, READINGS_ARTIFACT),
    publication_policy="gated",
)


def _digest(*labels: str | int) -> int:
    import hashlib

    text = "\x1f".join(str(label) for label in labels).encode()
    return int.from_bytes(hashlib.sha256(text).digest()[:8], "little")


def sample_seed(stream: str, cell: str, index: int) -> int:
    """The 64-bit draw seed of replicate ``index`` of ``cell`` on ``stream``.

    The cell, not the group: a cell's in-sample and 5-fold groups read the same draws.
    """
    sequence = np.random.SeedSequence(
        entropy=SEED, spawn_key=(_digest("sample", stream, cell, index),)
    )
    return int(sequence.generate_state(1, dtype=np.uint64)[0])


def fit_seed(stream: str, cell: str, index: int) -> int:
    """The ``random_state`` of every fit of a key (its folds): a separate 32-bit stream.

    Across the ~16,000 declared, pilot and smoke keys two keys share a fit seed with probability
    about 3% (the birthday bound at :math:`2^{32}`); that is harmless, since their draws differ.
    """
    return stream_seed(STUDY, "fit", stream, cell, index)


CONFIGURATION: Final[Mapping[str, Any]] = {
    "fit": "LTMLE and SDR, regimens always/never, reference never, logistic outcome, treatment "
    "and censoring learners (max_iter=1000), linear pseudo learner, simultaneous=False",
    "arms": {name: str(bound) for name, bound in ARMS.items()},
    "estimands": dict(ESTIMANDS),
    "groups": {
        name: {
            "cell": g.cell,
            "law": g.spec.law,
            "n": g.n,
            "n_folds": g.n_folds,
            "arms": list(g.spec.arms),
            "replicates": g.replicates,
        }
        for name, g in GROUPS.items()
    },
    "lines": {
        "coverage": COVERAGE_LINE,
        "se_ratio": list(SE_RATIO_BAND),
        "eta": dict(ETA),
        "multiplier": {cell: dict(m) for cell, m in RELATIVE_MULTIPLIER.items()},
        "relative": {f"{c}:{a}": list(m) for (c, a), m in RELATIVE_GATED.items()},
        "controls": {f"{c}:{a}": v for (c, a), v in CONTROLS.items()},
        "identity_min_fits": IDENTITY_MIN_FITS,
        "c1_shown_band": list(C1_SHOWN_BAND),
        "floor": [FLOOR_COVERAGE, FLOOR_SE_RATIO, FLOOR_WITHHELD],
        "shown_comparator": SHOWN_COMPARATOR,
        "shown_min_fits": SHOWN_MIN_FITS,
        "selectivity": {
            "group": SELECTIVITY_GROUP,
            "upper": SELECTIVITY_UPPER,
            "z": SELECTIVITY_Z,
        },
    },
    "streams": dict(STREAMS),
}


# ---- draws and fits -----------------------------------------------------------------------------


def sample_size(cell: str, stream: str) -> int:
    """The rows a draw of ``cell`` on ``stream`` holds: the cell's ``n``, capped at
    :data:`SMOKE_N` on the smoke stream."""
    n = CELL_SPECS[cell].n
    return min(n, SMOKE_N) if stream == SMOKE_STREAM else n


def draw(cell: str, index: int, stream: str) -> pd.DataFrame:
    """Replicate ``index`` of ``cell`` on ``stream``."""
    return law.draw(
        CELL_SPECS[cell].law, sample_size(cell, stream), sample_seed(stream, cell, index)
    )


def _estimator(name: str) -> Any:
    from cleverly.longitudinal import LTMLE, SDR

    return {"ltmle": LTMLE, "sdr": SDR}[name]


def fit(
    estimator: str, frame: pd.DataFrame, arm: str, n_folds: int, seed: int, *, bound: Any = None
) -> Any:
    """One fit of the default stack under ``arm`` (or under ``bound``, when one is given)."""
    from sklearn.linear_model import LinearRegression, LogisticRegression

    from cleverly import Repeated

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _estimator(estimator)(
            dict(law.REGIMENS),
            reference=law.REFERENCE,
            n_folds=n_folds,
            outcome_learner=LogisticRegression(max_iter=1000),
            pseudo_learner=LinearRegression(),
            treatment_learner=LogisticRegression(max_iter=1000),
            censoring_learner=LogisticRegression(max_iter=1000),
            random_state=seed,
            simultaneous=False,
            g_bounds=ARMS[arm] if bound is None else bound,
        ).fit(frame, outcome=Repeated(law.outcome_columns()), **law.roles())


def regimen_record(regimen_fit: Any) -> dict[str, float]:
    """The cumulative mechanism of one regimen on its scored rows (the rows the status reads).

    ``clip`` is the largest share, over the scored nodes, of rows whose cumulative prefix the
    fit's bound replaced (T1's share); ``clip01`` the same share at 0.01; ``min_g`` the
    smallest fitted cumulative probability before the bound; ``max_weight`` one over the
    smallest after it; ``admits`` whether a bounded one sits below 0.01 (T2's first input).
    """
    from cleverly.longitudinal.estimator import _clipped_prefix

    clip = clip01 = 0.0
    min_g = min_bounded = math.inf
    for node in regimen_fit.scored_nodes:
        rows = node.trained_on
        if not np.any(rows):
            continue
        clipped = _clipped_prefix(
            regimen_fit.cumulative_unbounded, regimen_fit.cumulative, node.time, rows
        )
        raw = regimen_fit.cumulative_unbounded[:, node.time - 1][rows]
        bounded = regimen_fit.cumulative[:, node.time - 1][rows]
        clip = max(clip, float(np.mean(clipped)))
        clip01 = max(clip01, float(np.mean(raw < IDENTITY_FLOOR)))
        min_g = min(min_g, float(np.min(raw)))
        min_bounded = min(min_bounded, float(np.min(bounded)))
    return {
        "clip": clip,
        "clip01": clip01,
        "min_g": min_g,
        "max_weight": 1.0 / min_bounded if min_bounded > 0 else math.inf,
        "admits": float(min_bounded < IDENTITY_FLOOR),
    }


#: The regimens each estimand reads.
_READS: Final[Mapping[str, tuple[str, ...]]] = {
    law.NEVER: ("never",),
    law.CONTRAST: ("always", "never"),
}


def estimate_records(result: Any) -> dict[str, dict[str, Any]]:
    """Each estimand's record of one fit: estimate, both SEs, interval, status, trigger, the
    influence readings and its regimens' cumulative mechanism."""
    from cleverly._inference_status import TRUNCATED_CUMULATIVE_STATUS, supplies_inference
    from cleverly.inference.sparse import influence_report

    regimens = {
        name: regimen_record(result.fits[f"{name} @ t={law.HORIZON}"]) for name in law.REGIMENS
    }
    report = {row.name: row for row in influence_report(result.estimates).rows}
    levels = {
        name: str(result.estimates[f"ey_regimen[{name} @ t={law.HORIZON}]"].inference)
        for name in law.REGIMENS
    }
    auto = result.config.g_bounds_spec == "auto"
    lower = float(result.config.g_bounds[0])
    out: dict[str, dict[str, Any]] = {}
    for estimand in law.ESTIMANDS:
        e = result.estimates[estimand]
        status = str(e.inference)
        shown = bool(supplies_inference(status))
        low, high = (float(v) for v in e.plugin_interval)
        row = report.get(estimand)
        vrs = float(getattr(row, "variance_rel_sd", math.nan))
        reads = [regimens[name] for name in _READS[estimand]]
        t1 = any(r["clip"] > TAU_CLIP for r in reads)
        t2 = (not t1) and auto and any(r["admits"] for r in reads) and vrs > KISH_THRESHOLD
        trigger = "T1" if t1 else "T2" if t2 else ""
        if status == TRUNCATED_CUMULATIVE_STATUS and not trigger:
            # A contrast takes a level's withheld status through ``precedent_status``.
            inherited = estimand != law.NEVER and any(
                levels[name] == TRUNCATED_CUMULATIVE_STATUS for name in _READS[estimand]
            )
            trigger = "inherited" if inherited else "unexplained"
        out[estimand] = {
            "psi": float(e.psi),
            "se_plugin": float(e.plugin_std_error),
            "se_shown": float(e.plugin_std_error) if shown else math.nan,
            "low": low,
            "high": high,
            "status": status,
            "shown": int(shown),
            "trigger": trigger,
            "vrs": vrs,
            "kish": float(getattr(row, "kish", math.nan)),
            "bound": lower,
            "clip": max(r["clip"] for r in reads),
            "clip01": max(r["clip01"] for r in reads),
            "min_g": min(r["min_g"] for r in reads),
            "max_weight": max(r["max_weight"] for r in reads),
            **{f"clip_{name}": regimens[name]["clip"] for name in law.REGIMENS},
            **{f"clip01_{name}": regimens[name]["clip01"] for name in law.REGIMENS},
            **{f"min_g_{name}": regimens[name]["min_g"] for name in law.REGIMENS},
        }
    return out


#: The per-fit record each row carries as ``record_*`` side columns.
RECORD_COLUMNS: Final[tuple[str, ...]] = (
    "group",
    "estimator",
    "arm",
    "estimand",
    "seed",
    "seconds",
    "se_shown",
    "low",
    "high",
    "status",
    "shown",
    "trigger",
    "vrs",
    "kish",
    "bound",
    "clip",
    "clip01",
    "min_g",
    "max_weight",
    "clip_always",
    "clip_never",
    "clip01_always",
    "clip01_never",
    "min_g_always",
    "min_g_never",
    "identity_fits",
    "identity_broken",
)


def identity_counts(auto: Any, old: Any) -> tuple[int, int]:
    """``(applicable, broken)``: the identity on every (regimen, horizon) fit of one key.

    A fit is applicable when every fitted cumulative probability on its scored rows is at least
    :data:`IDENTITY_FLOOR` (read on ``auto``'s fit: the mechanism's fit does not depend on the
    bound), and broken when ``auto`` and ``old`` then differ, bit for bit, in its level's
    estimate or plug-in SE.  A contrast at a horizon is applicable when both its regimens' fits
    are, and is read the same way.
    """
    applicable = broken = 0
    clear: dict[tuple[str, int], bool] = {}
    for label, regimen_fit in auto.fits.items():
        name, horizon = label.split(" @ t=")
        clear[name, int(horizon)] = regimen_record(regimen_fit)["min_g"] >= IDENTITY_FLOOR
    names = [f"ey_regimen[{name} @ t={t}]" for (name, t), ok in clear.items() if ok]
    for t in sorted({t for _, t in clear}):
        if all(clear.get((name, t), False) for name in law.REGIMENS):
            names.append(f"ate_regimen[always vs {law.REFERENCE} @ t={t}]")
    for name in names:
        a, o = auto.estimates[name], old.estimates[name]
        applicable += 1
        broken += int(a.psi != o.psi or a.plugin_std_error != o.plugin_std_error)
    return applicable, broken


def key_rows(
    group: Group,
    index: int,
    stream: str,
    frame: pd.DataFrame,
    *,
    estimators: Sequence[str] = ESTIMATORS,
    arms: Sequence[str] | None = None,
    bounds: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Every fit of one key: one record per estimator, arm and estimand.

    The identity reads the ``auto`` and ``old`` fits of an estimator, per (regimen, horizon)
    fit (:func:`identity_counts`); every row of the estimator carries the key's two counts.
    ``arms`` overrides the group's arms, and ``bounds`` the bound an arm passes (a
    deliberate-mutation control).
    """
    truths = law.truths()
    seed = fit_seed(stream, group.cell, index)
    out: list[dict[str, Any]] = []
    for estimator in estimators:
        by_arm: dict[str, dict[str, dict[str, Any]]] = {}
        results: dict[str, Any] = {}
        for arm in arms or group.spec.arms:
            start = time.perf_counter()
            result = fit(estimator, frame, arm, group.n_folds, seed, bound=(bounds or {}).get(arm))
            records = estimate_records(result)
            seconds = time.perf_counter() - start
            for record in records.values():
                record["seconds"] = seconds
            by_arm[arm] = records
            if arm in ("auto", "old"):
                results[arm] = result
        applicable = broken = math.nan
        if len(results) == 2:
            applicable, broken = identity_counts(results["auto"], results["old"])
        del results
        for arm, records in by_arm.items():
            for estimand, record in records.items():
                out.append(
                    {
                        **record,
                        "group": group.name,
                        "estimator": estimator,
                        "arm": arm,
                        "estimand": estimand,
                        "truth": truths[estimand],
                        "replicate": index,
                        "n": len(frame),
                        "seed": seed,
                        "identity_fits": applicable,
                        "identity_broken": broken,
                    }
                )
    return out


# ---- the primary sanity row ---------------------------------------------------------------------


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """One primary sample from an explicit seed, with its exact truth."""
    if scenario not in SCENARIOS:
        raise KeyError(f"{STUDY.slug} has no scenario {scenario!r}")
    return law.draw("law5", n, seed), {PRIMARY_ESTIMAND: law.truths()[PRIMARY_ESTIMAND]}


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """Replication ``replicate`` of the primary scenario, from this study's seed."""
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def primary_rows(
    frame: pd.DataFrame, truth_map: Mapping[str, float], scenario: str, replicate: int, seed: int
) -> list[dict[str, Any]]:
    """The never mean of one in-sample ``ref`` LTMLE fit as a primary row."""
    result = fit("ltmle", frame, "ref", 1, seed)
    estimate = result[PRIMARY_ESTIMAND]
    low, high = (float(value) for value in estimate.plugin_interval)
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
            "std_error": float(estimate.plugin_std_error),
            "ci_lower": low,
            "ci_upper": high,
            "inference_scale": "identity",
            "covered": int(low <= reference <= high),
            "initial_estimate": float(
                np.mean(result.fits[f"never @ t={law.HORIZON}"].steps[0].initial)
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


# ---- metrics ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Metric:
    """A metric over replicates and its per-replicate linearization (mean zero).

    ``sign`` is the sign of the signed quantity an absolute metric takes the size of (the
    standardized bias), so ``sign * influence`` is the signed quantity's linearization.
    """

    value: float
    influence: np.ndarray
    sign: float = 1.0

    @property
    def mcse(self) -> float:
        """The Monte Carlo standard error."""
        r = len(self.influence)
        return float(np.std(self.influence, ddof=1) / math.sqrt(r)) if r > 1 else math.nan


def coverage(covered: np.ndarray) -> Metric:
    """The share covered."""
    c = np.asarray(covered, dtype=float)
    return Metric(float(c.mean()), c - c.mean())


def _moments(psi: np.ndarray) -> tuple[float, float, np.ndarray]:
    mu = float(psi.mean())
    var = float(psi.var(ddof=1))
    centred = psi - mu
    return mu, var, (centred**2 - var) / (2.0 * var)


def se_ratio(psi: np.ndarray, se: np.ndarray) -> Metric:
    """The mean SE over the Monte Carlo SD, linearized in both."""
    psi, se = np.asarray(psi, dtype=float), np.asarray(se, dtype=float)
    _, var, dvar = _moments(psi)
    sd = math.sqrt(var)
    q = float(se.mean()) / sd
    return Metric(q, (se - se.mean()) / sd - q * dvar)


def abs_bias(psi: np.ndarray, truth: float) -> Metric:
    """The absolute standardized bias :math:`|\\bar\\psi - \\psi_0| / \\mathrm{sd}`.

    Its MCSE is about :math:`1 / \\sqrt{R}` for any arm: the standardized mean moves by one
    Monte Carlo SD over :math:`\\sqrt{R}`.
    """
    psi = np.asarray(psi, dtype=float)
    mu, var, dvar = _moments(psi)
    sd = math.sqrt(var)
    b = (mu - truth) / sd
    sign = math.copysign(1.0, b)
    return Metric(abs(b), sign * ((psi - mu) / sd - b * dvar), sign)


def metrics(frame: pd.DataFrame) -> dict[str, Metric]:
    """The three metrics of one arm's replicates (rows sorted by replicate)."""
    truth = float(frame["truth"].iloc[0])
    return {
        "coverage": coverage(frame["covered"].to_numpy()),
        "se_ratio": se_ratio(frame["estimate"].to_numpy(), frame["std_error"].to_numpy()),
        "bias": abs_bias(frame["estimate"].to_numpy(), truth),
    }


def relative(name: str, subject: Metric, comparator: Metric) -> tuple[float, float]:
    r"""``(delta, mcse_pair)``: ``delta`` favours the subject when positive.

    The bias's MCSE_pair is the MCSE of the signed difference
    :math:`\hat d = \hat b_\mathrm{subject} - \hat b_\mathrm{comparator}`, read off the two
    arms' signed linearizations.  By the reverse triangle inequality
    :math:`\Delta = |b_\mathrm{comparator}| - |b_\mathrm{subject}| \ge -|b_\mathrm{subject} -
    b_\mathrm{comparator}|`, so the bias line can be red only when :math:`|\hat d|` exceeds the
    margin, and the signed difference's MCSE is the quantity that sets the false-fail rate and the
    multiplier rule.  The delta method of :math:`|b|` is singular at zero: differencing each arm's
    linearization of :math:`|b|` adds the two when their signs differ, and the pilot at C4
    (``auto`` -0.008 SD, ``old`` +0.0003 SD) read an MCSE_pair of 0.0998 where the signed one is
    0.0065.  When the signs agree the two are the same.
    """
    sign = -1.0 if name == "bias" else 1.0
    delta = sign * (subject.value - comparator.value)
    diff = subject.sign * subject.influence - comparator.sign * comparator.influence
    mcse = float(np.std(diff, ddof=1) / math.sqrt(len(diff))) if len(diff) > 1 else math.nan
    return delta, mcse


def multiplier(cell: str, name: str) -> float:
    """The MCSE multiplier ``m`` of metric ``name`` at ``cell``."""
    return RELATIVE_MULTIPLIER.get(cell, BASE_MULTIPLIERS)[name]


def relative_margin(name: str, mcse_pair: float, cell: str) -> float:
    """The relative line's tolerance at ``cell``: ``max(m * MCSE_pair, eta)``."""
    return max(multiplier(cell, name) * mcse_pair, ETA[name])


def lower_bound(k: int, r: int, level: float = 0.95) -> float:
    """The one-sided Clopper-Pearson lower bound of ``k`` of ``r`` at ``level``."""
    return 0.0 if k == 0 else float(beta_quantile(1.0 - level, k, r - k + 1))


# ---- the gates ----------------------------------------------------------------------------------


# The arm frames of the property rows a table is being read from, split once by cell.  A table
# reads several hundred arm frames from the same rows; splitting once instead of filtering each
# time is a speed-up only (each frame is the same rows in the same order).
_INDEXED: ContextVar[tuple[pd.DataFrame, dict[str, pd.DataFrame]] | None] = ContextVar(
    "_INDEXED", default=None
)


@contextlib.contextmanager
def _indexed(rows: pd.DataFrame) -> Iterator[None]:
    if (active := _INDEXED.get()) is not None and active[0] is rows:
        yield
        return
    frames = {
        str(cell): chosen.sort_values("replicate", ignore_index=True)
        for cell, chosen in rows.groupby("cell", sort=False)
    }
    token = _INDEXED.set((rows, frames))
    try:
        yield
    finally:
        _INDEXED.reset(token)


def _arm_frame(rows: pd.DataFrame, group: str, estimator: str, tag: str, arm: str) -> pd.DataFrame:
    return _cell_frame(rows, cell_name(group, estimator, tag, arm))


def _cell_frame(rows: pd.DataFrame, cell: str) -> pd.DataFrame:
    """The rows of ``cell``, sorted by replicate."""
    active = _INDEXED.get()
    if active is not None and active[0] is rows:
        found = active[1].get(cell)
        return rows.iloc[0:0].reset_index(drop=True) if found is None else found
    chosen = rows.loc[rows["cell"] == cell]
    return chosen.sort_values("replicate", ignore_index=True)


def paired(a: pd.DataFrame, b: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    common = np.intersect1d(a["replicate"].to_numpy(), b["replicate"].to_numpy())

    def pick(frame: pd.DataFrame) -> pd.DataFrame:
        if np.array_equal(frame["replicate"].to_numpy(), common):
            # Already sorted, with every replicate in common: the selection is the whole frame.
            return frame.reset_index(drop=True)
        chosen = frame.loc[frame["replicate"].isin(common)]
        return chosen.sort_values("replicate", ignore_index=True)

    return pick(a), pick(b)


def _gate(**fields: Any) -> dict[str, Any]:
    base = dict.fromkeys(
        (
            "gate",
            "kind",
            "group",
            "estimator",
            "estimand",
            "arm",
            "comparator",
            "metric",
            "replicates",
            "value",
            "mcse",
            "line",
            "verdict",
            "cells",
        )
    )
    base.update(fields)
    return base


def _verdict(gated: bool, ok: bool, *, trend: bool = False) -> str:
    if gated:
        return "pass" if ok else "red"
    return "trend" if trend else "reading"


def _absolute_gates(
    rows: pd.DataFrame,
    group: Group,
    estimator: str,
    tag: str,
    arm: str,
    gated: bool,
    *,
    kind: str = ABSOLUTE,
) -> list[dict[str, Any]]:
    """Coverage and the SE ratio against the absolute lines; the standardized bias, a reading.

    The bias is never gated absolutely: the unbounded reference itself carries a finite-sample
    TMLE bias of about 0.08 SD at 32,000 (q05), so an absolute line tests the wrong thing.  It is
    gated relative to ``ref`` (:data:`RELATIVE_GATED`).
    """
    frame = _arm_frame(rows, group.name, estimator, tag, arm)
    if len(frame) < 2:
        return []
    found = metrics(frame)
    r = len(frame)
    cell = cell_name(group.name, estimator, tag, arm)
    trend = group.folds == "cf"
    common = {
        "kind": kind,
        "group": group.name,
        "estimator": estimator,
        "estimand": tag,
        "arm": arm,
        "replicates": r,
        "cells": cell,
    }
    cov, ratio, bias = found["coverage"], found["se_ratio"], found["bias"]
    return [
        _gate(
            gate=f"{cell}:coverage",
            metric="coverage",
            value=cov.value,
            mcse=cov.mcse,
            line=f">= {COVERAGE_LINE}",
            verdict=_verdict(gated, cov.value >= COVERAGE_LINE, trend=trend),
            **common,
        ),
        _gate(
            gate=f"{cell}:se_ratio",
            metric="se_ratio",
            value=ratio.value,
            mcse=ratio.mcse,
            line=f"in [{SE_RATIO_BAND[0]}, {SE_RATIO_BAND[1]}]",
            verdict=_verdict(
                gated, SE_RATIO_BAND[0] <= ratio.value <= SE_RATIO_BAND[1], trend=trend
            ),
            **common,
        ),
        _gate(
            gate=f"{cell}:bias",
            metric="bias",
            value=bias.value,
            mcse=bias.mcse,
            line="reading: |b| (gated only relative to ref)",
            verdict=_verdict(False, True, trend=trend),
            **common,
        ),
    ]


def _control_gates(
    rows: pd.DataFrame, group: Group, estimator: str, tag: str, arm: str, expect: str
) -> list[dict[str, Any]]:
    """A declared control: ``old`` must fail the SE-ratio line, ``ref`` must pass both lines.

    A control that does not behave as declared is red: the design then cannot show the failure
    the fix addresses, and the run is not used for the claim.
    """
    if expect == "passes":
        found = _absolute_gates(rows, group, estimator, tag, arm, True, kind=CONTROL)
        return [g | {"gate": f"{g['gate']}:control"} for g in found if g["metric"] != "bias"]
    frame = _arm_frame(rows, group.name, estimator, tag, arm)
    if len(frame) < 2:
        return []
    ratio = metrics(frame)["se_ratio"]
    cell = cell_name(group.name, estimator, tag, arm)
    return [
        _gate(
            gate=f"{cell}:se_ratio:control",
            kind=CONTROL,
            group=group.name,
            estimator=estimator,
            estimand=tag,
            arm=arm,
            metric="se_ratio",
            replicates=len(frame),
            value=ratio.value,
            mcse=ratio.mcse,
            line=f"< {SE_RATIO_BAND[0]} (the control fails the SE-ratio line)",
            verdict=_verdict(True, ratio.value < SE_RATIO_BAND[0]),
            cells=cell,
        )
    ]


def _relative_gates(
    rows: pd.DataFrame, group: Group, estimator: str, tag: str, comparator: str, gated: bool
) -> list[dict[str, Any]]:
    subject, other = paired(
        _arm_frame(rows, group.name, estimator, tag, SUBJECT_ARM),
        _arm_frame(rows, group.name, estimator, tag, comparator),
    )
    if len(subject) < 2:
        return []
    mine, theirs = metrics(subject), metrics(other)
    out = []
    for name in ETA:
        gated_metric = gated and name in RELATIVE_GATED.get((group.cell, comparator), ())
        delta, mcse = relative(name, mine[name], theirs[name])
        margin = relative_margin(name, mcse, group.cell)
        m = multiplier(group.cell, name)
        out.append(
            _gate(
                gate=f"{cell_name(group.name, estimator, tag, SUBJECT_ARM)}:vs_{comparator}:{name}",
                kind=RELATIVE,
                group=group.name,
                estimator=estimator,
                estimand=tag,
                arm=SUBJECT_ARM,
                comparator=comparator,
                metric=name,
                replicates=len(subject),
                value=delta,
                mcse=mcse,
                line=f">= -{margin:.6g} (max({m:g} MCSE_pair, {ETA[name]}))",
                verdict=_verdict(gated_metric, delta >= -margin, trend=group.folds == "cf"),
                cells=";".join(
                    cell_name(group.name, estimator, tag, arm) for arm in (SUBJECT_ARM, comparator)
                ),
            )
        )
    return out


def _shown(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.loc[frame["record_shown"].astype(int) == 1]


def floor_passes(frame: pd.DataFrame) -> tuple[bool, dict[str, float]]:
    """The near-violation floor on one arm's fits, and the numbers it read."""
    shown = _shown(frame)
    r, s = len(frame), len(shown)
    withheld = 1.0 - s / r if r else math.nan
    cov = float(shown["covered"].mean()) if s else math.nan
    ratio = float(shown["std_error"].mean() / shown["estimate"].std(ddof=1)) if s > 1 else math.nan
    by_interval = s > 1 and cov >= FLOOR_COVERAGE and ratio >= FLOOR_SE_RATIO
    return bool(by_interval or withheld >= FLOOR_WITHHELD), {
        "shown": float(s),
        "withheld": withheld,
        "coverage": cov,
        "se_ratio": ratio,
    }


def _floor_gate(
    rows: pd.DataFrame, group: Group, estimator: str, tag: str, arm: str, gated: bool
) -> list[dict[str, Any]]:
    frame = _arm_frame(rows, group.name, estimator, tag, arm)
    if frame.empty:
        return []
    ok, read = floor_passes(frame)
    cell = cell_name(group.name, estimator, tag, arm)
    return [
        _gate(
            gate=f"{cell}:floor",
            kind=FLOOR,
            group=group.name,
            estimator=estimator,
            estimand=tag,
            arm=arm,
            metric="floor",
            replicates=len(frame),
            value=read["withheld"],
            mcse=math.nan,
            line=(
                f"shown: coverage {read['coverage']:.4f} >= {FLOOR_COVERAGE} and SE ratio "
                f"{read['se_ratio']:.4f} >= {FLOOR_SE_RATIO} ({read['shown']:.0f} shown), or "
                f"withheld share (value) >= {FLOOR_WITHHELD}"
            ),
            verdict=_verdict(gated, ok, trend=group.folds == "cf"),
            cells=cell,
        )
    ]


def shown_pair_reading(
    rows: pd.DataFrame, group: Group, estimator: str, tag: str
) -> list[dict[str, Any]]:
    """``auto``'s shown intervals against :data:`SHOWN_COMPARATOR`'s on the same draws, a reading.

    The keys where ``auto`` shows an interval, paired with the comparator's fits of those keys:
    the value is ``auto``'s coverage minus the comparator's.  It reads whether the bound degrades
    the intervals it lets through, and gates nothing: the comparator's coverage on the shown draws
    carries the estimator's finite-sample coverage, which no bound causes, and whether the status
    selects the under-covering fits is the pre-registered :func:`t2_selectivity`.  With at least
    :data:`SHOWN_MIN_FITS` shown fits the line names the margin C4's relative coverage check would
    use; with fewer it names no line.
    """
    subject, other = paired(
        _arm_frame(rows, group.name, estimator, tag, SUBJECT_ARM),
        _arm_frame(rows, group.name, estimator, tag, SHOWN_COMPARATOR),
    )
    if subject.empty:
        return []
    keep = (subject["record_shown"].astype(int) == 1).to_numpy()
    s = int(keep.sum())
    if s:
        delta, mcse = relative(
            "coverage",
            coverage(subject.loc[keep, "covered"].to_numpy()),
            coverage(other.loc[keep, "covered"].to_numpy()),
        )
    else:
        delta, mcse = math.nan, math.nan
    over = f"{s} of {len(subject)} paired fits auto shows"
    if s >= SHOWN_MIN_FITS:
        margin = relative_margin("coverage", mcse, group.cell)
        m = multiplier(group.cell, "coverage")
        line = (
            f"reading, not gated: over the {over}; C4's relative coverage line would sit at "
            f"-{margin:.6g} (max({m:g} MCSE_pair, {ETA['coverage']}))"
        )
    else:
        line = f"reading, not gated: {over}, fewer than {SHOWN_MIN_FITS}; no line is read"
    return [
        _gate(
            gate=f"{cell_name(group.name, estimator, tag, SUBJECT_ARM)}:shown_coverage",
            kind=SHOWN,
            group=group.name,
            estimator=estimator,
            estimand=tag,
            arm=SUBJECT_ARM,
            comparator=SHOWN_COMPARATOR,
            metric="coverage",
            replicates=s,
            value=delta,
            mcse=mcse,
            line=line,
            verdict=_verdict(False, True, trend=group.folds == "cf"),
            cells=";".join(
                cell_name(group.name, estimator, tag, arm)
                for arm in (SUBJECT_ARM, SHOWN_COMPARATOR)
            ),
        )
    ]


def _identity_gate(rows: pd.DataFrame, group: Group, estimator: str) -> list[dict[str, Any]]:
    """The identity over every applicable (regimen, horizon) fit of the group's keys.

    Red when a fit breaks it, and red when fewer than :data:`IDENTITY_MIN_FITS` fits apply: a
    gate that read nothing would pass vacuously.
    """
    cells = [
        cell_name(group.name, estimator, tag, arm) for tag in ESTIMANDS for arm in ("auto", "old")
    ]
    frame = _cell_frame(rows, cells[0])
    if frame.empty:
        return []
    # Every row of a key and estimator carries the key's two counts; read one cell's.
    fits = int(np.nansum(frame["record_identity_fits"].astype(float)))
    broken = int(np.nansum(frame["record_identity_broken"].astype(float)))
    return [
        _gate(
            gate=f"{group.name}__{estimator}:identity",
            kind=IDENTITY,
            group=group.name,
            estimator=estimator,
            estimand="every level and contrast at every horizon",
            arm="auto",
            comparator="old",
            metric="identity",
            replicates=fits,
            value=float(broken),
            mcse=math.nan,
            line=(
                "0 applicable fits (every scored fitted cumulative g >= 0.01) with auto != old, "
                f"over at least {IDENTITY_MIN_FITS} applicable fits (replicates column)"
            ),
            verdict=_verdict(True, broken == 0 and fits >= IDENTITY_MIN_FITS),
            cells=";".join(cells),
        )
    ]


def _trigger_gate(
    rows: pd.DataFrame, group: Group, estimator: str, gated: bool
) -> list[dict[str, Any]]:
    """No withheld status the trigger reconstruction cannot explain (T1, T2 or inherited)."""
    cells = [
        cell_name(group.name, estimator, tag, arm) for tag in ESTIMANDS for arm in group.spec.arms
    ]
    frames = [_cell_frame(rows, cell) for cell in cells]
    read = sum(len(frame) for frame in frames)
    if read == 0:
        return []
    unexplained = sum(
        int((frame["record_trigger"].fillna("") == "unexplained").sum()) for frame in frames
    )
    return [
        _gate(
            gate=f"{group.name}__{estimator}:trigger",
            kind=TRIGGER,
            group=group.name,
            estimator=estimator,
            estimand="both",
            arm="all",
            metric="unexplained",
            replicates=read,
            value=float(unexplained),
            mcse=math.nan,
            line="0 withheld fits that neither T1, T2 nor a withheld level explains",
            verdict=_verdict(gated, unexplained == 0, trend=group.folds == "cf"),
            cells=";".join(cells),
        )
    ]


def _trigger_gated(group: Group) -> bool:
    return group.folds == "is" and group.spec.role != "reported"


def gate_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Every gate and every gated-form reading, read off the property rows alone."""
    with _indexed(rows):
        return _gate_table(rows)


def _gate_table(rows: pd.DataFrame) -> pd.DataFrame:
    out: list[dict[str, Any]] = []
    for group in GROUPS.values():
        spec = group.spec
        insample = group.folds == "is"
        for estimator in ESTIMATORS:
            for tag in ESTIMANDS:
                for arm in spec.arms:
                    absolute = insample and arm == SUBJECT_ARM and group.cell in ("c1", "c2")
                    out += _absolute_gates(rows, group, estimator, tag, arm, absolute)
                    expect = CONTROLS.get((group.cell, arm))
                    if insample and expect:
                        out += _control_gates(rows, group, estimator, tag, arm, expect)
                for comparator in (a for a in spec.arms if a != SUBJECT_ARM):
                    gated = insample and (group.cell, comparator) in RELATIVE_GATED
                    out += _relative_gates(rows, group, estimator, tag, comparator, gated)
                if spec.role == "floor":
                    for arm in spec.arms:
                        gated = insample and arm == SUBJECT_ARM
                        out += _floor_gate(rows, group, estimator, tag, arm, gated)
                if group.cell in ("c4", "c5", "c6", "c7"):
                    out += shown_pair_reading(rows, group, estimator, tag)
            if "old" in spec.arms:
                out += _identity_gate(rows, group, estimator)
            out += _trigger_gate(rows, group, estimator, _trigger_gated(group))
    return pd.DataFrame(out)


def gated_cells() -> dict[str, tuple[str, ...]]:
    """Each cell a gate reads, with every cell that gate reads (its pair).

    Declared, so the roles and the accounting do not depend on the run: the gates of
    :func:`gate_table` that can be ``pass`` or ``red``.
    """
    reads: dict[str, set[str]] = {}

    def add(*cells: str) -> None:
        for cell in cells:
            reads.setdefault(cell, set()).update(cells)

    for group in GROUPS.values():
        insample = group.folds == "is"
        for estimator in ESTIMATORS:
            for tag in ESTIMANDS:
                subject = cell_name(group.name, estimator, tag, SUBJECT_ARM)
                if insample and group.cell in ("c1", "c2", "c4", "c6", "c7"):
                    add(subject)
                for cell, comparator in RELATIVE_GATED:
                    if insample and group.cell == cell:
                        add(subject, cell_name(group.name, estimator, tag, comparator))
                for cell, arm in CONTROLS:
                    if insample and group.cell == cell:
                        add(cell_name(group.name, estimator, tag, arm))
            if _trigger_gated(group):
                add(
                    *(
                        cell_name(group.name, estimator, tag, arm)
                        for tag in ESTIMANDS
                        for arm in group.spec.arms
                    )
                )
            if "old" in group.spec.arms:
                add(
                    *(
                        cell_name(group.name, estimator, tag, arm)
                        for tag in ESTIMANDS
                        for arm in ("auto", "old")
                    )
                )
    return {cell: tuple(sorted(other)) for cell, other in reads.items()}


# ---- the readings -------------------------------------------------------------------------------


def _bin(share: float) -> str:
    if share <= CLIP_BINS[0]:
        return "0"
    for low, high in itertools.pairwise(CLIP_BINS):
        if share <= high:
            return f"({low:g}, {high:g}]"
    return f"> {CLIP_BINS[-1]:g}"


def _reading(**fields: Any) -> dict[str, Any]:
    base = dict.fromkeys(
        (
            "group",
            "estimator",
            "estimand",
            "arm",
            "reading",
            "stratum",
            "fits",
            "value",
            "low",
            "high",
            "mcse",
        )
    )
    base.update(fields)
    return base


def _binomial_mcse(k: int, r: int) -> float:
    return math.sqrt(k / r * (1.0 - k / r) / r) if r else math.nan


def _clopper_pearson(k: int, r: int) -> tuple[float, float]:
    """The two-sided 95% Clopper-Pearson interval of ``k`` of ``r``."""
    if not r:
        return math.nan, math.nan
    return lower_bound(k, r, 0.975), 1.0 - lower_bound(r - k, r, 0.975)


def _rmse_ratio(
    subject: pd.DataFrame, other: pd.DataFrame, seed: int
) -> tuple[float, float, float]:
    e1 = (subject["estimate"] - subject["truth"]).to_numpy() ** 2
    e2 = (other["estimate"] - other["truth"]).to_numpy() ** 2
    ratio = math.sqrt(e1.mean() / e2.mean())
    rng = np.random.default_rng(seed)
    index = rng.integers(0, len(e1), size=(BOOTSTRAP, len(e1)))
    boot = np.sqrt(e1[index].mean(axis=1) / e2[index].mean(axis=1))
    low, high = np.quantile(boot, [0.025, 0.975])
    return ratio, float(low), float(high)


def reading_table(rows: pd.DataFrame) -> pd.DataFrame:
    """The reported readings: mechanism, tails, weights, RMSE ratio and status calibration.

    The calibration (coverage by clipped-share bin and by the IC-Kish flag, of the plug-in
    interval every fit computes, shown or not) is read on every group and arm, so C1 and C2,
    where plug-in coverage is nominal, show whether the status over-withholds; C1 ``auto``'s
    shown share is set against the declared :data:`C1_SHOWN_BAND`.
    """
    with _indexed(rows):
        return _reading_table(rows)


def _reading_table(rows: pd.DataFrame) -> pd.DataFrame:
    out: list[dict[str, Any]] = []
    for group in GROUPS.values():
        for estimator in ESTIMATORS:
            for tag in ESTIMANDS:
                where = {"group": group.name, "estimator": estimator, "estimand": tag}
                for arm in group.spec.arms:
                    frame = _arm_frame(rows, group.name, estimator, tag, arm)
                    if len(frame) < 2:
                        continue
                    sd = float(frame["estimate"].std(ddof=1))
                    z = (frame["estimate"] - frame["truth"]).abs() / sd
                    shown = frame["record_shown"].astype(int)
                    statuses = frame["record_status"].value_counts().to_dict()
                    triggers = frame["record_trigger"].fillna("").value_counts().to_dict()
                    arm_at = {**where, "arm": arm, "fits": len(frame)}
                    out += [
                        _reading(
                            reading="clip_share_resolved",
                            value=frame["record_clip"].mean(),
                            high=frame["record_clip"].max(),
                            **arm_at,
                        ),
                        _reading(
                            reading="clip_share_0.01",
                            value=frame["record_clip01"].mean(),
                            high=frame["record_clip01"].max(),
                            **arm_at,
                        ),
                        _reading(
                            reading="min_g_hat_cum",
                            value=frame["record_min_g"].median(),
                            low=frame["record_min_g"].min(),
                            **arm_at,
                        ),
                        _reading(
                            reading="resolved_bound", value=frame["record_bound"].iloc[0], **arm_at
                        ),
                        _reading(
                            reading="p99_abs_error_over_sd",
                            value=float(np.quantile(z, 0.99)),
                            **arm_at,
                        ),
                        _reading(
                            reading="max_weight",
                            value=frame["record_max_weight"].median(),
                            high=frame["record_max_weight"].max(),
                            **arm_at,
                        ),
                        _reading(reading="shown_share", value=float(shown.mean()), **arm_at),
                        _reading(
                            reading="seconds_per_fit",
                            value=frame["record_seconds"].mean(),
                            **arm_at,
                        ),
                        *(
                            _reading(
                                reading="status", stratum=str(k), value=v / len(frame), **arm_at
                            )
                            for k, v in sorted(statuses.items())
                        ),
                        *(
                            _reading(
                                reading="trigger",
                                stratum=str(k) or "none",
                                value=v / len(frame),
                                **arm_at,
                            )
                            for k, v in sorted(triggers.items())
                        ),
                    ]
                    out += _calibration(frame, arm_at)
                    if group.cell == "c1" and arm == SUBJECT_ARM:
                        share = float(shown.mean())
                        low, high = C1_SHOWN_BAND
                        out.append(
                            _reading(
                                reading="shown_share_vs_expected",
                                stratum="inside" if low <= share <= high else "outside",
                                value=share,
                                low=low,
                                high=high,
                                **arm_at,
                            )
                        )
                if SHOWN_COMPARATOR in group.spec.arms:
                    out += _shown_readings(rows, group, estimator, tag, where)
                if "old" in group.spec.arms:
                    subject, other = paired(
                        _arm_frame(rows, group.name, estimator, tag, SUBJECT_ARM),
                        _arm_frame(rows, group.name, estimator, tag, "old"),
                    )
                    if len(subject) > 1:
                        seed = stream_seed(STUDY, "rmse", group.name, estimator, tag)
                        ratio, low, high = _rmse_ratio(subject, other, seed)
                        out.append(
                            _reading(
                                reading="rmse_ratio_auto_over_old",
                                arm="auto",
                                fits=len(subject),
                                value=ratio,
                                low=low,
                                high=high,
                                **where,
                            )
                        )
    out += t2_selectivity(rows)
    return pd.DataFrame(out)


def _shown_readings(
    rows: pd.DataFrame, group: Group, estimator: str, tag: str, where: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """``auto``'s shown coverage, and the comparator's coverage by ``auto``'s status.

    ``shown_coverage`` is the coverage of ``auto``'s shown intervals.
    ``comparator_coverage_by_auto_status`` reads :data:`SHOWN_COMPARATOR`'s coverage on the draws
    ``auto`` shows and on those it withholds, and ``comparator_shown_minus_withheld`` their
    difference: a status that selects the under-covering fits shows a lower comparator coverage
    among the withheld, so a positive difference.  Each coverage carries a two-sided 95%
    Clopper-Pearson interval and its binomial MCSE; the difference carries the MCSE of two
    independent proportions.
    """
    subject, other = paired(
        _arm_frame(rows, group.name, estimator, tag, SUBJECT_ARM),
        _arm_frame(rows, group.name, estimator, tag, SHOWN_COMPARATOR),
    )
    if subject.empty:
        return []
    keep = (subject["record_shown"].astype(int) == 1).to_numpy()
    k, s = int(subject.loc[keep, "covered"].sum()), int(keep.sum())
    low, high = _clopper_pearson(k, s)
    out = [
        _reading(
            reading="shown_coverage",
            arm=SUBJECT_ARM,
            fits=s,
            value=k / s if s else math.nan,
            low=low,
            high=high,
            mcse=_binomial_mcse(k, s),
            **where,
        )
    ]
    counts = {}
    for label, mask in (("shown", keep), ("withheld", ~keep)):
        chosen = other.loc[mask, "covered"]
        kc, rc = int(chosen.sum()), len(chosen)
        counts[label] = (kc, rc)
        low, high = _clopper_pearson(kc, rc)
        out.append(
            _reading(
                reading="comparator_coverage_by_auto_status",
                arm=SHOWN_COMPARATOR,
                stratum=label,
                fits=rc,
                value=kc / rc if rc else math.nan,
                low=low,
                high=high,
                mcse=_binomial_mcse(kc, rc),
                **where,
            )
        )
    gap, gap_mcse = _gap(*counts["shown"], *counts["withheld"])
    out.append(
        _reading(
            reading="comparator_shown_minus_withheld",
            arm=SHOWN_COMPARATOR,
            fits=len(subject),
            value=gap,
            mcse=gap_mcse,
            **where,
        )
    )
    return out


def _gap(ks: int, ns: int, kw: int, nw: int) -> tuple[float, float]:
    """Coverage on the shown draws minus on the withheld draws, and its MCSE."""
    if not ns or not nw:
        return math.nan, math.nan
    return ks / ns - kw / nw, math.hypot(_binomial_mcse(ks, ns), _binomial_mcse(kw, nw))


def t2_selectivity(rows: pd.DataFrame) -> list[dict[str, Any]]:
    """The pre-registered T2 selectivity reading, one per estimand.

    On :data:`SELECTIVITY_GROUP`, pooled over :data:`ESTIMATORS`: ``auto``'s shown coverage
    (value) with its two-sided 95% Clopper-Pearson interval, and the comparator's coverage on the
    shown draws minus on the withheld draws (``gap``, with ``gap_mcse``).  The stratum is
    ``not_selective`` when the upper bound is below :data:`SELECTIVITY_UPPER` or the gap is below
    :math:`-` :data:`SELECTIVITY_Z` times its MCSE, ``no_shown_fits`` when ``auto`` shows nothing,
    else ``not_refuted``.  ``not_selective`` obliges the X164 row to fix T2 inside F5 before it
    merges (the module docstring).  Pooling counts a draw once per estimator, so its intervals are
    narrower than the draws support, which errs towards ``not_selective``.
    """
    group = GROUPS[SELECTIVITY_GROUP]
    out = []
    for tag in ESTIMANDS:
        k = s = ks = ns = kw = nw = 0
        for estimator in ESTIMATORS:
            subject, other = paired(
                _arm_frame(rows, group.name, estimator, tag, SUBJECT_ARM),
                _arm_frame(rows, group.name, estimator, tag, SHOWN_COMPARATOR),
            )
            if subject.empty:
                continue
            keep = (subject["record_shown"].astype(int) == 1).to_numpy()
            k += int(subject.loc[keep, "covered"].sum())
            s += int(keep.sum())
            ks += int(other.loc[keep, "covered"].sum())
            ns += int(keep.sum())
            kw += int(other.loc[~keep, "covered"].sum())
            nw += int((~keep).sum())
        if not s and not nw:
            continue
        low, high = _clopper_pearson(k, s)
        gap, gap_mcse = _gap(ks, ns, kw, nw)
        if not s:
            stratum = "no_shown_fits"
        elif high < SELECTIVITY_UPPER or gap < -SELECTIVITY_Z * gap_mcse:
            stratum = "not_selective"
        else:
            stratum = "not_refuted"
        out.append(
            {
                **_reading(
                    group=group.name,
                    estimator="pooled",
                    estimand=tag,
                    arm=SUBJECT_ARM,
                    reading="t2_selectivity",
                    stratum=stratum,
                    fits=s,
                    value=k / s if s else math.nan,
                    low=low,
                    high=high,
                    mcse=_binomial_mcse(k, s),
                ),
                "gap": gap,
                "gap_mcse": gap_mcse,
            }
        )
    return out


def _calibration(frame: pd.DataFrame, at: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Coverage by clipped-share bin and by the IC-Kish flag, and the tau_clip reading."""
    at = {k: v for k, v in at.items() if k != "fits"}
    out = []
    bins = frame["record_clip"].astype(float).map(_bin)
    for label in [
        "0",
        *(f"({lo:g}, {hi:g}]" for lo, hi in itertools.pairwise(CLIP_BINS)),
        f"> {CLIP_BINS[-1]:g}",
    ]:
        chosen = frame.loc[bins == label]
        out.append(
            _reading(
                reading="coverage_by_clip_bin",
                stratum=label,
                fits=len(chosen),
                value=chosen["covered"].mean() if len(chosen) else math.nan,
                **at,
            )
        )
    flag = frame["record_vrs"].astype(float) > KISH_THRESHOLD
    for label, chosen in (("kish_flag", frame.loc[flag]), ("kish_clear", frame.loc[~flag])):
        out.append(
            _reading(
                reading="coverage_by_kish",
                stratum=label,
                fits=len(chosen),
                value=chosen["covered"].mean() if len(chosen) else math.nan,
                **at,
            )
        )
    tau = math.nan
    for edge in CLIP_BINS:
        chosen = frame.loc[frame["record_clip"].astype(float) <= edge]
        k, r = int(chosen["covered"].sum()), len(chosen)
        if r and k / r >= TAU_COVERAGE and lower_bound(k, r) >= FLOOR_COVERAGE:
            tau = edge
    out.append(_reading(reading="tau_clip", value=tau, fits=len(frame), **at))
    return out


__all__ = [
    "ARMS",
    "CELL_SPECS",
    "GROUPS",
    "PROPERTY_CELLS",
    "STUDY",
    "draw",
    "draw_and_fit",
    "fit",
    "gate_table",
    "key_rows",
    "reading_table",
    "t2_selectivity",
]
