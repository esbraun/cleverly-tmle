"""The red-cell ledger: every red verdict a registered study publishes, and the ask that owns it.

A ``reporting`` study publishes its red verdicts instead of refusing to publish, which is the
whole point of the policy -- and also why a red cell can sit on a study page for months with no
record of who is meant to close it.  RM18's prose named most of them and missed one outright:
the paired ``ate_policy[+0.25 vs natural course]`` row of ``shift-policies`` was red and no
roadmap row mentioned it.  A hand-kept list drifts the same way every hand-typed number does.

So the ledger is generated.  :func:`red_rows` reads each study's committed verdict tables,
:data:`OWNERS` declares which roadmap ask owns each red row, and :func:`findings` states every
way the two can disagree.  ``tests/unit/test_red_cell_ledger.py`` asserts there are none and that
the published page is what :func:`fill` renders.

Three kinds of row can be red, and each is read the way the regeneration gates it.

* A **truth** row of ``performance-tests.csv`` that fails.  The comparator's own row is left
  out when the study declares an accepted reference failure, as ``regenerate.py`` does.
* A **paired** row of ``equivalence.csv`` that fails.  The verdict is *recomputed* from the
  committed leg endpoints rather than read off ``passed``, and a disagreement is refused.  A
  ledger that trusted the column would inherit any hand edit to it.  A study with
  ``paired_role="descriptive"`` publishes no paired verdict, so none of its paired rows is
  read.
* A **property** row of ``properties.csv`` that fails its own rule *or* its family's joint
  clause, which is the rule ``claims.property_cells_passed`` counts by.  A diagnostic row
  states no verdict and is never red.  A row that only its property failure accounting
  (``property-failure-accounting.csv``) turns red names the accounting in ``fails by``.
* An **accounting** row of ``failure-accounting.csv``: a hook audit that the study's recorded
  fitting failures leave red.  A truth or paired cell that the accounting leaves red stays a
  truth or paired row, and its ``fails by`` names the accounting.

A ``gated`` study may publish a red row only by a named exception (:data:`ACCEPTED_BY_EXCEPTION`),
which the project owner grants in writing.  An exception with no owner is a row accepted as
valid: the ledger lists no row that has no ask to close it, and its table labels it accepted.
An exception that also has an owner only lifts the ``reporting`` requirement: the row stays in
the ledger under its owner, and its table still prints it as failed.

A study module may also define a ``scientific_failures`` hook, which the regeneration driver
adds to the failures it gates or reports.  Those hooks audit fits rather than publish verdict
cells, and the ledger does not read them.  :data:`EXCLUDED_HOOKS` names every study that has
one and what the hook reports, and ``tests/unit/test_red_cell_ledger.py`` fails when a new hook
appears, and when a ``gated`` study's hook reports a failure in its committed artefacts.
``claims.load`` is never called either: it reads the multi-megabyte replication archives, and
no verdict here needs them.

Run it after ``python -m tests.studies.evidence.document``, which also calls :func:`fill`::

    python -m tests.studies.evidence.red_cells
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from tests.documents import pipe_table
from tests.studies.evidence import failures, property_failures, property_verdicts
from tests.studies.evidence.comparison import ComparisonVerdict, comparison_verdict
from tests.studies.evidence.document import _CLOSE, _OPEN, _table, measured, render
from tests.studies.evidence.manifest import write_lines
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord, registered

#: The published ledger.
PAGE = ROOT / "docs" / "technical-reference" / "method-evidence" / "red-cells.md"

#: The roadmap, and the header of its "Red-cell owners" table, whose ``id`` column names every
#: owner.
ROADMAP = ROOT / "docs" / "roadmap.md"
OWNER_TABLE = ("id", "work", "acceptance")

#: Where a reader finds each owner.  ``F18``, ``F19`` and ``F27`` have sections of their own;
#: every other owner is a row of the roadmap's "Red-cell owners" table.
_OWNERS_SECTION = "red-cell-owners"
_OWNER_ANCHORS = {
    "F18": "f18-selector-path-c-tmle-inference",
    "F19": "f19-outcome-adaptive-c-tmle-generated-design-inference",
    # The owner of every red cell of the reporting study ``learned-rule-cvtmle-boundary``.
    "F27": "f27-learned-policy-value-outside-the-published-conditions",
}

#: The kinds of red row, in the order the ledger prints them.  An ``accounting`` row is a hook
#: audit that a recorded fitting failure leaves red (``failure-accounting.csv``).
KINDS = ("truth", "paired", "property", "accounting")

#: The three generated blocks of :data:`PAGE`.
BLOCKS = ("red-cell-summary", "red-cells", "reporting-without-red")

SUMMARY_COLUMNS = ("owner", "red rows", "studies")
RED_COLUMNS = ("study", "kind", "row", "role", "fails by", "measured", "owner")
QUIET_COLUMNS = ("study", "verdicts it publishes", "red rows")


@dataclass(frozen=True, order=True)
class RedKey:
    """Which committed verdict a ledger row is.

    Parameters
    ----------
    slug : str
        The study's registered slug.
    kind : str
        One of :data:`KINDS`.
    key : str
        ``property/cell`` for a property row, ``scenario/estimand`` for a paired row,
        ``implementation/scenario/estimand`` for a truth row, and ``table/leg`` for an
        accounting row.
    """

    slug: str
    kind: str
    key: str


@dataclass(frozen=True)
class RedRow:
    """One red verdict, with what it failed and the endpoint it failed on.

    Parameters
    ----------
    key : RedKey
        The verdict this row is.
    role : str
        The property role, ``paired``, or the implementation a truth row judges.
    fails_by : str
        Which rule, clause or leg failed.
    measured : str
        The endpoints the failed verdict was read from.
    """

    key: RedKey
    role: str
    fails_by: str
    measured: str


#: Red truth rows and property cells whose failing Wald reading is a reporting one, because n is
#: below the tail size of the quantity, each with the ``fails by`` text that says so.  The row
#: reads red on its own verdict, and it blocks nothing.  ``tests/unit/test_long_horizon_design.py``
#: checks that no gated list holds a truth row here, and
#: ``tests/unit/test_longitudinal_sdr_design.py`` checks that each property cell here is in that
#: study's ``BELOW_TAIL_SIZE`` and fails on its coverage floor alone.
REPORTING_ROWS: Mapping[RedKey, str] = {
    RedKey(
        "long-horizon-sdr",
        "truth",
        "cleverly-long-horizon-sdr/sdr_categorical_k5_switch/ey_regimen[switch]",
    ): "its truth legs; a reporting row, with n below the tail size",
    RedKey(
        "longitudinal-sdr",
        "property",
        "sequential_double_robustness/both_correct__n_2000",
    ): "its coverage floor; a reporting cell, with n below the tail size",
}


@dataclass(frozen=True)
class AcceptedRow:
    """A red verdict of a ``gated`` study that the project owner admitted by a named exception.

    Parameters
    ----------
    reason : str
        What was decided, by whom and when, and the reading that supports it.
    replicates_sha256 : str
        The hash of the ``replicates.parquet`` the owner accepted.  A rerun of the study writes
        another file, and the exception then fails until it is removed.
    """

    reason: str
    replicates_sha256: str


#: The project owner's decision on the over-wide rows of two gated studies re-run at 4940e26b.
_RERUN_DECISION = (
    'Eric, 2026-12-22 21:53Z, on the X151 decision card "Accept 5 slightly-too-wide readings in '
    'two re-run gated studies?": "Accept them, owners named". '
)
_MULTI_ARM_ACCEPTED = (
    _RERUN_DECISION + "The calibrated propensity variance of 0.2.12 adds about 2% to these "
    "standard errors and moves no estimate. The four rows read SE ratios of 1.119 to 1.126, with "
    "99% upper ends of 1.200 to 1.203 against the limit of 1.2, and coverage of 0.966 to 0.971. "
    "X315-calibrated-variance owns them."
)
#: The red verdicts of ``gated`` studies admitted by a named exception.  Each row stays red in
#: the committed tables, and the ledger does not require the ``reporting`` policy for it.  A row
#: :data:`OWNERS` does not list was accepted as valid; a row it lists stays owned until its ask
#: closes.  ``tests/unit/test_red_cell_ledger.py`` ratchets each entry: it fails when the cell
#: turns green or the study is rerun, and it admits no other row.
ACCEPTED_BY_EXCEPTION: Mapping[RedKey, AcceptedRow] = {
    RedKey(
        "adaptive-tmle-selective",
        "truth",
        "cleverly-adaptive-tmle-selective/s6_cv/psi",
    ): AcceptedRow(
        reason=(
            "Eric, 2026-11-10: \"if the bias is not a defect, i don't want to run a repeat "
            "study - that's wasteful. let's make any exception and accept the study as valid.\" "
            "The diagnosis (plans X90-progress.md, S6 red-cell diagnosis 2) found no defect. "
            "The bias leg of the cross-validated form reads 0.0291 (0.20 SD, 99% interval 0.0216 "
            "to 0.0366 against the margin of 0.0356), from a finite-sample term of order K/n_v "
            "in its targeting step. The projection truth is within 0.0035 of Psi and the "
            "projection coverage is 0.945. The margin, count, law, seed, learner and label "
            "are unchanged since the declaration at c6f9e51c. The study was rerun once at "
            "65a9ed7f for the interval's degrees of freedom (X148-F11), and that rerun left the "
            "bias reading as it was, so this entry pins the rerun's replications."
        ),
        replicates_sha256="c0f1e57a942145731ed25d912f4e56321396a188fcca0f074297741eea720023",
    ),
    **{
        RedKey(
            "canonical-multi-arm-tmle",
            "truth",
            f"cleverly-multi-arm-tmle/multi_arm_binary/{estimand}",
        ): AcceptedRow(
            reason=_MULTI_ARM_ACCEPTED,
            replicates_sha256="c598adf97b50cc402c31f8bd4f88aa6e908f1d4688fae6b4d89a462a37df5d65",
        )
        for estimand in (
            "ate[medium vs high]",
            "or[medium vs high]",
            "rr[low vs high]",
            "rr[medium vs high]",
        )
    },
    RedKey(
        "ctmle-oat-per-arm-parametric",
        "property",
        "interval_calibration/kappa_cubic__ey0__corrected",
    ): AcceptedRow(
        reason=(
            _RERUN_DECISION + "The fits that widen the cubic-kappa arm-0 mean hold the leverage "
            "factor at 3 and carry the sparse-arm label. The cell reads an SE ratio of 1.071, "
            "with a 99% upper end of 1.086 against the band's 1.07, and coverage of 0.961 inside "
            "its band. X313-held-factor owns it."
        ),
        replicates_sha256="f06213f6e0f6506dd075d0fab3131335bc4817801ebd24039c1e64dadcc19b5e",
    ),
}


#: The per-key floor table a moments record commits (X54 (l) plan 5.7, test 15).
MOMENT_FLOOR_TABLE = "point-floors.csv"


def package_floor(package_family: str, kind: str) -> int:
    """The floor the package ships for one floor key: the family's ATE floor for the measured
    point estimand, else its ``POINT_ESTIMAND_FLOORS`` entry."""
    from cleverly import _inference_status as status

    if kind == status.MEASURED_POINT_ESTIMAND:
        return int(status.CLUSTER_INTERVAL_FLOORS[package_family])
    return int(status.POINT_ESTIMAND_FLOORS[(package_family, kind)])


def over_package(row: Any) -> bool:
    """Whether a floor-table row's recorded floor exceeds the package's entry (the X151
    over-width keys of ``few-cluster-point-estimands``, owned by ``X151-F5``)."""
    return int(row.floor) > package_floor(str(row.package_family), str(row.kind))


def moment_floor_keys(path: Path, *, raised: bool) -> list[str]:
    """The ledger keys of a moments record's floor table: one per ``family/kind`` key that
    holds a red cell, every one of them owned by its route (``unowned`` is 0). ``raised``
    selects the keys whose recorded floor exceeds the package's entry (:func:`over_package`),
    or the others."""
    table = pd.read_csv(path)
    held = table.loc[(table["reds"] > 0) & (table["unowned"] == 0)]
    return [
        f"key/{row.family}/{row.kind}" for row in held.itertuples() if over_package(row) == raised
    ]


def _keys(slug: str, kind: str, *keys: str) -> tuple[RedKey, ...]:
    return tuple(RedKey(slug, kind, key) for key in keys)


#: The roadmap ask that owns each red row, by its ``id`` in the "Red-cell owners" table.
#:
#: Written owner-first so a reader sees each ask's cells together, and flattened into
#: :data:`OWNERS` below, which refuses a row claimed twice.  Every entry must be red and every
#: red row must have an entry; :func:`findings` states both directions.
CLAIMS: dict[str, tuple[RedKey, ...]] = {
    "F18": (
        *_keys(
            "canonical-ctmle-selector",
            "property",
            "selector_necessity/collaborative",
            "selector_necessity/empty_control",
            "type_i_error/sharp_null",
        ),
        *_keys(
            "canonical-multi-arm-ctmle-selector",
            "property",
            "selector_necessity/greedy",
            "selector_necessity/ordered",
            "selector_necessity/discrete",
            "selector_necessity/empty_control",
            "interval_calibration/correctly_specified",
        ),
        # The declared expected red of X16: learners_collaborative fails its bias rule
        # (design review S3), and the family's joint clause takes the other two cells.
        *_keys(
            "canonical-ctmle-sequences",
            "property",
            "selector_necessity/learners_collaborative",
            "selector_necessity/lasso_collaborative",
            "selector_necessity/empty_control",
        ),
    ),
    "F19": (
        *_keys(
            "canonical-multi-arm-ctmle-oat",
            "property",
            "generated_design/estimated",
            "generated_design/oracle_design",
        ),
        # The per-arm design's revert cells and every primary row they withhold.  Both
        # implementations miss coverage alike, because R ``drtmle`` with ``adapt_g`` computes
        # the same curve, and the two oracle-design rows are red by the joint clause only.
        *_keys(
            "ctmle-oat-per-arm",
            "truth",
            "cleverly-ctmle-oat-per-arm/binary_active/ate",
            "cleverly-ctmle-oat-per-arm/binary_active/ey0",
            "cleverly-ctmle-oat-per-arm/binary_active/ey1",
            "cleverly-ctmle-oat-per-arm/binary_active/or",
            "cleverly-ctmle-oat-per-arm/binary_active/paf",
            "cleverly-ctmle-oat-per-arm/binary_active/par",
            "cleverly-ctmle-oat-per-arm/binary_active/rr",
            "cleverly-ctmle-oat-per-arm/three_arm_active/ate[1 vs 0]",
            "cleverly-ctmle-oat-per-arm/three_arm_active/ate[2 vs 0]",
            "cleverly-ctmle-oat-per-arm/three_arm_active/ey[1]",
            "cleverly-ctmle-oat-per-arm/three_arm_active/ey[2]",
            "cleverly-ctmle-oat-per-arm/three_arm_active/or[1 vs 0]",
            "cleverly-ctmle-oat-per-arm/three_arm_active/or[2 vs 0]",
            "cleverly-ctmle-oat-per-arm/three_arm_active/rr[1 vs 0]",
            "cleverly-ctmle-oat-per-arm/three_arm_active/rr[2 vs 0]",
            "drtmle-r-oat-per-arm/binary_active/ate",
            "drtmle-r-oat-per-arm/binary_active/ey0",
            "drtmle-r-oat-per-arm/binary_active/ey1",
            "drtmle-r-oat-per-arm/binary_active/or",
            "drtmle-r-oat-per-arm/binary_active/paf",
            "drtmle-r-oat-per-arm/binary_active/par",
            "drtmle-r-oat-per-arm/binary_active/rr",
            "drtmle-r-oat-per-arm/three_arm_active/ate[1 vs 0]",
            "drtmle-r-oat-per-arm/three_arm_active/ate[2 vs 0]",
            "drtmle-r-oat-per-arm/three_arm_active/ey[1]",
            "drtmle-r-oat-per-arm/three_arm_active/ey[2]",
            "drtmle-r-oat-per-arm/three_arm_active/or[1 vs 0]",
            "drtmle-r-oat-per-arm/three_arm_active/or[2 vs 0]",
            "drtmle-r-oat-per-arm/three_arm_active/rr[1 vs 0]",
            "drtmle-r-oat-per-arm/three_arm_active/rr[2 vs 0]",
        ),
        *_keys(
            "ctmle-oat-per-arm",
            "property",
            "generated_design/binary_active__estimated",
            "generated_design/binary_active__oracle_design",
            "generated_design/three_arm_active__estimated",
            "generated_design/three_arm_active__oracle_design",
            "interval_calibration/binary_active__correctly_specified",
            "interval_calibration/binary_repeats__correctly_specified",
            "interval_calibration/binary_weighted__correctly_specified",
            "interval_calibration/three_arm_active__correctly_specified",
            "root_n_and_efficiency/n_2000",
            "root_n_and_efficiency/n_500",
            "root_n_and_efficiency/n_8000",
            "simultaneous_coverage/three_arm_active__simultaneous_band",
            "type_i_error/sharp_null",
        ),
        # The strata and missing-data extension: every red truth row of both implementations is
        # short on its standard error with an equivalent bias, the route its reading rule declared.
        *_keys(
            "ctmle-oat-per-arm-strata-missing",
            "truth",
            "cleverly-ctmle-oat-per-arm/missing_outcome/ate",
            "cleverly-ctmle-oat-per-arm/missing_outcome/ey0",
            "cleverly-ctmle-oat-per-arm/missing_outcome/ey1",
            "cleverly-ctmle-oat-per-arm/missing_outcome/or",
            "cleverly-ctmle-oat-per-arm/missing_outcome/rr",
            "cleverly-ctmle-oat-per-arm/missing_treatment/ate",
            "cleverly-ctmle-oat-per-arm/missing_treatment/ey0",
            "cleverly-ctmle-oat-per-arm/missing_treatment/ey1",
            "cleverly-ctmle-oat-per-arm/missing_treatment/or",
            "cleverly-ctmle-oat-per-arm/missing_treatment/rr",
            "cleverly-ctmle-oat-per-arm/strata/ate",
            "cleverly-ctmle-oat-per-arm/strata/ate[S=0]",
            "cleverly-ctmle-oat-per-arm/strata/ey0",
            "cleverly-ctmle-oat-per-arm/strata/ey1",
            "cleverly-ctmle-oat-per-arm/three_arm_missing/ate[1 vs 0]",
            "cleverly-ctmle-oat-per-arm/three_arm_missing/ate[2 vs 0]",
            "cleverly-ctmle-oat-per-arm/three_arm_missing/ey[1]",
            "cleverly-ctmle-oat-per-arm/three_arm_missing/ey[2]",
            "cleverly-ctmle-oat-per-arm/three_arm_missing/or[1 vs 0]",
            "cleverly-ctmle-oat-per-arm/three_arm_missing/or[2 vs 0]",
            "cleverly-ctmle-oat-per-arm/three_arm_missing/rr[1 vs 0]",
            "drtmle-r-oat-per-arm-strata-missing/missing_outcome/ate",
            "drtmle-r-oat-per-arm-strata-missing/missing_outcome/ey0",
            "drtmle-r-oat-per-arm-strata-missing/missing_outcome/ey1",
            "drtmle-r-oat-per-arm-strata-missing/missing_outcome/or",
            "drtmle-r-oat-per-arm-strata-missing/missing_outcome/rr",
            "drtmle-r-oat-per-arm-strata-missing/missing_treatment/ate",
            "drtmle-r-oat-per-arm-strata-missing/missing_treatment/ey0",
            "drtmle-r-oat-per-arm-strata-missing/missing_treatment/ey1",
            "drtmle-r-oat-per-arm-strata-missing/missing_treatment/or",
            "drtmle-r-oat-per-arm-strata-missing/missing_treatment/rr",
            "drtmle-r-oat-per-arm-strata-missing/strata/ate",
            "drtmle-r-oat-per-arm-strata-missing/strata/ate[S=0]",
            "drtmle-r-oat-per-arm-strata-missing/strata/ey0",
            "drtmle-r-oat-per-arm-strata-missing/strata/ey1",
            "drtmle-r-oat-per-arm-strata-missing/three_arm_missing/ate[1 vs 0]",
            "drtmle-r-oat-per-arm-strata-missing/three_arm_missing/ate[2 vs 0]",
            "drtmle-r-oat-per-arm-strata-missing/three_arm_missing/ey[1]",
            "drtmle-r-oat-per-arm-strata-missing/three_arm_missing/ey[2]",
            "drtmle-r-oat-per-arm-strata-missing/three_arm_missing/or[1 vs 0]",
            "drtmle-r-oat-per-arm-strata-missing/three_arm_missing/or[2 vs 0]",
            "drtmle-r-oat-per-arm-strata-missing/three_arm_missing/rr[1 vs 0]",
        ),
        *_keys(
            "ctmle-oat-per-arm-strata-missing",
            "property",
            "root_n_and_efficiency/n_2000",
            "root_n_and_efficiency/n_4000",
            "root_n_and_efficiency/n_8000",
        ),
    ),
    # Fix-7 C: the paired ``ey_regimen[never]`` row reads equivalent once lmtp's rows read the
    # Hajek standard error, so only cleverly's own calibration cell is left.
    "RM18-fixed-weights": _keys(
        "weighted-ltmle-crossfit",
        "property",
        "interval_calibration/static__correctly_specified",
    ),
    "RM18-boundary": (
        # RM18-n500 read this cell's endpoint as a boundary resolution, as it read the
        # multi-arm DR-TMLE ``n_500`` cell below.  F18 keeps the selector's interval claims.
        *_keys(
            "canonical-drtmle",
            "property",
            "double_robust_contraction/treatment_correct_n1500",
        ),
        *_keys(
            "canonical-multi-arm-drtmle",
            "property",
            "double_robust_contraction/outcome_correct_n4000",
            "interval_calibration/correctly_specified",
            "root_n_and_efficiency/n_500",
        ),
        # Fix-7 C: the two paired rows this owner held read equivalent under the Hajek
        # standard error and left it.
        *_keys(
            "weighted-ltmle-crossfit",
            "property",
            "double_robustness/static__both_wrong",
        ),
    ),
    # The standing record of ``reduced_crossfit="pooled"``, the R drtmle cvFolds construction:
    # the three cells keep their verdicts. Corrected on the default (Fix-6 D2): both paired
    # cells of ``drtmle-foldwise-n1500``, the foldwise default on the binary cells' own draws
    # at n = 1,500, pass with the record's primary rows passing, and ``drtmle-foldwise`` passes
    # on the multi-arm cell's draws at n = 2,000.
    "RM18-one-sided-bias": (
        *_keys(
            "canonical-drtmle",
            "property",
            "double_robustness/outcome_correct",
            "double_robustness/treatment_correct",
        ),
        *_keys(
            "canonical-multi-arm-drtmle",
            "property",
            "double_robustness/treatment_correct",
        ),
    ),
    # The static calibration cell, red on its 2,400 draws and contracting at n = 32,000 (OW-A).
    # The targeting family passes at R = 3,600, its size set from the control's exact-law
    # displacement (Fix-7 B).
    "RM18-ordinary-weighted": _keys(
        "weighted-ltmle", "property", "interval_calibration/static__correctly_specified"
    ),
    # The coverage cell of a misspecified arm, red on one draw set under the shipped logit
    # interval of a bounded mean, which the declared run reads.
    "learned-rule-arms-coverage-draws": _keys(
        "learned-rule-arms", "property", "conservative_coverage/missing_quadratic__declared"
    ),
    # The binary declared-pair ATE, which was red on one draw set under correlated MOVER
    # (Fix-3 PR 3). No cell is red under this owner after the X151 F1+F5 regeneration
    # (2026-12-12). The key stays, empty, because the support rows, the support dispositions
    # and the roadmap cite it; 0.2.12 re-reads that support row and then drops the key (X151
    # handoff).
    "ctmle-derivative-coverage-draws": (),
    # The in-sample band over the arm mean, which covered near 0.94 in the smallest stratum.
    # No cell is red under this owner after the X151 F1+F5 regeneration (2026-12-12). The key
    # stays, empty, because the support rows, the support dispositions and the roadmap cite it;
    # 0.2.12 re-reads that support row and then drops the key (X151 handoff).
    "strata-boundary-mean": (),
    # Committed rows under an interval the shipped default replaced, kept as the standing
    # record of the replaced interval: that arm mean under the identity normal interval, which
    # the logit interval of a bounded mean replaced, and ``small-sample-wald``'s bounded
    # difference and skewed continuous means under the normal reference and the moment-df t,
    # which correlated MOVER and the skew-widened t replaced (``asymmetric-wald``).
    "F3-normal-reference": (
        *_keys(
            "canonical-stratified-tmle",
            "truth",
            "tmle3-stratified/stratified_binary/ey[1][V=2]",
        ),
        *_keys(
            "small-sample-wald",
            "property",
            "heldout_coverage/ho_sparse_treat_ate",
            "heldout_coverage/ho_hurdle_ey1",
        ),
    ),
    # Two default bands that cover just under the band on the Mammen logit band of Wave 2, read
    # as finite-sample by ``tests/unit/test_band_shortfall_reading.py``.
    "band-finite-sample": _keys(
        "default-simultaneous-bands",
        "property",
        "simultaneous_coverage/categorical_ltmle__simultaneous_band",
        "simultaneous_coverage/cde_z0__simultaneous_band",
    ),
    # The calibration draws of the multi-arm missing-outcome DR-TMLE study.
    # ``tests/unit/test_band_shortfall_reading.py`` rebuilds the reading.
    # No cell is red under this owner after the X151 F1+F5 regeneration (2026-12-12). The key
    # stays, empty, because the support rows, the support dispositions and the band-shortfall
    # reading test cite it; 0.2.12 re-reads that support row and then drops the key (X151
    # handoff).
    "F4-calibration-draws": (),
    # The logit-MSM slope in the smallest stratum of the stratified incremental and MSM
    # study.  ``tests/unit/test_band_shortfall_reading.py`` rebuilds the reading.
    # ``small-sample-wald`` adds held-out law H3's two gated logit-MSM coefficients, read in
    # the post-run review as the same O(1/n) SE shortfall at about 300 stratum rows.
    "X8-logit-small-stratum": (
        *_keys(
            "canonical-stratified-incremental-msm",
            "property",
            "interval_calibration/logit_v2_a__correctly_specified",
        ),
        *_keys(
            "small-sample-wald",
            "property",
            "heldout_coverage/ho_logit_msm_a",
            "heldout_coverage/ho_logit_msm_w",
        ),
    ),
    # Stratum 2 of the identity-MSM study: a calibration cell and the paired W row that is
    # inconclusive on its calibration leg.  ``tests/unit/test_band_shortfall_reading.py``.
    "X8-identity-small-stratum": (
        *_keys(
            "canonical-stratified-msm-identity",
            "paired",
            "stratified_msm_identity/msm[W][V=2]",
        ),
        *_keys(
            "canonical-stratified-msm-identity",
            "property",
            "interval_calibration/identity_v2_a__correctly_specified",
        ),
    ),
    # The treatment-correct cells of the stratified DR-TMLE study, read by
    # ``tests/diagnostics/x8_drtmle_treatment_correct``: the one-sided bias of RM18 at stratum
    # size, shared by the shipped unstratified fit and by R drtmle. The standing record of
    # ``reduced_crossfit="pooled"``: the four cells keep their verdicts. A finite-sample limit
    # of the default (Fix-6 D4): in ``stratified-drtmle-foldwise`` the bias of the marginal ATE
    # and of ``v1`` contracts faster than n^-1/2, consistent with second order, the both-wrong controls fail to contract, and no
    # rung's SE-ratio row is red.
    "X8-drtmle-one-sided-bias": _keys(
        "canonical-stratified-drtmle",
        "property",
        "double_robustness/marginal_ate__treatment_correct",
        "double_robustness/v0_ate__treatment_correct",
        "double_robustness/v1_ate__treatment_correct",
        "double_robustness/v2_ate__treatment_correct",
    ),
    # The smallest stratum of the stratified DR-TMLE study, red in both implementations alike.
    "X8-drtmle-small-stratum": (
        *_keys(
            "canonical-stratified-drtmle",
            "truth",
            "drtmle-r-stratified/stratified_both_correct/ey[1][V=2]",
        ),
        *_keys(
            "canonical-stratified-drtmle",
            "property",
            "interval_calibration/v2_ate__correctly_specified",
        ),
    ),
    # The two longitudinal bootstrap kinds the X20 study measured red.  Rule 3 of the
    # study keeps each kind out of ``LICENSED_BOOTSTRAP_DESIGNS``.
    "X20-bootstrap": _keys(
        "full-refit-bootstrap-and-derived-contrasts",
        "property",
        "interval_calibration/boot_ey_crossfit__correctly_specified",
        "interval_calibration/boot_ate_crossfit__correctly_specified",
        "interval_calibration/boot_ate_clustered__correctly_specified",
    ),
    # The supplement's declared width cost (X54 part (i)): the SE-ratio leg of the always risk
    # and the contrast, declared red before the run (boundary_node_ltmle.PRIMARY_RED_READINGS).
    "X54-supplement-width": _keys(
        "boundary-node-ltmle",
        "truth",
        "cleverly/interior_n200/risk_regimen[always @ t=4]",
        "cleverly/interior_n200/ate_regimen[always vs never @ t=4]",
    ),
    # The declared negative control of ``sequential-baselines``: law ``X`` makes every
    # main-terms ``GLM`` wrong, so the calibration rule must fail.  Nothing is owed.
    # The training-floor limit of the centred fold cluster variance (X54 part (e)): the three
    # positive cells at 2 training clusters, below each configuration's floor of 4, held under
    # the declared reading ``declared_route`` returns from the committed summary
    # (few_cluster_fold_variance_properties.declared_route; the design test recomputes it).
    "X54-training-floor": _keys(
        "few-cluster-fold-variance",
        "property",
        "fold_variance_calibration/equal10__v2_j4__t_reference",
        "fold_variance_calibration/equal10__v2_j4__known_propensity",
    ),
    # The few-cluster floor studies (X54 parts (a) to (c)): every red of ``few-cluster-floor-tmle``
    # below its family's shipped floor (the over-wide IID controls at or above it are X151-F5's,
    # below), under the reading ``declared_route``, and every red part (c) row, under the reading
    # ``candidate_owners`` returns from the committed summary (``few_cluster_floor.red_owners``; the
    # design test recomputes it; its primary has no red row since the X151 regeneration,
    # ``few_cluster_floor.primary_owners``), and the one red no declared reading holds, the
    # five-covariate estimated stacked IID control at 10 clusters, under ``superseded (study
    # defect)``: few-cluster-floor-stacked re-measures the family
    # (``few_cluster_floor.SUPERSEDED_REDS``). The one red of
    # ``few-cluster-floor-cross-fitted-ltmle`` is its unequal-size t reference at 4 clusters, below
    # its floor of 5 (X151 F1 withholds the interval when fewer than 3 effective clusters remain).
    # Then the reds of ``few-cluster-floor-stacked`` (X54 part (j)), every one below the redeclared
    # stacked floor of 6, under the same readings.
    "X54-cluster-floor": _keys(
        "few-cluster-floor-tmle",
        "property",
        "few_cluster_candidate/tmle_in_sample_estimated__equal10__j10__cluster_jackknife",
        "few_cluster_candidate/tmle_in_sample_estimated__equal10__j10__reference_for_cluster_jackknife",
        "few_cluster_candidate/tmle_in_sample_estimated__equal10__j15__cluster_jackknife",
        "few_cluster_candidate/tmle_in_sample_estimated__equal10__j15__reference_for_cluster_jackknife",
        "few_cluster_candidate/tmle_in_sample_estimated__equal10__j4__cluster_jackknife",
        "few_cluster_candidate/tmle_in_sample_estimated__equal10__j4__reference_for_cluster_jackknife",
        "few_cluster_candidate/tmle_in_sample_estimated__equal10__j5__cluster_jackknife",
        "few_cluster_candidate/tmle_in_sample_estimated__equal10__j5__reference_for_cluster_jackknife",
        "few_cluster_candidate/tmle_in_sample_estimated__equal10__j6__cluster_jackknife",
        "few_cluster_candidate/tmle_in_sample_estimated__equal10__j6__reference_for_cluster_jackknife",
        "few_cluster_candidate/tmle_in_sample_estimated__equal10__j7__cluster_jackknife",
        "few_cluster_candidate/tmle_in_sample_estimated__equal10__j7__reference_for_cluster_jackknife",
        "few_cluster_candidate/tmle_in_sample_estimated__equal10__j8__cluster_jackknife",
        "few_cluster_candidate/tmle_in_sample_estimated__equal10__j8__reference_for_cluster_jackknife",
        "few_cluster_candidate/tmle_in_sample_estimated__equal10__j9__cluster_jackknife",
        "few_cluster_candidate/tmle_in_sample_estimated__equal10__j9__reference_for_cluster_jackknife",
        "few_cluster_candidate/tmle_in_sample_estimated__unequal_informative__j10__cluster_jackknife",
        "few_cluster_candidate/tmle_in_sample_estimated__unequal_informative__j10__reference_for_cluster_jackknife",
        "few_cluster_candidate/tmle_in_sample_estimated__unequal_informative__j20__cluster_jackknife",
        "few_cluster_candidate/tmle_in_sample_estimated__unequal_informative__j20__reference_for_cluster_jackknife",
        "few_cluster_candidate/tmle_in_sample_estimated__unequal_informative__j5__cluster_jackknife",
        "few_cluster_candidate/tmle_in_sample_estimated__unequal_informative__j5__reference_for_cluster_jackknife",
        "few_cluster_candidate/tmle_in_sample_estimated__unequal_informative__j6__cluster_jackknife",
        "few_cluster_candidate/tmle_in_sample_estimated__unequal_informative__j6__reference_for_cluster_jackknife",
        "few_cluster_candidate/tmle_in_sample_estimated__unequal_informative__j7__cluster_jackknife",
        "few_cluster_candidate/tmle_in_sample_estimated__unequal_informative__j7__reference_for_cluster_jackknife",
        "few_cluster_candidate/tmle_in_sample_estimated__unequal_informative__j8__cluster_jackknife",
        "few_cluster_candidate/tmle_in_sample_estimated__unequal_informative__j8__reference_for_cluster_jackknife",
        "few_cluster_candidate/tmle_in_sample_estimated__unequal_informative__j9__cluster_jackknife",
        "few_cluster_candidate/tmle_in_sample_estimated__unequal_informative__j9__reference_for_cluster_jackknife",
        "few_cluster_candidate/tmle_in_sample_known__equal10__j10__cluster_jackknife",
        "few_cluster_candidate/tmle_in_sample_known__equal10__j10__reference_for_cluster_jackknife",
        "few_cluster_candidate/tmle_in_sample_known__equal10__j4__cluster_jackknife",
        "few_cluster_candidate/tmle_in_sample_known__equal10__j4__reference_for_cluster_jackknife",
        "few_cluster_candidate/tmle_in_sample_known__equal10__j5__cluster_jackknife",
        "few_cluster_candidate/tmle_in_sample_known__equal10__j5__reference_for_cluster_jackknife",
        "few_cluster_candidate/tmle_in_sample_known__equal10__j6__cluster_jackknife",
        "few_cluster_candidate/tmle_in_sample_known__equal10__j6__reference_for_cluster_jackknife",
        "few_cluster_candidate/tmle_in_sample_known__equal10__j7__cluster_jackknife",
        "few_cluster_candidate/tmle_in_sample_known__equal10__j7__reference_for_cluster_jackknife",
        "few_cluster_candidate/tmle_in_sample_known__equal10__j8__cluster_jackknife",
        "few_cluster_candidate/tmle_in_sample_known__equal10__j8__reference_for_cluster_jackknife",
        "few_cluster_candidate/tmle_in_sample_known__equal10__j9__cluster_jackknife",
        "few_cluster_candidate/tmle_in_sample_known__equal10__j9__reference_for_cluster_jackknife",
        "few_cluster_candidate/tmle_in_sample_known__unequal_informative__j10__cluster_jackknife",
        "few_cluster_candidate/tmle_in_sample_known__unequal_informative__j10__reference_for_cluster_jackknife",
        "few_cluster_candidate/tmle_in_sample_known__unequal_informative__j5__cluster_jackknife",
        "few_cluster_candidate/tmle_in_sample_known__unequal_informative__j5__reference_for_cluster_jackknife",
        "few_cluster_candidate/tmle_in_sample_known__unequal_informative__j6__cluster_jackknife",
        "few_cluster_candidate/tmle_in_sample_known__unequal_informative__j6__reference_for_cluster_jackknife",
        "few_cluster_candidate/tmle_in_sample_known__unequal_informative__j7__cluster_jackknife",
        "few_cluster_candidate/tmle_in_sample_known__unequal_informative__j7__reference_for_cluster_jackknife",
        "few_cluster_candidate/tmle_in_sample_known__unequal_informative__j8__cluster_jackknife",
        "few_cluster_candidate/tmle_in_sample_known__unequal_informative__j8__reference_for_cluster_jackknife",
        "few_cluster_candidate/tmle_in_sample_known__unequal_informative__j9__cluster_jackknife",
        "few_cluster_candidate/tmle_in_sample_known__unequal_informative__j9__reference_for_cluster_jackknife",
        "few_cluster_candidate/tmle_stacked_d5_estimated__unequal_informative__j10__cluster_jackknife",
        "few_cluster_candidate/tmle_stacked_d5_estimated__unequal_informative__j10__reference_for_cluster_jackknife",
        "few_cluster_candidate/tmle_stacked_d5_estimated__unequal_informative__j15__cluster_jackknife",
        "few_cluster_candidate/tmle_stacked_d5_estimated__unequal_informative__j15__reference_for_cluster_jackknife",
        "few_cluster_candidate/tmle_stacked_d5_estimated__unequal_informative__j20__cluster_jackknife",
        "few_cluster_candidate/tmle_stacked_d5_estimated__unequal_informative__j20__reference_for_cluster_jackknife",
        "few_cluster_candidate/tmle_stacked_d5_estimated__unequal_informative__j30__cluster_jackknife",
        "few_cluster_candidate/tmle_stacked_d5_estimated__unequal_informative__j30__reference_for_cluster_jackknife",
        "few_cluster_candidate/tmle_stacked_d5_estimated__unequal_informative__j4__reference_for_wang_inflated",
        "few_cluster_candidate/tmle_stacked_d5_estimated__unequal_informative__j4__wang_inflated",
        "few_cluster_candidate/tmle_stacked_d5_estimated__unequal_informative__j5__reference_for_wang_inflated",
        "few_cluster_candidate/tmle_stacked_d5_estimated__unequal_informative__j5__wang_inflated",
        "few_cluster_candidate/tmle_stacked_d5_known__unequal_informative__j10__cluster_jackknife",
        "few_cluster_candidate/tmle_stacked_d5_known__unequal_informative__j10__reference_for_cluster_jackknife",
        "few_cluster_candidate/tmle_stacked_d5_known__unequal_informative__j20__cluster_jackknife",
        "few_cluster_candidate/tmle_stacked_d5_known__unequal_informative__j20__reference_for_cluster_jackknife",
        "few_cluster_candidate/tmle_stacked_d5_known__unequal_informative__j4__reference_for_wang_inflated",
        "few_cluster_candidate/tmle_stacked_d5_known__unequal_informative__j4__wang_inflated",
        "few_cluster_candidate/tmle_stacked_d5_known__unequal_informative__j5__reference_for_wang_inflated",
        "few_cluster_candidate/tmle_stacked_d5_known__unequal_informative__j5__wang_inflated",
        "few_cluster_candidate/tmle_stacked_estimated__equal10__j10__cluster_jackknife",
        "few_cluster_candidate/tmle_stacked_estimated__equal10__j10__reference_for_cluster_jackknife",
        "few_cluster_candidate/tmle_stacked_estimated__equal10__j15__cluster_jackknife",
        "few_cluster_candidate/tmle_stacked_estimated__equal10__j15__reference_for_cluster_jackknife",
        "few_cluster_candidate/tmle_stacked_estimated__unequal_informative__j10__cluster_jackknife",
        "few_cluster_candidate/tmle_stacked_estimated__unequal_informative__j10__reference_for_cluster_jackknife",
        "few_cluster_candidate/tmle_stacked_estimated__unequal_informative__j15__cluster_jackknife",
        "few_cluster_candidate/tmle_stacked_estimated__unequal_informative__j15__reference_for_cluster_jackknife",
        "few_cluster_candidate/tmle_stacked_estimated__unequal_informative__j20__cluster_jackknife",
        "few_cluster_candidate/tmle_stacked_estimated__unequal_informative__j20__reference_for_cluster_jackknife",
        "few_cluster_candidate/tmle_stacked_known__equal10__j10__cluster_jackknife",
        "few_cluster_candidate/tmle_stacked_known__equal10__j10__reference_for_cluster_jackknife",
        "few_cluster_candidate/tmle_stacked_known__unequal_informative__j10__cluster_jackknife",
        "few_cluster_candidate/tmle_stacked_known__unequal_informative__j10__reference_for_cluster_jackknife",
        "few_cluster_candidate/tmle_stacked_known__unequal_informative__j15__cluster_jackknife",
        "few_cluster_candidate/tmle_stacked_known__unequal_informative__j15__reference_for_cluster_jackknife",
        "few_cluster_candidate/tmle_stacked_known__unequal_informative__j20__cluster_jackknife",
        "few_cluster_candidate/tmle_stacked_known__unequal_informative__j20__reference_for_cluster_jackknife",
        "few_cluster_candidate_pooled/tmle_in_sample_estimated__cluster_jackknife",
        "few_cluster_candidate_pooled/tmle_in_sample_known__cluster_jackknife",
        "few_cluster_candidate_pooled/tmle_stacked_d5_estimated__cluster_jackknife",
        "few_cluster_candidate_pooled/tmle_stacked_d5_known__cluster_jackknife",
        "few_cluster_candidate_pooled/tmle_stacked_estimated__cluster_jackknife",
        "few_cluster_candidate_pooled/tmle_stacked_known__cluster_jackknife",
        "few_cluster_reference/drtmle_known__equal10__j4__iid_t_control",
        "few_cluster_reference/drtmle_known__equal10__j5__iid_t_control",
        "few_cluster_reference/drtmle_known__equal10__j6__iid_t_control",
        "few_cluster_reference/drtmle_known__equal10__j7__iid_t_control",
        "few_cluster_reference/drtmle_known__equal10__j8__iid_t_control",
        "few_cluster_reference/drtmle_known__unequal_informative__j4__iid_t_control",
        "few_cluster_reference/drtmle_known__unequal_informative__j4__t_reference",
        "few_cluster_reference/drtmle_known__unequal_informative__j5__iid_t_control",
        "few_cluster_reference/drtmle_known__unequal_informative__j6__iid_t_control",
        "few_cluster_reference/drtmle_known__unequal_informative__j7__iid_t_control",
        "few_cluster_reference/drtmle_known__unequal_informative__j8__iid_t_control",
        "few_cluster_reference/ltmle_in_sample__equal10__j4__t_reference",
        "few_cluster_reference/ltmle_in_sample__equal10__j5__t_reference",
        "few_cluster_reference/ltmle_in_sample__unequal_informative__j4__t_reference",
        "few_cluster_reference/tmle_fold_evaluated_estimated__equal10__j4__iid_t_control",
        "few_cluster_reference/tmle_fold_evaluated_estimated__equal10__j5__iid_t_control",
        "few_cluster_reference/tmle_fold_evaluated_estimated__equal10__j6__iid_t_control",
        "few_cluster_reference/tmle_fold_evaluated_estimated__equal10__j7__iid_t_control",
        "few_cluster_reference/tmle_fold_evaluated_known__equal10__j4__iid_t_control",
        "few_cluster_reference/tmle_fold_evaluated_known__equal10__j5__iid_t_control",
        "few_cluster_reference/tmle_fold_evaluated_known__equal10__j6__iid_t_control",
        "few_cluster_reference/tmle_fold_evaluated_known__equal10__j7__iid_t_control",
        "few_cluster_reference/tmle_in_sample_estimated__equal10__j4__iid_t_control",
        "few_cluster_reference/tmle_in_sample_estimated__equal10__j5__iid_t_control",
        "few_cluster_reference/tmle_in_sample_estimated__equal10__j6__iid_t_control",
        "few_cluster_reference/tmle_in_sample_estimated__equal10__j7__iid_t_control",
        "few_cluster_reference/tmle_in_sample_estimated__equal10__j8__iid_t_control",
        "few_cluster_reference/tmle_in_sample_estimated__unequal_informative__j4__iid_t_control",
        "few_cluster_reference/tmle_in_sample_estimated__unequal_informative__j4__t_reference",
        "few_cluster_reference/tmle_in_sample_estimated__unequal_informative__j5__iid_t_control",
        "few_cluster_reference/tmle_in_sample_estimated__unequal_informative__j6__iid_t_control",
        "few_cluster_reference/tmle_in_sample_estimated__unequal_informative__j7__iid_t_control",
        "few_cluster_reference/tmle_in_sample_estimated__unequal_informative__j8__iid_t_control",
        "few_cluster_reference/tmle_in_sample_known__equal10__j4__iid_t_control",
        "few_cluster_reference/tmle_in_sample_known__equal10__j5__iid_t_control",
        "few_cluster_reference/tmle_in_sample_known__equal10__j6__iid_t_control",
        "few_cluster_reference/tmle_in_sample_known__equal10__j7__iid_t_control",
        "few_cluster_reference/tmle_in_sample_known__equal10__j8__iid_t_control",
        "few_cluster_reference/tmle_in_sample_known__unequal_informative__j4__iid_t_control",
        "few_cluster_reference/tmle_in_sample_known__unequal_informative__j4__t_reference",
        "few_cluster_reference/tmle_in_sample_known__unequal_informative__j5__iid_t_control",
        "few_cluster_reference/tmle_in_sample_known__unequal_informative__j6__iid_t_control",
        "few_cluster_reference/tmle_in_sample_known__unequal_informative__j7__iid_t_control",
        "few_cluster_reference/tmle_in_sample_known__unequal_informative__j8__iid_t_control",
        "few_cluster_reference/tmle_stacked_d5_estimated__unequal_informative__j10__iid_t_control",
        "few_cluster_reference/tmle_stacked_d5_estimated__unequal_informative__j4__iid_t_control",
        "few_cluster_reference/tmle_stacked_d5_estimated__unequal_informative__j4__t_reference",
        "few_cluster_reference/tmle_stacked_d5_estimated__unequal_informative__j5__iid_t_control",
        "few_cluster_reference/tmle_stacked_d5_estimated__unequal_informative__j5__t_reference",
        "few_cluster_reference/tmle_stacked_d5_estimated__unequal_informative__j6__iid_t_control",
        "few_cluster_reference/tmle_stacked_d5_estimated__unequal_informative__j6__t_reference",
        "few_cluster_reference/tmle_stacked_d5_estimated__unequal_informative__j7__iid_t_control",
        "few_cluster_reference/tmle_stacked_d5_estimated__unequal_informative__j8__iid_t_control",
        "few_cluster_reference/tmle_stacked_d5_known__unequal_informative__j4__iid_t_control",
        "few_cluster_reference/tmle_stacked_d5_known__unequal_informative__j4__t_reference",
        "few_cluster_reference/tmle_stacked_d5_known__unequal_informative__j5__iid_t_control",
        "few_cluster_reference/tmle_stacked_d5_known__unequal_informative__j6__iid_t_control",
        "few_cluster_reference/tmle_stacked_d5_known__unequal_informative__j7__iid_t_control",
        "few_cluster_reference/tmle_stacked_d5_known__unequal_informative__j8__iid_t_control",
        "few_cluster_reference/tmle_stacked_estimated__equal10__j4__iid_t_control",
        "few_cluster_reference/tmle_stacked_estimated__equal10__j5__iid_t_control",
        "few_cluster_reference/tmle_stacked_estimated__equal10__j6__iid_t_control",
        "few_cluster_reference/tmle_stacked_estimated__equal10__j7__iid_t_control",
        "few_cluster_reference/tmle_stacked_estimated__equal10__j8__iid_t_control",
        "few_cluster_reference/tmle_stacked_estimated__unequal_informative__j4__iid_t_control",
        "few_cluster_reference/tmle_stacked_estimated__unequal_informative__j4__t_reference",
        "few_cluster_reference/tmle_stacked_estimated__unequal_informative__j5__iid_t_control",
        "few_cluster_reference/tmle_stacked_estimated__unequal_informative__j6__iid_t_control",
        "few_cluster_reference/tmle_stacked_estimated__unequal_informative__j7__iid_t_control",
        "few_cluster_reference/tmle_stacked_estimated__unequal_informative__j8__iid_t_control",
        "few_cluster_reference/tmle_stacked_known__equal10__j4__iid_t_control",
        "few_cluster_reference/tmle_stacked_known__equal10__j5__iid_t_control",
        "few_cluster_reference/tmle_stacked_known__equal10__j6__iid_t_control",
        "few_cluster_reference/tmle_stacked_known__equal10__j7__iid_t_control",
        "few_cluster_reference/tmle_stacked_known__equal10__j8__iid_t_control",
        "few_cluster_reference/tmle_stacked_known__unequal_informative__j4__iid_t_control",
        "few_cluster_reference/tmle_stacked_known__unequal_informative__j4__t_reference",
        "few_cluster_reference/tmle_stacked_known__unequal_informative__j5__iid_t_control",
        "few_cluster_reference/tmle_stacked_known__unequal_informative__j6__iid_t_control",
        "few_cluster_reference/tmle_stacked_known__unequal_informative__j7__iid_t_control",
        "few_cluster_reference/tmle_stacked_known__unequal_informative__j8__iid_t_control",
    )
    + _keys(
        "few-cluster-floor-stacked",
        "property",
        "few_cluster_reference/stacked_d5_estimated__unequal_informative__j4__iid_t_control",
        "few_cluster_reference/stacked_d5_estimated__unequal_informative__j4__t_reference",
        "few_cluster_reference/stacked_d5_estimated__unequal_informative__j5__t_reference",
        "few_cluster_reference/stacked_d5_estimated_fixed_bounds__unequal_informative__j4__t_reference",
        "few_cluster_reference/stacked_d5_estimated_fixed_bounds__unequal_informative__j5__t_reference",
        "few_cluster_reference/stacked_estimated__equal10__j4__iid_t_control",
        "few_cluster_reference/stacked_estimated__unequal_informative__j4__t_reference",
        "few_cluster_reference/stacked_estimated_fixed_bounds__unequal_informative__j4__t_reference",
        "few_cluster_reference/stacked_known__equal10__j4__iid_t_control",
    )
    + _keys(
        "few-cluster-floor-cross-fitted-ltmle",
        "property",
        "few_cluster_reference/ltmle_cross_fitted__unequal40__j4__t_reference",
    )
    + _keys(
        "few-cluster-floor-stacked",
        "property",
        "few_cluster_reference/stacked_d5_known__unequal_informative__j4__t_reference",
        "few_cluster_reference/stacked_known__unequal_informative__j4__t_reference",
    ),
    # The arm-mean floor studies (X54 part (k)): every red of ``few-cluster-arm-means`` and
    # ``few-cluster-arm-means-cross-fitted-ltmle`` below its family's arm-mean floor, every red
    # control on an ATE law whose only failing condition is clause 1 (``control unpowered by
    # law``, at any count), and every red transfer-check row of ``few-cluster-arm-means`` below
    # its family's shipped contrast floor, under the reading ``route`` and ``transfer_owners``
    # return from the committed summary with the failure accounting
    # (``few_cluster_floor.arm_mean_floor``; the design tests recompute it).
    "X54-estimand-floor": _keys(
        "few-cluster-arm-means",
        "property",
        "few_cluster_reference/drtmle_known-ey0__equal10__j10__iid_t_control",
        "few_cluster_reference/drtmle_known-ey0__equal10__j15__iid_t_control",
        "few_cluster_reference/drtmle_known-ey0__equal10__j20__iid_t_control",
        "few_cluster_reference/drtmle_known-ey0__equal10__j30__iid_t_control",
        "few_cluster_reference/drtmle_known-ey0__equal10__j39__iid_t_control",
        "few_cluster_reference/drtmle_known-ey0__equal10__j8__iid_t_control",
        "few_cluster_reference/drtmle_known-ey0__equal10__j9__iid_t_control",
        "few_cluster_reference/drtmle_known-ey0__unequal_informative__j10__iid_t_control",
        "few_cluster_reference/drtmle_known-ey0__unequal_informative__j15__iid_t_control",
        "few_cluster_reference/drtmle_known-ey0__unequal_informative__j8__iid_t_control",
        "few_cluster_reference/drtmle_known-ey0__unequal_informative__j9__iid_t_control",
        "few_cluster_reference/drtmle_known-ey1__equal10_arms__j10__iid_t_control",
        "few_cluster_reference/drtmle_known-ey1__unequal_informative__j8__iid_t_control",
        "few_cluster_reference/ltmle_in_sample-never__equal10__j10__iid_t_control",
        "few_cluster_reference/ltmle_in_sample-never__equal10__j11__iid_t_control",
        "few_cluster_reference/ltmle_in_sample-never__equal10__j12__iid_t_control",
        "few_cluster_reference/ltmle_in_sample-never__equal10__j13__iid_t_control",
        "few_cluster_reference/ltmle_in_sample-never__equal10__j14__iid_t_control",
        "few_cluster_reference/ltmle_in_sample-never__equal10__j15__iid_t_control",
        "few_cluster_reference/ltmle_in_sample-never__equal10__j16__iid_t_control",
        "few_cluster_reference/ltmle_in_sample-never__equal10__j17__iid_t_control",
        "few_cluster_reference/ltmle_in_sample-never__equal10__j18__iid_t_control",
        "few_cluster_reference/ltmle_in_sample-never__equal10__j19__iid_t_control",
        "few_cluster_reference/ltmle_in_sample-never__equal10__j20__iid_t_control",
        "few_cluster_reference/ltmle_in_sample-never__equal10__j30__iid_t_control",
        "few_cluster_reference/ltmle_in_sample-never__equal10__j39__iid_t_control",
        "few_cluster_reference/ltmle_in_sample-never__equal10__j6__iid_t_control",
        "few_cluster_reference/ltmle_in_sample-never__equal10__j7__iid_t_control",
        "few_cluster_reference/ltmle_in_sample-never__equal10__j8__iid_t_control",
        "few_cluster_reference/ltmle_in_sample-never__equal10__j9__iid_t_control",
        "few_cluster_reference/tmle_fold_evaluated_estimated-ey0__equal10__j10__iid_t_control",
        "few_cluster_reference/tmle_fold_evaluated_estimated-ey0__equal10__j15__iid_t_control",
        "few_cluster_reference/tmle_fold_evaluated_estimated-ey0__equal10__j20__iid_t_control",
        "few_cluster_reference/tmle_fold_evaluated_estimated-ey0__equal10__j30__iid_t_control",
        "few_cluster_reference/tmle_fold_evaluated_estimated-ey0__equal10__j39__iid_t_control",
        "few_cluster_reference/tmle_fold_evaluated_estimated-ey0__equal10__j8__iid_t_control",
        "few_cluster_reference/tmle_fold_evaluated_estimated-ey0__equal10__j9__iid_t_control",
        "few_cluster_reference/tmle_fold_evaluated_known-ey0__equal10__j10__iid_t_control",
        "few_cluster_reference/tmle_fold_evaluated_known-ey0__equal10__j20__iid_t_control",
        "few_cluster_reference/tmle_fold_evaluated_known-ey0__equal10__j30__iid_t_control",
        "few_cluster_reference/tmle_fold_evaluated_known-ey0__equal10__j39__iid_t_control",
        "few_cluster_reference/tmle_fold_evaluated_known-ey0__equal10__j8__iid_t_control",
        "few_cluster_reference/tmle_fold_evaluated_known-ey0__equal10__j9__iid_t_control",
        "few_cluster_reference/tmle_in_sample_estimated-ey0__equal10__j10__iid_t_control",
        "few_cluster_reference/tmle_in_sample_estimated-ey0__equal10__j30__iid_t_control",
        "few_cluster_reference/tmle_in_sample_estimated-ey0__equal10__j39__iid_t_control",
        "few_cluster_reference/tmle_in_sample_estimated-ey0__equal10__j6__iid_t_control",
        "few_cluster_reference/tmle_in_sample_estimated-ey0__equal10__j7__iid_t_control",
        "few_cluster_reference/tmle_in_sample_estimated-ey0__equal10__j8__iid_t_control",
        "few_cluster_reference/tmle_in_sample_estimated-ey0__equal10__j9__iid_t_control",
        "few_cluster_reference/tmle_in_sample_estimated-ey0__unequal_informative__j6__iid_t_control",
        "few_cluster_reference/tmle_in_sample_estimated-ey0__unequal_informative__j7__iid_t_control",
        "few_cluster_reference/tmle_in_sample_known-ey0__equal10__j10__iid_t_control",
        "few_cluster_reference/tmle_in_sample_known-ey0__equal10__j30__iid_t_control",
        "few_cluster_reference/tmle_in_sample_known-ey0__equal10__j39__iid_t_control",
        "few_cluster_reference/tmle_in_sample_known-ey0__equal10__j6__iid_t_control",
        "few_cluster_reference/tmle_in_sample_known-ey0__equal10__j7__iid_t_control",
        "few_cluster_reference/tmle_in_sample_known-ey0__equal10__j8__iid_t_control",
        "few_cluster_reference/tmle_in_sample_known-ey0__equal10__j9__iid_t_control",
        "few_cluster_reference/tmle_in_sample_known-ey0__unequal_informative__j6__iid_t_control",
        "few_cluster_reference/tmle_stacked_d5_estimated-ate__unequal_informative__j4__iid_t_control",
        "few_cluster_reference/tmle_stacked_d5_estimated-ate__unequal_informative__j4__t_reference",
        "few_cluster_reference/tmle_stacked_d5_estimated-ate__unequal_informative__j5__t_reference",
        "few_cluster_reference/tmle_stacked_d5_estimated-ey0__unequal_arms__j4__iid_t_control",
        "few_cluster_reference/tmle_stacked_d5_estimated-ey0__unequal_arms__j4__t_reference",
        "few_cluster_reference/tmle_stacked_d5_estimated-ey0__unequal_informative__j10__iid_t_control",
        "few_cluster_reference/tmle_stacked_d5_estimated-ey0__unequal_informative__j4__iid_t_control",
        "few_cluster_reference/tmle_stacked_d5_estimated-ey0__unequal_informative__j4__t_reference",
        "few_cluster_reference/tmle_stacked_d5_estimated-ey0__unequal_informative__j5__iid_t_control",
        "few_cluster_reference/tmle_stacked_d5_estimated-ey0__unequal_informative__j6__iid_t_control",
        "few_cluster_reference/tmle_stacked_d5_estimated-ey0__unequal_informative__j7__iid_t_control",
        "few_cluster_reference/tmle_stacked_d5_estimated-ey0__unequal_informative__j8__iid_t_control",
        "few_cluster_reference/tmle_stacked_d5_estimated-ey0__unequal_informative__j9__iid_t_control",
        "few_cluster_reference/tmle_stacked_d5_estimated-ey1__unequal_arms__j4__iid_t_control",
        "few_cluster_reference/tmle_stacked_d5_estimated-ey1__unequal_arms__j4__t_reference",
        "few_cluster_reference/tmle_stacked_d5_estimated-ey1__unequal_informative__j4__iid_t_control",
        "few_cluster_reference/tmle_stacked_d5_estimated-ey1__unequal_informative__j4__t_reference",
        "few_cluster_reference/tmle_stacked_d5_estimated-ey1__unequal_informative__j5__t_reference",
        "few_cluster_reference/tmle_stacked_d5_known-ey0__unequal_arms__j4__t_reference",
        "few_cluster_reference/tmle_stacked_d5_known-ey0__unequal_informative__j4__iid_t_control",
        "few_cluster_reference/tmle_stacked_d5_known-ey0__unequal_informative__j5__iid_t_control",
        "few_cluster_reference/tmle_stacked_d5_known-ey0__unequal_informative__j6__iid_t_control",
        "few_cluster_reference/tmle_stacked_d5_known-ey0__unequal_informative__j7__iid_t_control",
        "few_cluster_reference/tmle_stacked_d5_known-ey0__unequal_informative__j8__iid_t_control",
        "few_cluster_reference/tmle_stacked_d5_known-ey1__unequal_arms__j4__t_reference",
        "few_cluster_reference/tmle_stacked_estimated-ate__equal10__j4__iid_t_control",
        "few_cluster_reference/tmle_stacked_estimated-ate__unequal_informative__j4__t_reference",
        "few_cluster_reference/tmle_stacked_estimated-ey0__equal10__j10__iid_t_control",
        "few_cluster_reference/tmle_stacked_estimated-ey0__equal10__j15__iid_t_control",
        "few_cluster_reference/tmle_stacked_estimated-ey0__equal10__j20__iid_t_control",
        "few_cluster_reference/tmle_stacked_estimated-ey0__equal10__j30__iid_t_control",
        "few_cluster_reference/tmle_stacked_estimated-ey0__equal10__j39__iid_t_control",
        "few_cluster_reference/tmle_stacked_estimated-ey0__equal10__j4__iid_t_control",
        "few_cluster_reference/tmle_stacked_estimated-ey0__equal10__j5__iid_t_control",
        "few_cluster_reference/tmle_stacked_estimated-ey0__equal10__j6__iid_t_control",
        "few_cluster_reference/tmle_stacked_estimated-ey0__equal10__j7__iid_t_control",
        "few_cluster_reference/tmle_stacked_estimated-ey0__equal10__j8__iid_t_control",
        "few_cluster_reference/tmle_stacked_estimated-ey0__equal10__j9__iid_t_control",
        "few_cluster_reference/tmle_stacked_estimated-ey0__unequal_arms__j4__t_reference",
        "few_cluster_reference/tmle_stacked_estimated-ey0__unequal_informative__j10__iid_t_control",
        "few_cluster_reference/tmle_stacked_estimated-ey0__unequal_informative__j4__iid_t_control",
        "few_cluster_reference/tmle_stacked_estimated-ey0__unequal_informative__j5__iid_t_control",
        "few_cluster_reference/tmle_stacked_estimated-ey0__unequal_informative__j6__iid_t_control",
        "few_cluster_reference/tmle_stacked_estimated-ey0__unequal_informative__j7__iid_t_control",
        "few_cluster_reference/tmle_stacked_estimated-ey0__unequal_informative__j8__iid_t_control",
        "few_cluster_reference/tmle_stacked_estimated-ey0__unequal_informative__j9__iid_t_control",
        "few_cluster_reference/tmle_stacked_estimated-ey1__unequal_arms__j4__t_reference",
        "few_cluster_reference/tmle_stacked_known-ey0__equal10__j10__iid_t_control",
        "few_cluster_reference/tmle_stacked_known-ey0__equal10__j30__iid_t_control",
        "few_cluster_reference/tmle_stacked_known-ey0__equal10__j39__iid_t_control",
        "few_cluster_reference/tmle_stacked_known-ey0__equal10__j4__iid_t_control",
        "few_cluster_reference/tmle_stacked_known-ey0__equal10__j5__iid_t_control",
        "few_cluster_reference/tmle_stacked_known-ey0__equal10__j6__iid_t_control",
        "few_cluster_reference/tmle_stacked_known-ey0__equal10__j7__iid_t_control",
        "few_cluster_reference/tmle_stacked_known-ey0__equal10__j8__iid_t_control",
        "few_cluster_reference/tmle_stacked_known-ey0__equal10__j9__iid_t_control",
        "few_cluster_reference/tmle_stacked_known-ey0__unequal_arms__j4__t_reference",
        "few_cluster_reference/tmle_stacked_known-ey0__unequal_informative__j4__iid_t_control",
        "few_cluster_reference/tmle_stacked_known-ey0__unequal_informative__j5__iid_t_control",
        "few_cluster_reference/tmle_stacked_known-ey0__unequal_informative__j6__iid_t_control",
        "few_cluster_reference/tmle_stacked_known-ey0__unequal_informative__j7__iid_t_control",
        "few_cluster_reference/tmle_stacked_known-ey0__unequal_informative__j8__iid_t_control",
        "few_cluster_reference/tmle_stacked_known-ey1__equal10__j4__t_reference",
        "few_cluster_reference/tmle_stacked_known-ey1__unequal_arms__j4__t_reference",
    )
    + _keys(
        "few-cluster-arm-means-cross-fitted-ltmle",
        "property",
        "few_cluster_reference/ltmle_cross_fitted-always__unequal40__j4__t_reference",
        "few_cluster_reference/ltmle_cross_fitted-never__unequal40__j4__t_reference",
    )
    # The other point estimates' floor study (X54 (l) S-l1), a moments record: one ledger row
    # per floor key that holds a red cell, owned by its route (``moment_key_rows``;
    # ``test_few_cluster_point_estimands_record`` recomputes the routes). The keys whose
    # recorded floor exceeds the package's entry are X151-F5's (over-width, below).
    + _keys(
        "few-cluster-point-estimands",
        "property",
        *moment_floor_keys(
            ROOT / "tests" / "canonical" / "few_cluster_point_estimands" / MOMENT_FLOOR_TABLE,
            raised=False,
        ),
    )
    + _keys(
        "few-cluster-arm-means",
        "property",
        "few_cluster_reference/tmle_stacked_d5_known-ey0__unequal_informative__j4__t_reference",
        "few_cluster_reference/tmle_stacked_d5_known-ey1__unequal_informative__j4__t_reference",
        "few_cluster_reference/tmle_stacked_estimated-ey0__unequal_informative__j4__t_reference",
        "few_cluster_reference/tmle_stacked_estimated-ey1__unequal_informative__j4__t_reference",
        "few_cluster_reference/tmle_stacked_known-ey0__unequal_informative__j4__t_reference",
        "few_cluster_reference/tmle_stacked_known-ey1__unequal_informative__j4__t_reference",
    ),
    "X41-negative-control": _keys(
        "sequential-baselines",
        "property",
        "misspecification_control/hajek_x_contrast__main_terms",
        "misspecification_control/ht_x_contrast__main_terms",
        "misspecification_control/ice_x_contrast__main_terms",
    ),
    # The sanity phase of the continuous-time survival refutation study (X101): 200
    # replications of the default fit on the size law. Three rows cannot resolve the coverage
    # floor or the SE-ratio screen at that size; the cause-2 rows read a small bias.
    "X101-short-study-sanity": _keys(
        "refuter-calibration-continuous-survival",
        "truth",
        "cleverly-refute-continuous-survival/size/ate_regimen[treated vs control, cause1 @ t=1.12]",
        "cleverly-refute-continuous-survival/size/ate_regimen[treated vs control, cause1 @ t=2.32]",
        "cleverly-refute-continuous-survival/size/ate_regimen[treated vs control, cause2 @ t=1.12]",
        "cleverly-refute-continuous-survival/size/ate_regimen[treated vs control, cause2 @ t=2.32]",
    ),
    # X92 part 5. The paired TOC(0.1) difference of two correlated scores, the one declared
    # reporting row of ``targeting-curves``: the oracle computation read its bootstrap SE ratio
    # at 1.063 before the run, so it is conservative and keeps a one-sided gate
    # (``REPORTING_GATE`` in ``tests/studies/targeting_curves.py``).
    "X92-paired-conservative": _keys(
        "targeting-curves",
        "property",
        "interval_calibration/H_S_minus_S_B_toc_0.1__correctly_specified",
    ),
    # The smallest-composite arm of the composite study, red in both implementations alike.
    "composite-high-arm": _keys(
        "composite-missing-drtmle",
        "truth",
        "cleverly-composite-drtmle/three_arm_mar_outcome_and_treatment/ey[high]",
        "drtmle-r-composite/three_arm_mar_outcome_and_treatment/ey[high]",
    ),
    # X121 (b2).  The in-sample learned-density arm of the point-shift study, declared
    # ``reporting`` with this owner before the run: its +1.0 contrast covers 0.8967 with an SE
    # ratio of 0.80, a finite-sample limit of the in-sample learned density (the oracle arm on
    # the same draws covers 0.9442 with an SE ratio of 0.957).  The arm adds no support row.
    "X121-learned-density-finite-sample": _keys(
        "point-shift-learned-density",
        "truth",
        "cleverly-point-shift-learned-density/shift_law/"
        "in_sample_learned: ate_policy[+1.0 uncapped vs current practice]",
    ),
    # The two laws of the RM30 reporting study.  F27 states, row by row, that the
    # ``exceptional`` cell has no published result and that the ``weak_blip`` cell has one.
    "F27": _keys(
        "learned-rule-cvtmle-boundary",
        "truth",
        "cleverly-learned-rule-cvtmle/exceptional/ey_learned_rule[learned rule]",
        "cleverly-learned-rule-cvtmle/weak_blip/ey_learned_rule[learned rule]",
    ),
    "mtp-longitudinal-limits": (
        *_keys(
            "longitudinal-mtp",
            "property",
            "interval_calibration/categorical_mtp__correctly_specified",
        ),
    ),
    "mtp-point-calibration": (
        *_keys("policy-point-mtp", "property", "interval_calibration/halve__correctly_specified"),
    ),
    # The one calibration cell of ``parametric-gformula`` whose SE ratio interval leaves the
    # band, read as finite-sample under the study's declared reading.
    "X45-finite-sample": _keys(
        "parametric-gformula",
        "property",
        "interval_calibration/nice_g1_treat_all__correctly_specified",
    ),
    "X19-competing-calibration": (
        *_keys(
            "longitudinal-incremental-dropout",
            "property",
            "interval_calibration/competing_contrast_x2_h3__correctly_specified",
        ),
    ),
    "X13-finite-sample": (
        *_keys(
            "point-treatment-survival",
            "property",
            "interval_calibration/weighted_t5__correctly_specified",
        ),
        *_keys(
            "point-treatment-survival-crossfit",
            "property",
            "interval_calibration/three_arm_t3__correctly_specified",
        ),
    ),
    # A Wald row or cell whose n is below the exact-law tail size of its quantity, so its Wald
    # reading reports: the long-horizon row no gated list holds (``tests/long_horizon_design.py``)
    # and the SDR cell in ``BELOW_TAIL_SIZE`` of ``tests/studies/longitudinal_sdr_properties.py``,
    # whose reading ``tests/unit/test_sdr_below_tail_size_reading.py`` rebuilds.
    "X39-below-tail-size": (
        *_keys(
            "long-horizon-sdr",
            "truth",
            "cleverly-long-horizon-sdr/sdr_categorical_k5_switch/ey_regimen[switch]",
        ),
        *_keys(
            "longitudinal-sdr",
            "property",
            "sequential_double_robustness/both_correct__n_2000",
        ),
    ),
    "X16-plugin-variance": (
        *_keys(
            "canonical-ctmle-sequences",
            "truth",
            "cleverly-ctmle-sequences/binary_lasso/ate",
        ),
    ),
    # X40. The five-node ``price_down`` truth rows of the price study, on the exact ratio.  The
    # ``lmtp`` twins fit the same samples and pass the exactness gate, so they read the same
    # shortfall and share the owner.  The heavy-weight fix closed the owner with ``variance="policy_weighted"``
    # (``mtp-policy-variance``); the rows stay red as standing records of the default interval.
    # The regeneration under the shipped intervals (Fix-9) kept the ``cleverly`` estimates and
    # standard errors, and the logit interval of the two ``cleverly`` level rows passes their
    # floor, so those two left the owner; ``lmtp`` reports the identity interval.
    "mtp-pricing-calibration": (
        *_keys(
            "mtp-pricing",
            "truth",
            *(
                f"cleverly-mtp-pricing/pricing_{engine}_tau5/"
                "ate_regimen[price_down vs natural_prices]"
                for engine in ("ltmle", "sdr")
            ),
            *(
                f"lmtp/pricing_{engine}_tau5/{estimand}"
                for engine in ("ltmle", "sdr")
                for estimand in (
                    "ey_regimen[price_down]",
                    "ate_regimen[price_down vs natural_prices]",
                )
            ),
        ),
    ),
    # The learned-density arms of the price study, declared ``reporting`` before the run.  On the
    # Fix-9 regeneration the five-node arm passes and left the owner.
    "mtp-pricing-learned-density": (
        *_keys(
            "mtp-pricing",
            "property",
            *(
                f"interval_calibration/up_learned_density_tau{tau}__correctly_specified"
                for tau in (2, 3)
            ),
        ),
    ),
    # The ``reporting`` SDR arm of plan p4.  The heavy-weight fix closed the owner with
    # ``variance="policy_weighted"`` (``mtp-policy-variance``); the cell stays as a standing record.
    "X40-sdr-heavy-ratios": (
        *_keys("mtp-boundaries", "property", "interval_calibration/p4_sdr__correctly_specified"),
    ),
    # The lower bounds of the ATE and the ATT of arm 2 against arm 0 on the cross-fitted three-arm
    # fit.  Their complete cases are in band, and only the worst-case clause of the failure
    # accounting turns them red, so rule 7 of the study's red-cell policy reads them as
    # refusal-limited.  The rerun at n = 4000 lost no replicate and reads SE ratios of 0.999 and
    # 1.005, with 99% intervals that contain 1.
    "X26-refusal-limited": (
        *_keys(
            "omitted-variable-bound-plugin-se",
            "property",
            "interval_calibration/multinomial_logistic_crossfit_ate_2v0_lower__correctly_specified",
            "interval_calibration/multinomial_logistic_crossfit_att_2v0_lower__correctly_specified",
        ),
    ),
    # Fix-9's regeneration of the stratified incremental and MSM study: property replicate 398
    # holds a constant treated arm in stratum V = 2, Fix-3's constant_arm_cell_plugin status
    # withholds those estimates' intervals, and the row check drops the whole fit group.  The
    # stratum-0 cell is green on its complete case and red only by the worst-case clause, the
    # refusal-limited reading of X26.
    "F3-constant-arm-replicate": _keys(
        "canonical-stratified-incremental-msm",
        "property",
        "interval_calibration/v0_ate_x2__correctly_specified",
    ),
    # X21. The gradient-boosting mechanism of law P, declared ``reporting`` before the run
    # (``PRE_ROUTED_GROUPS`` of the study).
    "adaptive-iptw-flexible-learner": (
        *_keys(
            "adaptive-iptw",
            "property",
            "bias/ate__flexible",
            "bias/ey0__flexible",
            "bias/ey1__flexible",
        ),
    ),
    # X94 part D. The stacked Deep LTMLE initial, declared ``reporting`` before the run with
    # each red row's reading (``calibration_reading`` and ``bias_readings`` of
    # ``tests/studies/deep_ltmle_stack_properties.py``).
    "X94-stack-conservative-se": _keys(
        "deep-ltmle-stack",
        "property",
        "interval_calibration/risk_always_t3__stacked_initial",
        "interval_calibration/risk_always_t5__stacked_initial",
    ),
    "X94-stack-learner-remainder": (
        *_keys("deep-ltmle-stack", "property", "standardized_bias/ate_t5__stacked_initial"),
        *_keys(
            "deep-ltmle-stack",
            "truth",
            "cleverly-deep-ltmle-stack/deep_ltmle_stack_survival/ate_regimen[always vs never @ t=3]",
            "cleverly-deep-ltmle-stack/deep_ltmle_stack_survival/ate_regimen[always vs never @ t=5]",
            "cleverly-deep-ltmle-stack/deep_ltmle_stack_survival/risk_regimen[always @ t=5]",
        ),
    ),
    # The consolidated X151 re-run at 4940e26b.  The calibrated propensity adds about 2% to the
    # standard errors of the first study and about 1% to the two cells of the second, and moves no
    # estimate; refits with the calibration off return the earlier standard errors.  Every reading
    # is over-wide, never short.
    "X315-calibrated-variance": (
        *_keys(
            "canonical-multi-arm-tmle",
            "truth",
            "cleverly-multi-arm-tmle/multi_arm_binary/ate[medium vs high]",
            "cleverly-multi-arm-tmle/multi_arm_binary/or[medium vs high]",
            "cleverly-multi-arm-tmle/multi_arm_binary/rr[low vs high]",
            "cleverly-multi-arm-tmle/multi_arm_binary/rr[medium vs high]",
        ),
        *_keys(
            "omitted-variable-bound-plugin-se",
            "property",
            "interval_calibration/binary_unbalanced_atc_lower__correctly_specified",
            "interval_calibration/binary_unbalanced_atc_upper__correctly_specified",
        ),
    ),
    # The same re-run.  C-TMLE does not calibrate; the fits that widen this cell sit at the
    # leverage factor held at 3 and carry the sparse-arm label.
    "X313-held-factor": _keys(
        "ctmle-oat-per-arm-parametric",
        "property",
        "interval_calibration/kappa_cubic__ey0__corrected",
    ),
    # Eric 2026-12-13: ship 0.2.11 with the F5 sparse-arm leverage widening as it is; these
    # rows read over-wide intervals (SE ratio above 1, coverage at or above nominal) or
    # controls the widened reference no longer separates.  0.2.12 replaces the multiplier.
    "X151-F5": (
        *_keys(
            "adaptive-iptw-pairing",
            "accounting",
            "hook/agreement (paired replicates)",
        ),
        *_keys(
            "canonical-stratified-drtmle",
            "paired",
            "stratified_both_correct/ate[V=2]",
        ),
        *_keys(
            "case-control-known-prevalence",
            "property",
            "interval_calibration/case_control_design_ii_j2_ate__gated",
            "interval_calibration/case_control_design_ii_j2_ey1__gated",
            "interval_calibration/case_control_design_ii_j2_rr__gated",
        ),
        *_keys(
            "case-control-known-prevalence-small",
            "truth",
            "cleverly-case-control/design_ii_j2/case_control: rr",
        ),
        *_keys(
            "clustered-unequal-cvtmle",
            "property",
            "clustered_inference/cluster_robust_fold_evaluated_cluster_covariate",
            "clustered_inference/iid_control_fold_evaluated_cluster_covariate",
        ),
        *_keys(
            "few-cluster-arm-means",
            "property",
            "few_cluster_reference/drtmle_known-ey0__equal10_arms__j10__iid_t_control",
            "few_cluster_reference/drtmle_known-ey0__equal10_arms__j8__iid_t_control",
            "few_cluster_reference/drtmle_known-ey0__equal10_arms__j9__iid_t_control",
            "few_cluster_reference/drtmle_known-ey0__unequal_arms__j10__iid_t_control",
            "few_cluster_reference/drtmle_known-ey0__unequal_arms__j15__iid_t_control",
            "few_cluster_reference/drtmle_known-ey0__unequal_arms__j8__iid_t_control",
            "few_cluster_reference/drtmle_known-ey0__unequal_arms__j9__iid_t_control",
            "few_cluster_reference/drtmle_known-ey1__equal10__j10__iid_t_control",
            "few_cluster_reference/drtmle_known-ey1__equal10__j15__iid_t_control",
            "few_cluster_reference/drtmle_known-ey1__equal10__j8__iid_t_control",
            "few_cluster_reference/drtmle_known-ey1__equal10__j9__iid_t_control",
            "few_cluster_reference/drtmle_known-ey1__equal10_arms__j15__iid_t_control",
            "few_cluster_reference/drtmle_known-ey1__equal10_arms__j8__iid_t_control",
            "few_cluster_reference/drtmle_known-ey1__equal10_arms__j9__iid_t_control",
            "few_cluster_reference/drtmle_known-ey1__unequal_arms__j10__iid_t_control",
            "few_cluster_reference/drtmle_known-ey1__unequal_arms__j15__iid_t_control",
            "few_cluster_reference/drtmle_known-ey1__unequal_arms__j8__iid_t_control",
            "few_cluster_reference/drtmle_known-ey1__unequal_arms__j9__iid_t_control",
            "few_cluster_reference/drtmle_known-ey1__unequal_informative__j10__iid_t_control",
            "few_cluster_reference/drtmle_known-ey1__unequal_informative__j15__iid_t_control",
            "few_cluster_reference/drtmle_known-ey1__unequal_informative__j9__iid_t_control",
            "few_cluster_reference/tmle_fold_evaluated_estimated-ate__equal10__j10__iid_t_control",
            "few_cluster_reference/tmle_fold_evaluated_estimated-ate__equal10__j15__iid_t_control",
            "few_cluster_reference/tmle_fold_evaluated_estimated-ate__equal10__j20__iid_t_control",
            "few_cluster_reference/tmle_fold_evaluated_estimated-ate__equal10__j8__iid_t_control",
            "few_cluster_reference/tmle_fold_evaluated_estimated-ate__equal10__j9__iid_t_control",
            "few_cluster_reference/tmle_fold_evaluated_estimated-ey0__equal10_arms__j10__iid_t_control",
            "few_cluster_reference/tmle_fold_evaluated_estimated-ey0__equal10_arms__j15__iid_t_control",
            "few_cluster_reference/tmle_fold_evaluated_estimated-ey0__equal10_arms__j20__iid_t_control",
            "few_cluster_reference/tmle_fold_evaluated_estimated-ey0__equal10_arms__j8__iid_t_control",
            "few_cluster_reference/tmle_fold_evaluated_estimated-ey0__equal10_arms__j9__iid_t_control",
            "few_cluster_reference/tmle_fold_evaluated_estimated-ey1__equal10__j10__iid_t_control",
            "few_cluster_reference/tmle_fold_evaluated_estimated-ey1__equal10__j15__iid_t_control",
            "few_cluster_reference/tmle_fold_evaluated_estimated-ey1__equal10__j8__iid_t_control",
            "few_cluster_reference/tmle_fold_evaluated_estimated-ey1__equal10__j9__iid_t_control",
            "few_cluster_reference/tmle_fold_evaluated_estimated-ey1__equal10_arms__j10__iid_t_control",
            "few_cluster_reference/tmle_fold_evaluated_estimated-ey1__equal10_arms__j15__iid_t_control",
            "few_cluster_reference/tmle_fold_evaluated_estimated-ey1__equal10_arms__j20__iid_t_control",
            "few_cluster_reference/tmle_fold_evaluated_estimated-ey1__equal10_arms__j8__iid_t_control",
            "few_cluster_reference/tmle_fold_evaluated_estimated-ey1__equal10_arms__j9__iid_t_control",
            "few_cluster_reference/tmle_fold_evaluated_known-ey0__equal10_arms__j10__iid_t_control",
            "few_cluster_reference/tmle_fold_evaluated_known-ey0__equal10_arms__j8__iid_t_control",
            "few_cluster_reference/tmle_fold_evaluated_known-ey0__equal10_arms__j9__iid_t_control",
            "few_cluster_reference/tmle_fold_evaluated_known-ey1__equal10__j10__iid_t_control",
            "few_cluster_reference/tmle_fold_evaluated_known-ey1__equal10__j8__iid_t_control",
            "few_cluster_reference/tmle_fold_evaluated_known-ey1__equal10__j9__iid_t_control",
            "few_cluster_reference/tmle_fold_evaluated_known-ey1__equal10_arms__j10__iid_t_control",
            "few_cluster_reference/tmle_fold_evaluated_known-ey1__equal10_arms__j8__iid_t_control",
            "few_cluster_reference/tmle_fold_evaluated_known-ey1__equal10_arms__j9__iid_t_control",
            "few_cluster_reference/tmle_in_sample_estimated-ate__equal10__j10__iid_t_control",
            "few_cluster_reference/tmle_in_sample_estimated-ate__equal10__j6__iid_t_control",
            "few_cluster_reference/tmle_in_sample_estimated-ate__equal10__j7__iid_t_control",
            "few_cluster_reference/tmle_in_sample_estimated-ate__equal10__j8__iid_t_control",
            "few_cluster_reference/tmle_in_sample_estimated-ate__equal10__j9__iid_t_control",
            "few_cluster_reference/tmle_in_sample_estimated-ate__unequal_informative__j10__iid_t_control",
            "few_cluster_reference/tmle_in_sample_estimated-ate__unequal_informative__j15__iid_t_control",
            "few_cluster_reference/tmle_in_sample_estimated-ate__unequal_informative__j6__iid_t_control",
            "few_cluster_reference/tmle_in_sample_estimated-ate__unequal_informative__j7__iid_t_control",
            "few_cluster_reference/tmle_in_sample_estimated-ate__unequal_informative__j8__iid_t_control",
            "few_cluster_reference/tmle_in_sample_estimated-ate__unequal_informative__j9__iid_t_control",
            "few_cluster_reference/tmle_in_sample_estimated-ey0__equal10_arms__j10__iid_t_control",
            "few_cluster_reference/tmle_in_sample_estimated-ey0__equal10_arms__j6__iid_t_control",
            "few_cluster_reference/tmle_in_sample_estimated-ey0__equal10_arms__j7__iid_t_control",
            "few_cluster_reference/tmle_in_sample_estimated-ey0__equal10_arms__j8__iid_t_control",
            "few_cluster_reference/tmle_in_sample_estimated-ey0__equal10_arms__j9__iid_t_control",
            "few_cluster_reference/tmle_in_sample_estimated-ey0__unequal_arms__j10__iid_t_control",
            "few_cluster_reference/tmle_in_sample_estimated-ey0__unequal_arms__j15__iid_t_control",
            "few_cluster_reference/tmle_in_sample_estimated-ey0__unequal_arms__j6__iid_t_control",
            "few_cluster_reference/tmle_in_sample_estimated-ey0__unequal_arms__j7__iid_t_control",
            "few_cluster_reference/tmle_in_sample_estimated-ey0__unequal_arms__j8__iid_t_control",
            "few_cluster_reference/tmle_in_sample_estimated-ey0__unequal_arms__j9__iid_t_control",
            "few_cluster_reference/tmle_in_sample_estimated-ey0__unequal_informative__j10__iid_t_control",
            "few_cluster_reference/tmle_in_sample_estimated-ey0__unequal_informative__j8__iid_t_control",
            "few_cluster_reference/tmle_in_sample_estimated-ey0__unequal_informative__j9__iid_t_control",
            "few_cluster_reference/tmle_in_sample_estimated-ey1__equal10__j10__iid_t_control",
            "few_cluster_reference/tmle_in_sample_estimated-ey1__equal10__j6__iid_t_control",
            "few_cluster_reference/tmle_in_sample_estimated-ey1__equal10__j7__iid_t_control",
            "few_cluster_reference/tmle_in_sample_estimated-ey1__equal10__j8__iid_t_control",
            "few_cluster_reference/tmle_in_sample_estimated-ey1__equal10__j9__iid_t_control",
            "few_cluster_reference/tmle_in_sample_estimated-ey1__equal10_arms__j10__iid_t_control",
            "few_cluster_reference/tmle_in_sample_estimated-ey1__equal10_arms__j6__iid_t_control",
            "few_cluster_reference/tmle_in_sample_estimated-ey1__equal10_arms__j7__iid_t_control",
            "few_cluster_reference/tmle_in_sample_estimated-ey1__equal10_arms__j8__iid_t_control",
            "few_cluster_reference/tmle_in_sample_estimated-ey1__equal10_arms__j9__iid_t_control",
            "few_cluster_reference/tmle_in_sample_estimated-ey1__unequal_arms__j10__iid_t_control",
            "few_cluster_reference/tmle_in_sample_estimated-ey1__unequal_arms__j15__iid_t_control",
            "few_cluster_reference/tmle_in_sample_estimated-ey1__unequal_arms__j6__iid_t_control",
            "few_cluster_reference/tmle_in_sample_estimated-ey1__unequal_arms__j7__iid_t_control",
            "few_cluster_reference/tmle_in_sample_estimated-ey1__unequal_arms__j8__iid_t_control",
            "few_cluster_reference/tmle_in_sample_estimated-ey1__unequal_arms__j9__iid_t_control",
            "few_cluster_reference/tmle_in_sample_estimated-ey1__unequal_informative__j10__iid_t_control",
            "few_cluster_reference/tmle_in_sample_estimated-ey1__unequal_informative__j15__iid_t_control",
            "few_cluster_reference/tmle_in_sample_estimated-ey1__unequal_informative__j6__iid_t_control",
            "few_cluster_reference/tmle_in_sample_estimated-ey1__unequal_informative__j7__iid_t_control",
            "few_cluster_reference/tmle_in_sample_estimated-ey1__unequal_informative__j8__iid_t_control",
            "few_cluster_reference/tmle_in_sample_estimated-ey1__unequal_informative__j9__iid_t_control",
            "few_cluster_reference/tmle_in_sample_known-ey0__equal10_arms__j6__iid_t_control",
            "few_cluster_reference/tmle_in_sample_known-ey0__equal10_arms__j7__iid_t_control",
            "few_cluster_reference/tmle_in_sample_known-ey0__equal10_arms__j8__iid_t_control",
            "few_cluster_reference/tmle_in_sample_known-ey0__equal10_arms__j9__iid_t_control",
            "few_cluster_reference/tmle_in_sample_known-ey0__unequal_arms__j10__iid_t_control",
            "few_cluster_reference/tmle_in_sample_known-ey0__unequal_arms__j15__iid_t_control",
            "few_cluster_reference/tmle_in_sample_known-ey0__unequal_arms__j6__iid_t_control",
            "few_cluster_reference/tmle_in_sample_known-ey0__unequal_arms__j7__iid_t_control",
            "few_cluster_reference/tmle_in_sample_known-ey0__unequal_arms__j8__iid_t_control",
            "few_cluster_reference/tmle_in_sample_known-ey0__unequal_arms__j9__iid_t_control",
            "few_cluster_reference/tmle_in_sample_known-ey0__unequal_informative__j10__iid_t_control",
            "few_cluster_reference/tmle_in_sample_known-ey0__unequal_informative__j7__iid_t_control",
            "few_cluster_reference/tmle_in_sample_known-ey0__unequal_informative__j8__iid_t_control",
            "few_cluster_reference/tmle_in_sample_known-ey0__unequal_informative__j9__iid_t_control",
            "few_cluster_reference/tmle_in_sample_known-ey1__equal10__j10__iid_t_control",
            "few_cluster_reference/tmle_in_sample_known-ey1__equal10__j6__iid_t_control",
            "few_cluster_reference/tmle_in_sample_known-ey1__equal10__j7__iid_t_control",
            "few_cluster_reference/tmle_in_sample_known-ey1__equal10__j8__iid_t_control",
            "few_cluster_reference/tmle_in_sample_known-ey1__equal10__j9__iid_t_control",
            "few_cluster_reference/tmle_in_sample_known-ey1__equal10_arms__j10__iid_t_control",
            "few_cluster_reference/tmle_in_sample_known-ey1__equal10_arms__j6__iid_t_control",
            "few_cluster_reference/tmle_in_sample_known-ey1__equal10_arms__j7__iid_t_control",
            "few_cluster_reference/tmle_in_sample_known-ey1__equal10_arms__j8__iid_t_control",
            "few_cluster_reference/tmle_in_sample_known-ey1__equal10_arms__j9__iid_t_control",
            "few_cluster_reference/tmle_in_sample_known-ey1__unequal_arms__j10__iid_t_control",
            "few_cluster_reference/tmle_in_sample_known-ey1__unequal_arms__j15__iid_t_control",
            "few_cluster_reference/tmle_in_sample_known-ey1__unequal_arms__j6__iid_t_control",
            "few_cluster_reference/tmle_in_sample_known-ey1__unequal_arms__j7__iid_t_control",
            "few_cluster_reference/tmle_in_sample_known-ey1__unequal_arms__j8__iid_t_control",
            "few_cluster_reference/tmle_in_sample_known-ey1__unequal_arms__j9__iid_t_control",
            "few_cluster_reference/tmle_in_sample_known-ey1__unequal_informative__j10__iid_t_control",
            "few_cluster_reference/tmle_in_sample_known-ey1__unequal_informative__j15__iid_t_control",
            "few_cluster_reference/tmle_in_sample_known-ey1__unequal_informative__j6__iid_t_control",
            "few_cluster_reference/tmle_in_sample_known-ey1__unequal_informative__j7__iid_t_control",
            "few_cluster_reference/tmle_in_sample_known-ey1__unequal_informative__j8__iid_t_control",
            "few_cluster_reference/tmle_in_sample_known-ey1__unequal_informative__j9__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_estimated-ate__unequal_informative__j10__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_estimated-ate__unequal_informative__j15__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_estimated-ate__unequal_informative__j20__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_estimated-ate__unequal_informative__j30__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_estimated-ate__unequal_informative__j5__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_estimated-ate__unequal_informative__j6__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_estimated-ate__unequal_informative__j7__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_estimated-ate__unequal_informative__j8__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_estimated-ate__unequal_informative__j9__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_estimated-ey0__unequal_arms__j10__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_estimated-ey0__unequal_arms__j15__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_estimated-ey0__unequal_arms__j20__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_estimated-ey0__unequal_arms__j5__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_estimated-ey0__unequal_arms__j6__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_estimated-ey0__unequal_arms__j7__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_estimated-ey0__unequal_arms__j8__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_estimated-ey0__unequal_arms__j9__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_estimated-ey0__unequal_informative__j15__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_estimated-ey0__unequal_informative__j20__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_estimated-ey1__unequal_arms__j10__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_estimated-ey1__unequal_arms__j15__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_estimated-ey1__unequal_arms__j20__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_estimated-ey1__unequal_arms__j5__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_estimated-ey1__unequal_arms__j6__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_estimated-ey1__unequal_arms__j7__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_estimated-ey1__unequal_arms__j8__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_estimated-ey1__unequal_arms__j9__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_estimated-ey1__unequal_informative__j10__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_estimated-ey1__unequal_informative__j15__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_estimated-ey1__unequal_informative__j20__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_estimated-ey1__unequal_informative__j30__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_estimated-ey1__unequal_informative__j5__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_estimated-ey1__unequal_informative__j6__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_estimated-ey1__unequal_informative__j7__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_estimated-ey1__unequal_informative__j8__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_estimated-ey1__unequal_informative__j9__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_known-ey0__unequal_arms__j10__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_known-ey0__unequal_arms__j15__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_known-ey0__unequal_arms__j4__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_known-ey0__unequal_arms__j5__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_known-ey0__unequal_arms__j6__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_known-ey0__unequal_arms__j7__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_known-ey0__unequal_arms__j8__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_known-ey0__unequal_arms__j9__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_known-ey0__unequal_informative__j10__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_known-ey0__unequal_informative__j9__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_known-ey1__unequal_arms__j10__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_known-ey1__unequal_arms__j15__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_known-ey1__unequal_arms__j4__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_known-ey1__unequal_arms__j5__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_known-ey1__unequal_arms__j6__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_known-ey1__unequal_arms__j7__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_known-ey1__unequal_arms__j8__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_known-ey1__unequal_arms__j9__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_known-ey1__unequal_informative__j10__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_known-ey1__unequal_informative__j15__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_known-ey1__unequal_informative__j4__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_known-ey1__unequal_informative__j5__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_known-ey1__unequal_informative__j6__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_known-ey1__unequal_informative__j7__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_known-ey1__unequal_informative__j8__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_known-ey1__unequal_informative__j9__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ate__equal10__j10__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ate__equal10__j15__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ate__equal10__j20__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ate__equal10__j5__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ate__equal10__j6__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ate__equal10__j7__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ate__equal10__j8__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ate__equal10__j9__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ate__unequal_informative__j10__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ate__unequal_informative__j15__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ate__unequal_informative__j20__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ate__unequal_informative__j4__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ate__unequal_informative__j5__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ate__unequal_informative__j6__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ate__unequal_informative__j7__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ate__unequal_informative__j8__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ate__unequal_informative__j9__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ey0__equal10_arms__j10__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ey0__equal10_arms__j15__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ey0__equal10_arms__j20__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ey0__equal10_arms__j4__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ey0__equal10_arms__j5__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ey0__equal10_arms__j6__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ey0__equal10_arms__j7__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ey0__equal10_arms__j8__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ey0__equal10_arms__j9__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ey0__unequal_arms__j10__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ey0__unequal_arms__j15__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ey0__unequal_arms__j20__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ey0__unequal_arms__j4__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ey0__unequal_arms__j5__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ey0__unequal_arms__j6__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ey0__unequal_arms__j7__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ey0__unequal_arms__j8__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ey0__unequal_arms__j9__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ey0__unequal_informative__j15__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ey0__unequal_informative__j20__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ey1__equal10__j10__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ey1__equal10__j15__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ey1__equal10__j4__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ey1__equal10__j5__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ey1__equal10__j6__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ey1__equal10__j7__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ey1__equal10__j8__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ey1__equal10__j9__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ey1__equal10_arms__j10__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ey1__equal10_arms__j15__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ey1__equal10_arms__j20__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ey1__equal10_arms__j4__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ey1__equal10_arms__j5__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ey1__equal10_arms__j6__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ey1__equal10_arms__j7__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ey1__equal10_arms__j8__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ey1__equal10_arms__j9__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ey1__unequal_arms__j10__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ey1__unequal_arms__j15__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ey1__unequal_arms__j20__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ey1__unequal_arms__j4__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ey1__unequal_arms__j5__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ey1__unequal_arms__j6__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ey1__unequal_arms__j7__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ey1__unequal_arms__j8__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ey1__unequal_arms__j9__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ey1__unequal_informative__j10__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ey1__unequal_informative__j15__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ey1__unequal_informative__j20__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ey1__unequal_informative__j4__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ey1__unequal_informative__j5__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ey1__unequal_informative__j6__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ey1__unequal_informative__j7__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ey1__unequal_informative__j8__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated-ey1__unequal_informative__j9__iid_t_control",
            "few_cluster_reference/tmle_stacked_known-ey0__equal10_arms__j10__iid_t_control",
            "few_cluster_reference/tmle_stacked_known-ey0__equal10_arms__j4__iid_t_control",
            "few_cluster_reference/tmle_stacked_known-ey0__equal10_arms__j5__iid_t_control",
            "few_cluster_reference/tmle_stacked_known-ey0__equal10_arms__j6__iid_t_control",
            "few_cluster_reference/tmle_stacked_known-ey0__equal10_arms__j7__iid_t_control",
            "few_cluster_reference/tmle_stacked_known-ey0__equal10_arms__j8__iid_t_control",
            "few_cluster_reference/tmle_stacked_known-ey0__equal10_arms__j9__iid_t_control",
            "few_cluster_reference/tmle_stacked_known-ey0__unequal_arms__j10__iid_t_control",
            "few_cluster_reference/tmle_stacked_known-ey0__unequal_arms__j15__iid_t_control",
            "few_cluster_reference/tmle_stacked_known-ey0__unequal_arms__j4__iid_t_control",
            "few_cluster_reference/tmle_stacked_known-ey0__unequal_arms__j5__iid_t_control",
            "few_cluster_reference/tmle_stacked_known-ey0__unequal_arms__j6__iid_t_control",
            "few_cluster_reference/tmle_stacked_known-ey0__unequal_arms__j7__iid_t_control",
            "few_cluster_reference/tmle_stacked_known-ey0__unequal_arms__j8__iid_t_control",
            "few_cluster_reference/tmle_stacked_known-ey0__unequal_arms__j9__iid_t_control",
            "few_cluster_reference/tmle_stacked_known-ey0__unequal_informative__j10__iid_t_control",
            "few_cluster_reference/tmle_stacked_known-ey0__unequal_informative__j9__iid_t_control",
            "few_cluster_reference/tmle_stacked_known-ey1__equal10__j10__iid_t_control",
            "few_cluster_reference/tmle_stacked_known-ey1__equal10__j4__iid_t_control",
            "few_cluster_reference/tmle_stacked_known-ey1__equal10__j5__iid_t_control",
            "few_cluster_reference/tmle_stacked_known-ey1__equal10__j6__iid_t_control",
            "few_cluster_reference/tmle_stacked_known-ey1__equal10__j7__iid_t_control",
            "few_cluster_reference/tmle_stacked_known-ey1__equal10__j8__iid_t_control",
            "few_cluster_reference/tmle_stacked_known-ey1__equal10__j9__iid_t_control",
            "few_cluster_reference/tmle_stacked_known-ey1__equal10_arms__j10__iid_t_control",
            "few_cluster_reference/tmle_stacked_known-ey1__equal10_arms__j4__iid_t_control",
            "few_cluster_reference/tmle_stacked_known-ey1__equal10_arms__j5__iid_t_control",
            "few_cluster_reference/tmle_stacked_known-ey1__equal10_arms__j6__iid_t_control",
            "few_cluster_reference/tmle_stacked_known-ey1__equal10_arms__j7__iid_t_control",
            "few_cluster_reference/tmle_stacked_known-ey1__equal10_arms__j8__iid_t_control",
            "few_cluster_reference/tmle_stacked_known-ey1__equal10_arms__j9__iid_t_control",
            "few_cluster_reference/tmle_stacked_known-ey1__unequal_arms__j10__iid_t_control",
            "few_cluster_reference/tmle_stacked_known-ey1__unequal_arms__j15__iid_t_control",
            "few_cluster_reference/tmle_stacked_known-ey1__unequal_arms__j4__iid_t_control",
            "few_cluster_reference/tmle_stacked_known-ey1__unequal_arms__j5__iid_t_control",
            "few_cluster_reference/tmle_stacked_known-ey1__unequal_arms__j6__iid_t_control",
            "few_cluster_reference/tmle_stacked_known-ey1__unequal_arms__j7__iid_t_control",
            "few_cluster_reference/tmle_stacked_known-ey1__unequal_arms__j8__iid_t_control",
            "few_cluster_reference/tmle_stacked_known-ey1__unequal_arms__j9__iid_t_control",
            "few_cluster_reference/tmle_stacked_known-ey1__unequal_informative__j10__iid_t_control",
            "few_cluster_reference/tmle_stacked_known-ey1__unequal_informative__j15__iid_t_control",
            "few_cluster_reference/tmle_stacked_known-ey1__unequal_informative__j4__iid_t_control",
            "few_cluster_reference/tmle_stacked_known-ey1__unequal_informative__j5__iid_t_control",
            "few_cluster_reference/tmle_stacked_known-ey1__unequal_informative__j6__iid_t_control",
            "few_cluster_reference/tmle_stacked_known-ey1__unequal_informative__j7__iid_t_control",
            "few_cluster_reference/tmle_stacked_known-ey1__unequal_informative__j8__iid_t_control",
            "few_cluster_reference/tmle_stacked_known-ey1__unequal_informative__j9__iid_t_control",
        ),
        *_keys(
            "few-cluster-floor-stacked",
            "property",
            "few_cluster_candidate/stacked_d5_estimated__unequal_informative__j10__cluster_jackknife",
            "few_cluster_candidate/stacked_d5_estimated__unequal_informative__j10__reference_for_cluster_jackknife",
            "few_cluster_candidate/stacked_d5_estimated__unequal_informative__j15__cluster_jackknife",
            "few_cluster_candidate/stacked_d5_estimated__unequal_informative__j15__reference_for_cluster_jackknife",
            "few_cluster_candidate/stacked_d5_estimated__unequal_informative__j20__cluster_jackknife",
            "few_cluster_candidate/stacked_d5_estimated__unequal_informative__j20__reference_for_cluster_jackknife",
            "few_cluster_candidate/stacked_d5_estimated__unequal_informative__j30__cluster_jackknife",
            "few_cluster_candidate/stacked_d5_estimated__unequal_informative__j30__reference_for_cluster_jackknife",
            "few_cluster_candidate/stacked_d5_known__unequal_informative__j10__cluster_jackknife",
            "few_cluster_candidate/stacked_d5_known__unequal_informative__j10__reference_for_cluster_jackknife",
            "few_cluster_candidate/stacked_estimated__equal10__j10__cluster_jackknife",
            "few_cluster_candidate/stacked_estimated__equal10__j10__reference_for_cluster_jackknife",
            "few_cluster_candidate/stacked_estimated__equal10__j15__cluster_jackknife",
            "few_cluster_candidate/stacked_estimated__equal10__j15__reference_for_cluster_jackknife",
            "few_cluster_candidate/stacked_estimated__equal10__j20__cluster_jackknife",
            "few_cluster_candidate/stacked_estimated__equal10__j20__reference_for_cluster_jackknife",
            "few_cluster_candidate/stacked_estimated__unequal_informative__j10__cluster_jackknife",
            "few_cluster_candidate/stacked_estimated__unequal_informative__j10__reference_for_cluster_jackknife",
            "few_cluster_candidate/stacked_estimated__unequal_informative__j15__cluster_jackknife",
            "few_cluster_candidate/stacked_estimated__unequal_informative__j15__reference_for_cluster_jackknife",
            "few_cluster_candidate/stacked_estimated__unequal_informative__j20__cluster_jackknife",
            "few_cluster_candidate/stacked_estimated__unequal_informative__j20__reference_for_cluster_jackknife",
            "few_cluster_candidate/stacked_estimated__unequal_informative__j30__cluster_jackknife",
            "few_cluster_candidate/stacked_estimated__unequal_informative__j30__reference_for_cluster_jackknife",
            "few_cluster_candidate/stacked_known__equal10__j15__cluster_jackknife",
            "few_cluster_candidate/stacked_known__equal10__j15__reference_for_cluster_jackknife",
            "few_cluster_candidate/stacked_known__unequal_informative__j10__cluster_jackknife",
            "few_cluster_candidate/stacked_known__unequal_informative__j10__reference_for_cluster_jackknife",
            "few_cluster_candidate/stacked_known__unequal_informative__j15__cluster_jackknife",
            "few_cluster_candidate/stacked_known__unequal_informative__j15__reference_for_cluster_jackknife",
            "few_cluster_candidate/stacked_known__unequal_informative__j20__cluster_jackknife",
            "few_cluster_candidate/stacked_known__unequal_informative__j20__reference_for_cluster_jackknife",
            "few_cluster_candidate_pooled/stacked_d5_estimated__cluster_jackknife",
            "few_cluster_candidate_pooled/stacked_d5_known__cluster_jackknife",
            "few_cluster_candidate_pooled/stacked_estimated__cluster_jackknife",
            "few_cluster_candidate_pooled/stacked_known__cluster_jackknife",
            "few_cluster_reference/stacked_d5_estimated__unequal_informative__j10__iid_t_control",
            "few_cluster_reference/stacked_d5_estimated__unequal_informative__j15__iid_t_control",
            "few_cluster_reference/stacked_d5_estimated__unequal_informative__j20__iid_t_control",
            "few_cluster_reference/stacked_d5_estimated__unequal_informative__j30__iid_t_control",
            "few_cluster_reference/stacked_d5_estimated__unequal_informative__j5__iid_t_control",
            "few_cluster_reference/stacked_d5_estimated__unequal_informative__j6__iid_t_control",
            "few_cluster_reference/stacked_d5_estimated__unequal_informative__j7__iid_t_control",
            "few_cluster_reference/stacked_d5_estimated__unequal_informative__j8__iid_t_control",
            "few_cluster_reference/stacked_d5_estimated__unequal_informative__j9__iid_t_control",
            "few_cluster_reference/stacked_d5_known__unequal_informative__j10__iid_t_control",
            "few_cluster_reference/stacked_d5_known__unequal_informative__j15__iid_t_control",
            "few_cluster_reference/stacked_d5_known__unequal_informative__j4__iid_t_control",
            "few_cluster_reference/stacked_d5_known__unequal_informative__j5__iid_t_control",
            "few_cluster_reference/stacked_d5_known__unequal_informative__j6__iid_t_control",
            "few_cluster_reference/stacked_d5_known__unequal_informative__j7__iid_t_control",
            "few_cluster_reference/stacked_d5_known__unequal_informative__j8__iid_t_control",
            "few_cluster_reference/stacked_d5_known__unequal_informative__j9__iid_t_control",
            "few_cluster_reference/stacked_estimated__equal10__j10__iid_t_control",
            "few_cluster_reference/stacked_estimated__equal10__j15__iid_t_control",
            "few_cluster_reference/stacked_estimated__equal10__j20__iid_t_control",
            "few_cluster_reference/stacked_estimated__equal10__j5__iid_t_control",
            "few_cluster_reference/stacked_estimated__equal10__j6__iid_t_control",
            "few_cluster_reference/stacked_estimated__equal10__j7__iid_t_control",
            "few_cluster_reference/stacked_estimated__equal10__j8__iid_t_control",
            "few_cluster_reference/stacked_estimated__equal10__j9__iid_t_control",
            "few_cluster_reference/stacked_estimated__unequal_informative__j10__iid_t_control",
            "few_cluster_reference/stacked_estimated__unequal_informative__j15__iid_t_control",
            "few_cluster_reference/stacked_estimated__unequal_informative__j20__iid_t_control",
            "few_cluster_reference/stacked_estimated__unequal_informative__j4__iid_t_control",
            "few_cluster_reference/stacked_estimated__unequal_informative__j5__iid_t_control",
            "few_cluster_reference/stacked_estimated__unequal_informative__j6__iid_t_control",
            "few_cluster_reference/stacked_estimated__unequal_informative__j7__iid_t_control",
            "few_cluster_reference/stacked_estimated__unequal_informative__j8__iid_t_control",
            "few_cluster_reference/stacked_estimated__unequal_informative__j9__iid_t_control",
            "few_cluster_reference/stacked_known__equal10__j10__iid_t_control",
            "few_cluster_reference/stacked_known__equal10__j15__iid_t_control",
            "few_cluster_reference/stacked_known__equal10__j5__iid_t_control",
            "few_cluster_reference/stacked_known__equal10__j6__iid_t_control",
            "few_cluster_reference/stacked_known__equal10__j7__iid_t_control",
            "few_cluster_reference/stacked_known__equal10__j8__iid_t_control",
            "few_cluster_reference/stacked_known__equal10__j9__iid_t_control",
            "few_cluster_reference/stacked_known__unequal_informative__j10__iid_t_control",
            "few_cluster_reference/stacked_known__unequal_informative__j15__iid_t_control",
            "few_cluster_reference/stacked_known__unequal_informative__j4__iid_t_control",
            "few_cluster_reference/stacked_known__unequal_informative__j5__iid_t_control",
            "few_cluster_reference/stacked_known__unequal_informative__j6__iid_t_control",
            "few_cluster_reference/stacked_known__unequal_informative__j7__iid_t_control",
            "few_cluster_reference/stacked_known__unequal_informative__j8__iid_t_control",
            "few_cluster_reference/stacked_known__unequal_informative__j9__iid_t_control",
        ),
        *_keys(
            "few-cluster-floor-stacked",
            "truth",
            "cleverly/floor_stacked_d5_estimated_unequal_informative_j10/ate",
        ),
        # The reds of the X151 regeneration of ``few-cluster-floor-tmle`` at or above their
        # family's shipped floor: IID controls of over-wide positives (``over_width_owners`` in
        # ``test_few_cluster_floor_design``, which pins that the floors stay as shipped).
        *_keys(
            "few-cluster-floor-tmle",
            "property",
            "few_cluster_reference/drtmle_known__equal10__j10__iid_t_control",
            "few_cluster_reference/drtmle_known__equal10__j15__iid_t_control",
            "few_cluster_reference/drtmle_known__equal10__j9__iid_t_control",
            "few_cluster_reference/drtmle_known__unequal_informative__j10__iid_t_control",
            "few_cluster_reference/drtmle_known__unequal_informative__j15__iid_t_control",
            "few_cluster_reference/drtmle_known__unequal_informative__j20__iid_t_control",
            "few_cluster_reference/drtmle_known__unequal_informative__j9__iid_t_control",
            "few_cluster_reference/tmle_fold_evaluated_estimated__equal10__j10__iid_t_control",
            "few_cluster_reference/tmle_fold_evaluated_estimated__equal10__j15__iid_t_control",
            "few_cluster_reference/tmle_fold_evaluated_estimated__equal10__j20__iid_t_control",
            "few_cluster_reference/tmle_fold_evaluated_estimated__equal10__j8__iid_t_control",
            "few_cluster_reference/tmle_fold_evaluated_estimated__equal10__j9__iid_t_control",
            "few_cluster_reference/tmle_fold_evaluated_known__equal10__j10__iid_t_control",
            "few_cluster_reference/tmle_fold_evaluated_known__equal10__j8__iid_t_control",
            "few_cluster_reference/tmle_fold_evaluated_known__equal10__j9__iid_t_control",
            "few_cluster_reference/tmle_in_sample_estimated__equal10__j10__iid_t_control",
            "few_cluster_reference/tmle_in_sample_estimated__equal10__j9__iid_t_control",
            "few_cluster_reference/tmle_in_sample_estimated__unequal_informative__j10__iid_t_control",
            "few_cluster_reference/tmle_in_sample_estimated__unequal_informative__j15__iid_t_control",
            "few_cluster_reference/tmle_in_sample_estimated__unequal_informative__j9__iid_t_control",
            "few_cluster_reference/tmle_in_sample_known__equal10__j10__iid_t_control",
            "few_cluster_reference/tmle_in_sample_known__equal10__j9__iid_t_control",
            "few_cluster_reference/tmle_in_sample_known__unequal_informative__j10__iid_t_control",
            "few_cluster_reference/tmle_in_sample_known__unequal_informative__j15__iid_t_control",
            "few_cluster_reference/tmle_in_sample_known__unequal_informative__j9__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_estimated__unequal_informative__j15__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_estimated__unequal_informative__j20__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_estimated__unequal_informative__j30__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_estimated__unequal_informative__j9__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_known__unequal_informative__j10__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_known__unequal_informative__j15__iid_t_control",
            "few_cluster_reference/tmle_stacked_d5_known__unequal_informative__j9__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated__equal10__j10__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated__equal10__j15__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated__equal10__j20__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated__equal10__j9__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated__unequal_informative__j10__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated__unequal_informative__j15__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated__unequal_informative__j20__iid_t_control",
            "few_cluster_reference/tmle_stacked_estimated__unequal_informative__j9__iid_t_control",
            "few_cluster_reference/tmle_stacked_known__equal10__j10__iid_t_control",
            "few_cluster_reference/tmle_stacked_known__equal10__j9__iid_t_control",
            "few_cluster_reference/tmle_stacked_known__unequal_informative__j10__iid_t_control",
            "few_cluster_reference/tmle_stacked_known__unequal_informative__j15__iid_t_control",
            "few_cluster_reference/tmle_stacked_known__unequal_informative__j20__iid_t_control",
            "few_cluster_reference/tmle_stacked_known__unequal_informative__j9__iid_t_control",
        ),
        *_keys(
            "few-cluster-fold-variance",
            "property",
            "fold_variance_calibration/cluster_covariate__v2_j12__deflated_control",
            "fold_variance_calibration/cluster_covariate__v2_j4__deflated_control",
            "fold_variance_calibration/cluster_covariate__v2_j4__known_deflated_control",
            "fold_variance_calibration/cluster_covariate__v2_j8__deflated_control",
            "fold_variance_calibration/cluster_covariate__v2_j8__known_deflated_control",
            "fold_variance_calibration/cluster_covariate__v5_j10__deflated_control",
            "fold_variance_calibration/cluster_covariate__v5_j10__known_deflated_control",
            "fold_variance_calibration/equal10__v2_j12__deflated_control",
            "fold_variance_calibration/equal10__v2_j4__deflated_control",
            "fold_variance_calibration/equal10__v2_j4__known_deflated_control",
            "fold_variance_calibration/equal10__v2_j8__deflated_control",
            "fold_variance_calibration/equal10__v2_j8__known_deflated_control",
            "fold_variance_calibration/equal10__v2_j8__t_reference",
            "fold_variance_calibration/equal10__v5_j10__deflated_control",
            "fold_variance_calibration/equal10__v5_j10__known_deflated_control",
            "fold_variance_calibration/equal10__v5_j20__deflated_control",
        ),
        *_keys(
            "few-cluster-fold-variance",
            "truth",
            "cleverly/equal10__v5_j20/ate",
            "cleverly/equal10__v5_j20/ey0",
            "cleverly/equal10__v5_j20/ey1",
        ),
        *_keys(
            "few-cluster-point-estimands",
            "truth",
            "cleverly/point_estimands_unequal_share_j10/att",
        ),
        # The keys the X151 regeneration raises above the package's entry on the IID controls
        # of over-wide positives alone (``test_every_raise_over_the_package_tables_is_over_width``).
        *_keys(
            "few-cluster-point-estimands",
            "property",
            *moment_floor_keys(
                ROOT / "tests" / "canonical" / "few_cluster_point_estimands" / MOMENT_FLOOR_TABLE,
                raised=True,
            ),
        ),
        # X151 post-release LAP: P-ok's sanity row on law L1 reads over-wide after the leverage
        # multiplier (coverage 0.987, SE ratio 1.155 with its 99% interval 1.090 to 1.231 past
        # the 1.20 screen); bias stays equivalent.  The study is reporting and no verdict reads it.
        *_keys(
            "learner-assessment-point",
            "truth",
            "cleverly-learner-assessment/L1/ate",
        ),
        *_keys(
            "learner-assessment-reassignment",
            "truth",
            "cleverly-learner-assessment-reassignment/L1/ate",
        ),
        *_keys(
            "stacked-mar-arm-indexed-cvtmle",
            "property",
            "interval_calibration/l3_ate_low__learned_nuisances",
            "interval_calibration/l3_rr_low__learned_nuisances",
        ),
    ),
}


def owners(claims: Mapping[str, Sequence[RedKey]]) -> dict[RedKey, str]:
    """Flatten owner-first claims into one owner per red row.

    Parameters
    ----------
    claims : Mapping
        Owner ``id`` to the red rows it claims.

    Returns
    -------
    dict
        Each claimed row, keyed to its one owner.

    Raises
    ------
    ValueError
        If two owners, or one owner twice, claim the same row.
    """
    flat: dict[RedKey, str] = {}
    for owner, keys in claims.items():
        for key in keys:
            if key in flat:
                raise ValueError(f"{key} is claimed by {flat[key]!r} and again by {owner!r}")
            flat[key] = owner
    return flat


OWNERS = owners(CLAIMS)

#: Every study whose module defines a ``scientific_failures`` hook, and what that hook reports.
#:
#: The regeneration driver adds each hook's frames to the failures it gates or reports, and
#: the ledger reads none of them, because none is a verdict cell.  A ``gated`` study refuses to
#: publish when its hook reports a row, so its committed artefacts carry none; the test checks
#: that.  A ``reporting`` study publishes the rows, and its evidence page states them.
EXCLUDED_HOOKS: dict[str, str] = {
    "canonical-drtmle": "the score audit of both implementations and the subject's solver flag",
    "canonical-multi-arm-drtmle": (
        "the score audit of both implementations and the subject's solver flag"
    ),
    "mar-natural-course-tmle": "the exact-equality probe of the scale workaround",
    "mar-attributable-tmle": "the exact-equality probe of the scale workaround on both R paths",
    "stacked-mar-arm-indexed-cvtmle": "the exact-equality probe of the scale workaround",
    "canonical-ctmle-sequences": (
        "the replay gates, which compare the full-sample construction and the final step "
        "with R on R's own arrays"
    ),
    "mtp-boundaries": "the lmtp exactness witnesses of the boundaries_ltmle and boundaries_sdr scenarios",
    "mtp-pricing": "the lmtp exactness witnesses of every scenario",
    "structural-nested-mean": "the EconML DynamicDML exactness witnesses of the paired cells",
    "adaptive-tmle-trial": "the control and efficiency verdicts of controls.csv",
    "adaptive-tmle-selective": "the K6 control verdicts of controls.csv, which pass",
    "survival-ctmle": "the RMSE ratio gate against hazard LTMLE with the full treatment model",
    "mtp-policy-variance": "the coverage-floor controls of the tail-size twins in coverage-controls.csv",
    "continuous-time-longitudinal": (
        "the mechanism_correct primary rule, the plug-in control, the calibration rule and the "
        "shrunk-SE control; a routed exposed row leaves its gate and is recorded in exposed-rows.csv"
    ),
}

#: The artefacts :func:`red_rows` reads, by the short names ``claims.ARTIFACTS`` uses.
FRAMES = {
    "performance": "performance-tests.csv",
    "equivalence": "equivalence.csv",
    "properties": "properties.csv",
}

#: The verdict columns of each table.  ``bool(nan)`` is ``True``, so a missing verdict read as
#: an object or float column would pass silently; :func:`check_verdict_columns` refuses it.
VERDICT_COLUMNS = {
    "performance": ("passed",),
    "equivalence": ("passed", "se_comparable", "reference_valid"),
    "properties": ("passed", "property_passed"),
}


def check_verdict_columns(tables: Mapping[str, pd.DataFrame]) -> None:
    """Refuse a non-empty verdict table whose verdict column is not boolean.

    Parameters
    ----------
    tables : Mapping
        Verdict tables, keyed as :data:`FRAMES` names them.

    Raises
    ------
    TypeError
        If a non-empty table lacks a verdict column, or holds one that is not ``bool``.
    """
    for name, columns in VERDICT_COLUMNS.items():
        frame = tables[name]
        if frame.empty:
            continue
        for column in columns:
            if column not in frame.columns:
                raise TypeError(f"the {name} table has no {column!r} column")
            if frame[column].dtype != bool:
                raise TypeError(
                    f"the {name} table's {column!r} column is {frame[column].dtype}, not bool; "
                    f"a missing verdict cannot be read as a pass or a failure"
                )


def frames(record: StudyRecord) -> dict[str, pd.DataFrame]:
    """Read the three committed verdict tables of one study.

    Parameters
    ----------
    record : StudyRecord
        The study to read.

    Returns
    -------
    dict
        Each verdict table, keyed by its short name in :data:`FRAMES`, the failure
        accounting under ``accounting`` and the property failure accounting under
        ``property_accounting``, each empty when the study recorded no failure.  The paired
        table of a record with ``paired_role="descriptive"`` is empty, because its rows
        state no verdict.

    Raises
    ------
    TypeError
        If a verdict column is missing or not boolean, as :func:`check_verdict_columns` says.
    """
    tables = {
        name: pd.read_csv(record.artifact(filename))
        for name, filename in FRAMES.items()
        if name != "properties"
    }
    tables["properties"] = property_verdicts.read_property_table(record)
    if record.paired_role == "descriptive":
        # A descriptive paired row states no verdict, so the ledger reads none of them and
        # counts none of them.  The study page publishes the rows themselves.
        tables["equivalence"] = tables["equivalence"].iloc[0:0]
    check_verdict_columns(tables)
    path = record.artifact(failures.ACCOUNTING)
    tables["accounting"] = (
        pd.read_csv(path, keep_default_na=False, na_values=[""])
        if path.exists()
        else pd.DataFrame(columns=list(failures.ACCOUNTING_COLUMNS))
    )
    path = record.artifact(property_failures.PROPERTY_ACCOUNTING)
    tables["property_accounting"] = (
        pd.read_csv(path, keep_default_na=False, na_values=[""])
        if path.exists()
        else pd.DataFrame(columns=list(property_failures.PROPERTY_ACCOUNTING_COLUMNS))
    )
    return tables


def paired_legs(row: Any, margins: Margins, subject_valid: bool) -> ComparisonVerdict:
    """Rebuild a paired verdict from its committed endpoints.

    Each leg is the comparison :func:`tests.studies.evidence.comparison.equivalence` makes,
    against the study's declared margins, and the conclusion comes from the same
    :func:`~tests.studies.evidence.comparison.comparison_conclusion`.  Only the endpoints are
    read from the row.  The verdict columns are what this rebuilds, so they are not inputs.

    Parameters
    ----------
    row : Any
        One ``equivalence.csv`` row, as ``itertuples`` yields it.
    margins : Margins
        The study's declared margins.
    subject_valid : bool
        Whether the subject passes its own truth gate on this scenario and estimand.

    Returns
    -------
    ComparisonVerdict
        Every leg, and the verdict they produce.
    """
    committed = {
        "confidence_level": float(row.confidence_level),
        "rmse_noninferiority": float(row.rmse_noninferiority_margin),
        "coverage_noninferiority": float(row.coverage_noninferiority_margin),
    }
    current = {
        "confidence_level": margins.confidence_level,
        "rmse_noninferiority": margins.rmse_noninferiority,
        "coverage_noninferiority": margins.coverage_noninferiority,
    }
    if bool(row.se_comparable):
        committed["calibration_noninferiority"] = float(row.calibration_noninferiority_margin)
        current["calibration_noninferiority"] = margins.calibration_noninferiority
    drift = [
        name
        for name in committed
        if not math.isclose(committed[name], current[name], rel_tol=0.0, abs_tol=1e-15)
    ]
    if drift:
        raise ValueError(
            f"the committed comparison margins disagree with the registry for {', '.join(drift)}"
        )
    return comparison_verdict(
        paired_ci_lower=float(row.paired_ci_lower),
        paired_ci_upper=float(row.paired_ci_upper),
        mean_margin=float(row.mean_margin),
        rmse_ratio_upper=float(row.rmse_ratio_upper),
        rmse_noninferiority_margin=float(row.rmse_noninferiority_margin),
        coverage_difference_lower=float(row.coverage_difference_lower),
        coverage_noninferiority_margin=float(row.coverage_noninferiority_margin),
        se_comparable=bool(row.se_comparable),
        calibration_excess_upper=float(row.calibration_excess_upper),
        calibration_excess_resolution=float(row.calibration_excess_resolution),
        calibration_noninferiority_margin=float(row.calibration_noninferiority_margin),
        subject_valid=subject_valid,
    )


def _paired_measured(row: Any) -> str:
    text = (
        f"difference {render(float(row.paired_ci_lower))} to "
        f"{render(float(row.paired_ci_upper))} within {render(float(row.mean_margin))}, "
        f"RMSE ratio bound {render(float(row.rmse_ratio_upper))} "
        f"vs {render(float(row.rmse_noninferiority_margin))}, "
        f"coverage difference bound {render(float(row.coverage_difference_lower))} "
        f"vs {render(float(row.coverage_noninferiority_margin))}"
    )
    if bool(row.se_comparable):
        text += (
            f", calibration excess bound {render(float(row.calibration_excess_upper))} "
            f"vs {render(float(row.calibration_noninferiority_margin))}, "
            f"resolution {render(float(row.calibration_excess_resolution))}"
        )
    return text


def _truth_measured(row: Any) -> str:
    return (
        f"bias {render(float(row.bias_ci_lower))} to {render(float(row.bias_ci_upper))}, "
        f"coverage {render(float(row.coverage))}, SE ratio {render(float(row.se_ratio))}"
    )


def _failures_measured(accounting: pd.DataFrame, table: str, key: tuple[str, ...]) -> str:
    """``, failures k of R (<reason>)`` for an accounted cell, else nothing."""
    frame = accounting.loc[accounting["table"] == table]
    columns = (
        ["implementation", "scenario", "estimand"]
        if table == "performance"
        else [
            "scenario",
            "estimand",
        ]
    )
    mask = pd.Series(True, index=frame.index)
    for column, value in zip(columns, key, strict=True):
        mask &= frame[column].astype(str) == value
    rows = frame.loc[mask]
    if rows.empty:
        return ""
    first = rows.iloc[0]
    return f", failures {int(first['failed'])} of {int(first['requested'])} ({first['reason']})"


def _property_fails_by(accounting: pd.DataFrame) -> tuple[str | None, str]:
    """A red property cell's accounting: what replaces its ``fails by``, and a measured suffix.

    The suffix is ``, failures k of R (<reason>)`` whenever the cell has accounting rows.  The
    accounting replaces ``fails by`` only when it alone turned the cell red: its gate failed,
    and no clause fails at the complete case already.  A clause leg's ``leg_passed`` false
    with a negative ``complete_case`` slack shows such a clause.  This holds for a
    ``failures not accountable`` cell too, whose clause legs give the complete case alone.

    Parameters
    ----------
    accounting : pandas.DataFrame
        The cell's rows of ``property-failure-accounting.csv``.

    Returns
    -------
    tuple
        The ``fails by`` text, or ``None`` to keep the cell's own reading, and the suffix.
    """
    if accounting.empty:
        return None, ""
    first = accounting.iloc[0]
    suffix = f", failures {int(first['failed'])} of {int(first['requested'])} ({first['reason']})"
    if bool(first["gate_passed"]) or first["reason"] == failures.COMPLETE_CASE_FAILS:
        return None, suffix
    legs = (
        property_failures.BOUND_LEG,
        property_failures.NOT_ACCOUNTABLE_LEG,
        property_failures.WITNESS_LEG,
    )
    clauses = accounting.loc[~accounting["leg"].isin(legs)]
    failing = clauses.loc[~clauses["leg_passed"].astype(bool)]
    if (failing["complete_case"].astype(float) < 0.0).any():
        return None, suffix
    return f"failure accounting: {first['reason']}", suffix


def red_rows(record: StudyRecord, tables: Mapping[str, pd.DataFrame]) -> list[RedRow]:
    """Every red verdict one study's committed tables publish.

    Parameters
    ----------
    record : StudyRecord
        The study the tables belong to.
    tables : Mapping
        Its verdict tables, keyed as :func:`frames` returns them.

    Returns
    -------
    list of RedRow
        One row per red verdict, truth rows first, then paired, property, and accounting.

    Raises
    ------
    ValueError
        If a committed paired verdict disagrees with the verdict its legs produce.
    """
    out: list[RedRow] = []
    accounting = tables.get("accounting")
    if accounting is None:
        accounting = pd.DataFrame(columns=list(failures.ACCOUNTING_COLUMNS))
    truth_gates = failures.cell_gates(accounting, "performance")
    paired_gates = failures.cell_gates(accounting, "equivalence")
    performance = tables["performance"]
    for row in performance.itertuples():
        if bool(row.passed):
            continue
        if record.accepted_reference_failure and row.implementation == record.reference:
            continue
        key = (str(row.implementation), str(row.scenario), str(row.estimand))
        gate = truth_gates.get(key, (True, ""))
        # A cell red on its own legs is red by its truth gate, whatever its accounting says.
        legs = (
            ("bias_equivalent",)
            if bool(getattr(row, "point_only", False))
            else ("bias_equivalent", "coverage_valid", "se_calibrated")
        )
        own = all(bool(getattr(row, leg, True)) for leg in legs)
        red_key = RedKey(record.slug, "truth", "/".join(key))
        if red_key in REPORTING_ROWS:
            fails_by = REPORTING_ROWS[red_key]
        elif gate[0] or not own:
            fails_by = "its truth gate"
        else:
            fails_by = f"failure accounting: {gate[1]}"
        out.append(
            RedRow(
                red_key,
                str(row.implementation),
                fails_by,
                _truth_measured(row) + _failures_measured(accounting, "performance", key),
            )
        )

    valid = performance.set_index(["implementation", "scenario", "estimand"])["passed"]
    paired = tables["equivalence"] if record.paired_role == "gated" else tables["equivalence"][:0]
    for row in paired.itertuples():
        subject_valid = bool(valid.loc[(record.implementation, row.scenario, row.estimand)])
        legs = paired_legs(row, record.margins, subject_valid)
        key = (str(row.scenario), str(row.estimand))
        gate = paired_gates.get(key, (True, failures.WITHIN_BOUND))
        # The accounting applies to the verdict the legs give, as ``failures.correct_paired``
        # does when it writes the row.
        conclusion, passed = failures.accounted_conclusion(
            legs.conclusion,
            equivalent=legs.similar and legs.rmse and legs.coverage and legs.calibration,
            gate=gate,
        )
        if (passed, conclusion) != (bool(row.passed), str(row.comparison_conclusion)):
            raise ValueError(
                f"{record.slug} commits {row.comparison_conclusion!r} (passed={row.passed}) for "
                f"{row.scenario}/{row.estimand}, but its legs conclude {conclusion!r} "
                f"(passed={passed})"
            )
        if passed:
            continue
        reasons = list(legs.failed())
        if legs.passed:
            reasons.append(f"failure accounting: {gate[1]}")
        out.append(
            RedRow(
                RedKey(record.slug, "paired", "/".join(key)),
                "paired",
                f"{conclusion}: {', '.join(reasons)}",
                _paired_measured(row) + _failures_measured(accounting, "equivalence", key),
            )
        )

    property_accounting = tables.get("property_accounting")
    if property_accounting is None:
        property_accounting = pd.DataFrame(
            columns=list(property_failures.PROPERTY_ACCOUNTING_COLUMNS)
        )
    if record.record_kind == "moments":
        out += moment_key_rows(record)
        property_rows: Any = ()
    else:
        property_rows = tables["properties"].itertuples()
    for row in property_rows:
        if str(row.role) == property_verdicts.DIAGNOSTIC_ROLE:
            continue
        own, joint = bool(row.passed), bool(row.property_passed)
        if own and joint:
            continue
        override, suffix = _property_fails_by(
            property_accounting.loc[
                (property_accounting["property"].astype(str) == str(row.property))
                & (property_accounting["cell"].astype(str) == str(row.cell))
            ]
        )
        red_key = RedKey(record.slug, "property", f"{row.property}/{row.cell}")
        if override is None and red_key in REPORTING_ROWS:
            fails_by = REPORTING_ROWS[red_key]
        else:
            fails_by = override or ("its own rule" if not own else "the family's joint clause")
        out.append(RedRow(red_key, str(row.role), fails_by, measured(row) + suffix))

    hooks = accounting.loc[accounting["table"] == "hook"]
    for row in hooks.itertuples():
        if bool(row.gate_passed):
            continue
        out.append(
            RedRow(
                RedKey(record.slug, "accounting", f"hook/{row.leg}"),
                str(row.implementation),
                f"failure accounting: {row.reason}",
                # A hook with no ``account_failures`` counts no failing row, so the count is NaN.
                (
                    f"failing rows {render(float(row.complete_case))}, "
                    if math.isfinite(float(row.complete_case))
                    else "failing rows not counted, "
                )
                + f"failures {int(row.failed)} of {int(row.requested)}",
            )
        )
    return out


def moment_key_rows(record: StudyRecord) -> list[RedRow]:
    """The red rows of a moments record (``record_kind="moments"``), one per floor key.

    Such a study holds thousands of red cells below its keys' floors, each owned by the key's
    route (the study's floor test recomputes the routes from the committed summary and the
    failure accounting). The ledger publishes one row per key that holds a red cell, with the
    count, and a key with an unowned red fails its row's ownership.
    """
    table = pd.read_csv(record.artifact(MOMENT_FLOOR_TABLE))
    out = []
    for row in table.loc[table["reds"] > 0].itertuples():
        unowned = int(row.unowned)
        if unowned:
            reading = f"{unowned} of {int(row.reds)} red cells at or above the floor"
        elif "package_family" in table.columns and over_package(row):
            reading = (
                f"{int(row.reds)} cells: below the shipped floor "
                f"{package_floor(str(row.package_family), str(row.kind))}, controls unpowered "
                "by law, or IID controls of over-wide positives"
            )
        else:
            reading = (
                f"{int(row.reds)} cells below the key's floor {int(row.floor)} or controls "
                "unpowered by law"
            )
        out.append(
            RedRow(
                RedKey(record.slug, "property", f"key/{row.family}/{row.kind}"),
                "key",
                reading,
                f"floor {int(row.floor)} ({row.route})",
            )
        )
    return out


def verdict_count(tables: Mapping[str, pd.DataFrame]) -> int:
    """How many verdicts one study publishes, counted the way :func:`red_rows` reads them.

    Parameters
    ----------
    tables : Mapping
        The study's verdict tables, keyed as :func:`frames` returns them.

    Returns
    -------
    int
        Truth rows, paired rows, and property rows other than diagnostics.
    """
    properties = tables["properties"]
    scored = properties.loc[properties["role"] != property_verdicts.DIAGNOSTIC_ROLE]
    return len(tables["performance"]) + len(tables["equivalence"]) + len(scored)


def owner_ids(roadmap: Path = ROADMAP) -> list[str]:
    """The owner names the roadmap's "Red-cell owners" table declares.

    Parameters
    ----------
    roadmap : Path
        The roadmap to read.

    Returns
    -------
    list of str
        Each ``id`` cell, with its code quotes removed, in table order.
    """
    return [row["id"].strip("`") for row in pipe_table(roadmap, OWNER_TABLE)]


def findings(
    rows: Iterable[RedRow],
    owned: Mapping[RedKey, str],
    policies: Mapping[str, str],
    ids: Iterable[str],
    accepted: Iterable[RedKey] = (),
) -> list[str]:
    """Every way the red rows, their owners, the roadmap and the registry disagree.

    Pure, so a test can hand it a deliberately broken input and watch it object.

    Parameters
    ----------
    rows : Iterable of RedRow
        The red rows the committed tables publish.
    owned : Mapping
        The declared owner of each red row.
    policies : Mapping
        Each study slug's registered publication policy.
    ids : Iterable of str
        The owner names the roadmap declares.
    accepted : Iterable of RedKey
        The red rows a named exception admits (:data:`ACCEPTED_BY_EXCEPTION`).  Each needs
        neither an owner nor the ``reporting`` policy, and each must still be red.  One that
        has an owner is held to that owner like any other owned row.

    Returns
    -------
    list of str
        One sentence per disagreement.  Empty when the ledger is consistent.
    """
    accepted = set(accepted)
    all_rows = list(rows)
    rows = [row for row in all_rows if row.key not in accepted]
    known = set(ids)
    red = {row.key for row in all_rows}
    out = [f"{key} is red and has no owner" for key in sorted(red - set(owned) - accepted)]
    out += [f"{key} has an owner but is not red" for key in sorted(set(owned) - red)]
    out += [f"{key} is accepted by exception but is not red" for key in sorted(accepted - red)]
    out += [
        f"{key} is owned by {owner!r}, which the roadmap's id column does not list"
        for key, owner in sorted(owned.items())
        if owner not in known
    ]
    out += [
        f"{row.key} is red in a study registered as {policies.get(row.key.slug)!r}"
        for row in rows
        if policies.get(row.key.slug) != "reporting"
    ]
    return out


def _markdown_link(text: str, target: str) -> str:
    # Joined from parts because ``test_documentation_links`` reads every bracket-parenthesis
    # pair in a source file as a link, and a template's placeholder names no file.
    return "".join(("[", text, "]", "(", target, ")"))


def _link(record: StudyRecord) -> str:
    return _markdown_link(record.name, Path(record.document).name)


def _owner(owner: str) -> str:
    anchor = _OWNER_ANCHORS.get(owner, _OWNERS_SECTION)
    return _markdown_link(f"`{owner}`", f"../../roadmap.md#{anchor}")


def _ordered(
    rows: Iterable[RedRow], records: Sequence[StudyRecord]
) -> list[tuple[StudyRecord, RedRow]]:
    position = {record.slug: index for index, record in enumerate(records)}
    by_slug = {record.slug: record for record in records}
    return [
        (by_slug[row.key.slug], row)
        for row in sorted(
            rows,
            key=lambda row: (position[row.key.slug], KINDS.index(row.key.kind), row.key.key),
        )
    ]


def render_summary(
    rows: Sequence[RedRow],
    owned: Mapping[RedKey, str],
    records: Sequence[StudyRecord],
    ids: Sequence[str],
) -> list[str]:
    """One row per owner that holds a red row, in roadmap order, and a total.

    Parameters
    ----------
    rows : Sequence of RedRow
        The red rows.
    owned : Mapping
        The owner of each red row.
    records : Sequence of StudyRecord
        The registered studies, in registration order.
    ids : Sequence of str
        The roadmap's owner names, in table order.

    Returns
    -------
    list of str
        The table's lines.
    """
    ordered = _ordered(rows, records)
    table: list[tuple[str, str, str]] = []
    for owner in ids:
        held = [(record, row) for record, row in ordered if owned.get(row.key) == owner]
        if not held:
            continue
        names = dict.fromkeys(record.name for record, _ in held)
        table.append((_owner(owner), str(len(held)), ", ".join(names)))
    slugs = {row.key.slug for row in rows}
    table.append(("total", str(len(rows)), f"{len(slugs)} studies"))
    return _table(SUMMARY_COLUMNS, table)


def render_red_cells(
    rows: Sequence[RedRow], owned: Mapping[RedKey, str], records: Sequence[StudyRecord]
) -> list[str]:
    """One row per red verdict, in registration order.

    Parameters
    ----------
    rows : Sequence of RedRow
        The red rows.
    owned : Mapping
        The owner of each red row.
    records : Sequence of StudyRecord
        The registered studies, in registration order.

    Returns
    -------
    list of str
        The table's lines.
    """
    table = [
        (
            _link(record),
            row.key.kind,
            f"`{row.key.key}`",
            row.role,
            row.fails_by,
            row.measured,
            _owner(owned[row.key]) if row.key in owned else "**none**",
        )
        for record, row in _ordered(rows, records)
    ]
    return _table(RED_COLUMNS, table)


def render_reporting_without_red(
    rows: Sequence[RedRow],
    records: Sequence[StudyRecord],
    counts: Mapping[str, int],
) -> list[str]:
    """Every ``reporting`` study that publishes no red row.

    The policy check reads one way: a red row needs ``reporting``, and ``reporting`` needs no
    red row.  Listing these studies keeps that asymmetry visible instead of implied.

    Parameters
    ----------
    rows : Sequence of RedRow
        The red rows.
    records : Sequence of StudyRecord
        The registered studies, in registration order.
    counts : Mapping
        Each study slug's verdict count, from :func:`verdict_count`.

    Returns
    -------
    list of str
        The table's lines.
    """
    red = {row.key.slug for row in rows}
    table = [
        (_link(record), str(counts[record.slug]), "0")
        for record in records
        if record.publication_policy == "reporting" and record.slug not in red
    ]
    return _table(QUIET_COLUMNS, table)


def rendered(records: Sequence[StudyRecord] | None = None) -> dict[str, list[str]]:
    """Render all three blocks from the committed tables.

    Parameters
    ----------
    records : Sequence of StudyRecord, optional
        The studies to read.  Defaults to every registered study.

    Returns
    -------
    dict
        Each block's lines, keyed by its name in :data:`BLOCKS`.
    """
    records = registered() if records is None else records
    rows: list[RedRow] = []
    counts: dict[str, int] = {}
    for record in records:
        tables = frames(record)
        rows += [
            row
            for row in red_rows(record, tables)
            if row.key not in ACCEPTED_BY_EXCEPTION or row.key in OWNERS
        ]
        counts[record.slug] = verdict_count(tables)
    ids = owner_ids()
    return {
        "red-cell-summary": render_summary(rows, OWNERS, records, ids),
        "red-cells": render_red_cells(rows, OWNERS, records),
        "reporting-without-red": render_reporting_without_red(rows, records, counts),
    }


def published(page: Path = PAGE) -> dict[str, list[list[str]]]:
    """Every generated block the page carries, by name, as each occurrence's lines.

    Parameters
    ----------
    page : Path
        The ledger page.

    Returns
    -------
    dict
        Block name to one list of lines per occurrence of that block.

    Raises
    ------
    LookupError
        If a block is opened and never closed.
    """
    lines = page.read_text(encoding="utf-8").splitlines()
    out: dict[str, list[list[str]]] = {}
    for name in BLOCKS:
        opening = _OPEN.format(name=name)
        for head, line in enumerate(lines):
            if line.strip() != opening:
                continue
            tail = next(
                (index for index in range(head + 1, len(lines)) if lines[index].strip() == _CLOSE),
                None,
            )
            if tail is None:
                raise LookupError(f"{opening} is never closed by {_CLOSE}")
            out.setdefault(name, []).append(lines[head + 1 : tail])
    return out


def fill(page: Path = PAGE) -> list[str]:
    """Rewrite the ledger page's generated blocks from the committed tables.

    Parameters
    ----------
    page : Path
        The ledger page.

    Returns
    -------
    list of str
        One line per block whose content changed.

    Raises
    ------
    LookupError
        If the page does not carry each block exactly once.
    """
    blocks = rendered()
    lines = page.read_text(encoding="utf-8").splitlines(keepends=True)
    changed: list[str] = []
    for name, block in blocks.items():
        opening = _OPEN.format(name=name)
        heads = [index for index, line in enumerate(lines) if line.strip() == opening]
        if len(heads) != 1:
            raise LookupError(f"{page.name} carries {opening} {len(heads)} times, not once")
        head = heads[0]
        tail = next(
            (index for index in range(head + 1, len(lines)) if lines[index].strip() == _CLOSE),
            None,
        )
        if tail is None:
            raise LookupError(f"{opening} is never closed by {_CLOSE}")
        replacement = [line + "\n" for line in block]
        if lines[head + 1 : tail] != replacement:
            changed.append(f"{name}: {len(block)} line(s)")
        lines[head + 1 : tail] = replacement
    write_lines(page, "".join(lines))
    return changed


def report() -> None:
    """Rewrite the ledger page and print what changed."""
    changed = fill()
    print(f"red-cell ledger: {len(changed)} block(s) updated in {PAGE.relative_to(ROOT)}")
    for line in changed:
        print(f"  {line}")


def main() -> None:
    """Parse no arguments, so ``--help`` describes the module, and rewrite the page."""
    argparse.ArgumentParser(description=__doc__).parse_args()
    report()


if __name__ == "__main__":
    main()
