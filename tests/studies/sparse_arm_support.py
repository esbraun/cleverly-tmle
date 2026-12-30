r"""The registered study ``sparse-arm-support`` (plans repository, ``rows/X151/fixes/F5``, revision
F18 in ``rows/X151/fixes/F18``, revision X313 in ``rows/X313/plan.md``, section 5.2).

The study reads the shipped sparse-arm rule on simulated laws, on its own seed streams, through the
library's own correction, label and interval. :mod:`tests.studies.sparse_arm_support_laws` holds the
laws, the truths and the fit. ``sparse_arm_support_inputs.json`` (:data:`INPUTS`) holds the truths
and every number that a forecast reads.

**Revision X313** reruns the cells in :data:`RERUN` on fresh seeds: the 11 clustered cells, whose
interval takes the clustered arm rule of :class:`~cleverly.inference.cluster.ClusterForm`, and
``DRTMLE_scale``, which revision F18 ran before ``DRTMLE`` read its own propensity for the variance.
The other 39 cells hold no clusters. Their F18 units (:data:`CARRIED_HEAD`) are carried forward, and
``carry`` proves it: the first :data:`CARRY_REPS` replicates of each, and every one with a count under
the count floor, are fitted again at the run's commit, and every stored field that the study reads must
agree to :data:`CARRY_TOLERANCE` (:func:`carry_cell`). A cell that differs would rerun whole. The revision also corrects the declaration that revision F18 failed on:
that one stated the library's first label rule and left out the second, the count floor. ``run``
refuses a registered run while :data:`PENDING` names anything.

**Pins** (:data:`PINS`, checked against the library by ``run``, recorded in every checkpoint and
checked again by ``summarize``). The leverage correction's HC2 allowance ``b = 0``
(``ARM_LEVERAGE_ALLOWANCE``); the floor ``F = 20`` on a cross-fitted fit and ``F_is = 160``
in sample (``ARM_SUPPORT_FLOOR``, ``ARM_SUPPORT_FLOOR_IN_SAMPLE``); the ATT and ATC floor
``F_att = 24`` (``ATT_ARM_FLOOR``), so a cross-fitted ATT or ATC reads ``max(F, F_att) = 24`` and
an in-sample one keeps ``F_is`` (:meth:`Cell.floor`, as ``estimand_floor`` reads it); the count
floor of 2 (``ARM_LEVERAGE_COUNT_FLOOR``); and the derived factor. Labels and bands read the label
count ``c_lab``, which on an ATT pools the control block with the flat block of the treated arm.
``c_fac`` is the factor count, the cluster-level count on a clustered fit.

**Replicate.** Each fit runs under a probe (:class:`Probe`) that records the library's
``arm_counts`` and ``with_arm_leverage`` calls and passes them through. From the recorded call the
probe replays ``with_arm_leverage`` through the library's own function at the shipped constants
(parity) and under each mutation (:data:`VARIANTS`), so every reading below comes from the stored
replicates at no extra fit:

- ``wrong_arm``: each arm mean reads the other arm's count;
- ``att_weight``: the ATT counts recomputed with the control weight ``1/(1 - g)`` in place of
  ``g/(1 - g)``;
- ``weights_ignored``: every count recomputed with unit sampling weights;
- ``hc2``: the HC2 coefficient ``b = -1`` (reported; a clustered interval reads no ``b``);
- ``row_factor``: the first-order factor at the row count (reported);
- ``no_count_floor`` (:func:`without_count_floor`, clustered cells): the count floor lifted.

A clustered cell also stores the label recomputed from its fitted propensity, by a function that
calls nothing in the library's count code
(:func:`~tests.studies.clustered_arm_reference.expected_label`). The uncorrected interval is the
recorded estimate before the correction. :func:`derived` reads two more from the stored fields
(:data:`DERIVED`): ``uncal``, the shipped interval with its variance at the raw propensity (half
width over the root of the calibration's ``shift``), and ``bare``, the uncorrected interval at the
raw propensity (neither fix). A replicate is *supported* when the shipped estimate supplies inference
and is not labelled ``sparse_arm_plugin``; it *covers* when it is supported and its interval holds
the truth. An interval the library refuses (:class:`~cleverly.exceptions.CapabilityError`) is NaN and
never covers.

**Cells** (:data:`CELLS`). Gated: the calibration and coverage cells, the cells of the bands, the ATT
gates' eight cells (:data:`ATT_POOL`), and ``ct_equal100`` through the gates of its own below. The
rest are reported, among them the ATT families that X151-F15 and F16 filed (:data:`ATT_FILED`), the
default-learner cells and the n = 32,000 cell. Every rerun cell keeps the ``R`` of revision F18 but
three. ``ct_equal100`` takes 12,000 in place of 4,000: about 3% of its fits sit under the count floor,
and the gates on each side of it read those alone. ``iid_equal100`` takes 20,000 in place of 10,400,
because its labelled ATT share sits near the bar of rule 3' (a), and ``scale_L0.0065_id`` 6,000 in
place of 2,000, for its SE ratio. ``R`` is a multiple of 400 and of the cell's checkpoint unit.

**Gates** (:func:`summarize` prints each and the verdict):

- **implementation**: every unit ran at its pins; parity, the shipped interval equals the replay at
  the shipped constants in every replicate; safety, a fit is labelled exactly when its ``c_lab`` is
  under its floor or its count is under the count floor (:func:`safety`); label, on the clustered
  cells the label equals the recomputed one in every fit, and none lacks it (:func:`label_exact`); carry, above. A fit
  whose status outranks ``sparse_arm_plugin`` counts as labelled in the safety check, which reports
  how many did, and is left out of the label check.
- **calibration** (:data:`CALIBRATION`): the supported coverage's 99% Clopper-Pearson lower end is
  at least :data:`COVERAGE_BAR`, and the 99% percentile bootstrap lower end (:data:`B` resamples)
  of the SE ratio ``mean(hw) / sd(psi)`` over the supported fits is at least :data:`RATIO_BAR`,
  ``hw`` the interval's half width over its ``t(df)`` quantile.
- **coverage** (:data:`COVERAGE`): the coverage clause alone, with the SE ratio reported.
- **bands** (:data:`BANDS`), each per group (contrast, arm mean; the ATT is not banded): the
  boundary band ``c_lab`` in ``[F, 2F)`` and the near-floor band ``[F, 4F/3)`` at
  :data:`COVERAGE_BAR`, and the clustered stratum, the supported fits with ``c_fac < F``, at
  :data:`STRATUM_BAR`. Each pools its members' supported fits in range.
- **ATT pool** (:data:`ATT_POOL`): the supported ATT fits of the eight cells, each read on its first
  ``N`` replicates, pooled in the bands :data:`ATT_POOL_BANDS` of ``c_lab``. From the top down a band
  of fewer than :data:`ATT_POOL_MIN` fits merges with the band below. Each merged band's 99%
  Clopper-Pearson lower end must reach :data:`COVERAGE_BAR`, and the one-sided binomial tests against
  :data:`ATT_POOL_NULL`, Holm at :data:`ATT_POOL_ALPHA`, must not reject (:func:`att_pool_judge`).
- **ATT rule 1'** (:func:`att_rule1`): on each of the eight cells each band of
  :data:`ATT_RULE1_BANDS` with at least :data:`ATT_RULE1_MIN` supported fits tests
  ``binom.cdf(x, n, ATT_RULE1_NULL)``, one Holm family at :data:`ATT_RULE1_ALPHA`, and none may
  reject.
- **rule 3'**: (a) on every estimand, the mean share of unlabelled fits over ``iid_equal100`` and
  ``iid_equal100_noid`` is at least :data:`RULE3_SHARE`; (a, share) on ``ct_equal100`` the labelled
  share agrees with the expected one, from 40,000 fits (:data:`SHARE_FITS`) of its own stream whose labels are
  recomputed from the propensity with no outcome read (:func:`share_unit`), within the
  :data:`SHARE_CONFIDENCE` interval of the difference. Both shares come from one label function, so
  this is no second proof of the label: it catches lost fits and a propensity that moved; (b) on ``iid_equal100_noid`` the width
  multiplier (shipped over uncorrected) has median at most :data:`RULE3_MEDIAN` and 90th percentile
  at most :data:`RULE3_P90`; (c) ``ct_equal100``'s multiplier and coverage are reported.
- **sides** (:data:`SIDES`, ``ct_equal100``): the coverage of every fit with an interval, labelled or
  not, whose ``c_fac`` lies under the count floor, and in ``[2, 3)``, per group. Each 99% lower end is
  at least :data:`SIDE_BAR`. These gates pass because the interval over-covers there: the pilot reads
  coverage 0.986 to 1.000 and SE ratios of 1.10 to 1.19, on 1.8 to 6.1 median degrees of freedom. At
  the expected counts an interval that covered exactly 0.95 would pass each gate with probability 0.05
  to 0.17. The report gives the upper end and the SE ratio of each side, and the same readings at
  counts in :data:`REPORTED_SIDES`.
- **mutations** (:data:`MUTATIONS`), each must show its failure: ``bare`` fails the near-floor
  band and the stratum (``bare_stratum``), each in at least one group; ``att_weight`` (``mix6_noid`` ATT)
  reads a mutated coverage whose 99% lower end is under :data:`COVERAGE_BAR` on the fits it newly
  supports, at least :data:`NEWLY_SUPPORTED_MIN` of them; ``wrong_arm`` lowers ``L0.02_id`` EY1's
  labelled share by at least :data:`WRONG_ARM_SHARE_DROP`; ``weights_ignored`` on ``C4`` EY1 lowers
  the labelled share by at least :data:`C4_SHARE_DROP` with a median width ratio (shipped over
  mutated) of at least :data:`C4_WIDTH_RATIO`; M1 (:func:`calibration_control`, on
  ``scale_L0.0065_noid``'s first ``R`` draws) narrows the interval to at most
  :data:`CONTROL_WIDTH_BAR` of the shipped width on EY1 and the ATE, and is a carried cell, so its
  reading is known; ``uncal_scale`` (:func:`uncal_reading`) makes the same reading of ``uncal`` on the
  clustered ``scale_L0.0065_id``; ``no_count_floor`` fails the label check on every estimand of
  ``ct_equal100``; ``no_correction``, the interval without the clustered factor and degrees of freedom,
  fails the side gate under the count floor in every group. The stratum gate sees the correction and
  the calibration removed together and neither one alone.
- **reported witnesses** (:func:`_witnesses`, never gated): ``factor``, the near-floor band under the
  uncorrected interval and its median width multiplier; ``uncal`` on the stratum, which the pilot reads
  at 0.940 against a bar of 0.935, so it cannot be counted there (``uncal_scale`` counts it); M2 and M3 (level sets fitted on shuffled
  ranks, and against ``1(A != a)``); the null (the correct parametric propensity) against
  :data:`NULL_BAND`.

**Why the share bar leaves out** ``ct_equal100``. There the treatment is assigned by cluster, and the
*fitted* propensity puts more than half of an arm's weight on one cluster in about 3% of the ATE fits
and 6% of the ATT fits. The label says so, and it is true of each of those fits. It does not say that
the interval fails, and the ``sides`` gates read that interval. So on this law two gates replace the
bar: the label is exact, fit by fit, and its share is the one the propensity route gives.

**Reported**: every other reading, the sensitivities ``hc2`` and ``row_factor``, D6's stratum rules
(``d6_stratum``), D7's twelve-cell ATT pool (``att_reported``), the fits that the count floor alone
labels and the widths next to it (``count_floor``), and rule 4'. Rule 4' reads every cell-estimand,
whole and per band, and every pooled band, in one Holm family at 0.05: a reading whose one-sided
binomial test against :data:`RULE4_NULL` rejects and whose point coverage is under
:data:`COVERAGE_BAR` is filed. Filing is reporting; it gates nothing.

**Not claimed.** Any clustered band of fewer than 200 fits. The ATT and the ATC with ``c_lab`` under
``F_att = 24`` are labelled, and the ATT families of :data:`ATT_FILED`, the steep-tail families
``S0.01_4`` and ``SATT0.01_3`` (X151-F16) and the floor cells ``L0.01_id`` and ``L0.01_noid``
(X151-F17) are reported, not claimed. The coverage cells gate no SE ratio.

**Family.** :func:`forecasts` gives the pass probability of every gate that reads a rerun cell, under
the Jeffreys predictive from the row's pilot (its own seeds; 1,200 to 3,600 fits a cell and 12,000 on
``ct_equal100``):
a coverage clause by the beta-binomial at the run's expected supported count ``R * share``, an SE-ratio
clause by the normal predictive, a band at the summed expected count of its rerun members beside the
committed counts of its carried ones. The gates that read carried cells alone passed in revision F18
and cannot move. A mutation that fires in either of two groups takes the larger single power, because
the groups share fits. :func:`family` multiplies the forecasts: predictive 0.710, against
:data:`FAMILY_BAR`. One gate holds it under the bar: rule 3' (a) on the ATT forecasts 0.724, because
the two laws' expected share is 0.9903 against a bar of 0.99. Every other forecast is at least 0.99, and
no size of run would settle this one, so it stands as stated. A red there alone, with the label gate
green, says that a little over 1% of the ATT fits of ``iid_equal100`` carry a true label. It is still
a red, and the study's verdict is then FAIL. Readings of one cell share fits, so the product understates the family.

**Seeds.** Replicate ``r`` of cell ``c`` spawns two children of
``SeedSequence([crc32(prefix + "|" + c), r])`` (:func:`replicate_seeds`): the draw's
generator and the fit's ``random_state``. The prefix is :data:`RERUN_PREFIX` on a rerun cell and
:data:`SEED_PREFIX` on a carried one. A ``--smoke`` run and one unit test fit a few of the same
seeds, and read no coverage. The bootstrap of each reading draws from
``crc32("sparse-arm-support-boot|<cell>|<est>")``.

**Checkpoints.** ``run`` writes each unit of the cell's :attr:`Cell.unit` replicates atomically to
``<output>/<head12>/<cell>/<a>-<b>.npz`` and skips units whose file exists. The run guard refuses
a dirty tree and partial selections; ``--smoke`` permits both, under ``smoke-<head12>``.
``summarize`` refuses units from more than one HEAD, another seed prefix or other pins, and
incomplete cells unless ``--allow-partial``.

**Cost.** :data:`COST` holds the CPU seconds per replicate by kind, probe included. The rerun is about
5 core-hours, and ``carry`` about 4, of which 3.2 are the default learners'.

.. code-block:: bash

    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    python -m tests.studies.sparse_arm_support run --output <dir> --jobs 4
    python -m tests.studies.sparse_arm_support status --output <dir>
    python -m tests.studies.sparse_arm_support carry --carried <F18 units> --output <proof> --jobs 4
    python -m tests.studies.sparse_arm_support summarize --output <dir> --carried <F18 units> \\
      --carry <proof> --json <file>
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import subprocess
import sys
import time
import zlib
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any, Final

import numpy as np
from scipy import stats

from cleverly.exceptions import DataError
from cleverly.utils.quantiles import beta_quantile
from tests.studies import sparse_arm_support_laws as laws
from tests.studies.clustered_arm_reference import expected_label

STUDY: Final[str] = "sparse-arm-support"
#: D5's and D6's truths and readings (module docstring).
INPUTS: Final[Path] = Path(__file__).with_name("sparse_arm_support_inputs.json")
#: The replicate seed stream's prefix; no other study hashes it.
SEED_PREFIX: Final[str] = STUDY
#: The prefix of the cells that revision X313 reruns (:data:`RERUN`).
RERUN_PREFIX: Final[str] = "sparse-arm-support-x313"
#: The prefix of the fits behind the expected label share of ``ct_equal100`` (:func:`share_unit`).
SHARE_PREFIX: Final[str] = "sparse-arm-support-x313-share"
#: The bootstrap stream's prefix.
BOOT_PREFIX: Final[str] = "sparse-arm-support-boot"
#: Bootstrap resamples of each SE-ratio interval.
B: Final[int] = 2000
#: The two-sided level of every interval a reading reads.
CONFIDENCE: Final[float] = 0.99
#: Every ``R`` is a multiple of this (the sizing step).
R_STEP: Final[int] = 400
#: A cell with more errored replicates than this share is flagged for diagnosis.
ERROR_FLAG: Final[float] = 0.005

COVERAGE_BAR: Final[float] = 0.92
RATIO_BAR: Final[float] = 0.92
STRATUM_BAR: Final[float] = 0.935
RULE3_SHARE: Final[float] = 0.99
RULE3_MEDIAN: Final[float] = 1.02
RULE3_P90: Final[float] = 1.06
C4_SHARE_DROP: Final[float] = 0.25
C4_WIDTH_RATIO: Final[float] = 1.05
#: ``wrong_arm`` (revision F18, a wiring witness): the least drop in ``L0.02_id`` EY1's labelled
#: share when the arm mean reads the other arm's count. Filed beside the development read (0.177:
#: 0.178 shipped, 0.002 mutated; declared departure D-8). Half the held labelled share's 99%
#: Jeffreys lower end (128 of 600: 0.173) is 0.086; the filed bar is above it and is kept.
WRONG_ARM_SHARE_DROP: Final[float] = 0.10
#: The counted calibration control M1 on the scale law (F18 plan step 7, re-specified at step 6,
#: declared departure D-9): it refits the first ``R`` draws of ``scale_L0.0065_noid`` without the
#: calibrated variance and fires when, on EY1 and on the ATE, its mean half width over the shipped
#: fits' on the same draws is at most this bar (set before the paired development read; the bar
#: and the read share one commit). That read, 300 draws: M1 0.834 and 0.840 (bootstrap SD 0.004).
#: The reported witnesses M2 and M3 read the same ratio against the same bar (design review 1,
#: M-3): 0.931 and 0.933, 0.942 and 0.943.
CONTROL_WIDTH_BAR: Final[float] = 0.95
#: The null witness (the correct parametric propensity, reported; design review 1, M-4): F18
#: plan step 7's band, filed before any read, which the SE ratio's point and its 99% interval
#: are reported against.
NULL_BAND: Final[tuple[float, float]] = (0.95, 1.10)
#: Each gate that reads a rerun cell passes with at least this predictive probability at the
#: registered ``R``, or is stated with its reason (:func:`forecasts`).
SIZING_TARGET: Final[float] = 0.95
#: Rule 4''s familywise level and its null (plan section 7, E4: point under 0.92, Holm at 0.05
#: against 0.95).
RULE4_ALPHA: Final[float] = 0.05
RULE4_NULL: Final[float] = 0.95
#: D6's stratum rules, reported here (plan rev 5.2 reports the stratum; D6 gated it): per cell,
#: Holm at :data:`D6_CELL_ALPHA` against :data:`STRATUM_BAR` on at least :data:`D6_CELL_MIN`
#: fits; pooled, a one-sided test against :data:`RULE4_NULL`, Holm at :data:`RULE4_ALPHA` over the
#: two groups.
D6_CELL_ALPHA: Final[float] = 0.01
D6_CELL_MIN: Final[int] = 200
#: The ATT pooled reading (:data:`ATT_POOL`, D7's rule 2'): its familywise level, the fewest fits
#: a band stands alone with (a smaller band merges with its neighbour) and its null. The null is
#: Eric's choice of 2026-12-10 (the E4 amendment, D7 declaration "Rules"): the E4 pooled bar of
#: 0.95 read as non-inferiority within a margin of 0.005. The band's 99% Clopper-Pearson lower
#: end must also reach :data:`COVERAGE_BAR`.
ATT_POOL_ALPHA: Final[float] = 0.01
ATT_POOL_MIN: Final[int] = 1000
ATT_POOL_NULL: Final[float] = 0.945
#: Rule 1' on the ATT gates' cells (D7's per-cell rule): each band of at least
#: :data:`ATT_RULE1_MIN` supported fits tests its coverage against :data:`ATT_RULE1_NULL`, one
#: Holm family at :data:`ATT_RULE1_ALPHA` over every band of every cell.
ATT_RULE1_NULL: Final[float] = 0.935
ATT_RULE1_ALPHA: Final[float] = 0.01
ATT_RULE1_MIN: Final[int] = 200
#: The fewest fits ``wrong_arm`` or ``att_weight`` must newly support before its coverage is read.
NEWLY_SUPPORTED_MIN: Final[int] = 200
FAMILY_BAR: Final[float] = 0.95
MIN_POWER: Final[float] = 0.90
#: The smallest expected supported count of a primary reading (calibration and coverage).
MIN_SUPPORTED: Final[int] = 1000

#: The library constants the study registers.
PINS: Final[dict[str, float | bool]] = {
    "ARM_LEVERAGE_ALLOWANCE": 0.0,
    "ARM_SUPPORT_FLOOR": 20.0,
    "ARM_SUPPORT_FLOOR_IN_SAMPLE": 160.0,
    "ATT_ARM_FLOOR": 24.0,
    "ARM_LEVERAGE_COUNT_FLOOR": 2.0,
    "ARM_LEVERAGE_EXACT": True,
}
#: The scope of the degrees-of-freedom cap, checked beside :data:`PINS`.
DF_CAP_SCOPE: Final[str] = "weighted"
#: The commit whose units the cells outside :data:`RERUN` carry forward, and the pins those units
#: recorded. The last three name a clustered term that was 0 and no longer exists.
CARRIED_HEAD: Final[str] = "0d99f0708cb29cd344fc5cd0d58c24dec888008a"
CARRIED_PINS: Final[dict[str, float | bool]] = {
    "ARM_LEVERAGE_ALLOWANCE": 0.0,
    "ARM_SUPPORT_FLOOR": 20.0,
    "ARM_SUPPORT_FLOOR_IN_SAMPLE": 160.0,
    "ATT_ARM_FLOOR": 24.0,
    "CLUSTER_ARM_ALLOWANCE": 0.0,
    "CLUSTER_ARM_TRANSFER": False,
    "CLUSTER_ARM_LABEL": False,
}
#: The replicates of each carried cell that ``carry`` refits, and the largest difference allowed.
CARRY_REPS: Final[int] = 20
CARRY_TOLERANCE: Final[float] = 1e-9
#: The bar on each side of the count floor on ``ct_equal100`` (:data:`SIDES`).
SIDE_BAR: Final[float] = 0.935
#: The fits whose labels alone are read (:func:`share_unit`): ``ct_equal100``'s give its expected
#: share, ``iid_equal100``'s the forecast of rule 3' (a).
SHARE_FITS: Final[dict[str, int]] = {"ct_equal100": 40_000, "iid_equal100": 20_000}
#: The confidence of the interval of the difference that the observed share must agree within.
SHARE_CONFIDENCE: Final[float] = 0.999

#: CPU seconds per replicate by kind, probe included: the mean of the smoke's replicates, one
#: core, ``OMP_NUM_THREADS=1``, weighted by each cell's ``R`` (2026-12-10 smoke, four
#: replicates a core cell and one SuperLearner fit, 4-core development container). Of the kinds
#: revision F18 adds (:data:`COST_UNMEASURED`), ``drtmle`` (4.2 s) is one development replicate
#: on the same container and ``att3`` (0.72 s) the step 5c runners' held mean for ``A3_ATT``
#: (X151-F5 0.2.12 ``pilots-brief.md``); the n = 32,000 cell is scaled at four times ``scale``
#: and the default learner at n = 8,000 at four times ``sl`` (F18 probe P04's arm a10 measured
#: 296 s of wall time a fit on the same law, threading unrecorded). The step 7 smoke measures
#: every kind before the shards are fixed.
COST: Final[dict[str, float]] = {
    "cf": 0.17,
    "is": 0.14,
    "sl": 114.0,
    "scale": 0.45,
    "scale32": 1.8,
    "sl_scale": 456.0,
    "drtmle": 4.2,
    "att3": 0.72,
}
COST_UNMEASURED: Final[frozenset[str]] = frozenset({"scale32", "sl_scale", "drtmle", "att3"})
#: Replicates per checkpoint unit by kind.
UNITS: Final[dict[str, int]] = {
    "cf": 200,
    "is": 200,
    "sl": 10,
    "scale": 100,
    "scale32": 100,
    "sl_scale": 10,
    "drtmle": 100,
    "att3": 200,
}
#: The run blocks: ``sl`` holds the default-learner cells, ``core`` every other.
BLOCKS: Final[tuple[str, ...]] = ("core", "sl")
#: The calibration mutations a control cell fits under (:func:`calibration_control`): ``M1`` the
#: identity calibration (the variance at the raw propensity), ``M2`` the ranks of the fitted
#: propensity shuffled before the level sets are formed, ``M3`` the level sets calibrated against
#: ``1(A != a)``.
CONTROLS: Final[tuple[str, ...]] = ("M1", "M2", "M3")

ID3: Final[tuple[str, ...]] = ("ate", "ey1", "ey0")
ATT4: Final[tuple[str, ...]] = ("ate", "ey1", "ey0", "att")
W3: Final[tuple[str, ...]] = ("ey0", "ey1", "ate")
A3E: Final[tuple[str, ...]] = (
    "ey[0.0]",
    "ey[1.0]",
    "ey[2.0]",
    "ate[1.0 vs 0.0]",
    "ate[2.0 vs 0.0]",
)


@dataclass(frozen=True)
class Cell:
    """One registered cell.

    Parameters
    ----------
    name : str
        D5's cell name, or the study's for ``C4``, ``SL_*`` and ``scale_*``.
    law : dict
        The law :mod:`tests.studies.sparse_arm_support_laws` draws.
    estimands : tuple of str
        The estimands one fit reports.
    R : int
        Registered replicates.
    gated : bool
        Whether a gate reads the cell (rule 3''s reported cells excepted).
    cross_fit : bool
        Cross-fitted (floor ``F``) or in sample (``F_is``).
    clustered : bool
        Whether the fit passes the cluster column as ``id``.
    learner : str
        ``c1`` (D2's learners) or ``default``.
    kind : str
        The cost and unit kind, a key of :data:`COST`.
    modifier : str
        The fit's modifier, one of :data:`~tests.studies.sparse_arm_support_laws.MODIFIERS`.
    control : str
        A calibration mutation of :data:`CONTROLS` the cell fits under, or ``""``.
    pair : str
        The cell whose draws (seed stream) a control refits, so its reading is paired with that
        cell's; ``""`` for the cell's own stream.
    """

    name: str
    law: dict[str, Any] = field(hash=False, compare=False)
    estimands: tuple[str, ...]
    R: int
    gated: bool
    cross_fit: bool = True
    clustered: bool = False
    learner: str = "c1"
    kind: str = "cf"
    modifier: str = "none"
    control: str = ""
    pair: str = ""

    @property
    def unit(self) -> int:
        """Replicates per checkpoint unit."""
        return UNITS[self.kind]

    def floor(self, est: str) -> float:
        """The floor ``est``'s label count is read against, as ``estimand_floor`` reads it.

        ``F`` cross-fitted and ``F_is`` in sample; an ATT or ATC reads the larger of that and
        ``F_att`` (``ATT_ARM_FLOOR``), so a cross-fitted one reads ``F_att`` and an in-sample one
        keeps ``F_is``.
        """
        key = "ARM_SUPPORT_FLOOR" if self.cross_fit else "ARM_SUPPORT_FLOOR_IN_SAMPLE"
        floor = float(PINS[key])
        if est.split("[", 1)[0] in ("att", "atc"):
            return max(floor, float(PINS["ATT_ARM_FLOOR"]))
        return floor

    @property
    def block(self) -> str:
        """The run block."""
        return "sl" if self.kind in ("sl", "sl_scale") else "core"


def _mix(k: int, hi: float, lo: float, **extra: Any) -> dict[str, Any]:
    return {"type": "mix", "k": k, "hi": hi, "lo": lo} | extra


def _smooth(gmin: float, b: float, mirror: bool) -> dict[str, Any]:
    return {"type": "smooth", "gmin": gmin, "b": b, "mirror": mirror}


def _weighted(lo: float, sig: float, fac: float) -> dict[str, Any]:
    return {"type": "weighted", "k": 30, "hi": 0.9, "lo": lo, "sig": sig, "fac": fac}


def _arm3(p_low: float) -> dict[str, Any]:
    return {"type": "arm3", "k": 30, "p_low": p_low, "p_high": 0.2, "shift": 0.3}


IID: Final[dict[str, Any]] = {"type": "d2", "d2": "iid_equal100"}
CT: Final[dict[str, Any]] = {"type": "d2", "d2": "ct_equal100"}
R_REPORTED: Final[int] = 2000
#: ``ct_equal100``'s replicates: the gates on each side of the count floor read about 3% of them.
CT_R: Final[int] = 12_000
#: The scale law (plan rev 4.1; F18 step 7's added cells read it): n = 8,000 on 400 clusters
#: of 20, 120 high clusters at 0.9 and the rest at 0.0065.
SCALE: Final[dict[str, Any]] = _mix(120, 0.9, 0.0065, J=400, M=20)
#: A3_ATT's estimands: the ATT of each arm against arm 0.
A3_ATT: Final[tuple[str, ...]] = ("att[1.0 vs 0.0]", "att[2.0 vs 0.0]")
EY1_ATE: Final[tuple[str, ...]] = ("ate", "ey1")
#: What the registered run still waits on, each with its reason: ``run`` refuses a registered
#: run while any is pending.
PENDING: Final[dict[str, str]] = {}


def _cells() -> tuple[Cell, ...]:
    g, r = True, False
    out = [
        # gated, cross-fitted
        Cell("L0.02_id", _mix(30, 0.9, 0.02), ID3, 10400, g, clustered=True),
        Cell("L0.02_noid", _mix(30, 0.9, 0.02), ATT4, 6000, g),
        Cell("L0.03_id", _mix(30, 0.9, 0.03), ID3, 4000, g, clustered=True),
        Cell("L0.04_id", _mix(30, 0.9, 0.04), ID3, 4000, g, clustered=True),
        Cell("L0.12_id", _mix(30, 0.9, 0.12), ID3, 4000, g, clustered=True),
        Cell("iid_equal100", IID, ATT4, 20_000, g, clustered=True),
        Cell("SATT0.02_3", _smooth(0.02, 3, True), ATT4, 9200, g),
        Cell("ATT30_0.8_noid", _mix(30, 0.8, 0.02), ATT4, 4000, g),
        Cell("ATT30_0.6_noid", _mix(30, 0.6, 0.02), ATT4, 4000, g),
        Cell("ATT30_0.9_noid", _mix(30, 0.9, 0.02), ATT4, 6000, g),
        Cell("ATT30_0.7_id", _mix(30, 0.7, 0.02), ID3, 4400, g, clustered=True),
        Cell("ATT30_0.8_id", _mix(30, 0.8, 0.02), ID3, 4400, g, clustered=True),
        Cell("ATT30_0.85_id", _mix(30, 0.85, 0.02), ID3, 9600, g, clustered=True),
        # gated through the ATT gates alone (E1: D7's gated cells less the filed families, at
        # D7's R)
        Cell("L0.01_noid", _mix(30, 0.9, 0.01), ATT4, 2400, g),
        Cell("L0.03_noid", _mix(30, 0.9, 0.03), ATT4, 2400, g),
        Cell("ATT15_0.85_noid", _mix(15, 0.85, 0.02), ATT4, 4800, g),
        Cell("ATT15_0.8_noid", _mix(15, 0.8, 0.02), ATT4, 4800, g),
        Cell("SATT0.03_3", _smooth(0.03, 3, True), ATT4, 2400, g),
        # reported at D7's R: the ATT families D7's rule 4' filed (X151-F15, F16; ATT_FILED), read
        # in D7's twelve-cell pool (ATT_POOL_D7)
        Cell("mix6_noid", _mix(6, 0.9, 0.02), ATT4, 3600, r),
        Cell("ATT6_0.9_noid", _mix(6, 0.9, 0.02), ATT4, 3600, r),
        Cell("SATT0.015_3", _smooth(0.015, 3, True), ATT4, 2400, r),
        Cell("SATT0.02_4", _smooth(0.02, 4, True), ATT4, 6000, r),
        # gated, in sample
        Cell("A3", _arm3(0.03), A3E, 8800, g, cross_fit=False, kind="is"),
        Cell("A3_0.12", _arm3(0.12), A3E, 9200, g, cross_fit=False, kind="is"),
        Cell("IS_S0.03_3", _smooth(0.03, 3, False), ATT4, 8800, g, cross_fit=False, kind="is"),
        Cell("IS_iid_equal100_noid", IID, ATT4, 7600, g, cross_fit=False, kind="is"),
        # reported, cross-fitted
        Cell("L0.01_id", _mix(30, 0.9, 0.01), ID3, R_REPORTED, r, clustered=True),
        # ct_equal100 gates through SIDES and the label; iid_equal100_noid through rule 3', at twice
        # the reported R (Eric 2026-12-16)
        Cell("ct_equal100", CT, ATT4, CT_R, r, clustered=True),
        Cell("iid_equal100_noid", IID, ATT4, 2 * R_REPORTED, r),
        Cell("C4", _weighted(0.05, 0.7, 3.0), W3, R_REPORTED, r),
        Cell("S0.01_4", _smooth(0.01, 4, False), ATT4, R_REPORTED, r),
        Cell("SATT0.01_3", _smooth(0.01, 3, True), ATT4, R_REPORTED, r),
        # reported, in sample
        Cell("W", _weighted(0.05, 0.5, 1.5), W3, R_REPORTED, r, cross_fit=False, kind="is"),
        Cell("W0.02", _weighted(0.02, 0.5, 1.5), W3, R_REPORTED, r, cross_fit=False, kind="is"),
        Cell("W0.16", _weighted(0.16, 0.5, 1.5), W3, R_REPORTED, r, cross_fit=False, kind="is"),
        Cell("IS_L0.02_noid", _mix(30, 0.9, 0.02), ATT4, R_REPORTED, r, cross_fit=False, kind="is"),
        # reported, default learner and scale
        Cell(
            "SL_L0.02_noid",
            _mix(30, 0.9, 0.02),
            ("ate", "ey1"),
            R_REPORTED,
            r,
            learner="default",
            kind="sl",
        ),
    ]
    # revision F18 (F18 plan step 7): gated, R sized by the fresh pilots' read
    sc = "scale"
    out += [
        Cell("scale_L0.0065_noid", SCALE, ID3, 2000, g, kind=sc),
        Cell("scale_L0.0065_id", SCALE, ID3, 6000, g, clustered=True, kind=sc),
        Cell("scale_rigidQ", SCALE, ID3, 2000, g, kind=sc, modifier="rigid_q"),
        Cell("scale_noise30", SCALE | {"noise": 30}, ID3, 2000, g, kind=sc),
        Cell("ladder_n4000", _mix(60, 0.9, 0.013, J=200, M=20), ID3, 2000, g, kind=sc),
    ]
    # revision F18, reported: scale_IS (card O-3, F_is 160), A3_ATT (Eric 2026-12-21: its ATT
    # contrasts read a 3% SE shortfall), and the reported rows of step 7's table; R 500 and 300
    # round to 400 (R_STEP), and DRTMLE_scale's 500 up to 800 (design review 1, m-5)
    out += [
        Cell("scale_IS", SCALE, ID3, R_REPORTED, r, cross_fit=False, kind=sc),
        Cell("A3_ATT", _arm3(0.03), A3_ATT, R_REPORTED, r, cross_fit=False, kind="att3"),
        Cell("SL_scale", SCALE, EY1_ATE, 400, r, learner="default", kind="sl_scale"),
        Cell("scale_n32000", _mix(480, 0.9, 0.00323, J=1600, M=20), ID3, 400, r, kind="scale32"),
        Cell("DRTMLE_scale", SCALE, EY1_ATE, 800, r, kind="drtmle", modifier="drtmle"),
    ]
    # revision F18's calibration controls, each on scale_L0.0065_noid's first R draws: M1 counted
    # (MUTATIONS), M2, M3 and the null reported witnesses (design review 1, M-3 and M-4); R 500
    # rounds to 400, and the null reads 2,400 so its 99% interval sits inside its band
    base = "scale_L0.0065_noid"
    out += [
        Cell("M1_identity", SCALE, EY1_ATE, 2000, r, kind=sc, control="M1", pair=base),
        Cell("M2_shuffled", SCALE, EY1_ATE, 400, r, kind=sc, control="M2", pair=base),
        Cell("M3_complement", SCALE, EY1_ATE, 400, r, kind=sc, control="M3", pair=base),
        Cell("null_v_only", SCALE, EY1_ATE, 2400, r, kind=sc, modifier="v_only", pair=base),
    ]
    return tuple(out)


CELLS: Final[tuple[Cell, ...]] = _cells()
BY_NAME: Final[dict[str, Cell]] = {cell.name: cell for cell in CELLS}
#: The cells revision X313 reruns on fresh seeds: every clustered cell, whose interval changed, and
#: ``DRTMLE_scale``, which revision F18 ran before ``DRTMLE`` read its own propensity. The rest hold
#: no clusters and carry their F18 units forward.
RERUN: Final[tuple[str, ...]] = (*(c.name for c in CELLS if c.clustered), "DRTMLE_scale")

Reading = tuple[str, str]

#: The calibration readings: coverage and SE ratio.
CALIBRATION: Final[tuple[Reading, ...]] = (
    ("L0.02_id", "ate"),
    ("L0.02_id", "ey1"),
    ("L0.02_id", "ey0"),
    ("L0.04_id", "ate"),
    ("L0.12_id", "ate"),
    ("L0.12_id", "ey0"),
    ("iid_equal100", "ate"),
    ("iid_equal100", "ey1"),
    ("iid_equal100", "ey0"),
    ("SATT0.02_3", "att"),
    ("ATT30_0.8_noid", "att"),
    ("ATT30_0.6_noid", "att"),
    # revision F18 (F18 plan step 7, on the registered lower-end reading: X151-F5 plan 6.1)
    *((c, e) for c in ("scale_L0.0065_noid", "scale_L0.0065_id") for e in ("ey1", "ate")),
    *((c, e) for c in ("scale_rigidQ", "scale_noise30", "ladder_n4000") for e in ("ey1", "ate")),
)
#: The coverage readings: the near-floor no-id ladder, the ATT control and every in-sample
#: reading whose development share with ``c_lab >= F_is`` exceeds one half.
COVERAGE: Final[tuple[Reading, ...]] = (
    ("L0.02_noid", "ate"),
    ("L0.02_noid", "ey1"),
    ("ATT30_0.9_noid", "att"),
    ("A3", "ate[1.0 vs 0.0]"),
    ("A3", "ey[0.0]"),
    ("A3", "ey[1.0]"),
    ("A3_0.12", "ate[1.0 vs 0.0]"),
    ("A3_0.12", "ate[2.0 vs 0.0]"),
    ("A3_0.12", "ey[0.0]"),
    ("A3_0.12", "ey[1.0]"),
    ("A3_0.12", "ey[2.0]"),
    ("IS_S0.03_3", "att"),
    ("IS_S0.03_3", "ey0"),
    ("IS_iid_equal100_noid", "ate"),
    ("IS_iid_equal100_noid", "att"),
    ("IS_iid_equal100_noid", "ey0"),
    ("IS_iid_equal100_noid", "ey1"),
)
STRATUM_CELLS: Final[tuple[str, ...]] = (
    "L0.02_id",
    "L0.03_id",
    "L0.04_id",
    "L0.12_id",
    "iid_equal100",
    "ATT30_0.7_id",
    "ATT30_0.8_id",
    "ATT30_0.85_id",
)


@dataclass(frozen=True)
class Band:
    """A pooled coverage band.

    Parameters
    ----------
    name : str
        ``boundary``, ``near-floor`` or ``stratum``.
    members : dict
        Group (``con``, ``arm``) to its readings.
    count : str
        The count the band reads, ``c_lab`` or ``c_fac``.
    lo, hi : float
        The band ``[lo F, hi F)`` of ``count``.
    bar : float
        The coverage lower end's bar.
    n_key, x_key : str
        The development reading's supported and covered counts in the band.
    """

    name: str
    members: dict[str, tuple[Reading, ...]]
    count: str
    lo: float
    hi: float
    bar: float
    n_key: str
    x_key: str

    def mask(self, z: dict[str, np.ndarray], floor: float) -> np.ndarray:
        """The replicates of one reading in the band (supported or not)."""
        c = z[self.count]
        with np.errstate(invalid="ignore"):
            return (c >= self.lo * floor) & (c < self.hi * floor)


BANDS: Final[tuple[Band, ...]] = (
    Band(
        "boundary",
        {
            "con": (("L0.02_id", "ate"), ("L0.02_noid", "ate")),
            "arm": (("L0.02_id", "ey1"), ("L0.02_noid", "ey1")),
        },
        "c_lab",
        1.0,
        2.0,
        COVERAGE_BAR,
        "nb1",
        "xb1",
    ),
    Band(
        "near-floor",
        {
            "con": tuple(
                (c, "ate")
                for c in ("L0.02_id", "L0.04_id", "L0.12_id", "iid_equal100", "L0.02_noid")
            ),
            "arm": (
                ("L0.02_id", "ey1"),
                ("L0.02_id", "ey0"),
                ("L0.12_id", "ey0"),
                ("iid_equal100", "ey1"),
                ("iid_equal100", "ey0"),
                ("L0.02_noid", "ey1"),
            ),
        },
        "c_lab",
        1.0,
        4.0 / 3.0,
        COVERAGE_BAR,
        "nnf",
        "xnf",
    ),
    Band(
        "stratum",
        {
            "con": tuple((c, "ate") for c in STRATUM_CELLS),
            "arm": tuple((c, e) for c in STRATUM_CELLS for e in ("ey1", "ey0")),
        },
        "c_fac",
        -math.inf,
        1.0,
        STRATUM_BAR,
        "ncf",
        "xcf",
    ),
)
BAND_BY_NAME: Final[dict[str, Band]] = {band.name: band for band in BANDS}
#: The control cell each calibration control reads: ``M1`` is counted (:data:`MUTATIONS`), the
#: rest are reported witnesses (:data:`REPORTED_CONTROLS`).
CONTROL_CELLS: Final[dict[str, str]] = {
    "M1": "M1_identity",
    "M2": "M2_shuffled",
    "M3": "M3_complement",
    "null": "null_v_only",
}
#: The calibration controls read and reported, never counted (design review 1, M-3 and M-4):
#: ``M2`` and ``M3`` change only the level-set partition, which ``level_rescaled`` then rescales
#: on the true indicator, and the null's SE-ratio point cannot carry a counted verdict.
REPORTED_CONTROLS: Final[tuple[str, ...]] = ("M2", "M3", "null")
#: The two sides of the count floor on ``ct_equal100``, as ranges ``[lo, hi)`` of ``c_fac``.
SIDES: Final[tuple[tuple[str, float, float], ...]] = (("below", 1.0, 2.0), ("above", 2.0, 3.0))
#: The ranges of ``c_fac`` above the gated ones, reported.
REPORTED_SIDES: Final[tuple[tuple[str, float, float], ...]] = (
    ("[3, 5)", 3.0, 5.0),
    ("[5, 8)", 5.0, 8.0),
)
#: The estimands each side pools.
SIDE_GROUPS: Final[dict[str, tuple[str, ...]]] = {
    "con": ("ate",),
    "arm": ("ey1", "ey0"),
    "att": ("att",),
}
#: Rule 3''s cells: (a) reads the first two, (b) the no-id control, (c) ``ct_equal100``.
RULE3_CELLS: Final[tuple[str, ...]] = ("iid_equal100", "iid_equal100_noid", "ct_equal100")
RULE3A_CELLS: Final[tuple[str, ...]] = RULE3_CELLS[:2]

#: The ATT gates' cells (E1, Eric 2026-12-16): D7's gated cells less the families D7's rule 4'
#: filed (:data:`ATT_FILED`), each read on its first ``N`` replicates, ``N`` D7's ``R`` for the
#: cell, so the pool weights the laws as D7 did: ``SATT0.02_3``, ``SATT0.03_3``,
#: ``ATT30_0.9_noid``, ``ATT15_0.85_noid``, ``ATT15_0.8_noid``, ``L0.01_noid``, ``L0.02_noid`` and
#: ``L0.03_noid``. Not members: the filed families, ``SATT0.01_3`` and ``S0.01_4`` (X151-F16), the
#: clustered ATT (``iid_equal100``, ``ct_equal100``), the in-sample ATT and the ATT cells D7 did
#: not gate (``ATT30_0.8_noid``, ``ATT30_0.6_noid``, ``iid_equal100_noid``).
ATT_POOL: Final[dict[str, int]] = {
    "SATT0.02_3": 2400,
    "SATT0.03_3": 2400,
    "ATT30_0.9_noid": 2400,
    "ATT15_0.85_noid": 4800,
    "ATT15_0.8_noid": 4800,
    "L0.01_noid": 2400,
    "L0.02_noid": 2400,
    "L0.03_noid": 2400,
}
#: The ATT families D7's rule 4' filed at ``F_att = 24`` (X151-F15: the k=6 mixture, whose two
#: cells share one law; X151-F16: the steep-tail mirror), reported here and not claimed.
ATT_FILED: Final[dict[str, int]] = {
    "mix6_noid": 3600,
    "ATT6_0.9_noid": 3600,
    "SATT0.015_3": 2400,
    "SATT0.02_4": 6000,
}
#: D7's whole twelve-cell pool, read and reported, never gated.
ATT_POOL_D7: Final[dict[str, int]] = ATT_POOL | ATT_FILED
#: The ATT pool's bands, ``[lo F_att, hi F_att)`` of ``c_lab``, lowest first.
ATT_POOL_BANDS: Final[tuple[tuple[float, float], ...]] = ((1.0, 2.0), (2.0, math.inf))
#: Rule 1''s bands per cell, D7's names, ``[lo F_att, hi F_att)`` of ``c_lab``.
ATT_RULE1_BANDS: Final[tuple[tuple[str, float, float], ...]] = (
    ("[F,2F)", 1.0, 2.0),
    ("[2F,4F)", 2.0, 4.0),
    ("[4F,inf)", 4.0, math.inf),
    ("[F,4F/3)", 1.0, 4.0 / 3.0),
)

#: The replays of each fit besides the shipped one.
VARIANTS: Final[tuple[str, ...]] = (
    "wrong_arm",
    "att_weight",
    "weights_ignored",
    "hc2",
    "row_factor",
)
#: The intervals :func:`arrays` derives from the stored fields: ``uncal`` is the shipped interval
#: with its variance at the raw propensity (half width over the root of the calibration's
#: ``shift``, the factor and ``df`` as shipped); ``bare`` is the uncorrected interval at the raw
#: propensity (neither fix).
DERIVED: Final[tuple[str, ...]] = ("uncal", "bare")
#: The counted mutation controls and their witnesses; ``hc2`` and ``row_factor`` are reported,
#: as are :data:`REPORTED_CONTROLS` and the factor alone (``factor``, :func:`_witnesses`).
MUTATIONS: Final[dict[str, str]] = {
    "bare": "near-floor band, either group (the 0.2.11 interval: both fixes removed)",
    "wrong_arm": "L0.02_id/ey1 (a wiring witness: the labelled share's drop)",
    "att_weight": "mix6_noid/att",
    "bare_stratum": "stratum band, either group (the same interval)",
    "weights_ignored": "C4/ey1",
    "M1": "M1_identity, ey1 and ate (paired width ratio)",
    "no_count_floor": "ct_equal100 (the label recomputed from the propensity)",
    "no_correction": "ct_equal100 under the count floor, every group (the interval without factor or df)",
    "uncal_scale": "scale_L0.0065_id, ey1 and ate (width ratio, the variance at the raw propensity)",
}

#: The counted mutations that read a rerun cell. The others fired in revision F18.
RERUN_MUTATIONS: Final[tuple[str, ...]] = (
    "bare",
    "bare_stratum",
    "wrong_arm",
    "no_count_floor",
    "no_correction",
    "uncal_scale",
)
#: The cell and estimands of ``uncal_scale``: M1's law with clusters.
UNCAL_CELL: Final[str] = "scale_L0.0065_id"
UNCAL_ESTIMANDS: Final[tuple[str, ...]] = ("ey1", "ate")

#: Per replicate and estimand.
SCALARS: Final[tuple[str, ...]] = (
    "psi",
    "truth",
    "lo",
    "hi",
    "df",
    "lab",
    "sup",
    "raw_ic",
    "c_lab",
    "c_fac",
    "r_fac",
    "parity",
    "outranked",
    "raw_lo",
    "raw_hi",
    "shift",
)
#: Saved by the clustered cells of revision X313 alone, NaN elsewhere and on carried units: the
#: label and the smallest cluster count recomputed from the fitted propensity
#: (:func:`~tests.studies.clustered_arm_reference.expected_label`), and the sparse label of the
#: replay without the count floor.
LATER_FIELDS: Final[tuple[str, ...]] = ("expected", "expected_count", "no_count_floor_lab")
FIELDS: Final[tuple[str, ...]] = (
    SCALARS
    + tuple(f"{v}_{part}" for v in VARIANTS for part in ("lo", "hi", "lab", "sup"))
    + LATER_FIELDS
)


# ------------------------------------------------------------------------------- declaration
@cache
def inputs() -> dict[str, Any]:
    """The truths and the forecast readings (:data:`INPUTS`)."""
    with INPUTS.open() as handle:
        data: dict[str, Any] = json.load(handle)
    return data


def forecast_reading(cell: str, est: str) -> dict[str, Any]:
    """The reading one (cell, estimand)'s forecast reads; a missing one is refused.

    Revision F18 files D-F18-2's held block at the shipped constants (``inputs()["_source"]``).
    """
    key = f"{cell}/{est}"
    found = inputs()["readings"].get(key)
    if found is None:
        raise DataError(f"{INPUTS.name} records no forecast reading of {key}")
    return dict(found)


def library_pins() -> dict[str, float | bool]:
    """The library's values of :data:`PINS`, read where the rule reads them."""
    from cleverly.estimators import _arm_leverage as al

    return {
        "ARM_LEVERAGE_ALLOWANCE": float(al.ARM_LEVERAGE_ALLOWANCE),
        "ARM_SUPPORT_FLOOR": float(al.sparse_arm_floor(True)),
        "ARM_SUPPORT_FLOOR_IN_SAMPLE": float(al.sparse_arm_floor(False)),
        "ATT_ARM_FLOOR": float(al.ATT_ARM_FLOOR),  # the name estimand_floor reads
        "ARM_LEVERAGE_COUNT_FLOOR": float(al.ARM_LEVERAGE_COUNT_FLOOR),
        "ARM_LEVERAGE_EXACT": bool(al.ARM_LEVERAGE_EXACT),
    }


def check_pins() -> None:
    """Refuse a library whose constants are not :data:`PINS` and :data:`DF_CAP_SCOPE`."""
    from cleverly.estimators import _arm_leverage as al

    got = library_pins()
    if got != PINS:
        raise DataError(f"the library's sparse-arm constants {got} are not the pins {PINS}")
    if al.ARM_DF_CAP_SCOPE != DF_CAP_SCOPE:
        raise DataError(
            f"the library's df cap scope {al.ARM_DF_CAP_SCOPE!r} is not {DF_CAP_SCOPE!r}"
        )


def seed_prefix(cell: str) -> str:
    """The prefix ``cell``'s replicates hash: :data:`RERUN_PREFIX` on a rerun cell."""
    return RERUN_PREFIX if cell in RERUN else SEED_PREFIX


def seed_root(cell: str) -> int:
    """The root of ``cell``'s replicate stream."""
    return zlib.crc32(f"{seed_prefix(cell)}|{cell}".encode())


def replicate_seeds(cell: str, rep: int) -> tuple[np.random.Generator, int]:
    """Replicate ``rep``'s draw generator and fit ``random_state``, from separate children."""
    return _streams(seed_root(cell), rep)


def _streams(root: int, rep: int) -> tuple[np.random.Generator, int]:
    rng_ss, fold_ss = np.random.SeedSequence([root, rep]).spawn(2)
    random_state = int(fold_ss.generate_state(1, dtype=np.uint32)[0] % (2**31 - 1))
    return np.random.default_rng(rng_ss), random_state


def boot_seed(cell: str, est: str) -> int:
    """The bootstrap seed of one reading."""
    return zlib.crc32(f"{BOOT_PREFIX}|{cell}|{est}".encode())


def group(est: str) -> str:
    """``att``, ``arm`` (an arm mean) or ``con`` (a contrast)."""
    if est.split("[")[0] == "att":
        return "att"
    return "arm" if est.startswith("ey") else "con"


# ------------------------------------------------------------------------------------ probe
def _modules() -> tuple[Any, Any]:
    import cleverly.estimators  # noqa: F401  (the package attribute ``tmle`` is a function)

    return sys.modules["cleverly.estimators.tmle"], sys.modules["cleverly.estimators._arm_leverage"]


@contextlib.contextmanager
def constants(al: Any, **values: float | bool) -> Iterator[None]:
    """``_arm_leverage``'s module constants set to ``values`` for the block."""
    prev = {name: getattr(al, name) for name in values}
    for name, value in values.items():
        setattr(al, name, value)
    try:
        yield
    finally:
        for name, value in prev.items():
            setattr(al, name, value)


class _Unweighted:
    """A fit's data with unit sampling weights; every other attribute is the data's."""

    def __init__(self, data: Any) -> None:
        self._data = data
        self.weights = np.ones(data.n)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._data, name)


class Probe:
    """Records the library's ``arm_counts`` and ``with_arm_leverage`` calls of one fit.

    Each recorded call passes through to the library's function, so the fit is the shipped fit.
    """

    def __init__(self) -> None:
        self.tmle, self.al = _modules()
        self.arm_counts = self.al.arm_counts
        self.with_arm_leverage = self.al.with_arm_leverage
        self.count_calls: list[tuple[Any, ...]] = []
        self.calls: list[tuple[dict[str, Any], list[Any], dict[str, Any]]] = []

    def _counts(self, nuisance: Any, data: Any, config: Any, reference: float, **kw: Any) -> Any:
        # ``kw`` holds the calibrated variance propensity the counts read (X151-F18).
        self.count_calls.append((nuisance, data, config, reference, kw))
        return self.arm_counts(nuisance, data, config, reference, **kw)

    def _leverage(self, estimates: Any, counts: Any, **kw: Any) -> Any:
        self.calls.append((dict(estimates), list(counts), dict(kw)))
        return self.with_arm_leverage(estimates, counts, **kw)

    @contextlib.contextmanager
    def installed(self) -> Iterator[Probe]:
        """The probe in place of the tmle module's two names for the block."""
        self.count_calls, self.calls = [], []
        prev = self.tmle.arm_counts, self.tmle.with_arm_leverage
        self.tmle.arm_counts, self.tmle.with_arm_leverage = self._counts, self._leverage
        try:
            yield self
        finally:
            self.tmle.arm_counts, self.tmle.with_arm_leverage = prev

    def call(self) -> tuple[dict[str, Any], list[Any], dict[str, Any]]:
        """The fit's one ``with_arm_leverage`` call; refused unless there is exactly one."""
        if len(self.calls) != 1 or len(self.count_calls) != len(self.calls[0][1]):
            raise RuntimeError(
                f"expected one with_arm_leverage call over every draw's counts, got "
                f"{len(self.calls)} calls and {len(self.count_calls)} counts"
            )
        return self.calls[0]

    def replay(self, counts: Sequence[Any] | None = None, **values: float | bool) -> dict:
        """The recorded call through the library's rule, at ``counts`` and ``values``."""
        estimates, recorded, kw = self.call()
        with constants(self.al, **values):
            out: dict[str, Any] = self.with_arm_leverage(
                estimates, recorded if counts is None else counts, **kw
            )
        return out

    def recount(self, *, att_weight: bool = False, unweighted: bool = False) -> list[Any]:
        """Every draw's counts recomputed under the ATT weight or the weights mutation."""
        original = self.al._estimand_blocks

        def blocks(data: Any, propensity: Any, conditional: Any, *rest: Any) -> Any:
            missingness, column, reference, rows = rest
            mutated = np.array(conditional, dtype=float, copy=True)
            for arm, j in column.items():
                if arm != reference:
                    mutated[:, j] = 1.0  # the ATT numerator g_a: control weight 1 / g_r
            return original(data, propensity, mutated, missingness, column, reference, rows)

        out = []
        prev = self.al._estimand_blocks
        if att_weight:
            self.al._estimand_blocks = blocks
        try:
            for nuisance, data, config, reference, kw in self.count_calls:
                given = _Unweighted(data) if unweighted else data
                out.append(self.arm_counts(nuisance, given, config, reference, **kw))
        finally:
            self.al._estimand_blocks = prev
        return out


def _swap_arms(counts: Any) -> Any:
    """A draw's counts with the two arm means' counts exchanged (mutation 3)."""
    if counts is None:
        return None
    out = dict(counts)
    pairs = [("ey1", "ey0")]
    bracket = sorted(k for k in counts if k.startswith("ey["))
    if len(bracket) == 2:
        pairs.append((bracket[0], bracket[1]))
    for a, b in pairs:
        if a in counts and b in counts:
            out[a], out[b] = counts[b], counts[a]
    return out


def _with_att(counts: Any, mutated: Any) -> Any:
    """A draw's counts with every ATT key taken from ``mutated`` (mutation 4)."""
    if counts is None or mutated is None:
        return counts
    out = dict(counts)
    for key, value in mutated.items():
        if key.split("[")[0] == "att":
            out[key] = value
    return out


def _row_factor(counts: Any) -> Any:
    """A draw's counts with the row count in place of the cluster count (sensitivity 6)."""
    if counts is None:
        return None
    return {
        k: type(c)(c.row_factor_count, c.label_count, c.row_factor_count) for k, c in counts.items()
    }


def variants(probe: Probe) -> dict[str, dict[str, Any]]:
    """Every replay of the recorded call: the shipped constants and each of :data:`VARIANTS`."""
    _e, recorded, _kw = probe.call()
    att = probe.recount(att_weight=True)
    unweighted = probe.recount(unweighted=True)
    return {
        "shipped": probe.replay(),
        "wrong_arm": probe.replay([_swap_arms(c) for c in recorded]),
        "att_weight": probe.replay([_with_att(c, m) for c, m in zip(recorded, att, strict=True)]),
        "weights_ignored": probe.replay(unweighted),
        "hc2": probe.replay(ARM_LEVERAGE_ALLOWANCE=-1.0),
        "row_factor": probe.replay([_row_factor(c) for c in recorded]),
    }


def without_count_floor(probe: Probe) -> dict[str, Any]:
    """The recorded call with the library's count floor lifted: the label that it adds is gone."""
    from cleverly.estimators import _arm_leverage
    from cleverly.inference import influence

    # The factor and the hold read 1 / floor in influence; the label compares a count with the floor.
    with (
        constants(influence, ARM_LEVERAGE_COUNT_FLOOR=math.inf),
        constants(_arm_leverage, ARM_LEVERAGE_COUNT_FLOOR=0.0),
    ):
        return probe.replay()


@contextlib.contextmanager
def calibration_control(control: str, seed: int) -> Iterator[None]:
    """The fit under one of :data:`CONTROLS` (``""``: unchanged) for the block.

    ``M1`` turns the calibrated variance off (``TMLE._calibrates_variance``), so the curve reads
    the raw propensity. ``M2`` and ``M3`` replace the level-set fit
    (``_propensity_calibration.calibrate``): ``M2`` orders the rows by a random permutation of
    the fitted propensity (from ``seed``), ``M3`` fits the level sets to ``1 - 1(A = a)``.
    """
    if not control:
        yield
        return
    if control not in CONTROLS:
        raise ValueError(f"unknown control {control!r}")
    tmle, _al = _modules()
    pc = sys.modules["cleverly.estimators._propensity_calibration"]
    if control == "M1":
        prev = tmle.TMLE._calibrates_variance
        tmle.TMLE._calibrates_variance = False
        try:
            yield
        finally:
            tmle.TMLE._calibrates_variance = prev
        return
    original = getattr(pc, "calibrate")  # noqa: B009  (a module typed as ModuleType)
    rng = np.random.default_rng(seed)

    def mutated(score: Any, indicator: Any, weights: Any, k_min: int, **kw: Any) -> Any:
        if control == "M2":
            score = np.asarray(score)[rng.permutation(len(score))]
        else:
            indicator = 1.0 - np.asarray(indicator, dtype=float)
        return original(score, indicator, weights, k_min, **kw)

    setattr(pc, "calibrate", mutated)  # noqa: B010
    try:
        yield
    finally:
        setattr(pc, "calibrate", original)  # noqa: B010


# ------------------------------------------------------------------------------ one replicate
def _ci(e: Any) -> tuple[float, float]:
    from cleverly.exceptions import CapabilityError

    try:
        ci = e.ci
    except CapabilityError:  # no interval on the parameter's boundary
        return math.nan, math.nan
    return (float(ci[0]), float(ci[1])) if ci is not None else (math.nan, math.nan)


def _diff(a: Sequence[float], b: Sequence[float]) -> float:
    x, y = np.asarray(a, float), np.asarray(b, float)
    if (np.isnan(x) != np.isnan(y)).any():
        return math.inf
    both = ~np.isnan(x)
    return float(np.abs(x[both] - y[both]).max(initial=0.0))


def _status(e: Any) -> tuple[float, float]:
    """``(lab, sup)``: labelled ``sparse_arm_plugin``; supplies inference."""
    from cleverly._inference_status import SPARSE_ARM_STATUS, supplies_inference

    return float(e.inference == SPARSE_ARM_STATUS), float(supplies_inference(e.inference))


def outranks_sparse(status: str) -> bool:
    """Whether ``status`` is another label that takes precedence over ``sparse_arm_plugin``.

    The library gives a fit one status by :func:`~cleverly._inference_status.precedent_status`,
    so a fit that also reads, say, ``few_cluster_plugin`` keeps that label with the sparse rule
    applied. The safety check counts such a fit as labelled.
    """
    from cleverly._inference_status import SPARSE_ARM_STATUS, is_labelled, precedent_status

    if status == SPARSE_ARM_STATUS or not is_labelled(status):
        return False
    return bool(precedent_status((status, SPARSE_ARM_STATUS)) == status)


def _shift(e: Any) -> float:
    """The calibration's variance shift on ``e`` (calibrated over raw); NaN where none ran."""
    record = getattr(e, "propensity_calibration", None)
    return float(record.shift) if record is not None else math.nan


def aggregate(counts: Sequence[Any], name: str) -> tuple[float, float, float]:
    """``(c_lab, c_fac, r_fac)`` as the library reads them: minima over the draws."""
    per = [c[name] for c in counts if c is not None and name in c]
    if not per:
        return math.nan, math.nan, math.nan
    return (
        min(c.label_count for c in per),
        min(c.factor_count for c in per),
        min(c.row_factor_count for c in per),
    )


def one_rep(cell: Cell, rep: int, probe: Probe | None = None) -> dict[str, dict[str, float]]:
    """Fit replicate ``rep`` of ``cell`` under the probe: every field of every estimand."""
    from cleverly._inference_status import supplies_inference

    probe = probe or Probe()
    rng, random_state = replicate_seeds(cell.pair or cell.name, rep)
    d, cov = laws.draw(cell.law, rng)
    with probe.installed(), calibration_control(cell.control, random_state):
        result = laws.fit(
            cell.law,
            d,
            cov,
            estimands=cell.estimands,
            cross_fit=cell.cross_fit,
            clustered=cell.clustered,
            learner=cell.learner,
            random_state=random_state,
            modifier=cell.modifier,
        )
    estimates, recorded, _kw = probe.call()
    replays = variants(probe)
    lifted = without_count_floor(probe) if cell.clustered else None
    truth = inputs()["truths"][cell.name]
    rows = {}
    for est in cell.estimands:
        shipped, raw = result[est], estimates[est]
        lo, hi = _ci(shipped)
        lab, sup = _status(shipped)
        c_lab, c_fac, r_fac = aggregate(recorded, est)
        df = shipped.effective_df
        row = {
            "psi": float(shipped.psi),
            "truth": float(truth[est]),
            "lo": lo,
            "hi": hi,
            "df": float(df) if df is not None else math.inf,
            "lab": lab,
            "sup": sup,
            "raw_ic": float(supplies_inference(raw.inference)),
            "c_lab": float(c_lab),
            "c_fac": float(c_fac),
            "r_fac": float(r_fac),
            "parity": _diff((lo, hi), _ci(replays["shipped"][est])),
            "outranked": float(outranks_sparse(shipped.inference)),
            "shift": _shift(shipped),
        }
        row["raw_lo"], row["raw_hi"] = _ci(raw)
        for v in VARIANTS:
            e = replays[v][est]
            row[f"{v}_lo"], row[f"{v}_hi"] = _ci(e)
            row[f"{v}_lab"], row[f"{v}_sup"] = _status(e)
        row |= dict.fromkeys(LATER_FIELDS, math.nan)
        if lifted is not None:
            under_rows, under_count, count = expected_label(result, est)
            row["expected"], row["expected_count"] = float(under_rows or under_count), count
            row["no_count_floor_lab"] = _status(lifted[est])[0]
        rows[est] = row
    return rows


def unit_path(root: Path, cell: str, a: int, b: int) -> Path:
    """The checkpoint file of replicates ``[a, b)`` of ``cell`` under ``root``."""
    return root / cell / f"{a:05d}-{b:05d}.npz"


def run_unit(task: tuple[str, str, int, int, str]) -> tuple[str, int, int, float, int, str]:
    """Fit replicates ``[a, b)`` of a cell and write their checkpoint atomically."""
    root, name, a, b, meta = task
    cell = BY_NAME[name]
    path = unit_path(Path(root), name, a, b)
    if path.exists():
        return name, a, b, 0.0, 0, "skip"
    E = len(cell.estimands)
    arrays = {f: np.full((b - a, E), np.nan) for f in FIELDS}
    cpu = np.zeros(b - a)
    errors = [""] * (b - a)
    probe = Probe()
    start = time.process_time()
    for i, rep in enumerate(range(a, b)):
        t = time.process_time()
        try:
            rows = one_rep(cell, rep, probe)
            for j, est in enumerate(cell.estimands):
                for f in FIELDS:
                    arrays[f][i, j] = rows[est][f]
        except Exception as error:  # a failed fit is a counted replicate, never a crash
            errors[i] = f"{type(error).__name__}: {str(error)[:300]}"
        cpu[i] = time.process_time() - t
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f"{path.stem}.tmp{os.getpid()}"
    payload: dict[str, Any] = {
        "reps": np.arange(a, b),
        "errors": np.array(errors),
        "cpu": cpu,
        "meta": np.array(
            json.dumps({**json.loads(meta), "cell": name, "seed_prefix": seed_prefix(name)})
        ),
    }
    with tmp.open("wb") as handle:
        np.savez_compressed(handle, **(payload | arrays))
    os.replace(tmp, path)
    n_err = sum(1 for e in errors if e)
    return name, a, b, time.process_time() - start, n_err, "done"


# ------------------------------------------------------------------------------ units, shards
Unit = tuple[str, int, int]


def units(cells: Iterable[Cell], reps: int | None = None) -> list[Unit]:
    """The units of ``cells``; with ``reps``, each cell's first ``reps`` replicates."""
    out = []
    for cell in cells:
        R = cell.R if reps is None else min(reps, cell.R)
        out += [(cell.name, a, min(R, a + cell.unit)) for a in range(0, R, cell.unit)]
    return out


def unit_cost(u: Unit) -> float:
    """CPU seconds a unit is expected to take."""
    return (u[2] - u[1]) * COST[BY_NAME[u[0]].kind]


def shard(all_units: Sequence[Unit], i: int, k: int) -> tuple[list[Unit], list[float]]:
    """Shard ``i`` of ``k`` (greedy, longest first, deterministic) and every shard's load."""
    if not 1 <= i <= k:
        raise ValueError(f"shard {i}/{k}")
    load = [0.0] * k
    assign: list[list[Unit]] = [[] for _ in range(k)]
    for u in sorted(all_units, key=lambda u: (-unit_cost(u), u)):
        j = min(range(k), key=lambda j: (load[j], j))
        assign[j].append(u)
        load[j] += unit_cost(u)
    return sorted(assign[i - 1]), load


def _git(*args: str) -> str:
    root = Path(__file__).resolve().parents[2]
    done = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
    return done.stdout.strip() if done.returncode == 0 else ""


def provenance() -> dict[str, Any]:
    """The run's HEAD, tree state, library versions and pins."""
    import pandas as pd
    import scipy
    import sklearn

    import cleverly

    return {
        "study": STUDY,
        "head": _git("rev-parse", "HEAD"),
        "dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "cleverly": getattr(cleverly, "__version__", ""),
        "cleverly_path": cleverly.__file__,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "sklearn": sklearn.__version__,
        "pins": library_pins(),
    }


def key_of(head: str, smoke: bool) -> str:
    """The checkpoint directory of a run at ``head``."""
    return ("smoke-" if smoke else "") + head[:12]


# ------------------------------------------------------------------------------- forecasts
Z_CONF: Final[float] = float(stats.norm.ppf(0.5 + CONFIDENCE / 2))


@cache
def xstar(N: int, bar: float = COVERAGE_BAR) -> int:
    """The fewest covered of ``N`` whose 99% Clopper-Pearson lower end reaches ``bar``."""
    lo, hi = 0, N
    a = (1 - CONFIDENCE) / 2
    while lo < hi:
        m = (lo + hi) // 2
        if m > 0 and beta_quantile(a, m, N - m + 1) >= bar:
            hi = m
        else:
            lo = m + 1
    return lo


def p_coverage(x: float, n: float, N: float, bar: float = COVERAGE_BAR) -> float:
    """Predictive pass of a coverage clause on ``N`` from ``x`` of ``n`` (Jeffreys)."""
    N = round(N)
    return float(stats.betabinom.sf(xstar(N, bar) - 1, N, x + 0.5, n - x + 0.5))


def p_fail(x: float, n: float, N: float, bar: float = COVERAGE_BAR) -> float:
    """Predictive probability that a coverage clause on ``N`` fails."""
    N = round(N)
    return float(stats.betabinom.cdf(xstar(N, bar) - 1, N, x + 0.5, n - x + 0.5))


def p_ratio(r: float, sb: float, n: float, N: float) -> float:
    """Predictive pass of the SE-ratio clause: development ratio ``r`` with bootstrap SD ``sb``."""
    sf = sb * math.sqrt(n / N)
    return float(stats.norm.cdf((r - RATIO_BAR - Z_CONF * sf) / math.sqrt(sb**2 + sf**2)))


def expected_supported(cell: str, est: str) -> float:
    """The run's expected count with ``c_lab >= F``: ``R`` times the development share."""
    return BY_NAME[cell].R * float(forecast_reading(cell, est)["share"])


def band_counts(band: Band, grp: str) -> tuple[tuple[int, int, float], tuple[int, int]]:
    """A band group's pilot ``(n, x)`` with the run's expected count over the rerun members, and
    the committed ``(n, x)`` over the carried ones."""
    n = x = kept_n = kept_x = 0
    N = 0.0
    for cell, est in band.members[grp]:
        d = forecast_reading(cell, est)
        nk, xk = int(d[band.n_key]), int(d[band.x_key])
        if cell in RERUN:
            n, x = n + nk, x + xk
            N += nk * BY_NAME[cell].R / float(d["N"])
        else:
            kept_n, kept_x = kept_n + nk, kept_x + xk
    return (n, x, N), (kept_n, kept_x)


def p_pooled(new: tuple[int, int, float], kept: tuple[int, int], bar: float) -> float:
    """Predictive pass of a coverage clause that pools ``kept`` committed fits with the run's."""
    n, x, N = new[0], new[1], round(new[2])
    need = xstar(N + kept[0], bar) - kept[1]
    return float(stats.betabinom.sf(need - 1, N, x + 0.5, n - x + 0.5))


def rule3a_pass(est: str) -> float:
    """Rule 3' (a)'s predictive pass on ``est``: the committed share of ``iid_equal100_noid`` and the
    beta-binomial of ``iid_equal100``'s."""
    d = inputs()["unlabelled"]
    kept, new = d["iid_equal100_noid"][est], d["iid_equal100"][est]
    R = BY_NAME["iid_equal100"].R
    need = math.ceil((2 * RULE3_SHARE - kept["x"] / kept["N"]) * R - 1e-9)
    return float(stats.betabinom.sf(need - 1, R, new["x"] + 0.5, new["N"] - new["x"] + 0.5))


def side_pass(grp: str, side: str) -> tuple[float, float]:
    """A side gate's predictive pass on ``ct_equal100`` and its expected count of fits."""
    d = inputs()["sides"][grp][side]
    N = d["n"] * BY_NAME["ct_equal100"].R / inputs()["sides"]["N"]
    return p_coverage(d["x"], d["n"], N, SIDE_BAR), N


@dataclass(frozen=True)
class Forecast:
    """One gated reading's predictive pass probability and expected supported count."""

    pass_probability: float
    expected: float


def forecasts() -> dict[str, Forecast]:
    """The forecast of every gate that reads a rerun cell, keyed ``block cell/est`` or ``band
    group``. A gate that reads carried cells alone passed in revision F18 and cannot move. The share
    gate passes with probability :data:`SHARE_CONFIDENCE` where the label is right.
    """
    out = {}
    for block, readings in (("calibration", CALIBRATION), ("coverage", COVERAGE)):
        for cell, est in readings:
            if cell in RERUN:
                p = reading_pass(cell, est, BY_NAME[cell].R)
                out[f"{block} {cell}/{est}"] = Forecast(p, expected_supported(cell, est))
    for band in BANDS:
        for grp in band.members:
            new, kept = band_counts(band, grp)
            out[f"{band.name} {grp}"] = Forecast(p_pooled(new, kept, band.bar), new[2] + kept[0])
    for est in ATT4:
        out[f"rule3a {est}"] = Forecast(rule3a_pass(est), math.nan)
        out[f"share {est}"] = Forecast(SHARE_CONFIDENCE, math.nan)
    for grp in SIDE_GROUPS:
        for side, _low, _high in SIDES:
            out[f"{side} {grp}"] = Forecast(*side_pass(grp, side))
    for name in RERUN_MUTATIONS:
        out[f"mutation {name}"] = Forecast(mutation_power(name), math.nan)
    return out


def reading_pass(cell: str, est: str, R: int) -> float:
    """One gated reading's predictive pass at ``R`` registered draws (both clauses where gated)."""
    d = forecast_reading(cell, est)
    N = R * float(d["share"])
    p = p_coverage(d["x"], d["nsup"], N)
    if (cell, est) in CALIBRATION:
        p *= p_ratio(d["r"], d["sb"], d["nsup"], N)
    return p


def family(each: dict[str, Forecast] | None = None) -> float:
    """The product of the predictive passes over the gated readings, as if they were independent.
    Readings of one cell share fits, so the true family pass lies between this and the smallest."""
    each = forecasts() if each is None else each
    return float(np.prod([f.pass_probability for f in each.values()]))


def mutation_power(name: str) -> float:
    """The predictive power of a counted mutation that reads a rerun cell (:data:`RERUN_MUTATIONS`)."""
    m = inputs()["mutations"]
    if name in ("bare", "bare_stratum"):  # the band's gate fails in either group. The groups
        # share fits, so the larger single power is the bound that holds under any dependence
        band = BAND_BY_NAME["near-floor" if name == "bare" else "stratum"]
        powers = []
        for grp in band.members:
            (_n, _x, N), _kept = band_counts(band, grp)
            d = m[name][grp]
            holds = p_pooled((d["n"], d["x"], N), (d["kept_n"], d["kept_x"]), band.bar)
            powers.append(1.0 - holds)
        return max(powers)
    if name == "no_correction":  # the side under the count floor fails in every group
        out = 1.0
        for grp, d in m[name].items():
            _p, N = side_pass(grp, "below")
            out *= p_fail(d["x"], d["n"], N, SIDE_BAR)
        return out
    if name == "uncal_scale":  # the width ratio's normal predictive on both estimands
        out = 1.0
        R = BY_NAME[UNCAL_CELL].R
        for d in m[name].values():
            sd = d["ratio_sd"] * math.sqrt(1.0 / d["N"] + 1.0 / R)
            out *= float(stats.norm.cdf((CONTROL_WIDTH_BAR - d["ratio"]) / sd))
        return out
    if name == "wrong_arm":  # the drop's normal predictive at R draws
        d = m[name]
        R = BY_NAME[d["cell"]].R
        sd = d["drop_sd"] * math.sqrt(1.0 / d["N"] + 1.0 / R)
        return float(stats.norm.cdf((d["drop"] - WRONG_ARM_SHARE_DROP) / sd))
    if name == "no_count_floor":  # at least one label dropped on every estimand
        out = 1.0
        for d in m[name].values():
            R = BY_NAME["ct_equal100"].R
            out *= float(stats.betabinom.sf(0, R, d["x"] + 0.5, d["N"] - d["x"] + 0.5))
        return out
    raise KeyError(name)


# ------------------------------------------------------------------------------ the readings
def cp(k: int, n: int) -> tuple[float, float]:
    """Exact (Clopper-Pearson) :data:`CONFIDENCE` interval of ``k`` of ``n``."""
    a = 1 - CONFIDENCE
    lo = beta_quantile(a / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta_quantile(1 - a / 2, k + 1, n - k) if k < n else 1.0
    return float(lo), float(hi)


def covers(z: dict[str, np.ndarray], prefix: str = "") -> np.ndarray:
    """Whether each replicate's interval (shipped, ``raw_`` or a variant's) holds the truth."""
    lo, hi = z[f"{prefix}lo"], z[f"{prefix}hi"]
    with np.errstate(invalid="ignore"):
        return (lo <= z["truth"]) & (z["truth"] <= hi)


def supported(z: dict[str, np.ndarray], prefix: str = "") -> np.ndarray:
    """Supported under the shipped rule (or a variant's): supplies inference, not labelled."""
    if prefix == "raw_":
        return z["raw_ic"] == 1
    return (z[f"{prefix}sup"] == 1) & (z[f"{prefix}lab"] == 0)


def coverage(mask: np.ndarray, cov: np.ndarray, bar: float = COVERAGE_BAR) -> dict[str, Any]:
    """The coverage of ``cov`` over ``mask`` and whether its 99% lower end reaches ``bar``."""
    n, k = int(mask.sum()), int((mask & cov).sum())
    if n == 0:
        return {"n": 0, "coverage": math.nan, "cov_ci": (math.nan, math.nan), "pass": False}
    lo, hi = cp(k, n)
    return {"n": n, "coverage": k / n, "cov_ci": (lo, hi), "pass": lo >= bar}


def half_width(z: dict[str, np.ndarray]) -> np.ndarray:
    """The interval's half width over its ``t(df)`` (normal at infinite ``df``) quantile."""
    df = z["df"]
    with np.errstate(invalid="ignore"):
        q = np.where(
            np.isinf(df), stats.norm.ppf(0.975), stats.t.ppf(0.975, np.where(df > 0, df, 1))
        )
        return (z["hi"] - z["lo"]) / (2 * q)


def boot_counts(n: int, seed: int) -> np.ndarray:
    """:data:`B` multinomial resample counts over ``n`` replicates."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n, np.full(n, 1.0 / n), size=B).astype(np.float32)


def se_ratio(z: dict[str, np.ndarray], mask: np.ndarray, seed: int) -> dict[str, Any]:
    """The SE ratio ``mean(hw) / sd(psi)`` over ``mask`` and its 99% percentile interval."""
    hw, psi = half_width(z)[mask], z["psi"][mask]
    n = int(mask.sum())
    if n < 3:
        return {"ratio": math.nan, "ratio_ci": (math.nan, math.nan), "ratio_pass": False}
    M = boot_counts(n, seed)
    with np.errstate(invalid="ignore", divide="ignore"):
        s1, s2, h = M @ psi, M @ (psi * psi), M @ hw
        rb = (h / n) / np.sqrt((s2 - s1 * s1 / n) / (n - 1))
    a = (1 - CONFIDENCE) / 2
    lo, hi = np.nanquantile(rb, [a, 1 - a])
    point = float(np.mean(hw) / np.std(psi, ddof=1))
    return {"ratio": point, "ratio_ci": (float(lo), float(hi)), "ratio_pass": bool(lo >= RATIO_BAR)}


def width_multiplier(z: dict[str, np.ndarray], prefix: str = "raw_") -> np.ndarray:
    """Shipped width over the ``prefix`` interval's, where both are finite."""
    with np.errstate(invalid="ignore", divide="ignore"):
        m = (z["hi"] - z["lo"]) / (z[f"{prefix}hi"] - z[f"{prefix}lo"])
    return m[np.isfinite(m)]


def _root(out: Path, head: str | None, smoke: bool) -> Path:
    """The one checkpoint directory under ``out``, or ``head``'s."""
    keys = sorted(
        p.name for p in out.iterdir() if p.is_dir() and p.name.startswith("smoke-") == smoke
    )
    if head is not None:
        keys = [k for k in keys if k == key_of(head, smoke)]
    if len(keys) != 1:
        raise DataError(f"{out}: checkpoints from {len(keys)} HEADs ({keys}); pass --head")
    return out / keys[0]


def load(
    out: Path,
    head: str | None,
    allow_partial: bool,
    smoke: bool,
    carried: Path | None = None,
) -> tuple[str, dict]:
    """Every cell's arrays: the rerun cells from one HEAD's checkpoints under ``out``, the rest from
    the F18 units under ``carried``. Mixed or incomplete data are refused. A smoke run holds every
    cell it ran under ``out``.
    """
    root = _root(out, head, smoke)
    old = None if carried is None else carried / key_of(CARRIED_HEAD, False)
    if old is None and not allow_partial and not smoke:
        raise DataError("the cells that revision X313 does not rerun need --carried")
    data: dict[str, dict[str, Any]] = {}
    heads = set()
    for cell in CELLS:
        inherited = cell.name not in RERUN and not smoke
        base = old if inherited else root
        files = [] if base is None else sorted((base / cell.name).glob("*.npz"))
        if not files:
            if allow_partial:
                continue
            raise DataError(f"cell {cell.name}: no checkpoints under {base}")
        zs = [np.load(f, allow_pickle=False) for f in files]
        reps = np.concatenate([z["reps"] for z in zs])
        whole = sorted(reps.tolist()) == list(range(cell.R))
        if len(set(reps.tolist())) != len(reps) or (not allow_partial and not whole):
            raise DataError(f"cell {cell.name}: {len(reps)} replicates, declared {cell.R}")
        for z in zs:
            meta = json.loads(str(z["meta"]))
            pins = CARRIED_PINS if inherited else PINS
            if meta.get("cell", cell.name) != cell.name:
                raise DataError(f"cell {cell.name}: holds a unit of {meta['cell']}")
            if meta.get("dirty") and not smoke:
                raise DataError(f"cell {cell.name}: a unit ran from a dirty tree")
            if inherited and meta["head"] != CARRIED_HEAD:
                raise DataError(
                    f"cell {cell.name}: carried from {meta['head']}, not {CARRIED_HEAD}"
                )
            if not inherited:
                heads.add(meta["head"])
            if meta.get("seed_prefix") != seed_prefix(cell.name):
                raise DataError(f"cell {cell.name}: seed prefix {meta.get('seed_prefix')!r}")
            if meta.get("pins") != pins:
                raise DataError(f"cell {cell.name}: ran at pins {meta.get('pins')}, not {pins}")
        data[cell.name] = {
            k: np.concatenate([z[k] for z in zs]) for k in zs[0].files if k != "meta"
        }
    if len(heads) > 1:
        raise DataError(f"{root}: units from more than one HEAD: {sorted(heads)}")
    if not heads:
        raise DataError(f"{root}: no checkpoints")
    return heads.pop(), data


# --------------------------------------------------------------------- the carried cells' proof
RUNTIME: Final[tuple[str, ...]] = ("python", "numpy", "pandas", "scipy", "sklearn")


def carry_cell(task: tuple[str, str, str, str]) -> dict[str, Any]:
    """Refit replicates of a carried cell and compare every stored field that the study reads.

    They are the first :data:`CARRY_REPS`, and every later one with a count under the count floor,
    which are too rare for the first ones to hold. A difference is absolute up to size 1 and
    relative above it. A field that is NaN, or infinite, on one side alone is an infinite
    difference. The proof holds the refit's own :func:`provenance` beside the units' runtime.
    """
    carried, out, name, meta = task
    cell, here = BY_NAME[name], json.loads(meta)
    done = Path(out) / f"{name}.json"
    if done.exists():
        return dict(json.loads(done.read_text(encoding="utf-8")))
    old = Path(carried) / key_of(CARRIED_HEAD, False)
    worst: dict[str, float] = {}
    runtime: dict[str, Any] = {}
    reps = rare = 0
    for _name, a, b in units([cell]):
        file = unit_path(old, name, a, b)
        with np.load(file, allow_pickle=False) as z:
            unit = json.loads(str(z["meta"]))
            if unit["head"] != CARRIED_HEAD or unit["pins"] != CARRIED_PINS:
                raise DataError(f"{file} is not a unit of {CARRIED_HEAD}")
            with np.errstate(invalid="ignore"):
                low = (z["c_fac"] < PINS["ARM_LEVERAGE_COUNT_FLOOR"]).any(axis=1)
            chosen = [i for i, rep in enumerate(range(a, b)) if rep < CARRY_REPS or low[i]]
            if not chosen:
                continue
            runtime = {k: unit[k] for k in RUNTIME}
            stored = {f: z[f] for f in FIELDS if f in z.files}
        for i in chosen:
            rows = one_rep(cell, a + i)
            reps += 1
            rare += int(a + i >= CARRY_REPS)
            for j, est in enumerate(cell.estimands):
                for f, values in stored.items():
                    gap = carried_gap(rows[est][f], float(values[i, j]))
                    worst[f] = max(worst.get(f, 0.0), gap)
    largest = max(worst.values())
    got = {"cell": name, "replicates": reps, "under_count_floor": rare, "fields": len(worst)}
    got |= {"max_diff": largest, "worst_field": max(worst, key=lambda f: worst[f])}
    got |= {"provenance": here, "units_runtime": runtime}
    got["runtime_differs"] = sorted(k for k in RUNTIME if here[k] != runtime[k])
    got["pass"] = reps >= min(CARRY_REPS, cell.R) and largest <= CARRY_TOLERANCE
    done.parent.mkdir(parents=True, exist_ok=True)
    tmp = done.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(_jsonable(got), indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, done)
    return got


def load_carry(root: Path, head: str) -> list[dict[str, Any]]:
    """The proof that ``carry`` wrote at ``head``. A proof from another commit, another set of pins
    or a dirty tree is refused."""
    files = sorted((root / key_of(head, False)).glob("*.json"))
    proof = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    if not proof:
        raise DataError(f"{root}: no proof of the carried cells at {head}")
    for row in proof:
        at = row["provenance"]
        if at["head"] != head or at["dirty"] or at["pins"] != PINS:
            raise DataError(f"the proof of {row['cell']} ran at {at}, not at a clean {head}")
        if row["max_diff"] is None:  # an infinite difference, which JSON does not hold
            row["max_diff"] = math.inf
    return proof


def carried_gap(new: float, old: float) -> float:
    """The difference :func:`carry_cell` compares against :data:`CARRY_TOLERANCE`."""
    if (math.isnan(new) and math.isnan(old)) or new == old:
        return 0.0
    if not (math.isfinite(new) and math.isfinite(old)):
        return math.inf
    return abs(new - old) / max(1.0, abs(old))


# ------------------------------------------------------------ the expected label share's own fits
def share_unit(task: tuple[str, int, int]) -> dict[str, int]:
    """How many of the share stream's fits ``[a, b)`` of a cell take the label.

    The label is recomputed from the fitted propensity. No estimate, interval or library label is
    read.
    """
    name, a, b = task
    cell = BY_NAME[name]
    root = zlib.crc32(f"{SHARE_PREFIX}|{name}".encode())
    count = dict.fromkeys(cell.estimands, 0)
    for rep in range(a, b):
        rng, random_state = _streams(root, rep)
        d, cov = laws.draw(cell.law, rng)
        result = laws.fit(
            cell.law,
            d,
            cov,
            estimands=cell.estimands,
            cross_fit=cell.cross_fit,
            clustered=cell.clustered,
            learner=cell.learner,
            random_state=random_state,
        )
        for est in cell.estimands:
            under_rows, under_count, _count = expected_label(result, est)
            count[est] += int(under_rows or under_count)
    return count


def arrays(cell: Cell, raw: dict[str, np.ndarray], est: str) -> dict[str, np.ndarray]:
    """One estimand's non-errored replicates."""
    ok = np.array([e == "" for e in raw["errors"]])
    j = cell.estimands.index(est)
    z = {f: raw[f][ok, j] for f in FIELDS if f in raw or f not in LATER_FIELDS}
    z |= {f: np.full(int(ok.sum()), np.nan) for f in LATER_FIELDS if f not in raw}
    return z | derived(z)


def derived(z: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The :data:`DERIVED` intervals of each replicate, with the shipped label and support.

    The calibrated variance is the raw propensity's times ``shift`` (``PropensityCalibration``),
    so dividing a half width by ``sqrt(shift)`` reads the variance at the raw propensity with
    every other piece of the interval kept: ``uncal`` from the shipped interval, ``bare`` from
    the uncorrected one (``raw_``). Without a shift both are NaN and never cover.
    """
    out: dict[str, np.ndarray] = {}
    with np.errstate(invalid="ignore"):
        root = np.sqrt(z["shift"])
        for name, prefix in (("uncal", ""), ("bare", "raw_")):
            lo, hi = z[f"{prefix}lo"], z[f"{prefix}hi"]
            mid, half = (lo + hi) / 2, (hi - lo) / 2 / root
            out[f"{name}_lo"], out[f"{name}_hi"] = mid - half, mid + half
            out[f"{name}_lab"], out[f"{name}_sup"] = z["lab"], z["sup"]
    return out


def _pooled(
    data: dict[str, dict[str, np.ndarray]],
    band: Band,
    grp: str,
    prefix: str = "",
) -> dict[str, Any]:
    """A band group's pooled coverage under the shipped interval or ``prefix``'s.

    Membership reads the shipped counts; support and coverage read the interval's own rule.
    """
    masks, covs = [], []
    for cell_name, est in band.members[grp]:
        if cell_name not in data:
            continue
        cell = BY_NAME[cell_name]
        z = arrays(cell, data[cell_name], est)
        masks.append(band.mask(z, cell.floor(est)) & supported(z) & supported(z, prefix))
        covs.append(covers(z, prefix))
    if not masks:
        return coverage(np.zeros(0, bool), np.zeros(0, bool), band.bar)
    return coverage(np.concatenate(masks), np.concatenate(covs), band.bar)


def holm(pvalues: Sequence[float], alpha: float = RULE4_ALPHA) -> list[bool]:
    """Holm's step-down rejections at familywise level ``alpha``."""
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    out = [False] * len(pvalues)
    for rank, i in enumerate(order):
        if pvalues[i] > alpha / (len(pvalues) - rank):
            break
        out[i] = True
    return out


def count_floor(z: dict[str, np.ndarray]) -> np.ndarray:
    """Whether each fit is under the library's count floor, its second label rule.

    The rule is ``1 - 2A + B < 1 / ARM_LEVERAGE_COUNT_FLOOR`` on an arm the estimate reads. At unit
    weights ``A = B = 1 / c_fac``, so it is ``c_fac < ARM_LEVERAGE_COUNT_FLOOR``. The weighted cells
    are carried units, and none of their fits at or above its floor has ``c_fac`` under 20, far from
    either form of the rule.
    """
    with np.errstate(invalid="ignore"):
        return np.asarray(z["c_fac"] < PINS["ARM_LEVERAGE_COUNT_FLOOR"], bool)


def safety(cell: Cell, est: str, z: dict[str, np.ndarray], label: str = "lab") -> dict[str, int]:
    """The safety check of one reading: labelled exactly when ``c_lab`` is under its floor or the
    count floor binds (:func:`count_floor`).

    The floor is :meth:`Cell.floor` of ``est``, so a cross-fitted ATT or ATC reads ``F_att``.
    Where either rule binds a fit carries the sparse label or a label that outranks it; elsewhere,
    never the sparse label. Fits whose uncorrected estimate supplies no inference or whose counts
    are not finite are not checked. ``label`` names the field of the label it reads.
    """
    fin = (z["raw_ic"] == 1) & np.isfinite(z["c_lab"]) & np.isfinite(z["c_fac"])
    below = (z["c_lab"] < cell.floor(est)) | count_floor(z)
    sparse, outr = z[label] == 1, z["outranked"] == 1
    bad = (below & ~(sparse | outr)) | (~below & sparse)
    return {
        "fits": int(fin.sum()),
        "mismatches": int((fin & bad).sum()),
        "outranked_below_floor": int((fin & below & outr).sum()),
    }


def label_exact(z: dict[str, np.ndarray], label: str = "lab") -> dict[str, int]:
    """The label against the one recomputed from the fitted propensity, fit by fit.

    Unlike :func:`safety` it reads none of the library's counts. A fit whose status outranks the
    sparse label is not read.
    """
    fin = (z["raw_ic"] == 1) & np.isfinite(z["expected"]) & (z["outranked"] == 0)
    bad = (z[label] == 1) != (z["expected"] == 1)
    return {"fits": int(fin.sum()), "mismatches": int((fin & bad).sum())}


def label_lost(z: dict[str, np.ndarray], label: str) -> int:
    """The fits with the shipped sparse label whose ``label`` is read and is not the sparse one."""
    fin = (z["raw_ic"] == 1) & np.isfinite(z["expected"]) & (z["outranked"] == 0)
    return int((fin & (z["lab"] == 1) & (z[label] == 0)).sum())


def att_pool_judge(bands: Sequence[tuple[int, int]]) -> dict[str, Any]:
    """D7's rule 2' on the ATT pool's ``(n, x)`` per band, lowest band first.

    From the top band down, a band of fewer than :data:`ATT_POOL_MIN` fits merges into the band
    below it; a remainder at the bottom joins the lowest band that stands alone. Each merged band
    gives ``binom.cdf(x, n, ATT_POOL_NULL)``, Holm at :data:`ATT_POOL_ALPHA` over them, and its
    99% Clopper-Pearson lower end. The reading passes when no test rejects, every lower end
    reaches :data:`COVERAGE_BAR` and at least one band stands (fewer than :data:`ATT_POOL_MIN`
    fits in all is unresolved, a failure).
    """
    merged: list[list[Any]] = []
    carry: list[Any] | None = None
    for i in reversed(range(len(bands))):
        n, x = (int(v) for v in bands[i])
        names = [i]
        if carry is not None:
            n, x, names = n + carry[0], x + carry[1], names + carry[2]
        if n < ATT_POOL_MIN:
            carry = [n, x, names]
        else:
            merged.append([n, x, names])
            carry = None
    if carry is not None and merged:
        merged[-1] = [merged[-1][0] + carry[0], merged[-1][1] + carry[1], merged[-1][2] + carry[2]]
    rows = []
    for n, x, names in reversed(merged):  # lowest band first
        lo, hi = cp(x, n)
        p = float(stats.binom.cdf(x, n, ATT_POOL_NULL))
        rows.append({"bands": sorted(names), "n": n, "coverage": x / n, "cov_ci": (lo, hi), "p": p})
    for row, rejected in zip(rows, holm([r["p"] for r in rows], ATT_POOL_ALPHA), strict=True):
        row["rejected"] = rejected
        row["cp_above_bar"] = bool(row["cov_ci"][0] >= COVERAGE_BAR)
    ok = bool(rows) and all(r["cp_above_bar"] and not r["rejected"] for r in rows)
    return {"merged": rows, "pass": ok}


def att_pool_counts(
    data: dict[str, dict[str, np.ndarray]],
    floor: float | None = None,
    members: dict[str, int] | None = None,
    bands: Sequence[tuple[float, float]] = ATT_POOL_BANDS,
) -> list[tuple[int, int]]:
    """The ATT pool's supported and covered ``(n, x)`` per band of :data:`ATT_POOL_BANDS`.

    Each member present in ``data`` contributes its ATT fits among its first :data:`ATT_POOL`
    replicates; an errored replicate is in no band. The bands read ``c_lab`` against ``floor``,
    by default the member's :meth:`Cell.floor` of the ATT (``F_att``); support is the shipped
    label's.
    """
    members = ATT_POOL if members is None else members
    out = [[0, 0] for _ in bands]
    for name, N in members.items():
        if name not in data:
            continue
        cell, raw = BY_NAME[name], data[name]
        ok = np.array([e == "" for e in raw["errors"]])
        z = arrays(cell, raw, "att")
        read = np.asarray(raw["reps"])[ok] < N
        F = cell.floor("att") if floor is None else floor
        sup, cov = supported(z) & read, covers(z)
        with np.errstate(invalid="ignore"):
            for j, (lo, hi) in enumerate(bands):
                m = sup & (z["c_lab"] >= lo * F) & (z["c_lab"] < hi * F)
                out[j][0] += int(m.sum())
                out[j][1] += int((m & cov).sum())
    return [(n, x) for n, x in out]


def att_rule1(data: dict[str, dict[str, np.ndarray]]) -> list[dict[str, Any]]:
    """Rule 1' on the ATT gates' cells: one row per cell and band, with its Holm verdict.

    A band of at least :data:`ATT_RULE1_MIN` supported fits among the cell's first
    :data:`ATT_POOL` replicates gives ``binom.cdf(x, n, ATT_RULE1_NULL)``; one Holm family at
    :data:`ATT_RULE1_ALPHA` over every tested band. Each row's ``pass`` is that it is not
    rejected.
    """
    rows: list[dict[str, Any]] = []
    for name, N in ATT_POOL.items():
        if name not in data:
            continue
        counts = att_pool_counts(
            data, members={name: N}, bands=[(lo, hi) for _b, lo, hi in ATT_RULE1_BANDS]
        )
        for (band, _lo, _hi), (n, x) in zip(ATT_RULE1_BANDS, counts, strict=True):
            tested = n >= ATT_RULE1_MIN
            p = float(stats.binom.cdf(x, n, ATT_RULE1_NULL)) if tested else math.nan
            rows.append({"cell": name, "band": band, "n": n, "x": x, "tested": tested, "p": p})
    tested = [r for r in rows if r["tested"]]
    for row, rejected in zip(tested, holm([r["p"] for r in tested], ATT_RULE1_ALPHA), strict=True):
        row["rejected"] = rejected
    for row in rows:
        row["pass"] = not row.get("rejected", False)
    return rows


def summarize(
    data: dict[str, dict[str, np.ndarray]], carry: Sequence[dict[str, Any]] | None = None
) -> dict[str, Any]:
    """Every gate's readings and the verdict. ``carry`` holds the rows of :func:`carry_cell`."""
    rep: dict[str, Any] = {k: [] for k in ("implementation", "calibration", "coverage", "bands")}
    rep |= {k: [] for k in ("rule3", "mutations", "reported", "sensitivity", "rule4", "flagged")}
    rep["witnesses"] = []
    rep["sides"] = []
    rep["count_floor"] = []
    rep["d6_stratum"] = []
    rep["att_pool"] = []
    rep["att_rule1"] = []
    rep["att_reported"] = []
    worst_parity, mismatches, checked, outranked = 0.0, 0, 0, 0
    label_fits = label_wrong = label_due = 0
    for cell in CELLS:
        if cell.name not in data:
            continue
        raw = data[cell.name]
        n_err = int(sum(1 for e in raw["errors"] if e))
        if n_err > ERROR_FLAG * len(raw["errors"]):
            rep["flagged"].append(f"{cell.name}: {n_err} of {len(raw['errors'])} errored")
        for est in cell.estimands:
            z = arrays(cell, raw, est)
            par = z["parity"]
            worst_parity = max(
                worst_parity, float(np.max(np.where(np.isnan(par), np.inf, par), initial=0.0))
            )
            got_safety = safety(cell, est, z)
            checked += got_safety["fits"]
            mismatches += got_safety["mismatches"]
            outranked += got_safety["outranked_below_floor"]
            exact = label_exact(z)
            label_fits += exact["fits"]
            label_wrong += exact["mismatches"]
            if cell.clustered:
                label_due += int(np.sum((z["raw_ic"] == 1) & (z["outranked"] == 0)))
            sup = supported(z)
            row: dict[str, Any] = {"cell": cell.name, "est": est, "errors": n_err, "R": sup.size}
            row |= {"supported": float(sup.mean()) if sup.size else math.nan}
            row |= {"labelled": float(np.mean(z["lab"] == 1)) if sup.size else math.nan}
            row |= {"median_c_lab": float(np.nanmedian(z["c_lab"])) if sup.size else math.nan}
            got = row | coverage(sup, covers(z))
            if (cell.name, est) in CALIBRATION:
                got |= se_ratio(z, sup & np.isfinite(half_width(z)), boot_seed(cell.name, est))
                got["pass"] = bool(got["pass"] and got["ratio_pass"])
                rep["calibration"].append(got)
            elif (cell.name, est) in COVERAGE:
                ratio = se_ratio(z, sup & np.isfinite(half_width(z)), boot_seed(cell.name, est))
                ratio["ratio_above_bar"] = ratio.pop("ratio_pass")  # reported, not gated
                rep["coverage"].append(got | ratio)
            else:
                ratio = math.nan
                if int(sup.sum()) >= 3:
                    ratio = float(np.nanmean(half_width(z)[sup]) / np.std(z["psi"][sup], ddof=1))
                rep["reported"].append(got | {"ratio": ratio})
    rep["implementation"] = [
        {"check": "pins", "library": library_pins(), "pass": library_pins() == PINS},
        {"check": "parity", "max_diff": worst_parity, "pass": worst_parity == 0.0},
        {
            "check": "safety",
            "fits": checked,
            "mismatches": mismatches,
            "outranked_below_floor": outranked,
            "pass": mismatches == 0,
        },
        {
            "check": "label",
            "fits": label_fits,
            "due": label_due,
            "mismatches": label_wrong,
            "pass": label_wrong == 0 and label_fits == label_due,
        },
    ]
    if carry is not None:
        carried = {c.name for c in CELLS if c.name not in RERUN}
        rep["implementation"].append(
            {
                "check": "carry",
                "cells": len(carry),
                "replicates": sum(r["replicates"] for r in carry),
                "max_diff": max((r["max_diff"] for r in carry), default=math.nan),
                "runtime_differs": sorted({k for r in carry for k in r["runtime_differs"]}),
                "pass": {r["cell"] for r in carry} == carried and all(r["pass"] for r in carry),
            }
        )
    for band in BANDS:
        for grp in band.members:
            rep["bands"].append({"band": band.name, "group": grp} | _pooled(data, band, grp))
    if any(name in data for name in ATT_POOL):
        counts = att_pool_counts(data)
        judged = att_pool_judge(counts)
        rep["att_pool"].append({"bands": counts} | judged)
        rep["att_rule1"] = att_rule1(data)
        near = att_pool_counts(data, bands=[(1.0, 4.0 / 3.0)])[0]
        rep["att_reported"].append({"pool": "E1 [F_att, 4F_att/3)", "n": near[0], "x": near[1]})
        near12 = att_pool_counts(data, members=ATT_POOL_D7, bands=[(1.0, 4.0 / 3.0)])[0]
        rep["att_reported"].append(
            {"pool": "D7 twelve cells [F_att, 4F_att/3)", "n": near12[0], "x": near12[1]}
        )
    if any(name in data for name in ATT_POOL_D7):
        d7 = att_pool_counts(data, members=ATT_POOL_D7)
        rep["att_reported"].append({"pool": "D7 twelve cells", "bands": d7} | att_pool_judge(d7))
    _rule3(data, rep)
    _ct_label(data, rep)
    _mutations(data, rep)
    _witnesses(data, rep)
    _sensitivity(data, rep)
    _rule4(data, rep)
    _d6_stratum(data, rep)
    gates = {g: all(r["pass"] for r in rep[g]) for g in ("implementation", "calibration")}
    gates |= {g: all(r["pass"] for r in rep[g]) for g in ("coverage", "bands", "rule3", "sides")}
    gates["att_pool"] = all(r["pass"] for r in rep["att_pool"])
    gates["att_rule1"] = all(r["pass"] for r in rep["att_rule1"])
    gates["mutations"] = all(r["fires"] for r in rep["mutations"])
    rep["gates"] = gates
    rep["verdict"] = "pass" if all(gates.values()) else "fail"
    return rep


#: The counts just below and just above the count floor whose widths ``no jump`` compares.
JUMP_BANDS: Final[tuple[tuple[float, float], ...]] = ((1.9, 2.0), (2.0, 2.1))


def has_interval(z: dict[str, np.ndarray]) -> np.ndarray:
    """Whether the shipped estimate supplies an interval, labelled or not."""
    return np.asarray((z["sup"] == 1) & np.isfinite(z["lo"]) & np.isfinite(z["hi"]), bool)


def share_agrees(x: int, n: int, x0: int, n0: int) -> tuple[float, float]:
    """The difference of two shares and the half width of its interval at :data:`SHARE_CONFIDENCE`,
    from the pooled share."""
    pooled = (x + x0) / (n + n0)
    z = float(stats.norm.ppf(0.5 + SHARE_CONFIDENCE / 2))
    return x / n - x0 / n0, z * math.sqrt(pooled * (1 - pooled) * (1 / n + 1 / n0))


def _ct_label(data: dict[str, dict[str, np.ndarray]], rep: dict[str, Any]) -> None:
    """The gates of ``ct_equal100``, where the treatment is assigned by cluster: the interval on
    both sides of the count floor, and the labelled share against the share stream's. Reported: the
    fits that the count floor alone labels, and the widths next to it.
    """
    if "ct_equal100" not in data:
        return
    cell = BY_NAME["ct_equal100"]
    read = {est: arrays(cell, data[cell.name], est) for est in cell.estimands}
    for grp, members in SIDE_GROUPS.items():
        for side, low, high in (*SIDES, *REPORTED_SIDES):
            masks, covs, bare, half, error = [], [], [], [], []
            for est in members:
                z = read[est]
                masks.append(has_interval(z) & (z["c_fac"] >= low) & (z["c_fac"] < high))
                covs.append(covers(z))
                bare.append(covers(z, "raw_"))
                half.append(half_width(z))
                error.append(z["psi"] - z["truth"])
            mask = np.concatenate(masks)
            row = {"cell": cell.name, "group": grp, "side": side}
            row |= coverage(mask, np.concatenate(covs), SIDE_BAR)
            row["uncorrected"] = coverage(mask, np.concatenate(bare), SIDE_BAR)
            spread = (
                float(np.std(np.concatenate(error)[mask], ddof=1)) if row["n"] > 2 else math.nan
            )
            row["ratio"] = (
                float(np.mean(np.concatenate(half)[mask])) / spread if row["n"] else math.nan
            )
            if (side, low, high) in SIDES:
                rep["sides"].append(row)
            else:
                row.pop("pass")
                rep["count_floor"].append({"reading": f"count in {side}"} | row)
    for est, z in read.items():
        expected = inputs()["ct_shares"][est]
        x = int(np.sum((z["lab"] == 1) | (z["outranked"] == 1)))
        gap, half = share_agrees(x, z["lab"].size, expected["labelled"], expected["fits"])
        rep["rule3"].append(
            {"rule": "3a share", "cell": cell.name, "est": est, "share": x / z["lab"].size}
            | {"expected": expected["labelled"] / expected["fits"], "difference": gap}
            | {"allowed": half, "pass": abs(gap) <= half}
        )
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = (z["hi"] - z["lo"]) / (z["raw_hi"] - z["raw_lo"])
        only = (z["lab"] == 1) & (z["c_lab"] >= cell.floor(est)) & count_floor(z)
        rows = [("count floor alone", only)]
        for low, high in JUMP_BANDS:
            near = (z["c_lab"] >= cell.floor(est)) & (z["c_fac"] >= low) & (z["c_fac"] < high)
            rows.append((f"count in [{low}, {high})", near))
        for reading, mask in rows:
            seen = bool(mask.any())
            rep["count_floor"].append(
                {"reading": reading, "cell": cell.name, "est": est, "n": int(mask.sum())}
                | {"median_width_ratio": float(np.median(ratio[mask])) if seen else math.nan}
                | {"median_df": float(np.median(z["df"][mask])) if seen else math.nan}
                | {"coverage": coverage(mask, covers(z))["coverage"]}
                | {"uncorrected_coverage": coverage(mask, covers(z, "raw_"))["coverage"]}
            )


def _rule3(data: dict[str, dict[str, np.ndarray]], rep: dict[str, Any]) -> None:
    if not all(c in data for c in RULE3_CELLS):
        return
    for est in ATT4:
        share = {}
        for c in RULE3A_CELLS:
            z = arrays(BY_NAME[c], data[c], est)
            share[c] = float(np.mean((z["lab"] == 0) & (z["outranked"] == 0)))
        law = sum(share.values()) / len(share)
        rep["rule3"].append(
            {"rule": "3a", "est": est, "shares": share, "law": law} | {"pass": law >= RULE3_SHARE}
        )
        m = width_multiplier(arrays(BY_NAME["iid_equal100_noid"], data["iid_equal100_noid"], est))
        med, p90 = (
            (float(np.quantile(m, q)) for q in (0.5, 0.9)) if m.size else (math.nan, math.nan)
        )
        ok = med <= RULE3_MEDIAN and p90 <= RULE3_P90
        rep["rule3"].append({"rule": "3b", "est": est, "median": med, "p90": p90, "pass": ok})
        z = arrays(BY_NAME["ct_equal100"], data["ct_equal100"], est)
        m = width_multiplier(z)
        med, p90 = (
            (float(np.quantile(m, q)) for q in (0.5, 0.9)) if m.size else (math.nan, math.nan)
        )
        rep["reported"].append(
            {"cell": "ct_equal100", "est": est, "rule": "3c", "median_multiplier": med}
            | {"p90_multiplier": p90}
            | coverage(supported(z), covers(z))
        )


def _mutations(data: dict[str, dict[str, np.ndarray]], rep: dict[str, Any]) -> None:
    near = BAND_BY_NAME["near-floor"]
    if all(c in data for g in near.members.values() for c, _e in g):
        groups = {g: _pooled(data, near, g, "bare_") for g in near.members}
        fires = any(not r["pass"] for r in groups.values())
        rep["mutations"].append({"mutation": "bare", "groups": groups, "fires": fires})
    if "L0.02_id" in data:
        rep["mutations"].append({"mutation": "wrong_arm"} | wrong_arm_reading(data["L0.02_id"]))
    if "mix6_noid" in data:
        z = arrays(BY_NAME["mix6_noid"], data["mix6_noid"], "att")
        # only the fits the mutation newly supports (labelled under the shipped rule): the
        # fits the shipped rule supports cover as shipped and dilute the reading (re-pin design
        # review 2, M1)
        mask = supported(z, "att_weight_") & ~supported(z)
        got = coverage(mask, covers(z, "att_weight_"))
        fires = not got["pass"] and got["n"] >= NEWLY_SUPPORTED_MIN
        rep["mutations"].append(
            {"mutation": "att_weight", "cell": "mix6_noid", "est": "att"} | got | {"fires": fires}
        )
    stratum = BAND_BY_NAME["stratum"]
    if all(c in data for c in STRATUM_CELLS):
        groups = {g: _pooled(data, stratum, g, "bare_") for g in stratum.members}
        fires = any(not r["pass"] for r in groups.values())
        rep["mutations"].append({"mutation": "bare_stratum", "groups": groups, "fires": fires})
    if UNCAL_CELL in data:
        rep["mutations"].append({"mutation": "uncal_scale"} | uncal_reading(data[UNCAL_CELL]))
    if "C4" in data:
        rep["mutations"].append({"mutation": "weights_ignored"} | c4_reading(data["C4"]))
    if "ct_equal100" in data:
        rows = [
            label_exact(
                arrays(BY_NAME["ct_equal100"], data["ct_equal100"], est), "no_count_floor_lab"
            )
            for est in ATT4
        ]
        wrong = [r["mismatches"] for r in rows]
        only = {r["est"]: r["n"] for r in rep["count_floor"] if r["reading"] == "count floor alone"}
        # The control fires on the labels that the count floor alone adds, and on nothing else.
        lost = [
            label_lost(
                arrays(BY_NAME["ct_equal100"], data["ct_equal100"], est), "no_count_floor_lab"
            )
            for est in ATT4
        ]
        fires = min(wrong) > 0 and wrong == lost == [only[est] for est in ATT4]
        rep["mutations"].append(
            {"mutation": "no_count_floor", "cell": "ct_equal100"}
            | {"mismatches": dict(zip(ATT4, wrong, strict=True)), "fires": fires}
        )
        below = {r["group"]: r["uncorrected"] for r in rep["sides"] if r["side"] == "below"}
        rep["mutations"].append(
            {"mutation": "no_correction", "cell": "ct_equal100", "groups": below}
            | {"fires": all(r["n"] > 0 and not r["pass"] for r in below.values())}
        )
    for name, cell_name in CONTROL_CELLS.items():
        if cell_name in data and name in MUTATIONS:
            base = data.get(BY_NAME[cell_name].pair)
            rep["mutations"].append(
                {"mutation": name} | control_reading(name, data[cell_name], base)
            )


def _witnesses(data: dict[str, dict[str, np.ndarray]], rep: dict[str, Any]) -> None:
    """The reported witnesses: :data:`REPORTED_CONTROLS`, ``uncal`` on the stratum and the factor.

    ``factor`` (design review 1, M-1) reads the near-floor band under the uncorrected interval
    (the shipped one less the factor, with the calibrated variance kept) and the median width
    multiplier, shipped over uncorrected, on the band's supported fits, per group, with the share
    of those fits whose multiplier is at most ``1 + 1e-9`` (design review 2, n-3). An
    unclustered factor exceeds 1 and a clustered one is at least 1, so a zeroed factor shows as a
    share near 1. The factor alone no longer fires a coverage gate under the calibrated variance; its counted
    witnesses are the library's ``tests/unit/test_arm_leverage.py`` and
    ``test_arm_leverage_derived.py``.
    """
    near = BAND_BY_NAME["near-floor"]
    if all(c in data for g in near.members.values() for c, _e in g):
        for grp in near.members:
            ratios = []
            for cell_name, est in near.members[grp]:
                cell = BY_NAME[cell_name]
                z = arrays(cell, data[cell_name], est)
                band = near.mask(z, cell.floor(est)) & supported(z) & supported(z, "raw_")
                with np.errstate(invalid="ignore", divide="ignore"):
                    m = (z["hi"] - z["lo"]) / (z["raw_hi"] - z["raw_lo"])
                ratios.append(m[band & np.isfinite(m)])
            got = _pooled(data, near, grp, "raw_")
            got.pop("pass")
            ratio = np.concatenate(ratios)
            median = float(np.median(ratio)) if ratio.size else math.nan
            dead = float(np.mean(ratio <= 1.0 + 1e-9)) if ratio.size else math.nan
            rep["witnesses"].append(
                {"witness": "factor", "band": near.name, "group": grp}
                | got
                | {"median_width_multiplier": median, "share_multiplier_at_most_1": dead}
            )
    stratum = BAND_BY_NAME["stratum"]
    if all(c in data for c in STRATUM_CELLS):
        for grp in stratum.members:
            got = _pooled(data, stratum, grp, "uncal_")
            got.pop("pass")
            rep["witnesses"].append({"witness": "uncal", "band": stratum.name, "group": grp} | got)
    for name in REPORTED_CONTROLS:
        cell_name = CONTROL_CELLS[name]
        if cell_name in data:
            base = data.get(BY_NAME[cell_name].pair)
            rep["witnesses"].append(
                {"witness": name} | control_reading(name, data[cell_name], base)
            )


def wrong_arm_reading(raw: dict[str, np.ndarray]) -> dict[str, Any]:
    """``wrong_arm`` on ``L0.02_id`` EY1: the labelled share's drop when the arm mean reads the
    other arm's count, at least :data:`WRONG_ARM_SHARE_DROP`.

    Under the calibrated variance the fits the mutation newly supports cover (0.944 on 107
    development fits, 1,855 expected in the run), so the coverage reading cannot fire; it is
    reported. The drop is deterministic on the counts, as ``weights_ignored``'s is.
    """
    z = arrays(BY_NAME["L0.02_id"], raw, "ey1")
    drop = float(np.mean(z["lab"] == 1) - np.mean(z["wrong_arm_lab"] == 1))
    newly = coverage(supported(z, "wrong_arm_") & ~supported(z), covers(z, "wrong_arm_"))
    return {
        "cell": "L0.02_id",
        "est": "ey1",
        "share_drop": drop,
        "newly_supported": newly,
        "fires": drop >= WRONG_ARM_SHARE_DROP,
    }


def control_reading(
    name: str, raw: dict[str, np.ndarray], base: dict[str, np.ndarray] | None
) -> dict[str, Any]:
    """A calibration control on EY1 and the ATE.

    Each reads its mean half width over the shipped fits' (``base``, the paired cell's
    replicates) on the draws where both supply an interval, its coverage and SE ratio over the
    fits that supply an interval (a mutation may move the label), and the mean root of the
    calibration's ``shift`` over them (NaN where no calibration ran, as under ``M1``). ``M1``,
    ``M2`` and ``M3`` fire when both readings' width ratios are at most
    :data:`CONTROL_WIDTH_BAR` (``M1`` is counted, ``M2`` and ``M3`` reported). The null reports
    whether its SE ratio's point and its 99% interval lie inside :data:`NULL_BAND`, and fires
    nothing.
    """
    cell = BY_NAME[CONTROL_CELLS[name]]
    rows = {}
    for est in ("ey1", "ate"):
        z = arrays(cell, raw, est)
        hw = half_width(z)
        mask = (z["sup"] == 1) & np.isfinite(hw)
        got = coverage(mask, covers(z)) | se_ratio(z, mask, boot_seed(cell.name, est))
        got.pop("pass")
        got.pop("ratio_pass")
        got |= paired_width(cell, raw, base, est)
        with np.errstate(invalid="ignore"):
            root = np.sqrt(z["shift"][mask])
        got["mean_root_shift"] = float(np.mean(root)) if root.size else math.nan
        if name == "null":
            lo, hi = got["ratio_ci"]
            got["point_in_band"] = bool(NULL_BAND[0] <= got["ratio"] <= NULL_BAND[1])
            got["interval_in_band"] = bool(NULL_BAND[0] <= lo and hi <= NULL_BAND[1])
        else:
            got["fires"] = bool(got["width_ratio"] <= CONTROL_WIDTH_BAR)
        rows[est] = got
    out: dict[str, Any] = {"cell": cell.name, "readings": rows}
    if name != "null":
        out["fires"] = all(r["fires"] for r in rows.values())
    return out


def paired_width(
    cell: Cell, raw: dict[str, np.ndarray], base: dict[str, np.ndarray] | None, est: str
) -> dict[str, Any]:
    """The control's mean half width over its paired cell's, on the draws both fitted with an
    interval (NaN without the paired cell's replicates)."""
    if base is None:
        return {"width_ratio": math.nan, "paired": 0}
    ok_c = np.array([e == "" for e in raw["errors"]])
    ok_b = np.array([e == "" for e in base["errors"]])
    hw_c = dict(zip(raw["reps"][ok_c].tolist(), half_width(arrays(cell, raw, est)), strict=True))
    pair = BY_NAME[cell.pair]
    hw_b = dict(zip(base["reps"][ok_b].tolist(), half_width(arrays(pair, base, est)), strict=True))
    both = [r for r in hw_c if r in hw_b and np.isfinite(hw_c[r]) and np.isfinite(hw_b[r])]
    if not both:
        return {"width_ratio": math.nan, "paired": 0}
    c = np.array([hw_c[r] for r in both])
    b = np.array([hw_b[r] for r in both])
    return {"width_ratio": float(c.mean() / b.mean()), "paired": len(both)}


def uncal_reading(raw: dict[str, np.ndarray]) -> dict[str, Any]:
    """``uncal`` on :data:`UNCAL_CELL`: its mean half width over the shipped one's, on EY1 and the
    ATE, at most :data:`CONTROL_WIDTH_BAR` on both. It is M1's reading on a clustered cell."""
    rows = {}
    for est in UNCAL_ESTIMANDS:
        z = arrays(BY_NAME[UNCAL_CELL], raw, est)
        shipped, uncal = half_width(z), (z["uncal_hi"] - z["uncal_lo"]) / (z["hi"] - z["lo"])
        both = np.isfinite(shipped) & np.isfinite(uncal)
        seen = bool(both.any())
        ratio = float(np.sum((shipped * uncal)[both]) / np.sum(shipped[both])) if seen else math.nan
        rows[est] = {
            "width_ratio": ratio,
            "n": int(both.sum()),
            "fires": ratio <= CONTROL_WIDTH_BAR,
        }
    fires = all(r["fires"] for r in rows.values())
    return {"cell": UNCAL_CELL, "readings": rows, "fires": fires}


def c4_reading(raw: dict[str, np.ndarray]) -> dict[str, Any]:
    """Control 4 on ``C4`` EY1: the labelled share's drop and the median width ratio."""
    z = arrays(BY_NAME["C4"], raw, "ey1")
    drop = float(np.mean(z["lab"] == 1) - np.mean(z["weights_ignored_lab"] == 1))
    ratio = width_multiplier(z, "weights_ignored_")
    med = float(np.median(ratio)) if ratio.size else math.nan
    fires = drop >= C4_SHARE_DROP and med >= C4_WIDTH_RATIO
    return {
        "cell": "C4",
        "est": "ey1",
        "share_drop": drop,
        "median_width_ratio": med,
        "fires": fires,
    }


def _sensitivity(data: dict[str, dict[str, np.ndarray]], rep: dict[str, Any]) -> None:
    for v in ("hc2", "row_factor"):
        for band in BANDS:
            for grp in band.members:
                got = _pooled(data, band, grp, f"{v}_")
                rep["sensitivity"].append({"variant": v, "band": band.name, "group": grp} | got)
    if "ATT30_0.8_id" in data:
        for est in ID3:
            z = arrays(BY_NAME["ATT30_0.8_id"], data["ATT30_0.8_id"], est)
            got = coverage(supported(z, "row_factor_"), covers(z, "row_factor_"))
            rep["sensitivity"].append(
                {"variant": "row_factor", "cell": "ATT30_0.8_id", "est": est} | got
            )


def _rule4(data: dict[str, dict[str, np.ndarray]], rep: dict[str, Any]) -> None:
    """Rule 4': every cell-estimand (gated and reported), whole and per band, and every pooled band.

    A reading is filed when a one-sided binomial test against :data:`RULE4_NULL` rejects after
    Holm's correction at :data:`RULE4_ALPHA` over the whole family and its point coverage is under
    :data:`COVERAGE_BAR`. Filing reports; it gates nothing.
    """
    rows = []

    def add(row: dict[str, Any], n: int, k: int) -> None:
        if n > 0:
            p = float(stats.binom.cdf(k, n, RULE4_NULL))
            rows.append(row | {"n": n, "coverage": k / n, "p": p})

    for cell in CELLS:
        if cell.name not in data:
            continue
        for est in cell.estimands:
            z = arrays(cell, data[cell.name], est)
            sup, cov = supported(z), covers(z)
            add(
                {"cell": cell.name, "est": est, "band": "cell"},
                int(sup.sum()),
                int((sup & cov).sum()),
            )
            for band in BANDS:
                if band.name == "stratum" and not cell.clustered:
                    continue
                mask = band.mask(z, cell.floor(est)) & sup
                add(
                    {"cell": cell.name, "est": est, "band": band.name},
                    int(mask.sum()),
                    int((mask & cov).sum()),
                )
    for band in BANDS:
        for grp in band.members:
            got = _pooled(data, band, grp)
            if got["n"]:
                k = round(got["coverage"] * got["n"])
                add({"cell": "pooled", "est": grp, "band": band.name}, got["n"], k)
    if any(name in data for name in ATT_POOL):
        for (lo, hi), (n, k) in zip(ATT_POOL_BANDS, att_pool_counts(data), strict=True):
            add({"cell": "pooled", "est": "att", "band": f"att [{lo:g}F_att, {hi:g}F_att)"}, n, k)
    for row, rejected in zip(rows, holm([r["p"] for r in rows]), strict=True):
        row["filed"] = bool(rejected and row["coverage"] < COVERAGE_BAR)
    rep["rule4"] = rows


def _d6_stratum(data: dict[str, dict[str, np.ndarray]], rep: dict[str, Any]) -> None:
    """D6's stratum rules on the run, reported (:data:`D6_CELL_ALPHA`, :data:`RULE4_NULL`)."""
    stratum = BAND_BY_NAME["stratum"]
    cells = []
    for grp, members in stratum.members.items():
        for cell_name, est in members:
            if cell_name not in data:
                continue
            cell = BY_NAME[cell_name]
            z = arrays(cell, data[cell_name], est)
            mask = stratum.mask(z, cell.floor(est)) & supported(z)
            n, k = int(mask.sum()), int((mask & covers(z)).sum())
            if n >= D6_CELL_MIN:
                p = float(stats.binom.cdf(k, n, STRATUM_BAR))
                cells.append({"rule": "d6-cell", "cell": cell_name, "est": est, "group": grp})
                cells[-1] |= {"n": n, "coverage": k / n, "p": p}
    for row, rejected in zip(cells, holm([r["p"] for r in cells], D6_CELL_ALPHA), strict=True):
        row["rejected"] = rejected
    pooled = []
    for grp in stratum.members:
        got = _pooled(data, stratum, grp)
        if got["n"]:
            k = round(got["coverage"] * got["n"])
            p = float(stats.binom.cdf(k, got["n"], RULE4_NULL))
            pooled.append({"rule": "d6-pooled", "group": grp, "p": p} | got)
            pooled[-1]["cp_above_bar"] = bool(got["cov_ci"][0] >= COVERAGE_BAR)
    for row, rejected in zip(pooled, holm([r["p"] for r in pooled]), strict=True):
        row["rejected"] = rejected
    rep["d6_stratum"] = cells + pooled


def _fmt(x: Any, p: int = 3) -> str:
    return f"{x:.{p}f}" if isinstance(x, float) and math.isfinite(x) else str(x)


def print_report(report: dict[str, Any]) -> None:
    """The gate tables and the verdict."""
    gated = (
        "implementation",
        "calibration",
        "coverage",
        "bands",
        "att_pool",
        "att_rule1",
        "rule3",
        "sides",
    )
    for g in (*gated, "mutations"):
        print(f"\n{g}")
        for r in report[g]:
            print("  " + " ".join(f"{k}={_fmt(v)}" for k, v in r.items()))
    for g in ("reported", "witnesses", "att_reported", "sensitivity", "d6_stratum", "count_floor"):
        print(f"\n{g}")
        for r in report[g]:
            print("  " + " ".join(f"{k}={_fmt(v)}" for k, v in r.items()))
    print(
        "\nrule 4' filed:",
        [f"{r['cell']}/{r['est']} {r['band']}" for r in report["rule4"] if r["filed"]] or "none",
    )
    print("flagged for diagnosis:", report["flagged"] or "none")
    print("gates:", report["gates"], "verdict:", report["verdict"])


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_jsonable(v) for v in x]
    if isinstance(x, float | np.floating):
        return float(x) if math.isfinite(x) else None
    if isinstance(x, np.integer | np.bool_):
        return x.item()
    return x


# ------------------------------------------------------------------------------------- CLI
def select(names: str | None, block: str) -> list[Cell]:
    """The named cells, or the cells of ``block`` that revision X313 reruns."""
    if not names:
        return [cell for cell in CELLS if cell.block == block and cell.name in RERUN]
    bad = [n for n in names.split(",") if n not in BY_NAME]
    if bad:
        raise SystemExit(f"unknown cells: {bad}")
    return [BY_NAME[n] for n in names.split(",")]


def print_plan(k: int, k_sl: int) -> None:
    """Cells, ``R``, the forecasts, the family, the mutation powers and the cost per shard."""
    for cell in CELLS:
        tag = "gated" if cell.gated else "reported"
        print(f"{cell.name:22s} {cell.kind:5s} R={cell.R:6d} {tag:8s} {cell.estimands}")
    print(f"cells {len(CELLS)}, replicates {sum(c.R for c in CELLS)}")
    each = forecasts()
    for key, f in each.items():
        print(f"  {key:44s} pass {f.pass_probability:.4f} expected {f.expected:8.0f}")
    print(f"family {family(each):.4f} (bar {FAMILY_BAR})")
    for name in RERUN_MUTATIONS:
        print(f"power {name}: {mutation_power(name):.4f}")
    for item, why in PENDING.items():
        print(f"pending {item}: {why}")
    for block, shards in (("core", k), ("sl", k_sl)):
        U = units(select(None, block))
        _mine, load = shard(U, 1, shards)
        print(f"block {block}: core-hours {sum(load) / 3600:.1f}")
        for i in range(1, shards + 1):
            mine, _ = shard(U, i, shards)
            n = sum(u[2] - u[1] for u in mine)
            print(
                f"  shard {i}/{shards}: {len(mine)} units, {n} replicates, {load[i - 1] / 3600:.1f} core-h"
            )


def _pool(work: Any, tasks: Sequence[Any], jobs: int) -> Iterable[Any]:
    """``work`` over ``tasks`` in ``jobs`` processes, in the order that they finish."""
    if jobs == 1:
        return map(work, tasks)
    import multiprocessing as mp

    pool = mp.get_context("fork").Pool(jobs, maxtasksperchild=20)
    return pool.imap_unordered(work, tasks)


def main(argv: Sequence[str] | None = None) -> None:
    """Command-line entry: ``run``, ``status``, ``plan``, ``truths``, ``carry``, ``shares`` and
    ``summarize``."""
    p = argparse.ArgumentParser(prog="python -m tests.studies.sparse_arm_support")
    commands = ("run", "status", "plan", "truths", "carry", "shares", "summarize")
    p.add_argument("command", choices=commands)
    p.add_argument("--output", type=Path)
    p.add_argument("--block", choices=BLOCKS, default="core")
    p.add_argument("--shard", default="1/1")
    p.add_argument("--shards", type=int, default=4)
    p.add_argument("--sl-shards", type=int, default=3)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--cells")
    p.add_argument("--reps", type=int)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--head")
    p.add_argument("--allow-partial", action="store_true")
    p.add_argument("--json", type=Path)
    p.add_argument("--carried", type=Path, help="the F18 units of the cells not rerun")
    p.add_argument("--carry", type=Path, help="the files that carry wrote")
    a = p.parse_args(argv)
    if a.command == "plan":
        print_plan(a.shards, a.sl_shards)
        return
    if a.command == "truths":
        print(f"max |recomputed - recorded| = {truth_error():.3g}")
        return
    if a.command == "shares":
        check_pins()
        print(json.dumps({"provenance": provenance()}), flush=True)
        for name, fits in SHARE_FITS.items():
            tasks = [(name, i, min(i + 200, fits)) for i in range(0, fits, 200)]
            total = dict.fromkeys(ATT4, 0)
            for got in _pool(share_unit, tasks, a.jobs):
                total = {est: total[est] + got[est] for est in ATT4}
            row = {est: {"labelled": x, "fits": fits} for est, x in total.items()}
            print(json.dumps({name: row}), flush=True)
        return
    if a.output is None:
        raise SystemExit("--output is required")
    if a.command == "carry":
        if a.carried is None:
            raise SystemExit("carry needs --carried")
        check_pins()
        meta = provenance()
        if not meta["head"] or meta["dirty"]:
            raise SystemExit(f"run guard: the tree must be a clean checkout at a commit: {meta}")
        root = a.output / key_of(meta["head"], False)
        kept = [
            c
            for c in CELLS
            if c.name not in RERUN and (not a.cells or c.name in a.cells.split(","))
        ]
        kept.sort(key=lambda c: -COST[c.kind])
        for row in _pool(
            carry_cell,
            [(str(a.carried), str(root), c.name, json.dumps(meta)) for c in kept],
            a.jobs,
        ):
            print(time.strftime("%H:%M:%S"), json.dumps(_jsonable(row)), flush=True)
        return
    if a.command == "summarize":
        check_pins()
        head, data = load(a.output, a.head, a.allow_partial, a.smoke, a.carried)
        if a.carry is None and not a.allow_partial:
            raise SystemExit("summarize needs --carry, the proof of the carried cells")
        proof = None
        if a.carry is not None:
            proof = load_carry(a.carry, head)
        report = summarize(data, proof) | {"head": head, "partial": a.allow_partial}
        print_report(report)
        if a.json is not None:
            a.json.write_text(json.dumps(_jsonable(report), indent=1) + "\n")
        return
    i, k = map(int, a.shard.split("/"))
    if (a.cells or a.reps is not None) and not a.smoke:
        raise SystemExit("run guard: --cells and --reps are for smoke runs (add --smoke)")
    mine, _load = shard(units(select(a.cells, a.block), a.reps), i, k)
    meta = provenance()
    root = a.output / key_of(meta["head"] or "nohead", a.smoke)
    if a.command == "status":
        done = [u for u in mine if unit_path(root, *u).exists()]
        n_done, n_all = sum(u[2] - u[1] for u in done), sum(u[2] - u[1] for u in mine)
        print(
            f"{a.block} shard {i}/{k} at {root.name}: units {len(done)}/{len(mine)}, "
            f"replicates {n_done}/{n_all}"
        )
        return
    check_pins()
    if not a.smoke and PENDING:
        raise SystemExit(f"run guard: the registered run waits on {PENDING} (PENDING)")
    if not a.smoke and inputs()["ct_shares"] is None:
        raise SystemExit("run guard: the inputs hold no expected label share (ct_shares)")
    if not a.smoke and (not meta["head"] or meta["dirty"]):
        raise SystemExit(f"run guard: the tree must be a clean checkout at a commit: {meta}")
    print(
        f"{time.strftime('%H:%M:%S')} {a.block} shard {i}/{k}: {len(mine)} units, {meta}",
        flush=True,
    )
    tasks = [(str(root), *u, json.dumps(meta)) for u in mine]
    tasks.sort(key=lambda t: -unit_cost((t[1], t[2], t[3])))
    results = _pool(run_unit, tasks, a.jobs)
    for n, (name, ua, ub, cpu, n_err, what) in enumerate(results, 1):
        if what == "done":
            print(
                f"{time.strftime('%H:%M:%S')} {n}/{len(tasks)} {name} {ua}-{ub} "
                f"cpu/rep {cpu / (ub - ua):.3f}s errors {n_err}",
                flush=True,
            )
    print(f"{time.strftime('%H:%M:%S')} {a.block} shard {i}/{k} finished", flush=True)


def truth_error() -> float:
    """The largest gap between a recomputed truth and :data:`INPUTS`' over every cell."""
    from tests.studies import cluster_mass_concentration as cmc

    d2_truths = cmc.inputs()["truths"]
    worst = 0.0
    for cell in CELLS:
        got = laws.law_truths(cell.law, d2_truths)
        recorded = inputs()["truths"][cell.name]
        worst = max(worst, *(abs(got[e] - recorded[e]) for e in cell.estimands))
    return worst


if __name__ == "__main__":
    main()
