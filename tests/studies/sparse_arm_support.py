r"""The registered study ``sparse-arm-support`` (X151-F5 plan section 7, revisions 5 to 5.2, and
revision F18).

The study reads the shipped sparse-arm rule on the laws of development studies D5 and D6 (plans
repository, ``rows/X151/fixes/F5/``), on its own seed streams, through the library's own
correction, label and interval. :mod:`tests.studies.sparse_arm_support_laws` holds the laws, the
truths and the fit; every number this module reads from D5 and D6 is in
``sparse_arm_support_inputs.json`` (:data:`INPUTS`), with the plans commit and the unit
directories it came from.

**Revision F18** (X151-F18 plan steps 6 and 7, carrying X151-F5 0.2.12's replacement; the
declaration is ``rows/X151/fixes/F18/step6/declaration.md`` in the plans repository). It reruns
every cell on fresh seeds under the calibrated variance (R1s, k 20) and the shipped constants,
and adds F18 step 7's cells (:func:`_cells`): gated, ``scale_L0.0065_noid``,
``scale_L0.0065_id``, ``scale_rigidQ`` (card O-4: gated at its sized ``R`` of 2,000),
``scale_noise30`` and ``ladder_n4000``, each on EY1 and the ATE in :data:`CALIBRATION`; reported,
``scale_IS`` (card O-3, ``F_is`` 160), ``A3_ATT`` (Eric 2026-12-21: its ATT contrasts are
reported with their 3% SE shortfall, a stated limit), ``SL_scale``, ``scale_n32000`` and
``DRTMLE_scale``; and the calibration controls ``M1_identity`` (counted) and ``M2_shuffled``,
``M3_complement`` and ``null_v_only`` (reported witnesses, :data:`REPORTED_CONTROLS`). Every new
gate reads the registered lower ends (X151-F5 plan 6.1), not F18 step 7's point text. Each gated
cell's ``R`` is the smallest multiple of 400 at which every gated reading of the cell passes with
predictive probability at least :data:`SIZING_TARGET` (:func:`sized_R`, from :data:`DECLARED_R`,
at most :attr:`Cell.n_max`, else ``n_max`` where B-1's plug-in reaches :data:`B1_PASS`). The
forecasts read D-F18-2's held block at the shipped constants (:data:`INPUTS`); the fresh pilots'
read (X151-F5 0.2.12 plan 5.7, wave 1) replaced the readings of the eight cells it read, and
sized each at its base ``R``, and the fresh ATT read (design review 1, B-1; the declaration's
section 5.1) added 2,400 draws a cell to the ATT gates' inputs. ``run`` refuses a registered run
while :data:`PENDING` names anything; nothing is pending. Revision
5.2's ``A0`` control cannot fire at ``CLUSTER_ARM_ALLOWANCE`` 0 (X151-F5 diagnosis review 1,
B-1), its ``raw`` control fires with probability 0.001 under the calibrated variance and
``wrong_arm``'s newly supported fits cover (0.944): ``uncal``, ``bare`` (the 0.2.11 interval)
and the labelled-share ``wrong_arm`` (a wiring witness) replace them (:data:`MUTATIONS`; the
declaration's departures D-7 to D-11). The factor alone no longer fires a coverage gate; it is
reported (``factor``, :func:`_witnesses`), and its counted witnesses are the library's
``tests/unit/test_arm_leverage.py`` and ``test_arm_leverage_derived.py``.

**Pins** (:data:`PINS`, checked against the library by ``run``, recorded in every checkpoint and
checked again by ``summarize``). The leverage correction's HC2 allowance ``b = 0``
(``ARM_LEVERAGE_ALLOWANCE``); the floor ``F = 20`` on a cross-fitted fit and ``F_is = 160``
in sample (``ARM_SUPPORT_FLOOR``, ``ARM_SUPPORT_FLOOR_IN_SAMPLE``); the ATT and ATC floor
``F_att = 24`` (``ATT_ARM_FLOOR``), so a cross-fitted ATT or ATC reads ``max(F, F_att) = 24`` and
an in-sample one keeps ``F_is`` (:meth:`Cell.floor`, as ``estimand_floor`` reads it); the
clustered allowance ``CLUSTER_ARM_ALLOWANCE``, which X151-F5 0.2.12's selection set to 0 (no
clustered term; the bracket at ``(z^2 + 1) / 2 = 2.4207...`` before it), with no transfer and no
cluster label (``CLUSTER_ARM_SHAPE`` is the bracket, inert at 0; the library no longer has a
cluster label). :data:`SWITCHES` pins that selection's switches: the derived factor
(``ARM_LEVERAGE_EXACT``) with the degrees-of-freedom cap in the ``"weighted"`` scope. The
committed record ran on these pins; the record it replaced ran on the bracket at 2.42 and the
first-order factor. Labels and bands read the label
count ``c_lab``, which on an ATT pools the control block with the flat block of the treated arm;
the correction reads the factor count ``c_fac``, the cluster-level count on a clustered fit.

**Replicate.** Each fit runs under a probe (:class:`Probe`) that records the library's
``arm_counts`` and ``with_arm_leverage`` calls and passes them through. From the recorded call the
probe replays ``with_arm_leverage`` through the library's own function at the shipped constants
(parity) and under each mutation (:data:`VARIANTS`), so every reading below comes from the stored
replicates at no extra fit:

- ``wrong_arm``: each arm mean reads the other arm's count (mutation 3);
- ``att_weight``: the ATT counts recomputed with the control weight ``1/(1 - g)`` in place of
  ``g/(1 - g)`` (mutation 4);
- ``weights_ignored``: every count recomputed with unit sampling weights (mutation 5, control 4);
- ``hc2``: the HC2 coefficient ``b = -1`` (sensitivity 2, reported);
- ``row_factor``: the row count in place of the cluster count in the factor (sensitivity 6,
  reported).

The uncorrected interval is the recorded estimate before the correction. :func:`derived` reads
two more from the stored fields (:data:`DERIVED`): ``uncal``, the shipped interval with its
variance at the raw propensity (half width over the root of the calibration's ``shift``), and
``bare``, the uncorrected interval at the raw propensity (neither fix). A replicate
is *supported* when the shipped estimate supplies inference and is not labelled
``sparse_arm_plugin``; it *covers* when it is supported and its interval holds the truth. An
interval the library refuses (:class:`~cleverly.exceptions.CapabilityError`) is NaN and never
covers.

**Cells** (:data:`CELLS`; plan rev 5's blocks re-picked at ``F = 20`` from D6's arm A2, the
shipped rule, and D5's arm ``b0`` where D6 did not run the cell). Gated: the calibration and
coverage cells and the cells of the bands, at the ``R`` below, and the ATT gates' eight cells
(:data:`ATT_POOL`; scope E1, Eric 2026-12-16): D7's gated cells less the families D7's rule 4'
filed. Of them ``L0.01_noid``, ``L0.03_noid``, ``ATT15_0.85_noid``, ``ATT15_0.8_noid`` and
``SATT0.03_3`` run at D7's ``R`` with D7's laws (plans commit ``f6b729424``,
``rows/X151/fixes/F5/d7``) and gate only through the ATT gates; ``L0.01_noid``'s other
estimands stay reported (X151-F17). Reported at D7's ``R`` (:data:`ATT_FILED`): ``mix6_noid``,
``ATT6_0.9_noid`` (X151-F15, one law), ``SATT0.015_3`` and ``SATT0.02_4`` (X151-F16), read in
D7's twelve-cell pool. Reported at 2,000: ``L0.01_id``, control 4 (``C4``), the residual
families, the default-learner cell (``SL_L0.02_noid``) and the scale cells (``n = 8000``, rev
4.1); at 4,000, ``ct_equal100`` and ``iid_equal100_noid``, which gate only through rule 3', and
``iid_equal100`` runs at 8,000: the rule 3' cells at twice their ``R`` (Eric 2026-12-16). Each
cell's design weight in a pool is its first ``N`` replicates. ``R`` is a multiple of 400 and of
the cell's checkpoint unit; outside the ATT gates and rule 3' it is the smallest that gave a
family-wise predictive pass of 0.951 before the ATT floor (see **Family**), from a base of 4,000
on every gated cell.

**Gates** (:func:`summarize` prints each and the verdict):

- **implementation**: every unit ran at :data:`PINS`; parity, the shipped interval equals the
  replay at the shipped constants in every replicate; safety, a fit is labelled exactly when its
  ``c_lab`` is under its floor, wherever the uncorrected estimate supplies inference and the
  counts are finite. Under the floor a fit whose status outranks ``sparse_arm_plugin`` (by
  ``precedent_status``, ``few_cluster_plugin`` for one) counts as labelled; the safety row reports
  how many did (``outranked_below_floor``).
- **calibration** (:data:`CALIBRATION`): the supported coverage's 99% Clopper-Pearson lower end is
  at least :data:`COVERAGE_BAR`, and the 99% percentile bootstrap lower end (:data:`B` resamples)
  of the SE ratio ``mean(hw) / sd(psi)`` over the supported fits is at least :data:`RATIO_BAR`,
  ``hw`` the interval's half width over its ``t(df)`` quantile.
- **coverage** (:data:`COVERAGE`): the coverage clause alone. Each reading also reports the SE
  ratio, point and 99% bootstrap lower end, without gating it.
- **bands** (:data:`BANDS`), each per group (contrast, arm mean; the ATT is not banded): the
  boundary band ``c_lab`` in ``[F, 2F)`` and the near-floor band ``[F, 4F/3)`` at
  :data:`COVERAGE_BAR`, and the clustered stratum, the supported fits with ``c_fac < F``, at
  :data:`STRATUM_BAR`. Each pools its members' supported fits in range.
- **ATT pool** (:data:`ATT_POOL`, D7's rule 2' on scope E1): the supported ATT fits of the eight
  cells, each read on its first ``N`` replicates, ``N`` D7's ``R`` for it, pooled in the bands
  ``c_lab`` in ``[F_att, 2F_att)`` and ``[2F_att, inf)`` (:data:`ATT_POOL_BANDS`). From the top
  down a band of fewer than :data:`ATT_POOL_MIN` fits merges with the band below. Each merged
  band's 99% Clopper-Pearson lower end must reach :data:`COVERAGE_BAR`, and the one-sided
  binomial tests against :data:`ATT_POOL_NULL` (0.945, Eric's 2026-12-10 choice: the E4 amendment,
  non-inferiority to 0.95 within 0.005), Holm at :data:`ATT_POOL_ALPHA`, must not reject
  (:func:`att_pool_judge`). The weights mirror D7's. Not members: the filed families
  (:data:`ATT_FILED`), ``SATT0.01_3`` and ``S0.01_4`` (X151-F16), the clustered ATT, the in-sample
  ATT and the ATT cells D7 did not gate.
- **ATT rule 1'** (D7's per-cell rule, :func:`att_rule1`): on each of the eight cells the bands
  ``[F_att, 2F_att)``, ``[2F_att, 4F_att)``, ``[4F_att, inf)`` and ``[F_att, 4F_att/3)``
  (:data:`ATT_RULE1_BANDS`) on its first ``N`` replicates; each band of at least
  :data:`ATT_RULE1_MIN` supported fits tests ``binom.cdf(x, n, ATT_RULE1_NULL)`` (0.935), one Holm
  family at :data:`ATT_RULE1_ALPHA`, and none may reject.
- **rule 3'** (:data:`RULE3_CELLS`): (a) on every estimand, the law average of the share with
  ``c_lab`` at or above the estimand's floor (``F_att`` on the ATT), ``((iid_equal100 + iid_equal100_noid) / 2 + ct_equal100) / 2``, is at least
  :data:`RULE3_SHARE`; (b) on ``iid_equal100_noid`` the width multiplier (shipped over
  uncorrected) has median at most :data:`RULE3_MEDIAN` and 90th percentile at most
  :data:`RULE3_P90`; (c) ``ct_equal100``'s multiplier and coverage are reported.
- **mutations** (:data:`MUTATIONS`), each must show its failure: ``bare`` fails the near-floor
  band and ``uncal`` the stratum, each in at least one group (the band's gate fails);
  ``att_weight`` (``mix6_noid`` ATT) reads a mutated coverage whose 99% lower end is under
  :data:`COVERAGE_BAR` on the fits it newly supports (labelled under the shipped rule), at least
  :data:`NEWLY_SUPPORTED_MIN` of them; ``wrong_arm`` lowers ``L0.02_id`` EY1's labelled share by
  at least :data:`WRONG_ARM_SHARE_DROP` (its newly supported fits' coverage is reported);
  ``weights_ignored`` on ``C4`` EY1 lowers the labelled share by at least :data:`C4_SHARE_DROP`
  with a median width ratio (shipped over mutated) of at least :data:`C4_WIDTH_RATIO`; M1
  (:func:`calibration_control`, on ``scale_L0.0065_noid``'s first ``R`` draws) narrows the
  interval to at most :data:`CONTROL_WIDTH_BAR` of the shipped width on EY1 and the ATE.
  ``wrong_arm`` and ``weights_ignored`` show a change in the label count, not a coverage
  failure. ``ATT6_0.9_noid`` replicates ``mix6_noid``'s law on its own seeds.
- **reported witnesses** (``witnesses``, :func:`_witnesses`, never gated): ``factor``, the
  near-floor band under the uncorrected interval, its median width multiplier and the share of
  fits whose multiplier is at most 1 (a dead factor; it reads 0 when the factor works); M2 and M3
  (level sets fitted on shuffled ranks, and against ``1(A != a)``, each rescaled on the true
  indicator), their paired width ratio, SE ratio and coverage; the null (the correct parametric
  propensity, ``R`` 2,400), its SE ratio's point and 99% interval against :data:`NULL_BAND` and
  the mean root of its ``shift``.

**The F18 verdict is FAIL, with a stated exception** (Eric 2026-12-22; owner X313). The
declared safety check fails on 488 of 710,000 fits, all in ``ct_equal100``. The library labels a fit
when ``c_lab`` is under its floor or when an arm is under the count floor
(``ARM_LEVERAGE_COUNT_FLOOR``); the declared check and rule 3' (a) state the first rule only. Both
stay as declared, and so does the verdict. :func:`post_hoc`, written after the verdict was known and
read by no gate, reads them on both rules: safety has 0 mismatches, and rule 3' (a) misses 0.99 on
the ATE and the ATT. So the study does not pass on the corrected reading either. A later revision
should declare both rules and read the saved ``concentrated`` (:data:`LATER_FIELDS`), which these
units lack.

**Deviations from plan section 7 and D6.** Plan rev 5.2 reports the near-floor band and the
clustered stratum without gating them; this study gates the near-floor band at a 99%
Clopper-Pearson lower end of at least :data:`COVERAGE_BAR` and the pooled stratum at
:data:`STRATUM_BAR`. D6 gated the stratum per cell (a one-sided binomial test against 0.935, Holm
at :data:`D6_CELL_ALPHA`, members of at least :data:`D6_CELL_MIN` fits) and pooled (a 99% lower
end of at least 0.92 and a Holm test against :data:`RULE4_NULL`). The pooled gate here is stricter
than D6's pooled lower end; D6's per-cell test is not gated. Both of D6's rules are read on the
run and reported (``d6_stratum``). The ATT pool reads D7's rule 2' on two bands, where D7 pooled
three (``[F_att, 2F_att)``, ``[2F_att, 4F_att)``, ``[4F_att, inf)``): about 0.617 against 0.609
on D7's twelve cells, immaterial. Reported (``att_reported``): D7's twelve-cell pool judged as
D7 judged it, the eight cells' pooled ``[F_att, 4F_att/3)`` band and D7's twelve cells' (D7 read
that band, ``[24, 32)``, at 0.933 on its twelve cells). Rule 4' reads every ATT cell and band. Between ``F = 20`` and
``F_att = 24`` ``mix6_noid`` and ``ATT6_0.9_noid`` lose about 360 supported fits. The
development counts of the ATT calibration and coverage readings and of their expected supported
counts are D5's and D6's at ``F = 20``: those cells had at most 2 of 2,000 fits in ``[20, 24)``.

Reported: every other reading, the sensitivities ``hc2`` and ``row_factor`` on the bands and on
``ATT30_0.8_id``, rule 3' (c), D6's stratum rules, and rule 4'. Rule 4' reads every cell-estimand
in :data:`CELLS`, gated and reported, as a whole cell and per band (the stratum where the cell is
clustered), and every pooled band per group, in one Holm family at 0.05: a reading whose
one-sided binomial test against :data:`RULE4_NULL` rejects and whose point coverage is under
:data:`COVERAGE_BAR` is filed. Filing is reporting; it gates nothing. The pooled ATT bands join
the family. D7's rule 4' (the Holm test alone) filed ``SATT0.015_3``, ``SATT0.02_4`` and ``mix6_noid``'s
ATT (X151-F15, F16, accepted by Eric 2026-12-16). Here they are reported at D7's ``R``; this rule
also needs a point coverage under the bar, so it files only those that read under it.

**Not claimed.** The small clustered ATT stratum (about 100 fits; report-only) and any clustered
band of fewer than 200 fits (``L0.01_id`` ATE and EY1 among them) are outside the claim and reported only.
The ATT and the ATC with ``c_lab`` under ``F_att = 24`` are labelled, and the k=6 mixture and
steep-tail ATT families D7's rule 4' filed (X151-F15, F16) are reported, not claimed. The steep-tail
families ``S0.01_4`` and ``SATT0.01_3`` (X151-F16) and the floor cells ``L0.01_id`` and
``L0.01_noid`` (X151-F17) are reported, not claimed. Near-floor unclustered half widths are not
claimed calibrated: those cells gate coverage alone, and in development ``L0.02_noid`` read SE
ratios of 0.922 on the ATE (bootstrap sd 0.0072, coverage 0.9445) and 0.917 on EY1 (0.0076,
0.9429).

**Family.** :func:`forecasts` gives each gated reading's pass probability under the Jeffreys
predictive from its forecast reading (revision F18: D-F18-2's held block, 600 draws a cell, at the
shipped constants, with the pilots' and the ATT read's refiles below): a coverage clause by the
beta-binomial at the run's expected supported count ``R * share``, an SE-ratio clause by the normal
predictive, a band at the summed expected count of its members, rule 3' (a) by simulation
(:data:`POWER_SEED`) and (b) by the normal predictive, the ATT pool and ATT rule 1' by simulation
(:func:`att_pool_pass`, :func:`att_rule1_pass`), and each counted mutation's power
(:func:`mutation_power`, at least :data:`MIN_POWER`; ``weights_ignored`` is deterministic on the
counts and read in the smoke). The pilot cells read the fresh pilots (a scale cell its 1,200 fresh
draws alone, the others held and fresh together). The ATT gates read held and fresh together (3,000
draws a cell on the E1 eight and the three rule 3' cells: the declaration's ATT input read, stream
``[18, 8, root, rep]``; D7's four filed cells keep the held block). :func:`family` multiplies them:
predictive 0.525, against :data:`FAMILY_BAR` (0.95); with every filed point taken as the truth (the
run's own sampling noise only) the same product is plug-in 0.982. Every gated reading but one
forecasts at least :data:`SIZING_TARGET`: ATT rule 1' at 0.914 (plug-in 0.990), a minimum over the
Holm-tested bands of the eight E1 cells, each read by its Jeffreys predictive. Rule 1' rejects no
band on the refiled counts, ``L0.01_noid``'s ``[F_att, 2F_att)`` band reads 756 of 791 (0.956), and
rule 3' (a)'s law share on the ATT reads 0.9943, so by the declaration's filed rule there is no
shortfall and the run goes ahead at E1's ``R`` with both forecasts stated (the 12-16 precedent).
Without ATT rule 1' the product is 0.575. On the 600 held draws alone the two ATT gates had read
0.462 and 0.731 and the family 0.191.

**Seeds.** Replicate ``r`` of cell ``c`` spawns two children of
``SeedSequence([crc32("sparse-arm-support|" + c), r])`` (:func:`replicate_seeds`): the draw's
generator and the fit's ``random_state``. The bootstrap of each reading draws from
``crc32("sparse-arm-support-boot|<cell>|<est>")``, the forecasts from :data:`POWER_SEED`.

**Checkpoints.** ``run`` writes each unit of the cell's :attr:`Cell.unit` replicates atomically to
``<output>/<head12>/<cell>/<a>-<b>.npz`` and skips units whose file exists. The run guard refuses
a dirty tree and partial selections; ``--smoke`` permits both, under ``smoke-<head12>``.
``summarize`` refuses units from more than one HEAD, another seed prefix or other pins, and
incomplete cells unless ``--allow-partial``.

**Cost.** :data:`COST` holds the CPU seconds per replicate by kind, probe included. The core
block (every cell but the default learners') is about 11.4 core-hours, and the ``sl`` block,
2,000 SuperLearner fits at n = 2,000 and 400 at n = 8,000, about 114; the ``plan`` command
prints each shard's load.

.. code-block:: bash

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
      python -m tests.studies.sparse_arm_support run --output <dir> --block core --shard 1/4 --jobs 4
    python -m tests.studies.sparse_arm_support status --output <dir> --block core --shard 1/4
    python -m tests.studies.sparse_arm_support plan --shards 4
    python -m tests.studies.sparse_arm_support summarize --output <dir> --json <file>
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

STUDY: Final[str] = "sparse-arm-support"
#: D5's and D6's truths and readings (module docstring).
INPUTS: Final[Path] = Path(__file__).with_name("sparse_arm_support_inputs.json")
#: The replicate seed stream's prefix; no other study hashes it.
SEED_PREFIX: Final[str] = STUDY
#: The bootstrap stream's prefix.
BOOT_PREFIX: Final[str] = "sparse-arm-support-boot"
#: The forecasts' seed.
POWER_SEED: Final[int] = 20261210
#: Draws of the rule 3' (a) forecast.
POWER_DRAWS: Final[int] = 200_000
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
#: Step 7's sizing (X151-F5 0.2.12 ``diagnosis-5c.md`` section 6, review 1 M-3): each gated
#: reading's predictive pass at the registered ``R`` is at least :data:`SIZING_TARGET`, ``R`` a
#: multiple of :data:`R_STEP` and at most the cell's :meth:`Cell.n_max`.
SIZING_TARGET: Final[float] = 0.95
#: B-1 (X151-F5 plan 6.2): each gated reading's plug-in pass at its registered ``R``.
B1_PASS: Final[float] = 0.90
#: X151-F5 plan 6.2's ``N_max``: 6,000 draws on the n = 8,000 scale cells, 12,000 elsewhere.
N_MAX: Final[int] = 12_000
N_MAX_SCALE: Final[int] = 6_000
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
    "CLUSTER_ARM_ALLOWANCE": 0.0,
    "CLUSTER_ARM_TRANSFER": False,
    "CLUSTER_ARM_LABEL": False,
}

#: X151-F5 0.2.12's selected switches (step 5e): the derived factor, the bracket shape (inert at
#: ``CLUSTER_ARM_ALLOWANCE`` 0), the weighted scope of the degrees-of-freedom cap. The record's own
#: ``pins`` predate them, so they are checked beside :data:`PINS` rather than inside it.
SWITCHES: Final[dict[str, bool | str]] = {
    "ARM_LEVERAGE_EXACT": True,
    "CLUSTER_ARM_SHAPE": "bracket",
    "ARM_DF_CAP_SCOPE": "weighted",
}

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

    @property
    def n_max(self) -> int:
        """The most draws step 7's sizing registers (X151-F5 plan 6.2's ``N_max``): 6,000 on an
        n = 8,000 cell, 12,000 elsewhere (``ladder_n4000`` included)."""
        n = int(self.law.get("J", laws.J)) * int(self.law.get("M", laws.M))
        return N_MAX_SCALE if n >= 8000 else N_MAX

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
#: The scale law (plan rev 4.1; F18 step 7's added cells read it): n = 8,000 on 400 clusters
#: of 20, 120 high clusters at 0.9 and the rest at 0.0065.
SCALE: Final[dict[str, Any]] = _mix(120, 0.9, 0.0065, J=400, M=20)
#: A3_ATT's estimands: the ATT of each arm against arm 0.
A3_ATT: Final[tuple[str, ...]] = ("att[1.0 vs 0.0]", "att[2.0 vs 0.0]")
EY1_ATE: Final[tuple[str, ...]] = ("ate", "ey1")
#: Each gated cell's base ``R`` before step 7's sizing (:func:`sized_R`): revision 5.2's, and
#: F18 plan step 7's 2,000 on the cells it adds.
DECLARED_R: Final[dict[str, int]] = {
    "L0.02_id": 10400,
    "L0.02_noid": 6000,
    "L0.03_id": 4000,
    "L0.04_id": 4000,
    "L0.12_id": 4000,
    "iid_equal100": 8000,
    "SATT0.02_3": 9200,
    "ATT30_0.8_noid": 4000,
    "ATT30_0.6_noid": 4000,
    "ATT30_0.9_noid": 4000,
    "ATT30_0.7_id": 4400,
    "ATT30_0.8_id": 4400,
    "ATT30_0.85_id": 9600,
    "L0.01_noid": 2400,
    "L0.03_noid": 2400,
    "ATT15_0.85_noid": 4800,
    "ATT15_0.8_noid": 4800,
    "SATT0.03_3": 2400,
    "A3": 8400,
    "A3_0.12": 9200,
    "IS_S0.03_3": 8800,
    "IS_iid_equal100_noid": 7600,
    "scale_L0.0065_noid": 2000,
    "scale_L0.0065_id": 2000,
    "scale_rigidQ": 2000,
    "scale_noise30": 2000,
    "ladder_n4000": 2000,
}
#: What the registered run still waits on, each with its reason: ``run`` refuses a registered
#: run while any is pending. The fresh pilots' read (X151-F5 0.2.12 plan 5.7, wave 1) sized
#: every pilot cell at its base ``R``, and the fresh ATT read (design review 1, B-1: the
#: declaration's "ATT input read", stream ``[18, 8, root, rep]``) refiled ``att_pool``,
#: ``att_rule1`` and ``rule3``'s shares from held and fresh draws, with no shortfall.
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
        Cell("iid_equal100", IID, ATT4, 10400, g, clustered=True),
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
        # rule 3''s reported cells at twice the reported R (Eric 2026-12-16, rule 3' (a) on the ATT)
        Cell("ct_equal100", CT, ATT4, 2 * R_REPORTED, r, clustered=True),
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
    # revision F18 (F18 plan step 7): gated, R sized by the fresh pilots' read (wave 1: each at
    # its base R); scale_rigidQ is gated under card O-4 (its sized R is at most 6,000)
    sc = "scale"
    out += [
        Cell("scale_L0.0065_noid", SCALE, ID3, 2000, g, kind=sc),
        Cell("scale_L0.0065_id", SCALE, ID3, 2000, g, clustered=True, kind=sc),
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
        # DRTMLE_scale ran while DRTMLE calibrated its variance, which it no longer does: a rerun
        # measures another interval (provenance.json, "not_shipped").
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
#: Rule 3''s cells: (a) reads all three, (b) the no-id control, (c) ``ct_equal100``.
RULE3_CELLS: Final[tuple[str, ...]] = ("iid_equal100", "iid_equal100_noid", "ct_equal100")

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
    "uncal": "stratum band, either group (variance at the raw propensity)",
    "weights_ignored": "C4/ey1",
    "M1": "M1_identity, ey1 and ate (paired width ratio)",
}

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
    "varies",
    "parity",
    "outranked",
    "raw_lo",
    "raw_hi",
    "shift",
)
#: Saved from the runs after revision F18's: whether the shipped record is at its count floor
#: (``LeverageCorrection.concentrated``). :func:`arrays` reads NaN on units without it.
LATER_FIELDS: Final[tuple[str, ...]] = ("concentrated",)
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
    """The library's values of :data:`PINS`, read where the rule reads them.

    The transfer is the ``"transfer"`` clustered shape; the library has no cluster label.
    """
    from cleverly.estimators import _arm_leverage as al

    pins: dict[str, float | bool] = {
        "ARM_LEVERAGE_ALLOWANCE": float(al.ARM_LEVERAGE_ALLOWANCE),
        "ARM_SUPPORT_FLOOR": float(al.sparse_arm_floor(True)),
        "ARM_SUPPORT_FLOOR_IN_SAMPLE": float(al.sparse_arm_floor(False)),
        "ATT_ARM_FLOOR": float(al.ATT_ARM_FLOOR),  # the name estimand_floor reads
        "CLUSTER_ARM_ALLOWANCE": float(al.CLUSTER_ARM_ALLOWANCE),
        "CLUSTER_ARM_TRANSFER": al.CLUSTER_ARM_SHAPE == "transfer",
        "CLUSTER_ARM_LABEL": False,
    }
    return pins


def library_switches() -> dict[str, bool | str]:
    """The library's values of :data:`SWITCHES`."""
    from cleverly.estimators import _arm_leverage as al

    return {
        "ARM_LEVERAGE_EXACT": bool(al.ARM_LEVERAGE_EXACT),
        "CLUSTER_ARM_SHAPE": str(al.CLUSTER_ARM_SHAPE),
        "ARM_DF_CAP_SCOPE": str(al.ARM_DF_CAP_SCOPE),
    }


def check_pins() -> None:
    """Refuse a library whose constants are not :data:`PINS` and :data:`SWITCHES`."""
    got = library_pins()
    if got != PINS:
        raise DataError(f"the library's sparse-arm constants {got} are not the pins {PINS}")
    switches = library_switches()
    if switches != SWITCHES:
        raise DataError(f"the library's 0.2.12 switches {switches} are not {SWITCHES}")


def seed_root(cell: str) -> int:
    """The root of ``cell``'s replicate stream."""
    return zlib.crc32(f"{SEED_PREFIX}|{cell}".encode())


def replicate_seeds(cell: str, rep: int) -> tuple[np.random.Generator, int]:
    """Replicate ``rep``'s draw generator and fit ``random_state``, from separate children."""
    rng_ss, fold_ss = np.random.SeedSequence([seed_root(cell), rep]).spawn(2)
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
        k: type(c)(c.row_factor_count, c.label_count, c.row_factor_count, c.varies_within_clusters)
        for k, c in counts.items()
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


def _concentrated(e: Any) -> float:
    """Whether an arm of the estimate's leverage record is at the count floor; NaN without one."""
    return math.nan if e.leverage is None else float(e.leverage.concentrated)


def aggregate(counts: Sequence[Any], name: str) -> tuple[float, float, float, float]:
    """``(c_lab, c_fac, r_fac, varies)`` as the library reads them: minima over the draws."""
    per = [c[name] for c in counts if c is not None and name in c]
    if not per:
        return math.nan, math.nan, math.nan, math.nan
    return (
        min(c.label_count for c in per),
        min(c.factor_count for c in per),
        min(c.row_factor_count for c in per),
        float(any(c.varies_within_clusters for c in per)),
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
    truth = inputs()["truths"][cell.name]
    rows = {}
    for est in cell.estimands:
        shipped, raw = result[est], estimates[est]
        lo, hi = _ci(shipped)
        lab, sup = _status(shipped)
        c_lab, c_fac, r_fac, varies = aggregate(recorded, est)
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
            "varies": varies,
            "parity": _diff((lo, hi), _ci(replays["shipped"][est])),
            "outranked": float(outranks_sparse(shipped.inference)),
            "shift": _shift(shipped),
            "concentrated": _concentrated(shipped),
        }
        row["raw_lo"], row["raw_hi"] = _ci(raw)
        for v in VARIANTS:
            e = replays[v][est]
            row[f"{v}_lo"], row[f"{v}_hi"] = _ci(e)
            row[f"{v}_lab"], row[f"{v}_sup"] = _status(e)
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
        "meta": np.array(json.dumps({**json.loads(meta), "cell": name})),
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
        "seed_prefix": SEED_PREFIX,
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


def band_counts(band: Band, grp: str) -> tuple[int, int, float]:
    """A band group's forecast ``(n, x)`` and the run's expected count.

    A member's band counts read their own draw count, ``N_bands`` where the reading has one (a
    refiled reading that keeps its held band counts), else ``N``.
    """
    n = x = 0
    N = 0.0
    for cell, est in band.members[grp]:
        d = forecast_reading(cell, est)
        nk, xk = int(d[band.n_key]), int(d[band.x_key])
        n, x = n + nk, x + xk
        N += nk * BY_NAME[cell].R / float(d.get("N_bands", d["N"]))
    return n, x, N


def rule3_share_pass(est: str, R: dict[str, int] | None = None) -> float:
    """Rule 3' (a)'s predictive pass on ``est``, by simulation."""
    R = R or {c: BY_NAME[c].R for c in RULE3_CELLS}
    rng = np.random.default_rng([POWER_SEED, zlib.crc32(est.encode())])
    shares = {}
    for c in RULE3_CELLS:
        d = inputs()["rule3"]["shares"][c][est]
        p = rng.beta(d["x"] + 0.5, d["N"] - d["x"] + 0.5, size=POWER_DRAWS)
        shares[c] = rng.binomial(R[c], p) / R[c]
    law = ((shares["iid_equal100"] + shares["iid_equal100_noid"]) / 2 + shares["ct_equal100"]) / 2
    return float(np.mean(law >= RULE3_SHARE))


def rule3_multiplier_pass(est: str) -> float:
    """Rule 3' (b)'s predictive pass on ``est``, by the normal predictive of each quantile."""
    d = inputs()["rule3"]["multiplier"][est]
    grow = math.sqrt(1 + d["n"] / BY_NAME["iid_equal100_noid"].R)
    med = stats.norm.cdf((RULE3_MEDIAN - d["median"]) / (d["median_sd"] * grow))
    p90 = stats.norm.cdf((RULE3_P90 - d["p90"]) / (d["p90_sd"] * grow))
    return float(med * p90)


def att_pool_pass(reads: dict[str, int] | None = None) -> tuple[float, float]:
    """The ATT pool's predictive pass and expected supported count, by simulation.

    Each member's D7 reading at ``F_att`` (``inputs()["att_pool"]``) gives Jeffreys predictives
    of its two band shares and two band coverages; the run reads ``reads[cell]`` replicates
    (default :data:`ATT_POOL`). Every draw is judged as :func:`att_pool_judge` judges two bands.
    """
    reads = dict(ATT_POOL) if reads is None else reads
    rng = np.random.default_rng([POWER_SEED, zlib.crc32(b"att_pool")])
    n = np.zeros((2, POWER_DRAWS))
    x = np.zeros((2, POWER_DRAWS))
    for cell, R in reads.items():
        d = inputs()["att_pool"][cell]
        rest = d["N"] - d["n1"] - d["n2"]
        s = rng.dirichlet([d["n1"] + 0.5, d["n2"] + 0.5, rest + 0.5], size=POWER_DRAWS)
        n1 = rng.binomial(R, s[:, 0])
        n2 = rng.binomial(R - n1, np.clip(s[:, 1] / (1.0 - s[:, 0]), 0.0, 1.0))
        for j, (nj, k, m) in enumerate(((n1, "x1", "n1"), (n2, "x2", "n2"))):
            p = rng.beta(d[k] + 0.5, d[m] - d[k] + 0.5, size=POWER_DRAWS)
            n[j] += nj
            x[j] += rng.binomial(nj, p)
    return float(np.mean(att_pool_verdicts(n, x))), float(np.mean(n[0] + n[1]))


def att_rule1_pass() -> float:
    """Rule 1''s predictive pass on the ATT gates' cells, by simulation.

    Each band of a member's reading (``inputs()["att_rule1"]``, ``N`` draws) is scaled to the
    run's expected count, the cell read on its first :data:`ATT_POOL` replicates; its coverage
    takes a Jeffreys predictive. A band whose expected count is under :data:`ATT_RULE1_MIN` is not
    tested, as in D7.
    """
    rng = np.random.default_rng([POWER_SEED, zlib.crc32(b"att_rule1")])
    pvals = []
    for cell in sorted(ATT_POOL):
        reading = inputs()["att_rule1"][cell]
        for band, _lo, _hi in ATT_RULE1_BANDS:
            d = reading["bands"][band]
            n = round(d["n"] * ATT_POOL[cell] / reading["N"])
            if n < ATT_RULE1_MIN:
                continue
            p = rng.beta(d["x"] + 0.5, d["n"] - d["x"] + 0.5, size=POWER_DRAWS)
            x = rng.binomial(n, p)
            pvals.append(stats.binom.cdf(x, n, ATT_RULE1_NULL))
    # Holm rejects nothing exactly when the smallest p-value clears alpha / m, as the verdict
    # (:func:`att_rule1`, :func:`holm`) reads it
    smallest = np.min(np.asarray(pvals), axis=0)
    return float(np.mean(smallest > ATT_RULE1_ALPHA / len(pvals)))


def att_pool_verdicts(n: np.ndarray, x: np.ndarray) -> np.ndarray:
    """:func:`att_pool_judge`'s verdict on many two-band readings at once.

    ``n`` and ``x`` have shape ``(2, draws)``, the low band first. Both bands stand, or they
    merge into one, which must reach :data:`ATT_POOL_MIN`.
    """
    n, x = np.asarray(n, float), np.asarray(x, float)
    apart = (n[0] >= ATT_POOL_MIN) & (n[1] >= ATT_POOL_MIN)
    n_low, x_low = np.where(apart, n[0], n[0] + n[1]), np.where(apart, x[0], x[0] + x[1])
    a = (1 - CONFIDENCE) / 2
    with np.errstate(invalid="ignore", divide="ignore"):
        p_low = stats.binom.cdf(x_low, n_low, ATT_POOL_NULL)
        p_high = np.where(apart, stats.binom.cdf(x[1], n[1], ATT_POOL_NULL), 1.0)
        lo_low = np.where(x_low > 0, beta_quantile(a, x_low, n_low - x_low + 1), 0.0)
        lo_high = np.where(apart, beta_quantile(a, x[1], n[1] - x[1] + 1), 1.0)
    m = np.where(apart, 2.0, 1.0)
    ok = np.minimum(p_low, p_high) > ATT_POOL_ALPHA / m
    ok &= np.minimum(lo_low, lo_high) >= COVERAGE_BAR
    ok &= n_low >= ATT_POOL_MIN
    return np.asarray(ok, bool)


@dataclass(frozen=True)
class Forecast:
    """One gated reading's predictive pass probability and expected supported count."""

    pass_probability: float
    expected: float


def forecasts() -> dict[str, Forecast]:
    """Every gated reading's forecast, keyed ``block cell/est`` or ``band group``."""
    out = {}
    for cell, est in CALIBRATION:
        d, N = forecast_reading(cell, est), expected_supported(cell, est)
        p = p_coverage(d["x"], d["nsup"], N) * p_ratio(d["r"], d["sb"], d["nsup"], N)
        out[f"calibration {cell}/{est}"] = Forecast(p, N)
    for cell, est in COVERAGE:
        d, N = forecast_reading(cell, est), expected_supported(cell, est)
        out[f"coverage {cell}/{est}"] = Forecast(p_coverage(d["x"], d["nsup"], N), N)
    for band in BANDS:
        for grp in band.members:
            n, x, N = band_counts(band, grp)
            out[f"{band.name} {grp}"] = Forecast(p_coverage(x, n, N, band.bar), N)
    out["att_pool"] = Forecast(*att_pool_pass())
    out["att_rule1"] = Forecast(att_rule1_pass(), math.nan)
    for est in ATT4:
        out[f"rule3a {est}"] = Forecast(rule3_share_pass(est), math.nan)
        out[f"rule3b {est}"] = Forecast(rule3_multiplier_pass(est), math.nan)
    for name in MUTATIONS:
        power = mutation_power(name)
        if math.isfinite(power):
            out[f"mutation {name}"] = Forecast(power, math.nan)
    return out


def reading_pass(cell: str, est: str, R: int) -> float:
    """One gated reading's predictive pass at ``R`` registered draws (both clauses where gated)."""
    d = forecast_reading(cell, est)
    N = R * float(d["share"])
    p = p_coverage(d["x"], d["nsup"], N)
    if (cell, est) in CALIBRATION:
        p *= p_ratio(d["r"], d["sb"], d["nsup"], N)
    return p


def reading_plugin(cell: str, est: str, R: int) -> float:
    """B-1's plug-in at ``R`` (X151-F5 plan 6.2): the forecast reading's points taken as the truth,
    ``P(CP99 lower >= bar | coverage) * Phi((r - bar) / (sb sqrt(n / N)) - z_.995)``."""
    d = forecast_reading(cell, est)
    N = max(round(R * float(d["share"])), 1)
    p = float(stats.binom.sf(xstar(N) - 1, N, d["x"] / d["nsup"]))
    if (cell, est) in CALIBRATION:
        sf = d["sb"] * math.sqrt(d["nsup"] / N)
        p *= float(stats.norm.cdf((d["r"] - RATIO_BAR) / sf - Z_CONF))
    return p


def sized_R(cell: Cell) -> int | None:
    """Step 7's ``R`` for a gated cell (X151-F5 0.2.12 ``diagnosis-5c.md`` section 6, plan 6.2):
    the smallest multiple of :data:`R_STEP`, at least the cell's base ``R`` (:data:`DECLARED_R`)
    and at most :attr:`Cell.n_max`, at which every gated reading of the cell passes with
    predictive probability :data:`SIZING_TARGET`; failing that, :attr:`Cell.n_max` if every
    reading's plug-in there is at least :data:`B1_PASS` (B-1); else ``None``, a confirmed
    departure (card O-4 reports ``scale_rigidQ``; any other returns to review).
    """
    readings = [(c, e) for c, e in CALIBRATION + COVERAGE if c == cell.name]
    base = DECLARED_R[cell.name]
    for R in range(base, cell.n_max + 1, R_STEP):
        if all(reading_pass(c, e, R) >= SIZING_TARGET for c, e in readings):
            return R
    if all(reading_plugin(c, e, cell.n_max) >= B1_PASS for c, e in readings):
        return cell.n_max
    return None


def family(each: dict[str, Forecast] | None = None) -> float:
    """The family-wise predictive pass: the product over the gated readings."""
    each = forecasts() if each is None else each
    return float(np.prod([f.pass_probability for f in each.values()]))


def mutation_power(name: str) -> float:
    """A counted mutation's predictive power at the registered ``R`` (``weights_ignored``: NaN,
    deterministic on the counts and read in the smoke)."""
    m = inputs()["mutations"]
    if name in ("bare", "uncal"):  # the band's gate fails: either group
        band = BAND_BY_NAME["near-floor" if name == "bare" else "stratum"]
        holds = 1.0
        for grp in band.members:
            _n, _x, N = band_counts(band, grp)
            holds *= p_coverage(m[name][grp]["x"], m[name][grp]["n"], N, band.bar)
        return 1.0 - holds
    if name == "wrong_arm":  # the drop's normal predictive at R draws
        d = m[name]
        R = BY_NAME[d["cell"]].R
        sd = d["drop_sd"] * math.sqrt(1.0 / d["N"] + 1.0 / R)
        return float(stats.norm.cdf((d["drop"] - WRONG_ARM_SHARE_DROP) / sd))
    if name == "att_weight":  # the newly supported fits, expected R * n / N of them
        d = m[name]
        expected = BY_NAME[d["cell"]].R * d["n"] / d["N"]
        enough = float(
            stats.binom.sf(NEWLY_SUPPORTED_MIN - 1, BY_NAME[d["cell"]].R, d["n"] / d["N"])
        )
        return p_fail(d["x"], d["n"], expected) * enough
    if name == "M1":  # normal predictives of the two readings, taken as independent
        R = BY_NAME[CONTROL_CELLS[name]].R
        out = 1.0
        for est in ("ey1", "ate"):
            d = m[name][est]
            s = d["width_sb"] * math.sqrt(1.0 + d["n"] / R)
            out *= float(stats.norm.cdf((CONTROL_WIDTH_BAR - d["width_ratio"]) / s))
        return out
    if name == "weights_ignored":
        return math.nan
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


def load(out: Path, head: str | None, allow_partial: bool, smoke: bool) -> tuple[str, dict]:
    """Every cell's arrays from one HEAD's checkpoints; refuses mixed or incomplete data."""
    prefix = "smoke-" if smoke else ""
    keys = sorted(p.name for p in out.iterdir() if p.is_dir() and p.name.startswith(prefix))
    keys = [k for k in keys if smoke or not k.startswith("smoke-")]
    if head is not None:
        keys = [k for k in keys if k == key_of(head, smoke)]
    if len(keys) != 1:
        raise DataError(f"{out}: checkpoints from {len(keys)} HEADs ({keys}); pass --head")
    root = out / keys[0]
    data: dict[str, dict[str, Any]] = {}
    heads = set()
    for cell in CELLS:
        files = sorted((root / cell.name).glob("*.npz"))
        if not files:
            if allow_partial:
                continue
            raise DataError(f"cell {cell.name}: no checkpoints under {root}")
        zs = [np.load(f, allow_pickle=False) for f in files]
        reps = np.concatenate([z["reps"] for z in zs])
        if len(set(reps.tolist())) != len(reps) or (not allow_partial and len(reps) != cell.R):
            raise DataError(f"cell {cell.name}: {len(reps)} replicates, declared {cell.R}")
        for z in zs:
            meta = json.loads(str(z["meta"]))
            heads.add(meta["head"])
            if meta.get("seed_prefix") != SEED_PREFIX:
                raise DataError(f"cell {cell.name}: seed prefix {meta.get('seed_prefix')!r}")
            if meta.get("pins") != PINS:
                raise DataError(f"cell {cell.name}: ran at pins {meta.get('pins')}, not {PINS}")
        data[cell.name] = {
            k: np.concatenate([z[k] for z in zs]) for k in zs[0].files if k != "meta"
        }
    if len(heads) > 1:
        raise DataError(f"{root}: units from more than one HEAD: {sorted(heads)}")
    if not data:
        raise DataError(f"{root}: no checkpoints")
    return heads.pop(), data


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


def safety(cell: Cell, est: str, z: dict[str, np.ndarray]) -> dict[str, int]:
    """The safety check of one reading: labelled exactly when ``c_lab`` is under its floor.

    The floor is :meth:`Cell.floor` of ``est``, so a cross-fitted ATT or ATC reads ``F_att``.
    Under it a fit carries the sparse label or a label that outranks it; at or above it, never
    the sparse label. Fits whose uncorrected estimate supplies no inference or whose counts are
    not finite are not checked.
    """
    fin = (z["raw_ic"] == 1) & np.isfinite(z["c_lab"]) & np.isfinite(z["c_fac"])
    below = z["c_lab"] < cell.floor(est)
    sparse, outr = z["lab"] == 1, z["outranked"] == 1
    bad = (below & ~(sparse | outr)) | (~below & sparse)
    return {
        "fits": int(fin.sum()),
        "mismatches": int((fin & bad).sum()),
        "outranked_below_floor": int((fin & below & outr).sum()),
    }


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


def summarize(data: dict[str, dict[str, np.ndarray]]) -> dict[str, Any]:
    """Every gate's readings and the verdict."""
    rep: dict[str, Any] = {k: [] for k in ("implementation", "calibration", "coverage", "bands")}
    rep |= {k: [] for k in ("rule3", "mutations", "reported", "sensitivity", "rule4", "flagged")}
    rep["witnesses"] = []
    rep["d6_stratum"] = []
    rep["att_pool"] = []
    rep["att_rule1"] = []
    rep["att_reported"] = []
    worst_parity, mismatches, checked, outranked = 0.0, 0, 0, 0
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
    ]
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
    _mutations(data, rep)
    _witnesses(data, rep)
    _sensitivity(data, rep)
    _rule4(data, rep)
    _d6_stratum(data, rep)
    gates = {g: all(r["pass"] for r in rep[g]) for g in ("implementation", "calibration")}
    gates |= {g: all(r["pass"] for r in rep[g]) for g in ("coverage", "bands", "rule3")}
    gates["att_pool"] = all(r["pass"] for r in rep["att_pool"])
    gates["att_rule1"] = all(r["pass"] for r in rep["att_rule1"])
    gates["mutations"] = all(r["fires"] for r in rep["mutations"])
    rep["gates"] = gates
    rep["verdict"] = "pass" if all(gates.values()) else "fail"
    rep["post_hoc"] = post_hoc(data)
    return rep


def count_floor(z: dict[str, np.ndarray]) -> np.ndarray:
    """Whether each fit is under the library's count floor, its second label rule.

    The rule is ``1 - 2A + B < 1 / ARM_LEVERAGE_COUNT_FLOOR`` on an arm the estimate reads
    (``LeverageCorrection.concentrated``). Units that saved ``concentrated`` are read on it. For
    the others ``c_fac < ARM_LEVERAGE_COUNT_FLOOR`` stands in. At unit weights the two are the
    same rule, as ``A = B = 1 / c_fac``. At other weights ``1 - 2A + B`` is
    ``1 - 1 / c_S + sum((l - q)^2)``, so a concentrated arm has a Satterthwaite count ``c_S``
    under 2, and no weighted fit of revision F18 at or above its floor has ``c_fac`` under 20
    (``weighted_min_c_fac``).
    """
    from cleverly._inference_status import ARM_LEVERAGE_COUNT_FLOOR

    with np.errstate(invalid="ignore"):
        stand_in = z["c_fac"] < ARM_LEVERAGE_COUNT_FLOOR
    saved = z["concentrated"]
    return np.where(np.isfinite(saved), saved == 1, stand_in)


def two_part_safety(cell: Cell, est: str, z: dict[str, np.ndarray]) -> dict[str, int]:
    """:func:`safety` on the library's two label rules: ``c_lab`` under its floor, or the count
    floor (:func:`count_floor`). Post hoc: no gate reads it."""
    fin = (z["raw_ic"] == 1) & np.isfinite(z["c_lab"]) & np.isfinite(z["c_fac"])
    below = (z["c_lab"] < cell.floor(est)) | count_floor(z)
    sparse, outr = z["lab"] == 1, z["outranked"] == 1
    bad = (below & ~(sparse | outr)) | (~below & sparse)
    return {"fits": int(fin.sum()), "mismatches": int((fin & bad).sum())}


#: The counts just below and just above ``ARM_LEVERAGE_COUNT_FLOOR`` that ``df hold`` compares.
HOLD_BANDS: Final[tuple[tuple[float, float], ...]] = ((1.9, 2.0), (2.0, 2.1))


def post_hoc(data: dict[str, dict[str, np.ndarray]]) -> list[dict[str, Any]]:
    """The readings written after the F18 verdict was known. No gate reads them.

    The declared safety check and rule 3' (a) state one of the library's two label rules, so the
    declared verdict is FAIL (X151-F18 step 7). ``safety`` and ``rule 3a`` are read here on both
    rules, and ``count floor`` describes the fits of ``ct_equal100`` that only the second rule
    labels. ``df hold`` compares that cell's fits just below and just above the count floor
    (:data:`HOLD_BANDS`), where the degrees of freedom are held at 1 below it.
    """
    rows: list[dict[str, Any]] = []
    fits = mismatches = 0
    weighted = math.inf
    for cell in CELLS:
        if cell.name not in data:
            continue
        for est in cell.estimands:
            z = arrays(cell, data[cell.name], est)
            got = two_part_safety(cell, est, z)
            fits += got["fits"]
            mismatches += got["mismatches"]
            if cell.law["type"] == "weighted":
                at = z["c_fac"][(z["raw_ic"] == 1) & (z["c_lab"] >= cell.floor(est))]
                weighted = min(weighted, float(np.min(at, initial=math.inf)))
    rows.append(
        {"reading": "safety on both label rules", "fits": fits, "mismatches": mismatches}
        | {"weighted_min_c_fac": weighted, "pass": mismatches == 0}
    )
    if all(c in data for c in RULE3_CELLS):
        for est in ATT4:
            share = {
                c: float(np.mean(arrays(BY_NAME[c], data[c], est)["lab"] == 0)) for c in RULE3_CELLS
            }
            iid = (share["iid_equal100"] + share["iid_equal100_noid"]) / 2
            law = (iid + share["ct_equal100"]) / 2
            rows.append(
                {"reading": "rule 3a on the shipped label", "est": est, "shares": share}
                | {"law": law, "pass": law >= RULE3_SHARE}
            )
    if "ct_equal100" in data:
        cell = BY_NAME["ct_equal100"]
        for est in cell.estimands:
            z = arrays(cell, data[cell.name], est)
            only = (z["lab"] == 1) & (z["c_lab"] >= cell.floor(est)) & count_floor(z)
            raw = coverage(only, covers(z, "raw_"))
            with np.errstate(invalid="ignore", divide="ignore"):
                ratio = ((z["hi"] - z["lo"]) / (z["raw_hi"] - z["raw_lo"]))[only]
            rows.append(
                {"reading": "count floor", "cell": cell.name, "est": est}
                | {"labelled": float(np.mean(z["lab"] == 1)), "n": raw["n"]}
                | {"median_width_ratio": float(np.median(ratio)) if ratio.size else math.nan}
                | {"uncorrected_coverage": raw["coverage"], "uncorrected_ci": raw["cov_ci"]}
                | {"shipped_coverage": coverage(only, covers(z))["coverage"]}
                | {"supported_coverage": coverage(supported(z), covers(z))["coverage"]}
            )
            for low, high in HOLD_BANDS:
                near = (z["c_lab"] >= cell.floor(est)) & (z["c_fac"] >= low) & (z["c_fac"] < high)
                with np.errstate(invalid="ignore", divide="ignore"):
                    ratio = ((z["hi"] - z["lo"]) / (z["raw_hi"] - z["raw_lo"]))[near]
                median = (
                    (float(np.median(ratio)), float(np.median(z["df"][near])))
                    if ratio.size
                    else (math.nan, math.nan)
                )
                rows.append(
                    {"reading": "df hold", "cell": cell.name, "est": est, "c_fac": [low, high]}
                    | {"n": int(near.sum()), "median_width_ratio": median[0]}
                    | {"median_df": median[1]}
                )
    return rows


def _rule3(data: dict[str, dict[str, np.ndarray]], rep: dict[str, Any]) -> None:
    if not all(c in data for c in RULE3_CELLS):
        return
    for est in ATT4:
        share = {}
        for c in RULE3_CELLS:
            z = arrays(BY_NAME[c], data[c], est)
            share[c] = float(np.mean(z["c_lab"] >= BY_NAME[c].floor(est)))
        law = ((share["iid_equal100"] + share["iid_equal100_noid"]) / 2 + share["ct_equal100"]) / 2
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
        groups = {g: _pooled(data, stratum, g, "uncal_") for g in stratum.members}
        fires = any(not r["pass"] for r in groups.values())
        rep["mutations"].append({"mutation": "uncal", "groups": groups, "fires": fires})
    if "C4" in data:
        rep["mutations"].append({"mutation": "weights_ignored"} | c4_reading(data["C4"]))
    for name, cell_name in CONTROL_CELLS.items():
        if cell_name in data and name in MUTATIONS:
            base = data.get(BY_NAME[cell_name].pair)
            rep["mutations"].append(
                {"mutation": name} | control_reading(name, data[cell_name], base)
            )


def _witnesses(data: dict[str, dict[str, np.ndarray]], rep: dict[str, Any]) -> None:
    """The reported witnesses: :data:`REPORTED_CONTROLS` and the factor alone.

    ``factor`` (design review 1, M-1) reads the near-floor band under the uncorrected interval
    (the shipped one less the factor, with the calibrated variance kept) and the median width
    multiplier, shipped over uncorrected, on the band's supported fits, per group, with the share
    of those fits whose multiplier is at most ``1 + 1e-9`` (design review 2, n-3). Every derived
    factor exceeds 1 on the band, so that share reads 0 and a zeroed factor shows as a share near
    1. The factor alone no longer fires a coverage gate under the calibrated variance; its counted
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
    gated = ("implementation", "calibration", "coverage", "bands", "att_pool", "att_rule1", "rule3")
    for g in (*gated, "mutations"):
        print(f"\n{g}")
        for r in report[g]:
            print("  " + " ".join(f"{k}={_fmt(v)}" for k, v in r.items()))
    for g in ("reported", "witnesses", "att_reported", "sensitivity", "d6_stratum"):
        print(f"\n{g}")
        for r in report[g]:
            print("  " + " ".join(f"{k}={_fmt(v)}" for k, v in r.items()))
    print(
        "\nrule 4' filed:",
        [f"{r['cell']}/{r['est']} {r['band']}" for r in report["rule4"] if r["filed"]] or "none",
    )
    print("flagged for diagnosis:", report["flagged"] or "none")
    print("gates:", report["gates"], "verdict:", report["verdict"])
    print_post_hoc(report["post_hoc"])


def print_post_hoc(rows: list[dict[str, Any]]) -> None:
    """The readings of :func:`post_hoc`, printed after the declared verdict."""
    print("\npost hoc (written after the verdict; no gate reads these)")
    for r in rows:
        print("  " + " ".join(f"{k}={_fmt(v)}" for k, v in r.items()))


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
    """The named cells, or every cell of ``block``."""
    if not names:
        return [cell for cell in CELLS if cell.block == block]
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
    for name in MUTATIONS:
        print(f"power {name}: {mutation_power(name):.4f}")
    for cell in CELLS:
        if cell.gated and cell.name in DECLARED_R:
            print(f"sized {cell.name:22s} R={cell.R:6d} sized {sized_R(cell)}")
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


def main(argv: Sequence[str] | None = None) -> None:
    """Command-line entry: ``run``, ``status``, ``plan``, ``truths`` and ``summarize``."""
    p = argparse.ArgumentParser(prog="python -m tests.studies.sparse_arm_support")
    p.add_argument("command", choices=("run", "status", "plan", "truths", "summarize"))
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
    a = p.parse_args(argv)
    if a.command == "plan":
        print_plan(a.shards, a.sl_shards)
        return
    if a.command == "truths":
        print(f"max |recomputed - recorded| = {truth_error():.3g}")
        return
    if a.output is None:
        raise SystemExit("--output is required")
    if a.command == "summarize":
        check_pins()
        head, data = load(a.output, a.head, a.allow_partial, a.smoke)
        report = summarize(data) | {"head": head, "partial": a.allow_partial}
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
    if not a.smoke and (not meta["head"] or meta["dirty"]):
        raise SystemExit(f"run guard: the tree must be a clean checkout at a commit: {meta}")
    print(
        f"{time.strftime('%H:%M:%S')} {a.block} shard {i}/{k}: {len(mine)} units, {meta}",
        flush=True,
    )
    tasks = [(str(root), *u, json.dumps(meta)) for u in mine]
    tasks.sort(key=lambda t: -unit_cost((t[1], t[2], t[3])))
    if a.jobs == 1:
        results: Iterable[tuple[str, int, int, float, int, str]] = map(run_unit, tasks)
    else:
        import multiprocessing as mp

        pool = mp.get_context("fork").Pool(a.jobs, maxtasksperchild=20)
        results = pool.imap_unordered(run_unit, tasks)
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
