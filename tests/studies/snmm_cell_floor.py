r"""The declaration of the cell-floor study: where :data:`CELL_INFORMATION_FLOOR` should sit.

``StructuralNestedMean`` refuses a discrete node whose weakest cell contrast holds fewer than
:data:`~cleverly.longitudinal.structural.CELL_INFORMATION_FLOOR` rows' worth of information
(``k_eff``, :func:`~cleverly.longitudinal.structural._node_cell_information`).  This study fixes
the floor as the smallest candidate in :data:`CANDIDATES` above which the shipped interval is
calibrated on every law, and checks that the boundary sits there: below the chosen floor, at
least one law reads below nominal, confirmed on fresh draws.

Design:

* **Hook.** Every study fit runs with ``structural._ENFORCE_CELL_FLOOR = False`` (:func:`fit_arm`,
  restored after the fit), so a rep below the candidate floor still fits.  The positivity cell rule and the training-fold
  check stay on.  Every rep records its ``k_eff`` (the minimum over discrete nodes), and its band
  is read from that value, never from the tuning parameter.
* **Interval read.** Every rep records the shipped interval of its target: ``ci_lower``,
  ``ci_upper``, ``effective_df`` and ``interval_scale`` from ``result.to_frame()``.  For this
  gaussian outcome that is the skew-widened t at ``max(Satterthwaite df, 5)``
  (``interval_scale`` ``"skew_t"``).  Coverage is read from it (:func:`shipped_covered`).  The
  Wald interval ``psi +- 1.96 std_err`` and the ``t`` interval at ``k_eff - 1`` df are
  descriptive columns only (:func:`wald_covered`, :func:`t_covered`); the ``k_eff - 1`` df has
  no derivation and duplicates the shipped Satterthwaite df, so it is reported beside shipped
  coverage and gates nothing.
* **Laws** (:data:`LAWS`): ``r04`` (binary, weak cell at ``A1 = 1``, the treated level rare),
  ``complement`` (weak cell at ``A1 = 0``, tuned over ``c >= 0`` so the *untreated* level is
  rare, the other sign from every other logit law), ``three_level`` (a node of three levels with
  a thin reference level), ``product`` (a product feature ``A1*V``), ``additive`` (an additive
  design whose joint cell ``A1 = V = 1`` is empty) and ``balanced`` (a product cell of about
  ``4 k_eff`` rows split 50/50 on average).  Each law has one target, the coefficient its weak cell
  identifies, and one tuning parameter ``c``: a logit shift, or for ``balanced`` the expected
  rows of the cell.  Every node-2 treatment logit is linear in the history columns the learners
  see: ``product`` carries ``A1V = A1*V`` and ``balanced`` carries ``A1V``, as node-2
  time-varying columns, and ``balanced`` shifts its cell's logit by a constant rather than
  flattening it, so no column a few cell rows could separate on is needed.  So both arms'
  treatment learners are correctly specified, and the design test checks that the target is
  unbiased at thick cells (:func:`thick_readings`).  ``additive`` is not identified through
  additivity: ``V`` occurs only at ``A1 = 0``, so its target is the contrast of cell
  ``(A1, V) = (0, 1)`` against ``(0, 0)``, read directly; it is r04's question in another
  coding, and is kept as that.
* **Records:** :data:`RECORDS`, n = 500 and n = 2,000.
* **Arms** (:data:`ARMS`): ``GLM``, and an unpenalized ``LogisticRegression`` on an additive
  spline basis with linear extrapolation (outcome on the same basis with
  ``LinearRegression``), each cross-fitted at ``n_folds`` 2 and 10, plus an in-sample ``GLM``
  arm.  Every arm of a draw fits the same data (common random numbers).  The rule gates the
  in-sample and 10-fold arms (:data:`FAMILY_ARMS`), so K is calibrated at ``n_folds`` 1 and 10
  (10 is the default).  This is an amendment made after the pilot, which fits all five arms: it
  read the 2-fold arms' shipped interval below nominal in every band, pooled over laws (spline
  0.931 at ``[5, 10)`` to 0.940 at ``[10, 20)``, glm 0.933 to 0.942, against 0.947 to 0.952 for
  the gated arms), an offset that thick bands keep plus a smaller thinness component (``[5, 10)``
  against ``[10, 20)``, z about 4 for spline).  glm_k2's deficit sits in ``balanced`` and
  ``additive``; it reads 0.947 to 0.954 on three laws.  A floor cannot repair the offset, so the
  2-fold arms are reported, gate nothing, and are not fitted in the primary.  The 2-fold interval
  fix has its own study, which re-reads the floor on 2-fold arms rather than inherit this K;
  these pilot cells, extended to :data:`PILOT_EXTENSION` kept fits, are its baseline.  The
  primary's draws come from their own seed stream, so dropping arms after the pilot inflates no
  cell's error rate.  Gating the boundary control on these arms has a cost: the gated arms read
  about 0.947 even at ``[5, 10)``, so the boundary screen and confirmation (which must find a
  below-nominal cell under K) may well not confirm, and the plan then returns to review.
* **Bands.** A band ``[K', 2K')`` is read for each ``K' >= K`` at the candidate under test, and
  the boundary band ``[K/2, K)`` of the candidate chosen.  ``c`` is tuned per (law, record,
  band) (:func:`tune_choice`) to the grid value with the largest admitted yield: in-band mass
  times the share of in-band draws the lower-half admission keeps.  No lower-half share is
  required of the tuning, so every unit some value reaches is tuned; an upper-heavy value pays
  for the reps it skips through its yield.  ``k_eff`` is ``(1/n1 + 1/n0)^-1``, strictly below
  the minority count (5 against 250 reads 4.90), so the band ``[2.5, 5)`` holds minority
  counts 3 to 5 and K = 5 means a count of at least 6; read a count table with that shift.
* **Kept fits** (:func:`kept_rows`).  A kept fit is a rep whose ``k_eff`` lies in its band and
  whose arm returned an estimate.  A rep of a family band (``[K, 2K)`` of some candidate) outside
  its band is credited to the family band of the same cell with the largest lower edge that
  contains it.  A boundary band's reps (``[2.5, 5)``, ``[3, 6)``, ``[4, 8)``) are never
  credited, and no rep is credited to a boundary band, so adding a boundary band to a stage
  leaves the family's kept fits unchanged.  Every rep, own or credited, is admitted in canonical
  order only if it keeps the cell's lower-half share at least :data:`LOWER_SHARE`; the
  admission reads ``k_eff`` only, so it selects on no error.  Draws run in lockstep rounds of
  :data:`CHUNK_DRAWS`, and a cell stops at the first round that brings it :math:`R` kept fits
  (truncated to the first :math:`R` in canonical order) or at its draw cap (:func:`draw_cap`); a
  capped cell is reported short and fails.
* **Refusals and failures.** Refusals are counted by kind (:func:`refusal_kind`).  The cell
  rule's and the training-fold check's refusals do not count against :data:`FAILURE_BOUND`; every
  other ``DataError`` (``data_error``, for example a singular information matrix), a fit with no
  finite estimate or interval (``no_estimate``) and a crash do, per cell over its own in-band
  draws (:data:`FAILURE_STATUSES`).  The bound enters the outcome of every family cell
  (:func:`cell_status`), so K cannot be chosen while a cell of a band at or above it breaks the
  bound; ``failures.json`` reports the worst share over the bands at or above the chosen K.
  ``refusal_share`` (every status but ``ok``) is reported per cell, boundary cells included.  A
  boundary band (``[2.5, 5)``, ``[3, 6)``, ``[4, 8)``) reports its failures and is not gated:
  there the shipped floor refuses the fit, and ``GLM`` refuses at separation in
  ``balanced``'s cell of about ten rows (about 5% of ``glm_k2`` fits at ``[2.5, 5)``,
  n = 500), so the boundary's coverage is read over the fits that return.  At
  ``n_folds = 2`` the training-fold check refuses clumped splits, so coverage there is
  conditional on that check passing.  A floor refusal in a study fit means the hook failed, and
  the run stops.
* **Readings:** shipped coverage per (law, record, arm, band) with its exact 99% interval,
  shipped coverage of own and of credited kept fits separately (credited reps come from another
  band's ``c``), coverage at the lowest integer ``k_eff`` of the band, the realized lower-half
  share, the median ``effective_df``, and descriptive columns: Wald coverage, the Wald SE ratio
  ``mean(std_err) / SD`` with its bootstrap 99% interval, the interval-scale ratio
  ``mean(half width / t_df) / SD``, ``t``-reference coverage, bias over SD, and refusal,
  failure and crash counts.
* **Rule** (:func:`cell_status`, :func:`chosen_floor`).  A family cell has three outcomes,
  read from its shipped coverage at R kept fits against the guide's band [0.92, 0.98]:

  - *pass* when the exact 99% interval lies inside the band (two-sided, so over-coverage fails
    to pass as under-coverage does);
  - *fail* when the point estimate lies outside the band, or the cell is short, or its failure
    share exceeds :data:`FAILURE_BOUND`;
  - *unresolved* otherwise.

  The lower-half share is not read: the admission holds every cell at :data:`LOWER_SHARE`.  The
  Wald SE ratio is reported and gates nothing: ``std_err`` is anti-conservative at small df by
  design and the skew-t interval makes up for it.  :func:`se_gate` is the one place an
  interval-scale SE gate would be added.  A band passes when its every cell passes, fails when
  one fails or is missing, and is unresolved otherwise (:func:`band_status`).  Every unresolved
  cell of a band above every failing band (:func:`decisive_unresolved`) gets one top-up of
  :data:`TOPUP_KEPT` kept fits on the fresh stream :data:`TOPUP_SEED`, own draws only, and is
  read again at ``R + TOPUP_KEPT`` on its primary and top-up fits pooled.  K is the smallest
  candidate whose ``[K', 2K')`` bands for every ``K' >= K`` all pass, walking down from 10; K
  never advances past an unresolved band, and a cell still unresolved after its top-up returns
  the plan to review.  If K is 10 or none passes, the plan returns to review (and K = 10
  triggers the ``SP`` n = 500 rerun of ``structural-nested-mean``).

  A cell's chances by true coverage (:func:`cell_outcome_probabilities`), at R = 4,000 and a
  top-up of 8,000, first read then final:

  ========  =====  =====  ==========  ==========  ==========  ================
  coverage  pass   fail   unresolved  final pass  final fail  final unresolved
  ========  =====  =====  ==========  ==========  ==========  ================
  0.910     0.000  0.987  0.013       0.000       1.000       0.000
  0.915     0.000  0.866  0.134       0.000       0.985       0.015
  0.920     0.005  0.485  0.510       0.009       0.640       0.351
  0.925     0.078  0.110  0.812       0.303       0.118       0.579
  0.930     0.417  0.007  0.576       0.940       0.007       0.054
  0.935     0.855  0.000  0.145       1.000       0.000       0.000
  0.940     0.991  0.000  0.009       1.000       0.000       0.000
  0.950     1.000  0.000  0.000       1.000       0.000       0.000
  0.970     0.927  0.000  0.073       1.000       0.000       0.000
  0.975     0.320  0.016  0.664       0.873       0.016       0.111
  0.980     0.004  0.485  0.511       0.008       0.640       0.352
  ========  =====  =====  ==========  ==========  ==========  ================

  At R = 2,400 the final pass is 0.889 at 0.93, 0.254 at 0.925 and 0.009 at 0.92.  The top-up is
  a second look, read at 99% both times with no alpha spent.  The error that matters is at the
  band's edges: a cell of true coverage 0.92 (or 0.98) passes with chance 0.009, against 0.005
  for a single look, and one of 0.915 with 0.0001 either way.  Inside the band a pass is
  correct, and the top-up's rise in the pass chance there (0.08 to 0.30 at 0.925) is the power
  it exists to buy.  A top-up that stops at its draw cap short of :data:`TOPUP_KEPT` reads
  unresolved, not fail: the cap is a cost failure, not evidence, so the plan returns to review.
* **Boundary** (:func:`boundary_holds`).  Each ``[K/2, K)`` cell is screened at
  :data:`BOUNDARY_KEPT` kept fits.  A screened cell reads below nominal when the upper end of its
  exact 99% coverage interval is below 0.95.  Only the lowest such arm of each generating unit
  is confirmed (:func:`confirm_order`), on the fresh stream :data:`BOUNDARY_CONFIRM_SEED` at
  :data:`BOUNDARY_CONFIRM_KEPT` kept fits, disjoint from the screen, as the guide requires
  before an under-coverage reading is narrated; units go one at a time, lowest screened
  coverage first, until one confirms.  At K = 10 the boundary band ``[5, 10)`` is a family band,
  so the screen reads the family ``[5, 10)`` cells at R kept fits, credited reps included, not
  an own screen at :data:`BOUNDARY_KEPT`; K = 10 returns the plan to review anyway.  A
  confirmation is read at the Bonferroni level
  :data:`BOUNDARY_CONFIRM_LEVEL` (``1 - 0.01/12``, over the 12 units of six laws and two
  records), so the chance that any confirmation of a calibrated boundary reads below nominal is
  at most 0.01 (about 0.0004 per unit at a true 0.95).  At 3,000 kept fits a cell of true
  coverage 0.92 confirms with chance 0.9996, and one of 0.93 with 0.91.  Each confirmation
  reports its refusal share and its upper bound with its refusals counted as misses and as hits
  (:func:`refusal_bounds`).  If the boundary does not hold, the plan returns to review.
* **Sizing** (:func:`sizing`).  The pilot reads :data:`PILOT_KEPT` kept fits of every
  ``[K', 2K')`` cell at K = 5.  The family is every cell the rule reads jointly
  (:func:`family_cells`, 144 at K = 5: three gated arms).  The per-cell chance sized is the final pass of the
  two-look rule, top-up included (:func:`cell_outcome_probabilities`, cached on a coverage grid
  of :data:`OUTCOME_GRID`, :func:`gridded_outcomes`).  The pooled predictive rule pools each
  ``(arm, law)``'s pilot coverage over its eight cells (two records times four bands,
  :func:`law_arm_pool`), averages the joint final pass of the group's cells over the binomial
  noise of that pooled coverage (:func:`predictive_pass`), multiplies over groups
  (:func:`predictive_family_pass`), and sizes the family at the smallest multiple of 400 kept
  fits, from the at-target size (2,400) up, whose family final pass is at least 0.95.  The
  at-target floor keeps the top-up an exception.  At 400 kept fits per pilot cell:

  =====================================  ======  ===========================
  pilot                                  R       expected topped-up cells
  =====================================  ======  ===========================
  every cell at 0.95                     2,400   0.7
  r04's arms at 0.945, the rest at 0.95  2,400   1.5
  r04's arms at 0.94                     2,800   3.3
  r04's arms at 0.935                    extend  r04's cells to 2,000 kept
  =====================================  ======  ===========================

  ``rule`` is ``review``, and the plan returns to review, when the pilot is precise and either
  some ``(arm, law)``'s pooled exact 99% interval lies wholly outside [0.92, 0.98]
  (:func:`departed_groups`, a confirmed departure) or, after the binding groups' pilots are
  extended to :data:`PILOT_EXTENSION` kept fits (rule ``extend``, :func:`binding_cells`), no size
  up to :data:`REPLICATE_CAP` reaches a family final pass of 0.95 (the pilot cannot exclude a coverage at which the family
  fails: a group pooled at 0.935 on 3,200 fits has a predictive SD of 0.0044, which leaves
  weight near 0.925, where the final pass is low even at the cap; at 1,000 kept fits per pilot
  cell the same pilot sizes at 7,200, and at 2,000 kept fits, after the extension, at 4,400).  When some ``(arm, law)``'s pooled predictive SD of
  coverage is at least :data:`FALLBACK_SD` (a quarter of the coverage band; a calibrated pooled
  group at 3,200 kept fits has about 0.004, so the fallback does not fire on calibration), the
  guide's fallback applies: every cell is sized at target (coverage 0.95, family product of
  first-read passes at least 0.95; 2,400) and every cell whose plug-in pass at that size is
  below 0.90 has its pilot extended to :data:`PILOT_EXTENSION` kept fits, pooled with its pilot
  fits and drawn only for the named arms of the named units.  ``sizing.json`` records the
  predictive family pass at the size, the at-target family pass, the departed groups, the
  expected count of cells unresolved at the first read and their expected top-up CPU-h (an
  upper bound: only decisive cells are topped up), and the per-cell plug-in final passes
  (:func:`plugin_final_passes`).
* **Pooling's blind spot.** The rule assumes a group's cells share its pooled coverage, so it
  cannot see one weak cell among calibrated ones: one cell at 0.93 among seven at 0.9525 pools
  to 0.9497, and a pilot with one such cell per arm sizes at 2,400, where the true family final
  pass is about 0.70 (0.83 at 4,000).  The per-cell plug-in final passes in ``sizing.json``
  show it (their product is 0.70 for that pilot; the design test checks it), but they gate
  nothing: a pilot cell's coverage on 400 fits has an SD of about 0.011, so their product is
  pessimistic.  Such a cell meets the top-up and, if still unresolved, returns the plan to
  review rather than passing.
* **Sizing caveats.** The designed false-pass chance of a first read (:func:`false_pass`) is per
  cell and is stated at a true coverage of 0.92: about 0.005 at every R from 1,200, and 0.009
  for the final read with its top-up (``sizing.json`` records both).  The same holds at 0.98.
  A unit no tuning value reaches with admitted mass :data:`TUNE_MIN_MASS` draws nothing and its
  cells are short, and the pilot refuses fewer than 144 gated cells.  The draw cap (:func:`draw_cap`)
  reads the tuned mass, which is biased upward because the tuner maximizes it, discounted by
  :data:`FOLD_LOSS` for the training-fold refusals near the floor at ``n_folds = 2``; the
  realized mass per unit is written to ``units.csv``.
* **Thick-cell gate** (:func:`thick_readings`, :func:`thick_bias_limit`).  The design test fits
  ``glm_k1`` and ``spline_k2`` on :data:`THICK_DRAWS` draws of each law at n = 200,000 and
  reads the mean of ``z = (psi - truth) / std_err`` times ``sqrt(2000 / n)``: a bias that does
  not vanish with n, in SDs of an n = 2,000 fit.  It fails when that reading exceeds 0.229 in
  absolute value, the limit at which its 99% interval lies wholly beyond 0.1.  A mutation that
  hides ``A1V`` from ``product``'s learners reads about 0.8 at the same settings and fails.

Budget, from the smoke run's seconds per fit (:data:`SMOKE_SECONDS`) and the tuning's yields
(:func:`cpu_hours`; every one of the 84 units tuned): tuning about 0.3 CPU-h, the pilot about 10
CPU-h (10.3 as run; about 28 more if the fallback extends every cell), the primary on the three
gated arms about 32 CPU-h at R = 2,400 (a calibrated pilot's size; nearer 24, since the
:data:`FOLD_LOSS` discount is for 2-fold refusals the gated arms rarely make), 37 at 2,800, 58
at 4,400 and 95 at 7,200, plus about 2.9 for the ``[2.5, 5)`` screen it always reads and 2.4 to
3.0 for any other boundary band screened. A top-up costs 0.14 to 2.3 CPU-h per unresolved cell
at 8,000 kept fits (median 0.5; a unit's arms share their draws, so several arms of one unit
cost less than their sum); a calibrated pilot expects 0.7 topped-up cells, the committed pilot
1.7 cells and 1.7 CPU-h, and one with r04's arms at 0.94 about 3.3 cells. A confirmed unit costs
0.06 to 1.1 CPU-h at 3,000 kept fits of its one arm.

Seed streams (:data:`STREAMS`) are distinct: tuning, pilot, extension, primary, top-up,
confirmation, bootstrap and the design test never share a draw.  The driver is
:mod:`tests.studies.snmm_cell_floor_run`; the design test is
``tests/unit/test_snmm_cell_floor_design.py``.
"""

from __future__ import annotations

import contextlib
import functools
import math
import warnings
import zlib
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import binom, norm, t

from cleverly.exceptions import DataError
from cleverly.learners import GLM
from cleverly.longitudinal import StructuralNestedMean, structural
from cleverly.utils.quantiles import beta_quantile
from tests.studies import known_sample_weights_pilot as calibration
from tests.studies.evidence.inference import clopper_pearson
from tests.studies.evidence.properties import se_ratio_interval
from tests.studies.evidence.registry import Margins

# ---------------------------------------------------------------- constants
#: The candidate floors, in the order the search tries them.
CANDIDATES: Final[tuple[int, ...]] = (5, 6, 8, 10)
#: The two records (sample sizes).
RECORDS: Final[tuple[int, ...]] = (500, 2_000)
#: The declared failure bound, per cell over its own in-band draws.
FAILURE_BOUND: Final[float] = 0.01
#: The statuses that count against :data:`FAILURE_BOUND`.  The cell rule's and the
#: training-fold check's refusals do not.
FAILURE_STATUSES: Final[tuple[str, ...]] = ("crash", "data_error", "no_estimate")
#: The guide's margins: coverage in [0.92, 0.98] at 99%.
MARGINS: Final[Margins] = Margins()
#: Nominal coverage, and the level of the readings' intervals.
NOMINAL: Final[float] = 0.95
LEVEL: Final[float] = 0.99

#: Kept fits per pilot cell, and per extended pilot cell (pilot fits included) under the fallback.
PILOT_KEPT: Final[int] = 400
PILOT_EXTENSION: Final[int] = 2_000
#: Kept fits per boundary ``[K/2, K)`` cell in the screen, and per confirmed cell.
BOUNDARY_KEPT: Final[int] = 600
BOUNDARY_CONFIRM_KEPT: Final[int] = 3_000
#: The step, floor and cap of the primary's kept fits per family cell.
REPLICATE_STEP: Final[int] = 400
REPLICATE_FLOOR: Final[int] = 1_200
REPLICATE_CAP: Final[int] = 12_000
#: Kept fits of the one top-up of an unresolved family cell, drawn on :data:`TOPUP_SEED` and
#: pooled with the cell's primary kept fits.
TOPUP_KEPT: Final[int] = 8_000
#: The family-wise pass probability the sizing must reach.
FAMILY_PASS: Final[float] = 0.95
#: The plug-in pass below which the fallback extends a cell's pilot.
EXTEND_BELOW: Final[float] = 0.90
#: The predictive SD of a pooled ``(arm, law)`` coverage at which the fallback applies: a quarter
#: of the coverage band's width.
FALLBACK_SD: Final[float] = (MARGINS.calibration_coverage[1] - MARGINS.calibration_coverage[0]) / 4
#: The true coverage at which the declaration states the designed false-pass chance.
FALSE_PASS_COVERAGE: Final[float] = 0.92
#: The true coverage at which the boundary screen must read below nominal with
#: :data:`BOUNDARY_POWER`, and the one at which a confirmation must (the design test checks both).
BOUNDARY_COVERAGE: Final[float] = 0.90
BOUNDARY_CONFIRM_COVERAGE: Final[float] = 0.92
BOUNDARY_POWER: Final[float] = 0.90

#: The three outcomes of a family cell (:func:`cell_status`).
PASS: Final[str] = "pass"
FAIL: Final[str] = "fail"
UNRESOLVED: Final[str] = "unresolved"

#: Draws per checkpoint chunk; every active generating unit draws one chunk per round.
CHUNK_DRAWS: Final[int] = 20
#: A cell's draw cap is this multiple of R over its expected kept fits per draw.
CAP_SLACK: Final[float] = 2.0
#: The share of in-band draws the cap assumes the training-fold check refuses near the floor.
FOLD_LOSS: Final[float] = 0.25
#: Tuning: draws per grid value, and the least admitted in-band mass a tuned unit must show.
TUNE_DRAWS: Final[int] = 200
TUNE_MIN_MASS: Final[float] = 0.25
#: The lower-half share every admission keeps.
LOWER_SHARE: Final[float] = 0.5

#: The design test's thick-cell bias gate: the record, the draws per law, the arms, the record
#: whose SD the bias is read in, the bias it bounds in those units, and each law's tuning value
#: (``balanced``'s is its cell's rows at :data:`THICK_REFERENCE_N`, scaled with n).
#: ``spline_k2`` stays in the gate although the rule does not read it: the gate checks that the
#: learners are unbiased at thick cells, which the 2-fold interval defect does not touch.
THICK_N: Final[int] = 200_000
THICK_DRAWS: Final[int] = 4
THICK_ARMS: Final[tuple[str, ...]] = ("glm_k1", "spline_k2")
THICK_REFERENCE_N: Final[int] = 2_000
THICK_BIAS: Final[float] = 0.1
THICK_CHOICE: Final[dict[str, float]] = {
    "r04": -1.0,
    "complement": 1.0,
    "three_level": -1.0,
    "product": -3.0,
    "additive": -1.0,
    "balanced": 300.0,
}

#: The named seed streams.  No two stages share one, and no other study holds these roots.
TUNE_SEED: Final[int] = 2026120901
PILOT_SEED: Final[int] = 2026120902
PILOT_EXTENSION_SEED: Final[int] = 2026120903
PRIMARY_SEED: Final[int] = 2026120904
BOOTSTRAP_SEED: Final[int] = 2026120905
BOUNDARY_CONFIRM_SEED: Final[int] = 2026120906
DESIGN_SEED: Final[int] = 2026120907
TOPUP_SEED: Final[int] = 2026120908
STREAMS: Final[dict[str, int]] = {
    "tune": TUNE_SEED,
    "pilot": PILOT_SEED,
    "pilot_extension": PILOT_EXTENSION_SEED,
    "primary": PRIMARY_SEED,
    "bootstrap": BOOTSTRAP_SEED,
    "boundary_confirm": BOUNDARY_CONFIRM_SEED,
    "design": DESIGN_SEED,
    "topup": TOPUP_SEED,
}

#: Seconds per fit measured by the driver's smoke run (n = 500 and 2,000), per arm.  The
#: CPU-hour estimates (:func:`cpu_hours`) read them.
SMOKE_SECONDS: Final[dict[tuple[str, int], float]] = {
    ("glm_k2", 500): 0.044,
    ("glm_k10", 500): 0.073,
    ("glm_k1", 500): 0.042,
    ("spline_k2", 500): 0.097,
    ("spline_k10", 500): 0.326,
    ("glm_k2", 2_000): 0.099,
    ("glm_k10", 2_000): 0.152,
    ("glm_k1", 2_000): 0.098,
    ("spline_k2", 2_000): 0.151,
    ("spline_k10", 2_000): 0.413,
}
#: Seconds per ``k_eff`` evaluation and per draw of the data, measured by the smoke run.
SMOKE_KEFF_SECONDS: Final[float] = 0.005


# ---------------------------------------------------------------- bands
@dataclass(frozen=True, order=True)
class Band:
    """A half-open band ``[low, high)`` of ``k_eff``; ``high`` is twice ``low``."""

    low: float

    @property
    def high(self) -> float:
        return 2.0 * self.low

    @property
    def name(self) -> str:
        return f"{self.low:g}-{self.high:g}"

    @property
    def lower_half(self) -> tuple[float, float]:
        """The lower half ``[low, 1.5 low)`` the mass rule reads."""
        return (self.low, 1.5 * self.low)

    @property
    def lowest_integer(self) -> tuple[float, float]:
        """The reps at the band's lowest integer ``k_eff``: ``[low, floor(low) + 1)``."""
        return (self.low, math.floor(self.low) + 1.0)

    def contains(self, value: float) -> bool:
        return bool(self.low <= value < self.high)

    def in_lower_half(self, value: float) -> bool:
        low, high = self.lower_half
        return bool(low <= value < high)


def family_bands(candidate: int) -> tuple[Band, ...]:
    """The ``[K', 2K')`` bands the rule reads jointly at ``candidate``: every ``K' >= K``."""
    return tuple(Band(float(k)) for k in CANDIDATES if k >= candidate)


def boundary_band(candidate: int) -> Band:
    """The ``[K/2, K)`` band of ``candidate``."""
    return Band(candidate / 2.0)


def all_bands() -> tuple[Band, ...]:
    """Every band any stage can read, by lower edge: the family bands and every boundary band."""
    bands = {Band(float(k)) for k in CANDIDATES} | {boundary_band(k) for k in CANDIDATES}
    return tuple(sorted(bands))


@functools.cache
def band_named(name: str) -> Band:
    """The band whose :attr:`Band.name` is ``name``."""
    for band in all_bands():
        if band.name == name:
            return band
    raise KeyError(name)


# ---------------------------------------------------------------- laws
@dataclass(frozen=True)
class Law:
    """One law: its draw, its fit arguments, its target and its tuning grid."""

    name: str
    draw: Callable[[int, float, np.random.Generator], pd.DataFrame]
    regimens: Mapping[str, list[float]] | None
    reference: str | None
    blip_features: Mapping[int, list[Any]]
    baseline: tuple[str, ...]
    time_varying: tuple[tuple[str, ...], ...]
    target: str
    truth: float
    grid: Callable[[int], np.ndarray]
    #: The weak cell, for the record.
    weak_cell: str = ""
    fit_kwargs: Mapping[str, Any] = field(default_factory=dict)

    def columns(self) -> dict[str, Any]:
        """The column arguments of ``fit`` and of ``_node_cell_information``."""
        return {
            "outcome": "Y",
            "treatment": ["A1", "A2"],
            "baseline": list(self.baseline),
            "time_varying": [list(v) for v in self.time_varying],
        }


_STATIC = {"a": [1.0, 1.0], "n": [0.0, 0.0]}


def _logit_grid(n: int) -> np.ndarray:
    """The logit-shift grid of the laws whose rare level is treated: -9 to 0 by 0.1."""
    return np.round(np.arange(-9.0, 0.001, 0.1), 2)


def _positive_logit_grid(n: int) -> np.ndarray:
    """The logit-shift grid of ``complement``, whose rare level is untreated: 0 to 9 by 0.1."""
    return np.round(np.arange(0.0, 9.001, 0.1), 2)


def _rows_grid(n: int) -> np.ndarray:
    """The expected-cell-rows grid of ``balanced``: 4 to 160 by 2."""
    return np.arange(4.0, 161.0, 2.0)


def _history(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    w = rng.normal(size=n)
    a1 = rng.binomial(1, expit(w))
    l2 = w + a1 + rng.normal(size=n)
    return w, a1.astype(float), l2


def _draw_r04(n: int, c: float, rng: np.random.Generator) -> pd.DataFrame:
    w, a1, l2 = _history(n, rng)
    a2 = rng.binomial(1, expit(0.5 * l2 + c * a1)).astype(float)
    y = w + l2 + a1 + (0.5 + 0.7 * a1) * a2 + rng.normal(size=n)
    return pd.DataFrame({"W": w, "A1": a1, "L2": l2, "A2": a2, "Y": y})


def _draw_complement(n: int, c: float, rng: np.random.Generator) -> pd.DataFrame:
    w, a1, l2 = _history(n, rng)
    a2 = rng.binomial(1, expit(0.5 * l2 + c * (1.0 - a1))).astype(float)
    y = w + l2 + a1 + (0.5 + 0.7 * a1) * a2 + rng.normal(size=n)
    return pd.DataFrame({"W": w, "A1": a1, "L2": l2, "A2": a2, "Y": y})


def _draw_three_level(n: int, c: float, rng: np.random.Generator) -> pd.DataFrame:
    w, a1, l2 = _history(n, rng)
    logits = np.column_stack([np.full(n, c), 0.5 * l2, np.zeros(n)])
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    a2 = (rng.random(n)[:, None] > np.cumsum(p, axis=1)).sum(axis=1).astype(float)
    y = w + l2 + a1 + 0.5 * (a2 == 1) + 0.8 * (a2 == 2) + rng.normal(size=n)
    return pd.DataFrame({"W": w, "A1": a1, "L2": l2, "A2": a2, "Y": y})


def _draw_product(n: int, c: float, rng: np.random.Generator) -> pd.DataFrame:
    # ``A1V`` is a node-2 history column, so the A2 logit is linear in what the learners see.
    w, a1, l2 = _history(n, rng)
    v = rng.binomial(1, 0.5, size=n).astype(float)
    a1v = a1 * v
    a2 = rng.binomial(1, expit(0.5 * l2 + c * a1v)).astype(float)
    y = w + l2 + a1 + (0.5 + 0.7 * a1v) * a2 + rng.normal(size=n)
    return pd.DataFrame({"W": w, "V": v, "A1": a1, "L2": l2, "A1V": a1v, "A2": a2, "Y": y})


def _draw_additive(n: int, c: float, rng: np.random.Generator) -> pd.DataFrame:
    w, a1, l2 = _history(n, rng)
    v = (1.0 - a1) * rng.binomial(1, 0.4, size=n)
    a2 = rng.binomial(1, expit(0.5 * l2 + c * v)).astype(float)
    y = w + l2 + a1 + (0.5 + 0.7 * a1 + 0.4 * v) * a2 + rng.normal(size=n)
    return pd.DataFrame({"W": w, "A1": a1, "L2": l2, "V": v, "A2": a2, "Y": y})


def _draw_balanced(n: int, c: float, rng: np.random.Generator) -> pd.DataFrame:
    # ``c`` is the expected rows of the cell A1 * V = 1; P(A1 = 1) = 1/2 by symmetry of W.  The
    # cell's logit ``0.5 L2 - 0.7`` puts its A2 at 50/50 on average (E[L2 | A1 = 1] is about
    # 1.42).  ``A1V`` is a node-2 history column, so the logit is linear in what the learners
    # see, with no per-cell slope a few rows could separate.
    w, a1, l2 = _history(n, rng)
    v = rng.binomial(1, min(2.0 * c / n, 1.0), size=n).astype(float)
    cell = a1 * v
    a2 = rng.binomial(1, expit(0.5 * l2 - 0.7 * cell)).astype(float)
    y = w + l2 + a1 + (0.5 + 0.7 * cell) * a2 + rng.normal(size=n)
    return pd.DataFrame({"W": w, "V": v, "A1": a1, "L2": l2, "A1V": cell, "A2": a2, "Y": y})


LAWS: Final[dict[str, Law]] = {
    law.name: law
    for law in (
        Law(
            "r04", _draw_r04, _STATIC, "n", {1: [], 2: ["A1"]}, ("W",), ((), ("L2",)),
            "blip[A2:1:A1]", 0.7, _logit_grid, "A1 = 1",
        ),
        Law(
            "complement", _draw_complement, _STATIC, "n", {1: [], 2: ["A1"]}, ("W",),
            ((), ("L2",)), "blip[A2:1:intercept]", 0.5, _positive_logit_grid,
            "A1 = 0, A2 = 0 rare",
        ),
        Law(
            "three_level", _draw_three_level, _STATIC, "n", {1: [], 2: []}, ("W",),
            ((), ("L2",)), "blip[A2:1:intercept]", 0.5, _logit_grid, "A2 = 0 (reference)",
        ),
        Law(
            "product", _draw_product, _STATIC, "n", {1: [], 2: [("A1", "V")]}, ("W", "V"),
            ((), ("L2", "A1V")), "blip[A2:1:A1*V]", 0.7, _logit_grid, "A1 * V = 1",
        ),
        Law(
            "additive", _draw_additive, None, None, {1: [], 2: ["A1", "V"]}, ("W",),
            ((), ("L2", "V")), "blip[A2:1:V]", 0.4, _logit_grid, "A1 = 0, V = 1 (A1 = V = 1 empty)",
        ),
        Law(
            "balanced", _draw_balanced, _STATIC, "n", {1: [], 2: [("A1", "V")]}, ("W", "V"),
            ((), ("L2", "A1V")), "blip[A2:1:A1*V]", 0.7, _rows_grid,
            "A1 * V = 1, A2 50/50 on average",
        ),
    )
}  # fmt: skip


# ---------------------------------------------------------------- arms
@dataclass(frozen=True)
class Arm:
    """One fitting arm: a learner pair and an outer fold count."""

    name: str
    learner: str
    n_folds: int


ARMS: Final[tuple[Arm, ...]] = (
    Arm("glm_k2", "glm", 2),
    Arm("glm_k10", "glm", 10),
    Arm("spline_k2", "spline", 2),
    Arm("spline_k10", "spline", 10),
    Arm("glm_k1", "glm", 1),
)

#: The arms the rule gates: in-sample and 10-fold cross-fitting, so K is calibrated at those
#: fold counts.  The 2-fold arms are drawn on the same data in the pilot and reported cell by
#: cell, but gate nothing: the pilot read their shipped interval below nominal in every
#: ``k_eff`` band, an offset thick bands keep plus a smaller thinness trend, against 0.947 to
#: 0.952 for the gated arms.  A cell floor cannot repair the offset.  The 2-fold interval fix
#: has its own study, which re-reads the floor on 2-fold arms; these cells are its baseline.
FAMILY_ARMS: Final[tuple[str, ...]] = ("glm_k1", "glm_k10", "spline_k10")
REPORTED_ARMS: Final[tuple[str, ...]] = tuple(
    arm.name for arm in ARMS if arm.name not in FAMILY_ARMS
)


def gated(cells: pd.DataFrame) -> pd.DataFrame:
    """The rows of ``cells`` whose arm the rule gates (:data:`FAMILY_ARMS`), index kept."""
    if not len(cells):
        return cells
    return cells.loc[cells["arm"].isin(FAMILY_ARMS)]


def learners(kind: str) -> dict[str, Any]:
    """The outcome and treatment learners of an arm kind.

    The spline kind is additive: a cubic B-spline basis of each history column with linear
    extrapolation (the default, constant, flattens the tails a test fold reaches past the
    training range), and an unpenalized logistic regression, so the treatment fit is not shrunk
    toward the mean in a weak cell (``C = inf``, in the spelling the installed scikit-learn
    reads; ``penalty=None`` is removed in 1.10).
    """
    if kind == "glm":
        return {"outcome_learner": GLM(), "treatment_learner": GLM(family="binomial")}
    from sklearn.linear_model import LinearRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import SplineTransformer

    from cleverly.learners._sklearn_logistic import logistic_regression

    def basis() -> SplineTransformer:
        return SplineTransformer(n_knots=5, degree=3, extrapolation="linear")

    return {
        "outcome_learner": make_pipeline(basis(), LinearRegression()),
        "treatment_learner": make_pipeline(basis(), logistic_regression(C=np.inf, max_iter=2_000)),
    }


#: The generating units of a boundary band (one per law and record), and the level of a
#: confirmation's interval: Bonferroni over those units, since confirmations go on unit by unit
#: until one confirms and each unit confirms only its lowest screened arm.
BOUNDARY_UNITS: Final[int] = len(LAWS) * len(RECORDS)
BOUNDARY_CONFIRM_LEVEL: Final[float] = 1.0 - (1.0 - LEVEL) / BOUNDARY_UNITS


# ---------------------------------------------------------------- family
def family_cells(candidate: int) -> list[tuple[str, int, str, str]]:
    """Every ``(law, n, arm, band)`` cell the rule reads jointly at ``candidate``."""
    return [
        (law, n, arm.name, band.name)
        for band in family_bands(candidate)
        for n in RECORDS
        for law in LAWS
        for arm in ARMS
        if arm.name in FAMILY_ARMS
    ]


# ---------------------------------------------------------------- seeds
def stream_seed(stream: str, law: str, n: int, band: str, draw: int) -> np.random.SeedSequence:
    """The seed of one draw of one generating unit ``(law, n, band)`` on a named stream."""
    label = f"{law}/n{n}/{band}"
    return np.random.SeedSequence([STREAMS[stream], zlib.crc32(label.encode()), draw])


def draw_data(
    stream: str, law: str, n: int, band: str, draw: int, c: float
) -> tuple[pd.DataFrame, int]:
    """One draw's data and the fold seed every arm of it shares."""
    data_seed, fold_seed = stream_seed(stream, law, n, band, draw).spawn(2)
    data = LAWS[law].draw(n, c, np.random.default_rng(data_seed))
    return discrete(data), int(fold_seed.generate_state(1)[0])


def discrete(data: pd.DataFrame) -> pd.DataFrame:
    """Integer treatment and feature columns, so the estimands read ``blip[A2:1:...]``."""
    for column in ("A1", "A2", "V"):
        if column in data:
            data[column] = data[column].astype(int)
    return data


def tune_seed(law: str, n: int, value: float, draw: int) -> np.random.SeedSequence:
    """The seed of one tuning draw: the tuning stream, the law, the record and the grid value."""
    label = f"{law}/n{n}/c{value:g}"
    return np.random.SeedSequence([STREAMS["tune"], zlib.crc32(label.encode()), draw])


# ---------------------------------------------------------------- k_eff and fits
def node_information(law: str, data: pd.DataFrame) -> dict[int, float]:
    """``k_eff`` of every discrete node of one draw (the floor's own reading).

    A draw of ``balanced`` with an empty cell has a constant ``A1V``; the reading's
    warning that it drops it is silenced.
    """
    spec = LAWS[law]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return structural._node_cell_information(
            data, blip_features=dict(spec.blip_features), **spec.columns()
        )


def information(law: str, data: pd.DataFrame) -> float:
    """The rep's ``k_eff``: the least over its discrete nodes; 0 if the reading refuses."""
    try:
        values = node_information(law, data)
    except DataError:
        return 0.0
    return float(min(values.values())) if values else math.inf


def refusal_kind(error: BaseException) -> str:
    """The kind of a refusal or crash, from its type and message."""
    message = str(error)
    if isinstance(error, DataError):
        if "rows' worth of information" in message:
            return "floor"
        if message.startswith("the training rows of fold"):
            return "fold_check"
        if "positivity fails" in message:
            return "cell_rule"
        return "data_error"
    return "crash"


#: The per-rep reading of a fit: the estimate, its SE and the shipped interval.
READING: Final[tuple[str, ...]] = (
    "estimate", "std_error", "ci_lower", "ci_upper", "effective_df", "interval_scale",
)  # fmt: skip


@contextlib.contextmanager
def _pilot_fold_floor(n_folds: int) -> Iterator[None]:
    """Switch the cell floor off, and lower the library's few-fold refusal to ``n_folds``,
    while one study fit runs.

    The library refuses a single split with two to four folds (``n_folds >= 5``, or
    ``repeats >= 11``, or ``n_folds=1``).  The 2-fold pilot arms measure that very
    setting, so they need the refusal off, as they need the cell floor off.  The hook is
    result-neutral: either refusal only stops a fit before any computation, so a fit it lets
    through runs the same splits, seeds and arithmetic it ran before the refusal existed.
    Both are restored on exit, so a test that fits an arm leaves the library's floors on for
    the next test in its worker.
    """
    floor, cell_floor = structural._MIN_SINGLE_SPLIT_FOLDS, structural._ENFORCE_CELL_FLOOR
    structural._ENFORCE_CELL_FLOOR = False
    structural._MIN_SINGLE_SPLIT_FOLDS = min(floor, n_folds)
    try:
        yield
    finally:
        structural._MIN_SINGLE_SPLIT_FOLDS = floor
        structural._ENFORCE_CELL_FLOOR = cell_floor


def fit_arm(
    law: str, arm: Arm, data: pd.DataFrame, fold_seed: int, *, spec: Law | None = None
) -> dict[str, Any]:
    """Fit one arm on one draw with the floor off; returns the reading or the refusal.

    The fit runs inside :func:`_pilot_fold_floor`, with the cell floor off and, for a 2-fold
    arm, the few-fold refusal lowered; both are restored on exit.

    The reading holds ``psi`` and ``std_err`` and the shipped interval of the target:
    ``ci_lower``, ``ci_upper``, ``effective_df`` and ``interval_scale``.  ``spec`` replaces the
    declared law's fit arguments (the design test's mutation control).
    """
    spec = LAWS[law] if spec is None else spec
    model = StructuralNestedMean(
        dict(spec.regimens) if spec.regimens is not None else None,
        reference=spec.reference,
        blip_features=dict(spec.blip_features),
        n_folds=arm.n_folds,
        random_state=fold_seed,
        **learners(arm.learner),
    )
    try:
        with warnings.catch_warnings(), _pilot_fold_floor(arm.n_folds):
            warnings.simplefilter("ignore")
            result = model.fit(data, family="gaussian", **spec.columns(), **spec.fit_kwargs)
        row = result.to_frame().set_index("estimand").loc[spec.target]
        values: dict[str, float] = {
            "estimate": float(row["psi"]),
            "std_error": float(row["std_err"]),
            "ci_lower": float(row["ci_lower"]),
            "ci_upper": float(row["ci_upper"]),
            "effective_df": math.nan if row["effective_df"] is None else float(row["effective_df"]),
        }
        scale = str(row["interval_scale"])
    except Exception as error:
        return {"status": refusal_kind(error), "error": type(error).__name__,
                "message": str(error)[:160]}  # fmt: skip
    finite = all(np.isfinite(values[k]) for k in ("estimate", "std_error", "ci_lower", "ci_upper"))
    if not (finite and values["std_error"] > 0):
        return {"status": "no_estimate", "error": "", "message": ""}
    return {"status": "ok", **values, "interval_scale": scale, "error": "", "message": ""}


def shipped_covered(rows: pd.DataFrame) -> np.ndarray:
    """Whether each rep's shipped interval ``[ci_lower, ci_upper]`` covers the truth."""
    truth = rows["truth"].to_numpy(dtype=float)
    lower, upper = rows["ci_lower"].to_numpy(dtype=float), rows["ci_upper"].to_numpy(dtype=float)
    return (lower <= truth) & (truth <= upper)


def wald_covered(rows: pd.DataFrame) -> np.ndarray:
    """Whether each rep's Wald interval ``psi +- z_{0.975} std_err`` covers the truth."""
    half = norm.ppf(0.5 + NOMINAL / 2.0) * rows["std_error"].to_numpy(dtype=float)
    error = rows["estimate"].to_numpy(dtype=float) - rows["truth"].to_numpy(dtype=float)
    return np.abs(error) <= half


def t_covered(rows: pd.DataFrame) -> np.ndarray:
    """Whether each rep's ``t`` interval at ``k_eff - 1`` df covers the truth (descriptive)."""
    df = np.maximum(rows["k_eff"].to_numpy(dtype=float) - 1.0, 1.0)
    half = t.ppf(0.5 + NOMINAL / 2.0, df) * rows["std_error"].to_numpy(dtype=float)
    error = rows["estimate"].to_numpy(dtype=float) - rows["truth"].to_numpy(dtype=float)
    return np.abs(error) <= half


def interval_scale_se(rows: pd.DataFrame) -> np.ndarray:
    """Each rep's SE on its interval's own scale: half the shipped width over ``t_df``."""
    df = rows["effective_df"].to_numpy(dtype=float)
    quantile = np.where(
        np.isfinite(df), t.ppf(0.5 + NOMINAL / 2.0, np.where(np.isfinite(df), df, 1.0)),
        norm.ppf(0.5 + NOMINAL / 2.0),
    )  # fmt: skip
    width = rows["ci_upper"].to_numpy(dtype=float) - rows["ci_lower"].to_numpy(dtype=float)
    return width / (2.0 * quantile)


# ---------------------------------------------------------------- tuning
def tune_choice(k_effs: Mapping[float, np.ndarray], band: Band) -> dict[str, float]:
    """The tuning value of one (law, record, band) from each grid value's ``k_eff`` draws.

    The grid value with the largest admitted yield :func:`kept_per_draw` (the in-band mass times
    the share the lower-half admission keeps); ties go to the first.  No lower-half share is
    required: the admission (:func:`kept_rows`) holds every cell at :data:`LOWER_SHARE`, and the
    yield already charges an upper-heavy value for the reps it skips.  A band no value reaches
    with an admitted mass (mass times admitted share) of :data:`TUNE_MIN_MASS` is returned with
    ``ok = 0``.
    """
    best: dict[str, float] = {"c": math.nan, "mass": 0.0, "lower_share": math.nan,
                              "kept_per_draw": 0.0, "ok": 0.0}  # fmt: skip
    for value, draws in k_effs.items():
        draws = np.asarray(draws, dtype=float)
        inside = (draws >= band.low) & (draws < band.high)
        if not inside.any():
            continue
        mass = float(inside.mean())
        low, high = band.lower_half
        share = float(((draws >= low) & (draws < high))[inside].mean())
        yield_ = mass * _admitted(share) * (1.0 - FOLD_LOSS)
        if yield_ > best["kept_per_draw"]:
            best = {"c": float(value), "mass": mass, "lower_share": share,
                    "kept_per_draw": yield_, "ok": 0.0}  # fmt: skip
    best["ok"] = float(best["kept_per_draw"] >= TUNE_MIN_MASS * (1.0 - FOLD_LOSS))
    return best


def _admitted(lower_share: float) -> float:
    """The share of in-band draws the lower-half admission keeps, at an in-band lower share."""
    return min(1.0, lower_share / LOWER_SHARE) if np.isfinite(lower_share) else 1.0


def kept_per_draw(mass: float, lower_share: float = 1.0) -> float:
    """Expected kept fits per own draw of a unit, as the cap and the budget read it.

    The tuned in-band mass (at least :data:`TUNE_MIN_MASS`), times the share the lower-half
    admission keeps (all of it when the in-band lower-half share is at least
    :data:`LOWER_SHARE`, else twice that share), times ``1 - FOLD_LOSS``.
    """
    return max(mass, TUNE_MIN_MASS) * _admitted(lower_share) * (1.0 - FOLD_LOSS)


def draw_cap(replicates: int, mass: float, lower_share: float = 1.0) -> int:
    """A cell's cap on own draws: :data:`CAP_SLACK` times R over :func:`kept_per_draw`."""
    return math.ceil(CAP_SLACK * replicates / kept_per_draw(mass, lower_share))


# ---------------------------------------------------------------- kept fits
def is_family_band(band: Band) -> bool:
    """Whether ``band`` is the ``[K, 2K)`` band of some candidate (else a boundary band only)."""
    return band in {Band(float(k)) for k in CANDIDATES}


def kept_rows(
    rows: pd.DataFrame,
    bands: Mapping[str, int],
    *,
    through: int | None = None,
    credit: bool = True,
) -> pd.DataFrame:
    """The kept fits of every ``(law, n, arm, band)`` cell of a stage.

    Parameters
    ----------
    rows : pandas.DataFrame
        Every rep row: ``law, n, arm, gen_band, chunk, draw, k_eff, status`` and the reading.
    bands : mapping
        The stage's bands by name, each with its target kept fits.
    through : int, optional
        Read only chunks up to this index.
    credit : bool
        Credit a rep outside its band to another band of the stage.  Only a family band's rep is
        credited, and only to a family band: a boundary band's reps (``[2.5, 5)``, ``[3, 6)``,
        ``[4, 8)``) stay out of every other cell, so adding a boundary band to a stage leaves the
        family's kept fits unchanged, and a family rep below every family band is discarded.

    Returns
    -------
    pandas.DataFrame
        The kept rows, with a ``band`` column (the receiving band) and ``credited`` (1 when the
        rep came from another band's draws).  In canonical order (chunk, own draws before
        credited ones, generating band, draw), a rep is admitted only if it keeps the cell's
        lower-half share at least :data:`LOWER_SHARE`, own and credited reps alike, and each
        cell holds at most its target.
    """
    if through is not None:
        rows = rows.loc[rows["chunk"] <= through]
    stage = sorted((band_named(name) for name in bands), key=lambda b: b.low)
    ok = rows.loc[rows["status"] == "ok"].copy()
    own = np.zeros(len(ok), dtype=bool)
    receiving = np.full(len(ok), "", dtype=object)
    k_eff = ok["k_eff"].to_numpy(dtype=float)
    gen = ok["gen_band"].to_numpy()
    for i in range(len(ok)):
        home = band_named(gen[i])
        if home.contains(k_eff[i]) and gen[i] in bands:
            own[i], receiving[i] = True, gen[i]
            continue
        if not (credit and is_family_band(home)):
            continue
        landing = [b for b in stage if b.contains(k_eff[i]) and is_family_band(b)]
        if landing:
            receiving[i] = landing[-1].name
    ok["band"], ok["credited"] = receiving, (~own).astype(int)
    ok = ok.loc[ok["band"] != ""]
    ok = ok.sort_values(["chunk", "credited", "gen_band", "draw"], kind="stable")
    out = []
    for (_, _, _, band_name), group in ok.groupby(["law", "n", "arm", "band"], sort=True):
        band, target = band_named(band_name), bands[band_name]
        lower = total = 0
        keep = []
        for index, value in zip(group.index, group["k_eff"].to_numpy(), strict=True):
            if total >= target:
                break
            is_lower = band.in_lower_half(float(value))
            if not is_lower and (lower / (total + 1)) < LOWER_SHARE:
                continue
            keep.append(index)
            total += 1
            lower += int(is_lower)
        out.append(group.loc[keep])
    columns = [*rows.columns, "band", "credited"]
    return pd.concat(out) if out else pd.DataFrame(columns=columns)


# ---------------------------------------------------------------- readings
def _share(values: pd.Series, bounds: tuple[float, float]) -> float:
    return float(((values >= bounds[0]) & (values < bounds[1])).mean())


def cell_reading(group: pd.DataFrame, band: Band, *, seed: int) -> dict[str, Any]:
    """Shipped coverage with its 99% interval, and the descriptive readings, of one cell."""
    covered = int(group["covered"].sum())
    kept = len(group)
    coverage = clopper_pearson(covered, kept, confidence_level=LEVEL)
    frame = group[["estimate", "std_error", "truth"]].reset_index(drop=True)
    frame["replicate"] = np.arange(kept)
    ratio = se_ratio_interval(
        frame, replicates=MARGINS.bootstrap_replicates, confidence_level=LEVEL, seed=seed
    )
    estimate = frame["estimate"].to_numpy()
    sd = float(estimate.std(ddof=1))
    low, high = band.lowest_integer
    at_lowest = group.loc[(group["k_eff"] >= low) & (group["k_eff"] < high)]
    own = group.loc[group["credited"] == 0]
    credited = group.loc[group["credited"] == 1]
    return {
        "kept": kept,
        "covered": covered,
        "coverage": covered / kept,
        "coverage_low": coverage.low,
        "coverage_high": coverage.high,
        "own_kept": len(own),
        "own_coverage": float(own["covered"].mean()) if len(own) else math.nan,
        "credited": len(credited),
        "credited_coverage": float(credited["covered"].mean()) if len(credited) else math.nan,
        "lower_share": _share(group["k_eff"], band.lower_half),
        "lowest_integer_kept": len(at_lowest),
        "lowest_integer_coverage": float(at_lowest["covered"].mean()) if len(at_lowest) else math.nan,
        "median_effective_df": float(group["effective_df"].median()),
        "wald_coverage": float(wald_covered(group).mean()),
        "t_keff_coverage": float(t_covered(group).mean()),
        "se_ratio": float(frame["std_error"].mean()) / sd,
        "se_ratio_low": ratio.low,
        "se_ratio_high": ratio.high,
        "interval_se_ratio": float(interval_scale_se(group).mean()) / sd,
        "ratio_spread": calibration.ratio_spread(estimate, frame["std_error"].to_numpy()),
        "bias_over_sd": float(estimate.mean() - frame["truth"].iloc[0]) / sd,
        "mean_k_eff": float(group["k_eff"].mean()),
    }  # fmt: skip


def se_gate(reading: Mapping[str, Any]) -> bool:
    """The SE half of the rule: none.  Every cell passes it.

    The Wald SE ratio ``mean(std_err) / SD`` is reported and gates nothing: ``std_err`` is
    anti-conservative at small df by design, and the shipped skew-t interval makes up for it,
    so a Wald SE gate would reject cells whose shipped interval covers.  An interval-scale SE
    gate (for example on ``interval_se_ratio``) goes here, with its pass probability in
    :func:`cell_pass_probability`.
    """
    return True


def cell_status(reading: Mapping[str, Any], target: int) -> str:
    """The cell's outcome under the guide's coverage rule, two-sided: pass, fail or unresolved.

    * :data:`FAIL` when the cell is short of ``target`` kept fits, when its failure share
      (``failure_share``, over its own in-band draws) exceeds :data:`FAILURE_BOUND`, or when its
      shipped coverage point estimate lies outside [0.92, 0.98];
    * :data:`PASS` when the exact 99% interval of its shipped coverage lies inside [0.92, 0.98]
      (so under- and over-coverage both fail to pass) and :func:`se_gate` passes;
    * :data:`UNRESOLVED` otherwise: the point estimate is inside the band and the interval
      crosses an edge.  An unresolved cell is topped up once (:data:`TOPUP_KEPT`) and read again.

    The lower-half share is not read: the admission (:func:`kept_rows`) holds every cell at
    :data:`LOWER_SHARE` or above.
    """
    c_low, c_high = MARGINS.calibration_coverage
    failure = float(reading.get("failure_share", 0.0))
    if reading["kept"] < target or failure > FAILURE_BOUND:
        return FAIL
    if not c_low <= reading["coverage"] <= c_high:
        return FAIL
    if c_low <= reading["coverage_low"] and reading["coverage_high"] <= c_high and se_gate(reading):
        return PASS
    return UNRESOLVED


def band_status(statuses: Iterable[str], cells: int, expected: int) -> str:
    """A family band's outcome from its cells': fail if a cell fails or is missing, else
    unresolved if a cell is unresolved, else pass."""
    values = list(statuses)
    if cells < expected or FAIL in values:
        return FAIL
    return UNRESOLVED if UNRESOLVED in values else PASS


def chosen_floor(statuses: Mapping[str, str]) -> tuple[int | None, str | None]:
    """The smallest candidate whose ``[K', 2K')`` bands all pass for every ``K' >= K``.

    ``statuses`` maps a family band's name to its :func:`band_status`.  The walk goes down from
    the largest candidate and stops at the first band that does not pass.  If that band is
    unresolved, the floor is undetermined: the result is ``(None, band)``, and K never advances
    on an unresolved cell.  Otherwise it is ``(floor, None)``, ``floor`` ``None`` when the
    largest band fails.
    """
    chosen = None
    for candidate in reversed(CANDIDATES):
        status = statuses.get(Band(float(candidate)).name, FAIL)
        if status == UNRESOLVED:
            return None, Band(float(candidate)).name
        if status != PASS:
            break
        chosen = candidate
    return chosen, None


def decisive_unresolved(cells: pd.DataFrame, statuses: Mapping[str, str]) -> pd.DataFrame:
    """The unresolved family cells whose outcome can move K: those of gated arms
    (:data:`FAMILY_ARMS`) and of bands above every band whose :func:`band_status` (in
    ``statuses``) is a fail."""
    if not len(cells):
        return cells
    cells = gated(cells)
    if not len(cells):
        return cells
    failing = [band_named(b).low for b, status in statuses.items() if status == FAIL]
    family = cells["band"].map(lambda b: is_family_band(band_named(b)))
    above = cells["band"].map(lambda b: band_named(b).low > max(failing, default=0.0))
    return cells.loc[family & above & (cells["status"] == UNRESOLVED)]


@functools.cache
def _outcomes(kept: int) -> np.ndarray:
    """The :func:`cell_status` of every covered count at ``kept`` kept fits (not short, no
    failures): ``0`` pass, ``1`` fail, ``2`` unresolved."""
    hits = np.arange(kept + 1)
    tail = (1.0 - LEVEL) / 2.0
    low = np.where(hits > 0, beta_quantile(tail, hits, np.maximum(kept - hits + 1, 1)), 0.0)
    high = np.where(
        hits < kept, beta_quantile(1.0 - tail, hits + 1, np.maximum(kept - hits, 1)), 1.0
    )
    c_low, c_high = MARGINS.calibration_coverage
    share = hits / kept
    out = np.full(kept + 1, 2)
    out[(c_low <= low) & (high <= c_high)] = 0
    out[(share < c_low) | (share > c_high)] = 1
    return out


@functools.cache
def _runs(kept: int, code: int) -> tuple[tuple[int, int], ...]:
    """The runs ``(first, last)`` of covered counts whose outcome at ``kept`` is ``code``."""
    mask = np.concatenate([[False], _outcomes(kept) == code, [False]]).astype(int)
    edges = np.flatnonzero(np.diff(mask))
    return tuple((int(a), int(b) - 1) for a, b in zip(edges[::2], edges[1::2], strict=True))


_CODES: Final[tuple[str, ...]] = (PASS, FAIL, UNRESOLVED)


def cell_outcome_probabilities(replicates: int, topup: int, coverage: float) -> dict[str, float]:
    """The exact chances of a cell's final outcome at a true ``coverage``.

    The cell is read at ``replicates`` kept fits (:func:`cell_status`, not short, no failures);
    an unresolved cell draws ``topup`` more and is read again on the pooled fits.  Returns the
    first reading's ``pass``, ``fail`` and ``unresolved`` chances, and the final ``pass_final``,
    ``fail_final`` and ``unresolved_final`` (the last returns the plan to review).
    """
    first = _outcomes(replicates)
    p_first = binom.pmf(np.arange(replicates + 1), replicates, coverage)
    shares = {s: float(p_first[first == code].sum()) for code, s in enumerate(_CODES)}
    hits = np.flatnonzero(first == 2)
    weights = p_first[hits]
    final = {}
    for code, s in enumerate(_CODES):
        total = 0.0
        for low, high in _runs(replicates + topup, code):
            inside = binom.cdf(high - hits, topup, coverage) - binom.cdf(low - 1 - hits, topup,
                                                                          coverage)  # fmt: skip
            total += float(np.sum(weights * inside))
        final[s] = total
    return {**shares, "pass_final": shares[PASS] + final[PASS],
            "fail_final": shares[FAIL] + final[FAIL], "unresolved_final": final[UNRESOLVED]}  # fmt: skip


#: The coverage grid on which the sizing caches :func:`cell_outcome_probabilities`.
OUTCOME_GRID: Final[float] = 0.0005


@functools.lru_cache(maxsize=65_536)
def _gridded_outcomes(replicates: int, topup: int, step: int) -> dict[str, float]:
    return cell_outcome_probabilities(replicates, topup, step * OUTCOME_GRID)


def gridded_outcomes(replicates: int, coverage: float) -> dict[str, float]:
    """:func:`cell_outcome_probabilities` at a top-up of :data:`TOPUP_KEPT`, with ``coverage``
    rounded to the nearest multiple of :data:`OUTCOME_GRID` (cached)."""
    return _gridded_outcomes(replicates, TOPUP_KEPT, round(coverage / OUTCOME_GRID))


def below_nominal(reading: Mapping[str, Any]) -> bool:
    """A boundary screen reading below nominal: the exact 99% coverage interval's upper end <
    0.95."""
    return bool(reading["coverage_high"] < NOMINAL)


def screened_below(boundary: pd.DataFrame) -> pd.DataFrame:
    """The screened boundary cells of gated arms (:data:`FAMILY_ARMS`) that read below nominal,
    lowest coverage first.  A 2-fold arm's undercoverage is not evidence that the floor sits
    where it does, so it never confirms the boundary."""
    boundary = gated(boundary)
    if not len(boundary):
        return boundary
    below = boundary.loc[boundary.apply(below_nominal, axis=1)]
    return below.sort_values(["coverage_high", "law", "n", "arm"], kind="stable")


def confirm_order(boundary: pd.DataFrame) -> pd.DataFrame:
    """The cells to confirm: the lowest screened-below arm of each unit, lowest first."""
    below = screened_below(boundary)
    if not len(below):
        return below
    return below.drop_duplicates(["law", "n", "band"], keep="first")


def confirmation_high(covered: int, kept: int) -> float:
    """The upper end of a confirmation's coverage interval at :data:`BOUNDARY_CONFIRM_LEVEL`."""
    return float(clopper_pearson(covered, kept, confidence_level=BOUNDARY_CONFIRM_LEVEL).high)


def boundary_holds(confirmed: pd.DataFrame) -> bool:
    """Some full confirmation cell reads below nominal at :data:`BOUNDARY_CONFIRM_LEVEL`: the
    upper end of its exact interval, at that Bonferroni level, lies below 0.95."""
    if not len(confirmed):
        return False
    full = confirmed.loc[confirmed["kept"] >= confirmed["target"]]
    highs = [confirmation_high(int(c), int(k)) for c, k in zip(full["covered"], full["kept"],
                                                                strict=True)]  # fmt: skip
    return any(high < NOMINAL for high in highs)


def refusal_bounds(covered: int, kept: int, refused: int) -> dict[str, float]:
    """A confirmation's upper coverage bound with its refusals counted as misses and as hits.

    The kept fits exclude the refused draws; counting each refusal as a miss gives the lowest
    coverage the cell could read, and as a hit the highest.
    """
    total = kept + refused
    return {
        "coverage_high_refusals_as_misses": confirmation_high(covered, total),
        "coverage_high_refusals_as_hits": confirmation_high(covered + refused, total),
    }


def returns_to_review(
    floor: int | None, boundary: bool, unresolved: str | None = None
) -> list[str]:
    """Every reason the plan returns to review."""
    reasons = []
    if unresolved is not None:
        reasons.append(f"a cell of band {unresolved} is unresolved after its top-up")
    elif floor is None:
        reasons.append("no candidate passes")
    elif floor == CANDIDATES[-1]:
        reasons.append("K = 10: rerun SP n = 500 of structural-nested-mean")
    if floor is not None and not boundary:
        reasons.append("no [K/2, K) cell reads below nominal on its confirmation draws")
    return reasons


def failure_shares(rows: pd.DataFrame, candidate: int | None = CANDIDATES[0]) -> pd.DataFrame:
    """Per cell, the share of its own in-band draws that failed or were refused.

    ``failure_share`` counts the :data:`FAILURE_STATUSES`; ``refusal_share`` counts every status
    but ``ok``.  ``gated`` marks the cells the failure bound applies to: those of the ``[K', 2K')``
    bands with ``K' >= candidate`` (none when ``candidate`` is ``None``).  A boundary band is
    reported only.
    """
    columns = ["law", "n", "arm", "gen_band", "draws", "failures", "refused", "failure_share",
               "refusal_share", "gated"]  # fmt: skip
    if not len(rows):
        return pd.DataFrame(columns=columns)
    k_eff = rows["k_eff"].to_numpy(dtype=float)
    inside = np.array(
        [band_named(b).contains(k) for b, k in zip(rows["gen_band"], k_eff, strict=True)]
    )
    own = rows.loc[inside].assign(
        failed=lambda f: f["status"].isin(FAILURE_STATUSES).astype(int),
        refused=lambda f: (f["status"] != "ok").astype(int),
    )
    out = (
        own.groupby(["law", "n", "arm", "gen_band"])
        .agg(draws=("failed", "size"), failures=("failed", "sum"), refused=("refused", "sum"))
        .reset_index()
    )
    out["failure_share"] = out["failures"] / out["draws"]
    out["refusal_share"] = out["refused"] / out["draws"]
    gated = {b.name for b in family_bands(candidate)} if candidate is not None else set()
    out["gated"] = out["gen_band"].isin(gated)
    return out[columns]


# ---------------------------------------------------------------- sizing
_NODES, _WEIGHTS = np.polynomial.hermite_e.hermegauss(31)
_WEIGHTS = _WEIGHTS / _WEIGHTS.sum()


def cell_pass_probability(replicates: int, coverage: float) -> float:
    """A cell's pass probability at ``replicates`` kept fits and true ``coverage``.

    The coverage half of the guide's rule; :func:`se_gate` adds no factor.
    """
    return calibration.coverage_half_pass(MARGINS, replicates, coverage)


def predictive_pass(
    replicates: int,
    coverage: float,
    kept: int,
    outcome: str = "pass_final",
    *,
    power: int = 1,
) -> float:
    """A cell's chance of ``outcome`` (:func:`cell_outcome_probabilities`, with the top-up of
    :data:`TOPUP_KEPT`; by default the final pass) at ``replicates`` kept fits, raised to
    ``power`` (the joint chance of that many cells at one true coverage) and averaged over the
    binomial noise of a pilot coverage read on ``kept`` fits (:func:`gridded_outcomes`)."""
    sd = math.sqrt(max(coverage * (1.0 - coverage), 1e-6) / kept)
    values = np.clip(coverage + sd * _NODES, 0.0, 1.0)
    chances = np.array([gridded_outcomes(replicates, float(v))[outcome] for v in values])
    return float(np.sum(_WEIGHTS * chances**power))


def law_arm_pool(cells: pd.DataFrame) -> pd.DataFrame:
    """Each ``(arm, law)``'s pilot coverage pooled over its cells (two records times four bands).

    Returns the pooled kept fits, covered fits, cells, coverage, the predictive SD of the
    coverage and the exact 99% interval of the pooled coverage.
    """
    keys = [cells["arm"], cells["law"]]
    covered = (cells["coverage"] * cells["kept"]).groupby(keys).sum()
    pooled = pd.DataFrame(
        {"kept": cells.groupby(["arm", "law"])["kept"].sum(),
         "cells": cells.groupby(["arm", "law"]).size()}
    )  # fmt: skip
    pooled["covered"] = covered.round().astype(int)
    pooled["coverage"] = covered / pooled["kept"]
    pooled["predictive_sd"] = np.sqrt(
        pooled["coverage"] * (1 - pooled["coverage"]) / pooled["kept"]
    )
    bounds = [
        clopper_pearson(int(c), int(k), confidence_level=LEVEL)
        for c, k in zip(pooled["covered"], pooled["kept"], strict=True)
    ]
    pooled["coverage_low"] = [bound.low for bound in bounds]
    pooled["coverage_high"] = [bound.high for bound in bounds]
    return pooled


def departed_groups(cells: pd.DataFrame) -> list[tuple[str, str]]:
    """The ``(arm, law)`` groups whose pooled exact 99% coverage interval lies wholly outside
    [0.92, 0.98]: a confirmed departure."""
    c_low, c_high = MARGINS.calibration_coverage
    pooled = law_arm_pool(cells)
    outside = (pooled["coverage_high"] < c_low) | (pooled["coverage_low"] > c_high)
    return [(str(arm), str(law)) for arm, law in pooled.index[outside]]


def predictive_family_pass(cells: pd.DataFrame, replicates: int) -> float:
    """The predictive family final pass: over each ``(arm, law)`` group, the expectation of its
    cells' joint final pass under the binomial noise of its pooled coverage
    (:func:`law_arm_pool`), multiplied over groups.

    The cells of a group share one pooled coverage, so a group of ``m`` cells contributes
    ``E[p^m]``, not ``(E p)^m``; groups are independent.  The rule assumes a group's cells sit at
    its pooled coverage, so it cannot see a weak cell that pooling averages away
    (:func:`plugin_final_passes` reports it).
    """
    log = 0.0
    for _, group in law_arm_pool(cells).iterrows():
        p = predictive_pass(
            replicates, float(group["coverage"]), int(group["kept"]), power=int(group["cells"])
        )
        if p <= 0.0:
            return 0.0
        log += math.log(p)
    return math.exp(log)


def pooled_replicates(cells: pd.DataFrame) -> int | None:
    """The pooled predictive rule: the smallest multiple of 400, from the at-target size
    (:func:`at_target_replicates`) up to :data:`REPLICATE_CAP`, with family final pass >= 0.95."""
    start = at_target_replicates(len(family_cells(CANDIDATES[0]))) or REPLICATE_CAP
    for replicates in range(start, REPLICATE_CAP + 1, REPLICATE_STEP):
        if predictive_family_pass(cells, replicates) >= FAMILY_PASS:
            return replicates
    return None


def at_target_replicates(cells: int) -> int | None:
    """The at-target size: coverage 0.95, family product of ``cells`` first-read passes >= 0.95.

    It sizes the fallback and floors the pooled rule, so that a top-up stays an exception.
    """
    per_cell = FAMILY_PASS ** (1.0 / cells)
    for replicates in range(REPLICATE_FLOOR, REPLICATE_CAP + 1, REPLICATE_STEP):
        if cell_pass_probability(replicates, NOMINAL) >= per_cell:
            return replicates
    return None


def at_target_family_pass(replicates: int, cells: int) -> float:
    """The family pass at ``replicates`` when every one of ``cells`` sits at coverage 0.95."""
    return cell_pass_probability(replicates, NOMINAL) ** cells


def fallback_applies(cells: pd.DataFrame) -> bool:
    """Whether some ``(arm, law)``'s pooled predictive SD of coverage is at least
    :data:`FALLBACK_SD`: the pilot is too small to size on."""
    return bool((law_arm_pool(cells)["predictive_sd"] >= FALLBACK_SD).any())


def fallback_replicates(cells: pd.DataFrame) -> tuple[int | None, list[int]]:
    """The fallback's at-target size, and the rows whose pilot it extends.

    A cell whose plug-in pass at that size, at its own pilot coverage, is below
    :data:`EXTEND_BELOW` has its pilot extended.
    """
    replicates = at_target_replicates(len(family_cells(CANDIDATES[0])))
    size = replicates if replicates is not None else REPLICATE_CAP
    extend = [
        int(index)
        for index, row in cells.iterrows()
        if cell_pass_probability(size, float(row["coverage"])) < EXTEND_BELOW
        and int(row["kept"]) < PILOT_EXTENSION
    ]
    return replicates, extend


def binding_cells(cells: pd.DataFrame) -> list[int]:
    """The rows to extend when a precise pilot reaches no size: every cell, still under
    :data:`PILOT_EXTENSION` kept fits, of an ``(arm, law)`` whose predictive joint final pass at
    :data:`REPLICATE_CAP` is below its even share of :data:`FAMILY_PASS`.

    Such a pilot has not shown a departure (no pooled interval lies outside [0.92, 0.98]); it only
    cannot exclude a coverage near 0.925.  More pilot fits for the binding groups settle which,
    so the plan returns to review only once they are extended and still reach no size.
    """
    pooled = law_arm_pool(cells)
    share = FAMILY_PASS ** (1.0 / len(pooled))
    binding = {
        key
        for key, group in pooled.iterrows()
        if predictive_pass(
            REPLICATE_CAP, float(group["coverage"]), int(group["kept"]), power=int(group["cells"])
        )
        < share
    }
    return [
        int(index)
        for index, row in cells.iterrows()
        if (row["arm"], row["law"]) in binding and int(row["kept"]) < PILOT_EXTENSION
    ]


def topup_cpu_hours(law: str, n: int, arm: str, band: str, tuning: pd.DataFrame) -> float:
    """CPU hours of one cell's top-up: :data:`TOPUP_KEPT` own kept fits of its one arm, at its
    unit's tuned yield (:func:`cpu_hours`); ``nan`` for an untuned unit."""
    row = tuning.loc[(tuning["law"] == law) & (tuning["n"] == n) & (tuning["band"] == band)]
    if not len(row) or not bool(row["ok"].iloc[0]):
        return math.nan
    unit = (law, n, band, float(row["mass"].iloc[0]), float(row["lower_share"].iloc[0]))
    return cpu_hours({band: TOPUP_KEPT}, [unit], [arm])


def plugin_final_passes(cells: pd.DataFrame, replicates: int) -> pd.DataFrame:
    """Each cell's plug-in final pass at ``replicates``: :func:`gridded_outcomes` at its own
    pilot coverage, lowest first.  A report: a pilot cell's coverage is noisy, so the product
    of these is pessimistic, and it gates nothing."""
    out = cells[["law", "n", "arm", "band", "kept", "coverage"]].copy()
    out["pass_final"] = [gridded_outcomes(replicates, float(c))["pass_final"]
                         for c in out["coverage"]]  # fmt: skip
    return out.sort_values(["pass_final", "law", "n", "arm", "band"], kind="stable")


def sizing(cells: pd.DataFrame, tuning: pd.DataFrame | None = None) -> dict[str, Any]:
    """The mechanical sizing of the primary from the pilot's cell readings.

    ``rule`` is ``pooled`` (the pooled predictive rule sized it), ``fallback`` (some pooled
    ``(arm, law)`` is too imprecise: at-target size, and the named cells' pilots are extended),
    ``extend`` (no departure, but no R up to :data:`REPLICATE_CAP` reaches the family final pass:
    the binding groups' pilots are extended, :func:`binding_cells`, and the pilot is sized again),
    or ``review``: the pilot is precise and either some ``(arm, law)``'s pooled 99% interval lies
    wholly outside [0.92, 0.98] (:func:`departed_groups`) or no R up to :data:`REPLICATE_CAP`
    reaches the family final pass.  ``review`` is a confirmed departure: ``replicates`` is
    ``None`` and the plan returns to review.

    ``family_pass`` is the predictive family final pass at the size (at the cap when there is
    none), and ``at_target_family_pass`` the first-read family pass at the at-target size with
    every cell at 0.95.  ``expected_topped_cells`` is the expected count of cells unresolved at
    the first read (an upper bound on those topped up, since only decisive cells are), and
    ``expected_topup_cpu_hours`` their expected top-up cost from ``tuning`` (``None`` without
    it).  ``plugin_family_pass`` and ``plugin_weakest`` report the per-cell plug-in final passes
    (:func:`plugin_final_passes`), which see a weak cell that pooling averages away.
    """
    reported = reported_groups(cells)
    cells = gated(cells)
    family = len(family_cells(CANDIDATES[0]))
    target = at_target_replicates(family)
    at_target = {"at_target_replicates": target,
                 "at_target_family_pass": at_target_family_pass(target or REPLICATE_CAP, family)}  # fmt: skip
    if cells.empty:
        return {"rule": "none", "replicates": None, "extend": [], "family_pass": 0.0,
                **at_target, "reported_groups": reported}  # fmt: skip
    pooled = law_arm_pool(cells)
    departed: list[tuple[str, str]] = []
    if fallback_applies(cells):
        replicates, extend = fallback_replicates(cells)
        rule = "fallback"
    else:
        departed = departed_groups(cells)
        replicates, extend = (None if departed else pooled_replicates(cells)), []
        rule = "pooled" if replicates is not None else "review"
        if rule == "review" and not departed:
            extend = binding_cells(cells)
            rule = "extend" if extend else "review"
    size = replicates or REPLICATE_CAP
    family_pass = predictive_family_pass(cells, size)
    unresolved = {
        key: predictive_pass(size, float(g["coverage"]), int(g["kept"]), "unresolved")
        for key, g in pooled.iterrows()
    }
    chances = [unresolved[(arm, law)] for arm, law in zip(cells["arm"], cells["law"], strict=True)]
    topup_hours = None
    if tuning is not None:
        costs = [topup_cpu_hours(law, int(n), arm, band, tuning)
                 for law, n, arm, band in zip(cells["law"], cells["n"], cells["arm"],
                                              cells["band"], strict=True)]  # fmt: skip
        topup_hours = float(np.nansum(np.multiply(chances, costs)))
    plugin = plugin_final_passes(cells, size)
    return {"rule": rule, "replicates": replicates, "extend": extend,
            "family_pass": family_pass, **at_target,
            "departed": [list(group) for group in departed],
            "expected_topped_cells": float(np.sum(chances)),
            "expected_topup_cpu_hours": topup_hours,
            "plugin_family_pass": float(np.prod(plugin["pass_final"])),
            "plugin_weakest": plugin.head(10).to_dict("records"),
            "groups": pooled.reset_index().to_dict("records"),
            "reported_groups": reported}  # fmt: skip


def reported_groups(cells: pd.DataFrame) -> list[dict[str, Any]]:
    """The pooled readings (:func:`law_arm_pool`) of the reported, ungated arms
    (:data:`REPORTED_ARMS`): a report, read by nothing."""
    if not len(cells):
        return []
    reported = cells.loc[cells["arm"].isin(REPORTED_ARMS)]
    return law_arm_pool(reported).reset_index().to_dict("records") if len(reported) else []


def false_pass(replicates: int, coverage: float = FALSE_PASS_COVERAGE) -> float:
    """The designed chance that a cell of true coverage ``coverage`` passes the coverage rule."""
    return cell_pass_probability(replicates, coverage)


def boundary_power(replicates: int, coverage: float, level: float = LEVEL) -> float:
    """P(the exact ``level`` coverage interval's upper end < 0.95) at true ``coverage``."""
    hits = np.arange(replicates + 1)
    upper = np.array(
        [clopper_pearson(int(h), replicates, confidence_level=level).high for h in hits]
    )
    below = hits[upper < NOMINAL]
    return float(binom.cdf(below.max(), replicates, coverage)) if len(below) else 0.0


# ---------------------------------------------------------------- thick-cell bias
def thick_value(law: str, n: int = THICK_N) -> float:
    """A law's tuning value at its thick cell for record ``n``.

    :data:`THICK_CHOICE`, with ``balanced``'s expected cell rows scaled from
    :data:`THICK_REFERENCE_N` to ``n``, so its cell grows with n as every other law's does.
    """
    value = THICK_CHOICE[law]
    return value * n / THICK_REFERENCE_N if law == "balanced" else value


def thick_bias_limit(draws: int = THICK_DRAWS, n: int = THICK_N) -> float:
    """The largest thick-cell bias reading, in SD units at :data:`THICK_REFERENCE_N`, the gate
    accepts.

    The reading is the mean over ``draws`` of ``z = (psi - truth) / std_err`` at record ``n``,
    times ``sqrt(THICK_REFERENCE_N / n)``.  A bias that does not vanish with n (a misspecified
    learner's) is ``b`` SDs of an n = 2,000 fit, so ``z`` has mean ``b sqrt(n / 2000)`` and SD
    about 1, and the reading has mean ``b`` and SD ``sqrt(2000 / n) / sqrt(draws)`` (0.05 at four
    draws of 200,000).  The gate fails only when the reading's 99% interval lies wholly beyond
    :data:`THICK_BIAS`: the limit is ``0.1 + z_{0.995} sqrt(2000 / n) / sqrt(draws)``, 0.229 at
    the declared settings.
    """
    spread = math.sqrt(THICK_REFERENCE_N / n) / math.sqrt(draws)
    return THICK_BIAS + float(norm.ppf(0.5 + LEVEL / 2.0)) * spread


def thick_readings(
    law: str,
    draws: int = THICK_DRAWS,
    *,
    arms: Sequence[str] = THICK_ARMS,
    n: int = THICK_N,
    spec: Law | None = None,
) -> dict[str, dict[str, float]]:
    """The thick-cell bias reading of each arm (:func:`thick_bias_limit`), with its fits.

    ``draws`` draws of the design stream at :func:`thick_value`, every arm on the same data.
    Folds do not change a learner class's asymptotic bias, so the gate fits one in-sample and
    one cross-fitted class (:data:`THICK_ARMS`).  ``spec`` replaces the law's fit arguments, for
    the mutation control.
    """
    value = thick_value(law, n)
    chosen = [arm for arm in ARMS if arm.name in arms]
    z: dict[str, list[float]] = {arm.name: [] for arm in chosen}
    k_effs = []
    truth = LAWS[law].truth
    for draw in range(draws):
        data, fold_seed = draw_data("design", law, n, "thick", draw, value)
        k_effs.append(information(law, data))
        for arm in chosen:
            reading = fit_arm(law, arm, data, fold_seed, spec=spec)
            if reading["status"] == "ok":
                z[arm.name].append((reading["estimate"] - truth) / reading["std_error"])
    scale = math.sqrt(THICK_REFERENCE_N / n)
    return {
        arm.name: {
            "kept": float(len(z[arm.name])),
            "mean_z": float(np.mean(z[arm.name])) if z[arm.name] else math.nan,
            "bias_over_sd": float(np.mean(z[arm.name])) * scale if z[arm.name] else math.nan,
            "min_k_eff": float(min(k_effs)),
        }
        for arm in chosen
    }


# ---------------------------------------------------------------- budget
def draws_per_kept(mass: float, lower_share: float = 1.0) -> float:
    """Draws per kept fit at a tuned in-band mass (:func:`kept_per_draw`)."""
    return 1.0 / kept_per_draw(mass, lower_share)


def cpu_hours(
    kept: Mapping[str, int],
    units: Iterable[tuple[str, int, str, float, float]],
    arms: Sequence[str] | None = None,
) -> float:
    """CPU hours of a stage: ``kept`` fits per band name, over each generating unit's yield.

    ``units`` lists ``(law, n, band, mass, lower_share)``, as ``tuning.csv`` holds them; every
    draw of a unit fits ``arms`` (all five by default) and reads ``k_eff`` once.
    """
    names = [arm.name for arm in ARMS] if arms is None else list(arms)
    seconds = 0.0
    for _law, n, band, mass, lower_share in units:
        if band not in kept:
            continue
        per_draw = SMOKE_KEFF_SECONDS + sum(SMOKE_SECONDS[(name, n)] for name in names)
        seconds += kept[band] * draws_per_kept(mass, lower_share) * per_draw
    return seconds / 3_600.0


def stage_bands(stage: str, candidate: int = CANDIDATES[0], replicates: int = 0) -> dict[str, int]:
    """The bands of a stage with their target kept fits."""
    if stage == "pilot":
        return {band.name: PILOT_KEPT for band in family_bands(CANDIDATES[0])}
    bands = {band.name: replicates for band in family_bands(candidate)}
    bands[boundary_band(candidate).name] = BOUNDARY_KEPT
    return bands


def units(bands: Sequence[str]) -> list[tuple[str, int, str]]:
    """Every generating unit ``(law, n, band)`` of a stage."""
    return [(law, n, band) for band in bands for n in RECORDS for law in LAWS]
