"""The PR 3 interval screen: committed rows read under correlated MOVER and the skew-widened t.

The package forms the interval of an unclustered bounded difference of two bounded means of one
fit by correlated MOVER on the two means' logit intervals, and the interval of an unclustered
estimate of a continuous outcome by the skew-widened t (``docs/technical-reference/inference.md``,
"Small-sample scale").  The committed rows of the registered studies were written under the
identity normal interval of a difference and the normal interval of a continuous estimate.
:mod:`tests.studies.evidence.interval_audit` screens the bounded means; this module screens the
two classes PR 3 moved, one row per registered study in :data:`SCREEN_FILE`.

**Differences: recomputed exactly.**  MOVER is a deterministic function of the two arm estimates
and standard errors and of the difference's standard error: the correlation is
``(s_1^2 + s_0^2 - s_d^2) / (2 s_1 s_0)``, exact where the difference's curve is the difference of
its arm curves.  So a committed difference whose replicate also records both arm rows is
recomputed with no refit.  The screen finds the arms by the estimate identity: a group ``D`` is a
paired difference when two groups ``A`` and ``B`` of the same replicates, every estimate inside
``(0, 1)``, give ``d = a - b`` to :data:`IDENTITY_TOLERANCE` on every replicate and an implied
correlation inside ``[-1, 1]``, and ``D``'s name does not read a level (``b = a - d`` holds too).  That is the identity :func:`cleverly.inference.with_components`
checks before it records the arms, so the pairing is the package's.  A paired group whose
committed ``covered`` is not the plain identity interval (a t or cluster reference, or a margin)
is outside MOVER's scope, as the package keeps a clustered estimate on its own reference, and is
counted in ``out_of_scope``.  A difference with no recorded arms (a truth row of a difference
head, or a property cell whose name reads ``ate``, that pairs with nothing) is counted in
``unpaired``: the screen cannot recompute it, and MOVER can narrow one of its sides, so no
widening bounds it either.  An unpaired difference never enters the widening screen, and a study
with one is never ``neutral`` until its refit records settle it.  Each moved group is judged as the bounded-mean screen judges one: a truth group
flips when its exact coverage interval changes side of the coverage floor, and a property family
with a crossing is re-judged by the study's own ``summarize_properties``
(:func:`tests.studies.evidence.interval_audit._moved_verdicts`), with ``rejected`` recomputed
against the null 0 where the committed ``rejected`` reads it.

**Continuous estimates: a widening screen.**  No committed study outside ``small-sample-wald``
and ``asymmetric-wald`` records the degrees of freedom or the curve's acceleration that the
skew-widened t reads, so these rows cannot be recomputed.  The skew-widened interval contains the
normal interval on every sample (``max(t, t - aK) >= t >= z`` on each side), so coverage can only
rise and rejections only fall, and it lies inside the symmetric interval of half-width
``z f se`` once ``f >= (t + |a| K) / z``.  The screen reads every group that is not a paired difference and whose
committed ``covered`` is the plain normal interval (a superset: it cannot tell a continuous
outcome from a binary one), and every power cell whose ``covered`` is the coverage of the null 0
(``1 - rejected``, read on its rejections, which a widening lowers, so power can fall below a
declared floor), at each factor of :data:`FACTORS`, and names each verdict that moves
with the smallest factor that moves it.  A verdict that moves at no factor is neutral for any
skew-widened interval inside the largest one.  A verdict that moves needs the refits of plan 9.8
(the smallest df and the 99% quantile of ``|a| K`` over ``R_a`` refits) to say whether its study
is neutral or moved; a verdict that reads only the coverage floor or a type I error cannot move
against the study, because both readings only improve.

**The refit audit settles the rest** (:mod:`tests.studies.evidence.asymmetric_refit`, plan 9.8).
A study with a widening flip or an unpaired difference reads ``refits`` until its committed refit
records say which of its groups take MOVER or the skew-widened t at head (the scope refit of
replicate 0) and by how much (``R_a`` = 20 refits of each such group).  A group taking neither
drops out; a remaining group's committed verdicts are judged at each end of each side of its R_a
bound (:func:`side_bounds`, :data:`CORNERS`), narrowing as well as widening, by the study's own
rule.  No verdict moving makes the study ``neutral``; a move lists it as ``moved``, for a targeted
rerun.  ``tests/unit/test_asymmetric_audit.py`` fails while any study reads ``refits``.

**A moved study is settled by a full refit** (the ``settle`` stage).  The bound is conservative,
so ``moved`` means only that a verdict may move.  When the study's ``settle.csv`` refits every
committed replicate of a remaining group, the screen drops the bound for that group and judges
its committed verdicts on each replicate's refitted shipped interval
(:func:`settled_verdicts`), by the same rule (:func:`bound_flips` with ``exact``).  The refitted
interval is placed on the committed row: a refit that replays it is used as fitted, and an
accepted mismatch (the replay rule below) is moved to the committed estimate and scaled by the
committed standard error.  A replicate whose refit reads no package interval (``own``) keeps
its committed ``covered``.  The substitution holds only where the committed ``covered`` is the
refit's own normal interval on every replicate (the interval the committed run read); a group
failing that check, or missing a replicate, stays on its bound.  A verdict that moves on the
exact intervals alone is listed ``<verdict>@settled`` and the study stays ``moved``, for a real
regeneration; a study whose flips all clear reads ``neutral``, settled by full refit.  A power
cell whose committed ``covered`` is the coverage of the null 0 (``1 - rejected``) is settled on
its rejections against 0.  A moved study approved for regeneration (:data:`REGENERATE`) is not
settled.

**A refit that misses its committed row** (``replay`` = ``mismatch``) is judged, not discarded
(:func:`replay_shifts`).  The R_a bound is a ratio of the shipped to the normal half-width per
side, and the screen applies it to the *committed* row's estimate and standard error, so a
refit that differs from the committed fit still bounds the committed interval when the ratio
does not depend on the difference.  The skew-widened t's ratio on each side is
``max(q, q +- a K) / z``: a function of the degrees of freedom and of the acceleration of the
influence curve alone, free of the estimate and of the standard error.  MOVER's ratio reads the
arms' positions in their standard errors.  The bound is the 99% quantile of 20 replicates
inflated by 1.5, built over fits that differ from one another by about one sampling standard
deviation in estimate and in standard error, and it is applied to every committed replicate,
most of which were never refitted.  A refit within :data:`SHIFT_LIMIT` of those deviations of
its committed row is a perturbation well inside the spread the bound already spans, so the
mismatch is recorded and counted (``replay_shifts``) and the bound is applied.  A row whose
refit reads no package interval (``own``) is accepted whatever its shift: the scale is set by
the code path, not by the estimate, and no shipped interval reaches its verdict.  A group the
screen never judges is accepted too.  Any other mismatch (a larger shift, or a refit that
failed where the committed fit did not) leaves the study reading ``refits`` with
``mismatch:<k>``.  A refit stage fits whole keys, so its records also hold groups the stage was
not run for; a mismatch in a group that takes neither new scale (or that the screen recomputes
exactly) is accepted and counted, as the bound never reads it.  :data:`REPLAY_CAUSES` records the diagnosed cause of each study's
mismatches: a fit that moved on main after the study's run (``stale on main``, routed to that
study's owner, not a PR 3 defect), floating-point drift between machines, or a row whose
estimate column PR 3 itself moves.

Refresh the screen with::

    python -m tests.studies.evidence.asymmetric_audit --jobs 4
"""

from __future__ import annotations

import argparse
import re
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit, logit

from tests.studies.evidence import interval_audit
from tests.studies.evidence.manifest import read_rows, row_file_exists
from tests.studies.evidence.registry import ROOT, StudyRecord, registered

#: The screen, one row per registered study.
SCREEN_FILE = ROOT / "tests" / "canonical" / "asymmetric-audit-screen.csv"

#: The columns of the screen, in order.
SCREEN_COLUMNS = (
    "study",
    "disposition",
    "paired_groups",
    "out_of_scope",
    "moved_groups",
    "max_coverage_change",
    "mover_flips",
    "unpaired",
    "widening_groups",
    "widening_flips",
    "scope",
    "remaining_groups",
    "bound_flips",
    "replay_shifts",
    "reason",
)

#: The absolute tolerance of the estimate identity ``d = a - b`` that pairs a difference.
IDENTITY_TOLERANCE = 1e-9

#: The symmetric widening factors of the continuous screen, as multiples of the normal
#: half-width.  ``t`` at 250 df is 1.0062 times ``z`` and at 30 df 1.0396 times; the widening
#: ``|a| K`` adds about ``2 z^2 + 1 = 8.7`` times the curve's acceleration.
FACTORS = (1.02, 1.05, 1.10, 1.25)

#: The truth-row heads of a bounded difference: the built-in difference targets and the
#: longitudinal contrast.  A truth group of such a head that pairs with no arms is ``unpaired``.
DIFFERENCE_HEADS = frozenset(
    {"ate", "atc", "att", "ate_regime", "ate_learned_rule", "ate_ipsi", "ate_policy"}
    | {"ate_rr_tilt", "ate_regimen", "risk_difference"}
)

#: A property cell whose name reads a treatment-effect difference.
_DIFFERENCE_CELL = re.compile(r"(^|_)(ate|att|atc)(_|$|\[)")
#: A property cell whose name reads a level: never a difference, since ``b = a - d`` holds
#: whenever ``d = a - b`` does.
_LEVEL_CELL = re.compile(r"(^|_)(ey\d*|ey_[a-z_]+|risk|cif|survival)(_|$|\[)")

#: Studies the screen does not recompute, and why: their committed rows already hold the
#: shipped interval, or hold a candidate rule as the record of what a study measured.  Shipped
#: speaks of MOVER, the logit interval and the skew-widened t; ``tests/canonical/recorded-before.md``
#: dates each later change.
CURRENT: dict[str, str] = {
    "asymmetric-wald": "its rows carry the shipped rules: MOVER, the logit interval and the "
    "skew-widened t",
    "small-sample-wald": "its rows hold the rule it measured, the record under "
    "F3-normal-reference, not a shipped interval",
    "canonical-stratified-tmle": "regenerated under the shipped intervals (X151 F1 and F5, "
    "ded3efe56d). The earlier refits assume identity-normal coverage.",
    # Regenerated under the shipped intervals (Fix-3 step 7d, run branch fix3-refit-audit).
    "ctmle-derivative": "regenerated under the shipped intervals (Fix-3 PR 3, step 7d)",
    "weighted-ltmle": "regenerated under the shipped intervals (Fix-3 PR 3, step 7d)",
    "refuter-calibration-band": "regenerated under the shipped intervals (Fix-3 PR 3, step 7d)",
    "cde-tmle": "regenerated under the shipped intervals (Fix-3 PR 3, step 7d)",
    "hazard-time-varying-multinode": "reported and unadjusted intervals checked on the same fits (X334)",
    "dose-response": "regenerated under the shipped intervals (Fix-9)",
    "hazard-mtp": "regenerated under the shipped intervals (Fix-9)",
    "mtp-tuning": "regenerated under the shipped intervals (Fix-9)",
    "mtp-pricing": "regenerated under the shipped intervals (Fix-9)",
    "mtp-policy-variance": "reported and unadjusted intervals checked on the same fits (X334)",
    "shift-policies": "regenerated under the shipped intervals (Fix-9)",
    "vector-mtp": "regenerated under the shipped intervals (Fix-9)",
    "mtp-boundaries": "regenerated under the shipped intervals (Fix-9)",
    "longitudinal-sdr": "regenerated under the shipped intervals (Fix-9)",
    "longitudinal-mtp": "regenerated under the shipped intervals (Fix-9)",
    "policy-point-mtp": "regenerated under the shipped intervals (Fix-9)",
    "dose-response-npcausal": "regenerated under the shipped intervals (Fix-9)",
    "canonical-stratified-incremental-msm": "regenerated under the shipped intervals (Fix-9)",
    "stochastic-categorical-ltmle": "regenerated under the shipped intervals (Fix-7 part A)",
    "mtp-density-tails": "its rows were written under the shipped intervals (Fix-9)",
    # First run after the intervals shipped (X101 declared run at 927379cf).
    "refuter-calibration-continuous-survival": "run under the shipped intervals (X101 "
    "declared run)",
    "refuter-sampled": "run under the shipped intervals (X106 H declared run)",
    "learned-rule-contrast-comparators": "run under the shipped intervals (X123 (d) declared "
    "run at 2dd46004)",
    "parametric-gformula": "regenerated under the shipped intervals (rule-cell declared run at "
    "b778e4dd)",
    "point-mtp-tuning": "run under the shipped intervals (X75 S2 declared run at 5d2b0b2)",
    "learner-assessment-point": "run under the shipped intervals (X130 Part A declared run at "
    "27b00fcb)",
    "learner-assessment-dose": "run under the shipped intervals (X130 Part B declared run at "
    "b7003652)",
    "learner-assessment-families": "run under the shipped intervals (X130 Part D declared run "
    "at f203d7a3)",
    "learner-assessment-longitudinal": "run under the shipped intervals (X130 Part C declared "
    "run at b31ed819)",
    "inverse-weight-calibration": "run under the shipped intervals (X132 Part A rerun at 7f60fe28)",
    "inverse-weight-calibration-longitudinal": "run under the shipped intervals (X132 Part B "
    "rerun at 7f60fe28)",
    "inverse-weight-calibration-families": "run under the shipped intervals (X132 Part C "
    "declared run at 7f60fe28)",
    "survival-calibration-continuous": "run under the shipped intervals (X131 Part A second rerun at "
    "8e4cda89)",
    "survival-calibration-local": "run under the shipped intervals (X131 Part B rerun at ef741538)",
    "longitudinal-calibration": "run under the shipped intervals (X131 Part C rerun at 041cd884)",
    "calibration-columns": "run under the shipped intervals (X344 declared run at 009bf1f9)",
    "learner-assessment-reassignment": "run under the shipped intervals (X130 A3 declared "
    "primary run at d8ec2236)",
    "mtp-tuning-extensions": "run under the shipped intervals (X75 S1 declared run at 7f21017)",
    "blip-projection": "run under the shipped intervals (X99 declared run at 08459dcf)",
    "blip-projection-ladder": "run under the shipped intervals (X99 declared run at 08459dcf)",
    "mediation-static": "run under the shipped intervals (X5 PR 1 declared run)",
    "mediation-incremental": "run under the shipped intervals (X5 PR 2 declared run at 84741ebc)",
    "mediation-incremental-slow-g": "run under the shipped intervals (X5 PR 2 declared run at "
    "84741ebc)",
    "learned-rule-ovb-limits": "run under the intervals shipped at 80da1a41 (X11 (n2) declared run)"
    "; the limits of a binary mean changed in #1310, see recorded-before.md",
    "ovb-limit-default-level": "run under the intervals shipped at 3c19a0c6 (X321 declared run)"
    "; the limits of a binary mean changed in #1310, see recorded-before.md",
    "ovb-limit-plain": "run under the shipped intervals (X326 declared run at d533fa17)",
    "few-cluster-point-estimands": "run under the shipped intervals (X54 (l) S-l1 declared runs: "
    "the primary at 871dbf76fbf reads each estimate's shipped interval; the property cells read "
    "the study's own reference intervals from the moments)",
    "few-cluster-longitudinal-designs": "run under the shipped intervals (X54 (l) S-l2 declared "
    "runs: the primary reads the estimate's shipped interval; the property cells read the study's "
    "own reference intervals from the moments)",
    "few-cluster-longitudinal-msm": "run under the shipped intervals (X54 (l) S-l3 declared "
    "runs: the primary reads the estimate's shipped interval; the property cells read the study's "
    "own reference intervals from the moments)",
    "replicate-weight-tmle": "run under the shipped intervals (X2 S1 declared run at 9e1de8e9)",
    "replicate-weight-ltmle": "run under the shipped intervals (X2 S2 declared run at 5a7d6609)",
    # X182-F8: every positive row reads the fit's reported interval (``reported_inference``,
    # or the reported ratio interval on the log scale) at 40 or more clusters.
    "clustered-in-sample-tmle": "run under the shipped intervals (X182-F8 declared run at "
    "0778311f)",
    # X238: every positive row reads the fit's reported interval, and the driver stops on a draw
    # whose interval is not its standard error times the shipped critical value.
    "clustered-site-composition": "run under the shipped intervals (X238 declared run at c69b4202)",
    "in-sample-design-width": "run under the shipped intervals (X237 declared run at d80d4309)",
    "in-sample-design-width-events": "run under the shipped intervals (X237 declared run at "
    "f264877c)",
    "in-sample-design-width-longitudinal": "run under the shipped intervals (X237 declared run at "
    "04bc4e2e)",
    # Regenerated in full at 0.2.9 with the sanity phase at 1,000 replications (Fix-7 part D).
    "refuter-calibration-longitudinal": "regenerated under the shipped intervals (Fix-7 part D)",
    "refuter-calibration-point": "regenerated under the shipped intervals (Fix-7 part D)",
    # X7: every row reads the package interval (``reported_inference``), and each run's commit
    # already shipped MOVER and the skew-widened t.
    "two-phase-tmle": "run under the shipped intervals (X7 S1 declared run at 40dab1b5)",
    "two-phase-tmle-small": "run under the shipped intervals (X7 S1 declared run at 0fba614d)",
    "case-control-known-prevalence": "run under the shipped intervals (X7 S2 declared run at "
    "cf4e6f22)",
    "case-control-known-prevalence-small": "run under the shipped intervals (X7 S2 declared run "
    "at 914d8b49)",
    # R1: each row reads the ``riesz_tmle`` estimate's reported interval at its run.
    "riesz-direct": "run under the shipped intervals (R1 declared run at 20e63ff9)",
    "riesz-point": "run under the shipped intervals (R1 declared run at 1c9b0202)",
    "riesz-regimen": "run under the shipped intervals (R1 declared run at a6f56b3a)",
    "riesz-weak-overlap": "run under the shipped intervals (R1 declared run at 8a03c449)",
    "deep-ltmle-stack": "run under the shipped intervals (X94 part D declared run at 336ce617)",
    # X165-F10b: every row reads the median fit's reported interval (``estimate.ci``), the
    # split-adjusted variance on the fit's t reference, not the identity normal interval.
    "structural-nested-mean-repeated": "run under the shipped intervals (X165-F10b declared "
    "run at caaa4a2f)",
    "dose-response-near-floor": "run under the shipped intervals (X290 declared run at 0a173895)",
    "projection-thin-cells": "run under the shipped intervals (X319 declared run at b5268477; its "
    "two four-visit hazard cells, X343 rerun at 363cc3d8)",
    "msm-cumulative-bound": "run under the shipped intervals (X338 declared run at ba043e62)",
    "outcome-floor-targeting": "run under the shipped intervals (X337 declared run at 12fe60a9)",
    "thin-node-supplement": "run under the shipped intervals (X353 declared run at 71d6b412)",
    "learned-rule-fold-covariance": "run under the shipped intervals (X332 declared run at 98b6dd88)",
    "learned-regimen-fold-covariance": "run under the shipped intervals (X335 declared run at "
    "5638348d)",
    "learned-rule-optimal-regret": "run under the shipped intervals (X331 declared run at 7245d8dd)",
    "replicate-thin-projections": "run under the shipped intervals (X336 declared run at 89fd4bbc)",
    "working-model-few-events": "run under the shipped intervals (X343 declared run at 363cc3d8)",
    "snmm-clustered-thin": "run under the shipped intervals (X318 declared run at b19edeba)",
    "snmm-few-rows": "run under the shipped intervals (X327 declared run at de96b5af)",
    "clustered-arm-reference": "run under the shipped intervals (X313 declared run at 4a5c1f63)",
    "snmm-near-floor": "run under the shipped intervals (X231 declared run at 2ab5edb8)",
    "composite-tmle-targets": "run under the shipped intervals (X239 declared run at e92cafce)",
    "five-fold-cvtmle": "run under the shipped intervals (X310 declared run at 668ac528)",
}

#: Why a study holds no verdict the shipped intervals move, for each study whose screen row
#: records a MOVER flip.
SCREEN_REASONS: dict[str, str] = {
    "continuous-survival-variance": "a continuous-time difference reads the joint delta-method "
    "interval on the identity scale, never MOVER: its scope refit (asymmetric-refit/"
    "continuous-survival-variance/scope.csv) replays every row with scale identity, so the "
    "screen's MOVER recomputation does not reach a committed verdict; the flipped row is in "
    "the reported cell v2_heavy_weights",
}

#: The studies whose rows are ends of a sensitivity bound, read through
#: :func:`~cleverly.sensitivity._limits.bound_limits` or
#: :func:`~cleverly.sensitivity._limits.moved_mean_half_width`.  Refit records of these studies count
#: only when a recorder at :data:`~asymmetric_refit.BOUND_RECORDER` or later wrote them, as an
#: older recorder never saw those reads and matched every row ``own``.
#: ``tests/unit/test_asymmetric_audit.py`` ties this set to the studies that call the bounds.
BOUND_END_STUDIES = frozenset(
    {
        "ovb-limit-coverage",
        "omitted-variable-bound-se",
        "omitted-variable-bound-plugin-se",
        "marginal-bound-limit-coverage",
        "learned-rule-ovb-limits",
        "ovb-limit-default-level",
        "ovb-limit-plain",
    }
)

#: Studies that read :mod:`cleverly.sensitivity` without a bound end in their rows, and why.
SENSITIVITY_NOT_BOUND_ENDS: dict[str, str] = {
    "evalue-limit-coverage": "cleverly.sensitivity.evalue maps the ratio interval itself and "
    "forms no bound_limits read",
    "inverse-weight-calibration": "it reads covariate_balance's null bands "
    "(cleverly.sensitivity._balance_bands), a test of the fitted score, and forms no "
    "sensitivity bound",
    "inverse-weight-calibration-longitudinal": "it reads covariate_balance's null bands over "
    "time (cleverly.sensitivity._balance_time_bands), a test of the fitted factors, and forms "
    "no sensitivity bound",
    "inverse-weight-calibration-families": "it reads covariate_balance's null bands on a "
    "continuous-time survival fit's confounding rows, a test of the fitted propensity, and "
    "forms no sensitivity bound",
    "missingness-tilt-inference": "the tilt's interval is the targeted fit's own estimate "
    "(cleverly.sensitivity._tilt_targeting), which the estimate recorder logs",
}

#: The moved studies approved for a full regeneration under the shipped intervals, and why.
#: The settle stage leaves them out (:func:`~asymmetric_refit.settle_targets`): their committed
#: rows are replaced, so settling them would judge rows about to go.
REGENERATE: dict[str, str] = {
    "ctmle-derivative": "settled by full refit and moved; regeneration approved (Fix-3, "
    "2026-11-18)",
    "weighted-ltmle": "settled by full refit and moved; regeneration approved (Fix-3, 2026-11-18)",
    "refuter-calibration-band": "settled by full refit and moved; regeneration approved "
    "(Fix-3, 2026-11-18)",
    "cde-tmle": "moved at the R_a bound; regenerated in full instead of settled, approved "
    "(Fix-3, 2026-11-18)",
    "hazard-time-varying-multinode": "moved at the R_a bound; a full regeneration (about 5 "
    "CPU-hours) costs less than its settle (about 175)",
}

#: How far a refit may sit from the committed row it replays, in sampling standard deviations
#: of the committed group's estimates and of its standard errors, for the R_a bound to apply
#: to the committed row (module docstring).  Declared before any R_a refit was read.
SHIFT_LIMIT = 0.25

_STALE = (
    "stale on main: the shift reproduces on the cloud machine at a4a8a15c, with the study's "
    "own seeds and learners, so a result-changing commit landed after the study's run"
)
_MACHINE = (
    "machine: the cloud machine replays the committed row exactly at a4a8a15c, so the shift "
    "is floating-point drift of the refit machine, not code"
)

#: The diagnosed cause of each study's replay mismatches in the WSL scope run at a4a8a15c
#: (Fix-3, 2026-11-14).  A study listed ``stale on main`` holds committed rows that main's
#: code no longer reproduces; that is its owner's to rerun, and the screen still bounds PR 3's
#: interval on its committed rows.
REPLAY_CAUSES: dict[str, str] = {
    "canonical-cvtmle": f"{_STALE}; already at 8f13a9ce (2026-11-07), so before Fix-11 (#639); "
    "its run commit 84d26a6b (0.1.2) is outside the retained history",
    "fold-evaluated-cvtmle": f"{_STALE}; the same crossfit_overfitting fit as canonical-cvtmle, "
    "run at d546049f (0.1.2)",
    "fold-targeted-cvtmle": f"{_STALE}; run at d546049f (0.1.2)",
    "canonical-ctmle-oat": f"{_STALE}; run at a8661971 (0.1.2); the row reads its own interval",
    "refuter-calibration-point": f"{_STALE}; already at 8f13a9ce, the merge that installed the "
    "artifacts from d0583c6b; the row is a refuter statistic the study forms itself",
    "survival-ctmle": f"{_MACHINE}; the collaborative selection is a greedy discrete path, so the "
    "drift takes other steps on WSL; every row reads its own interval",
    "dose-response": f"{_MACHINE}; at most 1.2e-7",
    "hazard-msm": f"{_MACHINE}; 8.7e-9",
    "refuter-calibration-band": f"{_MACHINE}; a refuter statistic the study forms itself",
    "adaptive-tmle-trial": "machine: the run commit c6f9e51c misses a3/psi on the cloud machine "
    "too (1.4e-6 there, 3.7e-7 on WSL), so the fit is sensitive to floating-point drift",
    "mtp-pricing": "machine or solver tolerance: at most 3.7e-7, not diagnosed further",
    "long-horizon-categorical-ltmle": "PR 3: the k5 band row's estimate is the pointwise "
    "control's max-t statistic, which reads the shipped pointwise intervals "
    "(simultaneous.standardized_deviation inverts the MOVER or skew-t test); its verdict reads "
    "the bootstrap band, whose critical value replays",
}


@dataclass(frozen=True)
class Group:
    """One row group: a truth group (scenario, estimand) or a positive property cell.

    Parameters
    ----------
    key : str
        ``scenario/estimand`` or ``property/cell``.
    kind : str
        ``"truth"`` or ``"property"``.
    pool : str
        The rows a pairing may read: the scenario of a truth group, or ``""`` for every
        positive property cell.
    rows : pandas.DataFrame
        The committed rows, indexed by replicate.
    index : pandas.Index
        The rows' index in the committed frame, in the order of ``rows``.
    """

    key: str
    kind: str
    pool: str
    rows: pd.DataFrame
    index: pd.Index


def _z(alpha: float) -> float:
    return float(stats.norm.ppf(1.0 - alpha / 2.0))


def mover_interval(
    d: Any,
    p1: Any,
    s1: Any,
    p0: Any,
    s0: Any,
    sd: Any,
    *,
    alpha: float = 0.05,
    correlated: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Correlated MOVER on the arms' logit normal intervals, vectorized; ``nan`` off ``(0, 1)``.

    Parameters
    ----------
    d : array-like
        The difference estimates, ``p1 - p0``.
    p1, p0 : array-like
        The arm estimates.
    s1, s0 : array-like
        The arm standard errors.
    sd : array-like
        The difference's standard error.
    alpha : float, default=0.05
        One minus the level.
    correlated : bool, default=True
        ``False`` drops the correlation term, the mutation control of the screen's test.

    Returns
    -------
    tuple of numpy.ndarray
        The lower and upper limits.
    """
    d, p1, s1, p0, s0, sd = (np.asarray(x, dtype=float) for x in (d, p1, s1, p0, s0, sd))
    z = _z(alpha)
    with np.errstate(invalid="ignore", divide="ignore"):
        inside = (p1 > 0.0) & (p1 < 1.0) & (p0 > 0.0) & (p0 < 1.0)
        q1, q0 = np.where(inside, p1, 0.5), np.where(inside, p0, 0.5)
        h1, h0 = z * s1 / (q1 * (1 - q1)), z * s0 / (q0 * (1 - q0))
        l1, u1 = expit(logit(q1) - h1), expit(logit(q1) + h1)
        l0, u0 = expit(logit(q0) - h0), expit(logit(q0) + h0)
        r = np.clip((s1**2 + s0**2 - sd**2) / (2.0 * s1 * s0), -1.0, 1.0)
        if not correlated:
            r = np.zeros_like(r)
        down1, up1, down0, up0 = q1 - l1, u1 - q1, q0 - l0, u0 - q0
        lower = d - np.sqrt(np.maximum(down1**2 + up0**2 - 2 * r * down1 * up0, 0.0))
        upper = d + np.sqrt(np.maximum(up1**2 + down0**2 - 2 * r * up1 * down0, 0.0))
    return np.where(inside, lower, np.nan), np.where(inside, upper, np.nan)


def _groups(record: StudyRecord, property_rows: pd.DataFrame | None) -> Iterator[Group]:
    path = record.artifacts / "replicates.parquet"
    if row_file_exists(path):
        rows = read_rows(path)
        rows = rows.loc[rows["implementation"] == record.implementation]
        for (scenario, estimand), group in rows.groupby(["scenario", "estimand"], sort=True):
            yield Group(
                f"{scenario}/{estimand}",
                "truth",
                str(scenario),
                group.set_index("replicate", drop=False),
                group.index,
            )
    if property_rows is not None:
        rows = property_rows.loc[property_rows["role"] == "positive"]
        for (prop, cell), group in rows.groupby(["property", "cell"], sort=True):
            if group["replicate"].is_unique:
                yield Group(
                    f"{prop}/{cell}", "property", "", group.set_index("replicate", drop=False),
                    group.index,
                )  # fmt: skip


def _values(group: Group, column: str) -> np.ndarray:
    return group.rows[column].to_numpy(dtype=float)


def _is_arm(group: Group) -> bool:
    estimate, se = _values(group, "estimate"), _values(group, "std_error")
    return bool(
        len(estimate)
        and np.isfinite(estimate).all()
        and ((estimate > 0.0) & (estimate < 1.0)).all()
        and (np.isfinite(se) & (se > 0.0)).all()
    )


def _is_level(group: Group, heads: frozenset[str]) -> bool:
    """Whether the group's name reads a level: a truth head of a bounded level, or a property
    cell whose name (before ``__``) reads one."""
    name = group.key.split("/", 1)[1]
    if group.kind == "truth":
        return name.split("[", 1)[0] in heads
    return bool(_LEVEL_CELL.search(name.split("__", 1)[0]))


def _is_candidate_difference(group: Group, heads: frozenset[str]) -> bool:
    estimate, se = _values(group, "estimate"), _values(group, "std_error")
    return bool(
        not _is_level(group, heads)
        and len(estimate)
        and np.isfinite(estimate).all()
        and (np.abs(estimate) <= 1.0).all()
        and (np.isfinite(se) & (se > 0.0)).all()
    )


def _suffix(key: str) -> str:
    return key.rsplit("__", 1)[-1] if "__" in key else ""


def pair(groups: list[Group], heads: frozenset[str] | None = None) -> dict[str, tuple[str, str]]:
    """Each paired difference of one pool: its key to the keys of its minuend and subtrahend.

    A pair must reproduce the difference's estimate on every one of its replicates to
    :data:`IDENTITY_TOLERANCE` and give an implied correlation inside ``[-1, 1]`` (to 1e-6)
    on each.  Among several pairs, the one whose property-cell suffix matches the difference's
    is taken, then the first in key order.  A group whose name reads a level (``heads``, by
    default :func:`~tests.studies.evidence.interval_audit.bounded_heads`) is never a
    difference, because ``b = a - d`` holds whenever ``d = a - b`` does.
    """
    heads = interval_audit.bounded_heads() if heads is None else heads
    arms = [group for group in groups if _is_arm(group)]
    found: dict[str, tuple[str, str]] = {}
    if len(arms) < 2:
        return found
    for difference in groups:
        if not _is_candidate_difference(difference, heads):
            continue
        first = difference.rows.index[0]
        holding = [arm for arm in arms if arm.key != difference.key and first in arm.rows.index]
        if len(holding) < 2:
            continue
        at_first = np.array([float(arm.rows.at[first, "estimate"]) for arm in holding])
        order = np.argsort(at_first)
        ordered = at_first[order]
        target = float(difference.rows.at[first, "estimate"])
        candidates = []
        for i, minuend in enumerate(holding):
            wanted = at_first[i] - target
            lo = np.searchsorted(ordered, wanted - IDENTITY_TOLERANCE, "left")
            hi = np.searchsorted(ordered, wanted + IDENTITY_TOLERANCE, "right")
            for j in order[lo:hi]:
                if j != i:
                    candidates.append((minuend, holding[j]))
        best: tuple[int, str, str] | None = None
        for minuend, subtrahend in candidates:
            replicates = difference.rows.index
            if not (
                replicates.isin(minuend.rows.index).all()
                and replicates.isin(subtrahend.rows.index).all()
            ):
                continue
            a = minuend.rows.loc[replicates]
            b = subtrahend.rows.loc[replicates]
            d = _values(difference, "estimate")
            gap = np.abs(d - (a["estimate"].to_numpy(float) - b["estimate"].to_numpy(float)))
            if not (gap <= IDENTITY_TOLERANCE).all():
                continue
            s1, s0 = a["std_error"].to_numpy(float), b["std_error"].to_numpy(float)
            sd = _values(difference, "std_error")
            r = (s1**2 + s0**2 - sd**2) / (2.0 * s1 * s0)
            if not (np.abs(r) <= 1.0 + 1e-6).all():
                continue
            match = int(_suffix(minuend.key) == _suffix(difference.key)) + int(
                _suffix(subtrahend.key) == _suffix(difference.key)
            )
            choice = (-match, minuend.key, subtrahend.key)
            if best is None or choice < best:
                best = choice
        if best is not None:
            found[difference.key] = (best[1], best[2])
    return found


def _identity_consistent(group: Group, z: float) -> bool:
    """Whether every committed ``covered`` is the identity normal interval's, to round-off."""
    estimate, se, truth = (_values(group, c) for c in ("estimate", "std_error", "truth"))
    covered = group.rows["covered"].to_numpy(dtype=int)
    distance = np.abs(estimate - truth) / se - z
    clear = np.abs(distance) > 1e-9
    return bool(((distance <= 0) == (covered == 1))[clear].all())


def _null_zero_consistent(group: Group, z: float) -> bool:
    if "rejected" not in group.rows.columns:
        return False
    rejected = group.rows["rejected"].to_numpy(dtype=float)
    if not np.isfinite(rejected).all():
        return False
    statistic = np.abs(_values(group, "estimate")) / _values(group, "std_error") - z
    clear = np.abs(statistic) > 1e-9
    return bool(((statistic > 0) == (rejected == 1))[clear].all())


@dataclass
class _Study:
    record: StudyRecord
    committed: pd.DataFrame | None
    groups: list[Group]


def _load(record: StudyRecord) -> _Study:
    path = record.artifacts / "property-replicates.parquet"
    committed = read_rows(path) if row_file_exists(path) else None
    groups = list(_groups(record, committed))
    if interval_audit._stopping_rule_study(record):
        groups = [
            group
            for group in groups
            if not group.key.endswith(
                (interval_audit.WITNESS_SUFFIX, interval_audit.WIDENED_SUFFIX)
            )
        ]
    return _Study(record, committed, groups)


def _judge(
    study: _Study,
    moved: dict[str, tuple[np.ndarray, np.ndarray | None]],
    groups: Mapping[str, Group],
) -> list[str]:
    """The verdicts that move when each group of ``moved`` takes its new ``covered`` and
    ``rejected``: truth groups by the coverage floor, property families by the study's rule."""
    margins = study.record.margins
    flips: list[str] = []
    families: set[str] = set()
    recomputed = None if study.committed is None else study.committed.copy()
    for key, (covered, rejected) in moved.items():
        group = groups[key]
        committed = group.rows["covered"].to_numpy(dtype=int)
        total = len(covered)
        before = interval_audit._exact_interval(
            int(committed.sum()), total, margins.confidence_level
        )
        after = interval_audit._exact_interval(int(covered.sum()), total, margins.confidence_level)
        if group.kind == "truth":
            floor = margins.coverage_floor
            if (before[0] >= floor) != (after[0] >= floor):
                flips.append(key)
            continue
        assert recomputed is not None
        recomputed.loc[group.index, "covered"] = covered
        changed = interval_audit._crosses(before, after, margins)
        if rejected is not None:
            old = group.rows["rejected"].to_numpy(dtype=float)
            if (old != rejected).any():
                recomputed.loc[group.index, "rejected"] = rejected
                changed = True
        if changed:
            families.add(key.split("/", 1)[0])
    if families:
        assert study.committed is not None and recomputed is not None
        flips.extend(
            interval_audit._moved_verdicts(
                study.record, study.committed, recomputed, sorted(families)
            )
        )
    return flips


@dataclass
class RefitReading:
    """What the committed refit records of one study say (:mod:`asymmetric_refit`).

    Parameters
    ----------
    scope : str
        ``""`` when the study needs no refit, ``"absent"`` with no scope records,
        ``"mismatch:<k>"`` when ``k`` replayed rows missed their committed row,
        ``"missing:<k>"`` when ``k`` groups the screen cannot settle have no usable record,
        ``"refits:<k>"`` when ``k`` remaining groups lack their R_a refits, and ``"ok"``.
    remaining : list of str
        The groups that take MOVER or the skew-widened t and that the screen does not
        recompute exactly.
    flips : list of str
        The verdicts that move at some end of the R_a bound, each ``<verdict>@<corner>``;
        a remaining group whose committed interval is not the normal one is ``<key>@unbounded``.
    shifts : int, default=0
        The mismatched records :func:`replay_shifts` accepted.
    settled : int, default=0
        The remaining groups judged on the full refit of every replicate (``settle.csv``)
        instead of on the R_a bound.
    """

    scope: str
    remaining: list[str]
    flips: list[str]
    shifts: int = 0
    settled: int = 0


def exact_groups(slug: str) -> set[str]:
    """The differences the screen recomputes exactly under MOVER: paired, with committed rows
    on the plain normal interval."""
    record = interval_audit.record_for(slug)
    study = _load(record)
    z = _z(record.margins.alpha)
    pools: dict[str, list[Group]] = {}
    for group in study.groups:
        pools.setdefault(group.pool, []).append(group)
    heads = interval_audit.bounded_heads()
    by_key = {group.key: group for group in study.groups}
    keys: set[str] = set()
    for pool in pools.values():
        keys.update(key for key in pair(pool, heads) if _identity_consistent(by_key[key], z))
    return keys


def side_bounds(records: pd.DataFrame) -> tuple[float, float, float, float] | None:
    """``(lower_low, lower_high, upper_low, upper_high)``: the range of each side's half-width,
    as a multiple of the normal half-width, that bounds a group's shipped interval.

    Each refit gives each side's ratio of the shipped to the normal half-width.  The bound on
    each end is the :data:`~asymmetric_refit.QUANTILE` quantile (or its complement) moved away
    from 1 by :data:`~asymmetric_refit.INFLATION`, and always contains 1, the committed
    interval.  ``None`` when fewer than :data:`~asymmetric_refit.REFIT_REPLICATES` refits
    carry a finite interval.
    """
    from tests.studies.evidence import asymmetric_refit as refit

    psi = records["estimate"].to_numpy(float)
    lower = (psi - records["shipped_lower"].to_numpy(float)) / (
        psi - records["normal_lower"].to_numpy(float)
    )
    upper = (records["shipped_upper"].to_numpy(float) - psi) / (
        records["normal_upper"].to_numpy(float) - psi
    )
    usable = np.isfinite(lower) & np.isfinite(upper)
    if int(usable.sum()) < refit.REFIT_REPLICATES:
        return None
    out = []
    for ratio in (lower[usable], upper[usable]):
        low = float(np.quantile(ratio, 1.0 - refit.QUANTILE))
        high = float(np.quantile(ratio, refit.QUANTILE))
        out.append(min(1.0, 1.0 - refit.INFLATION * (1.0 - low)))
        out.append(max(1.0, 1.0 + refit.INFLATION * (high - 1.0)))
    return out[0], out[1], out[2], out[3]


#: The ends of the R_a bound each verdict is judged at: (lower side, upper side), each the
#: narrowest (``lo``) or widest (``hi``) half-width of its range.
CORNERS = (("lo", "lo"), ("hi", "hi"), ("lo", "hi"), ("hi", "lo"))


def _moved(group: Group, covered: np.ndarray, rejected: np.ndarray | None) -> bool:
    return bool(
        (covered != group.rows["covered"].to_numpy(dtype=int)).any()
        or (rejected is not None and (rejected != group.rows["rejected"].to_numpy(float)).any())
    )


def bound_flips(
    study: _Study,
    groups: Mapping[str, Group],
    bounds: Mapping[str, tuple[float, float, float, float]],
    z: float,
    exact: Mapping[str, tuple[np.ndarray, np.ndarray | None]] | None = None,
) -> list[str]:
    """The verdicts that move at some corner of the bound, each group at its own range.

    ``exact`` holds the settled groups' ``covered`` and ``rejected`` under the refitted shipped
    intervals (:func:`settled_verdicts`).  A verdict that moves on those alone is listed
    ``<verdict>@settled``; the corners then judge the settled groups at their exact values and
    every other group at its bound, and list only verdicts not already settled.
    """
    flips: list[str] = []
    fixed: dict[str, tuple[np.ndarray, np.ndarray | None]] = {
        key: value for key, value in (exact or {}).items() if _moved(groups[key], *value)
    }
    settled = set(_judge(study, fixed, groups)) if fixed else set()
    flips.extend(f"{key}@settled" for key in settled)
    for corner in CORNERS if bounds else ():
        moved: dict[str, tuple[np.ndarray, np.ndarray | None]] = dict(fixed)
        for key, (lower_low, lower_high, upper_low, upper_high) in bounds.items():
            group = groups[key]
            down = lower_low if corner[0] == "lo" else lower_high
            up = upper_low if corner[1] == "lo" else upper_high
            estimate, se, truth = (_values(group, c) for c in ("estimate", "std_error", "truth"))
            low, high = estimate - down * z * se, estimate + up * z * se
            covered = ((low <= truth) & (truth <= high)).astype(int)
            rejected = None
            if group.kind == "property" and _null_zero_consistent(group, z):
                rejected = ((low > 0.0) | (high < 0.0)).astype(float)
            if rejected is not None and _null_coverage(group, z):
                covered = (1.0 - rejected).astype(int)  # a power cell's covered reads 0
            if _moved(group, covered, rejected):
                moved[key] = (covered, rejected)
        label = f"{corner[0]}-{corner[1]}"
        flips.extend(f"{key}@{label}" for key in _judge(study, moved, groups) if key not in settled)
    return sorted(set(flips))


def settled_verdicts(
    records: pd.DataFrame, group: Group, z: float
) -> tuple[np.ndarray, np.ndarray | None] | None:
    """A group's ``covered`` and ``rejected`` under the refitted shipped interval of every
    committed replicate, or ``None`` when the settle records cannot stand in for it.

    Each committed replicate needs one record.  A record that replays its committed row gives
    its shipped limits as fitted; an accepted mismatch (:func:`replay_shifts`, applied by the
    caller) has its limits moved to the committed estimate and scaled by the ratio of the
    committed to the refitted standard error.  A MOVER record is not trusted to transport: its
    per-side multiples depend on where its arms sit, which the refit does not share with the
    committed fit.  A mismatched MOVER record counts only when its verdict is the same under
    its limits as fitted and as transported, and every point the verdict reads (the truth, and
    0 where ``rejected`` is read) sits clear of all four limits by the shift: the change in the
    estimate plus the change in the standard error times the record's widest side multiple.
    Otherwise the group stays on its bound (``None``).  A replicate with two records whose limits differ is ``None`` too, never one of them
    silently.  A record whose scale is ``own``, or a committed
    row with no finite estimate, keeps its committed ``covered`` and ``rejected``.  ``None``
    when a replicate has no record or no finite shipped interval, or when the refit's normal
    interval, placed the same way, does not reproduce the committed ``covered`` (to round-off):
    the committed run then read another interval, and the shipped one does not replace it.
    ``rejected`` is recomputed against the null 0 where the committed ``rejected`` reads it.

    A property group whose committed ``covered`` is the coverage of the null 0, not of the
    truth (:func:`_null_coverage`: ``covered = 1 - rejected`` on every replicate, ``rejected``
    the normal test of 0, as a power cell records it), is settled the same way with 0 in place
    of the truth: the refit's normal interval must reproduce the committed ``rejected``, the
    settled ``rejected`` reads the shipped limits against 0, and the settled ``covered`` is
    ``1 - rejected``.

    Parameters
    ----------
    records : pandas.DataFrame
        The settle records of this group (:data:`~asymmetric_refit.RECORD_COLUMNS`).
    group : Group
        The committed group.
    z : float
        The normal quantile of the study's level.

    Returns
    -------
    tuple or None
        ``covered`` and ``rejected`` (``None`` where not recomputed), aligned with
        ``group.rows``.
    """
    limits = ["replicate", "scale", "shipped_lower", "shipped_upper", "normal_lower"]
    distinct = records.drop_duplicates(subset=[*limits, "normal_upper"])
    if distinct["replicate"].duplicated().any():
        return None
    by_replicate = distinct.set_index("replicate")
    replicates = group.rows.index
    if not replicates.isin(by_replicate.index).all():
        return None
    rows = by_replicate.loc[replicates]
    estimate, se, truth = (_values(group, c) for c in ("estimate", "std_error", "truth"))
    if _null_coverage(group, z):
        truth = np.zeros_like(estimate)  # the point ``covered`` reads is the null 0
    committed = group.rows["covered"].to_numpy(dtype=int)
    keep = (rows["scale"].astype(str) == "own").to_numpy() | ~np.isfinite(estimate)
    psi = rows["estimate"].to_numpy(float)
    refit_se = rows["std_error"].to_numpy(float)
    shifted = (rows["replay"].astype(str) == "mismatch").to_numpy()
    mover = np.array(["mover" in str(scale).split("+") for scale in rows["scale"]], dtype=bool)
    guarded = shifted & mover & ~keep
    with np.errstate(invalid="ignore", divide="ignore"):
        scale = np.where(shifted, se / refit_se, 1.0)
        centre = np.where(shifted, estimate, psi)

        def placed(lower: str, upper: str) -> tuple[np.ndarray, np.ndarray]:
            low = centre - (psi - rows[lower].to_numpy(float)) * scale
            high = centre + (rows[upper].to_numpy(float) - psi) * scale
            return low, high

        low, high = placed("shipped_lower", "shipped_upper")
        normal_low, normal_high = placed("normal_lower", "normal_upper")
        finite = (
            np.isfinite(low)
            & np.isfinite(high)
            & np.isfinite(normal_low)
            & np.isfinite(normal_high)
        )
        if not (finite | keep).all():
            return None
        width = np.maximum(np.abs(normal_high - normal_low), 1e-300)
        gap = np.minimum(np.abs(truth - normal_low), np.abs(truth - normal_high))
        clear = gap > 1e-9 * width
        normal = ((normal_low <= truth) & (truth <= normal_high)).astype(int)
        if not (normal == committed)[~keep & clear].all():
            return None
        covered = np.where(keep, committed, ((low <= truth) & (truth <= high)).astype(int))
        rejected = None
        reads_zero = group.kind == "property" and _null_zero_consistent(group, z)
        if reads_zero:
            old = group.rows["rejected"].to_numpy(dtype=float)
            rejected = np.where(keep, old, ((low > 0.0) | (high < 0.0)).astype(float))
        if guarded.any():
            fitted_low = rows["shipped_lower"].to_numpy(float)
            fitted_high = rows["shipped_upper"].to_numpy(float)
            multiple = np.maximum(psi - fitted_low, fitted_high - psi) / refit_se
            shift = np.abs(psi - estimate) + np.abs(refit_se - se) * multiple
            points = [truth, np.zeros_like(truth)] if reads_zero else [truth]
            for point in points:
                for limit in (low, high, fitted_low, fitted_high):
                    if not (np.abs(point - limit) > shift)[guarded].all():
                        return None
    return covered, rejected


def contrast_replicates(
    group: Group,
    moments: pd.DataFrame,
    *,
    alpha: float,
    gate: str,
) -> tuple[set[int], tuple[np.ndarray, np.ndarray | None] | None, str]:
    """Select actual replicate keys, never a prefix, before adding hidden variance.

    Missing moments require the full group. Containment alone preserves only a
    Wald coverage floor. A MOVER result has no such containment guarantee.
    """
    from cleverly.inference.influence import MOVER_MAX_CORRELATION

    rows = group.rows
    keys = set(map(int, rows.index))
    if not rows.index.is_unique or not moments.index.is_unique:
        raise ValueError("a contrast audit needs unique replicate keys")
    data = moments.reindex(rows.index)
    df = "curve_df" if "curve_df" in data else "effective_df"
    required = ["acceleration", df, "correlation", "shared_rows", "no_gap"]
    missing = [c for c in required if c not in data or data[c].isna().any()]
    if missing:
        return keys, None, "missing " + ", ".join(missing)
    estimate, se, truth = (_values(group, c) for c in ("estimate", "std_error", "truth"))
    skew = ~data.no_gap.to_numpy(bool) & (
        data.shared_rows.to_numpy(bool) | (data.correlation.to_numpy(float) > MOVER_MAX_CORRELATION)
    )
    z = _z(alpha)
    critical = stats.t.isf(alpha / 2, np.maximum(5, data[df].to_numpy(float)))
    shift = data.acceleration.to_numpy(float) * (2 * z**2 + 1)
    low = estimate - se * (critical + np.maximum(-shift, 0))
    high = estimate + se * (critical + np.maximum(shift, 0))
    if not skew.all():
        arms = ["minuend", "minuend_se", "subtrahend", "subtrahend_se"]
        if any(c not in data or data.loc[~skew, c].isna().any() for c in arms):
            return keys, None, "missing MOVER arms"
        lower, upper = mover_interval(estimate, *(data[c] for c in arms), se, alpha=alpha)
        low, high = np.where(skew, low, lower), np.where(skew, high, upper)
    if not np.isfinite([low, high]).all():
        return keys, None, "non-finite limits"
    covered = ((low <= truth) & (truth <= high)).astype(int)
    rejected = None
    if gate == "rejection":
        rejected = ((low > 0) | (high < 0)).astype(float)
        if _null_coverage(group, z):
            covered = 1 - rejected.astype(int)
        select = rejected == 1
    elif gate == "coverage":
        select = covered == 0
    elif gate in {"length", "se"}:
        select = np.ones(len(rows), dtype=bool)
    else:
        raise ValueError(f"unknown gate {gate!r}")
    return set(map(int, rows.index[select])), (covered, rejected), "recomputed"


def contrast_audit(
    record: StudyRecord, gates: Mapping[str, str], moments: pd.DataFrame
) -> tuple[dict[str, set[int]], dict[str, str], list[str]]:
    """Read only available study groups. Return refit keys, reasons and changed verdicts."""
    study = _load(record)
    groups = {g.key: g for g in study.groups}
    selected, reasons, moved = {}, {}, {}
    for key, gate in gates.items():
        if key not in groups:
            reasons[key] = "no committed rows"
            continue
        group = groups[key]
        data = moments.loc[moments["group"] == key].set_index("replicate")
        data = data.combine_first(group.rows)
        keys, reading, reason = contrast_replicates(
            group, data, alpha=record.margins.alpha, gate=gate
        )
        selected[key] = keys
        reasons[key] = reason
        if reading is not None:
            moved[key] = reading
    return selected, reasons, _judge(study, moved, groups)


def widened_verdicts(group: Group, z: float, factor: float) -> tuple[np.ndarray, np.ndarray | None]:
    """A group's ``covered`` and ``rejected`` under the symmetric interval of half-width
    ``z factor se``.

    ``rejected`` is recomputed against the null 0 where the committed ``rejected`` reads it.  A
    power cell (:func:`_null_coverage`) reads ``covered = 1 - rejected``, so it is screened on
    its rejections, which a widening can only lower.
    """
    estimate, se, truth = (_values(group, c) for c in ("estimate", "std_error", "truth"))
    covered = (np.abs(estimate - truth) <= z * factor * se).astype(int)
    rejected = None
    if group.kind == "property" and _null_zero_consistent(group, z):
        rejected = (np.abs(estimate) > z * factor * se).astype(float)
        if _null_coverage(group, z):
            covered = (1.0 - rejected).astype(int)
    return covered, rejected


def _null_coverage(group: Group, z: float) -> bool:
    """Whether a property group's committed ``covered`` reads the null 0 instead of the truth:
    not the identity interval's coverage of the truth, ``rejected`` the normal test of 0, and
    ``covered = 1 - rejected`` on every replicate."""
    if group.kind != "property" or _identity_consistent(group, z):
        return False
    if not _null_zero_consistent(group, z):
        return False
    covered = group.rows["covered"].to_numpy(dtype=float)
    rejected = group.rows["rejected"].to_numpy(dtype=float)
    return bool(np.array_equal(covered, 1.0 - rejected))


def replay_shifts(records: pd.DataFrame, groups: Mapping[str, Group]) -> tuple[int, list[str]]:
    """``(accepted, unresolved)``: the refit records whose replay missed, judged.

    A mismatched record is accepted when its scale is ``own`` (no package interval reaches
    its verdict), when the screen judges no group of its name, or when its estimate and its
    standard error each sit within :data:`SHIFT_LIMIT` sampling standard deviations of the
    committed row, the deviations read over the committed group's replicates.  Every other
    mismatched record is unresolved, named ``<group>@r<replicate>``.

    Parameters
    ----------
    records : pandas.DataFrame
        Scope or refit records (:data:`~asymmetric_refit.RECORD_COLUMNS`).
    groups : Mapping
        The screen's groups by key.

    Returns
    -------
    tuple
        The count of accepted records and the names of the unresolved ones.
    """
    accepted = 0
    unresolved: list[str] = []
    missed = records.loc[records["replay"] == "mismatch"]
    for row in missed.itertuples(index=False):
        key = str(row.group)
        if str(row.scale) == "own" or key not in groups:
            accepted += 1
            continue
        rows = groups[key].rows
        estimates = rows["estimate"].to_numpy(dtype=float)
        errors = rows["std_error"].to_numpy(dtype=float)
        spread = (
            np.std(estimates[np.isfinite(estimates)], ddof=1),
            np.std(errors[np.isfinite(errors)], ddof=1),
        )
        shifts = (
            abs(float(row.estimate) - float(row.committed_estimate)),
            abs(float(row.std_error) - float(row.committed_std_error)),
        )
        if all(
            np.isfinite(shift) and np.isfinite(sd) and shift <= SHIFT_LIMIT * sd
            for shift, sd in zip(shifts, spread, strict=True)
        ):
            accepted += 1
        else:
            unresolved.append(f"{key}@r{int(row.replicate)}")
    return accepted, unresolved


def _refit_reading(
    study: _Study, groups: Mapping[str, Group], z: float, *, needed: list[str], exact: set[str]
) -> RefitReading:
    """Read the study's committed refit records against the groups the screen cannot settle."""
    from tests.studies.evidence import asymmetric_refit as refit

    slug = study.record.slug
    scope = refit.read_records(slug, refit.SCOPE_FILE)
    if scope is None:
        return RefitReading("absent", [], [])
    if slug in BOUND_END_STUDIES:
        stale = refit.stale_stages(slug, refit.BOUND_RECORDER)
        if stale:  # a recorder that could not see bound_limits wrote these records
            return RefitReading(f"recorder:{'+'.join(stale)}", [], [])
    shifted, unresolved = replay_shifts(scope, groups)
    if unresolved:
        return RefitReading(f"mismatch:{len(unresolved)}", [], [], shifted)
    usable = scope.loc[~scope["scale"].isin(["failed"])]
    missing = [key for key in needed if key not in set(usable["group"])]
    if missing:
        return RefitReading(f"missing:{len(missing)}", [], [], shifted)
    remaining = sorted(
        str(group)
        for group, scale in zip(usable["group"], usable["scale"], strict=True)
        if set(str(scale).split("+")) & refit.NEW_SCALES
        and str(group) in groups
        and str(group) not in exact
    )
    remaining = sorted(set(remaining))
    if not remaining:
        return RefitReading("ok", [], [], shifted)
    # A refit stage fits whole keys; a group outside ``remaining`` is not read here, so its
    # mismatches are accepted and counted (``replay_shifts`` accepts a group it is not given).
    judged = {key: groups[key] for key in remaining}
    records = refit.read_records(slug, refit.REFITS_FILE)
    if records is not None:
        more, unresolved = replay_shifts(records, judged)
        shifted += more
        if unresolved:
            return RefitReading(f"mismatch:{len(unresolved)}", remaining, [], shifted)
        records = records.loc[records["group"].isin(remaining)]
    full: dict[str, tuple[np.ndarray, np.ndarray | None]] = {}
    settle = refit.read_records(slug, refit.SETTLE_FILE)
    if settle is not None:
        more, unresolved = replay_shifts(settle, judged)
        shifted += more
        if unresolved:
            return RefitReading(f"mismatch:{len(unresolved)}", remaining, [], shifted)
        for key in remaining:
            phase = "primary" if groups[key].kind == "truth" else "property"
            rows = settle.loc[(settle["group"] == key) & (settle["phase"] == phase)]
            verdicts = None if rows.empty else settled_verdicts(rows, groups[key], z)
            if verdicts is not None:
                full[key] = verdicts
    bounds: dict[str, tuple[float, float, float, float]] = {}
    lacking = 0
    unbounded = []
    for key in remaining:
        if key in full:
            continue
        if not (_identity_consistent(groups[key], z) or _null_coverage(groups[key], z)):
            unbounded.append(f"{key}@unbounded")
            continue
        rows = None if records is None else records.loc[records["group"] == key]
        bound = None if rows is None else side_bounds(rows)
        if bound is None:
            lacking += 1
        else:
            bounds[key] = bound
    if lacking:
        return RefitReading(f"refits:{lacking}", remaining, [], shifted, len(full))
    flips = unbounded + bound_flips(study, groups, bounds, z, full)
    return RefitReading("ok", remaining, flips, shifted, len(full))


def _disposition(
    slug: str, mover_flipped: bool, needs_refit: bool, refit: RefitReading
) -> tuple[str, str]:
    """A study's disposition and reason.

    ``moved`` or ``declared`` when an exact MOVER recomputation flips a verdict; otherwise, for
    a study the screen cannot settle (a widening flip or an unpaired difference), ``refits``
    until its refit records settle it, then ``neutral`` or ``moved`` by the R_a bound.  A study
    with an unpaired difference is never ``neutral`` on the screen alone (MOVER can narrow).
    """
    if mover_flipped:
        if slug in SCREEN_REASONS:
            return "declared", SCREEN_REASONS[slug]
        return "moved", "an exact MOVER recomputation flips a verdict; rerun"
    if not needs_refit:
        return "neutral", ""
    if refit.scope != "ok":
        return "refits", f"refit records: {refit.scope}"
    plural = "" if refit.settled == 1 else "s"
    settled = f"settled by full refit of {refit.settled} group{plural}"
    if any(flip.endswith("@settled") for flip in refit.flips):
        disposition, reason = (
            "moved",
            f"{settled}: a verdict moves under the refitted shipped intervals; regenerate",
        )
    elif refit.flips:
        disposition, reason = (
            "moved",
            "a verdict moves inside the R_a bound; listed for a targeted rerun",
        )
        if refit.settled:
            reason += f" ({settled}, which move none on their own)"
    elif refit.settled:
        rest = " or at the R_a bound of the rest" if refit.settled < len(refit.remaining) else ""
        disposition, reason = (
            "neutral",
            f"{settled}: no verdict moves under the refitted shipped intervals{rest}",
        )
    elif not refit.remaining:
        disposition, reason = (
            "neutral",
            "scope refit: no unsettled group takes MOVER or the skew-widened t",
        )
    else:
        disposition, reason = "neutral", "R_a bound: no verdict moves at either end of either side"
    if refit.shifts:
        cause = REPLAY_CAUSES.get(slug, "cause not diagnosed")
        reason += (
            f"; {refit.shifts} refit records missed their committed row and the replay rule "
            f"accepted them ({cause})"
        )
    return disposition, reason


def screen_row(record: StudyRecord) -> dict[str, Any]:
    """One study's screen row, recomputed from its committed rows."""
    slug = record.slug
    if slug in CURRENT:
        return {
            **dict.fromkeys(SCREEN_COLUMNS, 0),
            "study": slug,
            "disposition": "current",
            "max_coverage_change": 0.0,
            "mover_flips": "",
            "unpaired": "",
            "widening_flips": "",
            "scope": "",
            "bound_flips": "",
            "reason": CURRENT[slug],
        }
    study = _load(record)
    alpha = record.margins.alpha
    z = _z(alpha)
    by_key = {group.key: group for group in study.groups}
    pools: dict[str, list[Group]] = {}
    for group in study.groups:
        pools.setdefault(group.pool, []).append(group)
    heads = interval_audit.bounded_heads()
    pairs: dict[str, tuple[str, str]] = {}
    for pool in pools.values():
        pairs.update(pair(pool, heads))

    # Differences: MOVER, exactly.
    out_of_scope = 0
    largest = 0.0
    mover: dict[str, tuple[np.ndarray, np.ndarray | None]] = {}
    out_of_scope_keys: set[str] = set()
    for key, (first, second) in pairs.items():
        group = by_key[key]
        if not _identity_consistent(group, z):
            out_of_scope += 1
            out_of_scope_keys.add(key)
            continue
        replicates = group.rows.index
        a, b = by_key[first].rows.loc[replicates], by_key[second].rows.loc[replicates]
        low, high = mover_interval(
            _values(group, "estimate"),
            a["estimate"],
            a["std_error"],
            b["estimate"],
            b["std_error"],
            _values(group, "std_error"),
            alpha=alpha,
        )
        truth = _values(group, "truth")
        covered = ((low <= truth) & (truth <= high)).astype(int)
        rejected = None
        if group.kind == "property" and _null_zero_consistent(group, z):
            rejected = ((low > 0.0) | (high < 0.0)).astype(float)
        committed = group.rows["covered"].to_numpy(dtype=int)
        if (covered != committed).any() or (
            rejected is not None and (rejected != group.rows["rejected"].to_numpy(float)).any()
        ):
            mover[key] = (covered, rejected)
            largest = max(largest, abs(float(covered.mean()) - float(committed.mean())))
    mover_flips = _judge(study, mover, by_key)

    unpaired = sorted(
        group.key
        for group in study.groups
        if group.key not in pairs
        and (
            (
                group.kind == "truth"
                and group.key.split("/", 1)[1].split("[", 1)[0] in DIFFERENCE_HEADS
            )
            or (group.kind == "property" and _DIFFERENCE_CELL.search(group.key.split("/", 1)[1]))
        )
    )

    # Continuous estimates: the symmetric widening that contains the skew-widened interval.
    # An unpaired difference is left out: MOVER narrows a side, so no widening bounds it.
    widened = [
        group
        for group in study.groups
        if group.key not in pairs
        and group.key not in unpaired
        and np.isfinite(_values(group, "estimate")).all()
        and (np.isfinite(_values(group, "std_error")) & (_values(group, "std_error") > 0)).all()
        and (
            (np.isfinite(_values(group, "truth")).all() and _identity_consistent(group, z))
            or _null_coverage(group, z)
        )
    ]
    smallest: dict[str, float] = {}
    for factor in FACTORS:
        moved: dict[str, tuple[np.ndarray, np.ndarray | None]] = {}
        for group in widened:
            covered, rejected = widened_verdicts(group, z, factor)
            if _moved(group, covered, rejected):
                moved[group.key] = (covered, rejected)
        for key in _judge(study, moved, by_key):
            smallest.setdefault(key, factor)

    needs_refit = bool(smallest) or bool(unpaired)
    refit = (
        _refit_reading(
            study,
            by_key,
            z,
            needed=sorted({group.key for group in widened} | set(unpaired)),
            exact={key for key in pairs if key not in out_of_scope_keys},
        )
        if needs_refit
        else RefitReading("", [], [])
    )
    disposition, reason = _disposition(slug, bool(mover_flips), needs_refit, refit)
    return {
        "study": slug,
        "disposition": disposition,
        "paired_groups": len(pairs),
        "out_of_scope": out_of_scope,
        "moved_groups": len(mover),
        "max_coverage_change": round(largest, 6),
        "mover_flips": ";".join(mover_flips),
        "unpaired": ";".join(unpaired),
        "widening_groups": len(widened),
        "widening_flips": ";".join(f"{key}@{factor:g}" for key, factor in sorted(smallest.items())),
        "scope": refit.scope,
        "remaining_groups": len(refit.remaining),
        "bound_flips": ";".join(refit.flips),
        "replay_shifts": refit.shifts,
        "reason": reason,
    }


def _row(slug: str) -> dict[str, Any]:
    import warnings

    warnings.simplefilter("ignore")
    return screen_row(interval_audit.record_for(slug))


def write_screen(slugs: Iterable[str] | None = None, *, jobs: int = 1) -> Path:
    """Recompute the screen rows of ``slugs`` (every registered study by default) and write
    the screen, keeping the committed rows of studies not recomputed; its path."""
    every = sorted(record.slug for record in registered())
    chosen = every if slugs is None else sorted(slugs)
    if jobs > 1:
        from multiprocessing import Pool

        with Pool(jobs) as pool:
            rows = dict(zip(chosen, pool.map(_row, chosen, chunksize=1), strict=True))
    else:
        rows = {slug: _row(slug) for slug in chosen}
    if slugs is not None and SCREEN_FILE.exists():
        kept = read_screen().set_index("study", drop=False)
        for slug in every:
            if slug not in rows and slug in kept.index:
                rows[slug] = kept.loc[slug].to_dict()
    frame = pd.DataFrame(
        [rows[slug] for slug in every if slug in rows], columns=list(SCREEN_COLUMNS)
    )
    frame.to_csv(SCREEN_FILE, index=False, lineterminator="\n")
    return SCREEN_FILE


def read_screen() -> pd.DataFrame:
    """The committed screen, with empty text cells as ``""``."""
    return pd.read_csv(SCREEN_FILE, keep_default_na=False)


def main(argv: list[str] | None = None) -> None:
    """Rewrite the screen."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("studies", nargs="*", help="recompute only these studies' rows")
    parser.add_argument("--jobs", type=int, default=1)
    arguments = parser.parse_args(argv)
    print(write_screen(arguments.studies or None, jobs=arguments.jobs))


if __name__ == "__main__":
    main()
