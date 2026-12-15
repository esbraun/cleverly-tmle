"""Regenerate ``survival-calibration-continuous`` (X131 plan rev 7, section 5) under the declared run form.

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs``, ``--fresh``, ``--shard i/k`` and ``--merge D1 ... Dk``, and nothing else
(:mod:`tests.canonical.sharded_run`, :mod:`tests.canonical.declared_run`). A shard holds the
``i``-th contiguous replicate block of every cell, so each carries its share of every law's
cost; the last shard also fits the primary phase. The design is that of
:mod:`tests.studies.survival_calibration_continuous` and its properties module, checked by
``tests/unit/test_survival_calibration_continuous_design.py``. The study has no comparator, so no
container starts.

Pending. While ``DECLARATION_PENDING`` is set the declared run is refused (a smoke run, which
passes ``--replicates``, is not). It is empty: P0 (``tests/studies/survival_calibration_continuous_p0.json``)
fixed ``m = 10`` and gated F3 and O3, and its stop rule, which fired on law ``C``, is overridden
on the pooled oracle evidence (plan Q6, Eric's choice of 2026-12-02).

Scope. The censored PIT of :func:`cleverly.survival.censored_pit` (10 bins, merged from the
lowest bin to 10 occurrences, the null-centred Wald on the chi-square reference) on both curves
of a cross-fitted ``ContinuousSurvivalTMLE`` (10 folds, ``CoxHazard("main")`` for the hazards
and the censoring, a main-terms logistic treatment model) at ``n = 2000``, at each law's
``t80``. Size cells F1 to F3 (laws ``C``, ``Cc``, ``Ch``) and the oracle cells O1 to O3 on the
true curves, 3,000 draws each, pass at a 95% Wilson upper limit of at most 0.075 on each run.
Power cells D1, D3, D4 and D6 (``NPH``, ``CW``, ``NPHc``, ``CWc``), 1,000 fits each, pass at a
Wilson lower limit of at least 0.75 on the broken run; D2 and D5 (the omitted interaction) are
readings, and so are the D cells' size readings, where a Wilson lower limit above 0.075 is a
defect suspect. The mutation control M1 (the censored spreading dropped), 500 fits, passes at a
Wilson lower limit of at least 0.90 on each run. A withheld test counts as a rejection in a
size reading and as none elsewhere. The primary phase is a sanity row: 1,000 fits of law ``C``
reporting the risk difference at ``t80`` against its exact value.

Budget. P0 measured 2.6, 4.4, 1.9, 3.4 and 2.4 s per fit (each of 4 workers on a 4-vCPU cloud machine) for ``C``, ``Cc``, ``Ch``,
``NPH`` and ``CW``: 15,500 property fits and 1,000 primary fits, about 15 CPU-hours; the 9,000
oracle draws cost minutes. Cloud.

Red-cell readings (declared before any run, plan rev 7, section 5).

* A size row above its gate: the test is mis-sized on that law; the rule stays descriptive for
  that configuration, the docs print the measured rate, and the thread diagnoses the merge rule
  and the covariance before any rerun, under a new declaration.
* A power row below its gate narrows the rule's scope: a red D4 (or D6) to single-cause data, a
  red D1 (or D3) to competing risks; both red power cells of a rule leave it descriptive.
* M1 below its gate is a blocker: the control cannot see the failure it targets.
* A red primary is a fit defect suspect: the censored PIT gates are still read, but nothing is
  registered until the thread diagnoses the fit.
* No threshold, count, law, switch size, learner, fold count or seed moves after a verdict is
  seen. No rerun buys a pass. A fit that raises is never redrawn; a recordable fit failure
  counts against the failure bound of 0.01.

Rerun (declared 2026-12-03). The first declared run, at ``703e410d``, lost 36 of D4's fits to the
engine's survival-underflow refusal, a library defect fixed in esbraun/cleverly-tmle#986. The run
reruns in full at the fixed commit with the design unchanged; it refits the same draws, and it
is the only rerun, so what D4 reads here stands. Every key but D4's 36 lost fits must reproduce
the void run's per-fit record (recorded at ``412be1d2d``; the comparison the driver's docstring
names), and every gate row but D4's must equal the void run's; a difference is a defect suspect
in the fix and blocks registration until diagnosed. Every shard runs under the same library
versions, which the merge checks.

Second rerun (declared 2026-12-07). Fix-21 fits the engine's nuisance hazards on the window up to
the last target time (the censoring fit strictly short of it), a library defect fix that every
registered verdict predates. The old switch knots lay at or past the switch laws' target times,
outside that window, so the design moves once, before any run at the fixed commit, as the
driver's docstring declares: knots that halve the base law's occurrences before ``t80``, switch
sizes from a noncentrality search on windowed limit fits (NPH 0.7, NPHc 1.1, CW 1.1, CWc 1.2),
confirmed on 400 windowed fits each by P0's ``switch`` part, where NPH and NPHc stepped to 0.8
and 1.2 under its rule. O1 to O3 must reproduce the
registered run's per-key records; the fitted cells and the primary are expected to move. The run
is declared in full and what it reads stands.
"""

import sys
from pathlib import Path

from tests.canonical.sharded_run import ShardedRun
from tests.studies import (
    survival_calibration_continuous,
    survival_calibration_continuous_properties,
)

RUN = ShardedRun(
    survival_calibration_continuous,
    survival_calibration_continuous_properties,
    Path(__file__).resolve().parent,
)

if __name__ == "__main__":
    smoke = any(argument.startswith("--replicates") for argument in sys.argv[1:])
    if survival_calibration_continuous.DECLARATION_PENDING and not smoke:
        raise SystemExit(
            "refused: the declaration is pending: "
            f"{survival_calibration_continuous.DECLARATION_PENDING}"
        )
    RUN.main(sys.argv[1:])
