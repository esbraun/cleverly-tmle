"""Regenerate ``survival-calibration-local`` (X131 plan-B rev 4, section 5) under the declared run form.

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs``, ``--fresh``, ``--shard i/k`` and ``--merge D1 ... Dk``, and nothing else
(:mod:`tests.canonical.sharded_run`, :mod:`tests.canonical.declared_run`). A shard holds the
``i``-th contiguous replicate block of every cell, so each carries its share of every law's
cost; the last shard also fits the primary phase. The design is that of
:mod:`tests.studies.survival_calibration_local` and its properties module, checked by
``tests/unit/test_survival_calibration_local_design.py``. The study has no comparator, so no
container starts.

Pending. While ``DECLARATION_PENDING`` is set the declared run is refused (a smoke run, which
passes ``--replicates``, is not). It is empty: pilot P0
(``tests/studies/survival_calibration_local_p0.json``) fixed the interaction sizes (``INT55c`` at
0.7, the others at 0.55), and the study design review passed with its amendments adopted.

Scope. The local calibration test of :func:`cleverly.survival.diagnostics.local_calibration`
(ten bins of the censored PIT, regressed per bin on the received arm and the baseline covariates
on half the rows with the default regressor, the studentized held-out mean read one-sided on the
normal) on both curves of a cross-fitted ``ContinuousSurvivalTMLE`` (10 folds,
``CoxHazard("main")`` for the hazards and the censoring, a main-terms logistic treatment model)
at ``n = 2000``, at each law's ``t80``. Size cells F1 to F3 (laws ``C``, ``Cc``, ``Ch``) and the
oracle cells O1 to O3, 3,000 draws each, pass at a 95% Wilson upper limit of at most 0.075 on
each run. Power cells D1 and D2 (``INT55`` at 0.55, ``INT55c`` at 0.7, the event's omitted interaction) and D3
and D4 (``CINT``, ``CINTc``, the censoring's), 1,000 fits each, pass at a Wilson lower limit of
at least 0.75 on the broken run; D5, D5c, D6 and D7 are readings, and so are the D cells' size
readings, where a Wilson lower limit above 0.075 on a correct run is a defect suspect. M1 (the
regression fitted on the rows it tests, true curves of ``C``), 500 draws, passes at a Wilson
lower limit of at least 0.90 on each run; M2 (D1's fits with the rows of ``X`` permuted) passes
at a Wilson upper limit of at most 0.20. A withheld test counts as a rejection in a size or
control reading and as none elsewhere. The primary phase is a sanity row: 1,000 fits of law
``C`` reporting the risk difference at ``t80`` against its exact value.

L1 (law ``C`` at ``n = 8000``), 500 fits, reads both runs' size at the larger ``n``.

Budget. About 39 CPU-hours: 16,000 property fits at about 6 s each with both readings (the
declaration smoke), 9,500 oracle draws at about 1.3 s, 500 L1 fits at about 57 s, and 1,000
primary fits at about 3 s. Cloud, two shards of 4 cores: about 5 hours each.

Red-cell readings (declared before any run, plan-B section 5).

* An O cell above its gate: the statistic itself is mis-sized; a blocker for both rules.
* An F cell above its gate with its O cell green: F2 red narrows that run's rule to single-cause
  data and recomputes the observed-share range from F1 and F3; F3 red recomputes it from F1 and
  F2; F1 red leaves that run's rule descriptive.
* A power row below its gate: a red D1 (or D3) narrows its rule to competing risks, a red D2 (or
  D4) to single-cause data; both red leave the rule descriptive. Narrowings intersect.
* A D or L cell's size reading on a correctly specified run with a Wilson lower limit above
  0.075 is a defect suspect: a blocker for that run's rule until diagnosed.
* M1 below its gate is a blocker. M2 above its gate: D1's detection is not shown to be
  covariate-borne, a blocker until diagnosed.
* A red primary is a fit defect suspect: nothing registers until the thread diagnoses the fit.
* No threshold, count, law, interaction size, learner, fold count or seed moves after a verdict
  is seen. No rerun buys a pass. A fit that raises is never redrawn; a recordable fit failure
  counts against the failure bound of 0.01.

Rerun (declared 2026-12-07). The declared run at ``4e179ed7`` (recorded at ``5ecd9043`` on
``claude/x131b-declared``) fitted every nuisance hazard on all follow-up, past the last target
time. Fix-21 fits them on the window up to it, a library defect fix, so that run reads fits the
library no longer makes and stands as a pilot only, not because of any verdict (every gate there
passed). This run is declared in full on the windowed fits, with the local test reading the
censoring run up to the last time (``last``) as the global test does. P0 reran on the windowed
fits under the same rule and seeds and selected the same interaction sizes. The cells, counts,
gates, seeds and streams do not move. The switch laws NPH and CW (D6 and D7, readings) are Part
A's laws, whose knots moved inside the window in Part A's second rerun, so the old D6 and D7 read
other laws and are no baseline. The oracle cells O1 to O3 and the mutation control M1 read no fit,
so their per-key records must reproduce the recorded run's exactly (16 keys checked before the
declaration); a difference is a defect suspect that blocks registration until diagnosed. The fit
cells, M2, the L1 cells and the primary are expected to move. This is the only rerun: what it
reads stands.
"""

import sys
from pathlib import Path

from tests.canonical.sharded_run import ShardedRun
from tests.studies import survival_calibration_local, survival_calibration_local_properties

RUN = ShardedRun(
    survival_calibration_local,
    survival_calibration_local_properties,
    Path(__file__).resolve().parent,
)

if __name__ == "__main__":
    smoke = any(argument.startswith("--replicates") for argument in sys.argv[1:])
    if survival_calibration_local.DECLARATION_PENDING and not smoke:
        raise SystemExit(
            f"refused: the declaration is pending: {survival_calibration_local.DECLARATION_PENDING}"
        )
    RUN.main(sys.argv[1:])
