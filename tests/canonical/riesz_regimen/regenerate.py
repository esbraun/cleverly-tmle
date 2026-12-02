"""Regenerate ``riesz-regimen`` (R1 plan 5.4) under the declared run form.

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs`` and ``--fresh``, and nothing else.  :mod:`tests.canonical.declared_run`
describes the guard (a clean tree, ``HEAD`` equal to its upstream, every thread variable 1), the
run log and the copy into this directory.  A smoke passes ``--replicates`` other than the
declared 1,200 and a scratch ``--output``; it skips the property phase.

The primary phase fits A-both on 1,200 law-RL draws at n = 2,000.  The property phase fits the
ladder arms (A-both, D-both, A-Qwrong, D-Qwrong) at n = 1,000, 2,000 and 4,000, C-bothwrong at
n = 4,000 and C-invalid on 3,200 draws per group, about 8.7 CPU-seconds per replicate, so about
7.7 CPU-hours; the declared budget is 12 CPU-hours.  The record has no comparator, so no
reference process runs.  RieszCML joins in its own later change, which regenerates the study
(:mod:`tests.studies.riesz_regimen`, "Comparator").

**Red-row reading** (declared before any run): the guide's "Red cells" text, quoted verbatim in
:mod:`tests.studies.riesz_regimen`, on the control-variate SE ratio the calibration verdict
reads.  No D-both calibration interval can contain 1 at R = 3,200, so a red D-both calibration
row is a defect suspect, closed only by the diagnosis the module names (the paired A-both twin
and the shrinkage reading of the node representers); D-both on ``d`` is the most likely single
red.  Every other red row is a defect suspect, and no conservative reading is declared.  A
control that passes is a defect in the study.  D-Qwrong's rows are reported with no verdict.  No
margin, sample size, replicate count, law, learner, dictionary or seed moves after a verdict is
seen.
"""

from pathlib import Path

from tests.canonical.declared_run import run
from tests.studies import riesz_regimen, riesz_regimen_properties

if __name__ == "__main__":
    run(
        riesz_regimen,
        riesz_regimen_properties,
        here=Path(__file__).resolve().parent,
    )
