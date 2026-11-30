"""Regenerate ``riesz-point`` (R1 plan 5.2) under the declared run form.

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs`` and ``--fresh``, and nothing else.  :mod:`tests.canonical.declared_run`
describes the guard (a clean tree, ``HEAD`` equal to its upstream, every thread variable 1), the
run log and the copy into this directory.  A smoke passes ``--replicates`` other than the
declared 1,200 and a scratch ``--output``; it skips the property phase.

The primary phase fits A-both on 1,200 law-NA draws at n = 2,000.  The property phase fits
every arm of the ladder, the both-wrong controls and C-invalid on 3,200 draws per group, about
12.7 CPU-seconds per replicate, so about 11.3 CPU-hours; the declared budget is 21 CPU-hours.
The record has no comparator, so no reference process runs.  RieszCML joins in its own later
change, which regenerates the study (:mod:`tests.studies.riesz_point`, "Comparator").

**Red-row reading** (declared before any run): the guide's "Red cells" text, quoted verbatim in
:mod:`tests.studies.riesz_point`, on the control-variate SE ratio the calibration verdict reads.
A red calibration row is a finite-sample red only under that text's conditions; every other red
row is a defect suspect, and no conservative reading is declared.  A control that passes is a
defect in the study.  No margin, sample size, replicate count, law, learner, dictionary or seed
moves after a verdict is seen.
"""

from pathlib import Path

from tests.canonical.declared_run import run
from tests.studies import riesz_point, riesz_point_properties

if __name__ == "__main__":
    run(
        riesz_point,
        riesz_point_properties,
        here=Path(__file__).resolve().parent,
    )
