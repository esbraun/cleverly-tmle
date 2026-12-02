"""Regenerate ``riesz-direct`` (R1 plan 5.3) under the declared run form.

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs`` and ``--fresh``, and nothing else.  :mod:`tests.canonical.declared_run`
describes the guard (a clean tree, ``HEAD`` equal to its upstream, every thread variable 1), the
run log and the copy into this directory.  A smoke passes ``--replicates`` other than the
declared 1,200 and a scratch ``--output``; it skips the property phase.

The primary phase fits D-sieve on 1,200 DL-point draws at n = 4,000.  The property phase fits
every cell of the four laws over the ladder and C-invalid on 4,800 draws per group, about 34.5
CPU-seconds per replicate, so about 46 CPU-hours; the declared budget is 69 CPU-hours.  No
comparator exists for a direct minimum-distance representer, so no reference process runs.

**Red-row reading** (declared before any run): the guide's "Red cells" text, quoted verbatim in
:mod:`tests.studies.riesz_direct`, on the control-variate SE ratio the calibration verdict reads.
D-sieve's ratio sits near 0.97, so a red direct calibration row is a defect suspect by that
text, closed only by the diagnosis the module names (the paired analytic twin and the shrinkage
probe).  Every other red row is a defect suspect, and no conservative reading is declared.  A
control that passes is a defect in the study.  No margin, sample size, replicate count, law,
learner, dictionary or seed moves after a verdict is seen.
"""

from pathlib import Path

from tests.canonical.declared_run import run
from tests.studies import riesz_direct, riesz_direct_properties

if __name__ == "__main__":
    run(
        riesz_direct,
        riesz_direct_properties,
        here=Path(__file__).resolve().parent,
    )
