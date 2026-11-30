"""Regenerate ``riesz-weak-overlap`` (R1 plan 5.5) under the declared run form.

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs`` and ``--fresh``, and nothing else.  :mod:`tests.canonical.declared_run`
describes the guard (a clean tree, ``HEAD`` equal to its upstream, every thread variable 1), the
run log and the copy into this directory.  A smoke passes ``--replicates`` other than the
declared 1,200 and a scratch ``--output``; it skips the property phase.

The primary phase fits the analytic arm on 1,200 draws at moderate overlap (n = 2,000).  The
property phase fits both arms on 3,200 draws at each of the three rungs, about 6.9 CPU-seconds
per replicate, so about 6.1 CPU-hours; the declared budget is 8 CPU-hours.  The study has no
comparator, so no reference process runs.

**Red-row reading** (declared before any run): the guide's "Red cells" text, quoted verbatim in
:mod:`tests.studies.riesz_weak_overlap`.  The study gates no calibration row, so every red row (a
coverage floor, a diagnostic-response gate or the oracle condition) is a defect suspect, and no
conservative reading is declared.  No margin, sample size, replicate count, law, learner,
threshold or seed moves after a verdict is seen.
"""

from pathlib import Path

from tests.canonical.declared_run import run
from tests.studies import riesz_weak_overlap, riesz_weak_overlap_properties

if __name__ == "__main__":
    run(
        riesz_weak_overlap,
        riesz_weak_overlap_properties,
        here=Path(__file__).resolve().parent,
    )
