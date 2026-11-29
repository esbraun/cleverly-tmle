"""Regenerate ``adaptive-iptw-regime-missing-crossfit`` (X81 (b)) under the declared run form.

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs`` and ``--fresh``, and nothing else.  :mod:`tests.canonical.declared_run`
describes the guard (a clean tree, ``HEAD`` equal to its upstream, every thread variable 1), the
run log and the copy into this directory.  A smoke passes ``--replicates`` other than the
declared 1,000 and a scratch ``--output``; it skips the property phase.

The study has no comparator, so no reference process runs.  The run is about 0.5 CPU-hours of
work with one thread; the declared budget is 0.8 CPU-hours.

**Red-row reading** (declared before any run):
:data:`tests.studies.adaptive_iptw_regime_missing_crossfit.RED_READING`.

* A red primary row blocks the merge and gets a diagnosis.
* A red positive bias row, or the targeted necessity row, is a finite-sample red only when the
  99% interval of its standardized bias contains the design-predicted ``b`` (0 for the
  saturated factor learners), the other rows of its scene agree with their own ``b``, and the
  diagnosis finds no defect.
* A red displacement row, or an untargeted control that does not fail, is a defect suspect and
  never a finite-sample red.
* No margin, sample size, replicate count, law, learner, fold count or seed moves after a verdict
  is seen.
"""

from pathlib import Path

from tests.canonical.declared_run import run
from tests.studies import (
    adaptive_iptw_regime_missing_crossfit,
    adaptive_iptw_regime_missing_crossfit_properties,
)

if __name__ == "__main__":
    run(
        adaptive_iptw_regime_missing_crossfit,
        adaptive_iptw_regime_missing_crossfit_properties,
        here=Path(__file__).resolve().parent,
    )
