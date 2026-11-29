"""Regenerate ``adaptive-iptw-repeats`` (X81 (a)) under the declared run form.

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs`` and ``--fresh``, and nothing else.  :mod:`tests.canonical.declared_run`
describes the guard (a clean tree, ``HEAD`` equal to its upstream, every thread variable 1), the
run log and the copy into this directory.  A smoke passes ``--replicates`` other than the
declared 1,000 and a scratch ``--output``; it skips the property phase.

The sizing stage runs first, on its own, because it sets the calibration family's count
(:mod:`tests.studies.adaptive_iptw_repeats_sizing`).  The property phase refuses to run at the
declared size until the declaration commit records that count.

The study has no comparator, so no reference process runs.  The design test holds the budget.

**Red-row reading** (declared before any run):
:data:`tests.studies.adaptive_iptw_repeats.RED_READING`.

* A red primary row blocks the merge and gets a diagnosis.
* Every red calibration row is a defect suspect: at the ``R`` the sizing rule returns, a red
  row's 99% SE-ratio interval cannot contain 1.
* A red positive bias row is a finite-sample red only when the 99% interval of its standardized
  bias contains the design-predicted ``b`` (about 0), the other rows of its scene agree with
  their own ``b``, and the diagnosis finds no defect.
* A level-set-breaking control that does not fail is a defect suspect in the instrument.
* No margin, sample size, replicate count, law, learner, fold count or seed moves after a verdict
  is seen.
"""

from pathlib import Path

from tests.canonical.declared_run import run
from tests.studies import adaptive_iptw_repeats, adaptive_iptw_repeats_properties

if __name__ == "__main__":
    run(
        adaptive_iptw_repeats,
        adaptive_iptw_repeats_properties,
        here=Path(__file__).resolve().parent,
    )
