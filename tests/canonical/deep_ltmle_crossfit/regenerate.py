"""Regenerate ``deep-ltmle-crossfit`` (X94 part (c), study S-c) under the declared run form.

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs`` and ``--fresh``, and nothing else.  :mod:`tests.canonical.declared_run`
describes the guard, the run log and the copy into this directory.  A smoke passes
``--replicates`` other than the declared primary budget and a scratch ``--output``; it skips the
property phase.

The pilot runs first, on its own (:mod:`tests.studies.deep_ltmle_crossfit_pilot`), because it
sets the replication count and selects the gated mutation controls.  The property phase refuses
the declared run until the declaration commit records both.

The study has no comparator, so no reference process runs.

**Red-row reading** (X94 plan 5.1, declared before any run).  A red gated J or K row is a
finite-sample red only when the 99% interval of its SE ratio contains 1, the upper end of its
coverage interval is at or above 0.95, and the diagnosis on fresh seeds (K0 against K, then K
against J, then the network's L2 error on the same draws) finds no defect.  Any other red row,
and any gated X control that covers, is a defect suspect.  No margin, sample size, replicate
count, law, learner, fold count or seed moves after a verdict is seen.
"""

from pathlib import Path

from tests.canonical.declared_run import run
from tests.studies import deep_ltmle_crossfit, deep_ltmle_crossfit_properties

if __name__ == "__main__":
    run(
        deep_ltmle_crossfit,
        deep_ltmle_crossfit_properties,
        here=Path(__file__).resolve().parent,
    )
