"""Regenerate ``replicate-weight-tmle`` (X2 S1) under the declared run form.

**Declared, not sized.** The property phase refuses a declared run until the pilot
(``python -m tests.studies.replicate_weight_tmle_pilot``) is committed beside this file and
:data:`tests.studies.replicate_weight_tmle.PILOT_READ` is set with the levers and R it reads.

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs`` and ``--fresh``, and nothing else. :mod:`tests.canonical.declared_run`
describes the guard (a clean tree, ``HEAD`` equal to its upstream, every thread variable 1), the
run log and the copy into this directory. A smoke passes ``--replicates`` other than the
declared 1,000 and a scratch ``--output``; it skips the property phase.

The record declares no comparator. The R ``survey`` 4.5 comparator of the variance arithmetic
(plan rev 6 section 5.1) is a later, non-blocking X2 PR, which adds its runner and declares it
pending; no reference process runs here.

**Red-row reading** (declared before any run):
:data:`tests.studies.replicate_weight_tmle.RED_READING`.

* A red G0 row is a finite-sample red only when the 99% interval of its SE ratio contains
  ``c4(nu)`` at the arm's ``nu`` (``nu_eff`` for a bootstrap arm), the upper end of its exact
  coverage interval is at or above 0.95, and the diagnosis finds no defect. It then goes to
  ``reporting`` with an owner row.
* A red df-15 row with green df-31 and df-63 rows sets ``REPLICATE_DF_FLOOR`` to 31, with no
  rerun. A red (R) arm with green (L) arms on its cell, and no defect, withdraws that type's
  (R) row.
* A red control, or any other red row, is a defect suspect.
* No margin, sample size, replicate count, law, lever, learner, fold count or seed moves after
  a verdict is seen.
"""

from pathlib import Path

from tests.canonical.declared_run import run
from tests.studies import replicate_weight_tmle, replicate_weight_tmle_properties

if __name__ == "__main__":
    run(
        replicate_weight_tmle,
        replicate_weight_tmle_properties,
        here=Path(__file__).resolve().parent,
    )
