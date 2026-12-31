"""Regenerate the ``thin-node-supplement`` evidence (X353) under the declared run form.

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs``, ``--fresh``, ``--shard i/k`` and ``--merge D1 ... Dk``, and nothing else
(:mod:`tests.canonical.sharded_run`, :mod:`tests.canonical.declared_run`).  Shard ``i`` holds the
``i``-th contiguous block of the draws of every cell, and the last one also fits the primary phase.
No comparator exists, so no container starts.  The cells, draws and gates were fixed before the run,
and ``tests/unit/test_thin_node_supplement_design.py`` reads them against the committed pilot
(``tests/studies/thin_node_supplement_pilot.csv``).

Red-cell reading (declared before the run).  No red is predicted.  The gates are those of
:func:`tests.studies.thin_node_supplement.gate_table`.

* ``coverage``: the rule is wrong for the cell.  The change does not ship, and a new plan decides
  whether such an interval is withheld.
* ``width``: the interval is far wider than the estimate needs.  The change does not ship as it is.
* ``status``: a status moved, which the change must not do.  It is a defect.
* ``gain`` or ``control``: the law no longer shows the defect, and the cell needs a new design.
* The primary row (bias, coverage and the ratio of the standard error over all samples): a defect
  suspect, since the pilot has no cell where the change costs the ordinary sample anything.
* The cells ``primary`` (of the property phase), ``static`` and ``wrong_treatment_model`` turn
  nothing red, and neither does a horizon that no gate reads.
* No gate, draw count, law, learner or seed moves after a verdict is seen.  No rerun buys a pass.
"""

import sys
from pathlib import Path

from tests.canonical.sharded_run import ShardedRun
from tests.studies import canonical_thin_node_supplement, thin_node_supplement_properties

RUN = ShardedRun(
    canonical_thin_node_supplement,
    thin_node_supplement_properties,
    Path(__file__).resolve().parent,
)

if __name__ == "__main__":
    RUN.main(sys.argv[1:])
