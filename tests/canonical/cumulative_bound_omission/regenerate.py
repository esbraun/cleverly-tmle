"""Regenerate the ``cumulative-bound-omission`` evidence (X340) under the declared run form.

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs``, ``--fresh``, ``--shard i/k`` and ``--merge D1 ... Dk``, and nothing else
(:mod:`tests.canonical.sharded_run`, :mod:`tests.canonical.declared_run`).  Shard ``i`` holds the
``i``-th contiguous block of the draws of every cell, so each shard costs the same, and the last one
also fits the primary phase.  The comparator is the subject itself at a bound that clips nothing, so
no container starts.  The cells, draws and gates were fixed before the run, and
``tests/unit/test_cumulative_bound_omission_design.py`` reads them against the committed pilot
(``tests/studies/cumulative_bound_omission_pilot.csv``).

Red-cell reading (declared before the run).  No red is predicted.  The gates are those of
:func:`tests.studies.cumulative_bound_omission.gate_table`.

* ``reference``: the law is thin.  The cell gets more rows, and the pilot, the design review and the
  declaration repeat with new seeds.
* ``control`` or ``derived_control``: the cell cannot test the rule, and goes back to the design
  review.
* ``withheld``, ``kept``, ``shown``, ``price`` or ``added``: the rule is wrong for the cell.  The
  change does not ship and its plan reopens.
* ``selection``: the pilot misplaced the cell, which goes back to the design review.
* ``decision`` or ``derived``: the rule or its record is wrong, and the change does not ship.
* ``old_line``: the cell does not show the difference from the former 5% rule, and that claim is
  dropped from the page.
* A gated cell that lost a draw is red: a gate pairs the two fits of a draw, and no value of a lost
  pair can be defended.
* The reported cells and the primary row turn nothing red.
* No gate, draw count, law, learner or seed moves after a verdict is seen.  No rerun buys a pass.
"""

import sys
from pathlib import Path

from tests.canonical.sharded_run import ShardedRun
from tests.studies import (
    canonical_cumulative_bound_omission,
    cumulative_bound_omission_properties,
)

RUN = ShardedRun(
    canonical_cumulative_bound_omission,
    cumulative_bound_omission_properties,
    Path(__file__).resolve().parent,
)

if __name__ == "__main__":
    RUN.main(sys.argv[1:])
