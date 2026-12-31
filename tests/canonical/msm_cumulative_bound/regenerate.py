"""Regenerate the ``msm-cumulative-bound`` evidence (X338) under the declared run form.

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs``, ``--fresh``, ``--shard i/k`` and ``--merge D1 ... Dk``, and nothing else
(:mod:`tests.canonical.sharded_run`, :mod:`tests.canonical.declared_run`).  Shard ``i`` holds the
``i``-th contiguous block of the draws of every stream, so each shard costs the same, and the last
one also fits the primary phase.  The comparator is the subject itself at a bound that clips nothing,
so no container starts.  The streams, draws and gates are fixed before the pilot
(:mod:`tests.studies.msm_cumulative_bound_pilot`).

Red-cell reading (declared before the run).  No red is predicted.  The gates are those of
:func:`tests.studies.msm_cumulative_bound.gates`.  A red cell is first reproduced on fresh paired
seeds of phase 3, and a claim about undercoverage needs 3,000 of them.

* ``reference``: the law or the fit is thin.  A miss on the same draws is kept apart from the loss at
  the bound.
* ``withheld``, ``shown`` or ``added`` (numbers of draws): the design misplaced the stream, or in
  ``C``, ``I8``, ``S``, ``N`` and ``O`` the rule withholds the wrong draws, which reopens the rule.
* ``miss``: the control does not show the harm that the rule prevents.  The claim is dropped or the
  rule reopens.
* ``coverage``, ``shown_coverage``, ``added_coverage`` or ``retained``: the rule shows intervals that
  it should withhold.  The rule reopens and the change does not ship.
* ``conflict``: all draws of a group contradict its first draws.  The release waits for a review.
* An ordinary stop turns the bounded cell of ``O`` red and reopens the rule.  A reading of
  ``unassessed`` supports no claim.
* A gated cell that lost a draw is red, since the draw's group is unknown.
* ``Rare``, the readings and the primary row turn nothing red.
* No gate, draw count, law, learner or seed moves after a verdict is seen.  No rerun buys a pass.
"""

import sys
from pathlib import Path

from tests.canonical.sharded_run import ShardedRun
from tests.studies import (
    canonical_msm_cumulative_bound,
    msm_cumulative_bound_properties,
)

RUN = ShardedRun(
    canonical_msm_cumulative_bound,
    msm_cumulative_bound_properties,
    Path(__file__).resolve().parent,
)

if __name__ == "__main__":
    RUN.main(sys.argv[1:])
