"""Regenerate ``blip-projection`` (X99, plan rev 6.6, 5) under the declared run form.

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs``, ``--fresh``, ``--shard i/k`` and ``--merge D1 ... Dk``, and nothing
else (:mod:`tests.canonical.sharded_run`, :mod:`tests.canonical.declared_run`).  A shard holds
the ``i``-th contiguous replicate block of every scene, so each carries its share of N-sl's
cost; the last shard also fits the primary's 4,400 replicates of P-cf's fit.  Plan 5.6 runs
the gated record on three cloud runners (``--shard i/3``) and the ladder
(``tests/canonical/blip_projection_ladder``) on a fourth.

**Before this run** the pilots of plan 5.4 run on their own streams
(``python -m tests.studies.blip_projection_properties --pilot pilot|extpilot``), and steps 3
and 4 read them; a stop exits by a code fix or a design change, never by raising R.

The study has no comparator, so no reference process runs.

**Red-row reading** (declared before any run):
:data:`tests.studies.blip_projection.RED_READING`.  No margin, sample size, replicate count,
law, learner, fold count or seed moves after a verdict is seen.
"""

import sys
from pathlib import Path

from tests.canonical.sharded_run import ShardedRun
from tests.studies import blip_projection, blip_projection_properties

RUN = ShardedRun(blip_projection, blip_projection_properties, Path(__file__).resolve().parent)

if __name__ == "__main__":
    blip_projection.require_study_extra()
    RUN.main(sys.argv[1:])
