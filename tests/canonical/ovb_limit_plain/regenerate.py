"""Regenerate ``ovb-limit-plain`` (X326) under the declared run form.

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs``, ``--fresh``, ``--shard i/k`` and ``--merge D1 ... Dk``, and nothing else
(:mod:`tests.canonical.sharded_run`, :mod:`tests.canonical.declared_run`).  A shard holds the
``i``-th contiguous block of the draws of every cell, so the shards cost the same; the last one
also fits the primary's 4,000 draws of each cell.

The study has no comparator, because no maintained implementation computes these limits, so no
reference process runs.  The laws, fits, levels, strengths, gates and sizes are fixed before the
run and recomputed by ``tests/unit/test_ovb_limit_plain_design.py``, from the committed pilot
(``tests/studies/ovb_limit_plain_pilot.csv``).

**Red-cell reading** (declared before any run):
:data:`tests.studies.ovb_limit_plain.RED_CELL_READINGS`.  Every red cell is diagnosed first.  No
band, level, strength, sample size, draw count, law, learner or seed moves after a verdict is
seen, and no rerun buys a pass.
"""

import sys
from pathlib import Path

from tests.canonical.sharded_run import ShardedRun
from tests.studies import ovb_limit_plain, ovb_limit_plain_properties

RUN = ShardedRun(ovb_limit_plain, ovb_limit_plain_properties, Path(__file__).resolve().parent)

if __name__ == "__main__":
    RUN.main(sys.argv[1:])
