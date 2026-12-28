"""Regenerate ``ovb-limit-default-level`` (X321) under the declared run form.

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs``, ``--fresh``, ``--shard i/k`` and ``--merge D1 ... Dk``, and nothing else
(:mod:`tests.canonical.sharded_run`, :mod:`tests.canonical.declared_run`).  A shard holds the
``i``-th contiguous block of the draws of every cell, so the shards cost the same; the last one
also fits the primary's 4,000 draws of each cell outside S5.  The run takes two shards.

The study has no comparator, because no maintained implementation computes these bounds, so no
reference process runs.  The laws, fits, levels, strengths, gates and sizes are fixed before the
run and recomputed by ``tests/unit/test_ovb_limit_default_level_design.py``, from the committed
pilot (``tests/studies/ovb_limit_default_level_pilot.csv``) and the stored draws of the two
studies whose fits it reads.

**Red-cell reading** (declared before any run):
:data:`tests.studies.ovb_limit_default_level.RED_CELL_READINGS`.  Every red cell is diagnosed
first.  No band, level, strength, sample size, draw count, law, learner or seed moves after a
verdict is seen, and no rerun buys a pass.
"""

import sys
from pathlib import Path

from tests.canonical.sharded_run import ShardedRun
from tests.studies import ovb_limit_default_level, ovb_limit_default_level_properties

RUN = ShardedRun(
    ovb_limit_default_level, ovb_limit_default_level_properties, Path(__file__).resolve().parent
)

if __name__ == "__main__":
    RUN.main(sys.argv[1:])
