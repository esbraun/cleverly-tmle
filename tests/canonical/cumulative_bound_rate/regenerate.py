"""Regenerate ``cumulative-bound-rate`` (X164-F5 plan section 4) under the declared run form.

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs``, ``--fresh``, ``--shard i/k`` and ``--merge D1 ... Dk``, and nothing else
(:mod:`tests.canonical.sharded_run`, :mod:`tests.canonical.declared_run`). A shard holds the
``i``-th contiguous replicate block of every fit group, so each carries its share of every
group's cost; the last shard also fits the primary phase. The design is that of
:mod:`tests.studies.cumulative_bound_rate` and its properties module, checked by
``tests/unit/test_cumulative_bound_rate_design.py``. The comparators are the arms of the subject
itself (the former bound and an inert one), so no container starts. The pilot
(:mod:`tests.studies.cumulative_bound_rate_pilot`) runs before this, on its own stream.
"""

import sys
from pathlib import Path

from tests.canonical.sharded_run import ShardedRun
from tests.studies import cumulative_bound_rate, cumulative_bound_rate_properties

RUN = ShardedRun(
    cumulative_bound_rate,
    cumulative_bound_rate_properties,
    Path(__file__).resolve().parent,
)

if __name__ == "__main__":
    RUN.main(sys.argv[1:])
