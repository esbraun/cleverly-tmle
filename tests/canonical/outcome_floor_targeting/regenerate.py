"""Regenerate ``outcome-floor-targeting`` (X337) under the declared run form.

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs`` and ``--fresh``. ``--shard i/k`` fits one of ``k`` equal parts on its own machine and
``--merge`` publishes them (:mod:`tests.canonical.primary_shards`). Every sample is checkpointed in
the shared driver's scratch, so a stopped run resumes when it is started again with a new empty
``--output``. The design, the gates and the red reading are in
:mod:`tests.studies.outcome_floor_targeting`, checked by
``tests/unit/test_outcome_floor_targeting_design.py``. The study has no comparator: R ``tmle`` clips at the
fixed pair that the study's controls show to fail.
"""

import sys
from collections.abc import Sequence
from pathlib import Path

from tests.canonical.primary_shards import PrimaryShards
from tests.studies import outcome_floor_targeting, outcome_floor_targeting_properties
from tests.studies.outcome_floor_targeting_pilot import undeclared_sizes


def refuse_undeclared(argv: Sequence[str]) -> None:
    """Refuse a run before the size pilot has confirmed the declared sizes. A smoke may run."""
    if "--smoke" in argv:
        return
    problem = undeclared_sizes()
    if problem:
        raise SystemExit(problem)


RUN = PrimaryShards(
    outcome_floor_targeting,
    outcome_floor_targeting_properties,
    Path(__file__).resolve().parent,
    refuse_undeclared,
)

if __name__ == "__main__":
    RUN.main(sys.argv[1:])
