"""Regenerate ``projection-thin-cells`` (X319) under the declared run form.

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs`` and ``--fresh``. ``--shard i/k`` fits one of ``k`` equal parts on its own machine and
``--merge`` publishes them (:mod:`tests.canonical.primary_shards`). Every
kept fit is checkpointed in the shared driver's scratch, so a stopped run resumes when it is started
again with a new empty ``--output``. The design, the gates and the red reading are in
:mod:`tests.studies.projection_thin_cells`, checked by ``tests/unit/test_projection_thin_cells_design.py``. The
study has no comparator: no package known to the project gives a leverage-corrected curve for a targeted
projection.
"""

import sys
from collections.abc import Sequence
from pathlib import Path

from tests.canonical.primary_shards import PrimaryShards
from tests.studies import projection_thin_cells, projection_thin_cells_properties


def refuse_undeclared(argv: Sequence[str]) -> None:
    """No guard: the sizes were fixed from the sizing pilot before the declaration."""
    del argv


RUN = PrimaryShards(
    projection_thin_cells,
    projection_thin_cells_properties,
    Path(__file__).resolve().parent,
    refuse_undeclared,
)

if __name__ == "__main__":
    RUN.main(sys.argv[1:])
