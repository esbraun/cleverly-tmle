"""Regenerate ``replicate-thin-projections`` (X336) under the declared run form.

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs`` and ``--fresh``. ``--shard i/k`` fits one of ``k`` equal parts on its own machine and
``--merge`` publishes them (:mod:`tests.canonical.primary_shards`). Every
kept fit is checkpointed in the shared driver's scratch, so a stopped run resumes when it is started
again with a new empty ``--output``. The design, the gates and the red reading are in
:mod:`tests.studies.replicate_thin_projections`, checked by ``tests/unit/test_replicate_thin_projections_design.py``. The
study has no comparator: no package known to the project gives a leverage-corrected replicate variance of a targeted
projection.
"""

import sys
from collections.abc import Sequence
from pathlib import Path

from tests.canonical.primary_shards import PrimaryShards
from tests.studies import replicate_thin_projections, replicate_thin_projections_properties


def refuse_undeclared(argv: Sequence[str]) -> None:
    """No guard: the sizes were fixed from the sizing pilot before the declaration."""
    del argv


RUN = PrimaryShards(
    replicate_thin_projections,
    replicate_thin_projections_properties,
    Path(__file__).resolve().parent,
    refuse_undeclared,
)

if __name__ == "__main__":
    RUN.main(sys.argv[1:])
