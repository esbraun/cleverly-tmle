"""Regenerate ``working-model-few-events`` (X343) under the declared run form.

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs`` and ``--fresh``. ``--shard i/k`` fits one of ``k`` equal parts on its own machine and
``--merge`` publishes them (:mod:`tests.canonical.primary_shards`). Every
kept fit is checkpointed in the shared driver's scratch, so a stopped run resumes when it is started
again with a new empty ``--output``. The design, the gates and the red reading are in
:mod:`tests.studies.working_model_few_events`, checked by ``tests/unit/test_working_model_few_events_design.py``. The
study has no comparator: no package known to the project withholds an interval on this ground.
"""

import sys
from collections.abc import Sequence
from pathlib import Path

from tests.canonical.primary_shards import PrimaryShards
from tests.studies import working_model_few_events, working_model_few_events_properties


def refuse_undeclared(argv: Sequence[str]) -> None:
    """No guard: the sizes were fixed from the pilot before the declaration."""
    del argv


RUN = PrimaryShards(
    working_model_few_events,
    working_model_few_events_properties,
    Path(__file__).resolve().parent,
    refuse_undeclared,
)

if __name__ == "__main__":
    RUN.main(sys.argv[1:])
