"""Regenerate ``projection-thin-cells`` (X319) under the declared run form.

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs`` and ``--fresh``, and nothing else (:mod:`tests.canonical.declared_run`). Every
kept fit is checkpointed in the shared driver's scratch, so a stopped run resumes when it is started
again with a new empty ``--output``. The design, the gates and the red reading are in
:mod:`tests.studies.projection_thin_cells`, checked by ``tests/unit/test_projection_thin_cells_design.py``. The
study has no comparator: no package known to the project gives a leverage-corrected curve for a targeted
projection.
"""

from pathlib import Path

from tests.canonical.declared_run import run
from tests.studies import projection_thin_cells, projection_thin_cells_properties

if __name__ == "__main__":
    run(
        projection_thin_cells,
        projection_thin_cells_properties,
        here=Path(__file__).resolve().parent,
    )
