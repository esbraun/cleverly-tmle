"""Regenerate ``snmm-clustered-thin`` (X318) under the declared run form.

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs`` and ``--fresh``, and nothing else (:mod:`tests.canonical.declared_run`). Every
kept fit is checkpointed in the shared driver's scratch, so a stopped run resumes when it is started
again with a new empty ``--output``. The design, the gates and the red reading are in
:mod:`tests.studies.snmm_clustered_thin`, checked by ``tests/unit/test_snmm_clustered_thin_design.py``. The
study has no comparator: no package known to the project gives a clustered df for each coefficient of a
cross-fitted g-estimation.
"""

from pathlib import Path

from tests.canonical.declared_run import run
from tests.studies import snmm_clustered_thin, snmm_clustered_thin_properties

if __name__ == "__main__":
    run(snmm_clustered_thin, snmm_clustered_thin_properties, here=Path(__file__).resolve().parent)
