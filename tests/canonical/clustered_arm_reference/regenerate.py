"""Regenerate ``clustered-arm-reference`` (X313) under the declared run form.

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs`` and ``--fresh``, and nothing else (:mod:`tests.canonical.declared_run`). Every
kept fit is checkpointed in the shared driver's scratch, so a stopped run resumes when it is started
again with a new empty ``--output``. The design, the gates and the red reading are in
:mod:`tests.studies.clustered_arm_reference`, checked by
``tests/unit/test_clustered_arm_reference_design.py``. The study has no comparator: no package known to
the project gives this reference for a cross-fitted TMLE arm.
"""

from pathlib import Path

from tests.canonical.declared_run import run
from tests.studies import clustered_arm_reference, clustered_arm_reference_properties

if __name__ == "__main__":
    run(
        clustered_arm_reference,
        clustered_arm_reference_properties,
        here=Path(__file__).resolve().parent,
    )
