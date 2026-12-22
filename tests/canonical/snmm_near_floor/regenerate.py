"""Regenerate ``snmm-near-floor`` (audit row X231) under the declared run form.

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs`` and ``--fresh``, and nothing else (:mod:`tests.canonical.declared_run`). Every
kept fit is checkpointed in the shared driver's scratch, so a stopped run resumes when it is started
again with a new empty ``--output``. The design, the gates and the red reading are in
:mod:`tests.studies.snmm_near_floor`, checked by ``tests/unit/test_snmm_near_floor_design.py``. The
study has no comparator: EconML ships the uncorrected sandwich, which is the mutation arm here.
"""

from pathlib import Path

from tests.canonical.declared_run import run
from tests.studies import snmm_near_floor, snmm_near_floor_properties

if __name__ == "__main__":
    run(snmm_near_floor, snmm_near_floor_properties, here=Path(__file__).resolve().parent)
