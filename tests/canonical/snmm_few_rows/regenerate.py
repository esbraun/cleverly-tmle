"""Regenerate ``snmm-few-rows`` (X327) under the declared run form.

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs`` and ``--fresh``, and nothing else (:mod:`tests.canonical.declared_run`). Every
kept fit is checkpointed in the shared driver's scratch, so a stopped run resumes when it is started
again with a new empty ``--output``. The design, the gates and the red reading are in
:mod:`tests.studies.snmm_few_rows`, checked by ``tests/unit/test_snmm_few_rows_design.py``. The
study has no comparator, because no package reports this correction for a structural nested mean model.
"""

from pathlib import Path

from tests.canonical.declared_run import run
from tests.studies import snmm_few_rows, snmm_few_rows_properties

if __name__ == "__main__":
    run(snmm_few_rows, snmm_few_rows_properties, here=Path(__file__).resolve().parent)
