"""Regenerate ``five-fold-cvtmle`` (X310) under the declared run form.

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs`` and ``--fresh``, and nothing else (:mod:`tests.canonical.declared_run`). The
design, the sizes and the red reading are in :mod:`tests.studies.five_fold_cvtmle`, checked by
``tests/unit/test_five_fold_cvtmle_design.py``. The study has no comparator.
"""

from pathlib import Path

from tests.canonical.declared_run import run
from tests.studies import five_fold_cvtmle, five_fold_cvtmle_properties

if __name__ == "__main__":
    run(five_fold_cvtmle, five_fold_cvtmle_properties, here=Path(__file__).resolve().parent)
