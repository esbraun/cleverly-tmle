"""Regenerate the ``two-phase-tmle-small`` evidence (X7 study S1, n = 1,000, reporting only).

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs`` and ``--fresh``, and nothing else; :mod:`tests.canonical.declared_run`
describes the form. The record is :mod:`tests.studies.two_phase_tmle_small`; it declares no
property cell and needs no pilot.
"""

from pathlib import Path

from tests.canonical.declared_run import run
from tests.studies import two_phase_tmle_small, two_phase_tmle_small_properties

if __name__ == "__main__":
    run(two_phase_tmle_small, two_phase_tmle_small_properties, here=Path(__file__).resolve().parent)
