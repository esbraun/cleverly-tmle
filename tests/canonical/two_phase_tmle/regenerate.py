"""Regenerate the ``two-phase-tmle`` evidence (X7 study S1) under the declared run form.

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs`` and ``--fresh``, and nothing else. :mod:`tests.canonical.declared_run`
describes the guard, the run log, the checkpoints and the copy into this directory. The
comparator (``txshift``, study S3) is pending, so the run starts no container. The laws, the
arms, the counts and the reading declared before the run are those of
:mod:`tests.studies.two_phase_tmle` and :mod:`tests.studies.two_phase_tmle_properties`. Run the
sizing pilot (:mod:`tests.studies.two_phase_tmle_pilot`) first.
"""

from pathlib import Path

from tests.canonical.declared_run import run
from tests.studies import two_phase_tmle, two_phase_tmle_properties

if __name__ == "__main__":
    run(two_phase_tmle, two_phase_tmle_properties, here=Path(__file__).resolve().parent)
