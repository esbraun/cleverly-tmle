"""Regenerate the ``two-phase-tmle`` evidence (X7 study S1) under the declared run form.

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs`` and ``--fresh``, and nothing else. :mod:`tests.canonical.declared_run`
describes the guard, the run log, the checkpoints and the copy into this directory. The laws,
the arms, the counts and the reading declared before the run are those of
:mod:`tests.studies.two_phase_tmle` and :mod:`tests.studies.two_phase_tmle_properties`. Run the
sizing pilot (:mod:`tests.studies.two_phase_tmle_pilot`) first.

The R ``txshift`` comparator (:data:`REFERENCE`) is registered. A declared run fits the subject,
then runs ``txshift`` on the declared shift prefix, re-drawn from its seeds by the study's
``reference_sample`` hook. ``--reference-only`` (with ``--reference-prefix N`` for a smoke) runs
:data:`REFERENCE` alone on the shift draws through :func:`tests.canonical.regenerate.main`, as X7
study S3 (:mod:`tests.studies.two_phase_txshift_reference`); ``declared_run`` refuses that flag.
"""

import sys
from pathlib import Path

from tests.canonical.declared_run import run
from tests.canonical.regenerate import Reference, main
from tests.studies import two_phase_tmle, two_phase_tmle_properties
from tests.studies.evidence.registry import ROOT

REFERENCE = Reference(
    image="cleverly-txshift:0.4.0",
    runner="txshift/run_txshift.R",
    mount_runner=True,
    extra_files=("study_harness.R",),
    build_context=ROOT / "tests" / "canonical" / "txshift",
    runner_root=ROOT / "tests" / "canonical",
)

if __name__ == "__main__":
    entry = main if "--reference-only" in sys.argv[1:] else run
    entry(
        two_phase_tmle,
        two_phase_tmle_properties,
        here=Path(__file__).resolve().parent,
        reference=REFERENCE,
    )
