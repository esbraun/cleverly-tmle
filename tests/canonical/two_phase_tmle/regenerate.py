"""Regenerate the ``two-phase-tmle`` evidence (X7 study S1) under the declared run form.

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs`` and ``--fresh``, and nothing else. :mod:`tests.canonical.declared_run`
describes the guard, the run log, the checkpoints and the copy into this directory. The laws,
the arms, the counts and the reading declared before the run are those of
:mod:`tests.studies.two_phase_tmle` and :mod:`tests.studies.two_phase_tmle_properties`. Run the
sizing pilot (:mod:`tests.studies.two_phase_tmle_pilot`) first.

The R ``txshift`` comparator is pending (``STUDY.pending_reference``): the driver starts no
reference process. :data:`REFERENCE` names the ``txshift`` 0.3.8 image and runner, which the
manifest records as declared sources. Both are placeholders until X7 study S3, its own pairing
study at n = 1,000 with GLM nuisances, adapts the runner and pins the container.
"""

from pathlib import Path

from tests.canonical.declared_run import run
from tests.canonical.regenerate import Reference
from tests.studies import two_phase_tmle, two_phase_tmle_properties
from tests.studies.evidence.registry import ROOT

REFERENCE = Reference(
    image="cleverly-txshift:0.3.8",
    runner="txshift/run_txshift.R",
    mount_runner=True,
    extra_files=("study_harness.R",),
    build_context=ROOT / "tests" / "canonical" / "txshift",
    runner_root=ROOT / "tests" / "canonical",
)

if __name__ == "__main__":
    run(
        two_phase_tmle,
        two_phase_tmle_properties,
        here=Path(__file__).resolve().parent,
        reference=REFERENCE,
    )
