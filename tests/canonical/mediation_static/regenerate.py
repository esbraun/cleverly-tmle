"""Regenerate the ``mediation-static`` evidence (plan X5 5.3) under the declared run form.

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs`` and ``--fresh``, and nothing else. :mod:`tests.canonical.declared_run`
describes the guard, the run log, the checkpoints and the copy into this directory. The
comparator, ``medoutcon``, is pending (``STUDY.pending_reference``): a declared run of the Python
record starts no container.  Its runs are a separate ``--reference-only`` run of the shared
driver (:mod:`tests.canonical.regenerate`) on the committed subject rows, which this script
routes there unchanged; :mod:`tests.studies.mediation_static_reference` states what it pairs.
:data:`REFERENCE` names the image at the pinned medoutcon commit, the runner and the matched
learners.
The laws, cells, counts and reading declared before the run are those of
:mod:`tests.studies.mediation_static` and :mod:`tests.studies.mediation_static_properties`.
Run the engine pilot (:mod:`tests.studies.mediation_static_pilot`) and set the consistent
family's count from it first; until then the property phase refuses.
"""

import sys
from pathlib import Path

from tests.canonical.declared_run import run
from tests.canonical.regenerate import Reference, main
from tests.studies import mediation_static, mediation_static_properties
from tests.studies.evidence.registry import ROOT

REFERENCE = Reference(
    image="cleverly-medoutcon:307b576",
    runner="medoutcon/medoutcon_runner.R",
    mount_runner=True,
    extra_files=("medoutcon/medoutcon_learners.R", "study_harness.R"),
    build_context=ROOT / "tests" / "canonical" / "medoutcon",
    runner_root=ROOT / "tests" / "canonical",
)

if __name__ == "__main__":
    # --reference-only (with --reference-prefix for a smoke) goes to the shared driver; every
    # other run is the declared run form.
    entry = main if "--reference-only" in sys.argv[1:] else run
    entry(
        mediation_static,
        mediation_static_properties,
        here=Path(__file__).resolve().parent,
        reference=REFERENCE,
    )
