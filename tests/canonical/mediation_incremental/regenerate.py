"""Regenerate the ``mediation-incremental`` evidence (plan X5 5.4) under the declared run form.

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs`` and ``--fresh``, and nothing else. :mod:`tests.canonical.declared_run`
describes the guard, the run log, the checkpoints and the copy into this directory. The
comparator, ``medshift``, is pending and runs locally later on S0, so the run starts no
container. :data:`REFERENCE` names the image at the pinned medshift commit and its runner,
which the manifest records as declared sources: a placeholder until the comparator change
(plan X5 5.5) builds the image and replaces the runner.
The laws, cells, counts and reading declared before the run are those of
:mod:`tests.studies.mediation_incremental` and
:mod:`tests.studies.mediation_incremental_properties`, set from the committed ipsi-1 pilots
(:func:`tests.studies.mediation_incremental_pilot.classify_committed`).
"""

from pathlib import Path

from tests.canonical.declared_run import run
from tests.canonical.regenerate import Reference
from tests.studies import mediation_incremental, mediation_incremental_properties
from tests.studies.evidence.registry import ROOT

REFERENCE = Reference(
    image="cleverly-medshift:0ae0572",
    runner="medshift_runner.R",
    mount_runner=True,
    build_context=ROOT / "tests" / "canonical" / "medshift",
    runner_root=ROOT / "tests" / "canonical" / "medshift",
)

if __name__ == "__main__":
    run(
        mediation_incremental,
        mediation_incremental_properties,
        here=Path(__file__).resolve().parent,
        reference=REFERENCE,
    )
