"""Regenerate the ``mediation-static`` evidence (plan X5 5.3) under the declared run form.

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs`` and ``--fresh``, and nothing else. :mod:`tests.canonical.declared_run`
describes the guard, the run log, the checkpoints and the copy into this directory. The
comparator, ``medoutcon``, is pending and runs locally later, so the run starts no container.
:data:`REFERENCE` names the image at the pinned medoutcon commit and its runner, which the
manifest records as declared sources: a placeholder until the comparator change (plan X5 5.5)
builds the image and replaces the runner, as ``mtp_pricing_censored/regenerate.py`` does for
``lmtp``.
The laws, cells, counts and reading declared before the run are those of
:mod:`tests.studies.mediation_static` and :mod:`tests.studies.mediation_static_properties`.
Run the engine pilot (:mod:`tests.studies.mediation_static_pilot`) and set the consistent
family's count from it first; until then the property phase refuses.
"""

from pathlib import Path

from tests.canonical.declared_run import run
from tests.canonical.regenerate import Reference
from tests.studies import mediation_static, mediation_static_properties
from tests.studies.evidence.registry import ROOT

REFERENCE = Reference(
    image="cleverly-medoutcon:307b576",
    runner="medoutcon_runner.R",
    mount_runner=True,
    build_context=ROOT / "tests" / "canonical" / "medoutcon",
    runner_root=ROOT / "tests" / "canonical" / "medoutcon",
)

if __name__ == "__main__":
    run(
        mediation_static,
        mediation_static_properties,
        here=Path(__file__).resolve().parent,
        reference=REFERENCE,
    )
