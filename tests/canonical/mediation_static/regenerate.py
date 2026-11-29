"""Regenerate the ``mediation-static`` evidence (plan X5 5.3) under the declared run form.

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs`` and ``--fresh``, and nothing else. :mod:`tests.canonical.declared_run`
describes the guard, the run log, the checkpoints and the copy into this directory. The
comparator, ``medoutcon``, is pending and runs locally later, so the run starts no container.
The laws, cells, counts and reading declared before the run are those of
:mod:`tests.studies.mediation_static` and :mod:`tests.studies.mediation_static_properties`.
Run the engine pilot (:mod:`tests.studies.mediation_static_pilot`) and set the consistent
family's count from it first; until then the property phase refuses.
"""

from pathlib import Path

from tests.canonical.declared_run import run
from tests.studies import mediation_static, mediation_static_properties

if __name__ == "__main__":
    run(mediation_static, mediation_static_properties, here=Path(__file__).resolve().parent)
