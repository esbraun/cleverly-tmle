"""Regenerate the ``mediation-incremental-slow-g`` evidence (plan X5 5.4) under the declared
run form.

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs`` and ``--fresh``, and nothing else. :mod:`tests.canonical.declared_run`
describes the guard, the run log, the checkpoints and the copy into this directory. The study
has no comparator. The rungs, counts and reading declared before the run are those of
:mod:`tests.studies.mediation_incremental_slow_g` and
:mod:`tests.studies.mediation_incremental_slow_g_properties`.
"""

from pathlib import Path

from tests.canonical.declared_run import run
from tests.studies import mediation_incremental_slow_g, mediation_incremental_slow_g_properties

if __name__ == "__main__":
    run(
        mediation_incremental_slow_g,
        mediation_incremental_slow_g_properties,
        here=Path(__file__).resolve().parent,
    )
