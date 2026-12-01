"""Regenerate the ``case-control-known-prevalence`` evidence (X7 study S2), declared run form.

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs`` and ``--fresh``, and nothing else. :mod:`tests.canonical.declared_run`
describes the guard, the run log, the checkpoints and the copy into this directory. The study
has no comparator, so the run starts no container. The law, the designs, the arms, the counts
and the reading declared before the run are those of
:mod:`tests.studies.case_control_known_prevalence` and its properties module. Run the sizing
pilot (:mod:`tests.studies.case_control_known_prevalence_pilot`) first.
"""

from pathlib import Path

from tests.canonical.declared_run import run
from tests.studies import case_control_known_prevalence, case_control_known_prevalence_properties

if __name__ == "__main__":
    run(
        case_control_known_prevalence,
        case_control_known_prevalence_properties,
        here=Path(__file__).resolve().parent,
    )
