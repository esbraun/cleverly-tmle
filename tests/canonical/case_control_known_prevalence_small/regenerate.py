"""Regenerate ``case-control-known-prevalence-small`` (X7 study S2, 500 cases, reporting only).

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs`` and ``--fresh``, and nothing else; :mod:`tests.canonical.declared_run`
describes the form. The record is :mod:`tests.studies.case_control_known_prevalence_small`; it
declares no property cell and needs no pilot.
"""

from pathlib import Path

from tests.canonical.declared_run import run
from tests.studies import (
    case_control_known_prevalence_small,
    case_control_known_prevalence_small_properties,
)

if __name__ == "__main__":
    run(
        case_control_known_prevalence_small,
        case_control_known_prevalence_small_properties,
        here=Path(__file__).resolve().parent,
    )
