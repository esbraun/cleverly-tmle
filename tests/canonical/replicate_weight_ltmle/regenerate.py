"""Regenerate ``replicate-weight-ltmle`` (X2 S2) under the declared run form.

**Declared and sized.** The pilot (``python -m tests.studies.replicate_weight_ltmle --pilot``)
and its declared extension are committed under ``pilot/`` and read
(:data:`tests.studies.replicate_weight_ltmle.PILOT_READ`); the manifest records each pilot
file's hash (``configuration.pilot_files``). R stays at
:data:`tests.studies.replicate_weight_ltmle.PROPERTY_REPLICATES`.

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs`` and ``--fresh``, and nothing else. :mod:`tests.canonical.declared_run`
describes the guard (a clean tree, ``HEAD`` equal to its upstream, every thread variable 1), the
run log and the copy into this directory. A smoke passes ``--replicates`` other than the
declared 1,000 and a scratch ``--output``; it skips the property phase.

The record declares no comparator: an R comparator follows in a later, non-blocking X2 PR.
The red-row reading is :data:`tests.studies.replicate_weight_ltmle.RED_READING`, declared
before the run.
"""

from __future__ import annotations

from pathlib import Path

from tests.canonical.declared_run import run
from tests.studies import replicate_weight_ltmle as study
from tests.studies import replicate_weight_ltmle_properties as properties

if __name__ == "__main__":
    run(study, properties, here=Path(__file__).resolve().parent)
