"""Regenerate censored price-plan evidence (``mtp-pricing-censored``) under the declared run form.

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs`` and ``--fresh``, and nothing else.  :mod:`tests.canonical.declared_run`
describes the guard (a clean tree, ``HEAD`` equal to its upstream, every thread variable 1), the
run log and the copy into this directory.  A stopped run resumes from its checkpoints when the
same command runs again at the same commit with a new empty ``--output``.

The R ``lmtp`` comparator is pending (``STUDY.pending_reference``): a declared run of the Python
record starts no container.  Its runs are a separate ``--reference-only`` run of the shared
driver (:mod:`tests.canonical.regenerate`), on the committed subject rows, which this script
routes there unchanged; :mod:`tests.studies.mtp_pricing_censored_reference` states what it
pairs.  :data:`REFERENCE` names the pinned ``lmtp`` image, the runner and the censored adapter.

**Red-cell reading** (declared before any run): the module docstring of
:mod:`tests.studies.canonical_mtp_pricing_censored` holds it.
"""

import sys
from pathlib import Path

from tests.canonical.declared_run import run
from tests.canonical.regenerate import Reference, main
from tests.studies import canonical_mtp_pricing_censored, mtp_pricing_censored_properties
from tests.studies.evidence.registry import ROOT

REFERENCE = Reference(
    image="cleverly-lmtp-crossfit:1.5.4",
    runner="mtp_pricing_censored/run_study.R",
    mount_runner=True,
    extra_files=(
        "lmtp_crossfit_adapter.R",
        "lmtp_mtp_censored_adapter.R",
        "study_harness.R",
    ),
    build_context=ROOT / "tests" / "canonical" / "lmtp_crossfit",
    runner_root=ROOT / "tests" / "canonical",
)

if __name__ == "__main__":
    # --reference-only (with --reference-prefix for a smoke) goes to the shared driver; every
    # other run is the declared run form.
    entry = main if "--reference-only" in sys.argv[1:] else run
    entry(
        canonical_mtp_pricing_censored,
        mtp_pricing_censored_properties,
        here=Path(__file__).resolve().parent,
        reference=REFERENCE,
    )
