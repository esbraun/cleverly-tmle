"""Regenerate the ``band-t-reference-stochastic`` evidence (X342) under the declared run form.

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs`` and ``--fresh``, and nothing else (:mod:`tests.canonical.declared_run`).
The study has no comparator.  Its pilot,
``python -m tests.studies.band_t_reference_stochastic_properties --pilot``, wrote
``tests/studies/band_t_reference_stochastic_pilot.csv`` on the study's own stream, and is
committed.  ``tests/unit/test_band_t_reference_stochastic_design.py`` recomputes from it the
probability that every gated cell passes.

Red-cell reading (declared before any run).  No red is predicted.

* Green: the ``t`` band of ``G08.in_sample`` keeps its stochastic plans, and the row cites this
  study.
* A red ``t`` band cell, or a red pointwise control: ``G08.in_sample`` licenses the ``band`` kind
  for static plans alone, and its shortfall sentence offers the ``t`` band for static plans.  That
  one entry covers both references.  The default band reads experimental already, so no label of it
  moves.
* A paired gain whose interval reaches 0 is reported on the page as no measured gain over the
  default band on this fit.  It moves no label, because the gate reads the ``t`` band's own coverage.
* A red primary row (coverage floor, bias or SE ratio) is a defect suspect, and nothing is
  registered before its diagnosis.
* No replicate count, cell, margin or seed moves after a verdict is seen.  No re-run buys a pass.
"""

from pathlib import Path

from tests.canonical.declared_run import run
from tests.studies import band_t_reference_stochastic, band_t_reference_stochastic_properties

if __name__ == "__main__":
    run(
        band_t_reference_stochastic,
        band_t_reference_stochastic_properties,
        here=Path(__file__).resolve().parent,
    )
