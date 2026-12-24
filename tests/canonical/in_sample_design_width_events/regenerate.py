"""Regenerate the ``in-sample-design-width-events`` evidence (X237) under the declared run form.

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs`` and ``--fresh``, and nothing else.  :mod:`tests.canonical.declared_run`
describes the guard, the run log, the checkpoints and the copy into this directory.  The study
has no comparator, so the run starts no container.  The laws, designs, cells and sizes are those
of :mod:`tests.studies.canonical_in_sample_design_width_events`,
:mod:`tests.studies.in_sample_design_width_events_properties` and
:mod:`tests.studies._design_width_events_law`, fixed before the run and recomputed by
``tests/unit/test_in_sample_design_width_events_design.py`` from the committed pilot
(``tests/studies/in_sample_design_width_events_pilot.csv``).

Red-cell reading (declared before any run).  No red is predicted.

* A red ``interval_calibration`` cell means that the count of events, or the limit of 12.5 a
  column, is wrong for that design.  It is diagnosed before anything is registered.  The limit does
  not move to pass a cell without a revised and reviewed plan.
* A red ``uneven_4k`` or ``rare_4k`` cell of that family withdraws the count of events from every
  point fit until a reviewed plan sets another: the page claims no calibration at the limit.  A red
  ``by_arm_8k`` cell withdraws the count within each arm alone, and a red ``weighted_4k`` cell the
  Kish size of the events.
* A design at the limit whose SE-ratio interval lies wholly below .98 is published as past the
  tolerance of two percent, whether its cell is green or not, and the page states the measured loss.
* A red primary row (coverage floor, bias or SE ratio of ``ate``, ``ey1`` or ``ey0``) is a
  defect suspect, and nothing is registered before its diagnosis.
* A cell that lost replicates within the failure bound is judged by the worst case of each clause.
  A cell past the bound is red, and its failures are diagnosed first.
* A ``narrow_past_limit`` control that does not fail means that the study cannot see the defect the
  label names.  The claim about events is withheld until a repaired control fails under a reviewed
  plan.
* A red ``label_supported`` cell means that a design at the limit loses its label too often for
  another reason.  Its calibration still stands, but no row may cite the cell as supported.
* A red ``inside_limit`` cell, or a completed fit without the event in ``names_width``, is a defect
  of the width reader.  Either one that is red under the worst case of its lost fits alone is a
  finding about the fits, whose failures are diagnosed.
* The ``arm_means`` rows turn no cell red.  An arm mean whose SE-ratio or coverage interval lies
  wholly outside the band of ``interval_calibration`` is published as such, and its limit is not
  claimed for that arm mean until the reading is diagnosed.
* No replicate count, law, learner, margin or seed moves after a verdict is seen.  No re-run
  buys a pass.
"""

from pathlib import Path

from tests.canonical.declared_run import run
from tests.studies import (
    canonical_in_sample_design_width_events,
    in_sample_design_width_events_properties,
)

if __name__ == "__main__":
    run(
        canonical_in_sample_design_width_events,
        in_sample_design_width_events_properties,
        here=Path(__file__).resolve().parent,
    )
