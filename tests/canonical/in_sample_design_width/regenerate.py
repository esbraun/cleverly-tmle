"""Regenerate the ``in-sample-design-width`` evidence (X237) under the declared run form.

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs`` and ``--fresh``, and nothing else.  :mod:`tests.canonical.declared_run`
describes the guard, the run log, the checkpoints and the copy into this directory.  The study
has no comparator, so the run starts no container.  The laws, designs, cells and sizes are those
of :mod:`tests.studies.canonical_in_sample_design_width`,
:mod:`tests.studies.in_sample_design_width_properties` and :mod:`tests.studies._design_width_law`,
fixed before the run and recomputed by ``tests/unit/test_in_sample_design_width_design.py`` from
the committed pilot (``tests/studies/in_sample_design_width_pilot.csv``).

Red-cell reading (declared before any run).  No red is predicted.

* A red ``interval_calibration`` cell means that the limit, or the formula behind it, is wrong
  for that design.  It is diagnosed before anything is registered.  The limit of .02, the cap of
  .20 and the studied pair do not move to pass a cell without a revised and reviewed plan.
* A red ``interval_calibration/whole_40`` cell also withdraws the pair it licenses: 3 columns on
  40 clusters, for ``T11.in_sample`` and ``T12``.
* A red ``interval_calibration/by_row_100`` or ``site_100`` cell withdraws the cap of .20
  columns per cluster: until a reviewed plan sets another, clustered fits read the .02 limit on
  clusters.
* A red ``interval_calibration/whole_80`` cell withdraws the pair from ``T12`` alone.
* A red ``interval_calibration/mechanism_4k`` cell withdraws the rule that mechanisms are not
  counted.
* A red primary row (coverage floor, bias or SE ratio of ``ate``, ``ey1`` or ``ey0``) is a
  defect suspect, and nothing is registered before its diagnosis.
* A cell that lost replicates within the failure bound is judged by the worst case of each clause.
  A cell past the bound is red, and its failures are diagnosed first.
* A ``narrow_past_limit`` or ``learned_rule_bias`` control that does not fail means that the
  study cannot see the defect the label names.  The claim of the family it guards is withheld
  until the control is repaired under a fresh declaration.
* A red ``label_supported`` cell means that a design at the limit loses its label too often for
  another reason.  Its calibration still stands, but no row may cite the cell as supported.
* A red ``inside_limit`` or ``names_width`` cell is a defect of the width reader.
* The ``arm_means`` and ``penalty_contrast`` rows and the diagnostic rows of ``label_supported``
  turn no cell red.  An arm mean whose SE-ratio or coverage interval lies wholly outside the band
  of ``interval_calibration`` is published as such, and its limit is not claimed for that arm mean
  until the reading is diagnosed.
* No replicate count, law, learner, margin or seed moves after a verdict is seen.  No re-run
  buys a pass.
"""

from pathlib import Path

from tests.canonical.declared_run import run
from tests.studies import canonical_in_sample_design_width, in_sample_design_width_properties

if __name__ == "__main__":
    run(
        canonical_in_sample_design_width,
        in_sample_design_width_properties,
        here=Path(__file__).resolve().parent,
    )
