"""Regenerate the ``in-sample-design-width-longitudinal`` evidence (X237) under the declared run form.

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs`` and ``--fresh``, and nothing else.  :mod:`tests.canonical.declared_run`
describes the guard, the run log, the checkpoints and the copy into this directory.  The study
has no comparator, so the run starts no container.  The laws, designs, cells and sizes are those
of :mod:`tests.studies.canonical_in_sample_design_width_longitudinal`,
:mod:`tests.studies.in_sample_design_width_longitudinal_properties` and
:mod:`tests.studies._design_width_longitudinal_law`, fixed before the run and recomputed by
``tests/unit/test_in_sample_design_width_longitudinal_design.py`` from the committed pilot
(``tests/studies/in_sample_design_width_longitudinal_pilot.csv``).

Red-cell reading (declared before any run).  No red is predicted.

* A red ``interval_calibration`` cell means that the count of rows or the limit is wrong for that
  design.  It is diagnosed before anything is registered.  The limit of .02, the 12.5 events a
  column and the cap of .20 do not move to pass a cell without a revised and reviewed plan.
* A red ``interval_calibration/by_row_100`` cell withdraws the cap of .20 columns per cluster from
  longitudinal fits: until a reviewed plan sets another, they read the .02 limit on clusters.
* A red ``interval_calibration`` cell of ``rare_hazard_10k``, ``uneven_8k``, ``stratum_16k``,
  ``early_node_9k`` or ``gformula_marker_8k`` withdraws the claim about events for its engine or
  law, and leaves the claims about rows.
* A design that ``tolerance_reading`` puts past the tolerance makes the claim that the width costs
  at most two percent false for its family.  The page then states the measured loss, or the rule
  changes under a reviewed plan.  A silent reading rules out a loss of about 4.5 percent, not one
  of 2.5, and for ``steep_2k`` and ``stratum_16k`` one of about 6.5; the page says so.
* A red primary row (coverage floor, bias or SE ratio) is a defect suspect, and nothing is
  registered before its diagnosis.
* A cell that lost replicates within the failure bound is judged by the worst case of each clause.
  A cell past the bound is red, and its failures are diagnosed first.
* A ``narrow_past_limit`` control that does not fail means that the study cannot see the defect the
  label names for that family.  It is a finding about the formula and is reported as one, and the
  claim for that family is withheld until a repaired control fails under a reviewed plan.
* A red ``label_supported`` cell means that a design at the limit loses its label too often for
  another reason.  Its calibration still stands, but no row may cite the cell as supported.
* A red ``inside_limit`` cell, or a completed fit without the event in ``names_width`` or
  ``early_horizon``, is a defect of the width reader.  Either of the last two that is red under the
  worst case of its lost fits alone is a finding about the fits, whose failures are diagnosed.
* A ``levels`` row whose SE ratio or coverage interval lies wholly outside the calibration band is
  published as such, and the page claims no calibration for the mean under that plan.
* The ``twin_ratio`` and ``levels`` rows turn no cell red.  ``persistent_8k`` is read beside its twin
  because the count of events does not bound the loss there; its ratio is published whatever it is.
* No replicate count, law, learner, margin or seed moves after a verdict is seen.  No re-run
  buys a pass.
"""

from pathlib import Path

from tests.canonical.declared_run import run
from tests.studies import (
    canonical_in_sample_design_width_longitudinal,
    in_sample_design_width_longitudinal_properties,
)

if __name__ == "__main__":
    run(
        canonical_in_sample_design_width_longitudinal,
        in_sample_design_width_longitudinal_properties,
        here=Path(__file__).resolve().parent,
    )
