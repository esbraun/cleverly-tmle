"""Regenerate the ``composite-tmle-targets`` evidence (X239) under the declared run form.

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs`` and ``--fresh``, and nothing else.  :mod:`tests.canonical.declared_run`
describes the guard, the run log, the checkpoints and the copy into this directory.  The study
has no comparator, so the run starts no container.  The laws, learners, cells, sizes and margins
are those of :mod:`tests.studies.canonical_composite_tmle_targets`,
:mod:`tests.studies.composite_tmle_targets_properties` and
:mod:`tests.studies._composite_targets_law`, fixed before the run and recomputed by
``tests/unit/test_composite_tmle_targets_design.py`` from the committed pilot
(``tests/studies/composite_tmle_targets_pilot.csv``).

Question.  Is the interval of each arm functional of the composite TMLE calibrated, and that of
the guarded ``low vs mid`` pair, on the two missing-treatment laws of
``composite-missing-drtmle`` at n = 3,000?

What a result licenses.  A target of the ordinary composite TMLE is declared on its support row
only if its calibration cell and its bias cell pass under all three settings (``tables``,
``drift``, ``saturated``).  A target of the guarded pair is declared only if its calibration and
bias cells and its two one-wrong cells pass.  In both cases the target's primary truth row
(``tables``, or ``guarded`` for the pair) and every control of its law must pass too.  Any other
target stays undeclared, and its label stays experimental.

The one-wrong cells are a check of robustness.  The wrong mechanism of ``mechanism_drift`` lowers
the effective count of an arm, so most of its fits (32 of 40 in the design review) carry the
sparse-arm status, which withholds the label.  A pass there says that the interval survives a
wrong mechanism.  It does not say that such a fit reads supported.  The calibration cells, whose
mechanisms are correct, are the evidence for the label.

Red-cell reading (declared before any run).

* Every red cell is diagnosed first.  A defect is fixed and the study rerun under a fresh
  declaration.
* A red calibration positive is finite-sample only when the 99% interval of its SE ratio contains
  1, the upper limit of its coverage interval is at or above 0.95, and the diagnosis finds no
  defect.  It then gets an owner row in the roadmap's Red-cell owners table.  Every other red
  calibration positive is a defect suspect.
* A red primary row, ``target_bias`` positive or ``corrected_mar_inference`` positive is a defect
  suspect.
* A cell that is red only through the failure accounting is diagnosed as a failed fit.  Its target
  stays undeclared.
* A control with ``passed=False`` means that the instrument missed a known fault.  Nothing on its
  law is declared until that is diagnosed.
* ``common_error`` is reported and turns no cell red.
* No replicate count, law, learner, margin or seed moves after a verdict is seen.  No rerun buys
  a pass.

Budget.  About 6.5 CPU-hours of fits: 0.85 CPU-seconds a guarded fit, 1.55 with a wrong nuisance,
and 0.03 to 0.09 a sample elsewhere.
"""

from pathlib import Path

from tests.canonical.declared_run import run
from tests.studies import canonical_composite_tmle_targets, composite_tmle_targets_properties

if __name__ == "__main__":
    run(
        canonical_composite_tmle_targets,
        composite_tmle_targets_properties,
        here=Path(__file__).resolve().parent,
    )
