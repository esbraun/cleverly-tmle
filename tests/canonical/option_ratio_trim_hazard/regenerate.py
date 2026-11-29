"""Regenerate the ``option-ratio-trim-hazard`` evidence (X80) under the declared run form.

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs`` and ``--fresh``, and nothing else.  :mod:`tests.canonical.declared_run`
describes the guard, the run log, the checkpoints and the copy into this directory.  The study
has no comparator, so the run starts no container.  The law, learners, cells, sizes and design
numbers are those of :mod:`tests.studies.canonical_option_ratio_trim_hazard`,
:mod:`tests.studies.option_ratio_trim_hazard_properties` and
:mod:`tests.studies._option_trim_hazard_law`, fixed before the run and recomputed by
``tests/unit/test_option_ratio_trim_hazard_design.py``, which reads the committed pilot
(``tests/studies/option_ratio_trim_hazard_pilot.csv``) once it exists.

What the study can claim.  A trimmed fit withholds its interval (``trimmed_ratio_plugin``), and
its remainder is first order in the hazard error on the trimmed share.  The study claims the
point estimate only, with the declared node-wise logistic hazards, which contain the law's
hazards.  Under a binding trim each regimen is targeted by its own walk inside the fit, so each
cell reads a regimen's fit alone.  The plug-in SE ratio of each trimmed cell is published as a
diagnostic and turns no cell red.

Red-cell reading (declared before any run; X80 plan rev 5 section 5).  The 16 gated cells are
the 8 ``hazard_trim_point`` positives, the 4 ``hazard_trim_necessity`` controls
(``*_trimmed``) and the 4 ``hazard_trim_necessity`` positives (``*_untrimmed``).  A red gated
cell is diagnosed with three checks, and the outcome decides what follows.

* D1, exact limit.  :func:`tests.studies._option_trim_hazard_law.limit_fit` at the red cell's
  algorithm, regimen and quantile, with the correct hazards (a positive) or the W-blind hazards
  (a control), reproduces the cell's declared limit (``EXACT_BIAS``) at
  :data:`D1_TOLERANCE`: ``1e-8`` per horizon, ``2e-7`` in one step, whose value is fixed to the
  walk's step size; and the hand-construction checks 3, 3b, 4 and 7
  (``tests/unit/test_longitudinal_ratio_trim_hazard.py``) and the witness
  (``tests/unit/test_option_ratio_trim_hazard_witness.py``) are green at the run's commit.  A
  failure is a defect.
* D2, scaling.  :data:`D2_DRAWS` fresh-seed draws of the red cell at :data:`D2_N` (``4n``).  A
  cell is red at R = 1,000 once its standardized bias ``|b|`` exceeds about 0.17.  A
  finite-sample bias of order ``1/n`` halves in SD units at ``4n``; a nonzero limit doubles.
  With ``s = sign(b)``, the reading is finite-sample when the 99% interval of ``s`` times the
  standardized bias at ``4n`` lies below ``|b|`` and contains ``|b| / 2``, and defect suspect
  when that interval lies above ``|b|``.  Anything else is inconclusive and is read as a defect
  suspect.  At 2,400 draws a pure ``1/n`` bias at the smallest red value gives the
  finite-sample reading with probability 0.94, and a nonzero limit is misread as finite-sample
  with probability about ``1e-27`` (the design test recomputes both).
* D3, paired.  On :data:`D3_DRAWS` fresh draws at n, the red cell beside the other algorithm and
  the untrimmed correct fit of the same draws.  If the untrimmed correct fit is also off, the
  fault is outside the trim (engine or study code); if only one algorithm is off and its paired
  difference from the other excludes zero at 99%, that algorithm's trimmed walk is inspected
  first.  D3 locates; it does not decide.

The outcomes.

* A defect is fixed in this row with a witness that fails before the fix, and the affected cell
  is rerun under a fresh declaration that records the change.  It never ends as an owner row.
* A finite-sample reading (D1 green, D2 shrinking) keeps the cell red, sends it to
  ``reporting`` with an owner row in the roadmap's Red-cell owners table, and removes its
  composition from ``G65``, so it reads experimental.
* A red control with D1 green is a defect suspect: the fit did not reach its limit.
* A defect suspect (D2 not shrinking, or inconclusive) for which D1 is green and the inspection
  D3 directs finds no defect ends this way: the composition leaves ``G65`` and reads
  experimental, and the row returns to plan review with the D1 to D3 readings.  It never ends
  as an owner row.
* Every ``hazard_trim_reported`` row is published beside its exact limit and turns no cell red.
* No replicate count, law, learner, margin or seed moves after a verdict is seen.  No rerun buys
  a pass.

Trim.  The gated cells are trimmed at 0.95.  The W-blind always-treat control's exact limit is
-0.0428, 5.5 SDs of its trimmed influence curve at n = 2,000 and 1.8 SDs of the untrimmed
efficient one; at 0.99 it is -0.0148, 0.96 SDs, under the 1.5 SD floor, so 0.99 is reported
only.  The trim binds by construction: at 0.95 it moves half of always-treat's node-1 entries.

Sizes.  Every cell runs 1,000 replications on one draw stream, so every fit of a replicate reads
the same sample: the primaries floor, which the design test's rule (the bias positives pass
together with probability at least 0.95 at their pilot biases, each passes with probability at
least 0.90, and each control is discriminated with probability above 0.9999) may only raise.
The primary phase runs 1,000.

Budget.  Measured on a 2-replicate smoke on the 4-vCPU cloud machine: the 16 fits of one
replicate take 6.8 CPU-seconds, so the property phase is about 1.9 CPU-hours at R = 1,000 and the
primary under 0.1, about 2 CPU-hours in all, or under an hour on four cores with the harness.
"""

from pathlib import Path

from tests.canonical.declared_run import run
from tests.studies import _option_trim_hazard_law as law
from tests.studies import canonical_option_ratio_trim_hazard, option_ratio_trim_hazard_properties

#: D1: the tolerance at which an exact limit reproduces its declared value, by algorithm.
D1_TOLERANCE = law.DECLARED_TOLERANCE
#: D2: the fresh-seed draws of a red cell, and their size ``4n``.
D2_DRAWS = 2_400
D2_N = 8_000
#: D3: the fresh draws of the paired reading, at the declared n.
D3_DRAWS = 400

if __name__ == "__main__":
    run(
        canonical_option_ratio_trim_hazard,
        option_ratio_trim_hazard_properties,
        here=Path(__file__).resolve().parent,
    )
