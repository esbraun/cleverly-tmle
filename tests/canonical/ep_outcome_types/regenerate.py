"""Regenerate the ep-outcome-types evidence (X159) under the declared run form.

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs`` and ``--fresh``, and nothing else.  It may be split across machines with
``--shard i/k`` (each shard the ``i``-th contiguous replicate block of every group; the last
also fits the primary) and joined with ``--merge`` (:mod:`tests.canonical.sharded_run`).
The study registers no comparator, so the run starts no container.  Laws, learners, schedule,
margins, controls and replicate counts are those of :mod:`tests.studies.ep_outcome_types`,
fixed before the run from the committed pilot.

Red-cell reading (declared before any run; X159 plan rev 4, section 5).  The study is gated
per group: (A) binary outcome on the difference scale, (B) continuous outcome at a fixed size
with ``model=``.  (C), the nonnegative continuous outcome on the log ratio, is declared and not
run: its pilot predicts it red (``tests.studies.ep_outcome_types.NOT_RUN_READING``).  A group adds its outcome
type to the key's outcome types in ``cleverly.estimators.ep.EP_MEASURED`` only if every gated row of the group, its
controls included, is green.

* Reading (a). A growth row red while its 1k mean log ratio is below 0 and the 4k row of the
  same estimator is green reads as EP approaching the oracle from below, as Theorem 5
  predicts: it is reported, not a defect suspect, and the 4k row's verdict stands.
  :func:`tests.studies.ep_outcome_types.design_numbers` gives its probability
  (``*_reading_a``) before the run.
* Any other red Thm 5 or growth row on an ensemble law is a defect suspect of EP on that
  outcome type: diagnose it against the run's own nuisance-error rows , fix a defect if one is found, and re-run under a fresh declaration.  When no defect
  is found and the product of the nuisance L2 errors does not fall faster than ``n^{-1/2}``,
  C2 is not met at these ``n``: the group's label stays experimental with that reason, and no
  margin moves.
* A red rescue row with its control green is a defect suspect of the debiasing on that outcome
  type.  A red control ((A)'s ``binary_d3_complex_limited_4k__t_offset`` row, or (B)'s ``plug_in_W3`` row) makes its
  group uninformative, not a pass: the misspecification is too weak for the cells to see the
  debiasing, the label stays experimental and the reason names the control, until the control
  is repaired under a fresh declaration.
* The 1/pi witnesses (the unit-weight mutation of the debiasing) are read by the pilot, not by
  the run, each as its rescue family's event (the family goes red under the mutation): the declaration states their detection probability at the declared ``R``, and a
  witness below the family target makes its group uninformative before any run.
* A row red only because a replicate failed is read from the recorded exception: a learner or
  numerical refusal is a finding about the learner or the law, reported with the exception,
  and the claim it blocks stays withheld; an exception in the EP code is a defect suspect.
* (B)'s bias rows read the shipped equivalence endpoint (99% interval of the standardized bias
  inside ``+-0.25``) and its ``W3`` plug-in control the discrimination endpoint (wholly
  outside).  A red EP bias row with the TMLE's paired difference near 0 says the finite-sample
  bias is the projection's, not EP's: it is diagnosed, not explained away, and the label stays
  experimental until a fresh declaration resolves it.
* The T-learner, DR-learner, nuisance-error, EP-minus-TMLE, plug-in
  intercept and ``W1`` rows, the 2,000-row groups and the offset learner's growth rows are
  diagnostic and state no verdict.  The ``oracle_comparison`` rows publish their reading in the
  ``ratio_*`` columns; the shared bias, coverage and rejection columns are blank there.
* No replicate count, law, learner, margin or seed moves after a verdict is seen.
"""

import sys
from pathlib import Path

from tests.canonical.sharded_run import ShardedRun
from tests.studies import ep_outcome_types, ep_outcome_types_properties

RUN = ShardedRun(ep_outcome_types, ep_outcome_types_properties, Path(__file__).resolve().parent)

if __name__ == "__main__":
    RUN.main(sys.argv[1:])
