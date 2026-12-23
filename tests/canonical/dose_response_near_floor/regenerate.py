"""Regenerate the near-floor dose-response interval evidence (X290) under the declared run form.

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs`` and ``--fresh``, and nothing else (:mod:`tests.canonical.declared_run`).
The record has no comparator, so the run starts no container.  Laws, learners, sizes, margins
and replicate counts are those of :mod:`tests.studies.dose_response_near_floor` and its
properties module, fixed before any run.  Smoke the property phase first with
``python -m tests.canonical.dose_response_near_floor.smoke``.

Readings of a gated pair (declared before any run, ``dose_response_near_floor.reading``).  The
gate asks for the lower end of the exact 99% coverage interval at or above 0.940.  The alarm is
the audit's: the upper end lies below 0.948.  Both count a lost fit as a miss.  A pair's reading
uses its own gate, the row's ``passed``.  ``property_passed`` is the joint claim of its arm, so a
red pair turns it red on every row of the arm and changes no other pair's reading.

* Gate passes, no alarm.  A binary pair: EFA-107 is repaired at that pair.  A Gaussian pair:
  the interval was measured above the floor, which is no repair, because the Wald interval can
  pass that gate too.
* Gate passes, alarm.  The interval improved and stays below nominal.  The label stays, its
  limit quotes the coverage, and EFA-107 closes at that pair as disclosed and not as repaired.
* Gate passes and a Wald control of the arm is red.  Not licensed: the pair keeps no claim.
* More than 1% of a pair's fits were lost.  The pair reads ``too many lost fits`` whatever its
  coverage, and the losses are diagnosed first.
* Gate fails.  Not repaired.  Pairs that carry the few-rows limit read ``experimental`` in that
  configuration, and the row returns to its plan.

Red-cell readings (declared before any run).  The record is ``gated``, so any red verdict fails
the run.  A red that the diagnosis finds is not a defect follows the route of
``docs/development/method-benchmarking.md``: the record moves to ``reporting`` with the owner
row X290 and the reading above, and the claim the cell carries stays experimental.  A red that is
a defect is fixed, and the whole record runs again on fresh seeds, about 58 core-hours.  No cell
is re-sized, re-drawn or downgraded after a verdict is seen.

* A ``wald_control`` whose upper end does not fall below 0.945 means the arm cannot see the
  defect the interval repairs.  The binary positives then license nothing.
* A ``quarter_width_control`` that does not fall below 0.945 is an instrument defect, and the
  run is void: every pair reads ``void``.
* A red primary row changes no pair's reading, and no label is upgraded until it is diagnosed.  It
  is a defect suspect of the estimator, not of the interval: its floor is
  0.90, and the pilot read coverage above 0.946 with SE ratios of 0.97 to 1.00 and, on 8,000
  draws, a standardized bias of at most 0.01.
* The ``sieve``, ``strata`` and ``heavy`` cells state no verdict and are never red.  The
  strata pair's coverage and the heavy pairs' coverage are quoted in the page's limits
  whatever they read.
* A replication that raises is never redrawn, and the failure accounting governs, as in the
  ``dose-response`` record.
"""

from pathlib import Path

from tests.canonical.declared_run import run
from tests.studies import dose_response_near_floor, dose_response_near_floor_properties

if __name__ == "__main__":
    run(
        dose_response_near_floor,
        dose_response_near_floor_properties,
        here=Path(__file__).resolve().parent,
    )
