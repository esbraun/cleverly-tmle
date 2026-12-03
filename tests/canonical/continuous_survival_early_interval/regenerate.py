"""Regenerate the continuous-survival-early-interval evidence (X6 (a2)) under the declared run form.

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs``, ``--fresh``, ``--shard`` and ``--merge``, and nothing else
(:mod:`tests.canonical.declared_run`).  ``--shard i/k`` fits every replicate ``r`` with
``r % k == i - 1`` of every cell into its own ``--output``; ``--merge D1 ... Dk`` joins complete
shards from one commit and resume key and publishes as an unsharded run does
(:mod:`tests.canonical.primary_shards`).  The run is about 110 cloud CPU-h, so it runs as four
shards, each under 24 hours on a 4-core machine.
The record has no comparator, so the run starts no container.  The laws, cells, learners, sizes,
rules and controls are those of :mod:`tests.studies.continuous_survival_early_interval` and its
readings module, declared from X6 plan-a2 rev 5, section 4, and checked by
``tests/unit/test_continuous_survival_early_interval_design.py``.

Merge condition.  PR A2 merges only after this study's committed readings pass the ship rule
(``ship-rule.csv``: ``ships`` true and ``instrument_ok`` true).  If the rule fails, the t does
not ship: ``CURVE_T_RISKS`` goes to false, ``ContinuousSurvivalResult`` keeps the normal
reference, and the record is published as run.  ``CURVE_T_RISKS`` equals the committed
``ships`` verdict and ``CURVE_T_FUNCTIONALS`` the committed ``functionals`` verdict; the design
test ties both once the readings are committed.

Result.  The declared run at 646e7bc4 (four shards, merged) passed every gate, and the ship rule
failed at ``benefit_shipped``: the t read no first-quartile gain over the shipped interval.  Both
flags are false.  The plan's "moves to ``reporting``" is not applied: the manifest records the
policy the run was published under (``gated``), every gated row passed, and rewriting the policy
would need a run that never happened, so the record stays ``gated`` and off the grid
(``GATED_OFF_GRID``); no support key reads it.

Pilot.  ``python -m tests.studies.continuous_survival_early_interval_pilot --jobs N`` draws 1,000
fits per cell on its own stream and writes ``continuous_survival_early_interval_pilot.parquet``
(:mod:`tests.studies.continuous_survival_early_interval_pilot` states each reading).  This script
refuses a declared run until that file is committed and agrees with the declaration
(:func:`pilot_refusals`): ``COMPARATOR_FACTOR``, ``HARM_ROW``, ``HARM_FACTOR``,
``FUNCTIONAL_POWER_OK`` and ``PRIMARY_REPLICATES`` equal the pilot's readings, the count is at
most the cap of 8,000 (a count above it, a rule clause that cannot reach power 0.90, or a control
that cannot reach power 0.975 by it, stops the declaration and goes back to the plan; the run is
never truncated), and no gated cell's pilot predicts, with posterior predictive probability above
0.10, more lost fits than the failure accounting allows.

Cells.  ``w1_rare_cause1``, ``w2_weibull_admin``, ``w3_base_4k`` and ``w4_rare_half_n`` are gated
cells; ``w5_heavier_weights`` is reported (``REPORTED_CELLS``): the held-out heavy-weight law,
outside the candidate's scope, whose rows carry no verdict, feed no clause, and whose failure
share is published and gates nothing.

Red-cell readings (declared before any run).  The record is ``gated``: every median and
upper-quartile risk and difference of every gated cell is a merge gate under the primary rule on
the shipped (t) interval.  A red primary row is read as ``guide/studies.md`` says: a finite-sample
red only when its SE-ratio interval contains 1, its coverage is consistent with 0.95 and the
diagnosis finds no defect; any other red row is a defect suspect, diagnosed, fixed and rerun under
a fresh declaration.  The ship rule's clauses are the benefit against the comparator, the benefit
against the shipped normal reference at the first quartile, the t beating the placebo, no harm row
and no excess harm at the later rows.  A control that fails voids the run: the coverage control
(the t at 0.70 times the standard error) passing the calibration rule at either of its rows, or
the harm-row control (the t widened at ``HARM_ROW``) not firing the harm-row clause.  The placebo
failing the benefit clause, the global 1.10 factor firing the later-row clause, the placebo within
cell and time, and the per-quartile comparator are reported and decide nothing.  The share floor
falls to 0.25 only if every gated first-quartile risk and difference passes the calibration rule
(``share-floor.csv``); otherwise it stays at 0.40.  No cell is re-sized, re-drawn or downgraded
after a verdict is seen; a replication that raises is never redrawn.

Changes from plan-a2 rev 5, declared before any run (plan-a2 rev 6 records them):

* the placebo permutes the t within each cell, "the t beats the placebo" is a clause of the rule
  and "the placebo fails the benefit clause" is reported, because random widths cover a little
  closer to 0.95 than one constant width (Jensen) and a shuffled candidate passes the comparator
  clause;
* the global 1.10 reading is reported, not a control;
* the harm clauses on ratios and restricted means sit in the functionals rule;
* W1's cause-1 shift is 1.8 below the base (not 2.4) and W4 reads its own law, 1.0 below the base,
  at 500 units, so every arm and cause expects at least seven observed events by the first quartile
  (the rev 5 laws lost about 2.5% of fits to an arm without an early event);
* the clauses that need a gain above 0 read the debiased mean squared deviation :math:`D` by its
  point and bootstrap standard error, and the harm margins keep :math:`E`: :math:`E` of a row at
  0.95 is about the size of the gains tested and changes with the count, :math:`D` does not;
* the count is the smallest multiple of 400 from 1,200 to the cap at which the rule passes jointly
  with probability 0.90 (by two Monte Carlo standard errors) at each clause's declared gain, from
  the fits that chose the candidate, read on pseudo-runs of the count resampled from the pilot;
  the controls reach 0.975; the share-floor family passes with 0.95; and the shared primary rule
  is met; the gain clauses on :math:`E` are reported;
* the coverage control shrinks the standard error to 0.70 (not 0.85, at which a correct t's
  shrunken coverage sits within the pilot's noise of the clause's edge) and reads W1 at control
  cause 1, the sparse arm under the new law (not treated cause 1); the harm control's row is the
  gated later row whose shipped pilot coverage is nearest 0.95 (not the highest);
* the skew-widened t of plan-a2 4.1 is dropped: the curve's t on the shipped scale is the only
  candidate.

Changes after the pilot, before any primary fit (plan-a2 4.6 records them; post-pilot design review
``rows/X6/design-review-a2-3.md``):

* the failure check reads the allowance at the count it checks (60 of 6,000 under the 0.01 bound),
  not the record's pending count of 0, which refused every cell; at the declared count the two
  agree;
* the harm-row clause's pass in the sizing is read jointly on the rule's pseudo-runs at the pilot's
  coverages, not as a union bound over the 72 rows each at its 90% upper coverage.  Three rows
  (W2 control cause 2 at 0.12 and 0.36, W4 treated cause 1 at 0.63) have pilot t coverage 0.978 to
  0.980, whose upper bounds lie in the harm region, so every reading that holds rows at their
  upper bounds falls with the count (the union bound 0 at 6,000; one row at a time 0.29;
  posterior predictive 0.71): they measure the chance of catching a real harm, which no count
  lifts, not the power to ship a good t.  Each row at min(upper bound, 0.98) gives 0.985 and
  ``ships`` 0.924 at 6,000, the plug-in 0.931; 5,600 fails either way, so the count is 6,000
  (both the shared primary rule's floor and the joint power bind there).

Outlook from the pilot, stated before the run: at the pilot's own first-quartile gain over the
shipped interval (about 4e-5 in :math:`D`, against the declared 1.3e-4), ``benefit_shipped``
passes with probability about 0.26 at 6,000, and a harm row fires with probability up to about
0.29, so the t may well not ship.  The run's 99% half-width on that gain is about 5e-5, so it
tells the selection fits' gain from the pilot's: a no-ship is an informative result.
"""

import sys
from collections.abc import Sequence
from pathlib import Path

from tests.canonical.primary_shards import PrimaryShards
from tests.studies import (
    continuous_survival_early_interval,
    continuous_survival_early_interval_pilot,
    continuous_survival_early_interval_properties,
)


def pilot_refusals() -> list[str]:
    """What the committed pilot says the declaration must change, or that it is missing."""
    study = continuous_survival_early_interval
    pilot = continuous_survival_early_interval_pilot
    rows = pilot.read()
    if rows.empty:
        return [f"{pilot.OUTPUT.name} is not committed; run the pilot first"]
    long = pilot.long_rows(rows)
    out = []
    factor = pilot.comparator_factor(long)
    if study.COMPARATOR_FACTOR is None or abs(factor - study.COMPARATOR_FACTOR) > 1e-12:
        out.append(f"the pilot sets COMPARATOR_FACTOR = {factor!r}")
    control = pilot.harm_control(long)
    if control["row"] != study.HARM_ROW:
        out.append(f"the pilot sets HARM_ROW = {control['row']!r}")
    if study.HARM_FACTOR is None or abs(control["factor"] - study.HARM_FACTOR) > 1e-12:
        out.append(f"the pilot sets HARM_FACTOR = {control['factor']!r}")
    count, functionals_ok, ladder = pilot.primary_count(long)
    if not count:
        out.append(f"no count up to the cap meets {ladder.attrs['binding']}; stop")
    elif count != study.PRIMARY_REPLICATES:
        out.append(
            f"the pilot sets {count} primary replicates and the record declares "
            f"{study.PRIMARY_REPLICATES}"
        )
    if functionals_ok != study.FUNCTIONAL_POWER_OK:
        out.append(f"the pilot sets FUNCTIONAL_POWER_OK = {functionals_ok}")
    if count:
        out.extend(pilot.failure_refusals(rows, count))
    return out


def refuse_undeclared(argv: Sequence[str]) -> None:
    """Refuse a declared run until the committed pilot agrees with the declaration."""
    if any(argument.startswith("--replicates") for argument in argv):
        return  # a smoke run
    reasons = pilot_refusals()
    if reasons:
        raise SystemExit("refused: " + "; ".join(reasons))


#: The sharded declared run (:mod:`tests.canonical.primary_shards`).
RUN = PrimaryShards(
    continuous_survival_early_interval,
    continuous_survival_early_interval_properties,
    Path(__file__).resolve().parent,
    refuse_undeclared,
)


if __name__ == "__main__":
    RUN.main(sys.argv[1:])
