"""Regenerate the continuous-survival-early-interval evidence (X6 (a2)) under the declared run form.

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs`` and ``--fresh``, and nothing else (:mod:`tests.canonical.declared_run`).
The record has no comparator, so the run starts no container.  The laws, cells, learners, sizes,
rules and controls are those of :mod:`tests.studies.continuous_survival_early_interval` and its
readings module, declared from X6 plan-a2 rev 5, section 4, and checked by
``tests/unit/test_continuous_survival_early_interval_design.py``.

Merge condition.  PR A2 merges only after this study's committed readings pass the ship rule
(``ship-rule.csv``: ``ships`` true and ``instrument_ok`` true).  If the rule fails, the t does
not ship: ``CURVE_T_RISKS`` goes to false, ``ContinuousSurvivalResult`` keeps the normal
reference, and the record moves to ``reporting``.  ``CURVE_T_RISKS`` equals the committed
``ships`` verdict and ``CURVE_T_FUNCTIONALS`` the committed ``functionals`` verdict; the design
test ties both once the readings are committed.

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
(the t at 0.85 times the standard error) passing the calibration rule at either of its rows, or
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
"""

import sys
from pathlib import Path

from tests.canonical.declared_run import run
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


def refuse_undeclared() -> None:
    """Refuse a declared run until the committed pilot agrees with the declaration."""
    if any(argument.startswith("--replicates") for argument in sys.argv[1:]):
        return  # a smoke run
    reasons = pilot_refusals()
    if reasons:
        raise SystemExit("refused: " + "; ".join(reasons))


if __name__ == "__main__":
    refuse_undeclared()
    run(
        continuous_survival_early_interval,
        continuous_survival_early_interval_properties,
        here=Path(__file__).resolve().parent,
    )
