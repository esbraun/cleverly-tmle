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

Red-cell reading (declared before any run; X80 plan rev 5 section 5).  The 17 gated rows are
the 8 ``hazard_trim_point`` positives, the 4 ``hazard_trim_necessity`` controls (``*_trimmed``),
the 4 ``hazard_trim_necessity`` positives (``*_untrimmed``) and the primary truth row
(``cleverly/LH/risk_regimen[always @ t=3]``, the per-horizon in-sample fit trimmed at 0.95 with
the correct hazards, always-treat, on its own seed stream), which gates on its bias leg alone.
Each control's verdict also reads its exact limit (the control-limit check below).  A red
gated row is diagnosed with three checks, and the outcome decides what follows.

* Control-limit check (part of each control's verdict).  A control passes only if it is
  discriminated (``bias_discriminated``) and the 99% interval of its errors about its exact
  limit (the truth plus ``exact_bias``) lies inside the positives' margin, 0.25 of its own SD:
  the positives' equivalence instrument, about the limit instead of zero
  (:data:`tests.studies.option_ratio_trim_hazard_properties.CONTROL_TARGETS`,
  :func:`~tests.studies.evidence.property_verdicts.alternative_target_verdicts`, the
  ``alternative_bias_*`` columns).  The margin rule alone passes a control on any large bias of
  either sign, so a broken trim that moved the estimate the wrong way would pass it.
  ``summarize_properties`` ANDs the check into the control's ``passed``, and the module's
  ``PROPERTY_RULES`` declares it as the clause ``limit equivalent``, so a control off its limit
  publishes red and :func:`tests.studies.mtp_study_tools.gating_findings` reports it.  The
  equivalence carries the sign, since every control's limit lies at least 1.5 SDs from zero; the
  design test also reads the sign from the committed table.  At R = 1,200 a control on its limit
  passes with probability ``1 - 1.2e-9``, and 0.90 up to an offset of 0.139 SD, as a positive
  does.  It catches a wrong sign (6.1 SDs off: pass probability 0) and a wrong magnitude of
  0.3 SD (``8e-6``).  Unlike a test in Monte Carlo SEs, it loosens as R rises.
* D1, exact limit.  :func:`tests.studies._option_trim_hazard_law.limit_fit` at the red row's
  algorithm, regimen and quantile, with the correct hazards (a positive or the primary) or the
  W-blind hazards (a control), reproduces the row's declared limit (``EXACT_BIAS``; zero for
  the primary) at :data:`D1_TOLERANCE`: ``1e-8`` per horizon, ``2e-7`` in one step, whose value
  is fixed to the walk's step size; and the hand-construction checks 3, 3b, 4 and 7
  (``tests/unit/test_longitudinal_ratio_trim_hazard.py``) and the witness
  (``tests/unit/test_option_ratio_trim_hazard_witness.py``) are green at the run's commit.  A
  failure is a defect.
* D2, scaling.  :data:`D2_DRAWS` fresh-seed draws of the red row's fit at :data:`D2_N`
  (``4n``).  A positive is red at R = 1,200 once its standardized bias ``|b|`` exceeds 0.1756.
  A finite-sample bias of order ``1/n`` halves in SD units at ``4n``; a nonzero limit doubles;
  a chance red (a true bias near zero) reads near zero.  With ``s = sign(b)`` and the 99%
  interval of ``s`` times the standardized bias at ``4n``, D2 reads one of four outcomes:
  *shrinking* when the interval lies below ``|b|`` and contains ``|b| / 2``; *no bias at 4n*
  when it contains zero and lies below ``|b| / 2``; *not shrinking* when it lies above ``|b|``;
  and *inconclusive* otherwise.  At 2,400 draws and the smallest red value, a pure ``1/n`` bias
  reads shrinking with probability 0.95 and no bias at 4n with probability 0.005; a chance red
  reads no bias at 4n with probability 0.95 and shrinking with probability 0.04; and a nonzero
  limit reads shrinking with probability about ``2.5e-29`` (the design test recomputes each).
  For a red control, ``b`` is its offset from its limit, ``(bias - exact_bias) / SD``, read at
  the run and at ``4n`` alike (the limit is the same in outcome units at both sizes); its
  smallest red offset is the positives' 0.1756.  D2 is a diagnosis: no reading of it moves a row
  from red or ends in an owner row.
* D3, paired.  On :data:`D3_DRAWS` fresh draws at n, the red row's fit beside the other
  algorithm and the untrimmed correct fit of the same draws.  If the untrimmed correct fit is
  also off, the fault is outside the trim (engine or study code); if only one algorithm is off
  and its paired difference from the other excludes zero at 99%, that algorithm's trimmed walk
  is inspected first.  D3 locates; it does not decide.

The outcomes.  Every gated row is a bias row, so under ``guide/studies.md`` ("Red cells") no red
row of this study is a finite-sample red: that reading is for calibration rows, and
:func:`tests.studies.mtp_study_tools.gating_findings` reports a red property row here as a
defect suspect whatever its owner.  The primary truth row could pass that gate's finite-sample
branch only with an SE ratio near one, which its plug-in diagnostic does not have (about 0.38),
and this reading does not use the branch.  No row of this study has an owner row, which the
design test asserts.

* A defect (D1 fails, or the inspection D3 directs finds one) is fixed in this row with a
  witness that fails before the fix, and the affected row is rerun under a fresh declaration
  that records the change.  It never ends as an owner row.
* Every other red gated row, a control included, whatever D2 reads, is a defect suspect and
  ends this way: the composition leaves ``G65`` and reads experimental, and the row returns to
  plan review with the D1 to D3 readings.  A red control with D1 green means the fit did not
  reach its limit.  D2's outcome goes to plan review as the diagnosis: *no bias at 4n* points
  at a chance red (the designed chance of any red gated row is about ``1e-4`` at 0.05 SD),
  *shrinking* at a finite-sample bias, *not shrinking* at a limit the plan does not account for.
  A rerun follows ``guide/studies.md`` ("Red cells"): at most the affected row, and only when
  the diagnosis points at a code defect, so no D2 reading alone buys one.  It never ends as an
  owner row.
* Every ``hazard_trim_reported`` row is published beside its exact limit and turns no cell red.
* No replicate count, law, learner, margin, tolerance or seed moves after a verdict is seen.  No
  rerun buys a pass.

Published diagnostics.  A trimmed fit's plug-in SE is its trimmed influence curve's, which
understates the sampling SD: on a 100-draw probe of the primary's fit the ratio was 0.38, so
the primary's published plug-in SE ratio reads about 0.4 and its plug-in coverage about 0.55.
They gate nothing, and the method-evidence page states them beside the values so that they do
not read as an interval failure.

Trim.  The gated cells are trimmed at 0.95.  The W-blind always-treat control's exact limit is
-0.0428.  Before the pilot its SD is bracketed by the trimmed influence curve (a gap of 5.5 SDs)
and the untrimmed efficient curve (1.8 SDs) at n = 2,000; a 100-draw probe measured a sampling
SD of 0.0135, a gap of about 3.2 SDs, and the pilot's sampling SD replaces all three.  At 0.99
the limit is -0.0148, 0.96 SDs of the trimmed curve, under the 1.5 SD floor, so 0.99 is
reported only.  The trim binds by construction: at 0.95 it moves half of always-treat's node-1
entries.  On law ``LH`` it binds at node 1 only: a later factor ``1 / c`` is at most 1.0821,
below every threshold, so no cell reads a later node's share.  The cap of a later-node factor
is covered by the fast-tier held-law hand check,
``tests/unit/test_longitudinal_ratio_trim_hazard.py::TestTheHandConstruction::``
``test_the_held_weights_equal_the_hand_construction``, whose threshold lies below one and caps
every later factor, and by its ``node_one_only`` mutation control.

Sizes.  Every cell runs R = 1,200 replications on one draw stream, so every fit of a replicate
reads the same sample, and the primary phase runs 1,200.  R is the smallest multiple of 200, at
least the primaries floor of 1,000, at which, with the 1,000-draw pilot: (i) the 17 gated
equivalence checks pass together with probability at least 0.95 under the pooled reading of
:func:`tests.studies.repeated_sizing.property_bias_replicates` (the 12 property positives and
the primary at their pilot biases, and the 4 control-limit checks at the controls' pilot offsets
from their limits, which form a group of their own); (ii) each of the 17 passes with
probability at least 0.90; (iii) each control is discriminated with probability above 0.9999;
and (iv) the 4 control-limit checks pass together with probability at least 0.95 at their pilot
offsets.  At the planning value of 0.05 SD for every bias and offset the rule gives 1,200 (the
point family's 9 checks need it), so the floor does not bind.  The study has 57 property cells
(16 point and necessity cells, 32 reported estimate cells and 9 node-1 share cells).  The chance
of at least one red gated row, over the 17 equivalence checks and the 4 discriminations, taken
as independent, is about ``1.1e-4`` at 0.05 SD and 0.0078 at 0.08 SD (0.0015 and 0.043 at
R = 1,000).

The pre-read (declared before the pilot).  Each positive's pilot bias and each control's pilot
offset must lie within 0.12 SD, and the rule's R at the pilot values must be the declared R,
raised if the rule asks.  The joint floor of the controls is (iv), not 0.90 each.  Below the
ceiling the rule only raises R, which loosens every equivalence check.  It is met by R = 4,600
when every bias and offset is 0.12 SD.  A spread between cells inside the ceiling can need more,
or leave the rule with no count up to 50,000: the pooled reading shares one heterogeneity bound
across its groups, and under correlation one a spread between cells is not pilot noise.  So the
rule's count is capped at ``R_MAX`` = 4,600.  A bias or offset above the ceiling, a rule count
above ``R_MAX``, or no count, is a finding before the run: it takes the end of a red gated row
(the D1 to D3 diagnosis, and the row returns to plan review) without a run, and neither R nor a
tolerance moves to pass it.

Budget.  Measured on a 2-replicate smoke on the 4-vCPU cloud machine: the 16 fits of one
replicate take 6.8 CPU-seconds, so the property phase is about 2.3 CPU-hours at R = 1,200 and the
primary about 0.1, about 2.4 CPU-hours in all, or under an hour on four cores with the harness.
"""

from pathlib import Path

from tests.canonical.declared_run import run
from tests.studies import _option_trim_hazard_law as law
from tests.studies import canonical_option_ratio_trim_hazard, option_ratio_trim_hazard_properties

#: The pre-read's cap on the pilot rule's count: a count above it, or none, is a finding
#: before the run.
R_MAX = 4_600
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
