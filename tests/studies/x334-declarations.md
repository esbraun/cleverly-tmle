# Interval studies under the several-decision flag

These three gated declarations replace invalidated runs. The original records,
artifacts, margins and module hashes still describe the historical runs. The
new records in `x334_fits.RECORDS` feed `x334_driver`. Registration waits for
fresh data and review. There is no new support claim in this declaration.

## Correlated contrast interval

The run at d68f6ab2 passed its primary checks and 15 property cells under
revision 15. It measured an interval that has changed. Repeat those laws
and add the two flag laws below. Use 4,000 independent fits per cell,
including a separate primary stream for the rare upward tilt, except for
20,000 fits at `thin_tilt`. Its 4,000 subjects per fit stay fixed. Coverage
was .9738 on 10,000 pilots and .9698 on the earlier 4,000. At 4,000 the
.98 ceiling would pass only about half to two thirds of the time. The larger
sample resolves that difference while a true .980 still fails at least
99.5% of the time. Both paired limits and both tails stay fixed. The seed roots
are 33419501 and 33419502. The exact old laws, truths, fitted nuisance
models and row counts come from `correlated_contrast_interval`. Use its
own fit methods and retain its MOVER, Wald and skew-sign controls.
No known comparator provides this interval on a TMLE influence curve.

| Cells | Subjects per fit | Required readings |
| --- | ---: | --- |
| primary, rare_tilt | 4,000 | coverage and tails. MOVER fails below at rare_tilt |
| rare_tilt_down | 20,000 | coverage and tails. MOVER fails above |
| small_tilt | 1,000 | coverage and tails. Mean MOVER length over mean reported length exceeds 1.5 |
| thin_tilt | 4,000 | coverage and tails. Paired excess upper misses for Wald and reversed sign |
| static_pair, subset_pair | 2,000 and 1,000 | coverage and tails |
| hidden_side, empty_side, graded_pair, two_parts, tied_parts | 6,000 | floor only. Nothing added fails. At hidden_side mean per-fit length ratio at most 1.5 |
| low_correlation | 4,000 | floor only. Nothing added and MOVER both fail |
| two_ways | 2,000 | coverage and tails. Mean per-fit length ratio at most 1.03 |
| policy_pair | 3,000 | first row coverage and tails, print reported, length 1.10, unflagged, parts |
| none_hidden | 3,000 | first row coverage and tails, print reported, length 1.25, unflagged, parts. Upper share flagged at most .45 |
| half_hidden | 3,000 | first row fails the floor, reported passes, unflagged, parts |
| two_stochastic | 3,000 | first row and plain squares with one sum fail the floor, reported passes, parts. No conditional test |

At half_hidden the trial chances are (.3,.2) and policies (.3,.3) and
(.7,.5), with ordered risks (.007,.004,.001,.006). At none_hidden the
three chances are .7, the policies (.7,.6,.9) and (.3,.7,.4), and risks
(.005,.164,.004,.018,.001,.031,.039,.03). The first node varies slowest.
Use the correctly specified interactions and constant propensity learner
in `x334_fits` with in-sample LTMLE. All four multi-decision contrasts have
an independent reason for experimental status.

For one decision use the shipped rule, including its added variance. For
several decisions the first row removes T. Coverage has a two-sided 99%
Clopper–Pearson interval within [.92,.98] except where only the lower floor
applies. Each tail lower end must be at most .040. A failing MOVER tail
exceeds .040 by its lower end. Paired bootstrap 99% lower ends must exceed
.015 for Wald and .010 for reversed sign at thin_tilt. A missing interval
misses both tails and coverage, counts as covered in a negative coverage
control and contributes zero paired gain. A surviving control outside
the skew rule invalidates the reading. A failed fit has no conditional label.

## Hazard time varying multinode

With complete data on all 800 fits, the control at the smallest rung of
`hazard-time-varying-multinode` cannot fail its registered gate, so we read it
as information and not as evidence.

The old run is invalidated. Under revision 15 the rule, policy and cross-fitted
policy calibration contrasts gave SE over SD of 1.44, 1.27 and 1.24 on the
200-draw probe against 1.07. The first two primary factors were 1.41 and 1.30
against 1.20. The flag changes those SEs again. On the new diagnostics the
reported ratios were 1.372, 1.244 and 1.215, still above 1.07. Calibration,
the primary SE screen, upper coverage bounds for pointwise intervals and
bands, efficiency and the SE slope now bind the version without T. Reported
intervals can be too long on average. Their length is not claimed calibrated.

Use seeds 33419503 and 33419504, the existing learners, laws, margins,
sample sizes and fit-set counts. At 15,600 draws read all rows on
multinode_rule, multinode_policy and crossfit_policy with respective length
limits 1.50, 1.35 and 1.40. Read the original simultaneous band and pointwise
control without T. Rebuild using the same family and multiplier stream.
The shipped band must clear the floor overall and among at least 2,000
supported bands. At 2,400 primary draws require the reported floor on rule
and policy against never at visit three and print the other supplementary
readings. The remaining primary contrasts, wrong-model cells and ladder use
the first row and print flag shares. Keep power, targeting, shrinkage and
noise controls and the reporting-only iterated differences.

At 2,000 subjects the static contrast covers about .942. The rung claims only
a .90 floor (742 of 800). Keep the unlucky .9205 ladder pilot and .9315
both-correct pilot in the pool. At 8,000 one of 2,800 attempts raised
`HeldCellError`. Count a refusal as a miss. Compute the spread and mean SE
on survivors and fail a rung with no survivors. The design uses the study's
bias and SE fills and bounds the slope for every S6 fill and the complete
cases by taking the extreme weighted log contributions on each inner draw.
The registered reader runs `property_failures.property_accounting`.

## MTP policy variance

The old run is invalidated. Under revision 15 pricing at five decisions
had factors of 1.30 and 1.29 relative to the option before adding T,
above the estimated turning factor of 1.15. The flag changes the reported
SEs again. Their pilot ratios to SD of 1.388 and 1.361 still exceed 1.07
and put the old 1.25 lower-end criterion at risk. The SE clause, nominal
coverage clause and controls now read the option normal interval without T.
These checks no longer constrain the reported interval. It can be too long
on average.

Run the entire study. The changed rows preclude a targeted rerun. Price the
estimated 264 core-hours against the monthly cap before launch.
Use seeds 33419505 and 33419506. Retain all eight primary fit sets and
21 property fit sets, their laws, learners, budgets, margins and roles.
Keep the curve-only Wald reading distinct from both the option normal
interval and the shipped asymmetric interval. The option's ratio lower
end must be in [.93,1.25]. At tau5 its coverage upper end reaches .95 and
the Wald control upper end stays below .95. Retain the original .60 floor,
1.40 inflation and .70 shrinkage multipliers where declared, and .65 for
the primary twin coverage control. Derived controls use the option without T.
The boundary Wald RMS reading remains diagnostic.

Read all supplementary rows at pricing_sdr_tau5 and pricing_ltmle_tau5
(6,000 draws each, limit 1.35) and boundaries_ltmle_p4 and boundaries_sdr_p4
(3,600 draws each, limit 1.10) on the ate option. Pricing LTMLE has another
experimental reason because its submodel differs from G39.ltmle.tau5. Read
unflagged there and license no label. At tau2 and policy_calibration print
the share flagged and keep the three intervals separate without adding a
conditional gate.

## Shared readings and decisions

Each new group uses its own labelled stream under the recorded root. The
replicate number plus one occupies the high word of each sample seed.
The low word is the repository stream seed of sample, family, label and
zero-based replicate. Primary sampling uses the first root and properties
use the second. Diagnostic seeds occupy the low word alone. Outputs of
one fit, including all pointwise and band readings, stay paired.

* `__reported` uses all fits and requires a 99% exact lower bound of .92.
  Print the implied floor when a positive first row already enforces .92.
* `__length` uses the upper end of the two-sided 99% Student interval for
  the mean of finite paired SE ratios. A single surviving pair cannot pass.
* `__supported` and `__unflagged` each need 2,000 qualifying fits and
  a 99% exact lower end of .92. Only a supplied interval qualifies.
* `__parts` checks the first 200 positions. Independent cuts, cancellation
  credit, within-node variance and across-node standard deviations,
  the threshold, applied amount, label, reason, SE and two limits must
  agree to relative tolerance 1e-8 for numbers and exactly otherwise.
  For a single decision check the addition without a flag decision.
* Print losses, flag share, the supported SE over SD and RMSE, mean shift
  in SDs, supported misses by side, and both coverages on flagged fits.
  Keep the old readings on reported intervals beside the new readings.
  Diagnoses never offset a failing gate.

A zero or shrunken SE breaks lower calibration, coverage or conditional
coverage. An inflated SE breaks upper calibration, coverage, length or
power. An asymmetric shift breaks the tail it moves away from. A biased
point estimate breaks equivalence. An inert estimator fails the wrong-model
and displacement controls. Artificial noise breaks efficiency. A constant
SE across sizes fails the SE slope and a fixed empirical spread fails the
spread slope. A pointwise critical value in place of the simultaneous one
breaks joint coverage. Selecting the best-covered fits by their errors
can hide misses from the overall row and breaks the complementary
conditional reading. Omitting the flag, using a wrong reason or always
applying T breaks parts. A reach multiplied by 1.25 at none_hidden breaks
the flag share and at hidden_side breaks length. A 1.5 multiplier breaks
two_ways length. Ignoring cancellation breaks two_stochastic. Omitting
the prediction ordering breaks tied_parts. An implementation that reverses
the paired arms or inflates the negative controls' coverage fails the
corresponding negative gates.

Use the fixed 2,000 whole-fit resamples in `x334_design`, aligned across
all readings from each fit set. Use 10,000 inner draws for the repository
percentile statistics. The new correlated study must clear .90 jointly. For the two reruns print the
joint chance and return any individual gate below .90 to review. The rerun
sizes stay fixed. Never change the seeds, laws, margins, counts or
gates in response. A missing conditional pilot keeps the joint result open.
The pilot records do not contain the fitted nuisance arrays. The design
checks the retained variance and flag identities, conditional on the
independent deterministic parts implementation passing. The registered
reader must independently recalculate the parts from actual fitted records.

On a red registered result first diagnose losses, bias, SE over SD and
each tail on those draws. A confirmed policy_pair or static_pair shortfall
alone moves the affected route to experimental. Other correlated failures
stop the merge and require a new plan. Any required red in either repeated
study stops the merge and goes back to the plan owner. No retries for a
different verdict.

## Design samples

Resample fits by seed within law, learner, size and estimand. Keep paired
arms, controls and band members together. Where an archive stores fewer
estimands, use its fits only for the readings it contains. The reported,
flag, label and parts readings for the reruns use only the dedicated pilots.

| Reading | Sources in order |
| --- | --- |
| Correlated primary and rare tilt | 1,000 primary, 1,000 rare and 9,000 extension on the same law, with separate resampling streams |
| Thin tilt | 1,000 plus 9,000 extension |
| Other correlated cells | 1,000 per cell |
| Hazard primary | 2,400 committed, 8,000 historical calibration, 200 historical comparison and 1,000 flag pilot per member, plus matching sources below |
| Hazard calibration | 15,600 committed, 8,000 historical pilot and 1,000 flag pilot per fit type, including one committed cross-fit loss. The in-sample pilot is the primary pilot |
| Hazard in-sample contrast and policy at 2,000 | Also 1,200 both-correct, 800 ladder and 800 diagnostic hazard fits committed, 200 plus 1,800 each for both-correct and ladder, plus 2,000 review fits when supplied. Rule adds only the both-correct sources |
| Hazard bands | 15,600 committed, 8,000 historical and 1,000 flag pilot for the original band and pointwise control |
| Hazard other robustness | 1,200 committed each except outcome-correct 2,800. Add 800 historical and 200 current pilots each and extensions of 1,800 for mechanism and continuation, 1,267 plus 185 overrun for both wrong, 10 each for outcome-correct and its untargeted stream |
| Hazard ladder at 1,000 and 8,000 | 800 committed, 200 pilots and 10 or 1,800 extension respectively |
| Hazard supplementary | 1,000 multinode and 1,000 crossfit |
| MTP primary | 1,800 committed per twin, 400 historical pilot except pricing LTMLE tau3 with 3,000, plus 2 and 20 timing fits. Large twins also use the 400 committed and 22 timing curve readings from the matching tail option |
| MTP calibration | Registered counts per set, 2,000 historical pilot per interval twin or 400 per policy calibration, plus 2 and 20 timing fits. Large twins also use the 400 committed and 22 timing curve readings from the matching tail option |
| MTP option | 6,000 committed per tau5, 3,600 per tau2 or boundary. Historical pilot 400 except tau2 LTMLE with 2,000. Add 2 timing fits and 20 extension except boundaries with no extension, plus the dedicated pilots below |
| MTP supplementary | 1,000 each pricing LTMLE and SDR at tau5, 373 boundary LTMLE and 1,000 boundary SDR at p4 |

The review reports .9440 coverage on 2,000 fresh fits. Its fit file is missing
from the available revision, so the hazard projection is provisional. An
aggregate coverage cannot supply paired errors, SEs and controls.

On the available fits, 2,000 outer draws gave joint chances of .9985 for
correlated contrast, .9540 for hazard and .9930 for MTP. The lowest
individual gates were .9985 for the thin ceiling, .9680 for the static
contrast at 2,000 and .9970 for the pricing LTMLE five-decision primary
contrast. Each study's CSV in `rows/X334/evidence/designs-d3/` gives all
gates. These projections assume the independent parts implementation passes.
They do not establish a registered verdict.

## Execution after review

Use the repository environment with src and the checkout root on PYTHONPATH.
The design test reads X334_PILOTS pointing to the diagnostic Parquet tables
and optionally X334_DESIGN_CACHE pointing to dedicated scratch for this
revision. Build the design directory with `rows/X334/evidence/designs-d3/pools.py` in
the plans repository. Supply the original pilots, extension files and
`fresh.parquet` together. The per-source ledger is `fits.csv` beside the script.
The script uses `verified.csv` to separate the option SE from the reported
SE in timing samples. Keep the pilot key counts below even for a short file.
The roots 33419291 and 33419791 are spent. The six new study roots remain unused. Use a fresh cache if inputs
or analysis change. A smoke accepts an optional repeated --cell family-label
and runs two diagnostic keys per selected group. The driver writes to an
external directory. Never mix smoke, registered or different versions'
checkpoints. Keep the output of each shard until collection has succeeded.

```sh
python -m pytest -qs tests/unit/test_x334_design.py
python -m tests.studies.x334_driver "$slug" "$output" --smoke
```

The plan owner must resolve low projections and open evidence first. From
the reviewed, clean revision, use `--shard j` with zero-based j and the
same output argument. There are 8, 32 and 128 shards respectively. Use
one process per shard unless measured memory permits more. Each shard
owns replicate numbers congruent to j modulo its shard count for all
cells. Repeat the command after an interruption. Combine the disjoint
shard directories under the slug and use `--collect` on the same revision.
The collector verifies manifests and key sets, writes the readings and
returns a failing status on a red gate. These are pre-registration outputs.
Never copy them into a registered directory without the registration review.
