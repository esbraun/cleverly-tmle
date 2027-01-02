# Replicate weights

`replicates=` (`cleverly.ReplicateDesign`) declares the replicate weight columns $w_r$,
$r=1,\dots,R$, that a survey agency publishes beside the full-sample weight $w$. An in-sample
point estimate is unchanged. A cross-fitted fit with `strata=` draws its folds as whole PSUs dealt
within strata, $V=\min(n_\text{folds},\min_h n_h)$ (2 for BRR), so its point estimate is that
split's, and the summary states the fold count when it falls.

Only the variance, the interval, the p-value and the bands come from the replicate columns. This
page states what that interval estimates, what it rests on, and when to choose each of the two
variances. [Inference](inference.md#replicate-weights) gives the operator,
the constants of each type and the design degrees of freedom.
[Replicate-weight designs](../user-guide/data-design.md#replicate-weight-designs) shows a
declaration.

For a [DR-TMLE projection with known probabilities](conditional-effects.md#the-dr-tmle-projection),
the point and the influence curve include the same correction. The check on the curve mean
therefore uses the residual of the ordinary outcome score.

## The estimand

The estimand stays $\Psi_w(P)=\Psi(P_w)$, with $dP_w=w\,dP/E_P[w]$, as for
[observation weights](../user-guide/data-design.md#observation-weights-are-not-estimand-weights).
With known inclusion probabilities and $w=1/\pi$, $P_w$ is the population law and $\Psi(P_w)$ is
the super-population parameter of Karim (2026, Section 2). Replicate weights add no
identification. They change only what the interval's variance is a variance of.

The interval is for the super-population parameter $\Psi(P_w)$. The primary sampling unit (PSU)
is the independent unit, and the first stage is treated as drawn with replacement. That is the
model of Krewski and Rao (1981) and of Karim (2026), with asymptotics in the number of PSUs and a
vanishing first-stage sampling fraction. No finite-population correction is applied. For a
first stage drawn without replacement at a fraction that is not small, the interval is
conservative for the finite-population parameter (Rao 1994, p. 36). `fpc=` is refused
([scope and refusals](scope-and-refusals.md)).

## The two variances

| | `replicate_variance="linearized"` (default) | `replicate_variance="refit"` |
| --- | --- | --- |
| what it computes | each replicate column applied to each row's contribution $\mathrm{IC}_i$ to the estimate, $t_r=\frac1n\sum_im_{ri}\mathrm{IC}_i$ with $m_{ri}=w_{ri}/w_i$ | the whole in-sample `TMLE` refitted once per column on the weights $m_rw$, under the same seed |
| what it reads | the estimate's influence curve, built from the fitted nuisances | the stacked estimating equations of the nuisance GLMs, the targeting steps and the plug-in means |
| fits | one | $R+1$ |
| reaches | every TMLE-family target, contrast, band and sensitivity reader that reads the influence curve, on point treatments and on `LTMLE`, `SDR` and `IPSI` | in-sample `TMLE` with GLM learners or a declared mechanism, at a design df of at least `REPLICATE_DF_FLOOR` (15); in-sample `LTMLE` with parametric roles, with no df floor ([longitudinal fits](#longitudinal-and-survival-fits)) |

For a linear statistic and a mean-zero curve, BRR with a fully balanced Hadamard, Fay at any
$\rho$ and JKn give exactly the with-replacement stratified variance over PSU totals, and JK1
gives the unstratified one (Krewski and Rao 1981, p. 1013; Kolenikov 2010, Section 3.4; Judkins
1990, Section 2; Rao 1994, Result 1).
The linearized variance applies that identity to the estimate's curve. On the cross-fitted curve
it equals Karim's eq. (3).

The refit variance is the replicate of the full estimator, whose
leading term is the stack's influence curve with every nuisance-estimation term. Its remainder is
relative $J^{-1}$ for the delete-one-PSU types and $J^{-1/2}$ for the half-sample types, with $J$
the number of PSUs. This is the one-step expansion of the
[cluster jackknife](inference.md#cluster-jackknife) with replicate weights in place of deletion.

On an inverse-propensity estimate, both routes take only the cap on the degrees of freedom of
the [arm leverage](inference.md#arm-leverage-correction) correction, not its factor, and an
estimate below the arm floor keeps its interval under the `sparse_arm_plugin` label. The refit
already reads the leverage. The linearized variance reads a Student $t$ at the design's degrees of
freedom, and in the replicate-weight study it was calibrated without the factor, which widened its
intervals by 12% to 29%.

A coefficient of a projection or a working model differs from an arm mean. Its linearized curve
carries a [correction matched to the replicate design](inference.md#leverage-of-a-projection-coefficient).
The linear step matches the design's working variance on the estimable range. A single
weight then limits excess variance across contrasts, without matching a second time.
A refit keeps its own estimates and the original estimating curve. Its linearized diagnostic
uses the final corrected curve.

Under both variances the interval of a coefficient, contrast or
curve point reads the smaller of the design's degrees of freedom and those of the units that decide it.
Fewer than 3 such units withhold that estimate alone.

A refit counts as failed for a coefficient when it
has an empty cell that the coefficient reads, because its value is then an extrapolation. A
point-treatment refit whose rows do not
[identify the working model](msm-projections.md#rows-that-identify-a-point-treatment-model) fails for
every coefficient. A refit whose
own variance alone cannot be read still counts, because the refit variance reads only its value.

### When to choose the refit

When every nuisance is consistent, the stack's curve and the efficient curve agree in their
linear term, so the two variances agree to first order (Kolenikov 2010, Section 3). When a
parametric nuisance model is misspecified, the stack's curve carries a nuisance-estimation term
that the efficient curve omits. The refit then estimates the estimator's actual variance and the
linearized variance does not. Choose `"refit"` for an in-sample fit with regression-model
learners whose model may be wrong. An outcome model past the
[in-sample width limit](inference.md#width-of-an-in-sample-outcome-model), counted here in sampling
units, reads experimental under either variance. Keep the default for cross-fitted or data-adaptive
learners, which the refit refuses, since no argument covers a refit of them.

A continuous-treatment density fit still refuses `replicate_variance="refit"`.
Linearized replication uses the fitted curve without rebuilding the density grid.
If you fit a BRR column separately as observation weights, only its positive rows determine
the grid, so even the default bin count can change.

The point-TMLE cluster jackknife is refused because `few-cluster-floor-tmle` found it not
non-inferior to the influence-curve interval over the counts its declared rule compares, from five
clusters. With clusters of ten rows, the 99% lower end of the paired coverage difference is $-0.16$ to
$-0.17$ at five clusters and $-0.08$ at six, below the declared margin of $-0.03$, with the
treatment mechanism declared known and estimated. There refits withheld the interval on about one draw
in five and one in ten. Each single count from seven passes
the margin, but the pooled difference has lower ends $-0.012$ and $-0.013$ against $-0.01$.

The refit on
JK1 columns is that jackknife, so it refuses below `REPLICATE_DF_FLOOR` too. Study
[`replicate-weight-tmle`](method-evidence/replicate-weight-tmle.md) measured the refit at df 15,
31 and 63. Every refit row passed, so the declared reading kept the floor at 15.

## Cross-fitting by whole PSUs

Karim (2026, Section 4, condition (C2)) asks that folds be formed of whole PSUs by a
data-independent rule and balanced within every stratum. With `strata=` declared, a generated
split deals each stratum's positive-weight PSU groups to $V=\min(n_\text{folds},\min_hn_h)$ folds
in turn from a seeded permutation, so every fold holds $\lfloor n_h/V\rfloor$ or $\lceil n_h/V\rceil$
PSUs of stratum $h$ (`cleverly.learners.crossfit.psu_balanced_folds`). At $n_h=2$ this is
Karim's leave-one-PSU-per-stratum split. A stratum with fewer than two positive-weight PSU groups,
such as a certainty stratum declared with `id=`, cannot be split that way and refuses as an
invalid declaration.

`TMLE` runs on the few folds that the strata allow. `LTMLE`, `SDR` and `IPSI` refuse one split of two
to four folds, so under a design with fewer than five PSUs in a stratum they fit in sample or combine
splits with `repeats=` ([what is refused](cv-tmle.md#one-split-of-two-folds)).

Two cases miss the balance clause. A stratified type (BRR, Fay, JKn) declared without `strata=`
gets whole-PSU folds that ignore the strata. A declared split plan may hold more folds than the
smallest stratum's groups, or spread a stratum's groups unevenly. Whole-PSU folds still keep each
held-out PSU independent of the nuisances fitted without it, so the interval ships, but
`cleverly._support.unbalanced_psu_folds` marks the fit and its rows read experimental.

## Longitudinal and survival fits

`LongitudinalData.from_frame`, `from_long_panel` and `from_time_to_event` take `replicates=`, as
do the `LongitudinalTreatment`, `LongPanel` and binned `TimeToEvent` designs. Every replicate
column must be constant within a unit, since the unit is the sampled row. The PSU groups become
the fit's clusters for its folds and its support key, never for its variance.

`LTMLE`, `SDR` and `IPSI` read the linearized variance from their own stored curves: regimen
means, contrasts, ratios, restricted means, working-model coefficients, competing-risk totals,
the hazard path and separable effects. A repeated fit stamps each draw's estimates before the
median, so the median over splits reads each split's own replicate variance. The refit reaches
in-sample `LTMLE` whose every role is a parametric model. Each refit fits the first draw again on
every unit under one column's weights, on the full fit's split and seed. A refit whose node has
no follower under the column's weights fails before any learner, since the GLM would otherwise
extrapolate to the regimen arm. A failed refit withholds the interval of each estimate that reads
it and is never dropped. `planned_fits()` and the memory guard count one refit per column.

With `node_bounds=`, `LTMLE` counts positive-scale columns whose returned refit did not converge
at a bounded node or in a hazard walk with a bound through the fitted horizon. One `DataWarning`
names the first such column and gives bounds in outcome units or on the hazard scale. For a
joint walk it names the targeted regimens and horizons without attributing failure to one of
them. [Check sensitivity to the bounds](inference.md#checking-node-bounds-in-variance-refits)
before relying on the intervals.

No df floor applies to the longitudinal refit. The point-TMLE floor rests on the point
jackknife's measured shortfall, and [`few-cluster-floor-tmle`](method-evidence/few-cluster-floor-tmle.md)
found the in-sample LTMLE delete-one-cluster jackknife non-inferior to the influence-curve
interval at 4 to 19 clusters, on one node and by deletion.

An iterated-mean targeted curve has mean $t_0=\sum_t\bar\epsilon_t$, the sum of the node scores
the targeting left, which the replicate operator reads uncentred. A converged node under the
relative stopping rule bounds $|\bar\epsilon_t|$ by `tol` times its score scale, so each
regimen's $|t_0|$ is bounded by the outcome range times $\sum_t\mathrm{tol}\,s_t$, and an estimate
whose curve is a linear combination of regimen curves takes the bound of that combination. A
linearized fit over its bound warns. `SDR` and `IPSI` curves are centred by construction and are
checked against zero. The refit route, a repeated fit, the hazard path, a fold-average plan, a
population-target tuned cap, a declared stopping rule and working-model coefficients are not
checked.

A replicate fit takes a Student t reference on the design df whatever its PSU count, so it builds
no simultaneous band, as for any t reference. An isotonic survival curve projects its levels as
usual, and the band it would build at the unprojected levels reads the same records.

The sequential baselines (`SequentialGComputation`, `SequentialIPW`, `ParametricGFormula` and
`StructuralNestedMean`) are not TMLE estimators, so a replicate design redirects
them to `LTMLE`, `SDR` or `IPSI` (`api_redirection`). `SurvivalDRTMLE` (X62), `SurvivalCTMLE`
(X51), learned regimens (X11), the `SDR` and `IPSI` refit and a cross-fitted refit refuse with
their own rows in [scope and refusals](scope-and-refusals.md).

## What each interval rests on

| claim | basis | kind |
| --- | --- | --- |
| linearized: the point TMLE ATE, cross-fitted by whole PSUs balanced within strata, with uncalibrated BRR, Fay, JK1 or JKn weights | the linear identity makes the replicate variance equal Karim's eq. (3); Karim (2026), Theorems 1 and 2 under (C1) to (C4) | first-hand theorem, with an exact identity |
| linearized: the same, in sample, with fixed-dimensional parametric nuisances | Karim (2026), Section 4, "Scope" | first-hand |
| linearized: `LTMLE`, `SDR` and `IPSI` targets and contrasts | the linear identity applied to each stored curve, which the centring check ties to the targeting's stopping rule, and each estimator's asymptotic linearity with the unit as the sampled row | natural extension (linearity, a cluster as the unit) |
| refit: in-sample parametric-role `LTMLE` | the one-step expansion of the sequential estimating equations under replicate weights, as for the point refit; Krewski and Rao (1981), Theorems 3.3 to 3.5, for a smooth function of means | natural extension |
| linearized: other TMLE-family targets, engines and contrasts | the linear identity applied to each estimator's curve, and that estimator's asymptotic linearity | natural extension (linearity, the delta method, a cluster as the unit) |
| linearized: folds that miss (C2)'s balance | whole-PSU folds still make each held-out PSU independent of its nuisances | natural extension without the balance clause; experimental |
| linearized: the Rao-Wu bootstrap | its non-MSE form is unbiased for the linear variance over bootstrap draws (Kolenikov 2010, Section 3.3, eq. 13, for the weights; Section 3.4 for the linear case), and a Monte Carlo term of relative variance about $2/R$, derived here rather than read | natural extension (linearity) |
| linearized: calibrated or post-stratified replicates (`weights_estimated=True`) | Rao (1994), Section 3, and Judkins (1990), p. 224: every weighting stage is recomputed in each replicate, so the columns give the variance of the calibrated total | natural extension |
| refit: in-sample GLM-nuisance `TMLE`, every type | the one-step expansion of the stacked estimating equations under replicate weights; Krewski and Rao (1981), Theorems 3.3 to 3.5, which cover the jackknives and BRR for a smooth function of means with each replicate recomputed, under with-replacement PSUs, bounded stratum sizes and a number of strata that grows. Fay, the bootstrap and JK1 on one stratum with a growing number of PSUs lie outside those theorems | natural extension |
| type `"other"` | the agency's construction | no claim beyond it; experimental |
| the t reference on the design df | Kolenikov (2010), Section 3.3 ("the design degrees of freedom, $n-L$"); Karim (2026), Section 4; Fay (1989), p. 214 | convention, no theorem |

Each refit counts rows with positive base and replicate weight for its own curve
variance. The replicate covariance combines refitted estimates with the design's
scales and center. It retains the full design without another row-count correction.

## Validation

The registered study [`replicate-weight-tmle`](method-evidence/replicate-weight-tmle.md) measured
the point `TMLE` arm means and ATE on one two-stage survey law at 15 to 63 strata. Every one of
its 54 gated rows passed: each positive arm's SE-ratio interval lies inside [0.93, 1.07], its
all-draw coverage's lower end is above 0.90, and its bias is inside the margin. Every mutation and
witness control failed its paired positive as declared. The `T59` rows record these
configurations, with the outcome regression fitted per arm and a design df at or above
`REPLICATE_DF_FLOOR`:

| route | splitting | outcome | types |
| --- | --- | --- | --- |
| linearized | in sample | continuous, unbounded | BRR, Fay, JKn, bootstrap |
| linearized | cross-fitted | continuous, declared `q_bounds` | BRR, Fay, JKn, JK1, bootstrap |
| refit | in sample | continuous, unbounded | BRR, Fay, JKn |

Only the cross-fitted linearized rows can support intervals, subject to
[true population bounds](inference.md#rare-outcomes-in-point-tmle). Both in-sample routes
lack declared bounds and their intervals read experimental.

The study's law has a continuous outcome, so no row covers a binary outcome: its fit reads
experimental, and its variance rests on the exact-law tests alone.

Every row has fixed weights. In sample, JKn was measured only at two PSUs per stratum, where it
rescales the half-sample arithmetic. JKn at three PSUs per stratum was measured cross-fitted
only.

No row covers `weights_estimated=True`. The study measured one estimated weighting:
post-stratification with each BRR replicate recalibrated to the class totals (cell P), which
passed. Its control kept the same replicates without recalibration and measured a paired SE
ratio of 1.61, an interval far too wide.

A valid replicate variance of estimated weights needs
each replicate column to repeat the whole weighting, every stage of it (Judkins 1990, p. 224;
Rao 1994, Section 3, for post-stratification and GREG calibration). The package cannot check
that from the columns, and the flag does not record which weighting made the weights. The
sources read give no result for raking or for nonresponse-model weights. So a fit with
`weights_estimated=True` and replicates reads experimental, its nearest row differing on the
weighting.

The rows key the configuration, never a learner. An in-sample fit whose nuisances are not
Donsker, or a refit whose nuisances are not all parametric, reads experimental through its own
condition. Every other composition reads experimental, including the bootstrap at 15 strata,
whose design df is below the floor. The R `survey` comparison of the variance arithmetic is
pending.

The registered study [`replicate-weight-ltmle`](method-evidence/replicate-weight-ltmle.md)
measured in-sample `LTMLE` of two binary treatment nodes and a binary end-of-study outcome, with
correctly specified logistic node models, on one survey law at 31 strata of two PSUs. Its 7 gated
rows passed over 5,600 draws: the linearized and the refitted route on BRR and JKn, and an IID
control, a cluster witness and the JKn mutation, each failing its paired positive as declared.
The refitted BRR route withheld 95 of 5,600 draws, where a half-sample separated a node's
logistic fit, inside the allowance S1's rule gives.

The support rows `G67` cover the linearized
and the refitted route on BRR and JKn, in sample, with fixed weights, no censoring, two binary
treatment nodes, a binary end-of-study outcome, static regimens and a design df at or above
`REPLICATE_DF_FLOOR`. The rows reach design df 15 to 30, which the study did not measure, because
the replicate tier starts at the point study's floor and the `LTMLE` refit has none of its own.
At two PSUs per stratum the linearized JKn equals the linearized BRR exactly, so JKn at three or
more PSUs per stratum rests on the exact tests. `SDR`, `IPSI`, the other types, cross-fitting,
censoring, more nodes, other outcomes, dynamic or stochastic regimens, survival and repeated
outcomes read experimental. An R comparison is pending.

The registered study
[`replicate-thin-projections`](method-evidence/replicate-thin-projections.md) measured projection and
working-model coefficients, a score assessment and the joint test on linearized JKn, BRR and bootstrap
weights, where six to nine of 80 PSUs hold the feature. All 54 declared gates passed. Without the
correction the same intervals cover 0.87 to 0.90. The study adds no support row, so a projection under
replicate weights still reads experimental.

## Conditions

- PSUs independent, with bounded size, and a number of PSUs that grows. Within a PSU, rows may
  depend on each other in any way. The bounded-size condition is checked through the effective
  number of PSUs among the rows an estimate's curve reads, the Kish count of their squared-weight
  masses ([unequal cluster sizes](inference.md#the-effective-number-of-clusters)). When the PSUs
  differ in weight mass and that count rounds below the default interval floor of the fit's kind
  (10 point, 20 longitudinal), the estimate takes `"concentrated_psu_plugin"`: it keeps the
  replicate variance and the design df under the experimental label; the design df is not
  replaced by the effective count, because the replicate variance is R survey's and its df the
  design's. Any difference in PSU weight mass counts, including the scatter of random weights
  around equal masses: uniform random weights over 6, 7, 9 or 16 PSUs already take the status
  at those floors. The check reads the count alone, with no tolerance for small differences.
- A first stage treated as with replacement (see [the estimand](#the-estimand)).
- Karim's (C4): the learners do not memorize the finite population. No fit can check it.
- Replicate columns built by the declared type's construction. The package reads the PSU groups
  from `id=` or from the columns' zero or up-weighting pattern and refuses a declaration whose
  columns contradict its type. For JK1 no column may delete more than one PSU group and no
  group may be deleted in more than one column. For BRR each deleted group must be deleted in
  3/8 to 5/8 of the columns (half on a Hadamard design). Groups
  that no column deletes, such as a certainty stratum or PSUs a domain subset drops, are left
  out, and a deleting type whose columns set no row to zero refuses. Without these checks,
  JK1 columns declared as BRR give a variance $1/(R-1)$ of the right one, and BRR columns
  declared as JK1 give one $R-1$ times too large.
- For the refit, a smooth stack: GLM nuisances (a theory condition of the expansion, not a
  claim about any learner's fit), a fixed number of targeting steps, and refits
  that do not separate. A refit that raises withholds the interval. The theorems it extends
  (Krewski and Rao 1981, Theorems 3.3 to 3.5) also ask for bounded stratum sizes and a growing
  number of strata.

## Remainders

Neither variance changes an estimator, a fluctuation or a second-order remainder. TMLE keeps its
product remainder, and the cross-fitted point ATE keeps Karim's $T_2$. The linearized variance
adds the noise of a variance on the design df. The refit adds the remainder of its one-step
expansion. Neither adds a reduced regression on an estimated index, so neither creates a linear
remainder. `DRTMLE` with a non-empty guard and an estimated mechanism has a linear remainder of
its own, which the replicate variance does not remove, so its interval is withheld
(`"reduced_regression_plugin"`).

## Refusals

The declarations and compositions the package refuses with replicate weights, each with its
reason code, are listed in [scope and refusals](scope-and-refusals.md). The fold-evaluated
average, the bootstrap, the targeting curve and the bootstrap refutations are among them, because
each reads the rows as independent or draws its own resamples. The learner checks
(`diagnostics.learners()`) run: each share refit trains the nuisances on whole PSUs, the same
share of every declared stratum, and computes the estimate and its linearized variance on every
row, so it never uses the replicate columns. The subsample ladder is refused (R-D9), because no reference is derived for a
subsample of PSUs ([checks of one fit's learners](nuisance-learners.md#checks-of-one-fits-learners)).
Successive-difference and ACS replicates are refused too: Ash (2014, Theorem 1) gives their
factors for systematic samples, and Sections 1 and 2.1 give no consistency result.
