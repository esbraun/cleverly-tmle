# The variance of a node where few units show no event

A visit where no follower of a plan has the event adds nothing to the influence curve. `LTMLE` then
adds a variance that bounds [the error such a visit can
hide](../longitudinal-tmle.md#a-node-with-no-event). This study asks whether the interval covers in the
samples that have such a visit, when few units, or a few heavy units, carry the plan's weight there.

It does on the nine laws that gate the question. The variance used before covers between 0.01 and 0.85
of the same samples on the six laws that show the defect. On other readings of these laws the interval
covers too rarely, with the shipped rule too ([limitations](#limitations)). An estimate with such a
visit therefore stays `experimental` where its own study left such samples out.

No canonical implementation is compared. No package known to the project adds this variance.

**Recorded before** the [check for a constant treatment level](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/recorded-before.md). That check withholds an interval when
every row at one treatment level had the event, because the supplement adds variance only where
nobody had it. All 26,800 samples of the nine gated laws were fitted again with the check. No
estimate changed, and neither did any standard error that the study computes for its diagnostics.
A fit reports no standard error beside a withheld interval. At the gated visit, four laws lose many
intervals. In all 600 losses that were opened, 150 in each of these laws, everyone at a level had
the event:

| cell | samples fitted | newly withheld | of those, had covered | coverage of the flagged samples, newly withheld as misses | the same, over the shown intervals |
| --- | ---: | ---: | ---: | ---: | ---: |
| `light` | 2,400 | 167 | 136 | 0.872 | 0.983 |
| `rare` | 3,989 | 707 | 609 | 0.745 | 0.988 |
| `rare_mid` | 5,983 | 446 | 314 | 0.881 | 0.980 |
| `rare_high` | 2,389 | 577 | 562 | 0.688 | 0.995 |

`rare_low` loses 8 intervals, and the other four laws lose none. Over the shown intervals every gate
of the shipped rule still holds, and the earlier variance now covers 0.905 of the flagged samples of
`rare_mid`, so the control of that cell no longer shows its failure. With the newly withheld intervals
as misses, the coverage gates of the four cells in the table fail. The verdicts below are those of the
recorded run.

## What was tested

Each sample has 2,000 rows, a binary $W$ with probability 1/2 and three visits. A row is treated at
visit 1 with the chance in the table and switches with probability 0.1 before each later visit. The
hazard is 0.1 without treatment, and each visit loses 3% of the rows. The policy treats at visit 1 with
the stated share and then keeps the arm. The estimate is the risk by the gated visit from a hazard
`LTMLE` in sample, with unpenalized main-terms logistic models and `g_bounds=0.001`. Two values in a
cell are those at $W = 1$ and $W = 0$.

| cell | treated | policy share | treated hazard | visit | samples | verdict on |
| --- | --- | --- | --- | --- | --- | --- |
| `primary` | 1% | 5% | 0.3 | 3 | 1,000 | nothing |
| `light` | 0.4% | 5% | 0.3 | 3 | 2,400 | coverage |
| `rare` | 0.3% | 20% | 0.4 | 3 | 4,000 | coverage, width, gain, control |
| `rare_mid` | 0.3% | 15% | 0.25 | 3 | 6,000 | coverage, width, gain, control |
| `rare_high` | 0.3% | 15% | 0.5 | 3 | 2,400 | coverage, width, gain |
| `rare_low` | 0.3% | 20% | 0.05 | 3 | 2,400 | coverage |
| `rare_zero` | 0.3% | 20% | 0 | 3 | 2,400 | coverage |
| `unequal` | 0.4%, 6% | 30%, 0.3% | 0.3, 0.002 | 1 | 2,400 | coverage, width, gain, two controls |
| `swapped` | 30%, 0.4% | 60%, 15% | 0, 0.4 | 1 | 2,400 | coverage, width, gain, two controls |
| `static_late` | 30%, 0.4% | always treat | 0.15, 0.02 at visit 1, then 0, 0.4 | 2 | 2,400 | coverage, width, gain, control |
| `static` | 30%, 0.4% | always treat | 0, 0.4 | 3 | 1,000 | nothing |
| `wrong_treatment_model` | 30%, 0.4% | 60%, 15% | 0, 0.4 | 1 | 1,000 | nothing |

The hazard model is right where the treated hazard does not depend on $W$. In the last five cells it
lacks a $W$ by treatment term, so the estimate rests on the treatment model alone. In
`wrong_treatment_model` that model leaves $W$ out as well.

Every reading of a sample comes from one fit. `rule` is the shipped interval. `binomial` is the variance
used before, $\hat h(1-\hat h)\sum C_i^2/n^2$. `one_cut` is the shipped rule with all rows in one
group, and `share_cuts` orders the rows by the policy's share and not by their weight at the plan.
`oracle` adds the variance at the true hazards, which no analysis knows. A sample is *flagged* if its estimate reads a
visit where a treatment path has no event and the interval is shown or withheld for a constant
level. In the latter case the fit counts as a miss and each arm keeps its own standard error.

| gate | rule |
| --- | --- |
| coverage | on the flagged samples, the exact 99% lower end of the coverage of `rule` is at least 0.90 |
| width | the upper end of the mean standard error over the SD of the estimates is below 2 |
| gain | the exact paired test at level 0.005 finds that `rule` covers more of the flagged samples than `binomial` |
| control | on the flagged samples, the exact 99% upper end of the coverage of the named variance is below 0.90 |
| status | no inference status moves at any visit. The status is computed again with the standard error before the change |

[`gates.csv`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/thin_node_supplement/gates.csv) holds the 37 gates,
[`readings.csv`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/thin_node_supplement/readings.csv) the coverage, bias and width of every arm at every visit, by
group of samples, and [`statuses.csv`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/thin_node_supplement/statuses.csv) the inference statuses.

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| three visits, a hazard LTMLE of the risk under a policy, n = 2,000; 1% treated at visit 1, a policy that treats 5%, treated hazard 0.3 | `risk_regimen[stay @ t=3]` | the risk by visit 3 under the policy that draws the treatment at visit 1 and then keeps it | `cleverly` | -0.000507 to 0.000778 | 0.9458 | 0.9995 | pass |
<!-- /generated -->

This row reads every sample, flagged or not.

## Agreement with the canonical implementation

None claimed. [0/0 external comparisons; the row rests on the other two columns]

## Theory properties

Estimates and standard errors are on the logit scale of the risk. A row with a verdict prints what its
gates read. Any other row prints the coverage over all fitted samples, in which a withheld interval
counts as a miss, and the SE ratio over fits with a measured spread.

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `thin_node_supplement` | `light__t1__binomial` | diagnostic | 0.4% treated, a policy that treats 5%, treated hazard 0.3; the risk by visit 1: the variance before the bound on the hidden error | none. The row is a diagnostic and states no verdict | coverage 0.9051 to 0.9340, mean-SE ratio 0.9009 | reported |
| `thin_node_supplement` | `light__t1__rule` | diagnostic | 0.4% treated, a policy that treats 5%, treated hazard 0.3; the risk by visit 1: the shipped interval | none. The row is a diagnostic and states no verdict | coverage 0.9128 to 0.9405, mean-SE ratio 0.9289 | reported |
| `thin_node_supplement` | `light__t2__binomial` | diagnostic | 0.4% treated, a policy that treats 5%, treated hazard 0.3; the risk by visit 2: the variance before the bound on the hidden error | none. The row is a diagnostic and states no verdict | coverage 0.8944 to 0.9248, mean-SE ratio 0.9487 | reported |
| `thin_node_supplement` | `light__t2__rule` | diagnostic | 0.4% treated, a policy that treats 5%, treated hazard 0.3; the risk by visit 2: the shipped interval | none. The row is a diagnostic and states no verdict | coverage 0.9114 to 0.9393, mean-SE ratio 1.0100 | reported |
| `thin_node_supplement` | `light__t3__binomial` | diagnostic | 0.4% treated, a policy that treats 5%, treated hazard 0.3; the risk by visit 3: the variance before the bound on the hidden error | none. The row is a diagnostic and states no verdict | coverage 0.8944 to 0.9248, mean-SE ratio 0.9798 | reported |
| `thin_node_supplement` | `light__t3__oracle` | diagnostic | 0.4% treated, a policy that treats 5%, treated hazard 0.3; the risk by visit 3: the variance at the true hazards | none. The row is a diagnostic and states no verdict | coverage 0.9069 to 0.9355, mean-SE ratio 1.0070 | reported |
| `thin_node_supplement` | `light__t3__rule` | positive | 0.4% treated, a policy that treats 5%, treated hazard 0.3; the risk by visit 3: the shipped interval | on the flagged samples, the exact 99% lower end of coverage at least 0.90, and no moved status at any visit | coverage 0.9640 on 1,472 flagged samples, lower end 0.9496; 0 statuses moved in 7,200 readings | pass |
| `thin_node_supplement` | `primary__t1__binomial` | diagnostic | 1% treated at visit 1, a policy that treats 5%, treated hazard 0.3; the risk by visit 1: the variance before the bound on the hidden error | none. The row is a diagnostic and states no verdict | coverage 0.9283 to 0.9652, mean-SE ratio 0.9814 | reported |
| `thin_node_supplement` | `primary__t1__rule` | diagnostic | 1% treated at visit 1, a policy that treats 5%, treated hazard 0.3; the risk by visit 1: the shipped interval | none. The row is a diagnostic and states no verdict | coverage 0.9295 to 0.9661, mean-SE ratio 0.9820 | reported |
| `thin_node_supplement` | `primary__t2__binomial` | diagnostic | 1% treated at visit 1, a policy that treats 5%, treated hazard 0.3; the risk by visit 2: the variance before the bound on the hidden error | none. The row is a diagnostic and states no verdict | coverage 0.9307 to 0.9669, mean-SE ratio 0.9873 | reported |
| `thin_node_supplement` | `primary__t2__rule` | diagnostic | 1% treated at visit 1, a policy that treats 5%, treated hazard 0.3; the risk by visit 2: the shipped interval | none. The row is a diagnostic and states no verdict | coverage 0.9307 to 0.9669, mean-SE ratio 0.9887 | reported |
| `thin_node_supplement` | `primary__t3__binomial` | diagnostic | 1% treated at visit 1, a policy that treats 5%, treated hazard 0.3; the risk by visit 3: the variance before the bound on the hidden error | none. The row is a diagnostic and states no verdict | coverage 0.9283 to 0.9652, mean-SE ratio 0.9939 | reported |
| `thin_node_supplement` | `primary__t3__oracle` | diagnostic | 1% treated at visit 1, a policy that treats 5%, treated hazard 0.3; the risk by visit 3: the variance at the true hazards | none. The row is a diagnostic and states no verdict | coverage 0.9283 to 0.9652, mean-SE ratio 0.9934 | reported |
| `thin_node_supplement` | `primary__t3__rule` | diagnostic | 1% treated at visit 1, a policy that treats 5%, treated hazard 0.3; the risk by visit 3: the shipped interval | none. The row is a diagnostic and states no verdict | coverage 0.9330 to 0.9685, mean-SE ratio 1.0014 | reported |
| `thin_node_supplement` | `rare__t1__binomial` | diagnostic | 0.3% treated, a policy that treats 20%, treated hazard 0.4; the risk by visit 1: the variance before the bound on the hidden error | none. The row is a diagnostic and states no verdict | coverage 0.8204 to 0.8509, mean-SE ratio 0.7899 | reported |
| `thin_node_supplement` | `rare__t1__rule` | diagnostic | 0.3% treated, a policy that treats 20%, treated hazard 0.4; the risk by visit 1: the shipped interval | none. The row is a diagnostic and states no verdict | coverage 0.8645 to 0.8914, mean-SE ratio 0.8980 | reported |
| `thin_node_supplement` | `rare__t2__binomial` | diagnostic | 0.3% treated, a policy that treats 20%, treated hazard 0.4; the risk by visit 2: the variance before the bound on the hidden error | none. The row is a diagnostic and states no verdict | coverage 0.7631 to 0.7971, mean-SE ratio 0.7766 | reported |
| `thin_node_supplement` | `rare__t2__rule` | diagnostic | 0.3% treated, a policy that treats 20%, treated hazard 0.4; the risk by visit 2: the shipped interval | none. The row is a diagnostic and states no verdict | coverage 0.8561 to 0.8838, mean-SE ratio 0.9670 | reported |
| `thin_node_supplement` | `rare__t3__binomial` | control | 0.3% treated, a policy that treats 20%, treated hazard 0.4; the risk by visit 3: the variance before the bound on the hidden error | on the flagged samples, the exact paired test finds that the shipped interval covers more often and the exact 99% upper end of coverage below 0.90 | coverage 0.2268 below the shipped interval on the same samples; coverage 0.7301 on 2,871 flagged samples, upper end 0.7512 | pass |
| `thin_node_supplement` | `rare__t3__oracle` | diagnostic | 0.3% treated, a policy that treats 20%, treated hazard 0.4; the risk by visit 3: the variance at the true hazards | none. The row is a diagnostic and states no verdict | coverage 0.8251 to 0.8552, mean-SE ratio 0.9886 | reported |
| `thin_node_supplement` | `rare__t3__rule` | positive | 0.3% treated, a policy that treats 20%, treated hazard 0.4; the risk by visit 3: the shipped interval | on the flagged samples, the exact 99% lower end of coverage at least 0.90, the upper end of the SE ratio below 2, and no moved status at any visit | coverage 0.9568 on 2,871 flagged samples, lower end 0.9461; 0 statuses moved in 11,967 readings; SE ratio over the shown samples 1.1679, upper end 1.2031 | pass |
| `thin_node_supplement` | `rare_high__t1__binomial` | diagnostic | 0.3% treated, a policy that treats 15%, treated hazard 0.5; the risk by visit 1: the variance before the bound on the hidden error | none. The row is a diagnostic and states no verdict | coverage 0.7911 to 0.8326, mean-SE ratio 0.7486 | reported |
| `thin_node_supplement` | `rare_high__t1__rule` | diagnostic | 0.3% treated, a policy that treats 15%, treated hazard 0.5; the risk by visit 1: the shipped interval | none. The row is a diagnostic and states no verdict | coverage 0.8516 to 0.8874, mean-SE ratio 0.8276 | reported |
| `thin_node_supplement` | `rare_high__t2__binomial` | diagnostic | 0.3% treated, a policy that treats 15%, treated hazard 0.5; the risk by visit 2: the variance before the bound on the hidden error | none. The row is a diagnostic and states no verdict | coverage 0.7577 to 0.8017, mean-SE ratio 0.7837 | reported |
| `thin_node_supplement` | `rare_high__t2__rule` | diagnostic | 0.3% treated, a policy that treats 15%, treated hazard 0.5; the risk by visit 2: the shipped interval | none. The row is a diagnostic and states no verdict | coverage 0.8957 to 0.9260, mean-SE ratio 0.9968 | reported |
| `thin_node_supplement` | `rare_high__t3__binomial` | control | 0.3% treated, a policy that treats 15%, treated hazard 0.5; the risk by visit 3: the variance before the bound on the hidden error | on the flagged samples, the exact paired test finds that the shipped interval covers more often | coverage 0.1412 below the shipped interval on the same samples | pass |
| `thin_node_supplement` | `rare_high__t3__oracle` | diagnostic | 0.3% treated, a policy that treats 15%, treated hazard 0.5; the risk by visit 3: the variance at the true hazards | none. The row is a diagnostic and states no verdict | coverage 0.8764 to 0.9093, mean-SE ratio 1.0666 | reported |
| `thin_node_supplement` | `rare_high__t3__rule` | positive | 0.3% treated, a policy that treats 15%, treated hazard 0.5; the risk by visit 3: the shipped interval | on the flagged samples, the exact 99% lower end of coverage at least 0.90, the upper end of the SE ratio below 2, and no moved status at any visit | coverage 0.9888 on 1,870 flagged samples, lower end 0.9809; 0 statuses moved in 7,167 readings; SE ratio over the shown samples 1.2501, upper end 1.3223 | pass |
| `thin_node_supplement` | `rare_low__t1__binomial` | diagnostic | 0.3% treated, a policy that treats 20%, treated hazard 0.05; the risk by visit 1: the variance before the bound on the hidden error | none. The row is a diagnostic and states no verdict | coverage 0.9578 to 0.9767, mean-SE ratio 2.1474 | reported |
| `thin_node_supplement` | `rare_low__t1__rule` | diagnostic | 0.3% treated, a policy that treats 20%, treated hazard 0.05; the risk by visit 1: the shipped interval | none. The row is a diagnostic and states no verdict | coverage 0.9578 to 0.9767, mean-SE ratio 2.6806 | reported |
| `thin_node_supplement` | `rare_low__t2__binomial` | diagnostic | 0.3% treated, a policy that treats 20%, treated hazard 0.05; the risk by visit 2: the variance before the bound on the hidden error | none. The row is a diagnostic and states no verdict | coverage 0.9460 to 0.9676, mean-SE ratio 2.0398 | reported |
| `thin_node_supplement` | `rare_low__t2__rule` | diagnostic | 0.3% treated, a policy that treats 20%, treated hazard 0.05; the risk by visit 2: the shipped interval | none. The row is a diagnostic and states no verdict | coverage 0.9568 to 0.9760, mean-SE ratio 2.6371 | reported |
| `thin_node_supplement` | `rare_low__t3__binomial` | diagnostic | 0.3% treated, a policy that treats 20%, treated hazard 0.05; the risk by visit 3: the variance before the bound on the hidden error | none. The row is a diagnostic and states no verdict | coverage 0.9242 to 0.9501, mean-SE ratio 1.9753 | reported |
| `thin_node_supplement` | `rare_low__t3__oracle` | diagnostic | 0.3% treated, a policy that treats 20%, treated hazard 0.05; the risk by visit 3: the variance at the true hazards | none. The row is a diagnostic and states no verdict | coverage 0.9124 to 0.9402, mean-SE ratio 1.1265 | reported |
| `thin_node_supplement` | `rare_low__t3__rule` | positive | 0.3% treated, a policy that treats 20%, treated hazard 0.05; the risk by visit 3: the shipped interval | on the flagged samples, the exact 99% lower end of coverage at least 0.90, and no moved status at any visit | coverage 0.9916 on 2,272 flagged samples, lower end 0.9854; 0 statuses moved in 7,167 readings | pass |
| `thin_node_supplement` | `rare_mid__t1__binomial` | diagnostic | 0.3% treated, a policy that treats 15%, treated hazard 0.25; the risk by visit 1: the variance before the bound on the hidden error | none. The row is a diagnostic and states no verdict | coverage 0.8841 to 0.9047, mean-SE ratio 0.9228 | reported |
| `thin_node_supplement` | `rare_mid__t1__rule` | diagnostic | 0.3% treated, a policy that treats 15%, treated hazard 0.25; the risk by visit 1: the shipped interval | none. The row is a diagnostic and states no verdict | coverage 0.9012 to 0.9203, mean-SE ratio 1.0794 | reported |
| `thin_node_supplement` | `rare_mid__t2__binomial` | diagnostic | 0.3% treated, a policy that treats 15%, treated hazard 0.25; the risk by visit 2: the variance before the bound on the hidden error | none. The row is a diagnostic and states no verdict | coverage 0.8249 to 0.8496, mean-SE ratio 0.9029 | reported |
| `thin_node_supplement` | `rare_mid__t2__rule` | diagnostic | 0.3% treated, a policy that treats 15%, treated hazard 0.25; the risk by visit 2: the shipped interval | none. The row is a diagnostic and states no verdict | coverage 0.8643 to 0.8864, mean-SE ratio 1.1216 | reported |
| `thin_node_supplement` | `rare_mid__t3__binomial` | control | 0.3% treated, a policy that treats 15%, treated hazard 0.25; the risk by visit 3: the variance before the bound on the hidden error | on the flagged samples, the exact paired test finds that the shipped interval covers more often and the exact 99% upper end of coverage below 0.90 | coverage 0.1154 below the shipped interval on the same samples; coverage 0.8366 on 4,418 flagged samples, upper end 0.8506 | pass |
| `thin_node_supplement` | `rare_mid__t3__oracle` | diagnostic | 0.3% treated, a policy that treats 15%, treated hazard 0.25; the risk by visit 3: the variance at the true hazards | none. The row is a diagnostic and states no verdict | coverage 0.8146 to 0.8399, mean-SE ratio 0.9610 | reported |
| `thin_node_supplement` | `rare_mid__t3__rule` | positive | 0.3% treated, a policy that treats 15%, treated hazard 0.25; the risk by visit 3: the shipped interval | on the flagged samples, the exact 99% lower end of coverage at least 0.90, the upper end of the SE ratio below 2, and no moved status at any visit | coverage 0.9520 on 4,418 flagged samples, lower end 0.9431; 0 statuses moved in 17,949 readings; SE ratio over the shown samples 1.2229, upper end 1.2466 | pass |
| `thin_node_supplement` | `rare_zero__t1__binomial` | diagnostic | 0.3% treated, a policy that treats 20%, treated hazard 0; the risk by visit 1: the variance before the bound on the hidden error | none. The row is a diagnostic and states no verdict | coverage 0.9978 to 1, mean-SE ratio 7.6660 | reported |
| `thin_node_supplement` | `rare_zero__t1__rule` | diagnostic | 0.3% treated, a policy that treats 20%, treated hazard 0; the risk by visit 1: the shipped interval | none. The row is a diagnostic and states no verdict | coverage 0.9978 to 1, mean-SE ratio 9.7477 | reported |
| `thin_node_supplement` | `rare_zero__t2__binomial` | diagnostic | 0.3% treated, a policy that treats 20%, treated hazard 0; the risk by visit 2: the variance before the bound on the hidden error | none. The row is a diagnostic and states no verdict | coverage 0.9929 to 0.9991, mean-SE ratio 8.1519 | reported |
| `thin_node_supplement` | `rare_zero__t2__rule` | diagnostic | 0.3% treated, a policy that treats 20%, treated hazard 0; the risk by visit 2: the shipped interval | none. The row is a diagnostic and states no verdict | coverage 0.9929 to 0.9991, mean-SE ratio 10.6843 | reported |
| `thin_node_supplement` | `rare_zero__t3__binomial` | diagnostic | 0.3% treated, a policy that treats 20%, treated hazard 0; the risk by visit 3: the variance before the bound on the hidden error | none. The row is a diagnostic and states no verdict | coverage 0.9819 to 0.9935, mean-SE ratio 8.6215 | reported |
| `thin_node_supplement` | `rare_zero__t3__oracle` | diagnostic | 0.3% treated, a policy that treats 20%, treated hazard 0; the risk by visit 3: the variance at the true hazards | none. The row is a diagnostic and states no verdict | coverage 0.9252 to 0.9509, mean-SE ratio 0.9899 | reported |
| `thin_node_supplement` | `rare_zero__t3__rule` | positive | 0.3% treated, a policy that treats 20%, treated hazard 0; the risk by visit 3: the shipped interval | on the flagged samples, the exact 99% lower end of coverage at least 0.90, and no moved status at any visit | coverage 1 on 2,365 flagged samples, lower end 0.9978; 0 statuses moved in 7,176 readings | pass |
| `thin_node_supplement` | `static__t1__binomial` | diagnostic | 30% and 0.4% treated by W, the plan always treat, treated hazards 0 and 0.4; the risk by visit 1: the variance before the bound on the hidden error | none. The row is a diagnostic and states no verdict | coverage 0.6345 to 0.7118, mean-SE ratio 1.0336 | reported |
| `thin_node_supplement` | `static__t1__rule` | diagnostic | 30% and 0.4% treated by W, the plan always treat, treated hazards 0 and 0.4; the risk by visit 1: the shipped interval | none. The row is a diagnostic and states no verdict | coverage 0.6345 to 0.7118, mean-SE ratio 1.0336 | reported |
| `thin_node_supplement` | `static__t2__binomial` | diagnostic | 30% and 0.4% treated by W, the plan always treat, treated hazards 0 and 0.4; the risk by visit 2: the variance before the bound on the hidden error | none. The row is a diagnostic and states no verdict | coverage 0.6233 to 0.7011, mean-SE ratio 0.8705 | reported |
| `thin_node_supplement` | `static__t2__rule` | diagnostic | 30% and 0.4% treated by W, the plan always treat, treated hazards 0 and 0.4; the risk by visit 2: the shipped interval | none. The row is a diagnostic and states no verdict | coverage 0.6633 to 0.7387, mean-SE ratio 1.1595 | reported |
| `thin_node_supplement` | `static__t3__binomial` | diagnostic | 30% and 0.4% treated by W, the plan always treat, treated hazards 0 and 0.4; the risk by visit 3: the variance before the bound on the hidden error | none. The row is a diagnostic and states no verdict | coverage 0.4908 to 0.5729, mean-SE ratio 0.7702 | reported |
| `thin_node_supplement` | `static__t3__oracle` | diagnostic | 30% and 0.4% treated by W, the plan always treat, treated hazards 0 and 0.4; the risk by visit 3: the variance at the true hazards | none. The row is a diagnostic and states no verdict | coverage 0.6049 to 0.6837, mean-SE ratio 1.0836 | reported |
| `thin_node_supplement` | `static__t3__rule` | diagnostic | 30% and 0.4% treated by W, the plan always treat, treated hazards 0 and 0.4; the risk by visit 3: the shipped interval | none. The row is a diagnostic and states no verdict | coverage 0.6049 to 0.6837, mean-SE ratio 1.2684 | reported |
| `thin_node_supplement` | `static_late__t1__binomial` | diagnostic | 30% and 0.4% treated by W, the plan always treat, treated hazards 0.15 and 0.02, then 0 and 0.4; the risk by visit 1: the variance before the bound on the hidden error | none. The row is a diagnostic and states no verdict | coverage 0.8518 to 0.8875, mean-SE ratio 0.5058 | reported |
| `thin_node_supplement` | `static_late__t1__rule` | diagnostic | 30% and 0.4% treated by W, the plan always treat, treated hazards 0.15 and 0.02, then 0 and 0.4; the risk by visit 1: the shipped interval | none. The row is a diagnostic and states no verdict | coverage 0.8518 to 0.8875, mean-SE ratio 0.5058 | reported |
| `thin_node_supplement` | `static_late__t2__binomial` | control | 30% and 0.4% treated by W, the plan always treat, treated hazards 0.15 and 0.02, then 0 and 0.4; the risk by visit 2: the variance before the bound on the hidden error | on the flagged samples, the exact paired test finds that the shipped interval covers more often and the exact 99% upper end of coverage below 0.90 | coverage 0.7588 below the shipped interval on the same samples; coverage 0.2299 on 622 flagged samples, upper end 0.2762 | pass |
| `thin_node_supplement` | `static_late__t2__oracle` | diagnostic | 30% and 0.4% treated by W, the plan always treat, treated hazards 0.15 and 0.02, then 0 and 0.4; the risk by visit 2: the variance at the true hazards | none. The row is a diagnostic and states no verdict | coverage 0.8567 to 0.8918, mean-SE ratio 1.0961 | reported |
| `thin_node_supplement` | `static_late__t2__rule` | positive | 30% and 0.4% treated by W, the plan always treat, treated hazards 0.15 and 0.02, then 0 and 0.4; the risk by visit 2: the shipped interval | on the flagged samples, the exact 99% lower end of coverage at least 0.90, the upper end of the SE ratio below 2, and no moved status at any visit | coverage 0.9887 on 622 flagged samples, lower end 0.9727; 0 statuses moved in 7,200 readings; SE ratio over the shown samples 1.3900, upper end 1.4452 | pass |
| `thin_node_supplement` | `static_late__t3__binomial` | diagnostic | 30% and 0.4% treated by W, the plan always treat, treated hazards 0.15 and 0.02, then 0 and 0.4; the risk by visit 3: the variance before the bound on the hidden error | none. The row is a diagnostic and states no verdict | coverage 0.6847 to 0.7328, mean-SE ratio 0.6567 | reported |
| `thin_node_supplement` | `static_late__t3__rule` | diagnostic | 30% and 0.4% treated by W, the plan always treat, treated hazards 0.15 and 0.02, then 0 and 0.4; the risk by visit 3: the shipped interval | none. The row is a diagnostic and states no verdict | coverage 0.8020 to 0.8425, mean-SE ratio 1.3628 | reported |
| `thin_node_supplement` | `swapped__t1__binomial` | control | 30% and 0.4% treated by W, a policy that treats 60% and 15%, treated hazards 0 and 0.4; the risk by visit 1: the variance before the bound on the hidden error | on the flagged samples, the exact paired test finds that the shipped interval covers more often and the exact 99% upper end of coverage below 0.90 | coverage 0.9897 below the shipped interval on the same samples; coverage 0.0103 on 485 flagged samples, upper end 0.0289 | pass |
| `thin_node_supplement` | `swapped__t1__oracle` | diagnostic | 30% and 0.4% treated by W, a policy that treats 60% and 15%, treated hazards 0 and 0.4; the risk by visit 1: the variance at the true hazards | none. The row is a diagnostic and states no verdict | coverage 0.8567 to 0.8918, mean-SE ratio 0.8859 | reported |
| `thin_node_supplement` | `swapped__t1__rule` | positive | 30% and 0.4% treated by W, a policy that treats 60% and 15%, treated hazards 0 and 0.4; the risk by visit 1: the shipped interval | on the flagged samples, the exact 99% lower end of coverage at least 0.90, the upper end of the SE ratio below 2, and no moved status at any visit | coverage 1 on 485 flagged samples, lower end 0.9891; 0 statuses moved in 7,200 readings; SE ratio over the shown samples 0.9870, upper end 1.0232 | pass |
| `thin_node_supplement` | `swapped__t1__share_cuts` | control | 30% and 0.4% treated by W, a policy that treats 60% and 15%, treated hazards 0 and 0.4; the risk by visit 1: the shipped rule with the rows ordered by the policy's share, not by their weight | on the flagged samples, the exact 99% upper end of coverage below 0.90 | coverage 0.0103 on 485 flagged samples, upper end 0.0289 | pass |
| `thin_node_supplement` | `swapped__t2__binomial` | diagnostic | 30% and 0.4% treated by W, a policy that treats 60% and 15%, treated hazards 0 and 0.4; the risk by visit 2: the variance before the bound on the hidden error | none. The row is a diagnostic and states no verdict | coverage 0.6791 to 0.7275, mean-SE ratio 0.7214 | reported |
| `thin_node_supplement` | `swapped__t2__rule` | diagnostic | 30% and 0.4% treated by W, a policy that treats 60% and 15%, treated hazards 0 and 0.4; the risk by visit 2: the shipped interval | none. The row is a diagnostic and states no verdict | coverage 0.7977 to 0.8386, mean-SE ratio 1.0789 | reported |
| `thin_node_supplement` | `swapped__t3__binomial` | diagnostic | 30% and 0.4% treated by W, a policy that treats 60% and 15%, treated hazards 0 and 0.4; the risk by visit 3: the variance before the bound on the hidden error | none. The row is a diagnostic and states no verdict | coverage 0.8190 to 0.8580, mean-SE ratio 0.7851 | reported |
| `thin_node_supplement` | `swapped__t3__rule` | diagnostic | 30% and 0.4% treated by W, a policy that treats 60% and 15%, treated hazards 0 and 0.4; the risk by visit 3: the shipped interval | none. The row is a diagnostic and states no verdict | coverage 0.9260 to 0.9514, mean-SE ratio 1.2984 | reported |
| `thin_node_supplement` | `unequal__t1__binomial` | control | 0.4% and 6% treated by W, a policy that treats 30% and 0.3%, treated hazards 0.3 and 0.002; the risk by visit 1: the variance before the bound on the hidden error | on the flagged samples, the exact paired test finds that the shipped interval covers more often and the exact 99% upper end of coverage below 0.90 | coverage 0.3102 below the shipped interval on the same samples; coverage 0.6898 on 693 flagged samples, upper end 0.7343 | pass |
| `thin_node_supplement` | `unequal__t1__one_cut` | control | 0.4% and 6% treated by W, a policy that treats 30% and 0.3%, treated hazards 0.3 and 0.002; the risk by visit 1: the shipped rule with every row in one group | on the flagged samples, the exact 99% upper end of coverage below 0.90 | coverage 0.6898 on 693 flagged samples, upper end 0.7343 | pass |
| `thin_node_supplement` | `unequal__t1__oracle` | diagnostic | 0.4% and 6% treated by W, a policy that treats 30% and 0.3%, treated hazards 0.3 and 0.002; the risk by visit 1: the variance at the true hazards | none. The row is a diagnostic and states no verdict | coverage 0.8545 to 0.8899, mean-SE ratio 0.9681 | reported |
| `thin_node_supplement` | `unequal__t1__rule` | positive | 0.4% and 6% treated by W, a policy that treats 30% and 0.3%, treated hazards 0.3 and 0.002; the risk by visit 1: the shipped interval | on the flagged samples, the exact 99% lower end of coverage at least 0.90, the upper end of the SE ratio below 2, and no moved status at any visit | coverage 1 on 693 flagged samples, lower end 0.9924; 0 statuses moved in 7,200 readings; SE ratio over the shown samples 1.1502, upper end 1.2025 | pass |
| `thin_node_supplement` | `unequal__t2__binomial` | diagnostic | 0.4% and 6% treated by W, a policy that treats 30% and 0.3%, treated hazards 0.3 and 0.002; the risk by visit 2: the variance before the bound on the hidden error | none. The row is a diagnostic and states no verdict | coverage 0.7265 to 0.7725, mean-SE ratio 0.7330 | reported |
| `thin_node_supplement` | `unequal__t2__rule` | diagnostic | 0.4% and 6% treated by W, a policy that treats 30% and 0.3%, treated hazards 0.3 and 0.002; the risk by visit 2: the shipped interval | none. The row is a diagnostic and states no verdict | coverage 0.8404 to 0.8773, mean-SE ratio 1.1316 | reported |
| `thin_node_supplement` | `unequal__t3__binomial` | diagnostic | 0.4% and 6% treated by W, a policy that treats 30% and 0.3%, treated hazards 0.3 and 0.002; the risk by visit 3: the variance before the bound on the hidden error | none. The row is a diagnostic and states no verdict | coverage 0.6490 to 0.6987, mean-SE ratio 0.7148 | reported |
| `thin_node_supplement` | `unequal__t3__rule` | diagnostic | 0.4% and 6% treated by W, a policy that treats 30% and 0.3%, treated hazards 0.3 and 0.002; the risk by visit 3: the shipped interval | none. The row is a diagnostic and states no verdict | coverage 0.7790 to 0.8214, mean-SE ratio 1.1758 | reported |
| `thin_node_supplement` | `wrong_treatment_model__t1__binomial` | diagnostic | the law of swapped with a treatment model that leaves W out; the risk by visit 1: the variance before the bound on the hidden error | none. The row is a diagnostic and states no verdict | coverage 0 to 0.0053, mean-SE ratio 1.1126 | reported |
| `thin_node_supplement` | `wrong_treatment_model__t1__oracle` | diagnostic | the law of swapped with a treatment model that leaves W out; the risk by visit 1: the variance at the true hazards | none. The row is a diagnostic and states no verdict | coverage 0 to 0.0053, mean-SE ratio 1.0623 | reported |
| `thin_node_supplement` | `wrong_treatment_model__t1__rule` | diagnostic | the law of swapped with a treatment model that leaves W out; the risk by visit 1: the shipped interval | none. The row is a diagnostic and states no verdict | coverage 0 to 0.0053, mean-SE ratio 1.1126 | reported |
| `thin_node_supplement` | `wrong_treatment_model__t2__binomial` | diagnostic | the law of swapped with a treatment model that leaves W out; the risk by visit 2: the variance before the bound on the hidden error | none. The row is a diagnostic and states no verdict | coverage 0 to 0.0053, mean-SE ratio 1.2197 | reported |
| `thin_node_supplement` | `wrong_treatment_model__t2__rule` | diagnostic | the law of swapped with a treatment model that leaves W out; the risk by visit 2: the shipped interval | none. The row is a diagnostic and states no verdict | coverage 0 to 0.0053, mean-SE ratio 1.2197 | reported |
| `thin_node_supplement` | `wrong_treatment_model__t3__binomial` | diagnostic | the law of swapped with a treatment model that leaves W out; the risk by visit 3: the variance before the bound on the hidden error | none. The row is a diagnostic and states no verdict | coverage 0 to 0.0053, mean-SE ratio 1.3099 | reported |
| `thin_node_supplement` | `wrong_treatment_model__t3__rule` | diagnostic | the law of swapped with a treatment model that leaves W out; the risk by visit 3: the shipped interval | none. The row is a diagnostic and states no verdict | coverage 0 to 0.0053, mean-SE ratio 1.3099 | reported |
<!-- /generated -->

## What the bound costs

The table gives the coverage of the flagged samples at the gated visit and the median length of the
shipped interval there over the length at the true hazards.

| cell | flagged samples | `rule` covers | `binomial` covers | length over `oracle` |
| --- | --- | --- | --- | --- |
| `primary` | 163 | 0.951 | 0.926 | 1.04 |
| `light` | 1,472 | 0.964 | 0.925 | 1.07 |
| `rare` | 2,871 | 0.957 | 0.730 | 1.11 |
| `rare_mid` | 4,418 | 0.952 | 0.837 | 1.19 |
| `rare_high` | 1,870 | 0.989 | 0.848 | 1.10 |
| `rare_low` | 2,272 | 0.992 | 0.980 | 2.33 |
| `rare_zero` | 2,365 | 1.000 | 1.000 | 11.24 |
| `unequal` | 693 | 1.000 | 0.690 | 1.33 |
| `swapped` | 485 | 1.000 | 0.010 | 1.24 |
| `static_late` | 622 | 0.989 | 0.230 | 1.28 |

Where the treated truly have no event (`rare_zero`), no data can show it with so few of them, and the
interval is 11 times as long as with the hazard known. In `primary`, where 1% are treated and 16% of the
samples are flagged, the average cost is small.

## Measured values

Names beginning `margin:` are thresholds declared before the run. Everything else is measured from
the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 2400 | primary replications |
| `n` | 2000 | observations per primary replication |
| `max_standardized_bias` | 0.0111 | absolute primary bias in empirical standard deviations |
| `min_coverage` | 0.9458 | measured primary coverage |
| `independent_tests_total` | 1 | implementation-estimand tests against known truth |
| `independent_tests_passed` | 1 | of those, passing |
| `property_cells_total` | 17 | property cells with a verdict |
| `property_cells_passed` | 17 | of those, passing |
| `property_cells_reported` | 69 | property cells reported without a verdict |
| `subject_failures` | 0 | primary replications lost to a fitting failure |
| `margin:confidence_level` | 0.9900 | confidence level of every Monte Carlo interval |
| `margin:standardized_bias` | 0.2500 | bias margin of the generic accuracy row, in empirical standard deviations |
| `margin:alpha` | 0.0500 | nominal size of the intervals |
| `margin:bootstrap_replicates` | 10000 | resamples behind every bootstrap interval |
| `margin:calibration_coverage_lower` | 0.9200 | calibration-cell coverage band, lower limit |
| `margin:calibration_coverage_upper` | 0.9800 | calibration-cell coverage band, upper limit |
| `margin:calibration_noninferiority` | 0.0500 | largest external-comparison calibration excess bound |
| `margin:calibration_se_ratio_lower` | 0.9300 | calibration-cell SE-ratio band, lower limit |
| `margin:calibration_se_ratio_upper` | 1.0700 | calibration-cell SE-ratio band, upper limit |
| `margin:coverage_floor` | 0.9000 | validity floor the coverage lower endpoint must clear |
| `margin:coverage_noninferiority` | -0.0250 | smallest external-comparison coverage difference bound |
| `margin:excluded_slope` | -0.2500 | slower rate a root-n interval must exclude |
| `margin:minimum_power` | 0.8000 | rejection lower bound a power cell must clear |
| `margin:nominal_coverage` | 0.9500 | nominal coverage those intervals claim |
| `margin:over_coverage_ceiling` | 0.9900 | above this, coverage is conservative rather than invalid |
| `margin:paired_difference` | 0.1500 | paired similarity margin, in pooled empirical standard deviations |
| `margin:rmse_noninferiority` | 1.1000 | largest external-comparison RMSE ratio bound |
| `margin:root_n_slope` | -0.5000 | contraction rate root-n asymptotics predict |
| `margin:root_n_slope_lower` | -0.6250 | accepted root-n slope band, lower limit |
| `margin:root_n_slope_upper` | -0.3750 | accepted root-n slope band, upper limit |
| `margin:se_ratio_sanity_lower` | 0.8000 | SE-ratio screen, lower limit |
| `margin:se_ratio_sanity_upper` | 1.2000 | SE-ratio screen, upper limit |
| `margin:subject_failure_bound` | 0.0100 | declared share of replications a cell may lose to a recordable fitting failure |
| `margin:subject_failures_allowed` | 24 | the same bound, in primary replications |
| `margin:type_i_ceiling` | 0.1000 | the rate a size cell must bound |

## Limitations

A separate check on 1,000 samples per law found low coverage even without
a constant treatment level. At visit 2 of `swapped`, the interval covered
346 of 412 risks with a constant level covered by the supplement (84.0%)
and 469 of 582 without a constant level (80.6%). At visit 3 of `unequal`
the counts were 478 of 571 (83.7%) and 343 of 428 (80.1%). These comparisons
omit six and one unavailable intervals respectively. Both visits are
diagnostic. These counts group by the level at that horizon, whereas the
registered results below group by a flagged node anywhere in the walk.

| limit | what it means for use |
| --- | --- |
| a wrong hazard model and few treated rows | in `static` the interval covers 0.73 of the flagged samples by visit 3 and 0.83 by visit 2. In `unequal` it covers 0.85 by visit 3, and in `swapped` 0.88 by visit 2. The bound covers the error of a visit without an event and not that of a visit with one or two |
| one or two units without an event | the coverage of those samples is 0.88 in `rare` and in `rare_mid` by visit 2, a reading without a gate |
| samples without such a visit | they keep the ordinary interval, which covers 0.87 in `rare` by visit 1 and 0.52 in `static` by visit 3. One or two events carry those estimates ([F31](../../roadmap.md#f31-inference-at-a-boundary-node-estimate)) |
| a wrong treatment model | no variance repairs it. With $W$ left out, no interval of `wrong_treatment_model` covers |
| withheld intervals | the recorded coverage gates read shown intervals. In the recorded run up to 9% of the samples of the `rare` cells show none at visit 3. With the check for a constant level it is 27% in `rare` and 32% in `rare_high` |
| lost samples | 58 of 29,800 samples have no treated follower at visit 1. The fit refuses them, and each gate counts them at their worst |
| scope | one cause, one fold, a binary treatment, a binary covariate, a fixed policy, n = 2,000, and no weights or clusters. The iterated-mean path is measured by [`boundary-node-ltmle`](boundary-node-ltmle.md) |

## Reproduction

`tests/canonical/thin_node_supplement/regenerate.py` is the run. The
[manifest](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/thin_node_supplement/manifest.json)
records the commit, the seeds and the artifact hashes, and
[`properties.csv`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/thin_node_supplement/properties.csv)
holds every cell's measured row. The number of samples of each cell was fixed from a separate
[pilot](https://github.com/esbraun/cleverly-tmle/blob/main/tests/studies/thin_node_supplement_pilot.csv)
of 2,000 samples a cell.
