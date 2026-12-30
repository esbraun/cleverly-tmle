# Reassignment plasmode readings

**Recorded before** the [outcome floor](../point-treatment-tmle.md#the-outcome-floor) that targeting
resolves from the outcome (X337). A paired screen of the first three samples of each arm at both
versions, with 10 refits a sample, changes the readings of one sample in 57, by less than 0.000001,
and no verdict, so the result stands. The [recorded-before
ledger](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/recorded-before.md)
identifies the recorded run.

This study validates the fail-only verdict of the `reassignment` refutation
(`refute(tests=("reassignment",))`, and the `"reassignment"` check of
`result.diagnostics.learners()`), not the learners it reads. On each sample the test keeps the
rows, covariates and outcomes, draws a new treatment from a cross-fitted propensity model of the
real one, imputes the other arm's outcome by a reference effect, and refits the user's whole
pipeline. It reads the bias, the standard-error ratio and the coverage against the exact truth of
that law, and reports a confident fail or nothing, never a pass.
[Refutation operations](../validation-methods.md#refutation-operations), "The reassignment
plasmode", defines the law and its readings.

The study asks three questions. Does a pipeline known to be valid avoid a confident fail on
nearly every sample? Does a pipeline with a misspecified outcome model get one? Does a pipeline
whose standard error is known to fall short get a standard-error ratio below its band? Its rows
are the calibration cells of the nine `reassignment` rows of the verdict registry, which license
the verdict.

**No canonical implementation is compared.** No maintained package computes these readings. The
zero-row equivalence artifact records the absence of a comparator.

## What was tested

| setting | declaration |
| --- | --- |
| laws | L1: $W = (W_1, \dots, W_4, B_1, B_2)$, four standard normal covariates and two fair coins; $\operatorname{logit} P(A = 1 \mid W) = -0.3 + 1.1 (1.2 W_1 - W_2 + 0.8 B_1 + 1.2 W_3 B_2 - 0.6 W_3)$; $Y = m_A(W) + e$ with $m_a(W) = 0.5 W_1^2 + 0.8 W_2 W_3 + 0.9 W_3 B_2 + 1(W_4 > 0.3) + 0.5 B_1 + a (1 + 0.5 B_2 + 0.4 W_1)$ and $e \sim (0.6 + 0.4 \lvert W_1 \rvert) N(0, 1)$, so the ATE is exactly 1.25. L2: the same $W$ and propensity with a binary outcome, $\operatorname{logit} P(Y = 1 \mid A, W) = c_0 + 0.5\, m_A(W)$, where $c_0$ sets $P(Y = 1) = 0.4$; its ATE is a Gauss-Hermite sum |
| pipelines | P-ok2: a cross-fitted `TMLE` with a degree-2 polynomial GLM and extremely randomized trees in the outcome Super Learner and a depth-2, 100-round gradient-boosting propensity. P-ok3: P-ok2 with the law's outcome basis added to the Super Learner. P-ok4: P-ok2's outcome with an early-stopped boosting propensity. P-qg: the law's outcome basis with a main-terms logistic propensity. P-mis: main-terms GLMs, whose estimate is biased. P-ins: an in-sample random-forest outcome, whose standard error falls short |
| arms | one sample per index from each arm's own seed block, read by the test as shipped (`ReassignmentLaw()`, $R = 400$). L1 at $n = 1000$ and $4000$: P-mis (30), P-qg (120), P-ok2 (80), and P-ok4 (80) at 4000. L2 at $n = 4000$: P-mis (30), P-qg (120), P-ok3 and P-ok4 (80 each). L2 at $n = 1000$: P-qg (120) and P-mis (30); at $n = 2000$, P-qg and P-mis (30 each). P-ins on L1 at $n = 1000$ (30) |
| false alarm | a sample on which the user would see `passed is False`: any of the three readings wholly outside its band. Each false-alarm gate's cap (5 of 80, 7 of 120) keeps the family-wise pass probability of the nine gates at least 0.95 when every valid pipeline false-alarms on 2% of samples |
| controls | c1: P-mis with the generated propensity forced to cross-fitted main terms must fail its detection rules. c2: P-qg's readings without the withheld variance must exceed the false-alarm cap |
| entries | direct simulations (2,000 draws) of P-ok2, P-ok4, P-qg and P-mis on L1 at $n = 4000$ and of P-mis on L2 at $n = 2000$, before their arms. A witness enters when its bias and coverage intervals lie inside the bands |
| primary rows | P-ok2 on L1 at $n = 1000$ and P-ok3 on L2 at $n = 4000$, 1,000 draws each against the exact ATE: sanity rows on the laws that no verdict reads |
| seeds | the run at `seed=20271306`; the primary phase at `seed=20271308` and `resampling_seed=20271309`, disjoint from every seed the run drew |
| policy | `reporting` |

The laws, pipelines, rules, counts and seeds were fixed before the run in
`tests/studies/learner_assessment_reassignment.py`, and
`tests/unit/test_learner_assessment_reassignment_design.py` pins the design numbers. The run's rows
are committed in `tests/canonical/learner_assessment_reassignment/run`. The property rows map
them without refitting (`tests/studies/learner_assessment_reassignment_properties.py`), and the
primary phase is declared in `tests/studies/learner_assessment_reassignment_record.py`, which
stated its expected readings before it ran.

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| law L1: four normal covariates and two fair coins, a propensity with a W3 B2 interaction, a nonlinear heteroscedastic continuous outcome, n = 1,000 | `ate` | the average treatment effect, exactly 1.25 under L1 and a Gauss-Hermite sum under L2 | `cleverly` cross-fitted `TMLE` of the reassignment study's centre pipeline (P-ok2 on L1: a Super Learner outcome of a degree-2 GLM and extremely randomized trees, a depth-2 gradient boosting propensity; P-ok3 on L2: the same library with L1's outcome basis added), the primary phase of the reassignment study: a sanity row on the law | 0.0026 to 0.0191 | 0.9720 | 1.0282 | pass |
| law L2: L1's covariates and propensity with a binary outcome whose logit is 0.5 times L1's outcome mean plus the intercept that sets P(Y = 1) = 0.4, n = 4,000 | `ate` | the average treatment effect, exactly 1.25 under L1 and a Gauss-Hermite sum under L2 | `cleverly` cross-fitted `TMLE` of the reassignment study's centre pipeline (P-ok2 on L1: a Super Learner outcome of a degree-2 GLM and extremely randomized trees, a depth-2 gradient boosting propensity; P-ok3 on L2: the same library with L1's outcome basis added), the primary phase of the reassignment study: a sanity row on the law | -0.0013 to 0.0021 | 0.9660 | 1.0735 | pass |
<!-- /generated -->

## Theory properties

| family | what it asks | how it fails |
| --- | --- | --- |
| `reassignment_rules` | on valid pipelines, at most 5 confident fails of 80 or 7 of 120 per gated arm (G2, G3, B2, B3, B5); P-mis detected with a right-signed fail on at least 21 of 30 samples (G1, B1) and its mean bias kept within its reference (G4, B4); P-ins's SE ratio below its band on at least 21 of 30 (S6) | a count above its cap or below its minimum; or a control (c1, c2) that does not fail as declared, which would mean the rule cannot see what it gates |
| `reassignment_readings` | every arm's per-sample bias, SE-ratio and coverage readings, its failed refits, and c2's plain readings | reported with no verdict; the rules read them |
| `reassignment_entries` | each entry simulation's bias, coverage and SE ratio on the real law | reported with no verdict; the false-alarm rules read their statuses |

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `reassignment_entries` | `L1-4000-P-mis__direct` | diagnostic | P-mis, a main-terms outcome and propensity, whose estimate is biased: its estimate and SE on 2,000 direct draws of L1 at n = 4,000 | reported with no verdict | bias 0.2810 to 0.2928 (2.8078 SD), coverage 0.1580, SE ratio 0.8902 | reported |
| `reassignment_entries` | `L1-4000-P-ok2__direct` | diagnostic | P-ok2, a cross-fitted Super Learner outcome with a gradient-boosting propensity: its estimate and SE on 2,000 direct draws of L1 at n = 4,000 | reported with no verdict | bias 0.0012 to 0.0073 (0.0816 SD), coverage 0.9170, SE ratio 0.8927 | reported |
| `reassignment_entries` | `L1-4000-P-ok4__direct` | diagnostic | P-ok4, P-ok2 with an early-stopped gradient-boosting propensity: its estimate and SE on 2,000 direct draws of L1 at n = 4,000 | reported with no verdict | bias 0.0024 to 0.0089 (0.0995 SD), coverage 0.9360, SE ratio 0.9843 | reported |
| `reassignment_entries` | `L1-4000-P-qg__direct` | diagnostic | P-qg, the law's outcome basis with a main-terms logistic propensity: its estimate and SE on 2,000 direct draws of L1 at n = 4,000 | reported with no verdict | bias -0.0027 to 0.0034 (0.0064 SD), coverage 0.9215, SE ratio 0.9209 | reported |
| `reassignment_entries` | `L2-2000-P-mis__direct` | diagnostic | P-mis, a main-terms outcome and propensity, whose estimate is biased: its estimate and SE on 2,000 direct draws of L2 at n = 2,000 | reported with no verdict | bias 0.0269 to 0.0305 (0.9155 SD), coverage 0.8265, SE ratio 0.9874 | reported |
| `reassignment_readings` | `L1-1000-P-ins__bias` | diagnostic | P-ins, an in-sample random-forest outcome, whose SE falls short, on L1 at n = 1,000: the bias reading in SD units and whether its interval lies wholly outside its band | reported with no verdict | 30 of 30 samples outside the band, mean reading 1.8003 | reported |
| `reassignment_readings` | `L1-1000-P-ins__coverage` | diagnostic | P-ins, an in-sample random-forest outcome, whose SE falls short, on L1 at n = 1,000: the coverage reading and whether its interval lies wholly outside its band | reported with no verdict | 30 of 30 samples outside the band, mean reading 0.2697 | reported |
| `reassignment_readings` | `L1-1000-P-ins__failed_refits` | diagnostic | P-ins, an in-sample random-forest outcome, whose SE falls short, on L1 at n = 1,000: the refits that failed, and whether the tool withheld its verdict | reported with no verdict | 0 of 30 samples withheld for failed refits | reported |
| `reassignment_readings` | `L1-1000-P-ins__se_ratio` | diagnostic | P-ins, an in-sample random-forest outcome, whose SE falls short, on L1 at n = 1,000: the SE-ratio reading and whether its interval lies wholly outside its band | reported with no verdict | 30 of 30 samples outside the band, mean reading 0.5650 | reported |
| `reassignment_readings` | `L1-1000-P-mis-main__bias` | diagnostic | P-mis, a main-terms outcome and propensity, whose estimate is biased, its propensity forced to main terms, on L1 at n = 1,000: the bias reading in SD units and whether its interval lies wholly outside its band | reported with no verdict | 0 of 30 samples outside the band, mean reading 0.0034 | reported |
| `reassignment_readings` | `L1-1000-P-mis-main__coverage` | diagnostic | P-mis, a main-terms outcome and propensity, whose estimate is biased, its propensity forced to main terms, on L1 at n = 1,000: the coverage reading and whether its interval lies wholly outside its band | reported with no verdict | 0 of 30 samples outside the band, mean reading 0.9321 | reported |
| `reassignment_readings` | `L1-1000-P-mis-main__failed_refits` | diagnostic | P-mis, a main-terms outcome and propensity, whose estimate is biased, its propensity forced to main terms, on L1 at n = 1,000: the refits that failed, and whether the tool withheld its verdict | reported with no verdict | 0 of 30 samples withheld for failed refits | reported |
| `reassignment_readings` | `L1-1000-P-mis-main__se_ratio` | diagnostic | P-mis, a main-terms outcome and propensity, whose estimate is biased, its propensity forced to main terms, on L1 at n = 1,000: the SE-ratio reading and whether its interval lies wholly outside its band | reported with no verdict | 0 of 30 samples outside the band, mean reading 0.9402 | reported |
| `reassignment_readings` | `L1-1000-P-mis__bias` | diagnostic | P-mis, a main-terms outcome and propensity, whose estimate is biased, on L1 at n = 1,000: the bias reading in SD units and whether its interval lies wholly outside its band | reported with no verdict | 27 of 30 samples outside the band, mean reading 1.4707 | reported |
| `reassignment_readings` | `L1-1000-P-mis__coverage` | diagnostic | P-mis, a main-terms outcome and propensity, whose estimate is biased, on L1 at n = 1,000: the coverage reading and whether its interval lies wholly outside its band | reported with no verdict | 26 of 30 samples outside the band, mean reading 0.6423 | reported |
| `reassignment_readings` | `L1-1000-P-mis__failed_refits` | diagnostic | P-mis, a main-terms outcome and propensity, whose estimate is biased, on L1 at n = 1,000: the refits that failed, and whether the tool withheld its verdict | reported with no verdict | 0 of 30 samples withheld for failed refits | reported |
| `reassignment_readings` | `L1-1000-P-mis__se_ratio` | diagnostic | P-mis, a main-terms outcome and propensity, whose estimate is biased, on L1 at n = 1,000: the SE-ratio reading and whether its interval lies wholly outside its band | reported with no verdict | 0 of 30 samples outside the band, mean reading 0.9632 | reported |
| `reassignment_readings` | `L1-1000-P-ok2__bias` | diagnostic | P-ok2, a cross-fitted Super Learner outcome with a gradient-boosting propensity, on L1 at n = 1,000: the bias reading in SD units and whether its interval lies wholly outside its band | reported with no verdict | 0 of 80 samples outside the band, mean reading 0.0692 | reported |
| `reassignment_readings` | `L1-1000-P-ok2__coverage` | diagnostic | P-ok2, a cross-fitted Super Learner outcome with a gradient-boosting propensity, on L1 at n = 1,000: the coverage reading and whether its interval lies wholly outside its band | reported with no verdict | 0 of 80 samples outside the band, mean reading 0.9430 | reported |
| `reassignment_readings` | `L1-1000-P-ok2__failed_refits` | diagnostic | P-ok2, a cross-fitted Super Learner outcome with a gradient-boosting propensity, on L1 at n = 1,000: the refits that failed, and whether the tool withheld its verdict | reported with no verdict | 0 of 80 samples withheld for failed refits | reported |
| `reassignment_readings` | `L1-1000-P-ok2__se_ratio` | diagnostic | P-ok2, a cross-fitted Super Learner outcome with a gradient-boosting propensity, on L1 at n = 1,000: the SE-ratio reading and whether its interval lies wholly outside its band | reported with no verdict | 0 of 80 samples outside the band, mean reading 0.9948 | reported |
| `reassignment_readings` | `L1-1000-P-qg__bias` | diagnostic | P-qg, the law's outcome basis with a main-terms logistic propensity, on L1 at n = 1,000: the bias reading in SD units and whether its interval lies wholly outside its band | reported with no verdict | 0 of 120 samples outside the band, mean reading -0.0070 | reported |
| `reassignment_readings` | `L1-1000-P-qg__coverage` | diagnostic | P-qg, the law's outcome basis with a main-terms logistic propensity, on L1 at n = 1,000: the coverage reading and whether its interval lies wholly outside its band | reported with no verdict | 0 of 120 samples outside the band, mean reading 0.9367 | reported |
| `reassignment_readings` | `L1-1000-P-qg__failed_refits` | diagnostic | P-qg, the law's outcome basis with a main-terms logistic propensity, on L1 at n = 1,000: the refits that failed, and whether the tool withheld its verdict | reported with no verdict | 0 of 120 samples withheld for failed refits | reported |
| `reassignment_readings` | `L1-1000-P-qg__plain_bias` | diagnostic | P-qg, the law's outcome basis with a main-terms logistic propensity, on L1 at n = 1,000: the plain bias reading, without the withheld variance | reported with no verdict | 22 of 120 samples outside the band, mean reading -0.0070 | reported |
| `reassignment_readings` | `L1-1000-P-qg__plain_coverage` | diagnostic | P-qg, the law's outcome basis with a main-terms logistic propensity, on L1 at n = 1,000: the plain coverage reading, without the jitter | reported with no verdict | 0 of 120 samples outside the band, mean reading 0.9367 | reported |
| `reassignment_readings` | `L1-1000-P-qg__se_ratio` | diagnostic | P-qg, the law's outcome basis with a main-terms logistic propensity, on L1 at n = 1,000: the SE-ratio reading and whether its interval lies wholly outside its band | reported with no verdict | 0 of 120 samples outside the band, mean reading 0.9718 | reported |
| `reassignment_readings` | `L1-4000-P-mis-main__bias` | diagnostic | P-mis, a main-terms outcome and propensity, whose estimate is biased, its propensity forced to main terms, on L1 at n = 4,000: the bias reading in SD units and whether its interval lies wholly outside its band | reported with no verdict | 0 of 30 samples outside the band, mean reading 0.0370 | reported |
| `reassignment_readings` | `L1-4000-P-mis-main__coverage` | diagnostic | P-mis, a main-terms outcome and propensity, whose estimate is biased, its propensity forced to main terms, on L1 at n = 4,000: the coverage reading and whether its interval lies wholly outside its band | reported with no verdict | 0 of 30 samples outside the band, mean reading 0.9297 | reported |
| `reassignment_readings` | `L1-4000-P-mis-main__failed_refits` | diagnostic | P-mis, a main-terms outcome and propensity, whose estimate is biased, its propensity forced to main terms, on L1 at n = 4,000: the refits that failed, and whether the tool withheld its verdict | reported with no verdict | 0 of 30 samples withheld for failed refits | reported |
| `reassignment_readings` | `L1-4000-P-mis-main__se_ratio` | diagnostic | P-mis, a main-terms outcome and propensity, whose estimate is biased, its propensity forced to main terms, on L1 at n = 4,000: the SE-ratio reading and whether its interval lies wholly outside its band | reported with no verdict | 0 of 30 samples outside the band, mean reading 0.9372 | reported |
| `reassignment_readings` | `L1-4000-P-mis__bias` | diagnostic | P-mis, a main-terms outcome and propensity, whose estimate is biased, on L1 at n = 4,000: the bias reading in SD units and whether its interval lies wholly outside its band | reported with no verdict | 30 of 30 samples outside the band, mean reading 2.6475 | reported |
| `reassignment_readings` | `L1-4000-P-mis__coverage` | diagnostic | P-mis, a main-terms outcome and propensity, whose estimate is biased, on L1 at n = 4,000: the coverage reading and whether its interval lies wholly outside its band | reported with no verdict | 30 of 30 samples outside the band, mean reading 0.2559 | reported |
| `reassignment_readings` | `L1-4000-P-mis__failed_refits` | diagnostic | P-mis, a main-terms outcome and propensity, whose estimate is biased, on L1 at n = 4,000: the refits that failed, and whether the tool withheld its verdict | reported with no verdict | 0 of 30 samples withheld for failed refits | reported |
| `reassignment_readings` | `L1-4000-P-mis__se_ratio` | diagnostic | P-mis, a main-terms outcome and propensity, whose estimate is biased, on L1 at n = 4,000: the SE-ratio reading and whether its interval lies wholly outside its band | reported with no verdict | 0 of 30 samples outside the band, mean reading 0.9418 | reported |
| `reassignment_readings` | `L1-4000-P-ok2__bias` | diagnostic | P-ok2, a cross-fitted Super Learner outcome with a gradient-boosting propensity, on L1 at n = 4,000: the bias reading in SD units and whether its interval lies wholly outside its band | reported with no verdict | 0 of 80 samples outside the band, mean reading 0.0898 | reported |
| `reassignment_readings` | `L1-4000-P-ok2__coverage` | diagnostic | P-ok2, a cross-fitted Super Learner outcome with a gradient-boosting propensity, on L1 at n = 4,000: the coverage reading and whether its interval lies wholly outside its band | reported with no verdict | 0 of 80 samples outside the band, mean reading 0.9195 | reported |
| `reassignment_readings` | `L1-4000-P-ok2__failed_refits` | diagnostic | P-ok2, a cross-fitted Super Learner outcome with a gradient-boosting propensity, on L1 at n = 4,000: the refits that failed, and whether the tool withheld its verdict | reported with no verdict | 0 of 80 samples withheld for failed refits | reported |
| `reassignment_readings` | `L1-4000-P-ok2__se_ratio` | diagnostic | P-ok2, a cross-fitted Super Learner outcome with a gradient-boosting propensity, on L1 at n = 4,000: the SE-ratio reading and whether its interval lies wholly outside its band | reported with no verdict | 0 of 80 samples outside the band, mean reading 0.8935 | reported |
| `reassignment_readings` | `L1-4000-P-ok4__bias` | diagnostic | P-ok4, P-ok2 with an early-stopped gradient-boosting propensity, on L1 at n = 4,000: the bias reading in SD units and whether its interval lies wholly outside its band | reported with no verdict | 0 of 80 samples outside the band, mean reading 0.0669 | reported |
| `reassignment_readings` | `L1-4000-P-ok4__coverage` | diagnostic | P-ok4, P-ok2 with an early-stopped gradient-boosting propensity, on L1 at n = 4,000: the coverage reading and whether its interval lies wholly outside its band | reported with no verdict | 0 of 80 samples outside the band, mean reading 0.9424 | reported |
| `reassignment_readings` | `L1-4000-P-ok4__failed_refits` | diagnostic | P-ok4, P-ok2 with an early-stopped gradient-boosting propensity, on L1 at n = 4,000: the refits that failed, and whether the tool withheld its verdict | reported with no verdict | 0 of 80 samples withheld for failed refits | reported |
| `reassignment_readings` | `L1-4000-P-ok4__se_ratio` | diagnostic | P-ok4, P-ok2 with an early-stopped gradient-boosting propensity, on L1 at n = 4,000: the SE-ratio reading and whether its interval lies wholly outside its band | reported with no verdict | 0 of 80 samples outside the band, mean reading 1.0035 | reported |
| `reassignment_readings` | `L1-4000-P-qg__bias` | diagnostic | P-qg, the law's outcome basis with a main-terms logistic propensity, on L1 at n = 4,000: the bias reading in SD units and whether its interval lies wholly outside its band | reported with no verdict | 0 of 120 samples outside the band, mean reading -0.0374 | reported |
| `reassignment_readings` | `L1-4000-P-qg__coverage` | diagnostic | P-qg, the law's outcome basis with a main-terms logistic propensity, on L1 at n = 4,000: the coverage reading and whether its interval lies wholly outside its band | reported with no verdict | 0 of 120 samples outside the band, mean reading 0.9295 | reported |
| `reassignment_readings` | `L1-4000-P-qg__failed_refits` | diagnostic | P-qg, the law's outcome basis with a main-terms logistic propensity, on L1 at n = 4,000: the refits that failed, and whether the tool withheld its verdict | reported with no verdict | 0 of 120 samples withheld for failed refits | reported |
| `reassignment_readings` | `L1-4000-P-qg__plain_bias` | diagnostic | P-qg, the law's outcome basis with a main-terms logistic propensity, on L1 at n = 4,000: the plain bias reading, without the withheld variance | reported with no verdict | 17 of 120 samples outside the band, mean reading -0.0374 | reported |
| `reassignment_readings` | `L1-4000-P-qg__plain_coverage` | diagnostic | P-qg, the law's outcome basis with a main-terms logistic propensity, on L1 at n = 4,000: the plain coverage reading, without the jitter | reported with no verdict | 0 of 120 samples outside the band, mean reading 0.9295 | reported |
| `reassignment_readings` | `L1-4000-P-qg__se_ratio` | diagnostic | P-qg, the law's outcome basis with a main-terms logistic propensity, on L1 at n = 4,000: the SE-ratio reading and whether its interval lies wholly outside its band | reported with no verdict | 0 of 120 samples outside the band, mean reading 0.9488 | reported |
| `reassignment_readings` | `L2-1000-P-mis__bias` | diagnostic | P-mis, a main-terms outcome and propensity, whose estimate is biased, on L2 at n = 1,000: the bias reading in SD units and whether its interval lies wholly outside its band | reported with no verdict | 10 of 30 samples outside the band, mean reading 0.6004 | reported |
| `reassignment_readings` | `L2-1000-P-mis__coverage` | diagnostic | P-mis, a main-terms outcome and propensity, whose estimate is biased, on L2 at n = 1,000: the coverage reading and whether its interval lies wholly outside its band | reported with no verdict | 6 of 30 samples outside the band, mean reading 0.8874 | reported |
| `reassignment_readings` | `L2-1000-P-mis__failed_refits` | diagnostic | P-mis, a main-terms outcome and propensity, whose estimate is biased, on L2 at n = 1,000: the refits that failed, and whether the tool withheld its verdict | reported with no verdict | 0 of 30 samples withheld for failed refits | reported |
| `reassignment_readings` | `L2-1000-P-mis__se_ratio` | diagnostic | P-mis, a main-terms outcome and propensity, whose estimate is biased, on L2 at n = 1,000: the SE-ratio reading and whether its interval lies wholly outside its band | reported with no verdict | 0 of 30 samples outside the band, mean reading 0.9968 | reported |
| `reassignment_readings` | `L2-1000-P-qg__bias` | diagnostic | P-qg, the law's outcome basis with a main-terms logistic propensity, on L2 at n = 1,000: the bias reading in SD units and whether its interval lies wholly outside its band | reported with no verdict | 0 of 120 samples outside the band, mean reading -0.0278 | reported |
| `reassignment_readings` | `L2-1000-P-qg__coverage` | diagnostic | P-qg, the law's outcome basis with a main-terms logistic propensity, on L2 at n = 1,000: the coverage reading and whether its interval lies wholly outside its band | reported with no verdict | 0 of 120 samples outside the band, mean reading 0.9304 | reported |
| `reassignment_readings` | `L2-1000-P-qg__failed_refits` | diagnostic | P-qg, the law's outcome basis with a main-terms logistic propensity, on L2 at n = 1,000: the refits that failed, and whether the tool withheld its verdict | reported with no verdict | 0 of 120 samples withheld for failed refits | reported |
| `reassignment_readings` | `L2-1000-P-qg__se_ratio` | diagnostic | P-qg, the law's outcome basis with a main-terms logistic propensity, on L2 at n = 1,000: the SE-ratio reading and whether its interval lies wholly outside its band | reported with no verdict | 0 of 120 samples outside the band, mean reading 0.9684 | reported |
| `reassignment_readings` | `L2-2000-P-mis__bias` | diagnostic | P-mis, a main-terms outcome and propensity, whose estimate is biased, on L2 at n = 2,000: the bias reading in SD units and whether its interval lies wholly outside its band | reported with no verdict | 17 of 30 samples outside the band, mean reading 0.7017 | reported |
| `reassignment_readings` | `L2-2000-P-mis__coverage` | diagnostic | P-mis, a main-terms outcome and propensity, whose estimate is biased, on L2 at n = 2,000: the coverage reading and whether its interval lies wholly outside its band | reported with no verdict | 10 of 30 samples outside the band, mean reading 0.8711 | reported |
| `reassignment_readings` | `L2-2000-P-mis__failed_refits` | diagnostic | P-mis, a main-terms outcome and propensity, whose estimate is biased, on L2 at n = 2,000: the refits that failed, and whether the tool withheld its verdict | reported with no verdict | 0 of 30 samples withheld for failed refits | reported |
| `reassignment_readings` | `L2-2000-P-mis__se_ratio` | diagnostic | P-mis, a main-terms outcome and propensity, whose estimate is biased, on L2 at n = 2,000: the SE-ratio reading and whether its interval lies wholly outside its band | reported with no verdict | 0 of 30 samples outside the band, mean reading 0.9852 | reported |
| `reassignment_readings` | `L2-2000-P-qg__bias` | diagnostic | P-qg, the law's outcome basis with a main-terms logistic propensity, on L2 at n = 2,000: the bias reading in SD units and whether its interval lies wholly outside its band | reported with no verdict | 0 of 30 samples outside the band, mean reading -0.0859 | reported |
| `reassignment_readings` | `L2-2000-P-qg__coverage` | diagnostic | P-qg, the law's outcome basis with a main-terms logistic propensity, on L2 at n = 2,000: the coverage reading and whether its interval lies wholly outside its band | reported with no verdict | 0 of 30 samples outside the band, mean reading 0.9316 | reported |
| `reassignment_readings` | `L2-2000-P-qg__failed_refits` | diagnostic | P-qg, the law's outcome basis with a main-terms logistic propensity, on L2 at n = 2,000: the refits that failed, and whether the tool withheld its verdict | reported with no verdict | 0 of 30 samples withheld for failed refits | reported |
| `reassignment_readings` | `L2-2000-P-qg__se_ratio` | diagnostic | P-qg, the law's outcome basis with a main-terms logistic propensity, on L2 at n = 2,000: the SE-ratio reading and whether its interval lies wholly outside its band | reported with no verdict | 0 of 30 samples outside the band, mean reading 0.9530 | reported |
| `reassignment_readings` | `L2-4000-P-mis-main__bias` | diagnostic | P-mis, a main-terms outcome and propensity, whose estimate is biased, its propensity forced to main terms, on L2 at n = 4,000: the bias reading in SD units and whether its interval lies wholly outside its band | reported with no verdict | 0 of 30 samples outside the band, mean reading 0.0125 | reported |
| `reassignment_readings` | `L2-4000-P-mis-main__coverage` | diagnostic | P-mis, a main-terms outcome and propensity, whose estimate is biased, its propensity forced to main terms, on L2 at n = 4,000: the coverage reading and whether its interval lies wholly outside its band | reported with no verdict | 0 of 30 samples outside the band, mean reading 0.9385 | reported |
| `reassignment_readings` | `L2-4000-P-mis-main__failed_refits` | diagnostic | P-mis, a main-terms outcome and propensity, whose estimate is biased, its propensity forced to main terms, on L2 at n = 4,000: the refits that failed, and whether the tool withheld its verdict | reported with no verdict | 0 of 30 samples withheld for failed refits | reported |
| `reassignment_readings` | `L2-4000-P-mis-main__se_ratio` | diagnostic | P-mis, a main-terms outcome and propensity, whose estimate is biased, its propensity forced to main terms, on L2 at n = 4,000: the SE-ratio reading and whether its interval lies wholly outside its band | reported with no verdict | 0 of 30 samples outside the band, mean reading 0.9804 | reported |
| `reassignment_readings` | `L2-4000-P-mis__bias` | diagnostic | P-mis, a main-terms outcome and propensity, whose estimate is biased, on L2 at n = 4,000: the bias reading in SD units and whether its interval lies wholly outside its band | reported with no verdict | 27 of 30 samples outside the band, mean reading 0.9877 | reported |
| `reassignment_readings` | `L2-4000-P-mis__coverage` | diagnostic | P-mis, a main-terms outcome and propensity, whose estimate is biased, on L2 at n = 4,000: the coverage reading and whether its interval lies wholly outside its band | reported with no verdict | 20 of 30 samples outside the band, mean reading 0.8042 | reported |
| `reassignment_readings` | `L2-4000-P-mis__failed_refits` | diagnostic | P-mis, a main-terms outcome and propensity, whose estimate is biased, on L2 at n = 4,000: the refits that failed, and whether the tool withheld its verdict | reported with no verdict | 0 of 30 samples withheld for failed refits | reported |
| `reassignment_readings` | `L2-4000-P-mis__se_ratio` | diagnostic | P-mis, a main-terms outcome and propensity, whose estimate is biased, on L2 at n = 4,000: the SE-ratio reading and whether its interval lies wholly outside its band | reported with no verdict | 0 of 30 samples outside the band, mean reading 0.9689 | reported |
| `reassignment_readings` | `L2-4000-P-ok3__bias` | diagnostic | P-ok3, P-ok2 with the law's outcome basis in the Super Learner, on L2 at n = 4,000: the bias reading in SD units and whether its interval lies wholly outside its band | reported with no verdict | 0 of 80 samples outside the band, mean reading -0.1378 | reported |
| `reassignment_readings` | `L2-4000-P-ok3__coverage` | diagnostic | P-ok3, P-ok2 with the law's outcome basis in the Super Learner, on L2 at n = 4,000: the coverage reading and whether its interval lies wholly outside its band | reported with no verdict | 0 of 80 samples outside the band, mean reading 0.9199 | reported |
| `reassignment_readings` | `L2-4000-P-ok3__failed_refits` | diagnostic | P-ok3, P-ok2 with the law's outcome basis in the Super Learner, on L2 at n = 4,000: the refits that failed, and whether the tool withheld its verdict | reported with no verdict | 0 of 80 samples withheld for failed refits | reported |
| `reassignment_readings` | `L2-4000-P-ok3__se_ratio` | diagnostic | P-ok3, P-ok2 with the law's outcome basis in the Super Learner, on L2 at n = 4,000: the SE-ratio reading and whether its interval lies wholly outside its band | reported with no verdict | 0 of 80 samples outside the band, mean reading 0.9126 | reported |
| `reassignment_readings` | `L2-4000-P-ok4__bias` | diagnostic | P-ok4, P-ok2 with an early-stopped gradient-boosting propensity, on L2 at n = 4,000: the bias reading in SD units and whether its interval lies wholly outside its band | reported with no verdict | 0 of 80 samples outside the band, mean reading 0.0016 | reported |
| `reassignment_readings` | `L2-4000-P-ok4__coverage` | diagnostic | P-ok4, P-ok2 with an early-stopped gradient-boosting propensity, on L2 at n = 4,000: the coverage reading and whether its interval lies wholly outside its band | reported with no verdict | 0 of 80 samples outside the band, mean reading 0.9380 | reported |
| `reassignment_readings` | `L2-4000-P-ok4__failed_refits` | diagnostic | P-ok4, P-ok2 with an early-stopped gradient-boosting propensity, on L2 at n = 4,000: the refits that failed, and whether the tool withheld its verdict | reported with no verdict | 0 of 80 samples withheld for failed refits | reported |
| `reassignment_readings` | `L2-4000-P-ok4__se_ratio` | diagnostic | P-ok4, P-ok2 with an early-stopped gradient-boosting propensity, on L2 at n = 4,000: the SE-ratio reading and whether its interval lies wholly outside its band | reported with no verdict | 0 of 80 samples outside the band, mean reading 0.9910 | reported |
| `reassignment_readings` | `L2-4000-P-qg__bias` | diagnostic | P-qg, the law's outcome basis with a main-terms logistic propensity, on L2 at n = 4,000: the bias reading in SD units and whether its interval lies wholly outside its band | reported with no verdict | 0 of 120 samples outside the band, mean reading -0.1107 | reported |
| `reassignment_readings` | `L2-4000-P-qg__coverage` | diagnostic | P-qg, the law's outcome basis with a main-terms logistic propensity, on L2 at n = 4,000: the coverage reading and whether its interval lies wholly outside its band | reported with no verdict | 0 of 120 samples outside the band, mean reading 0.9337 | reported |
| `reassignment_readings` | `L2-4000-P-qg__failed_refits` | diagnostic | P-qg, the law's outcome basis with a main-terms logistic propensity, on L2 at n = 4,000: the refits that failed, and whether the tool withheld its verdict | reported with no verdict | 0 of 120 samples withheld for failed refits | reported |
| `reassignment_readings` | `L2-4000-P-qg__se_ratio` | diagnostic | P-qg, the law's outcome basis with a main-terms logistic propensity, on L2 at n = 4,000: the SE-ratio reading and whether its interval lies wholly outside its band | reported with no verdict | 0 of 120 samples outside the band, mean reading 0.9578 | reported |
| `reassignment_rules` | `L1-1000-P-ins__below` | positive | P-ins, an in-sample random-forest outcome, whose SE falls short, on L1 at n = 1,000, 30 samples: whether the sample's SE ratio lies wholly below its band, and the ratio | S6: at least 21 of 30 samples an SE ratio wholly below its band | 30 of 30 samples | pass |
| `reassignment_rules` | `L1-1000-P-mis-main__c1` | positive | P-mis, a main-terms outcome and propensity, whose estimate is biased, its propensity forced to main terms, on L1 at n = 1,000, 30 samples: whether the sample is a confident fail in P-mis's direction or withheld | c1: with the propensity forced to main terms, fails both G1's and G4's rules (a control that must fail) | 0 of 30 samples | pass |
| `reassignment_rules` | `L1-1000-P-mis__detect` | positive | P-mis, a main-terms outcome and propensity, whose estimate is biased, on L1 at n = 1,000, 30 samples: whether the sample is a confident fail in P-mis's direction, and its bias | G1: at least 21 of 30 samples a confident fail in P-mis's direction | 27 of 30 samples | pass |
| `reassignment_rules` | `L1-1000-P-mis__keep` | positive | P-mis, a main-terms outcome and propensity, whose estimate is biased, on L1 at n = 1,000, 30 samples: the sample's bias reading in SD units | G4: the mean bias's lower 95% limit at least a third of P-mis's true bias | 0 of 30 samples | pass |
| `reassignment_rules` | `L1-1000-P-ok2__false_alarm` | positive | P-ok2, a cross-fitted Super Learner outcome with a gradient-boosting propensity, on L1 at n = 1,000, 80 samples: whether the sample is a user-visible fail: a reading wholly outside its band | G2: at most 5 of 80 samples a user-visible fail | 0 of 80 samples | pass |
| `reassignment_rules` | `L1-1000-P-qg__false_alarm` | positive | P-qg, the law's outcome basis with a main-terms logistic propensity, on L1 at n = 1,000, 120 samples: whether the sample is a user-visible fail: a reading wholly outside its band | G3: at most 7 of 120 samples a user-visible fail | 0 of 120 samples | pass |
| `reassignment_rules` | `L1-1000-P-qg__plain_fail` | positive | P-qg, the law's outcome basis with a main-terms logistic propensity, on L1 at n = 1,000, 120 samples: whether the plain readings give a confident fail | c2: without the withheld variance and the jitter, more than 7 of 120 confident fails (a control that must fail) | 22 of 120 samples | pass |
| `reassignment_rules` | `L1-4000-P-mis-main__c1` | positive | P-mis, a main-terms outcome and propensity, whose estimate is biased, its propensity forced to main terms, on L1 at n = 4,000, 30 samples: whether the sample is a confident fail in P-mis's direction or withheld | c1: with the propensity forced to main terms, fails both G1's and G4's rules (a control that must fail) | 0 of 30 samples | pass |
| `reassignment_rules` | `L1-4000-P-mis__detect` | positive | P-mis, a main-terms outcome and propensity, whose estimate is biased, on L1 at n = 4,000, 30 samples: whether the sample is a confident fail in P-mis's direction, and its bias | G1: at least 21 of 30 samples a confident fail in P-mis's direction | 30 of 30 samples | pass |
| `reassignment_rules` | `L1-4000-P-mis__keep` | positive | P-mis, a main-terms outcome and propensity, whose estimate is biased, on L1 at n = 4,000, 30 samples: the sample's bias reading in SD units | G4: the mean bias's lower 95% limit at least a third of P-mis's true bias | 0 of 30 samples | pass |
| `reassignment_rules` | `L1-4000-P-ok2__false_alarm` | positive | P-ok2, a cross-fitted Super Learner outcome with a gradient-boosting propensity, on L1 at n = 4,000, 80 samples: whether the sample is a user-visible fail: a reading wholly outside its band | G2: at most 5 of 80 samples a user-visible fail | 0 of 80 samples | pass |
| `reassignment_rules` | `L1-4000-P-ok4__false_alarm` | positive | P-ok4, P-ok2 with an early-stopped gradient-boosting propensity, on L1 at n = 4,000, 80 samples: whether the sample is a user-visible fail: a reading wholly outside its band | G2: at most 5 of 80 samples a user-visible fail | 0 of 80 samples | pass |
| `reassignment_rules` | `L1-4000-P-qg__false_alarm` | positive | P-qg, the law's outcome basis with a main-terms logistic propensity, on L1 at n = 4,000, 120 samples: whether the sample is a user-visible fail: a reading wholly outside its band | G3: at most 7 of 120 samples a user-visible fail | 0 of 120 samples | pass |
| `reassignment_rules` | `L1-4000-P-qg__plain_fail` | positive | P-qg, the law's outcome basis with a main-terms logistic propensity, on L1 at n = 4,000, 120 samples: whether the plain readings give a confident fail | c2: without the withheld variance and the jitter, more than 7 of 120 confident fails (a control that must fail) | 17 of 120 samples | pass |
| `reassignment_rules` | `L2-1000-P-qg__false_alarm` | positive | P-qg, the law's outcome basis with a main-terms logistic propensity, on L2 at n = 1,000, 120 samples: whether the sample is a user-visible fail: a reading wholly outside its band | B5: at most 7 of 120 samples a user-visible fail | 0 of 120 samples | pass |
| `reassignment_rules` | `L2-4000-P-mis-main__c1` | positive | P-mis, a main-terms outcome and propensity, whose estimate is biased, its propensity forced to main terms, on L2 at n = 4,000, 30 samples: whether the sample is a confident fail in P-mis's direction or withheld | c1: with the propensity forced to main terms, fails both B1's and B4's rules (a control that must fail) | 0 of 30 samples | pass |
| `reassignment_rules` | `L2-4000-P-mis__detect` | positive | P-mis, a main-terms outcome and propensity, whose estimate is biased, on L2 at n = 4,000, 30 samples: whether the sample is a confident fail in P-mis's direction, and its bias | B1: at least 21 of 30 samples a confident fail in P-mis's direction | 27 of 30 samples | pass |
| `reassignment_rules` | `L2-4000-P-mis__keep` | positive | P-mis, a main-terms outcome and propensity, whose estimate is biased, on L2 at n = 4,000, 30 samples: the sample's bias reading in SD units | B4: the mean bias's lower 95% limit at least a third of P-mis's true bias | 0 of 30 samples | pass |
| `reassignment_rules` | `L2-4000-P-ok3__false_alarm` | positive | P-ok3, P-ok2 with the law's outcome basis in the Super Learner, on L2 at n = 4,000, 80 samples: whether the sample is a user-visible fail: a reading wholly outside its band | B2: at most 5 of 80 samples a user-visible fail | 0 of 80 samples | pass |
| `reassignment_rules` | `L2-4000-P-ok4__false_alarm` | positive | P-ok4, P-ok2 with an early-stopped gradient-boosting propensity, on L2 at n = 4,000, 80 samples: whether the sample is a user-visible fail: a reading wholly outside its band | B2: at most 5 of 80 samples a user-visible fail | 0 of 80 samples | pass |
| `reassignment_rules` | `L2-4000-P-qg__false_alarm` | positive | P-qg, the law's outcome basis with a main-terms logistic propensity, on L2 at n = 4,000, 120 samples: whether the sample is a user-visible fail: a reading wholly outside its band | B3: at most 7 of 120 samples a user-visible fail | 0 of 120 samples | pass |
<!-- /generated -->

## Result

Every rule of the run held, and both controls failed as required.

No valid pipeline gave a false alarm. Each of the nine gated arms of P-ok2, P-ok3, P-ok4 and
P-qg read 0 confident fails, on 80 or 120 samples, at both sizes of L1 and at both gated sizes of
L2. The misspecified P-mis was detected on 27 of 30 samples on L1 at $n = 1000$, 30 of 30 at
$n = 4000$, and 27 of 30 on L2 at $n = 4000$. P-ins's standard-error ratio lay below its band on
30 of 30 samples. Control c1 detected nothing, and c2's plain readings failed 22 and 17 of 120
samples, above the cap of 7: the withheld variance is what keeps the valid pipelines' readings
inside their bands.

Both primary rows hold their margins, in the rerun at release 0.2.12 on the same draws. P-ok2 on L1
at $n = 1000$ covers 0.972 with an SE ratio of 1.028. P-ok3 on L2 at $n = 4000$ covers 0.966 with an SE
ratio of 1.073. The release before it read L1 too wide, at 1.135.

The record had declared before the
first run that the L2 coverage row could be red, as the measured standard-error shortfall of the
fixed-capacity booster propensity; it was not. The rerun repeated the primary phase only. The rows of
the declared run, which the property table maps, are the earlier ones.

## Measured values

Names beginning `margin:` are thresholds declared before the run. Everything else is measured
from the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 1000 | primary replications |
| `n` | 1000 | observations per primary replication |
| `independent_tests_total` | 2 | primary tests against truth |
| `independent_tests_passed` | 2 | of those, passing |
| `paired_tests_total` | 0 | external comparisons declared |
| `paired_tests_passed` | 0 | external comparisons passing |
| `property_cells_total` | 21 | repeated-sampling property cells |
| `property_cells_passed` | 21 | cells whose own and family verdicts pass |
| `max_standardized_bias` | 0.1076 | largest absolute primary bias in empirical standard deviations |
| `min_coverage` | 0.9660 | lowest measured primary-study coverage |
| `summary[cleverly-learner-assessment-reassignment/L1/ate]:coverage` | 0.9720 | P-ok2's primary coverage on L1 at n = 1,000 |
| `summary[cleverly-learner-assessment-reassignment/L1/ate]:se_ratio` | 1.0282 | P-ok2's primary SE ratio on L1 at n = 1,000 |
| `summary[cleverly-learner-assessment-reassignment/L2/ate]:coverage` | 0.9660 | P-ok3's primary coverage on L2 at n = 4,000 |
| `summary[cleverly-learner-assessment-reassignment/L2/ate]:se_ratio` | 1.0735 | P-ok3's primary SE ratio on L2 at n = 4,000 |
| `properties[reassignment_rules/L1-1000-P-mis__detect]:rejection_rate` | 0.9000 | P-mis's detection rate on L1 at n = 1,000 (G1) |
| `properties[reassignment_rules/L1-4000-P-mis__detect]:rejection_rate` | 1 | P-mis's detection rate on L1 at n = 4,000 (G1) |
| `properties[reassignment_rules/L2-4000-P-mis__detect]:rejection_rate` | 0.9000 | P-mis's detection rate on L2 at n = 4,000 (B1) |
| `properties[reassignment_rules/L1-1000-P-ins__below]:rejection_rate` | 1 | share of P-ins's samples with an SE ratio below its band (S6) |
| `properties[reassignment_rules/L1-1000-P-ok2__false_alarm]:rejection_rate` | 0 | P-ok2's false-alarm rate on L1 at n = 1,000 (G2) |
| `properties[reassignment_rules/L2-4000-P-ok3__false_alarm]:rejection_rate` | 0 | P-ok3's false-alarm rate on L2 at n = 4,000 (B2) |
| `properties[reassignment_rules/L1-1000-P-qg__plain_fail]:rejection_rate` | 0.1833 | c2: P-qg's plain-reading fail rate on L1 at n = 1,000 |
| `properties[reassignment_rules/L1-4000-P-qg__plain_fail]:rejection_rate` | 0.1417 | c2: P-qg's plain-reading fail rate on L1 at n = 4,000 |
| `margin:confidence_level` | 0.9900 | confidence level of every Monte Carlo interval |
| `margin:alpha` | 0.0500 | nominal size of the reported intervals |
| `margin:bootstrap_replicates` | 10000 | resamples behind every bootstrap interval |
| `margin:nominal_coverage` | 0.9500 | nominal coverage those intervals claim |
| `margin:type_i_ceiling` | 0.1000 | type-I ceiling of the shared rules. No cell of this study reads it |
| `margin:minimum_power` | 0.8000 | rejection lower bound a power cell must clear. No cell of this study reads it; the ladder's floor of 0.80 is the study's own |
| `margin:standardized_bias` | 0.2500 | bias equivalence margin, in empirical standard deviations |
| `margin:coverage_floor` | 0.9000 | validity floor the coverage lower endpoint must clear |
| `margin:over_coverage_ceiling` | 0.9900 | above this, coverage is conservative rather than invalid |
| `margin:se_ratio_sanity_lower` | 0.8000 | SE-ratio screen, lower limit |
| `margin:se_ratio_sanity_upper` | 1.2000 | SE-ratio screen, upper limit |
| `margin:calibration_se_ratio_lower` | 0.9300 | calibration-cell SE-ratio band, lower limit. No cell of this study reads it |
| `margin:calibration_se_ratio_upper` | 1.0700 | calibration-cell SE-ratio band, upper limit. No cell of this study reads it |
| `margin:calibration_coverage_lower` | 0.9200 | calibration-cell coverage band, lower limit. No cell of this study reads it |
| `margin:calibration_coverage_upper` | 0.9800 | calibration-cell coverage band, upper limit. No cell of this study reads it |
| `margin:paired_difference` | 0.1500 | paired similarity margin, in pooled empirical standard deviations |
| `margin:rmse_noninferiority` | 1.1000 | largest external-comparison RMSE ratio bound |
| `margin:coverage_noninferiority` | -0.0250 | smallest external-comparison coverage difference bound |
| `margin:calibration_noninferiority` | 0.0500 | largest external-comparison calibration excess bound |
| `margin:root_n_slope` | -0.5000 | contraction rate root-n asymptotics predict |
| `margin:root_n_slope_lower` | -0.6250 | accepted root-n slope band, lower limit |
| `margin:root_n_slope_upper` | -0.3750 | accepted root-n slope band, upper limit |
| `margin:excluded_slope` | -0.2500 | slower rate a root-n interval must exclude |
| `margin:subject_failure_bound` | 0.0100 | share of `cleverly` fits a cell may lose |
| `margin:subject_failures_allowed` | 10 | `cleverly` fits a cell may lose |

## Limitations

| limitation | what it means for use |
| --- | --- |
| The row publishes under the reporting policy, not gated | The fast tier recomputes each verdict and does not fail on a red one |
| There is no cross-implementation evidence | No maintained package computes these readings |
| Two laws, point binary treatments and the ATE | A verdict reaches only the ATE of a cross-fitted `TMLE` fit inside the registered scope; every other fit gets readings. The law for a dose, an observation process and a cluster is not built |
| Unweighted rows and the default settings | A weighted fit, a declared `g_bounds=`, one-step targeting or targeting looser than the default gets readings only |
| The sizes the arms ran | A continuous outcome is covered from 1,000 to 4,000 rows and a binary one at 4,000, with no more covariates at a size than the arms of that size ran. A valid pipeline's product of nuisance errors can grow with $n$, so the false-alarm rate at a larger $n$ is unmeasured |
| Binary detection at $n = 1000$ was not measured | A binary fit at $n = 1000$ gets readings only, although none of P-qg's 120 samples there gave a false alarm |
| No reading states a pass | A sample with no confident fail is not evidence that the pipeline is valid |

## Reproduction

The [fixture README](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/learner_assessment_reassignment/README.md)
gives the regeneration command. The
[manifest](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/learner_assessment_reassignment/manifest.json)
records the seeds, margins, laws, source hashes, and result hashes of the primary phase, and the
[run's manifest](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/learner_assessment_reassignment/run/manifest.json)
those of the declared run. The
[replications](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/learner_assessment_reassignment/replicates.parquet)
and [property results](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/learner_assessment_reassignment/properties.csv)
carry every published row.
