# Synthetic datasets

The `make_*` generators draw synthetic data with known population quantities, for examples, tests,
and method studies. Each takes a size argument, a `seed`, and a dataframe `backend`, and returns the
frame with a dictionary of the known quantities.

Three functions serve the navigation program that the [examples](../examples/index.md) share.

| function | what it returns |
| --- | --- |
| `navigation_data` | the `make_nonlinear_bounded` draw, with the columns under the program's names |
| `navigation_protocol` | the `StudyProtocol` of the one-decision program |
| `longitudinal_navigation_protocol` | the `StudyProtocol` of the two-decision program |

`make_randomized_pilot` draws the randomized pilot of the
[randomized-pilot example](../examples/randomized-pilot.ipynb): a binary success outcome, an offer
drawn with a recorded chance by discharge-risk group (`PILOT_OFFER_CHANCES`), and the exact truths
of `randomized_pilot_truth`: the two arm means, the ATE, and the average effects among offered and
other patients (`att`, `atc`).

Two generators serve the [more contacts and more service time example](../examples/schedules-and-intensity.ipynb).
`make_contact_schedules` draws a 0-to-1 transition score and a three-level contact schedule
(`SCHEDULE_LEVELS`), and `contact_schedules_truth` gives the exact mean under each declared odds
change. `make_navigation_doses` draws a binary success outcome and two doses, navigator hours and
pharmacist minutes, and `navigation_doses_truth` gives the exact success share under each capped
raise in `DOSE_PLANS`.

Eight names serve the subscription-retailer program of the [offers tutorial](../examples/sequential-offers.ipynb).

| name | what it holds |
| --- | --- |
| `make_sequential_offers` | a long panel of three weekly offers, with the logged probabilities and the exact truth. `policy=` draws a deployment-check cohort |
| `offers_truth` | the exact week-4 share under each plan, and each contrast with no offers |
| `offers_protocol` | the `StudyProtocol` of the campaign |
| `win_back`, `win_back_then_ship` | the two dynamic rules, as functions of the week's engagement |
| `OFFER_PLANS`, `OFFER_LEVELS`, `OFFER_WEEKS` | the five plans by name, the three offer levels, and the number of weekly sends |

`make_sequential_offers` is not in `GENERATORS`, which holds generators of one wide frame with the
columns `Y` and `A`.

Seven names serve the [pricing tutorial](../examples/sequential-pricing.ipynb) of the same program.

| name | what it holds |
| --- | --- |
| `make_sequential_pricing` | a wide frame of three monthly renewal prices with engagement, the renewal, and the revenue, with the exact truth |
| `pricing_truth` | the exact mean renewal and revenue under each plan, each effect against the engine's own prices, and the decomposition of the effect by path |
| `pricing_protocol` | the `StudyProtocol` of the pricing question |
| `price_rise` | a plan that raises each price by a factor and keeps the engine's price where the raised price would leave the band |
| `PRICE_PLANS`, `PRICE_BANDS`, `PRICE_NODES` | the three plans by name, the price band of each month, and the number of monthly prices |

`make_sequential_pricing` is not in `GENERATORS` either. Its columns are `usage`, `engaged_1`,
`price_1`, `engaged_2`, `price_2`, `engaged_3`, `price_3`, `renewed`, and `revenue`.

Seven names serve the [weekly-outcomes tutorial](../examples/weekly-outcomes.ipynb) of the same
program, where the order of every week is the outcome.

| name | what it holds |
| --- | --- |
| `make_weekly_orders` | a wide frame of three weekly free-shipping offers with an order recorded each week, with the exact truths |
| `weekly_orders_truth` | the exact weekly order share under each plan and odds tilt, and each contrast |
| `weekly_orders_protocol` | the `StudyProtocol` of the weekly-orders question |
| `offer_after_no_order` | the win-back rule, as a function of last week's order |
| `ORDER_PLANS`, `ORDER_TILTS`, `ORDER_WEEKS` | the three plans by name, the two odds tilts, and the number of weekly sends |

`make_weekly_orders` is not in `GENERATORS` either. Its columns are `tenure`, `order_0`, and
`engaged_t`, `offer_t`, `tracked_t`, and `order_t` for each week `t` from 1 to 3.

`make_population_impact` draws the program data of the
[population-impact example](../examples/population-impact.ipynb): a binary top-box outcome with
unreturned surveys and a 7-day primary-care visit after the offer. `population_impact_truth` holds
its exact truths, including the population attributable risk and the controlled direct effect at
each visit level. `make_population_impact` is not in `GENERATORS`.

`make_discharge_practices` draws the program data of the
[discharge-practices example](../examples/ranking-exposures.ipynb): five discharge practices and
whether each patient stayed home for 30 days. The navigation offer makes a booked follow-up visit
more likely. `discharge_practices_truth` holds the exact effect of each practice with
the other practices held as they were and with the booking following the navigation offer, and
`PRACTICES` names the five practices in order. `discharge_practices_protocol` returns the study
description the ranking records. `make_discharge_practices` is not in `GENERATORS`.

Three functions serve the team readmission part of the
[discharge-to-readmission tutorial](../examples/discharge-to-readmission.ipynb).

| function | what it returns |
| --- | --- |
| `make_team_readmission` | a wide frame of patients in navigator teams: a discharge offer, a day-30 call, dropout, and readmission by day 90, with the exact truth |
| `team_readmission_truth` | the exact share readmitted by day 90 under one plan of offer and call |
| `team_readmission_protocol` | the `StudyProtocol` of the two-decision readmission question |

Four functions serve the [treatment-rules tutorial](../examples/treatment-rules.ipynb).

| function | what it returns |
| --- | --- |
| `make_treatment_rules` | a frame of patients with a need score, living alone, the navigation offer, and staying home for 30 days, with the exact value of offering to everyone, to no one, by the best rule, and under the recorded offers |
| `treatment_rule_value` | the exact share who stay home under any rule or random offer, written as the chance of an offer for each patient |
| `treatment_rule_effect` | the true difference in the chance of staying home, offered minus not, at each need score |
| `learned_rule_truth` | the true value of the fold rules of a learned-rule fit of these data |

Four names serve the [two-decision rules tutorial](../examples/two-decision-rules.ipynb).

| name | what it holds |
| --- | --- |
| `make_two_decision_rules` | a wide frame of patients through navigation at discharge, a day-14 self-care score, telemonitoring at day 14, dropout after each decision, and staying home through day 30, with the value of each fixed plan and of the best pair of rules, and the best rules' cutoffs |
| `TWO_DECISION_COLUMNS` | the `LTMLE.fit` roles of those columns |
| `learned_regimen_truth` | the true value of the fold rule pairs of a learned-regimen fit of these data |
| `two_decision_rules_protocol` | the `StudyProtocol` of the two-decision question |

Three functions serve the [subgroup-effects tutorial](../examples/subgroup-effects.ipynb).

| function | what it returns |
| --- | --- |
| `make_home_support` | a frame of patients with age, discharge risk, a living situation stored as text (`HOME_SUPPORT_LEVELS`: family, alone, paid carer), the navigation offer, a 7-day primary-care visit, and staying home for 30 days, with the exact truths |
| `home_support_truth` | the exact effect of the offer in each living situation, with the visit free or held at no or yes, the risk ratios, and the coefficients of four projections by the names a fit prints |
| `home_support_effect` | the true effect at any living situation and age, total or with the visit held |

`make_home_support` is not in `GENERATORS`.

Three functions serve the [separable-effects tutorial](../examples/separable-effects.ipynb).

| function | what it returns |
| --- | --- |
| `make_heart_failure` | a frame of patients sent home on no water pill, a standard dose or a high dose, with the day and code of the first event (readmission or death) or of leaving follow-up, and the exact risks for every pair of doses of the pill's two parts |
| `heart_failure_truth` | the exact risk of each event by each check when the part acting on readmission and the part acting on death are set to two doses, in either event order |
| `heart_failure_protocol` | the `StudyProtocol` of the separable-effects question |

Five names serve the [exact event times tutorial](../examples/exact-event-times.ipynb), and the
[plots tour](../examples/plots.ipynb) draws its exact-time patients from the same generator.

| name | what it holds |
| --- | --- |
| `make_exact_readmission` | a frame of patients offered navigation at discharge or not, with a risk score and the exact time and code of the first readmission, of death before any readmission, or of leaving follow-up, with the exact truths |
| `exact_readmission_truth` | the exact risk of each event by each time under each plan, their differences and ratios, the restricted mean time free of both events and the time lost to each, or the risk of readmission in a world where nobody dies |
| `exact_readmission_protocol` | the `StudyProtocol` of the exact-time question, derived from `longitudinal_navigation_protocol` |
| `EXACT_ARMS`, `EXACT_CAUSES` | the two plans and the two event codes |

The [readmission when death can come first](../examples/longitudinal-survival.ipynb) tutorial
draws its patients with `make_longitudinal_competing`, whose truth holds the exact risk of each
cause under four fixed plans. `competing_rule_truth` gives the same risk when the day-31 offer
follows a rule of the needs recorded before it.

```{eval-rst}
.. autosummary::
   :nosignatures:

   cleverly.datasets.available
   cleverly.datasets.make_linear_ate
   cleverly.datasets.make_nonlinear_ate
   cleverly.datasets.make_nonlinear_bounded
   cleverly.datasets.make_binary_outcome
   cleverly.datasets.make_multi_arm
   cleverly.datasets.make_heterogeneous
   cleverly.datasets.make_instrument
   cleverly.datasets.make_shift_dose
   cleverly.datasets.make_missing_outcome
   cleverly.datasets.make_missing_outcome_binary
   cleverly.datasets.make_missing_outcome_bounded
   cleverly.datasets.make_cde
   cleverly.datasets.make_clustered
   cleverly.datasets.make_biased_sample
   cleverly.datasets.make_weak_overlap
   cleverly.datasets.make_longitudinal
   cleverly.datasets.make_longitudinal_survival
   cleverly.datasets.make_longitudinal_repeated
   cleverly.datasets.make_longitudinal_competing
   cleverly.datasets.make_longitudinal_weighted
   cleverly.datasets.competing_rule_truth
   cleverly.datasets.make_point_survival
   cleverly.datasets.point_survival_truth
   cleverly.datasets.make_population_impact
   cleverly.datasets.population_impact_truth
   cleverly.datasets.make_discharge_practices
   cleverly.datasets.discharge_practices_truth
   cleverly.datasets.discharge_practices_protocol
   cleverly.datasets.navigation_data
   cleverly.datasets.navigation_protocol
   cleverly.datasets.longitudinal_navigation_protocol
   cleverly.datasets.make_randomized_pilot
   cleverly.datasets.randomized_pilot_truth
   cleverly.datasets.make_contact_schedules
   cleverly.datasets.contact_schedules_truth
   cleverly.datasets.make_navigation_doses
   cleverly.datasets.navigation_doses_truth
   cleverly.datasets.make_sequential_offers
   cleverly.datasets.offers_truth
   cleverly.datasets.offers_protocol
   cleverly.datasets.win_back
   cleverly.datasets.win_back_then_ship
   cleverly.datasets.make_sequential_pricing
   cleverly.datasets.pricing_truth
   cleverly.datasets.pricing_protocol
   cleverly.datasets.price_rise
   cleverly.datasets.make_weekly_orders
   cleverly.datasets.weekly_orders_truth
   cleverly.datasets.weekly_orders_protocol
   cleverly.datasets.offer_after_no_order
   cleverly.datasets.make_team_readmission
   cleverly.datasets.team_readmission_truth
   cleverly.datasets.team_readmission_protocol
   cleverly.datasets.make_treatment_rules
   cleverly.datasets.treatment_rule_value
   cleverly.datasets.treatment_rule_effect
   cleverly.datasets.learned_rule_truth
   cleverly.datasets.make_two_decision_rules
   cleverly.datasets.learned_regimen_truth
   cleverly.datasets.two_decision_rules_protocol
   cleverly.datasets.make_home_support
   cleverly.datasets.home_support_truth
   cleverly.datasets.home_support_effect
   cleverly.datasets.make_heart_failure
   cleverly.datasets.heart_failure_truth
   cleverly.datasets.heart_failure_protocol
   cleverly.datasets.make_exact_readmission
   cleverly.datasets.exact_readmission_truth
   cleverly.datasets.exact_readmission_protocol
```

Six names serve the [model-based-over-time tutorial](../examples/model-based-over-time.ipynb),
where navigation is offered at discharge, on day 10, and on day 20, and a recovery score is read on
day 30.

| name | what it holds |
| --- | --- |
| `make_recovery_score` | a wide frame of three navigation offers with a symptom flag before each later offer and the day-30 score, with the exact plan means and the effect of each offer |
| `recovery_score_truth` | the exact mean day-30 score under one plan of three offers, each fixed or a known rule of living alone and the symptom flags |
| `recovery_offer_count` | the exact expected number of offers per patient under such a plan |
| `recovery_score_protocol` | the `StudyProtocol` of the three-decision recovery question |
| `RECOVERY_PLANS`, `RECOVERY_BOUNDS` | the plans `always` and `never`, and the known range of the score, 0 to 100 |

```{eval-rst}
.. autosummary::
   :nosignatures:

   cleverly.datasets.make_recovery_score
   cleverly.datasets.recovery_score_truth
   cleverly.datasets.recovery_offer_count
   cleverly.datasets.recovery_score_protocol
```

Even when you know the truth, check the [cautions](../user-guide/reading-output.md#cautions) for the sample you drew.
