# Continuous-time longitudinal TMLE

`ContinuousLongitudinalTMLE` in `cleverly.survival` estimates the absolute risk of each cause of a
competing-risks outcome at declared times under a treatment regime, when the treatment and the
covariates change at visits that fall at irregular, random times. It is the TMLE of Rytgaard,
Gerds and van der Laan (2022) in continuous time, with no time grid. The registered study
[continuous-time longitudinal TMLE](method-evidence/continuous-time-longitudinal.md) measures its
default cross-fitted fit, and a risk or risk difference reads `supported` inside the configuration
that study measures (see [Labels](#labels)). With a treatment fixed at baseline, use
[continuous-time survival](continuous-time-survival.md); on a time grid, use the
[longitudinal TMLE](longitudinal-tmle.md#survival-and-competing-risks).

Regime labels must be distinct after conversion to strings. For example, using both `1` and
`"1"` raises `MethodConfigurationError` even with a different reference. Choose regime and
cause labels that give unique parameter names. The preview and fit check the risks
and the comparisons with the reference before fitting any model. For `horizons=(1209600, 1209601)`,
`result.curve(times=[1209601])` selects just the later time. Each row's `parameter` gives the key
for `result[parameter]`. The [same naming rules](continuous-time-survival.md#selecting-an-estimate-by-time)
apply to both continuous-time fits.

For each other regime the result stores its risk difference from the reference and, when both
risks are positive, its risk ratio over the reference. Other ratios, including those between
two non-reference regimes, are computed on request. Their default labels start with `derived:`
when another comparison could have the same name. A custom `ratio(..., name=...)` labels the
returned estimate only and raises `ValueError` if it names a different stored estimate.
Reversing a stored risk ratio preserves that pair's support, even with a custom label.

## Data

The fit reads one row per interval between visits (`ContinuousLongitudinalData.from_frame`). A
unit's first row starts at time 0, each later row starts at a visit time $s_k$, and the last row
ends at the unit's follow-up time with its event code, $0$ for censored. Each row carries the
baseline covariates $W$, the time-varying covariates $L(s_k)$ measured at the visit and the
treatment $A(s_k)$ decided there. A boolean or 0/1 `decision=` column marks the visits where the
treatment may change; at any other visit the treatment carries forward, and no treatment model
or rule is read there. A unit's first row is always a decision visit, so its mark may be missing;
a mark missing on a later visit is refused.

Within one time the order is death, then the visit ($L$, then $A$), then censoring. A visit
recorded at a unit's death time is read as following the death: the row is dropped with a
`UserWarning`, and `ContinuousLongitudinalData.dropped_visits` counts the dropped rows. Visits
at or after the last target time are not read.

## Estimand and identification

For regime $r$, cause $j$ and time $\tau$ the target is

$$
\psi_{r,j,\tau} = P^{G_r}(T \le \tau,\ \Delta = j),
$$

the risk had every unit followed $r$ at baseline and at every decision visit, with censoring
removed and the visit process left as it runs under the regime (Rytgaard et al. 2022, display
(8), with $Y = N^{d_j}(\tau)$). A regime is a treatment level held at every decision visit, a
`Static` intervention, or a deterministic rule: a `Rule` declared `rule_kind="known"`, whose
function takes a frame of the decision visits (`time`, `visit`, the covariates by name and
`previous_treatment`) and returns a level per row. A bare callable carries no declaration and is
refused, as everywhere in the package. The fit reports every $\psi_{r,j,\tau}$, each regime's risk difference from the
reference regime and their ratio. With one cause the names read `risk_regimen[r @ t=...]`, and
with several `cif_regimen[r, cause @ t=...]`.

The risk is identified under consistency, no unmeasured confounding of each treatment decision
given the observed history, censoring independent of the event process given the history, and
positivity $P^{G_r} \ll P^{G_0}$ (Rytgaard et al. 2022, Assumptions 1 and 2). No data check
verifies the first three.

**History window.** Every intensity and the treatment model read the history only through the
window of the last visit,

$$
x_k = \bigl(A(s_k),\ W,\ L(s_k),\ A(s_{k-1}),\ k,\ s_k,\ 1\{k = 0\}\bigr), \qquad A(s_{-1}) = \tfrac12,
$$

so the fit identifies $\psi$ when the law is window-Markov in this sense. This is a model
restriction, stated in `ContinuousLongitudinalRecord.history_restriction`.

A baseline visit has no previous treatment. The first-visit indicator $1\{k = 0\}$ gives those rows a level of their own,
and the filler $\tfrac12$ is the midpoint of the codes, which recoding the treatment
($A \to 1 - A$) leaves in place. Every column then maps to an affine function of the same
columns, and a standardized column to its own negative, so every default library fits the same
model whichever level sorts first. A supplied learner is invariant too when it is unpenalized or
penalizes standardized main terms by a sign-invariant penalty; a penalized
`CoxHazard("interaction")` is not, since its products with the treatment are not mapped to their
own negatives. A filler at one code pools "no previous visit" with "previously at
that level", and the estimates then depend on the coding (audit finding X171-F7).

A baseline visit has no previous treatment. The first-visit indicator $1\{k = 0\}$ gives those rows a level of their own,
and the filler $\tfrac12$ is the midpoint of the codes, which recoding the treatment
($A \to 1 - A$) leaves in place. Every column then maps to an affine function of the same
columns, and a standardized column to its own negative, so every default library fits the same
model whichever level sorts first. A supplied learner is invariant too when it is unpenalized or
penalizes standardized main terms by a sign-invariant penalty; a penalized
`CoxHazard("interaction")` is not, since its products with the treatment are not mapped to their
own negatives. A filler at one code pools "no previous visit" with "previously at
that level", and the estimates then depend on the coding (audit finding X171-F7).

**Visit cap.** The fit models visits up to a cap $K^*_r$ per regime: the largest $K$ at which
every outer training fold holds at least five units (`VISIT_CAP_MIN_FOLLOWERS`) that followed
$r$ through visit $K - 1$ and visit a $K$-th time before the last target time. Rows after visit
$K^*_r$ merge into segment $K^*_r$, whose only exits are deaths. The fit then targets
$\psi^{(K^*)}_r$, the risk under $r$ at baseline and the first $K^*_r$ visits with the treatment
natural after them, and

$$
\lvert \psi^{(K^*)}_{r,j,\tau} - \psi_{r,j,\tau} \rvert \le P^{G_r}\{N^v(\tau) > K^*_r\}.
$$

`ContinuousLongitudinalRecord.past_cap_share` estimates the right side per regime and target
time, inverse weighted to the regime. The fit warns when it exceeds 0.05. Past the cap, censoring and the
hazards read the window of visit $K^*_r$, not that of the unit's later visits. The death terms of
node $K^*_r$ stay the efficient influence curve of $\psi^{(K^*)}_r$, but the fit identifies
$\psi^{(K^*)}_r$ only when censoring after visit $K^*_r + 1$ does not depend on the later $L$ or
$A$ given $x_{K^*_r}$; otherwise the inverse censoring weight on those paths is wrong, and the
bound above does not cover that error. $K^*_r$ is chosen once on the full sample, so it reads
every fold's held-out units: a discrete tuning choice, not fitted out of fold.

## The efficient influence curve

A node is a visit. Node $k$'s rows are the units that reached visit $k$ having followed $r$
through visit $k - 1$. Between $s_k$ and the next exit the history is fixed, and the exits of
segment $k$ form one multinomial cell per grid time:

$$
dE_{d_l}(u) = d\Lambda^{d_l}(u), \qquad
dE_v(u) = \Bigl(1 - \sum_l d\Lambda^{d_l}(u)\Bigr)\, d\Lambda^v(u),
$$

evaluated with $A(s_k)$ at the regime's value (the slot). The segment survival is
$S_k(u) = \prod_{w \le u}(1 - \sum_e dE_e(w))$. For target $p = (j, \tau)$ the value of each exit
is $v^p_{d_l}(u) = 1\{l = j\} 1\{u \le \tau\}$ and
$v^p_v(u) = 1\{u \le \tau\} F^\nu_j(\tau \mid u)$, where $F^\nu$ is the continuation: the law of
the event time after a visit at $u$, held in bins cut at the target times. The value of the
segment after $u$ is

$$
Z^p_k(u) = \frac{1}{S_k(u)} \sum_{w > u} S_k(w^-) \sum_e v^p_e(w)\, dE_e(w),
$$

with $Z^p_k(u) = v^p_v(u)$ where $S_k(u) = 0$ because of a certain exit (the guard: a row that
exits at $u$ scores the same for any value there, and the guard makes the visit term vanish term
by term). A cell is read as following a certain exit when some factor $1 - \sum_e dE_e$ at or
before it is at most $2^{-48}$. A scheduled visit's factor is exactly zero at the initial fit, and
the walk's tilt leaves a rounding residue of at most about $10^{-14}$ there.

The quotient can also read zero over zero where $S_k$ underflows with every factor positive: a
fitted hazard that drives a segment's survival below $10^{-308}$. There the guard would read the
visit value for a conditional risk it has nothing to do with, and a subnormal survival keeps the
quotient finite with few digits. On a cell whose survival is below $10^{-250}$ with no certain exit
at or before it, the engine therefore computes the value by the backward recurrence

$$
Z^p_k(u_m) = g_{m+1} + f_{m+1}\, Z^p_k(u_{m+1}), \qquad
g = \sum_e v^p_e\, dE_e, \quad f = 1 - \sum_e dE_e,
$$

which is the same sum, because $S_k(w^-)/S_k(u_m) = f_{m+1}\, S_k(w^-)/S_k(u_{m+1})$, and which
holds no survival. The continuation's clever covariate in the bins takes the same recurrence over
the bins, which can underflow only with 18 or more target times. Every other cell keeps the
quotient, bit for bit. No part of the score divides by $S_k$: the clever covariate's weight is
the floored slot weight below, not the survival, so no fit is refused on underflow.
`result.record.survival_underflow_share` is the share of node rows whose initial survival has
such a cell. The witnesses, with the exact values of each and a mutation control per part of the
recurrence and of the certain-exit rule, are in `tests/unit/test_continuous_longitudinal_underflow.py`.

Node $k$'s part of the efficient influence curve is

$$
\sum_u h_k(u) \sum_e \{v^p_e(u) - Z^p_k(u)\}\{dN_e(u) - Y_k(u)\, dE_e(u)\}
+ 1\{\text{visit } k + 1 \text{ at } u\}\, h_k(u)\, \{Z^p_{k+1}(s_{k+1}) - F^\nu_j(\tau \mid u)\},
$$

with $h_k = 1\{A(s_k) = d_r\}\, \tilde h_k$ and the slot weight

$$
\tilde h_k(u) = 1 \Big/ \max\Bigl\{\prod_{m < k} \pi_m\, S_{c,m} \cdot \pi(d_r \mid x_k)\, S_c(u^- \mid x_k),\ \delta_n\Bigr\},
$$

where the product runs over the observed history before visit $k$, $\pi$ is the treatment
probability at a decision visit (one elsewhere), $S_c$ the censoring survival and $\delta_n$ the
floor (`g_bounds`, by default $5 / (\sqrt n \log n)$). The baseline node adds
$Z^p_0(0) - \psi_p$. Saturated fits on an exact law reproduce the Gateaux derivative of the
full-history g-formula to $10^{-10}$, the asserted bound
(`tests/unit/test_continuous_longitudinal_exact.py::test_saturated_fit_equals_g_formula_and_gateaux`).

## Initial fits

| nuisance | rows | default |
| --- | --- | --- |
| each cause's hazard | the segment rows, entering at $s_k$ (`entry=`), event: that cause at the stop | the three Cox models of `default_library`, selected by cross-validated partial likelihood |
| the visit intensity | the segment rows before the cap; a death row stops at its time less $\delta$ | the same three |
| the censoring hazard | the segment rows, entering at $s_k - \delta$; a row that exits by death or visit stops at its time less $\delta$ | the same three |
| the treatment at baseline and each decision visit | the decision visits, design $x_k$ without $A(s_k)$ | a main-terms and an L1 logistic model, selected by cross-validated log loss, each on $[x_k, b, b\,x_k]$ with $b = 1\{k = 0\}$ |
| the continuation $F^\nu_k$ | node $k + 1$'s rows; label: node $k + 1$'s binned sub-distribution after its visit, targeted in sample; under cross-fitting, each fold's untargeted training pass fits it and the folds are stitched, as the discrete-time hazard LTMLE does | a main-terms and an L1 logistic model of each bin's event fraction, selected by cross-validated soft log loss; a regressor passed as `continuation_learner` replaces the pair |

Every hazard is fitted on the window the targets read: a segment that stops after the last target
time $\tau$ is cut there with no exit, for each cause, the visit intensity and censoring, and an
end of follow-up at exactly $\tau$ is not a censoring, because the targets read only
$S_c(u^-)$ for $u \le \tau$. A common end of follow-up at the last target time would otherwise
enter the censoring fit as a mass of censorings and pull a Cox coefficient toward zero
(`tests/unit/test_continuous_longitudinal.py::test_the_nuisances_are_fitted_on_the_window_up_to_the_last_target_time`).
$\delta$ is half the smallest gap between distinct observed times, so the tie order above holds in
every fit. `CoxHazard`, `StratifiedNelsonAalen`, `partial_log_likelihood` and `select_hazard`
take `entry=` for delayed entry. With `cross_fit=True` (the default) every nuisance is fitted out
of fold, with folds drawn per unit, so a unit's segment and visit rows share one outer fold and
one label in each library's inner cross-validation.

The default treatment model interacts the window's first-visit indicator $b = 1\{k = 0\}$ with
$W$, $L(s_k)$ and $s_k$, which gives the baseline treatment model coefficients of its own: without it,
one logistic model pooled over baseline and later visits is misspecified whenever the two mechanisms
differ, and on the study's law CT that made the influence curve 7 to 8% wider than the Monte Carlo
spread at every $n$ (`tests/canonical/continuous_time_longitudinal/pilot-diagnosis.md`). At baseline
$A(s_{k-1})$ is the constant filler and $k$ is zero, so their interactions are left out, and the
unpenalized member equals two separate fits; the L1
members penalize the baseline's departure from the visit coefficients. With no visit among the
training rows the design is $x_k$ alone, so the fit reduces to the baseline engine's. A supplied
`treatment_learner` reads $x_k$ as it is.

A visit jump of one or more is kept at one only at a time where every row at risk whose own
fitted jump reaches one exits there (a scheduled visit). Elsewhere it is bounded at
$1 - 10^{-8}$, as a combined death jump of one or more is, with a `PositivityWarning`; the record
keeps both shares and the estimates name the bound in their label.

## Targeting

Each regime runs one backward pass. Node $K^*_r$ is walked first. Its targeted curve gives the
value $Z_{k+1}$ of node $K^*_r - 1$'s covariate term and so on to the baseline node, each node
walked once after every later node is final. In sample, the targeted curve is also the label of
node $k$'s continuation, which is refitted on it before node $k$ walks. Under cross-fitting
(the default) the continuation stays the stitched out-of-fold fit of the untargeted training
passes, and node $k$'s walk tilts it but does not refit it. Either way the walk solves the
covariate term's score.

Node $k$'s walk tilts its exits along $\sum_p v_p \tilde h_k c^p_e$ and its continuation's bin hazards along
$\sum_p v_p \tilde h_k \kappa^p$, with the slot weight $\tilde h_k$ on every row, deviating or not.
A step is accepted when it shortens the node's score in the metric held at the initial fit; the
step halves on a rejection and doubles back after an acceptance, as in the baseline walk.

Node $k$'s scores read only its own intensities and continuation, the mechanism and the later
nodes' final values, so after the baseline node every term of $P_n D^*$ is solved. Each node walk
stops at $s_n / N$, with $N$ the regime's nodes, so every target's total standardized score
$\lvert P_n D^* \rvert / \hat\sigma$ is at most $s_n$ (`tol`, by default
$1 / (\sqrt n \log n)$). The record keeps each node's steps and final scores.

## Inference

Each estimate reads the influence-curve variance $P_n \hat D^2 / n$ (Rytgaard et al. 2022,
display (27)) and a Wald interval, on the logit scale for a risk. The switched variance of the
baseline engine does not carry over: its predictable variation of the covariate term needs the
law of $L(s)$, which this method does not model. A ratio reads the delta method on the log
scale. `simultaneous=True` adds a sup-t band over every risk and risk difference. `curve()`, `to_frame()`
and `to_dict()` carry its limits and its label
([the band's columns](inference.md#simultaneous-bands)).

## Labels

`continuous_longitudinal_support` labels each estimate. A risk or a risk difference reads
`supported`, with the evidence `continuous-time-longitudinal`, when every condition below holds.
The constants are read from the study's committed `floors.csv`, and
`tests/unit/test_continuous_longitudinal_design.py` checks each against it.

| condition | supported when | constant |
| --- | --- | --- |
| nuisances | cross-fitted, with the default settings (`norm`, `g_bounds`, `max_iter`, `step_size`, `tol`, `n_folds`, `learner_folds`, `alpha`); the learners are not read (see below) | `LONGITUDINAL_DEFAULTS` |
| causes | two | `LONGITUDINAL_CAUSES` |
| sample size | at least 1,000 units | `LONGITUDINAL_N` |
| regimes | static levels or declared rules; every rule row passed | |
| event share | between 9.2% and 24.4% of the units have an event of the estimate's cause by its time, the range of the gated rows' median shares | `LONGITUDINAL_EVENT_SHARE` |
| sparsity | the relative SD of the influence-curve variance, `variance_rel_sd`, is at most 0.224, the largest median at which the gated rows pass | `LONGITUDINAL_REL_SD` |
| followers | at least 49 units follow each regime of the estimate at every decision visit and are at risk at the last target time, the fewest any gated fit saw | `LONGITUDINAL_FOLLOWERS` |
| visit cap | each regime's estimated share of followers past $K^*_r$ before the estimate's time is at most 0.189, the largest any gated fit saw | `LONGITUDINAL_PAST_CAP_SHARE` |
| weight floor | the floor raised at most 0.19% of the weighted cells at risk, the largest share any gated fit saw | `LONGITUDINAL_BOUNDED_SHARE` |
| jump bounds | the engine bounded no hazard jump and no visit jump | |

Otherwise the estimate reads `experimental`, and the reason names every condition that fails. The
label does not read the hazard, visit, censoring or treatment learners: the analyst judges them,
and the study measured the default libraries. Its limits state the double-robustness condition
and the study's reading with both sides wrong (standardized bias up to 0.84 SD). The ratio,
smooth contrasts and the band read experimental with reasons of their own: no study measures
them. The study fits one law, so its limits travel with every label: about two visits per unit
over 30 days, two causes and censoring that depend on the covariate and the treatment, always and
never treat and one rule, and three target times fitted jointly.

## Summary, plots and diagnostics

`summary()` prints the question, the target times, the regimes, the method, each nuisance
model's selection, each regime's visit cap $K^*_r$, the accepted update steps and the
estimates; `summary(detail="full")` adds the assumptions and how the node walks ended. `plot()`
draws each regime's risk curves with a panel of the risk differences against the reference.
The diagnostics read `record` and refit nothing:

| call | returns | reads |
| --- | --- | --- |
| `diagnostics.support()` | `ContinuousLongitudinalSupport` | the weight floor and the share of followers' cells it raised (`bounded_share`), with the severity tiers of the point support report; the shares of node rows whose death or visit jump was bounded (`jump_bound_share`, `visit_bound_share`); each regime's $K^*_r$ (`caps`), its share past the cap at each target time (`past_cap_share`) and its followers at the last target time (`followers_at_last`) |
| `diagnostics.score_equations()` | `ContinuousLongitudinalScores` | each target's final $\lvert P_n D^* \rvert / \hat\sigma$ against $s_n$, each node's score (`node_scores`) and its accepted steps |
| `diagnostics.nuisance_models()` | `ContinuousLongitudinalNuisances` | each hazard's, the visit intensity's, the censoring hazard's and the treatment model's candidates, losses and choice; a cross-fitted fit records the first fold's. The [inverse-weight calibration](validation-methods.md#inverse-weight-calibration) members, read by `inverse_weight_calibration(result)` and the calibration check of `diagnostics.learners()`, test each decision visit's treatment model per regime and, per regime, the cumulative weight over the decision and censoring steps |
| `diagnostics.influence()` | the influence report | the influence curves of the estimates |

`validate()` runs the score, support and nuisance checks, and fails when a node walk stopped short of its cutoff. `validate()` and `assess()` run as on a continuous-time survival fit, because every kind's battery runs in the capability sweep; the items that would replay the fit (the refutation and the truncation curve) and the sensitivity rows name their refusals. The three report classes live in
`cleverly.survival.longitudinal_diagnostics`, and `tests/unit/test_continuous_longitudinal.py`
checks each against the record.

You choose and validate the learners. A support label does not certify them.
`result.diagnostics.learners()` runs the calibration slope and a per-visit history test of the
treatment mechanism on the units deciding at each visit, with no refit; it reads
`record.treatment_rows`, the decision-visit rows of the treatment model at the largest cap with
each row's out-of-fold probability of treatment
([learner checks on the remaining families](validation-methods.md#refutation-operations)). Its refit checks wait for roadmap X105 (d),
and no rate is measured. The treatment mechanism's place in this estimator's remainder is not
read, so the readings name the nuisances and claim no product form.

### Calibration of the clocks

`cleverly.survival.diagnostics.censored_pit(result)` and `local_calibration(result)` read three
clocks: `"survival"` (the all-cause death hazard), `"censoring"` and `"visit"` (the visit
intensity, one path per gap between visits). The fit keeps them in `record.clocks`, a `ClockRows`
filled after the fit by one pass that predicts each fold model of the largest cap $K^*$ for its own
held-out units at the observed window $x_k$, with the observed treatment, not a regime's slot. A unit that follows no regime is read at its own treatment path. The pass costs
about one targeting pass. The readings are the path censored PIT and the per-step split test of
[the discrete-time family](longitudinal-tmle.md#calibration-of-the-fitted-hazards), on the grid up
to the last target time, with the death jumps bounded below one as the fit bounds them and the
censoring and visit jumps clipped to $[0, 1]$.

The registered study
[`longitudinal-calibration`](method-evidence/longitudinal-calibration.md) licenses a verdict on
ten-fold cross-fitted fits with two causes inside its scope: the per-step reading of each clock at
$n \ge 2000$, the global reading of the death clock at $n \ge 4000$ and of the censoring clock at
$n \ge 8000$, the sizes at which it measured power against a change of effect over time. A global
verdict also needs few covariates for the rows: 3 at those sizes, and more only as the square root
of $n$. It covers at most 14 columns beside the treatment in the models of the clock at those sizes,
and more only as the square root of $n$: with the four columns of the visits, that is
`CoxHazard("interaction")` on 3 covariates. The study
[`calibration-columns`](method-evidence/calibration-columns.md) gave the cap, because [a correct model
with many columns can fail](validation-methods.md#covariates-and-columns-against-the-rows). The
global visit reading prints its p-value with no verdict: no misfit power cell ran it. Nor does a
fit with a unit whose visits pass the visit cap, which the study never ran.

The at-risk times follow the fit's own tie shifts, so each grid time is counted once:

| clock | at risk on | a stop at $u$ |
| --- | --- | --- |
| survival | $(0, \min(\tilde T, \tau)]$ | censored at $u$: read through $u$ |
| censoring | $(0, \min(\tilde T, \tau)]$, a visit time in the segment it opens | a death at $u$: read before $u$; a visit at $u$: the clock continues into the next segment's window |
| visit | each gap $(s_k, s_{k+1}]$ with $k < K^*$ | a death at $u$: read before $u$; censored at $u$: read through $u$ |

The visit clock sums its gaps by unit, in the Wald covariance and in the split test. Each clock
tests its own model at the window $x_k$ of the last visit; past the cap the window is the cap's,
and the visit clock is not read there. When the regimes' caps differ, the reading describes the
largest cap's fits, which the reading's text says. An in-sample fit withholds every clock.
`tests/unit/test_path_calibration.py` checks the tie rules and each window by counting at-risk
grid times under jumps that differ before and after the first visit, that the pass reads the
observed design, and that each unit is read by its own held-out fold's model. The fit's memory
guard prices the pass. `plotting.calibration()` draws the
dict either function returns.

## What is refused

| request | refusal |
| --- | --- |
| a known stochastic policy, a modified treatment policy, an odds tilt, a continuous treatment, or an intervention on the visit intensity | `CapabilityError`, implementation gap: the continuous-time submodel of these policies is not written. The discrete-time hazard LTMLE fits known stochastic policies |
| a treatment with more than two levels | `CapabilityError`, implementation gap: the treatment model at each visit is a binary logistic library |
| a text or category covariate | `DataError` naming the column: the container reads numbers and does not encode levels as the discrete-time containers do |
| a start, stop, event or `decision=` column of text, categories, dates or durations; a mark other than true or false | `DataError` naming the column and its role: each is read as numbers, and numeric-looking text is not parsed |
| `rmtl()` or `rmst()` | `CapabilityError`, API redirection: the fit targets the risks at its target times only |
| a bare callable as a regime, or a `Rule` whose `rule_kind` is not `"known"` | `CapabilityError`, invalid declaration (an implementation gap for `"estimated"`), with the package's text: a callable can close over an estimate, so the declaration is the check |
| a rule that returns a level outside the treatment's levels, or a missing value | `DataError` naming the rule, the value and the count |
| a target time past the follow-up of the units following some regime at baseline | `DataError`, as the baseline engine |
| no event of a cause by the first target time among the units following some regime at baseline | `DataError`, as the baseline engine |
| a user learner for any nuisance with `cross_fit=False` | `MethodConfigurationError`: Lemma S8 of Rytgaard et al. (2022) needs nuisances of bounded variation, which a user learner fitted in sample does not guarantee |
| a cap $K^*_r < 1$ while some unit visits before the last target time | `DataError` naming the regime, the fold and the count |
| an initial cause or visit hazard fit with an infinite jump | `DataError`, as the baseline engine: the product-limit survival is not defined there, and the jumps after it read $\infty - \infty$. The visit hazard is read before the scheduled-visit bound, so an infinite visit jump at the grid's last time, which that bound used to clip, is refused too |
| an initial pass whose score is not finite while no hazard jump or continuation hazard is NaN | `DataError` naming the regime and the count of node rows: a learner returned a non-finite prediction, a treatment probability or a censoring hazard, which reach the slot weight. A NaN hazard jump is walked, not refused, as the baseline engine walks it |
| `refute()` and the truncation curve (`continuous_truncation_curve()`) | `CapabilityError`, implementation gap, roadmap [X105](../roadmap.md#x105-negative-controls-generated-outcomes-and-resampling-for-continuous-time-fits) part (d): no adapter replays a node pass. `validate()` and `assess()` run, and their refutation and truncation-curve items name this refusal |
| a sensitivity analysis, through `sensitivity` or `evalue()` | `CapabilityError`, inference gap: an E-value reads one point exposure's risk ratio, and a sustained regime is not one. The sensitivity rows of `assess()` name this refusal |
| `score_equations(tolerance=...)` | `CapabilityError`, invalid declaration: the node walks stop at $s_n / N$, and the report gates on $s_n$ |
| the overlap, weight, balance and repeat plots, and `calibration(result)` | `CapabilityError` or `ValueError` from the plot: the record keeps no per-row treatment probability, weight or repeat; `calibration(censored_pit(result))` draws the clocks |

The fit warns (`UserWarning`) when fewer than 30 units follow a regime at every decision visit
and are at risk at the last target time, and when the estimated share past the cap exceeds
0.05.

## Cost and memory

A pass costs about one evaluation per row and grid time: about $1.65\,n M$ cells per regime,
with $M$ the grid of distinct event, censoring and visit times, at a few microseconds per cell on
one thread. On times recorded to the day $M$ is bounded by the follow-up in days, so the cost
grows linearly in $n$; on continuous times $M$ grows with $n$ and the cost is quadratic. No
exact walk over fewer cells is known: the product-limit survival does not separate over the grid
and the tilt puts the clever covariate in the exponent.

### The price before the fit

`planned_fits` prices the walk before any learner, as serial work (`plan.serial_work`, shown as
Serial CPU): its walked cells, node rows times grid times summed over nodes and regimes
(`plan.walk_frame()` lists them by regime and node), at $9.1 \times 10^{-6}$ core-seconds per
cell over the whole fit, plus $6.4 \times 10^{-6}$ for each cell whose block is rebuilt between
passes rather than kept. The range is 0.7 to 1.5 times the point, the spread of the calibration
cells (probe `p09_scale_cell.py` on the registered law, one BLAS thread), and a price past
$1.77 \times 10^{7}$ cells per regime, the largest calibration cell, is marked extrapolated. Past
it the price runs low: two held-out cells took 1.15 times the point at n = 4,000 with a quarter
of the blocks streamed and 1.8 times at n = 3,000 with every block streamed, since a rebuilt
block costs more per cell as the grid grows. The walk runs on `n_jobs` threads at the measured
speedup, 1.3 times at 2 and 1.5 times at 4, so it adds to the wall time largely undivided.
`plan.peak_bytes` holds the memory guard's predicted peak, and `planned_fits` raises the same memory refusal as the fit.

A fit makes the same price before its first learner and raises a `CostWarning` when the walk and
the learners together would take more than an hour of wall time at best. The warning states the
walked cells, the grid, the kept share and the predicted peak, and names the cheaper options: a
coarser grid where the target times lie on it (the finest of widths 0.25, 0.5 and 1 that brings
the fit under the hour, or the coarsest of them otherwise), fewer or earlier target times, and
`n_jobs`. It changes no number.

### Coarsened times

`fit(..., resolution=h)`, `ContinuousLongitudinalData.from_frame(..., resolution=h)` and
`ContinuousLongitudinalData.coarsen(h)` map every time to the grid $h, 2h, \ldots$ by
$\lceil t/h - 10^{-9} \rceil h$, so the grid has at most the follow-up over $h$ times and the
cost grows linearly in $n$. The estimand changes with it: the fit targets the risk of the process
on the grid, an $O(h)$ approximation of the continuous-time risk. Within a cell censoring is read
after an event, as the engine orders ties, and a treatment decided inside a cell acts from the
cell's end, a lag of up to $h$.

Visits inside one cell collapse into the last of them, which carries the cell's covariates and
treatment; a `decision=` column is true for the merged visit when any collapsed visit was a
decision. A visit in the cell of the unit's event is dropped and counted, since the engine reads
death before a visit at the same time. A visit in the cell of the unit's censoring is kept. A unit
whose treatment changes between visits inside one cell is counted and warned; `strict=True`
refuses such data and names the first units.

A target time off the grid is refused with the
nearest grid times named, never moved. The record keeps `resolution` and `treatment_changes`
beside `dropped_visits`, the summary prints them, and the label's limits gain the line "Coarsened
times". Coarsening whole-day data to $h = 1$ changes nothing.

One draw of the study's law at $n = 4{,}000$ (`sample_ct`, seed 20261219, the X171 audit's
coarsening probe) shows the size of the change. The
exact fit walked 7,893 distinct times in 2,303 seconds; $h = 1$ walked 30 in 34 seconds and $h = 0.5$
walked 60 in 41 seconds, on the same machine. Over the 18 risk and risk-difference estimates with a
known truth, coarsening moved an estimate by at most 0.018 (0.74 of its standard error; median 0.0014)
at $h = 1$ and by at most 0.010 (0.46 standard errors; median 0.0017) at $h = 0.5$. The mean absolute
error against the truth was 0.0157 exact, 0.0128 at $h = 1$ and 0.0151 at $h = 0.5$. This is one draw
of one law, a scale for the change and not a validation gate.

A pass builds and walks each node a block of rows at a time. The blocks depend on the node's sizes
only (`node_bounds`), so the estimate, its record and its floor counts are bit for bit the same
for every memory budget and, at an integer `threads_per_fit`, every `n_jobs`, which run the
blocks on threads (`test_continuous_longitudinal_memory.py::test_kept_blocks_and_threads_do_not_change_a_bit`). The hazards on the grid are read from each
Cox model's per-row scale and baseline, and from each stratified learner's cell curves, rather
than kept as `(c, M)` arrays per hazard; the continuation's grid hazards are evaluated in blocks
of $2^{20}$ cells. A node's walk either holds the whole node (four node states: the fit, the
direction, the tilt's increment and the candidate) or keeps some of its blocks between passes and
rebuilds the rest, replaying the accepted steps on each rebuilt block, and evaluates four trial
steps per pass so that a rebuild serves more than one step.

Before any learner the fit predicts two peaks, every node walked whole and every node streamed
with no block kept (`longitudinal_memory`), and refuses when even the streamed peak exceeds
`max_memory_bytes`. Otherwise it walks whole when that fits the budget, and keeps as many blocks
as fit beside the streamed peak. With no `max_memory_bytes` the budget is the smaller of 0.75 of
the free memory and 2 GiB (the ceiling alone where the platform reports no memory), never less
than the streamed peak: the ceiling bounds the cache only and refuses nothing, and the refusal
names it.

The nuisance phase, the hazard and treatment selections before the walk, has its own
term (`longitudinal_nuisance_bytes`): the larger of a hazard selection (its Cox design, the
standardized copy and one streaming block) and the treatment selection (one design of the visits
and its blocks), beside the data's columns and the fitted models' kept rows;
`test_the_nuisance_term_bounds_the_nuisance_phase` checks that it bounds the phase's traced peak
within 1.5 times with the interaction design and 1.8 times with the treatment design. The
prediction counts every node's per-row inputs, the continuation fit's stacked design, the observed-history
censoring products, the walk's states and working arrays, the trial steps' scores and each unit's
plug-in and influence rows. A stratified Nelson-Aalen learner is priced at one curve per row
and hazard, its bound before the strata are known, so the guard can be pessimistic for it.
`test_continuous_longitudinal_memory.py::test_the_memory_guard_bounds_the_measured_peak` checks that the prediction bounds the traced
peak within 1.5 times, walked whole and streamed, with 2 and 50 covariates, and
`test_each_kept_block_costs_what_the_guard_prices` checks the price of a kept block. A learner's
own working memory is not counted.

## Evidence

The registered study [continuous-time longitudinal TMLE](method-evidence/continuous-time-longitudinal.md)
fits the default cross-fitted fit at n = 1,000 on one law, in continuous time and on whole days,
with always treat, never treat and the rule "treat when $L(s) = 1$". Every one of its 48 gated
primary rows passes, as do the 12 double-robustness rows with the outcome side wrong, the
plug-in control and both calibration rows: the continuous-time row reads an SE ratio of 1.037,
interval 1.006 to 1.069 against 1.07. The fast tier checks the engine on two exact laws passed by weight,
`tests/discrete_law_continuous_longitudinal.py`: law PL (one random visit time) and law PL2 (two
visit times, certain and uncertain visits, a second visit node).

| check | test |
| --- | --- |
| saturated fits equal the g-formula and the Gateaux derivative, for static regimes and a rule | `test_continuous_longitudinal_exact.py` |
| wrong intensities and continuation with the right mechanism: the walk reaches the truth | `test_walk_repairs_wrong_intensities` |
| each score term, the guard, the order rule, the treatment factor at every visit, the censoring weight, the slot, the continuation at counterfactual visit times, the soft-outcome chain, the earlier treatment, the floor, the rule at decision visits, the non-followers and the slot-weight tilt each have a mutation that breaks the exact check, and keeps a control on which its term vanishes | `test_continuous_longitudinal_exact.py` |
| the fit at $K^*_r = 1$ on PL2 equals $\psi^{(K^*)}$ and its Gateaux derivative | `test_target_past_the_cap` |
| with no visit, the initial fits and influence curves equal the baseline engine's, and under saturated learners the estimates, standard errors and influence curves agree to $10^{-10}$ | `test_continuous_longitudinal.py::test_reduces_to_the_baseline_engine`, `test_saturated_fits_reduce_to_the_baseline_engine` |
| against the discrete-time hazard LTMLE on its law (M), shift-mapped into continuous time, saturated and in sample: on the exact law, where both engines sit at the truth and take no step, estimates agree to $10^{-9}$ and influence curves agree up to that engine's weight scaling (the efficient influence curve term by term); on a 20,000-unit draw with no step, at fitted nuisances, the untargeted estimates and influence curves agree to $10^{-12}$. Targeted estimates on a draw differ at second order, because the window does not hold the history the slot weight's prefix reads and each engine walks its own submodel | `test_x70_agreement_on_law_m`, `test_x70_agreement_on_a_draw_with_no_step` |
| on law PL, whose baseline and visit treatment mechanisms differ, the default-shaped stratified logistic fit gives the exact efficient influence curve to $10^{-8}$; the pooled fit misses it by more than $10^{-3}$ | `test_default_treatment_model_holds_a_baseline_mechanism_of_its_own` |
| a binding weight floor moves only the rare cell's influence curves, by the closed form $A + B / \delta$ of the floored weight | `test_weight_floor` |
| per-node cutoffs $s_n / N$ bound every target's total score by $s_n$, on PL2 and on a stub node problem with fixed linear scores | `test_node_cutoffs_bound_the_total`, `test_node_cutoffs_bound_the_total_on_a_stub` |
| the share past the cap equals the g-formula of a second visit before the target time | `test_past_cap_share_is_the_g_formula` |
| delayed entry in the hazard learners against a hand computation | `test_cox_entry.py` |

A `nol` walk reaches the truth to about $10^{-9}$, not to the requested $10^{-10}$: the walk's
smallest step, $10^{-8}$, bounds how far a step can shorten the score.
