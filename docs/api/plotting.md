# Plotting

Use these functions after estimation to look at a result. Each draws numbers the object
already holds and returns the matplotlib `Figure`, so you can save it, restyle it, or add to it.
A plot never draws an interval or band the fit did not compute.

The figure is made through `matplotlib.pyplot`, as `plt.subplots()` makes one, so a notebook
shows it and `plt.show()` displays it. It stays open, and holds its memory, until you close it.
A script or loop that draws many figures closes each with `plt.close(fig)` after saving it. A
plot that refuses closes any figure it had started. A `$` in a column, arm or regimen name is
drawn as a dollar sign; matplotlib's math text in words you pass yourself, such as `title=` or
`outcome_label=`, is kept.

The figure itself carries no notes. `cleverly.plotting.notes(fig)` returns what a reader of that
fit may need, such as why an interval is missing or which quantities are descriptive. An estimate
whose interval is withheld draws as a hollow point, and so does a level of a working model that too
few rows decide. For an SDR or IPSI survival projection, the forest notes name each
plan and visit where a constant regression target cost a coefficient its interval.

The notes also say whether the estimate or its band is
[experimental](../user-guide/reading-output.md#labels-warnings-and-notes), so that its interval
has no coverage claim. For point TMLE arm estimates, check the notes for
[assumptions about possible outcomes](../user-guide/inference.md#when-rare-outcomes-are-missing)
even when the interval is supported. With clusters, the notes also say that the interval describes
[a population of clusters](../user-guide/inference.md#kinds-of-clusters-the-sample-can-miss).

Before you publish a figure, read `cleverly.plotting.notes(fig)`. When a targeting plot draws
brackets for the TOC band, the notes give the band label and reason for the selected score.
The band note in `TargetingCurve.summary()` describes only the primary score.

Every plot takes the same formatting keywords. `title=` and `subtitle=` replace the short default
title and the subtitle under it, which names the estimate and its headline number; `False`
removes either. `xlabel=` and `ylabel=` rename the axes: a string renames every panel that shares
the first panel's label, and a list gives each labelled panel its own. `legend=` puts the key
above the axes (`"top"`, the default), to their right (`"right"`), under the figure
(`"bottom"`), or nowhere (`False`). `figsize=` sets the size in inches of a figure the plot
creates, and `ax=` draws a one-panel plot on your own axes.

```python
from cleverly.plotting import forest

fig = forest(result, title="Effect of the offer", xlabel="Change in score", legend="right")
fig.savefig("effect.png", bbox_inches="tight")
```

When comparing fits, `forest` uses each method's short name by default. Pass `labels=`
to supply your own. A panel with a custom function of unspecified meaning reads
`Contrast`. Use `xlabel=` to describe what your function computes.

On simulated data, pass the known true values as `truth=` to `forest` or `curve`. Each is drawn
as a cross beside its estimate, or as a line along a conditional effect curve, and the key names
it "True value (simulated data only)".

matplotlib is optional. Install it with `pip install "cleverly[plot]"`.

The [plot results](../examples/plots.ipynb) tutorial shows the main figures on simulated data.

```{eval-rst}
.. autosummary::
   :nosignatures:

   cleverly.plotting.forest
   cleverly.plotting.curve
   cleverly.plotting.sensitivity
   cleverly.plotting.confounding
   cleverly.plotting.overlap
   cleverly.plotting.targeting
   cleverly.plotting.weights
   cleverly.plotting.balance
   cleverly.plotting.zipper
   cleverly.plotting.calibration
   cleverly.plotting.learners
   cleverly.plotting.repeats
   cleverly.plotting.bootstrap
   cleverly.plotting.influence
   cleverly.plotting.notes
   cleverly.plotting.style
```

The results that have one natural figure also draw it with `plot()`:
`TMLEResult.plot()` and `TMLEResultSet.plot()` call `forest`, and `TruncationCurve.plot()`,
`MarginalSensitivityBounds.plot()` and `MissingnessTilt.plot()` call `sensitivity`, and
`SensitivityContour.plot()`, `SimulatedConfoundingResult.plot()` and `EValue.plot()` call
`confounding`. For an E-value it draws the pairs of confounder strengths, on the risk-ratio scale,
that could explain the estimate away. A second curve holds the pairs that could move the interval
limit nearest the null to the null, and each E-value sits where the two strengths are equal. On a
time-to-event surface its outcome axis reads the strength as a log-odds shift of each time point's
event chance on a survival panel, and as a log-hazard shift of each event type on a fit with exact
times, with one benchmark mark for each event type.
`TargetingCurve.plot()` calls `targeting`.
`CovariateBalance.plot()` and `BalanceOverTime.plot()` call `balance`, and `StudyResult.plot()`
calls `zipper`.
`CurveCalibration.plot()` and `NuisanceModelReport.plot()` call `calibration`,
`SuperLearnerDiagnostics.plot()` and `CTMLESelection.plot()` call `learners`, and
`BootstrapResult.plot()` calls `bootstrap`. Check `notes(fig)` for the outcome assumptions
on the bootstrap interval or on the replicates in a zipper plot.

`LongitudinalResult.plot()` draws its curve over time with `curve`, or the estimates with
`forest` when the fit has no curve, `ContinuousSurvivalResult.plot()` draws its risks at the
target times with `curve`, `ContinuousLongitudinalResult.plot()` draws each regime's risks at the
target times with `curve`, and `EffectCurveResult.plot()` draws the conditional effect over a
modifier with `curve`.

## Large data

Four figures can draw one mark per row, per replication or per covariate. With large data that
crowds the marks together and makes a saved vector file (SVG or PDF) large. Each has a keyword
that limits what is drawn and nothing else: the estimates, intervals, shares and counts the
figure states are computed from all the data either way, and `cleverly.plotting.notes(fig)`
says how many marks were drawn out of how many.

| keyword | what it limits | what stays exact |
| --- | --- | --- |
| `influence(..., max_points=)` | the points the line passes through, spread evenly along it, both ends and the top-1% point kept | the ranking, the top share and the Kish count (how many equal rows would carry the same spread) |
| `curve(..., max_rug_points=)` | the ticks along the bottom of a conditional effect curve, evenly spaced by rank; `0` draws none | the curve, its interval and band |
| `zipper(..., max_intervals=)` | the intervals drawn per panel, at evenly spaced places in the sorted order, both ends kept | the coverage and the counts of misses |
| `balance(..., page=)` | which covariates are drawn: page 1 holds the `max_covariates` ranked first, covariates above the threshold after weighting first | every difference and the subtitle |

Without these keywords each figure draws what it always has. Without `max_rug_points`, a panel with
more than 20,000 rows draws every k-th row's tick in row order, and the notes say so. Without
`page`, `balance` draws every covariate above the threshold after weighting even past
`max_covariates`; with `page`, each page holds exactly `max_covariates` covariates, so every
covariate can be reached.

You choose and validate the learners. The `learners` plot shows the fit's choices.
Use the [model checks](../user-guide/methods-learners.md) to assess them.

## Fits over time and with external data

`overlap`, `learners` and `calibration` also draw fits whose treatment is set at more than one
time point, or whose rows come from a trial and an external source.

- A survival fit of a treatment given once at baseline draws, in `overlap`, each person's
  predicted chance of each arm. The fit's probability limits apply to the product of that chance
  and the chance of staying in follow-up, so `overlap(result, censoring=True)` adds that product
  for each plan, with the limit drawn. A collaborative fit draws each arm's selected treatment
  model, and `learners` draws each arm's path of added terms with the chosen one marked.
- A fit with a treatment at several time points draws one panel per time point. `overlap` shows the
  chance of the plan's treatment among the units still following the plan, split by whether they
  then took it. It draws one block of panels per plan, up to three, or the plan that `regimen=`
  names. `censoring=True` adds each time point's chance of staying in the study. An incremental or
  modified treatment policy has no single chance to draw, so `overlap` refuses it and `weights`
  draws its weights.
- On the same fit, `learners` stacks each model's Super Learner weights by time point, and
  `calibration` draws each probability model at each time point. Both draw the outcome models of one
  plan, the first unless `regimen=` names one, and the models of one cause, the first unless
  `cause=` names one. `nodes=` and `horizon=` choose further.
- A structural nested mean fit draws, in `overlap`, each time point's chance of each treatment
  level, with the margin from 0 and 1 that its positivity summary counts.
- A blip projection fits one model at each treatment time, so `overlap`, `weights`, `learners`
  and `calibration` refuse it and name `result.node_fit(t)`. All four plots accept the
  diagnostic view returned at two to four folds.
- An adaptive fit with external data draws, in `overlap`, each trial patient's chance of
  treatment and each row's chance of being a trial row, with the floor its positivity warning
  checks. Its nuisance report keeps learner names only, so `learners` and `calibration` refuse.
- A continuous-time survival fit draws, in `overlap`, each person's predicted chance of the
  treated arm. Its floor bounds the product of the chance of the arm and the chance of staying in
  follow-up just before a target time, so `overlap(result, censoring=True)` adds that product for
  each arm, with the floor drawn. The default is the last target time. Pass `horizon=t` with
  `censoring=True` to select a time that matches a value in `result.horizons` exactly.
  `weights` draws, at each target time, the weight that inverts
  that product for each person under the arm they received, or under the other arm with
  `counterfactual=True`. `learners` draws each hazard's and the treatment model's candidates with
  the chosen one marked; a cross-fitted fit keeps the first fold's choices. `calibration` draws
  the censored PIT histogram of the fitted survival curve and of the censoring curve, one panel
  each, against the flat line a calibrated curve gives, with the merged low bins shaded and each
  test's p-value in the subtitle; `calibration(result, horizon=k)` draws instead the predicted
  risk at `result.horizons[k]` against an observed risk weighted by the fit's censoring curve,
  per decile of predicted risk. `calibration(local_calibration(result))` draws the local test's
  readings instead: for each curve, the predicted bin masses of the held-out rows that deviate
  most and least from uniform. `regimen=` is refused, since the fit has no regimens.
- On the same fit, `curve` draws each arm's risk, or its cumulative incidence of each cause in one
  column per cause, and their difference below. Each estimate is a point at a time in
  `horizons=`, with its interval and, when the fit holds one, its simultaneous band. Nothing is
  drawn between those times, because the fit estimates no risk there.
  `curve(result, measure="rmst")` or `"rmtl"` draws the restricted means at the times in
  `restricted_horizons=`. `result.plot()` calls `curve`.
- A continuous-time longitudinal fit (`ContinuousLongitudinalTMLE`) draws, in `curve`, each
  regime's risk, or its cumulative incidence of each cause, at the times in `horizons=`, with the
  difference of every other regime from the reference regime below. `result.plot()` calls
  `curve`. `learners` draws the candidates of each hazard, the visit intensity, the censoring
  hazard and the treatment model, with the chosen one marked; a cross-fitted fit keeps the first
  fold's choices. The fit keeps no per-row treatment probability or weight, so `overlap`,
  `weights`, `balance` and `calibration` refuse it. `calibration(censored_pit(result))` and
  `calibration(local_calibration(result))` draw its clocks' readings instead, as on an `LTMLE`
  fit with event hazards.
- A `riesz_tmle` fit draws, in `weights`, the size of the Riesz representer that multiplies each
  stage's residual, with the effective sample size it leaves, stage by stage for a point fit and
  time point by time point for a fit over time. The representer is the weight the fit stored, so
  a fit that learned it without a treatment model draws the same quantity as one that built it
  from that model. Such a fit has no treatment probability, so `overlap` refuses it, and
  `bootstrap` refuses every `riesz_tmle` fit, which reports no bootstrap.
- On a time-to-event fit with a grid of check times, `curve(result, measure="rmst")` or
  `"rmtl"` draws the restricted mean at each grid time whose lower risks the fit holds, and the
  restricted means declared in `restricted_horizons=` otherwise. A `RegimeContrast` fit draws the
  differences in one panel. `forest` puts a plan's restricted mean, in time units, in the same
  level panel as its risks, since it groups rows by scale only; read the axis with that in mind.

- `balance` on a point fit whose table has null bands draws each band as a thin line beside the
  filled marker, multiplied by the sign of the difference so it sits on the absolute scale: a
  marker outside its line is a finding. Pass the `CovariateBalance` itself so the figure draws
  that table's bands, with its seed, rather than computing them again
  ([null bands](../technical-reference/validation-methods.md#covariate-balance-and-its-null-bands)).
- `balance` draws a longitudinal, time-to-event or continuous-time survival fit's covariate
  balance over time, which `covariate_balance` computes. At each treatment time it compares the
  covariates recorded so far across the treatment, among units with the same earlier treatments,
  before and after weighting. The default view has one panel per treatment time, each marker a
  covariate's difference averaged over those groups. `view="panels"` draws each group's difference
  as a dot, and `diagnostic=` picks the check: `"confounding"`, `"feedback"` (later covariates
  across an earlier treatment), `"censoring"`, or a continuous-time fit's `"joint"`. A survival
  fit has no feedback check, because its later covariates exist only for units still free of the
  event, and a continuous-time fit has no groups of earlier treatments, so it draws the default
  view only. When a discrete-time table carries bands, the figure's notes count the findings of
  each stratum's null band; the averaged markers carry no band.

A continuous-time fit's truncation curve carries the point-treatment columns, so `sensitivity`
draws it.
