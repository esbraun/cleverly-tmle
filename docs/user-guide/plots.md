# Which plot answers which question

Each function in `cleverly.plotting` answers one question about a result you already have, such as
the `result` that `effect.estimate(...)` returns in the [quickstart](../getting-started/quickstart.md).
It draws numbers the result holds and returns a matplotlib figure. It never draws an interval, or a
band (an interval that covers a whole curve at once), that the fit did not compute. Install
matplotlib with `pip install "cleverly[plot]"`.

```python
import matplotlib.pyplot as plt

from cleverly.plotting import forest, notes

fig = forest(result)  # each estimate with its confidence interval
print(notes(fig))  # what a reader of this figure needs to know
fig.savefig("effect.png", bbox_inches="tight")
plt.close(fig)  # in a script or loop, close each figure once it is saved
```

For a survival coefficient without an interval, check `notes(fig)`. With SDR or IPSI
the note can identify a visit where the regression used only zeros or only ones.

When you pass a custom function to `contrast()` and omit `scale`, the forest labels the
axis `Contrast` unless the estimate records the two means it subtracts. A line at 0 then
reads `Zero`, because 0 means no effect only for a difference. If your function is a
difference, pass `scale="difference"`. A log transform
sets how the interval is computed. For a ratio of two means, use `result.ratio(a, b)`
to get a ratio axis with a reference at 1 when the line is shown.

## Pick the plot by question

The last column names the method that draws the same figure from the object itself.

| question | function | what you pass | shortcut |
| --- | --- | --- | --- |
| How large is each estimate, and how sure is it? | `forest` | a fitted result, or several estimates | `result.plot()` on a point-treatment result |
| How does a result change over time, dose, policy or a modifier? | `curve` | a result over time, a dose-response curve, a conditional effect curve, a fit with exact event times, or a fit over a family of policies or treatment levels | `result.plot()` on a result over time, a fit with exact event times or a conditional effect curve |
| Did every kind of unit have a chance of each treatment? | `overlap` | a fitted result with a treatment model | none |
| Did weighting make treated and untreated units alike on each covariate? | `balance` | a balance table (`covariate_balance`), or a fitted result to compute it from; pass the table so the figure draws its null bands | `.plot()` on the balance table |
| At which time point do the weights grow too large? | `weights` | a result over time, a fit with exact event times, or a `riesz_tmle` fit | none |
| Do predicted probabilities or effects match what was measured? | `calibration` | a fitted result, its model report (`NuisanceModelReport`), a conditional effect curve's calibration check (`CurveCalibration`), or the local check of a fit with exact event times (`LocalCalibration`) | `.plot()` on the model report, the calibration check or the local check |
| Which learners carry the fit, and how sharp was the choice? | `learners` | a fitted result, or the record of an ensemble's or a collaborative fit's choice (`SuperLearnerDiagnostics`, `CTMLESelection`) | `.plot()` on those records |
| Does the estimate depend on how the rows were split to fit and check the models? | `repeats` | a fit that repeated the random splits at least twice (`repeats=`) | none |
| Is the bootstrap distribution close to normal? | `bootstrap` | a bootstrap result (`BootstrapResult`), or a fit that holds one | `.plot()` on the bootstrap result |
| How few rows or clusters carry the uncertainty? | `influence` | an estimate, or a fit and the name of one estimate | none |
| Does the estimate depend on a sensitivity setting, such as a weight cap? | `sensitivity` | a truncation curve, sensitivity bounds or a missingness tilt (`TruncationCurve`, `MarginalSensitivityBounds`, `MissingnessTilt`) | `.plot()` on each |
| How strong would hidden confounding need to be to explain the effect away? | `confounding` | a sensitivity contour, a simulated-confounding result or an E-value | `.plot()` on each |
| How much does treating by a score first gain over treating at random? | `targeting` | a curve that ranks units by a score (`TargetingCurve`) | `.plot()` on that curve |
| Do a simulation study's intervals cover the true value, and how do they miss? | `zipper` | a finished coverage study, which refits on simulated data with a known truth (`StudyResult`) | `study.plot()` |

You [choose and validate the learners](methods-learners.md#choosing-and-checking-learners)
for your analysis. No support label certifies them.

The [plotting reference](../api/plotting.md) lists which result types each shortcut belongs to, and
how the plots draw fits over time, fits with outside data and fits with exact event times. A
[mediation fit](mediation.md) draws its six estimates with `forest`, its treatment model with
`overlap`, which marks the lower limit applied to the three treatment and confounder models, and
its models' calibration with `calibration`. `curve`, `balance` and `weights` refuse it, because its
estimates lie along no axis and its rows are weighted by three models together. The
[plot results](../examples/plots.ipynb) tutorial draws the main figures on simulated data.

On a fit with exact event times (`ContinuousSurvivalTMLE`), `calibration` checks the fitted chance
of staying event-free and the fitted chance of staying in follow-up. Each person's place on each
fitted curve at their own time should be spread evenly between 0 and 1 when the curve is right,
so the plot draws a histogram of those places for each curve against a flat line. The test of
flatness reads only fits made with cross-fitting (out-of-fold predictions). It reports a
failure only on fits like those its
[first](../technical-reference/method-evidence/survival-calibration-continuous.md) and
[second](../technical-reference/method-evidence/calibration-columns.md) simulation studies checked:
ten folds (the default), at least 2,000 people, one or two kinds of event, and shares of events and
of censorings like the studies'. The number of covariates is limited too: eight for 2,000 people and
sixteen for 8,000, so four times the people allows twice the covariates. With more, the test fails
good models too often. On any other fit it prints the p-value alone. A test that does not fail found
no misfit, which does not
certify the curves; see
[calibration of the fitted curves](../technical-reference/continuous-time-survival.md#calibration-of-the-fitted-curves).
`calibration(local_calibration(result))` draws the local check, which looks for groups of people
whose places are not even, for the people the check found most and least uneven
([local calibration](../technical-reference/continuous-time-survival.md#local-calibration-of-the-fitted-curves)).

On a fit over time (`LTMLE` with event hazards, or `ContinuousLongitudinalTMLE`),
`calibration(censored_pit(result))` draws the same histograms for each fitted rate (the event, the
dropout and, in continuous time, the visits), read along each person's own follow-up. It gives a
pass or fail only for fits like those its
[simulation study](../technical-reference/method-evidence/longitudinal-calibration.md) checked,
and a p-value alone otherwise
([calibration of the fitted hazards](../technical-reference/longitudinal-tmle.md#calibration-of-the-fitted-hazards)).

A blip projection (`BlipProjection`) fits one model at each treatment time, so the overlap,
weight, learner and calibration plots refuse its result and name the call to make instead:
pass `result.node_fit(t)`. At two to four folds this gives points for inspection and still
works with all four plots.
[Blip projections](../technical-reference/blip-projections.md#assessment) lists what each
assessment reads.

## Read the notes before you publish

The figure shows no caveats; `notes(fig)` returns them. They say what a reader of that fit needs,
such as why an interval is missing or which numbers only describe the data. An estimate without an
interval is drawn as a hollow point.

The notes also say when the
estimate or its band is *experimental*: no simulation study covers a fit like it, the study of such
a fit did not measure this estimate, or a condition such as too few clusters applies. Include the
[outcome assumption](inference.md#when-rare-outcomes-are-missing) with a point TMLE estimate when
the notes give one, even for a supported interval. With clusters, include the note on [the kinds of
clusters the sample can miss](inference.md#kinds-of-clusters-the-sample-can-miss) too.

Before sharing a figure, read its [support labels](reading-output.md#read-the-support-label)
in `notes(fig)`. When a [targeting curve](conditional-effects.md#check-how-well-a-score-ranks-who-to-treat-first)
shows brackets for the TOC band, the notes give the band's label and reason for the score
you plotted. If you plotted the comparison score, the band note in `summary()` still describes
the primary score.

## Large data

When there is a lot to draw, some figures thin the marks so the figure stays readable and fast.
`max_points` on `influence`, `max_rug_points` on `curve` and `max_intervals` on `zipper` set how
many marks are drawn. `page` on `balance` picks which page of covariates to draw when there are
more than `max_covariates`. Each keeps the numbers the figure reports exact and only draws fewer
marks, as [large data](../api/plotting.md#large-data) in the plotting reference explains.

## Titles, labels and style

Every plot takes the same formatting keywords: `title=`, `subtitle=`, `xlabel=`, `ylabel=`,
`legend=` and `figsize=`, and one-panel plots also take `ax=` to draw on axes of your own. On
simulated data, `truth=` on `forest` or `curve` marks the known true values. The
[plotting reference](../api/plotting.md) describes each.

To draw a figure of your own in the same style, draw it inside `with cleverly.plotting.style():`.
The three series colours are `cleverly.plotting.PALETTE`, a tuple of hex codes, so you can match
them in other tools.
