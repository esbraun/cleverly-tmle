# Releases

This page defines the release process for `cleverly`. The
[Python Packaging User Guide](https://packaging.python.org/en/latest/) supplies the packaging
standards behind this process.

## Next release

Intervals marked † now have [cautions](../user-guide/reading-output.md#cautions).
Exports replace `support`, `support_reason`, `support_evidence` and `support_limits` with
`cautions`, `caution_counts` and `assumptions`, including their prefixed forms.
In `to_dict()`, these lists contain codes, records and sentences, respectively.
In `to_frame()`, `cautions` joins the codes with a comma and a space. The other two fields
contain JSON arrays. Shown intervals export `influence_curve`.

Cautions identify groups and plans by label. Records include `non_events` and
`level_outcome` so plots can reconstruct the finding. Repeated row names in a
forest plot keep separate findings. With exact event times and treatment visits,
`few_events` now flags fewer than 10 events of the cause by the target time.
The estimates and intervals stay the same.

`OutcomeTailWarning` has been removed. Without declared bounds on a continuous outcome,
the assumptions explain that unseen extreme values can make the interval miss.

A joint policy at a point treatment or a longitudinal visit can no longer assign
a combination of categories that no eligible row with positive weight holds.
Previously a fit could report a narrow interval based entirely on extrapolation.
This check covers only the categorical part and says nothing about the dose within
a combination. See [vector treatments](../technical-reference/point-treatment-tmle.md#vector-treatments).

A withheld longitudinal estimate now uses the cluster weights to centre its
influence curve even when all weights are positive. This corrects the diagnostic
standard error for unequal cluster weights. Shown intervals and the quantities
used by shown contrasts are unchanged.

Weighted fits now count positive weights for the finite-sample correction to standard
errors. Longitudinal fits also exclude zero weights from follower and overlap summaries
and checks on declared probabilities. A mixed policy that leaves treatment unchanged
by declaration avoids spurious ratio trimming. [Sampled refutation](../user-guide/refutation.md#refute-a-sample-of-a-large-fit)
checks the combinations of categories a policy needs on the sample.

A weighted point-treatment fit now stops before training if a requested treatment group
has only rows of weight zero. Previously it could report a mean and interval based on
extrapolation alone. The error names the group and, where relevant, its stratum or training
fold. [Check your sampling weights](../user-guide/data-design.md#observation-weights-are-not-estimand-weights)
before fitting again.

For a [shift policy](../user-guide/policies.md), the default classifier now learns the
dose range from training rows with positive observation weight. This can change estimates
and intervals when a row with weight zero extends the range. The point fit also uses
positive weights for its warning about doses outside the range. A declared point mass
now needs a row with positive weight in every training set, including for vector treatments.
The `ratio_trim` threshold and its reported shares leave out rows with weight zero.

The comparison used four samples of 600 with logistic learners and no cross-fitting.
The lowest and highest 2% of first doses received zero weight.
The fix moved estimates by up to 0.115 standard errors for
`TMLE`, 0.204 for `LTMLE` and 0.207 for `SDR`. Adding 70 rows with zero weight and doses
between −9 and 14 moved them by up to 0.118, 0.052 and 0.053 standard errors, respectively.
These comparisons use the standard error after deleting the excluded rows. With all
weights positive, the estimates, intervals and influence curves matched the previous
fits bit for bit, both in sample and with five folds.

Corrected the whole-node diagnostic spread for very few independent units.

A binary rule mean can now have a wider interval when followers at one final treatment
level all had the same outcome. Check [the assumptions](../technical-reference/inference.md#a-binary-rule-mean-with-a-constant-final-level).
The interval is withheld if a saved or edited point estimate loses its arm correction.

Rows with zero observation weight no longer count toward
[declared stopping thresholds](../technical-reference/point-treatment-tmle.md#the-three-rules)
in point and longitudinal TMLE. Under those rules they no longer change the step length
of a joint update within a fold or the initial metric of a one-step hazard fit. They also
no longer determine when DR-TMLE stops or switches to a bounded tilt, or how
[direct Riesz fits](../technical-reference/riesz-tmle.md#the-direct-representer) choose
their dictionary and penalty. Estimates, intervals and diagnostics can change.
A direct fit now reports which fold and stage lack positive training weight.

On a repeated fit, `result.repeats[r].estimates[name]` now gives a point and a descriptive
spread. Read the interval, test and cautions from `result[name]`. A blip node with
two to four realized folds also gives points only. The four node plots still work.
See [repeated splits](../user-guide/longitudinal-estimators.md#repeat-the-fold-draws).

`TMLE.retarget` now applies the [arm leverage correction](../technical-reference/inference.md#arm-leverage-correction)
to one split. Its interval can change. The point estimate stays the same.
If you applied the correction yourself, remove that step.

A [longitudinal working model](../technical-reference/msm-projections.md#the-longitudinal-projection)
can now withhold an interval when a rounded interaction hid a constant outcome in one
group. Each group uses the same rounding tolerance for outcomes the coefficient reads
under that regimen at that horizon. The estimate and its diagnostic variance stay the same.

[`ParametricMechanism`](../technical-reference/nuisance-learners.md#parametric-learners-with-a-stacked-score)
can now fit tightly grouped predictions by centering and scaling their logits. Use `predict`
or `predict_proba` to avoid cancellation in the expanded coefficients. A Super Learner may
keep another candidate and a bootstrap may retain more draws, changing the interval.

Rows with zero observation weight no longer affect treatment density bins, their training
records or dose support counts. Weighted estimates, intervals and warnings can change.
A [dose-response curve](../technical-reference/dose-response.md#the-estimator) now requires
at least 20 distinct doses and an interval inside the range among rows with positive weight.

`SDR` and `IPSI` survival working models now withhold a coefficient's interval when the
coefficient uses a visit where the regression saw only zeros or only ones. The estimate
stays the same. The `event_free_visits` column
[names the plan and visit](../user-guide/inference.md#when-a-working-model-uses-a-visit-with-only-one-outcome).

`ParametricGFormula` now fits a plan that changes the odds of treatment at one visit and
follows a stochastic or modified treatment policy at another. Previously such a
[plan](../technical-reference/parametric-gformula.md) stopped with an error.

Changing a time grid from weeks to days now scales both limits of a
[restricted mean difference](../technical-reference/longitudinal-tmle.md#restricted-means-declared-on-the-estimand)
by seven even when only one risk per plan enters the difference. Previously the change
of units could switch the interval method. Very small grid spacings could also
change or suppress the interval for a [difference with a constant treatment
level](../technical-reference/inference.md#a-difference-with-a-constant-treatment-level).
The fit now avoids losing that interval when it computes the skew correction.

`cleverly.inference.results.transform_estimate` now raises `ValueError` for a pooled median of
repeated splits and for an estimate that already has a transform. Either one could give a wrong
interval. Pass the transform to `result.contrast()` on the original fit.

Point-treatment fits now warn when the treatment model assigns an arm zero probability
for every row used in a group. The [warning names the arm](../technical-reference/point-treatment-tmle.md#conditional-population-effects)
so you can check the predictions and refit. Estimates and intervals stay the same.

Ratios of policies that share rows can now have wider, asymmetric intervals.
Attributable risks and fractions, indirect mediation effects and incremental
mediation effects also account for outcomes that few rows decide.

The interval of a binary population attributable fraction now widens for independent rows
when nobody in a [group has an observed outcome](../technical-reference/policy-ratio-interval.md#what-changed-for-the-population-attributable-fraction),
or when all its observed outcomes agree. Limits can become several times wider, and the
point estimate stays the same. Refit saved analyses to obtain them. A small group that shows
both outcomes among very few responders gets no extra width, so its interval can be far too
short.

With `delta=`, TMLE now widens the interval of a binary risk, risk difference, risk ratio or odds
ratio when a group has few or no observed outcomes. Point estimates stay the same. With about
two responders in a group the old 95% interval covered 34% to 51% and the new one more than 99%.
With poor overlap a typical interval of a risk difference is 1.5 times as wide. The interval of the risk of one arm
can still be too narrow: in a setting where a small group had a high risk, the 95% interval of the
treated risk covered only 89.6%, and 88.4% when nobody in that group responded. Most misses lay
below the truth. A separate study is investigating this shortfall. A wrong response model can
still leave any of these intervals far too narrow. See the
[coverage study](../technical-reference/policy-ratio-interval.md#coverage-study).

For binary outcomes, [missingness tilts](../technical-reference/validation-methods.md#targeted-missingness-tilt)
now give limits for attributable risk and fraction where the table used to say
“Missing limits”. Points stay fixed. Existing intervals can widen by more than
10%. With weak overlap an interval can still miss even with both outcomes observed.

For independent rows, intervals of binary attributable risks and fractions now also allow for
sampling error when nobody in a group has an observed outcome. In one
setting coverage of such samples rose from 84% to 96% for the risk and from 87% to 94% for the
fraction, and the median fraction interval is 1.2 times as wide. See the
[evidence](../technical-reference/evidence.md#where-the-repeated-sampling-evidence-lives).

The fast longitudinal bootstrap now works when a panel has fewer than ten distinct
rows, as can happen with a binary covariate, treatment and outcome. The panel still
needs at least ten observations. With a continuous outcome it no longer drops a draw only
because the draw has fewer than ten distinct rows, which could change the bootstrap
interval of a small panel.

For clustered data, [intervals of binary attributable risks and
fractions](../technical-reference/inference.md#clustered-attributable-intervals) now widen when few
clusters in a treatment and covariate group have an observed outcome. When no cluster does, they also
allow for the sampling error of the other rows. Point estimates stay the same. With poor overlap a typical interval is about 1.3 times as wide, and with few responding
clusters it can be several times as wide. Refit saved analyses for the new limits. A small group that
shows both outcomes rarely gets extra width. In one setting the intervals of such samples covered only
67.7% for the risk and 68.0% for the fraction. Check response counts by treatment and covariate
group even when the interval is marked supported. See the
[results](../technical-reference/evidence.md#clustered-attributable-effects).

Estimates that use a treatment arm with a single observed outcome now lose their interval
for costs as well as yes/no outcomes. This includes a constant final outcome among a
regimen's followers. The estimates stay the same. With three or more treatment arms,
effects among the treated or untreated can regain an interval when only an unrelated arm
is constant. See [inference](../technical-reference/inference.md#small-sample-scale).

When every follower still at risk has an event, a
[sum of competing risks](../technical-reference/longitudinal-tmle.md#when-every-follower-has-had-an-event)
can now lose its interval even if each cause has one. The estimate and diagnostic spread
stay available. In a mixed `incidence_total()` table, each row that supplies inference
keeps its standard error.

AdaptiveIPTW now rescales the direction of each propensity update internally.
Small outcome units could cause a spurious convergence warning. At very small
or large scales the targeted estimate itself could change after conversion
back to the original units, sometimes without a warning.

The [AdaptiveIPTW guide](../technical-reference/adaptive-iptw.md#the-estimator)
now explains why adding a constant to a continuous outcome can move the targeted
ATE estimate. With `form="one_step"`, the estimate stays the same if each arm's
reduced predictions shift by that constant.

With the [parametric g-formula](../user-guide/longitudinal-estimators.md), a binary outcome and a plan that
changes the odds of treatment, the interval of a difference between two plans can now be many
times narrower. The old one took the observed treatment for the planned one and was far too
wide. Estimates stay the same. For a plan that changes the odds at every visit,
`result.diagnostics.support()` now gives its table instead of an error.

Clustered longitudinal estimates now count the clusters that follow a plan
[through each visit](../technical-reference/longitudinal-tmle.md#clusters), also when the plan draws
some treatments at random or gives a treatment zero probability. Before, such plans counted every
cluster. Intervals can widen. With fewer than three effective clusters the estimate stays and its
interval is withheld.

## Release history

- [cleverly 0.2.12](release-notes-0.2.12.md)
- [cleverly 0.2.11](release-notes-0.2.11.md)
- [cleverly 0.2.10](release-notes-0.2.10.md)
- [cleverly 0.2.9](release-notes-0.2.9.md)
- [cleverly 0.2.8](release-notes-0.2.8.md)
- [cleverly 0.2.7](release-notes-0.2.7.md)
- [cleverly 0.2.6](release-notes-0.2.6.md)
- [cleverly 0.2.5](release-notes-0.2.5.md)
- [cleverly 0.2.4](release-notes-0.2.4.md)
- [cleverly 0.2.3](release-notes-0.2.3.md)
- [cleverly 0.2.2](release-notes-0.2.2.md)
- [cleverly 0.2.1](release-notes-0.2.1.md)
- [cleverly 0.2.0](release-notes-0.2.0.md)
- [cleverly 0.1.7](release-notes-0.1.7.md)
- [cleverly 0.1.6](release-notes-0.1.6.md)
- [cleverly 0.1.5](release-notes-0.1.5.md)
- [cleverly 0.1.4](release-notes-0.1.4.md)
- [cleverly 0.1.3](release-notes-0.1.3.md)
- [cleverly 0.1.2](release-notes-0.1.2.md)

```{toctree}
:hidden:

release-notes-0.2.12
release-notes-0.2.11
release-notes-0.2.10
release-notes-0.2.9
release-notes-0.2.8
release-notes-0.2.7
release-notes-0.2.6
release-notes-0.2.5
release-notes-0.2.4
release-notes-0.2.3
release-notes-0.2.2
release-notes-0.2.1
release-notes-0.2.0
release-notes-0.1.7
release-notes-0.1.6
release-notes-0.1.5
release-notes-0.1.4
release-notes-0.1.3
release-notes-0.1.2
```

## Version policy

`src/cleverly/_version.py` is the sole version source. Hatch reads that file when it creates
distribution metadata. The installed package exposes the same value as `cleverly.__version__`.

The `0.1.N` series ran from `0.1.0` to `0.1.7`. The `0.2.N` series starts at `0.2.0`, and each
later release increments only the patch component. A release-bearing pull request changes the
version before review.

A release-bearing pull request is a change that the maintainer plans to tag after merge. Ordinary
pull requests do not change the version. The maintainer chooses the next policy after the `0.2.N`
series ends.

## Review a release

Prepare the release in a pull request from `main`.

1. Draft the notes with the [release notes template](release-notes-template.md).
2. Change `__version__` in `src/cleverly/_version.py` to the next unused `0.2.N` value, and commit.
3. Re-execute every example notebook from that clean commit, one at a time, and commit each:
   `python scripts/execute_notebook.py docs/examples/<stem>.ipynb`. The fast tier requires each
   notebook's stamp to name the new version. The offline notebooks take about 30 minutes in all;
   the TWINS notebook downloads its data and takes about an hour. If the data host is down, run
   TWINS on another machine or wait; do not skip it. Read each changed output, and update the
   prose that quotes a number that moved. A notebook pull request opened before the release
   brings in `main` and re-executes its notebook before it merges.
4. Run every pull request check, including the package checks.
5. Merge the reviewed pull request into `main`.
6. Run both heavy checks on that `main` commit, and wait until both are green:
   `gh workflow run ci.yml --ref main -f profile=full` and
   `gh workflow run verification.yml --ref main`.
7. Create the matching `v0.2.N` tag on the reviewed `main` commit.
8. Push the tag, and review both publishing environments in GitHub Actions.
9. Create the GitHub release from the tag, and paste the reviewed notes.

The documentation site deploys once `publish.yml` succeeds, from the tagged commit
(`.github/workflows/pages.yml`). A merge to `main` does not redeploy it. To publish a
documentation fix between releases, run the `pages` workflow by hand from `main`.

The workflow rejects a tag with another form. It also rejects a tag that differs from the source
version or points outside `main` history.

PyPI reads the project description and project links from distribution metadata. It has no
separate release-notes document in this process. The `Changelog` project link sends PyPI readers
to the GitHub releases page, which holds the notes for each version.

## Package gates

The package job builds one wheel and one source distribution. It applies these gates before an
artifact can reach a package index.

| gate | evidence |
| --- | --- |
| metadata | `python -m twine check --strict dist/*` |
| archive contents | `python scripts/check_distribution.py dist` |
| wheel install | a clean pandas environment runs `scripts/smoke_backend.py` |
| source install | a clean polars environment runs `scripts/smoke_backend.py` |

The archive check requires the MIT license and the `py.typed` marker. It also excludes the test
tree because `tests/canonical/` has a different license.

## Publish immutable artifacts

The `publish.yml` workflow builds the wheel and source distribution once. It uploads the same
GitHub artifact to TestPyPI and then to PyPI. The workflow does not rebuild between indexes.

Published files and versions are immutable. Do not delete and reuse a published version. Resume a
failed downstream job with the existing workflow artifact when GitHub permits it. Use a new patch
version when a released artifact needs a change.

## Configure Trusted Publishing

Configure the two package indexes before you push the first tag. TestPyPI and PyPI use separate
accounts and separate publisher records.

| setting | TestPyPI value | PyPI value |
| --- | --- | --- |
| GitHub owner | `esbraun` | `esbraun` |
| repository | `cleverly-tmle` | `cleverly-tmle` |
| workflow | `publish.yml` | `publish.yml` |
| environment | `testpypi` | `pypi` |

Create matching GitHub environments named `testpypi` and `pypi`. Require manual approval for every
deployment through the `pypi` environment.

Register each environment as a Trusted Publisher on its package index. The workflow requests an
OpenID Connect identity only inside the two publishing jobs. It stores no package-index token.

For a new project, use each index's pending Trusted Publisher form. The first accepted upload
creates the project. The PyPA
[publishing guide](https://packaging.python.org/en/latest/guides/publishing-package-distribution-releases-using-github-actions-ci-cd-workflows/)
explains the account-side setup and environment protection.
