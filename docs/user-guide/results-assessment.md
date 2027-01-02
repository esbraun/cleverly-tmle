# Use and save a result

A fitted result (`CausalResult`) holds each estimate, any available interval, the models and settings that
produced it, and what the checks need. This page reads it from code, and saves and loads it.
[Read cleverly's output](reading-output.md) reads the printed summary, and
[confidence intervals](inference.md) explains the intervals. After loading, use
`result.ratio()` on two saved arm means to get the risk ratio with the same
interval rule as a fit that requested it directly.

## Use a summary in code, and plot a result

A summary is also data. It is a string, so `print` and `str` give the text. The same object holds
the parts, so a program does not need to parse the text.

```python
summary = result.summary()
name = list(result.estimates)[0]
row = summary.table().row(name)
print(summary.heading)
print(name, row["estimate"].value, row["95% CI"].text)
print(summary.note_codes)
```

`summary.table()` returns the estimates table, and `.row(name)` returns its cells, each with the raw
`value` and the printed `text`. `summary.facts` maps each header label to its value, and
`summary.notes` lists the notes. A check's `summary().reading` gives its one-sentence verdict.
`summary.as_html()` returns an escaped HTML fragment, and a notebook shows it without a call.
`repr(result)` is one short line that names the method and the estimates.

To see a result instead of reading its table, draw it with `cleverly.plotting`: the [plot
results](../examples/plots.ipynb) tutorial draws the estimate, the overlap and balance checks, and
the sensitivity analyses. The overlap plot (how the predicted chances of treatment compare between
the groups), the learner plot and the calibration plot also draw a fit of a treatment over time, one
panel per time point, and a fit that adds rows from outside the study, such as an external control
group. [Plotting](../api/plotting.md) lists which results each plot draws.

## Result structure

A ratio of policies that share observations can have a skew-adjusted
interval on the log scale. Use the reported limits when assessing the
result. See [intervals](inference.md).

Check `estimate.supplies_inference` before reading its interval. For example, a
[sum of competing risks](inference.md#when-every-patient-has-had-an-event)
can lose its interval even if each risk has one. Saving and loading the result
preserves the information needed to check a new sum. A [hazard risk](inference.md#when-one-treatment-group-has-just-one-outcome-value) can also keep its interval when a treatment group has zero events. Check each comparison separately.

A saved fit can check a direct difference or ratio even when a mean has
no interval. When a comparison of time lost uses one risk per plan, the same
comparison of survival time reverses the sign. For example, an interval of
2 to 5 days lost becomes −5 to −2 days of survival. Ask for the difference
directly from the saved risks. If the comparison has an interval only because it accounts
for a constant level, transforming it later loses that interval. Check the transformed
result's `supplies_inference` before reading limits.

To change the scale of a comparison, call `result.contrast()` again on the
original fit with the new `transform=`. With repeated splits, this
[transforms each comparison](../technical-reference/inference.md#transformed-parameters)
before taking the median.

A result (`CausalResult`) is a read-only mapping from each row name of the summary, such as `ate` or
`ey[1]`, to that row's estimate (`ParameterEstimate`). A dose-response curve, a conditional effect
curve and an exact-event-time survival fit return results with a different shape; [results and
assessment](../api/results-assessment.md) lists what each one has.

```python
names = list(result.estimates)
table = result.to_frame()
covariance = result.covariance(names)
point = result[names[0]]
treated = next(alias for alias, key in result.parameter_keys.items() if key.value == 1)

print(point.psi, point.std_error, point.ci, point.pvalue)
```

`point.psi` is the point estimate, and `std_error`, `ci` and `pvalue` are the other three columns of
the summary table. `result.covariance(names)` gives how the estimates vary together. For the value of
the best possible treatment rule, `point.regret` holds what the interval adds for the
[gap between the learned rules and the best rule](learned-rules.md).

A longitudinal coefficient with `truncated_cumulative_plugin` keeps its point. Leave the
interval blank when you export it. The range in `plugin_interval` is a diagnostic. A
difference that names that coefficient also loses its interval.

Keep `cautions`, `caution_counts` and `assumptions` with the interval. Where the
table reports an inference status, `influence_curve` means it shows an interval.
Read the [cautions](reading-output.md#cautions) and check assumptions about the
[outcome](inference.md#when-rare-outcomes-are-missing) and the
[clusters you sampled](inference.md#kinds-of-clusters-the-sample-can-miss).

How do you find all the intervals with the same caution? Filter the `cautions`
column in `result.to_frame()`. To match a single code exactly, split each string
on a comma followed by a space and check whether the code is in that list.

| Field | Estimate's `to_dict()` | `result.to_frame()` |
| --- | --- | --- |
| `cautions` | List of reason codes | One string in a fixed order, with codes separated by a comma and a space. An empty string means no caution. |
| `caution_counts` | List of records with `code`, `count`, `line`, `where`, `share`, `non_events` and `level_outcome` | JSON string containing the records. An empty list is stored as `"[]"`. |
| `assumptions` | List of sentences | JSON string containing the sentences |

Use `json.loads` on the last two columns to get the lists back. On the estimate
itself, `point.cautions` is a tuple of caution objects and `point.assumptions` is
a tuple of sentences.

Keep the matching fields with each set of limits. For example, `simultaneous_lower`
and `simultaneous_upper` go with `simultaneous_cautions`, `simultaneous_caution_counts`
and `simultaneous_assumptions`. A row outside the band has null band fields. A
standalone band uses the plain names. Look for `bootstrap_`, `band_`, `adjusted_`,
`fold_evaluated_` and `pooled_` on tables that compare those results.

After loading a result, `result.bootstrap.interval(name)` still tells you whether the range
is for diagnosis only or the fit withheld the interval. A pair of numbers can have either
warning.

Read the notes for each bootstrap interval separately. For a model of how the
effect varies, limits are missing when more than half the resamples could not
estimate the model.

A fit that withholds its interval, such as a collaborative fit with the default `"greedy"` strategy,
keeps its point estimate and refuses `std_error`, `ci` and `pvalue` with `CapabilityError`. The
[inference status](../technical-reference/inference.md#inference-status) table lists each case, and
[parametric per-arm
intervals](../technical-reference/collaborative-tmle.md#parametric-per-arm-intervals) gives the
conditions under which a collaborative `"oat"` fit reports one. The property
`result.inference_status` gives the status of the fit, and `point.supplies_inference` gives it for
one estimate. On a fit that withholds its interval, `point.plugin_std_error` and
`point.plugin_interval` give the standard error and interval that the usual formula would report,
which no theory or study shows to be valid for this fit. The same holds for one estimate that
[fewer than 3 rows decide](conditional-effects.md#a-modifier-value-that-few-rows-have) in a fit
whose other estimates have intervals. Each is a diagnostic, and neither is a
confidence statement.

`result.parameter_keys` maps each row name to a `ParameterKey`, which holds the parts of the name as
fields, such as the treatment level (`key.value`) and the subgroup (`key.stratum`). Select rows in
code by those fields, as the `treated` line above does, and not by parsing the printed name. On a
fit with baseline strata, `key.stratum == ("high",)` picks the estimate of the `high` stratum.

`result.estimate` is the sole `ParameterEstimate` only when the result holds one estimate, and
`result.psi()` is its numeric point value. With several, index the row name or pass a name to `psi`.

### What a result keeps

A result holds its own copy of the learners, the settings and the question it was fitted with. If
you change a learner or edit a list of treatments after the fit, neither the result nor a
refutation of it changes. To run a refit with other settings on purpose, change the copy that the
result holds:

```python
from sklearn.linear_model import LinearRegression

result.estimator.outcome_learner = LinearRegression()
refit = result.estimator.refit(result.data)
```

This affects later refits and summaries of `result`, and no other result of the study.

A few objects cannot be copied and stay shared, so do not change them after a fit: a function you
wrote and the values it reads, an object of a class of your own, such as a policy or a method, a
`UserDict` or `SimpleNamespace`, a tuple or set class with a constructor of its own, an object
stored in a cell of a frame or as the key of a dictionary, an attribute that your subclass adds to
a dict, a list or a hazard learner, a learner that scikit-learn's `clone` refuses, and a prefitted
model in a `FrozenEstimator` that Python's `copy.deepcopy` refuses, such as one that holds a lock or
an open file. If you subclass an estimator and store something on `self` during the fit, read it
from `result.estimator`.

## Save and load a result

```python
from cleverly import load

result.save("analysis.joblib")
restored = load("analysis.joblib")
assert restored.parameter_keys == result.parameter_keys
assert type(restored.method) is type(result.method)
assert type(restored.method.models.outcome_learner) is type(result.method.models.outcome_learner)
```

Change the file name to your own. The three `assert` lines only show that the loaded result names
the same estimates, method and models; you do not need them. The file holds the whole result,
including unfitted copies of the outcome and treatment models, so a loaded result can still run
the checks that refit its models. It holds your data once: the columns the design uses, as the
study checked and encoded them, and, for a point-treatment design, the other columns of your
frame, which `assess_score` can read as a score.

`save()` writes the result with `cloudpickle`. It saves an importable function or class by
reference, and a lambda, a closure, or an object defined in a notebook or in `__main__` by value,
so a result keeps the treatment rules, models and other functions you wrote inline. A by-value
object loads only under the Python minor version that saved it. A [mediation fit](mediation.md)
saves and loads the same way.

A saved policy difference keeps its [flag](inference.md#when-a-policy-difference-gets-a-flag)
and the variance used for the interval. Reading a different confidence level keeps
both. For a saved AdaptiveIPTW fit, subtract the two policy means directly
to check for outcomes the observed followers may have missed. Subtracting
two differences loses that check. Repeating the analysis at a different treatment probability bound checks
the new weights, so both the cautions and the interval width can change.

The loader is `joblib.load`, which uses pickle. Loading can execute arbitrary code, so load only
trusted files. Use an environment with the same Python minor version and compatible sklearn and
third-party estimator versions.

`result.save()` records the `cleverly` version that wrote the file. When another version saved it,
`cleverly.load()` warns with `VersionMismatchWarning` and loads the file as saved, with no
migration. Its cautions, check reports and saved check answers can differ from what this
version computes, so fit the analysis again with this version. Development snapshots between two
releases share one version string, so the check does not see a change between them.

## Go deeper

### What a loaded result can redo

Print `restored.replayability.summary()` to see what a loaded result can redo: show its stored
checks, re-estimate from its stored models, refit the models, or rerun on changed data. A note names
any part the result lacks. Read `result.diagnostics.capabilities` before you run a check on a loaded
file. Each row declares what it needs to redo, and `available` is `False` when the file cannot
supply it. The row names the missing part (its slot), so you learn the answer before the check runs.

A result can also hold an estimator that was copied or changed after the fit into a setup the
package refuses, such as a cross-fitted continuous outcome without its known range (`q_bounds`).
Such a result still gives its point estimates and the checks that rerun the correction step on its
stored models, such as the curve over caps on extreme weights. Checks that fit new models, such as
`refute()` and `simulated_confounding()`, read `unavailable`, and `estimator.refit()` raises
`CapabilityError` before it fits anything. Fit the analysis again under a setup the package accepts.
[Replay-only
unavailability](../technical-reference/scope-and-refusals.md#replay-only-unavailability) lists each
refused setup and the code the result records, and [truncation
stability](../technical-reference/validation-methods.md#truncation-stability) covers the weight-cap
curve of a guarded `DRTMLE` fit.

A `method="riesz_tmle"` result checks itself as it loads: the stored weights must multiply to
the stored products, and the scores recomputed from the stored arrays must equal the stored
ones. A file that fails raises an error naming the first check, before you read any number from
it.

The saved file carries the answers of earlier checks (the assessment cache). A result you derive
with `dataclasses.replace` does not. The cache key records the check and its arguments, and it
records nothing about the result that answered them, so a derived result starts with an empty cache
of its own.

A curve from `fit.effect_curve()` on a [conditional effect](conditional-effects.md) saves and loads
the same way as a result. The loaded curve keeps its coefficients, their joint covariance, the
declared modifiers and basis, and any band, so `curve.predict(rows, interval=True)` evaluates it at
new rows after loading.

### Tell two fits apart

When two runs of the same analysis disagree, `result.provenance` says what differed. Its
`data_fingerprint` is a short digest of the outcome, treatment and covariates.
`design_fingerprint` digests every array the fit read. It also moves when the weights, the cluster
labels, the strata or another declared design column change. `fold_fingerprint` digests
the realized fold split, and `package_versions` names the version of `numpy`, `scipy`, `sklearn`
(scikit-learn), `narwhals` and of each library the fit's models come from, such as `catboost`.

```python
record = result.provenance
print(record.data_fingerprint, record.design_fingerprint, record.fold_fingerprint)
print(record.package_versions)
```

Equal data and design digests mean both fits read the same arrays. The default unstratified split
depends only on the row count, the cluster labels and the seed. A stratified split also moves with
the row order and the scikit-learn version.

### Limit the memory of saved answers

A result can reuse earlier checks from its assessment cache. Each call returns its own copy
of the report's values, so editing a returned report does not change later answers. The fitted
models a report holds are the fit's own and are shared.

The cache keeps an answer under a key built from the content of every argument, so a pandas
Series or an array keys by all of its values. An argument with no such key, such as a lambda or a
function defined in a notebook, is answered on every call and never kept. A refit with no seed
then draws a new one each time.

Most answers are a few kilobytes. The inputs to the missing-confounder bound that
`result.sensitivity.elements()` returns, and that `run_all()` and `assess()` compute along the way,
hold four numbers per row. At a million rows that is about 32 MB for each estimate and each choice
of `nu2_estimator`, the estimator of the bound's weight term ([sensitivity
analysis](sensitivity.md)). A derived risk ratio holds one number per row. Many distinct requests on
a large fit can therefore add up.

Set `result.assessment_cache.max_bytes` to a number of bytes to cap the memory of all saved answers.
When the total passes the cap, the cache drops the answers it can compute again exactly from the
fitted result, least recently used first, and a later call recomputes a dropped answer with
bit-for-bit the same numbers. It never drops an answer that refits a model, draws a random seed of
its own, fits a learner or runs work in parallel, because computing that again could give different
numbers. Those answers count toward the cap and can hold the cache above it.
`result.assessment_cache.info()` lists each answer with its size and whether the cap may drop it,
and `result.assessment_cache.evict()` drops every answer it may drop now.

There is no cap by default. A cap trades memory for the time to recompute, and `save()` writes only
the answers that survive it. `result.assessment_cache.clear()` removes every answer, including the
refits; a repeated unseeded refit then draws a new seed, as it would after any removal.

On a single-time treatment fit (`TMLEResult`), inspect `result.assessment_work()["reuse"]`
before [budgeting for the model checks](assessment.md#budget-for-the-model-checks). With no
cap, `expected` means the cache holds the model report or both the validation and diagnostics
reports for the default call. Otherwise you see `cold`. With a cap you see `uncertain`, since
the cache can drop the model report between validation and diagnostics, making both run the
same simulation.

`result.assess(include_redraws=False)` skips the model checks even when the cache holds
their answers. The partial report leaves the full checks available through `result.assess()`
and never replaces a cached model report with a skipped check.

### Save a fit over time

For [SDR and IPSI survival models](inference.md#when-a-working-model-uses-a-visit-with-only-one-outcome),
the saved coefficient retains the plan, horizon,
visit and any named cause behind a withheld interval. Look for `event_free_visits`
in `result.to_frame()` after loading.

`result.save()` and `cleverly.load()` carry a longitudinal result through a round trip. The
artifact keeps the folds, the fitted mechanisms, the sequential steps, the targeting state, the
causal metadata, and the truncation replay recipe. It keeps the plan that the fit used. A result
fitted on an adapted panel keeps its `PanelLayout` and `unit_ids`, so `to_long_panel()` works on
the loaded result.

`save()` writes the result with `cloudpickle`. A rule, a policy density, a map, or a learner that
you define inline is saved by value. That covers a lambda, a closure, and a function defined in a
notebook or in `__main__`. A loaded result evaluates each of them again. An importable function
or class is saved by reference, so its module must import on the machine that loads the artifact.

A by-value object loads only under the Python minor version that saved it. Load such an artifact
with the same minor version, for example 3.13 for an artifact that 3.13 wrote.
`tests/unit/test_long_panel.py::test_policies_defined_in_main_survive_a_save_in_a_fresh_interpreter`
saves a lambda rule, a closure density, and an `each_node` rule from `__main__`. It loads them in
a new interpreter and compares the assignments and the density.

[What a loaded result can redo](results-assessment.md#what-a-loaded-result-can-redo) states the
shared contract for every result, including the assessment cache and the capability rows that a
restored artifact refuses. `tests/unit/test_serialization.py`'s
`test_longitudinal_result_retains_the_complete_fitted_graph_and_assessment` checks the round trip
against one cross-fitted, weighted, censored fit.
