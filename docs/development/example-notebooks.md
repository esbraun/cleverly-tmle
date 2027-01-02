# Example notebooks

This page tells you how to write a tutorial under `docs/examples/` as an executed notebook. A
tutorial shows its code, its output, and a plain reading of each output. The reader is the data
scientist that [Writing for readers](writing-for-readers.md#the-readers) describes: someone who
knows Python and regression, but not causal inference or `cleverly`, and who wants to run the
analysis and explain the result. That guide holds the writing rules for every markdown cell. This
page adds the rules that are special to a notebook: its outline, its code cells, its tests, and
how to execute it.

The [TWINS notebook](../examples/twins-causal-inference.ipynb) analyzes public data, and it is not a
program tutorial.

## What a tutorial notebook consists of

A tutorial has one stem, such as `cross-fitting`. The stem names both files you own.

| file | what it holds |
| --- | --- |
| `docs/examples/<stem>.ipynb` | the notebook, with its stored outputs and the execution stamp |
| `tests/unit/tutorial_semantics/<module>.py` | the reviewed callback. `<module>` is the stem with each hyphen replaced by an underscore |

The callback module defines `check(namespace)`. The fast tier runs the code cells of the notebook,
in order, in one namespace, and passes that namespace to `check`. The fast tier does not run a
refit cell. The next section defines a refit cell. The module can also define
`UNPRINTED_DECIMALS`, a mapping from a decimal the prose writes to the reason no output prints it.
The package docstring in `tests/unit/tutorial_semantics/__init__.py` states the convention.

A new tutorial joins exactly one topic page under `docs/examples/topics/`: a row of its situation
table and an entry of its hidden toctree, which places it in the sidebar. Only the two "Start
here" tutorials sit directly in the index's first toctree. It also joins the list
under that topic's heading in the [examples index](../examples/index.md), and a row of the methods
table there. `tests/unit/test_examples_navigation.py` checks that the index, the topic pages and the
notebooks agree.

The TWINS notebook downloads its data, so the offline fast tier does not execute it. Its module
`tests/unit/tutorial_semantics/twins_causal_inference.py` defines no `check`. It defines
`UNPRINTED_DECIMALS` and `check_stored()`, which read committed outputs only.

For TWINS, allow extra time per cell when executing the notebook or running `--check`.
The refutation cell alone can exceed the default 900 seconds.

```bash
python scripts/execute_notebook.py docs/examples/twins-causal-inference.ipynb --timeout 7200
```

### Refit cells and the slow tier

A refit cell calls `refute`, `simulated_confounding`, `benchmark`, a curve's `stability`, or
`CoverageStudy`, or passes `n_bootstrap=` or `checks=` to any call, such as `estimate`,
`Inference` or `diagnostics.learners`. A cell that reads a name that a refit cell binds is also a
refit cell. The function `refit_cells()` in
`tests/unit/tutorial_semantics/__init__.py` derives the set from the code. You do not tag a cell.

| tier | what it does with a refit cell | which callback it calls |
| --- | --- | --- |
| fast, `pytest -q -n auto --dist loadgroup` | compiles the cell and does not execute it | `check(namespace)` |
| slow, `pytest -q -n auto --dist loadgroup -m slow` | executes every cell in order | `check(namespace)`, then `check_refits(namespace)` |

Put each assertion on a refit result in `check_refits(namespace)`. Keep assertions on stored
outputs and probe logs in `check`, because the fast tier can read them. When `check` reads a
refit-bound name, the fast tier fails with a `KeyError` that names the refit cell.

`test_the_derived_refit_cells_are_the_reviewed_ones` lists the refit cells of each notebook. When
your notebook gains or loses a refit cell, update `REFIT_CELLS` in your callback module in the same
change.

These tests read your notebook. Each one but `test_the_derived_refit_cells_are_the_reviewed_ones`
carries the notebook in its test id, so the selection `-k <stem>` runs them, with `-m slow` for
the refit test. That test checks every notebook at once, so run it by name.

| test in `tests/unit/test_documentation_runtime.py` | what fails it |
| --- | --- |
| `test_every_notebook_has_an_internally_consistent_execution_artifact` | a code cell or an output that changed after the stamp, an error output, or non-contiguous execution counts |
| `test_every_notebook_records_its_repository_context` | a missing or malformed recorded half of the stamp |
| `test_every_published_figure_has_a_non_image_companion` | a figure with no printed values beside it |
| `test_tutorial_semantics_at_documented_size` | a cell that raises offline, a claim in `check` that no longer holds, or a cell whose printed text no longer matches its stored output (below). The test skips refit cells |
| `test_the_derived_refit_cells_are_the_reviewed_ones` | a refit cell that the callback module's `REFIT_CELLS` does not list, a listed cell that is no longer a refit cell, or a notebook callback module without `REFIT_CELLS` |
| `test_tutorial_refits_at_documented_size` | slow tier only: a refit cell that raises offline, a claim in `check` or `check_refits` that no longer holds, or any cell whose printed text no longer matches its stored output |
| `test_every_notebook_was_executed_on_the_current_version` | a stamp or a `setup` version line that names another `cleverly` version. A release pull request re-executes every notebook |
| `test_every_narrated_decimal_matches_a_stored_output` | a decimal in the prose that no stored output prints at that precision. This test also reads the TWINS notebook |
| `test_every_narrated_decimal_reads_an_output_in_its_own_section` | a decimal that no code cell of the reading's own section prints, or a stale `NARRATION_SOURCES` entry (below). This test also reads the TWINS notebook |
| `test_every_static_only_notebook_calls_the_current_api` | TWINS only: a `cleverly` call whose arguments the current signature refuses |
| `test_every_static_only_notebook_keeps_its_pinned_outputs` | TWINS only: a stored output that `check_stored()` requires |
| `test_every_notebook_passes_the_gated_reader_measures` | a gated measure of the [reader review](writing-for-readers.md#the-reader-review) that fails, such as more main-path words than the page's budget, or a page without exactly one level-two "Go deeper" heading after its `interpret` cell |

The fast tier compares what each executed cell prints, and the plain text of each value it
displays, with the cell's stored output. Figures, `stderr`, and the `cleverly` version line are
left out. A relative difference of 1e-4 passes, since fitted values change in about the sixth
figure from one machine to another, and so does one last-digit rounding change per cell beyond it.
A count that changes, or a result that moves, fails.

When it fails,
re-execute the notebook and correct every reading that quotes a moved number. Do not pin a library
to keep an old output. A cell whose in-process run cannot print what a kernel prints goes in the
callback's `UNREPRODUCED_CELLS`, with the reason; an entry fails once the cell reproduces. A cell whose learner turns that
machine noise into a larger change, such as a histogram gradient-boosting fit, whose float32 sums round
with the CPU, goes in `HARDWARE_SENSITIVE_CELLS`, with the reason. Its decimals may then differ by 1% of
their size or one last digit each, and counts must still match.

A reading may quote only the code cells of its own section: from the nearest heading above it to
the next heading of the same or a higher level, together with the code cells directly in the
sections around it. Each lesson under "Go deeper" is its own section. The `title` and `interpret`
cells summarize the page and may quote any code cell before "Go deeper"; a summary that quotes a
lesson under "Go deeper" names that cell in `NARRATION_SOURCES` too. A reading that quotes another section names the
cell in the callback's `NARRATION_SOURCES`, literal by literal, such as
`{"assessment-heading": {"0.0114": "estimate"}}`. An entry fails when the literal leaves the
reading, the named cell stops printing it, or the cell moves into the reading's section.

The link test `tests/unit/test_documentation_links.py` also reads the markdown cells. Every relative
link and every heading anchor in them must resolve.

## The page outline

Every tutorial follows this outline. The landmark column names the role of each section. Write
the heading itself as a landmark the reader recognizes, in words that fit the page, as rule R13 of
the guide asks. The title is the only level-one heading. "At a glance", each main-path landmark,
"Go deeper", and "Where to go next" are level two, and each lesson under "Go deeper" is level
three.

| landmark | contents | cell ids |
| --- | --- | --- |
| At a glance | the question in one sentence, the answer with its interval in plain words, and the one caveat that matters most, stated with its finding. Use the printed numbers of the main path | `title`, which also holds the level-one title. The title names the data situation first, then the question |
| The question | the decision, who it applies to, and what is compared, in the program's words. The quantity to estimate, in one plain sentence. A causal graph only where it informs, as [drawing a causal graph](#drawing-a-causal-graph) describes | `plan` |
| The data | the imports and the installed `cleverly` version, then what one row is, the columns, and the known answer of the simulated data | `setup`, `data` |
| Why a simple comparison misleads | the naive difference beside the known answer, and why it is off | `association` |
| Set up the analysis | the study description, the roles of the columns, and the conditions the answer needs. Mark each condition "the data can check this" or "this needs judgment" | `protocol`, `identify` |
| Estimate the effect | each fit, with each setting explained in a short list | one id for each fit |
| Check the fit | the overlap check and the model checks, read in plain words | `assessment` |
| Refutation | the refutation checks, each introduced by what it changes and what answer it should give. They may open "Go deeper" instead, as the word-budget paragraph below says | the refutation cell |
| What if a confounder is missing? | the sensitivity analysis that [the sensitivity table](#sensitivity-analysis-for-each-kind-of-fit) names for the fit. It may move under "Go deeper" only on the condition the word-budget paragraph below gives | `sensitivity` |
| What we can and can't conclude | the answer for the manager, the conditions it rests on, and the limits. Say here, once, that the page shows one simulated draw | `interpret` |
| How we know the method works | the simulation study that checks each method, and what it does not cover, as [the method-evidence section](#how-we-know-the-method-works) describes. It may open "Go deeper" when the main path needs its words | `method-evidence` |
| Go deeper | theory, comparisons between estimators, and the further checks that [the checks rule](#which-checks-a-page-runs) allows for this fit | the comparison cells, and `failure-mode` only when it is not the point of the page |
| Where to go next | the next tutorial and the related reference entries | `where-next` |

A lesson stays on the main path, before the conclusion, when it is the point of the page. An
example is the failure mode that the page's row in its topic page under `docs/examples/topics/` names,
such as "what happens when a model is wrong". Put it after the estimate and give it its own
level-two landmark. A tutorial can add other landmarks, such as a second population or a cap on
extreme weights. Give each one a heading, a code cell, and its reading.

The main path, everything before "Go deeper", has a word budget that the fast tier gates (the
[reader review](writing-for-readers.md#the-reader-review) gives the numbers). New material goes
after "Go deeper" unless it is the point of the page. A page that would cross the budget is trimmed
instead of given a larger one. "Refutation" may open "Go deeper" as a lesson, as it
does on several pages. When trimming is not enough, "What if a confounder is missing?" may move
there too, on one condition: the conclusion (`interpret`) says in plain words what it found and
which conditions no check on the page covers.

Keep each cell id that a callback reads, and each `text` graph fence. If content moves to another
cell, update the callback in the same change. Keep every scientific claim of the page, in plain
words, in a Details dropdown, or on a linked page, as rule R7 of the guide asks. Drop a claim only
when it is redundant or no longer true, and record the reason in the claim ledger.

`plots` is the one exception to the outline. It is a tour of the figures on four fits, not one
analysis, so it has no `plan`, `association`, `protocol` or `identify` landmark and records no
`StudyProtocol`: `point-treatment-tmle` shows those steps for the same design. Its
`method-evidence` lesson sits under "Go deeper".

For a learned regimen, explain why the interval is exploratory. Each pair of folds is fitted again.
`two-decision-rules` keeps the outline, but no result on it carries the protocol it prints. A
learned two-node regimen is fitted with `LTMLE` directly, because `CausalStudy` cannot declare it
([X11](../roadmap.md#x11-learned-policy-follow-ups) part (b2)). The page prints the record and
says that the result does not store it, and its callback calls `assert_protocol_recorded` with no
results.

A tutorial notebook is an end-to-end example that works. Do not show a refusal as a lesson.

| step | what to do |
| --- | --- |
| a step that would print a `CapabilityError`, a `DataError`, or a refusal message | change it to a working analysis, or remove it |
| a step that prints a capability list with unavailable rows | print only the rows that run |
| a statistical failure mode that runs and prints numbers, such as an interval that misses | keep it, as the failure-mode lesson |
| a limit that the reading must name | write the requirement in one sentence, such as "Declare `q_bounds` for a cross-fitted continuous outcome" |

### Drawing a causal graph

Draw a causal graph only when it informs identification, data construction, the estimator, or the
reading. Every node and every arrow must do one of these jobs. Under the graph, say in prose what
each arrow and each missing arrow assumes. Use a table only when there are four or more arrows to
describe.

Name each confounder, mediator, competing event, censoring variable, and effect modifier.
State which assumptions the graph encodes and which it leaves open. A `text` fence renders the
graph without an extra build dependency.

### Comparisons

Keep a comparison only when it teaches a real distinction. Do not add an estimator only as a
reference value. A comparison goes under "Go deeper", unless it is the point of the page.

| for each comparison | what to write |
| --- | --- |
| the estimands | the quantity each method estimates. Compare numbers only for methods that estimate the same quantity, or say that the difference is the lesson |
| the assumptions | the assumptions that each method adds |
| the mechanism | the feature of the simulated data or the problem that causes the difference, named before the output |
| the evidence | the diagnostic, population quantity, or registered study that shows the mechanism |
| the reading | what the difference shows. One simulated sample does not show a general property |

### The data step

Take the program's column names from one place, so every page uses the same names.

| generator | what to write |
| --- | --- |
| `make_nonlinear_bounded` | `frame, truth = navigation_data(n=..., seed=...)`, imported from `cleverly.datasets`. Do not rename its columns in the notebook |
| another generator | `frame.rename(columns=...)` with that generator's mapping. Each generator gives its `W` columns other meanings, so no shared mapping fits them |

Print the column names in the data step, such as `print(list(frame.columns))`. The printed names
show the reader which columns the page uses. Name the generator in the reading.

### The protocol step

`StudyProtocol` in `src/cleverly/protocol.py` records the scientific design. Every result fitted
from a study that carries it stores its fingerprint. Fill each field for the tutorial's question.
Then check each field and each unit name against the structural equations of the generator. For
example, do not call an outcome "standardized" when the generator draws it on its own scale.

| field | what to write |
| --- | --- |
| `target_population` | the population to which the causal question applies |
| `eligibility` | the inclusion and exclusion criteria, one entry each |
| `time_zero` | the event that aligns eligibility, treatment assignment, and follow-up |
| `treatment_strategies` | the strategies under comparison, one entry each |
| `treatment_versions` | the version of each strategy, in the same order |
| `outcome` | the outcome definition and how it is measured |
| `horizon` | the follow-up horizon |
| `intercurrent_event_handling` | the rule for each event after time zero that changes the outcome's meaning |
| `interference_unit` | the unit within which one assignment can affect another outcome |
| `assumption_rationale` | why the design supports each identification assumption |

The protocol does not store the contrast or the analysis. The typed estimand owns the contrast, and
the method owns the analysis configuration. The
[shared study design](../examples/index.md#the-shared-study-design) gives the program values.

Do not copy the program values into a notebook. Start from the helper in `cleverly.datasets` that
matches the design.

| design | helper |
| --- | --- |
| one navigation decision at the discharge-home order | `navigation_protocol()` |
| navigation decisions at discharge and later, with time zero at discharge | `longitudinal_navigation_protocol()` |

Pass the helper's result to `dataclasses.replace`, and give only the fields your question changes.
Reuse an unchanged entry of a sequence field by index, such as `*program.assumption_rationale[1:]`.
To add a strategy, such as a dynamic rule, append it and its version:
`treatment_strategies=(*program.treatment_strategies, "<the rule>")`. Write a new `StudyProtocol`
only when neither helper fits the design.

Print each protocol record once on the page, and read it in plain words as the study description
(see the guide's library words). The table gives where each notebook prints it.

| record | where the notebook prints it | later summaries of its study |
| --- | --- | --- |
| the record of the protocol step | the protocol step, with `"\n".join(protocol.summary_lines())` | keep the default `summary()`, which prints no protocol line |
| a record that a later step declares | the step that declares it, with `"\n".join(record.summary_lines())`, or with the fingerprint and the fields that it changed | keep the default |
| no record | nothing to print. A summary with `detail="full"` says that no study protocol was recorded | keep the default |

Every protocol that a notebook derives with `dataclasses.replace` needs two records. The reading
names the changed fields. The callback asserts the exact set with `changed_fields(protocol, base)`,
where `base` is the protocol that `replace` received.

## Rules for code cells

| rule | reason |
| --- | --- |
| Give every code cell visible output. Print text rather than rely on a bare last expression | the reading needs an output to interpret, and `--check` compares text |
| Print each number the prose quotes, rounded the way the prose writes it | the narration test compares prose decimals with stored outputs |
| Pass explicit, cheap learners to every fit. Prefer linear and logistic models where the lesson allows | the default learner library costs 30 to 120 seconds per fit |
| Do not pass a bare `HistGradientBoostingClassifier` as a treatment learner below 10,000 rows. Use a regularized or early-stopped booster, or a flexible parametric model, and check its calibration | scikit-learn stops the booster early only above 10,000 rows. Below that size, its default settings overfit the treatment model. The fitted propensities are then too extreme, so the standard error is too large and the default $\nu^2$ estimate can be negative |
| Print a score check as pass or fail and the rounded ratio to its threshold. Never print a raw residual below 1e-8 | a residual below 1e-8 is machine noise. It changes between machines, and `--check` then fails |
| Set every effective seed: the generator seed, `Runtime(random_state=...)`, and each learner's active `random_state` | a rerun must reproduce the stored outputs |
| Set `n_jobs=1` in `Runtime` and where a learner still uses that parameter. Do not pass a deprecated parameter that the installed learner ignores. A refit cell whose refits would pass the 5-minute rule below may run them on a fixed number of worker processes, such as `n_jobs=4` on `ContinuousSurvivalTMLE`, when the result is the same at any `n_jobs`; never `-1`. The bootstrap lesson of `exact-event-times` does, at about 7.5 CPU-minutes | several notebooks execute on one machine at once, and deprecated settings add warning noise without limiting work. A fixed count keeps the cost the same on every machine |
| Fit every learner through `cleverly`, and do not call `set_thread_limit`. Wrap any other fit in `with thread_limit(1):` from `cleverly.learners` | `HistGradientBoosting*` has no `n_jobs`, and its OpenMP pool uses every core. The kernel sets `CLEVERLY_THREAD_LIMIT=1`, so `cleverly` fits each learner on one OpenMP and BLAS thread; a fit outside `cleverly` needs the block |
| Keep the cells other than refit cells under 60 seconds with `scripts/execute_notebook.py` | the fast tier runs those cells for every tutorial. The stored cell timestamps of `point-treatment-tmle.ipynb` span about 30 seconds |
| Keep the refit cells of a notebook under 5 minutes in total | the slow tier runs every notebook in one CI job with a 45-minute limit. On 2026-10-23 the longest notebook took 3 minutes, and on 2026-10-25 the test step of the [slow-tests job](https://github.com/esbraun/cleverly-tmle/actions/runs/40228651998) took 17 minutes for all seventeen notebooks |
| Give each code cell a short, stable, kebab-case id. Never rename an id that a callback reads | `stored_output(path, cell_id)` finds a cell by its id |
| Pair every figure with printed values | an image cannot enter the `--check` comparison |
| Use no network, and write files only inside a `TemporaryDirectory` | the offline gate refuses a connection, and the kernel runs from the repository root |
| Write plain Python. Do not use IPython magics or shell escapes. `display(...)` is allowed | the fast tier runs the cells without a kernel |
| Print only the part of a library summary that the reading needs, with plain labels. Show a full `summary()` once on the page, and say which lines matter (rule R12) | 40 lines of output bury the two lines that the reading uses |
| Give every printed library word a plain meaning: relabel the print, or say in the reading what the word means, such as `required nuisances` or a `PASS` line | the reader sees the output before the prose, and an unexplained library word in an output blocks them as much as one in the prose |
| Mark each line that a reader changes for their own data with a comment in the cell, such as `# For your own data, change the outcome and treatment names` | the comment sits where the reader edits, and it costs no prose words |
| Run `ruff format` and `ruff check` on the notebook before you execute it | the formatter rewrites code cells, and a rewritten cell breaks the stamp |

## Rules for markdown cells

The rules of [Writing for readers](writing-for-readers.md) apply to every markdown cell.
`python -m tests.prose --path <notebook>` reports the dash, transition, intensifier, and
paragraph findings. `scripts/render_for_reader_review.py` reports the rest of the mechanical
measures.

After each output, start with the finding. Say what to look at and what it means, in two to four
sentences, and quote a number only when a stored output prints it (rules R5 and R6). These rules
keep each reading accurate.

| rule | reason |
| --- | --- |
| Say once, in the conclusion, that the page shows one simulated draw. Do not write that a seeded draw shows or establishes a property of the method; cite a registered study for the property. Where a sentence states a relation that holds on fewer than 90% of swept draws, qualify it in plain words, such as "in this sample", or quote the printed numbers without a multiplier such as "about three times" | one draw is one sample. The callback pins it as a relation, and a relation certifies no method. A multiplier reads as a property of the method |
| Before you call an interval that misses the true value sampling variation, run a seed sweep of the shown configuration with at least 60 draws. Use that explanation only when the sweep covers near the nominal level. Otherwise name the measured bias or under-coverage and the cause that a probe shows | a 95% interval misses on about one draw in 20 only when the configuration covers at the nominal level. A configuration with a bias can miss on most draws |
| Name the source of each repeated-draw number that a reading quotes: a committed probe script or a registered study. List the number in the callback's `UNPRINTED_DECIMALS` with that source. In `check`, assert the number against the committed file that holds it, such as the probe log or the study summary | no stored output prints a sweep number, so the narration test needs the entry. The narration test checks only that a reason exists. The assertion keeps the number equal to its source |
| An overlap or calibration reading names the fitted model that it comes from. It also says what that model cannot see | an overlap check of a wrong treatment model describes that model, not the population. An in-sample calibration slope near 1 does not show that a model is correct |
| Fit a difference directly when you can, for example with `RegimeContrast` for two plans. Use `result.contrast(...)` for a difference no target reports. Read its own interval and [cautions](../user-guide/reading-output.md#cautions) | The estimates share rows. Both routes account for their correlation. Comparing the difference with the larger standard error misses that dependence. See the event-free differences in [longitudinal survival](../examples/longitudinal-survival.ipynb) |
| Read a sensitivity output as robustness only when the technical reference derives it for the fitted estimator. Run the analysis that [the sensitivity table](#sensitivity-analysis-for-each-kind-of-fit) names for the fit | an underived bound can be too narrow |
| In a plain reading of an omitted-variable bound, name the side each strength measures (the outcome's remaining variation, or the change in the weights), and quote the strength at which the conclusion tips, computed by the cell, rather than "stronger than" a covariate. Read the robustness value as a floor: a confounder weaker than it on both sides cannot erase the effect. Do not read it as the strength a confounder needs, since one strong on a single side can erase the effect with the other side below it | a covariate that is the strongest confounder on one side can be weak on the other, and "stronger than" can understate the margin many times over |
| Say that a quantity does not exist only when a source shows it | "not implemented" and "not defined" are two claims |
| Put a status word, a label, or a column name in backticks only when the reader must find it in a stored output (rule R15). The assessment summary prints `Results`, not `completed` | the reader searches the output for the quoted token |

Define each technical term in plain words where it first appears, and link to the reference page.
The guide's [library words](writing-for-readers.md#library-words-and-their-plain-replacements)
table gives a plain replacement for each `cleverly` term.

Link to a sibling tutorial by its notebook file name, such as `cross-fitting.ipynb`, and name the
section in words (rule R14). Do not link to a heading anchor in another notebook: its headings
change when it is rewritten, and the link test resolves a fragment only against a heading.

### Sensitivity analysis for each kind of fit

Run the sensitivity analysis that the table gives for the fit of the page. Each analysis runs on
that fit and returns numbers. The
[sensitivity section](../technical-reference/validation-methods.md#sensitivity-to-untestable-assumptions)
of the technical reference describes each one and says which of them is a bound.

| kind of fit | the sensitivity analysis to run | how to read it |
| --- | --- | --- |
| point-treatment TMLE or CV-TMLE, on a law whose true propensity stays away from 0 and 1 | `robustness_value()`, `benchmark()`, and `omitted_confounding()`, with the default $\nu^2$ estimator. The point-treatment page adds `evalue()` and `simulated_confounding()`; another page adds them only under [the checks rule](#which-checks-a-page-runs). A page that refits another tutorial's law, estimand and method, as `cross-fitting` does after `point-treatment-tmle`, runs `robustness_value()` and links that page for the benchmarked bound | a bound for the first three. $\nu^2$ is the second moment of the Riesz representer, and it is finite only when $1/g$ and $1/(1 - g)$ both have finite means. `evalue()` reads the risk ratio, or a standardized-difference approximation for a continuous outcome, and `simulated_confounding()` is a stress surface that is not a bound |
| a point-treatment TMLE or CV-TMLE fit that declares clusters (`cluster=`) | `robustness_value()` on the clustered fit, beside the analyses of the row above for the page's own fit | the point value is a bound, as on an unclustered fit. The value at the confidence limit sums the influence curve within clusters, while the theorem behind the limit assumes independent rows and no proof or registered study covers the clustered version ([standard error of the bound](../technical-reference/validation-methods.md#standard-error-of-the-omitted-variable-bound)), so read it as descriptive and say so in the reading |
| a learned-rule value (`LearnedRuleValue`) | `robustness_value()` with `null_hypothesis` set to the value minus the drop that would change the decision, and `omitted_confounding()` with explicit `cf_y` and `cf_d` | a bound on the value of the fold rules held fixed, with one-sided confidence limits that add the sampling uncertainty of the estimate and of the shift to each end, which print as descriptive unless the fit matches one that [the coverage studies](../technical-reference/method-evidence/ovb-limit-default-level.md) measured. `benchmark()` holds the rules fixed and runs only on a covariate the rules do not use: an EP rule (`loss="ep"`) uses its modifiers, and every other rule every covariate. `evalue()` and `marginal_bounds()` refuse. A contrast of the rule with other options (`LearnedRuleContrast`) gets a bound and limits too. State each limit in one sentence. `simulated_confounding()` runs as a replay with the rules held fixed, and a page adds it only under [the checks rule](#which-checks-a-page-runs) |
| C-TMLE | `robustness_value()`, `omitted_confounding()`, and `simulated_confounding()` on the selecting fit. A collaborative fit other than `strategy="derivative"` refuses the bound unless the call declares `assume_consistent_mechanism=True` | a point bound under that declaration, with the declaration stated in the reading. A per-arm outcome-adaptive fit (`oat_design="per_arm"`) needs a declared `mechanism_learner=` with the declaration, because its own treatment learner reads one outcome prediction. State the learner and the assumption that it is consistent. Without the declaration, read the bound of the ordinary TMLE fit of the declared adjustment set. It does not cover the collaborative selection |
| MSM projection | `robustness_value(estimand="ate[medium vs low]")` and its sibling on the multi-arm `ATE(reference="low")` fit, whose contrasts share the influence curves of the saturated MSM coefficients. Add the bound on the slope. `simulated_confounding()` runs on the slope and, with three or more arms, needs `arm_pair=` to name the two arms it swaps; add it only under [the checks rule](#which-checks-a-page-runs) | a bound on each arm contrast. The slope bound runs on an identity-link MSM with a categorical treatment. A continuous-treatment MSM or a non-identity link refuses it, so state that limit in one sentence |
| a fit with missing outcomes | `missingness()` and `tipping_gamma()`, `evalue()` with the missing-at-random plug-in of the outcome SD, and the omitted-variable bound | the tilt of the unobserved outcomes at which the estimate reaches its null. `simulated_confounding()` runs outcome-axis cells on any such fit. A cell that moves the treatment needs `observation_reads=`, the covariates the response mechanism reads, and refuses without it, because a mechanism that reads the arm breaks missing at random under the flip. That declaration cannot be tested, so state it in the reading |
| a point fit with an intermediate (`ControlledDirectEffect`) | the omitted-variable bound and `evalue()`, and `simulated_confounding()` with every treatment strength at zero | the bound's limit is backed by a coverage study only for a binary outcome with a binary intermediate, two arms and at least 250 events in the smaller arm ([`ovb-limit-default-level`](../technical-reference/method-evidence/ovb-limit-default-level.md), cell O2); elsewhere it is descriptive. `evalue()` takes a bounding factor for each arm, and its confidence-limit E-value is descriptive. `simulated_confounding()` flips the intermediate and moves the outcome, and refuses a treatment strength above zero ([F15](../roadmap.md#f15-controlled-direct-effect-simulated-confounding-replay)). `marginal_bounds` is unavailable, because a controlled direct effect also needs a bound on confounding of the intermediate and the outcome ([X87](../roadmap.md#x87-marginal-sensitivity-model-bounds-that-need-a-second-sensitivity-parameter)). State each limit in one sentence |
| longitudinal TMLE, with or without a time-to-event outcome, other than the two below and a modified treatment policy at a node | refit without one recorded covariate at a time, and print each move in standard errors. Run `simulated_confounding()` only on a fit with no time-varying covariate after the first treatment node: an uncensored end-of-study fit, or a survival or competing-risk fit, censored or not, whose treatment is one baseline decision held over every node and whose censoring mechanism is not declared. On a `TimeToEvent` fit, whose one baseline treatment is held over every node, add `evalue(estimand=(numerator, denominator))` on two static regimens' risks at one horizon. Every other longitudinal fit refuses the E-value, including a survival or competing-risk fit with a decision at each node such as `longitudinal-survival`'s ([F16](../roadmap.md#f16-longitudinal-sensitivity-bound-estimation)); [the E-value section](../technical-reference/validation-methods.md#e-value) owns the cases | the refits are a benchmark, not a bound. Each move is signed and specific to the dropped covariate. The E-value of a `TimeToEvent` fit reads the risk ratio of the pair. It assumes censoring at random given the treatment and covariates, with the unmeasured confounder not affecting censoring, and its confidence-limit E-value is descriptive. Where the E-value is refused, state that limit in one sentence |
| longitudinal TMLE that eliminates competing events (`eliminate=`) | refit without one recorded covariate at a time, as for other longitudinal fits | a benchmark, not a bound. `simulated_confounding()` refuses the fit ([F13](../roadmap.md#f13-longitudinal-simulated-confounding-replay)), and `evalue()` refuses it, because its identification also needs no unmeasured common cause of the prevented events and the outcome. State each limit in one sentence |
| separable effects (`Separable`) | refit without one recorded covariate at a time. `evalue()` on two static regimens covers the total effect only | `simulated_confounding()` refuses the fit, because its latent would be a common cause of both events, and `evalue()` refuses a separable regimen. State each limit in one sentence |
| parametric g-formula (`ParametricGFormulaMethod`) | refit without one recorded covariate at a time, and print each move in standard errors. Run `simulated_confounding()` only under the condition of the longitudinal TMLE row: no time-varying covariate after the first treatment node | the refits are a benchmark, not a bound. Every other `cleverly.sensitivity` entry point and the truncation curve read `unavailable` in `result.assess()`; quote that row's reason in one sentence. `model-based-over-time`'s fit records a covariate after the first offer, so its replay is refused ([F13](../roadmap.md#f13-longitudinal-simulated-confounding-replay)) |
| structural nested mean model (`snmm()`, the blip model) | refit without one recorded covariate at a time, as for the parametric g-formula | a benchmark, not a bound. Every `cleverly.sensitivity` entry point reads `unavailable`: the omitted-variable bound needs a representer that no source derives for a blip fit, and the E-value needs a risk-ratio scale that a blip coefficient does not have. State each reason in one sentence |
| a regime, or a shift whose observed and shifted doses are all declared `dose_atom` values | `omitted_confounding()` on the contrast ([X82](../roadmap.md#x82-refutation-and-sensitivity-checks-for-every-estimator) part G2c) and `simulated_confounding()` where the intervention has a known density. On a Gaussian fit that declares `q_bounds`, outcome-axis cells move the outcome on the logit scale of the bounds by default (`bounded_outcome_law=`), so read the outcome strength through `induced_outcome_association` rather than in outcome SDs | the bound reads the contrast. The surface is not a bound. A treatment-only cell, such as `ConfounderStrengthGrid(treatment=(0.0, 0.1), outcome=(0.0,))`, moves the estimate by misclassification of the treatment, not by confounding. Say so in the reading |
| a continuous-dose shift | `simulated_confounding()` only | the bound refuses a continuous-dose shift. State that limit in one sentence |
| kernel-smoothed dose-response curve (`DoseResponseCurve`) | none runs: `refute()` and every `cleverly.sensitivity` entry point refuse. Run `result.validate()` and read its overlap and outcome-model lines | the refutation and the bounds name [X82](../roadmap.md#x82-refutation-and-sensitivity-checks-for-every-estimator) part K, the simulated confounder [X66](../roadmap.md#x66-simulated-confounding-beyond-x82-part-f) part (l), and the E-value does not apply to a mean at one dose. State the limit in one sentence in the conclusion |
| longitudinal TMLE with a modified treatment policy at a node (`sequential-pricing`) | refit without one recorded covariate at a time where the fit allows it. The fit refuses an empty baseline ([X63](../roadmap.md#x63-missing-data-intermediates-and-designs) part (c)), and a covariate that a declared band reads cannot be dropped | no `cleverly.sensitivity` bound runs on the fit ([F16](../roadmap.md#f16-longitudinal-sensitivity-bound-estimation)), and `simulated_confounding()` refuses a covariate recorded after the first node ([F13](../roadmap.md#f13-longitudinal-simulated-confounding-replay)). When no refit is possible either, state each limit in one sentence in the reading that needs it |
| a conditional effect: the EP curve, a log-ratio projection, or a difference-scale projection coefficient | on the EP curve, none: every sensitivity entry and `refute` refuse. On a log-CRR projection coefficient, every sensitivity entry refuses and `refute()` runs. On a difference-scale `cate_projection` coefficient, `robustness_value(estimand=...)` and `omitted_confounding(estimand=...)`; `contour` and `refute()` also run, and `evalue()` and `simulated_confounding()` refuse. For a decision taken from the curve, run the regime row on that decision's contrast, as `conditional-effects` does | the projection bound reads one coefficient of the projection, not the curve. State in one sentence that the EP curve has no bound |
| an incremental intervention | `simulated_confounding()` only, on a point-treatment fit | the bound refuses the `ipsi` axis, because the tilt reads the treatment mechanism. On a longitudinal `IPSI` fit the surface refuses too ([F13](../roadmap.md#f13-longitudinal-simulated-confounding-replay)). State each limit in one sentence |
| adaptive TMLE (`TrialWithExternalData`, `AdaptiveTMLEMethod`) | no sensitivity or `refute()` call. Every `cleverly.sensitivity` entry point and the refutation and truncation curve of `cleverly.validation` refuse. Run `result.diagnostics.support()`, `score_equations()`, `nuisance_models()`, and `corrections()` | no bound is derived for an adaptive working-model fit, and a refit selects its own working model, so the refits do not estimate the same thing. State that limit in one sentence and read the diagnostics that run |
| a learned two-node regimen (`LTMLE(regimens=LearnedRegimen())`) | none runs: every `cleverly.sensitivity` entry point, `refute()` and the truncation curve refuse ([F16](../roadmap.md#f16-longitudinal-sensitivity-bound-estimation), [F13](../roadmap.md#f13-longitudinal-simulated-confounding-replay), [F27](../roadmap.md#f27-learned-policy-value-outside-the-published-conditions)), and a refit without a covariate relearns the rules, so its move is not a benchmark of confounding. Run `result.assess()` and read the score, overlap and model rows, and the rule record `result.learned_regimen` | state the limit in one sentence in the conclusion. The weights-and-balance lesson runs without its truncation-curve half |
| continuous-time survival (`grid="continuous"`, `ContinuousSurvivalTMLE`) | `evalue((numerator, denominator))` on the risk ratio of the two arms' risks of one event at one target time | the E-value of that risk ratio; its confidence-limit value is descriptive, and it assumes the missing confounder does not change leaving follow-up. `simulated_confounding()` runs on this fit and is descriptive; add it only under [the checks rule](#which-checks-a-page-runs), which excludes it where the E-value reads the page's fit. The omitted-variable bound, the marginal bounds and the missingness tilt refuse, because none is derived for a continuous-time risk. State that limit in one sentence |

Run the checks below on the fit of the page as well, under the rule that follows the table.

| check | what to run | how to read it |
| --- | --- | --- |
| refutation | `refute()`: `placebo`, `subset`, and `random_common_cause` at the default `R`. Add `negative_control_outcome` where the data hold a pre-treatment measure | a verdict prints only where a `VERDICT_EVIDENCE` row covers the fit. Otherwise the numbers print with `passed=None`. Say in plain words whether a simulation study backs a pass or fail for this fit |
| generated outcomes | `dummy_outcome`, `simulated_outcome`, and `plasmode` at a small `R` | a level-1 reading. The level-2 bands need `R` = 400, so run that version once as a review probe outside the notebook |
| tilt | `missingness()` and `tipping_gamma()` | the tilt at which the estimate reaches its null |
| weights and balance over time (longitudinal fits) | under "Go deeper", a lesson of two cells. The first prints `sensitivity.covariate_balance(result).average(over="history")`, before and after weighting, and draws `plotting.weights(result, regimens=...)` for at most three regimens, with the plotted weights printed in the same cell. The second prints `result.diagnostics.truncation_curve(bounds=...)` with each move divided by the fit's standard error, and the `kish` column of `result.diagnostics.influence()` for the final estimates | read the averaged balance, not the largest stratum, which can grow while the average falls. The feedback rows (an earlier treatment against a later covariate) need not shrink: after weighting they show the treatment's own effect on later covariates, which weighting is not meant to remove. Balance covers only the recorded covariates, so it is no evidence against a missing confounder. The cap curve shows how much an estimate leans on its largest weights, and is not a validity check. `kish` counts the equally weighted rows that an estimate's standard error rests on (`n` over the kurtosis of the influence curve), which differs from the overlap check's effective sample size. A continuous treatment has no balance groups, so `covariate_balance` refuses it |

### Which checks a page runs

`point-treatment-tmle` runs the full set for a point-treatment fit: refutation, `simulated_outcome`
and `plasmode`, the omitted-variable bound with benchmarks, `evalue()`, `marginal_bounds()`,
`simulated_confounding()`, and the truncation curve. `plots` draws the bound's contour and prints
its benchmarks, and draws `evalue()`, `marginal_bounds()`, `simulated_confounding()` and the truncation curve; refutation,
`simulated_outcome` and `plasmode` have no figure. `twins-causal-inference`, the real-data
capstone, runs the same set on an effect among the treated and adds the combined assessment
report, covariate balance, the calibration and learner figures, and `dummy_outcome`. Every other
tutorial runs
the refutation checks and the sensitivity analysis listed for that fit above,
each with a short reading, because its conclusion needs them.

A page adds a further check only when the check's reading changes or adds to the page's conclusion
for its target or its data, for example a test on outcomes with a known effect when outcomes are
missing, on a clustered fit, or on events over time. As a further check, a simulated-confounder
surface whose induced treatment association stays near zero measures mislabeled treatments rather
than confounding, so it qualifies only when it is the only sensitivity output that reads the page's
own fit. Otherwise name the check in one sentence and link `point-treatment-tmle.ipynb`. State each
refused check once, in one sentence inside the reading that needs it, and not in a section of its
own.

A tutorial cell runs offline at its documented size, in the fast tier or in the slow tier, and
no tier shrinks a refit cell. Keep `R` at its default or at a small count in every executed cell.

### How we know the method works

The `method-evidence` cell sits under the landmark "How we know the method works". It links the
simulation study that checks each method on the page, in a short paragraph or a table. Do not copy study
results, cell names, or citations into the notebook. The study page holds them, and a copy goes
stale when the study is regenerated.

| part of the cell | what to write |
| --- | --- |
| the table | one row for each fit: the section, a link to the registered study page in `docs/technical-reference/method-evidence/`, and whether the study uses the law of the page or another law |
| the gap | one sentence for each part of the page that no registered study covers, such as a learner, a fold count, or a fitted mechanism |
| the page's own simulations | one sentence that says a simulation run for this page (a script under `reviews/notebook-review/probes/`) checks a reading of the page, and is not a simulation study that validates the method. Quote its result in the reading that uses it |
| the technical entry | a link to the "Validation issues special to this method" section of the method's technical entry |

## Worked examples by method family

Each row but the last is one family of the
[implementation matrix](../technical-reference/index.md#implementation-matrix); the last is a
feature the roadmap names that the matrix has no row for. A family counts as
shown when a code cell of the tutorial fits it and the page reads the output; a mention in prose
does not count. When a change adds a family or retires a tutorial, update this table in the same
change.

| family | tutorials that show it |
| --- | --- |
| Counterfactual means; ATE; risk and odds ratios; multi-arm contrasts | point-treatment-tmle (ATE and both counterfactual means), cross-fitting, collaborative-tmle, survey-nonresponse (ATE); sampling-weights (ATE with sampling weights, and strata); msm-projections (arm means and contrasts); population-impact (`RiskRatio`, `OddsRatio`); randomized-pilot (`RiskRatio`) |
| ATT and ATC | point-treatment-tmle (ATT, ATC), twins-causal-inference (ATT); randomized-pilot (`ATT`, `ATC`); population-impact (`ATT` and `ATC`, both with missing outcomes) |
| Known treatment mechanism | randomized-pilot (point treatment); sequential-offers (logged node probabilities) |
| Natural-course mean, PAR, and PAF | population-impact, which also runs the refutation, generated-outcome and missing-outcome tilt checks on the PAR |
| Missing outcomes and controlled direct effects | survey-nonresponse; population-impact (`ControlledDirectEffect`); sampling-weights (a missing treatment, `treatment_missingness=`); subgroup-effects (a `ControlledDirectEffect` projection on group indicators, under Go deeper) |
| Deterministic and dynamic regimes | interventions |
| Known stochastic regimes | treatment-rules |
| Value of a learned treatment rule | treatment-rules (the value of the rules learned in folds, with the rule from the outcome model, an EP curve of need, a blip model, a classifier, three splits and strata; the best possible rule, `OptimalRuleValue`; the rule against current practice, a random offer and no offers, `LearnedRuleContrast`); conditional-effects (`LearnedRuleContrast` with an EP rule learner on a net outcome); two-decision-rules (a rule learned over two decisions, `LTMLE(regimens=LearnedRegimen())`, with its rule record) |
| Continuous modified treatment policies | interventions |
| Modified treatment policies on a vector treatment | schedules-and-intensity |
| Continuous policies at declared boundaries, with a classifier-learned density ratio | sequential-pricing |
| Incremental propensity-score interventions | interventions |
| Incremental interventions over time | weekly-outcomes |
| Categorical incremental interventions | schedules-and-intensity |
| Smoothed dose-response curve | dose-response |
| Point and longitudinal MSM projections | msm-projections (point, with an effect modifier and a logit link in Go deeper, and a longitudinal projection on `make_longitudinal`, the two-decision binary law with dropout) |
| Longitudinal end-of-study TMLE | sequential-offers, sequential-pricing, discharge-to-readmission, two-decision-rules |
| Sequentially doubly robust longitudinal estimation | weekly-outcomes (on a repeated outcome; no tutorial fits end-of-study SDR) |
| Sequential g-computation and IPW over time | sequential-offers (g-computation, and `IPWMethod` with a `GLM` censoring model) |
| Structural nested mean model | model-based-over-time |
| Parametric g-formula over time | model-based-over-time |
| Longitudinal survival and competing risks | longitudinal-survival; separable-effects (separable effects of a treatment's two parts, `Separable`) |
| Longitudinal repeated outcomes, `IPSI` | weekly-outcomes |
| Longitudinal repeated outcomes, `SDR` | weekly-outcomes |
| Longitudinal evidence at three to five decisions | sequential-offers, weekly-outcomes |
| Longitudinal repeated outcomes | weekly-outcomes |
| Point-treatment survival | discharge-to-readmission |
| Collaborative TMLE | collaborative-tmle |
| DR-TMLE | randomized-pilot |
| Adaptive-propensity IPTW | randomized-pilot |
| Adaptive TMLE for a trial with external data | trial-with-external-data |
| Cross-fitting and CV-TMLE | cross-fitting, and every cross-fitted tutorial |
| Nuisance learners | learner-choice (two declared `SuperLearner` libraries, their weights and cross-validated risks, the default library, the discrete selector, and `screen_treatment`); twins-causal-inference (two declared `SuperLearner` libraries) |
| Conditional effects on a declared basis | conditional-effects (the EP learner of the curve with no basis; under Go deeper, a CATE projection on `Cosine` and `Additive` bases with its band, and a log-CRR projection on `Linear`); subgroup-effects (a CATE projection on `Indicators` and on `Additive(Indicators, Linear)` with its band and test; under Go deeper, `strata=` and a log-CRR projection on `Indicators`) |
| Targeting curves of a priority score | conditional-effects (`targeting_curve`) |
| External scores | conditional-effects (`assess_score` and a paired `compare=` targeting curve on held-out rows) |
| Hazard targeting beyond a held baseline treatment | No tutorial fits it |
| Collaborative TMLE of a risk curve | No tutorial fits it: collaborative-tmle fits a point treatment |
| Drift-corrected survival TMLE | No tutorial fits it |
| Continuous-time survival and competing risks | exact-event-times (risks of two competing events, their differences and ratio, the restricted mean time free of both events, the band, refutation, the E-value, the in-sample bootstrap interval, and a one-event fit that counts deaths as dropouts); plots (risks, their difference, and the restricted mean time lost, with the overlap, weights and model figures) |
| Targeting and fitting options | randomized-pilot (`Targeting(step_bound=..., iterate="best")`). The reference sections cover `stopping=`, `outcome_by_arm=`, `treatment_adjustment=` and `patience=`. The option studies checked the first three and greedy `patience=`. A pre-ordered path differs from that study |
| Inference, diagnostics, and sensitivity | every tutorial |
| Cluster-robust longitudinal variance (`cluster=` on `LongitudinalTreatment`) | discharge-to-readmission |

## How to show a caution

Use the fit's summary when readers need the cautions. A dagger beside an interval directs them
to the sentence below the table. Name the estimate, then put a colon before the finding. Keep
all the places affected by one caution on the same line for that estimate.

Give each number a subject and a unit. Round counts to whole numbers in the sentence. Say how the interval could
miss and what to check. Keep codes out of the reading. Point readers to the
[cautions guide](../user-guide/reading-output.md#cautions).

When the lesson needs a filter, use the exported fields. On the estimate itself, `cautions`
holds records. In the export, `cautions` holds codes and `caution_counts` holds the records.

| Field | `to_dict()` | `to_frame()` |
| --- | --- | --- |
| `cautions` | List of codes | One string in a fixed order, separated by a comma and a space. An empty string means no caution |
| `caution_counts` | List of records with `code`, `count`, `line`, `where`, `share`, `non_events` and `level_outcome` | JSON string containing the records with exact counts, `[]` for none |
| `assumptions` | List of sentences | JSON string containing the sentences |

Keep each finding with its own column. For example, read `bootstrap_cautions` for the
bootstrap interval. The same three fields take the prefix `bootstrap_`, `band_`,
`simultaneous_`, `adjusted_`, `fold_evaluated_` or `pooled_` where applicable. A band
exported on its own uses the plain field names. A row outside a band has null band fields.

## Write the callback

Start from the tutorial's existing module in `tests/unit/tutorial_semantics/`. Keep each assertion
that still describes the page. Rename a namespace key only when the notebook renames the variable. Keep the markdown cell ids and
the `text` graph fence that the callback reads.

Add an assertion for each seeded relation the new readings narrate. An example is "the interval
contains the true value". A relation is a claim about this draw, so it certifies no method. Use
`stored_output(NOTEBOOK, "<cell id>")` to check a stored output that must stay present.

Use the shared helpers in `tests/unit/tutorial_semantics/__init__.py`. Do not define a local copy.

| helper | what it checks |
| --- | --- |
| `covers(estimate, value)` | the estimate's interval, or a `(low, high)` pair, contains the value |
| `assert_protocol_recorded(NOTEBOOK, "<cell id>", protocol, *results)` | the cell prints the protocol's fingerprint or every one of its fields, and each result carries the fingerprint |
| `changed_fields(protocol, base)` | the set of fields in which `protocol` differs from the protocol it was derived from. Assert the exact set the reading names |

Do not loosen a tolerance to make a relation pass. A relation that moves under a change of platform is
a sampling claim, and it belongs in a registered study.

## Convert a tutorial

Do these steps in order. Run each command from the repository root.

1. Read the Markdown tutorial, its callback module, and a merged notebook for code-cell practice.
2. Write `docs/examples/<stem>.ipynb` with the page outline above. Leave the readings short for now.
3. Format and lint the code cells.

   ```bash
   ruff format docs/examples/<stem>.ipynb
   ruff check docs/examples/<stem>.ipynb
   ```

4. Execute the notebook and write its stamp. Send the log to a file, and check the exit status.
   Do not pipe the run into `tail` or `head`, because the pipe hides the exit status.

   ```bash
   python scripts/execute_notebook.py docs/examples/<stem>.ipynb > execute.log 2>&1
   echo "exit status $?"
   ```

   The kernel caps the native thread pools (OpenMP and BLAS) at one thread and runs on
   matplotlib's bundled defaults, so a machine's own matplotlibrc (a different `figure.dpi` or
   font) cannot change the published figures. Commit your edits first and execute from the clean
   checkout: the stamp records whether the worktree was clean.

5. Read every stored output. Write each reading from those outputs.
6. Delete the Markdown source with `git rm docs/examples/<stem>.md`.
7. Update the callback module, as the previous section describes.
8. Confirm that a fresh run reproduces the stored outputs. The command writes nothing.

   ```bash
   python scripts/execute_notebook.py docs/examples/<stem>.ipynb --check > check.log 2>&1
   echo "exit status $?"
   ```

   Unlike the fast tier, `--check` compares `stderr`, including warnings. For each cell it
   collects that stream at the end before merging adjacent chunks of printed text. A warning
   can arrive between different rows of the same table on two runs without changing the
   comparison. The order of the warnings and the order of the printed rows still matter.
   A display between two prints still separates them.

9. Confirm that the notebook has line-feed endings. The command prints `False`.

   ```bash
   python -c "import sys; print(bytes([13, 10]) in open(sys.argv[1], 'rb').read())" docs/examples/<stem>.ipynb
   ```

10. Run the targeted checks, and read every finding.

    ```bash
    ruff format --check docs/examples/<stem>.ipynb
    python -m tests.prose --path docs/examples/<stem>.ipynb
    pytest -q -p no:cacheprovider tests/unit/test_documentation_runtime.py -k <stem>
    pytest -q -p no:cacheprovider tests/unit/test_documentation_runtime.py -k <stem> -m slow
    pytest -q -p no:cacheprovider tests/unit/test_documentation_links.py -k <stem>
    ```

Use the notebook stem for ``<stem>``, such as `point-treatment-tmle`. Each test id holds the
notebook path, so the stem selects the tests of that notebook.

11. For a new page or a whole-page rewrite, run the
    [reader review](writing-for-readers.md#the-reader-review) to its pass. For a rewrite, also
    compare the stored outputs with the notebook before the rewrite: only the prints you meant to
    change may differ, and no estimate may move.
12. Report to the orchestrator. The report is in the last section.

A markdown edit does not change the stamp, so it needs no new execution. A code edit does. After a
code edit, go back to step 3. A new execution can move a number, and the narration test then names
each reading to correct.

Remove `execute.log` and `check.log` before you hand off.

## Share one machine

On a local machine, several authors can execute notebooks at the same time. Follow these limits.

| limit | reason |
| --- | --- |
| Run `pytest` without `-n`, and never with `-n auto` | a worker pool per author makes the authors contend for the same cores |
| Run only the targeted checks above. Do not run the full suite or `nox -s docs` | the orchestrator runs both once, after the conversions |
| Execute one notebook at a time | each execution starts its own kernel |
| Set `n_jobs=1` everywhere | a parallel learner competes with the other authors |

In a cloud session, each author has a machine of its own. Run `nox -s docs` once before you open
the pull request.

## Own one notebook

Each notebook has exactly one owner at a time: the thread or author whose branch edits it. Edit
only your notebook, its callback module, and the files your change needs. One rule applies to other
files.

When you rename headings, you may retarget the links to them in other notebooks' markdown cells,
so that they become file links. A markdown edit does not change the execution stamp. Bring in
`main` first, and change nothing else in those notebooks.

Report a change that shared infrastructure needs, and do not make it yourself. The shared files are
`tests/unit/test_documentation_runtime.py`, `tests/unit/tutorial_semantics/__init__.py`,
`tests/documents.py`, `tests/notebooks.py`, `tests/conftest.py`, `scripts/execute_notebook.py`,
`docs/conf.py`, `pyproject.toml`, and `uv.lock`. Send the change and the failure it repairs to
the orchestrator.

The report also gives the notebook's execution time, the exit status of each targeted check, and
every claim of the page that the change moved or removed.
