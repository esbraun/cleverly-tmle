# Fast tests and validation studies

This page separates the checks that run before every pull request from statistical studies that
run only when a relevant implementation changes. `README.md` gives the fast command.
[Method benchmarking](method-benchmarking.md) gives the study design and registration rules.

## The two checks

| check | command | what it establishes |
| --- | --- | --- |
| fast tests | `pytest -q -n auto --dist loadgroup` | unit, integration, end-to-end, documentation, provenance, artifact, and published-verdict behavior |
| slow tests | `pytest -q -n auto --dist loadgroup -m slow` | each tutorial notebook runs with its refit cells, and its callbacks hold |
| registered validation study | the affected study directory's documented regeneration command | repeated-sampling, large-sample, flexible-learner, and reference-implementation claims |

Run the fast tests before every pull request. They need a full checkout, because they recompute
every published verdict and negative control from committed study artifacts. In a
[lean checkout](contributing.md#keep-checkouts-small), run the tests your change needs and let CI
run the suite. The fast tests do not refit committed study replications. The CI job
`slow-tests` runs the slow tests on every pull request.

The once tier exercises one property worker per registration on smoke seeds. Where the grid
varies the fold or cluster count, it checks the minimum of each. A later cell can still refuse
every draw. The deep stack runs separately in the torch job.

Before every push, run the `static` tier. It takes about two minutes, and it works in a lean
checkout except for two tests of the red-cell ledger that read one study's rows:

```bash
CLEVERLY_TEST_TIER=static pytest -q -n auto --dist loadgroup tests/unit
```

It checks links, lists and ledgers, and scans the source for rules that every call site must
follow. One such rule is that every beta quantile, in study and test code too, comes from
`cleverly.utils.quantiles.beta_quantile`. CI runs this tier first, in the job `preflight`, and
starts no long test job when it fails.

For a new or changed study, bring its committed rows into the lean checkout, then run its
property differential. For example, for the study with slug `canonical-tmle`:

```bash
# The shared mutation control also reads mtp_density_tails.
git sparse-checkout add 'tests/canonical/tmle3/**' 'tests/canonical/mtp_density_tails/**'
PROPERTY_DIFFERENTIAL_SUBJECTS=canonical-tmle pytest -q tests/canonical/property_differential.py
```

This checks that each clause has a witness and each witness decides its clause. A comma-separated
list selects several studies. Without a selection the job needs every study's rows.

For a new method or combination, decide [which evidence it needs](method-benchmarking.md#when-a-change-needs-a-study)
before choosing tests. An exact-law check can miss small-sample bias. A change to the
wording of a [caution](../user-guide/reading-output.md#cautions) alone needs no study.

Run a registered study only when a change gives a reason to rerun it: the change is meant to fix
the study, or there is strong reason to believe its passing result is false.
[When a study reruns](method-benchmarking.md#when-a-study-reruns) gives the rule. A change that can
only move a study's numbers leaves its result standing. Choose a complete rerun or an audited
targeted rerun under the conditions below.
Both routes retain every declared replication and recompute each affected summary and verdict.

Registered studies replace the deprecated repeated-sampling tests.
An unrecorded partial probe cannot replace published study evidence.

## The slow tier

The `slow` marker has one use: the tutorial notebooks' refit cells. A refit cell calls `refute`,
`simulated_confounding`, `benchmark`, or a curve's `stability`, passes `n_bootstrap=` to any call,
or reads a name that a refit cell binds. These cells
took about 90% of the notebook gate's time, so they moved out of the fast tier (Eric, 2026-10-23).
[Example notebooks](example-notebooks.md#refit-cells-and-the-slow-tier) states the rule for authors.

| item | fact |
| --- | --- |
| default run | `pyproject.toml` adds `-m "not slow"`, so the fast command deselects the tier |
| slow run | a later `-m slow` replaces that option |
| other `-m` expressions | any other `-m` also replaces it, so add `and not slow` to keep the tier out |
| a node id | a slow test named by its node id still needs `-m slow`. Without it, pytest deselects the test and exits with status 5 |
| interpreter | the `slow-tests` job runs on 3.13 only. The refit cells ran on 3.11, 3.12, and 3.13 before |
| what the fast tier keeps | every other notebook cell, the execution stamp, the stored outputs, and the narration check |

A pull request can pass the fast tests while an API change breaks a refit cell. The `slow-tests`
job runs on every pull request without a path filter, so CI still sees that break.

## The torch tier

The `torch` marker holds the tests of the optional `cleverly[torch]` training core. The fast suite
runs without PyTorch, so those tests skip there (`tests/unit/_torch_support.py`). The
`torch-tests` CI job installs the CPU wheel and runs `pytest -m torch` with
`CLEVERLY_REQUIRE_TORCH=1`, under which a missing torch fails rather than skips. Run the tier
locally after installing the CPU wheel:
`CLEVERLY_REQUIRE_TORCH=1 pytest -q -n auto --dist loadgroup -m torch`.

The `study` marker works the same way for study-only tooling: the CatBoost member of study
blip-projection's Super Learner, from the `study` extra, which is not in `dev`. Those tests skip
without it (`tests/unit/_study_support.py`), and the `study-tests` CI job installs the extra and
runs `pytest -m study` with `CLEVERLY_REQUIRE_STUDY=1`. Run the tier locally after
`uv sync --extra dev --extra study`:
`CLEVERLY_REQUIRE_STUDY=1 pytest -q -n auto --dist loadgroup -m study`.

## Studies verified on a subset

Some studies' property checks are too large for the fast tier to run on every cell. The declared
run of `few-cluster-arm-means` holds about 29 million rows, and one summary of them takes about
9 GB and 50 minutes on one thread. The failure accounting of `omitted-variable-bound-plugin-se` took eight
minutes of a CI shard. `VERIFICATION_BUDGETS` in `tests/studies/evidence/verification.py` lists
such studies. For each one, the fast tier reads and recomputes a fixed set of whole cell groups,
chosen from the committed `properties.csv`:

| part | reason |
| --- | --- |
| every gated cell at its family's floor and one ladder count under it | these cells decide the published floor |
| every red cell at or above its family's floor | a red cell there is owned, accounted and reported, so a wrong one changes a claim; a red cell further under the floor is sampled by the stride |
| one remaining group in every few, in the grid's order: one in seven for `few-cluster-arm-means` | a defect in shared code also reaches cells far from the floor; `VERIFICATION_BUDGETS` gives each study's stride and the reason for it |

A study without a published floor, such as `omitted-variable-bound-plugin-se`, has no window. Its
subset is every red cell and the stride.

The tests that recompute the property summary read only those cells. These are the verdict
recomputation, the mutation controls, the failure accounting, the SE-ratio and S7 pair checks, the
shared-rule differential and the interval screen. Each part is a whole group, because a cell's
verdict reads its own group and no other cell. A group's summary rows are therefore the same in
the subset as in the whole. The fast tier still checks every part's hash, and that the committed
summary publishes every declared cell.

These tests carry the `verification` marker. The `verification` workflow
(`.github/workflows/verification.yml`) runs them on every cell of each budgeted study, with
`CLEVERLY_VERIFY_ALL_CELLS=1`. It runs at these times:

- on a pull request that changes a budgeted study's artifacts or modules;
- weekly on `main`, when the library, the shared evidence code or a dependency changed since the
  last green run;
- by hand, with `gh workflow run verification.yml --ref main`.

A release needs a green run on the commit it tags. To run it locally, use this command:

```bash
CLEVERLY_VERIFY_ALL_CELLS=1 CLEVERLY_VERDICT_THREADS=4 pytest -q -n 0 -m verification \
  tests/unit/test_method_evidence.py tests/unit/test_interval_audit.py
```

`CLEVERLY_VERDICT_THREADS` sets how many threads draw the bootstrap intervals, and how many
processes compute the failure accounting. Each cell has its own seed, so the result does not
depend on it.

In that mode `tests/conftest.py` deselects the marked tests of every other study. To budget a
new study, add a `VerificationBudget` to `VERIFICATION_BUDGETS` rather than to the property
module, whose bytes the study's manifest records.

## What belongs in the fast suite

Use a fast test when one compact sample, an exact law, or a deliberate mutation can observe the
behavior. This includes these checks:

- public behavior, validation, serialization, and presentation;
- exact-law, Gateaux, remainder, identity, and mutation instruments;
- targeting, cross-fitting, nuisance routing, and inference formulas on compact data;
- artifact hashes, schemas, provenance, generated claims, and verdict recomputation;
- documentation parsing, links, and executable examples;
- coverage of every estimator by the capability sweep (`tests/unit/test_sweep_coverage.py`)
  and by the plot result matrix (`tests/unit/test_plotting_result_matrix.py`);
- invariance of every estimator (`tests/unit/test_estimator_invariances.py`): the same data in
  other units, another row order, other arm names, or with added rows of weight 0 must give the
  same result. A known exception is a strict expected failure that names the row that owns it, so
  the repair of that row also deletes the exception.

Use `tests.conftest.FAST_KWARGS` and explicit parametric learners for estimator tests. Use a
flexible learner only when flexible learning is the subject.

`TMLE`, `LTMLE`, `SDR` and `IPSI` refuse one split of two to four folds. A module whose subject is
fold mechanics can keep a small split: list it in `tests/few-fold-modules.txt`, and `tests/conftest.py`
lowers the limit for it. `tests/unit/test_few_folds.py` runs at the shipped limit.

### Tests that do not belong

A test earns its place when it fails because a user would get a wrong or missing result, or
because an algorithm no longer does what its theory says. Test through a seam that a user meets:
a public call, the estimate, interval or refusal it returns, a rendered summary, or a saved
artifact. Do not add these:

- a test that a removed name, parameter, comment or phrase stays removed. Git keeps the history,
  and nothing fails for a user when such a test does;
- a test of wording: a docstring's sentences, a paragraph's length, or the order of rows. The
  reviewer reads those. A test may check a stated number or status against its source;
- a number counted by hand in prose and a test that counts again. Generate the number, or leave it
  out;
- a second list of the same call sites. One scan owns a rule, and its message says what to do;
- a check that a function is exported or that a constant equals itself. A test that uses the
  function shows both;
- a bound on wall time or process memory that a slower or busier runner can break. Measure CPU
  time or count the calls.

A scan of the source is justified only for a rule whose breach no fitted result shows, such as a
seed drawn outside a named stream or a cache that would be saved in an artifact. Put it in a module
whose name ends in `_sites`, so it runs in the `static` tier, and not among tests that fit models.

Do not add another expensive pytest marker. The `verification` marker selects fast-tier tests
for the every-cell run, and it is not a tier of its own. A claim that needs repeated sampling, large samples,
many flexible fits, or an external implementation belongs in a registered validation study.

## CI tiers and the time budget

CI runs the fast tests in three tiers. Each test module belongs to one, and `tests/tiers.py` lists
the modules of the `static` and `once` tiers.

| tier | what it checks | where it runs |
| --- | --- | --- |
| `static` | links, lists, ledgers and scans of the source: tests that read files and fit nothing | 3.13, in the job `preflight`, before every other test job |
| `every` | the library's behavior, which can differ between Python versions | 3.11 in every profile; the `full` profile adds 3.12, and 3.13 with the newest releases |
| `once` | committed study artifacts and their recomputed verdicts, study declarations, notebooks | 3.13, the default interpreter, with the locked versions |

A new module that imports study code (`tests.studies` or `tests.canonical`) must join a list in
`tests/tiers.py`: `ONCE` when its subject is a committed artifact, a declaration, or a document,
`STATIC` when it also fits nothing and takes seconds, and `EVERY_WITH_STUDY_IMPORTS` when it checks
the library and borrows a study's law or helpers. `tests/unit/test_test_tiers.py` fails until it
does. A module whose name ends in `_sites` is `static`. Any other module runs on every interpreter.
Keep a source scan out of a module that fits models, so that a missed list fails in the first
minutes. A shard does not import the other tiers' modules, so a test's cases must not depend on which other
test modules are loaded.

The time cap below and the [memory limit](#memory-in-the-fast-suite) cover the `every` and `once`
tiers. The `preflight` job's timeout bounds the `static` tier.

A shard keeps each `xdist_group` whole, so the slowest group sets the floor of its shard's time.
`tests/ci-budget.json` caps the seconds one group or ungrouped test may take on CI, and the `tests`
check fails when a unit passes the cap. Make the unit faster or split its group. Most of a slow
group's time is bootstrap intervals. Draw them in the blocks of `bootstrap_draw_blocks`, reduce
each block along its rows (`axis=1`), and pass an interval that several checks recompute through
`once_per_input` (`tests/studies/evidence/inference.py`), with every input in its key. The budget
lists a unit allowed past the cap only with an owner, and that unit fails when it passes 1.5 times
its recorded seconds. Remove the entry once the unit is under the cap.

Each shard uploads the seconds of its units as a `timings-*` artifact. To rebalance the shards,
download the artifacts of a `full` run on `main` and merge them into the committed table:

```text
python -m tests.ci_timings merge <artifact directories> --python 3.13
```

A stale table only unbalances the shards. The assignment depends on the tests each shard
collects, and the `tests` check fails when two shards of one row collected different tests, so no
test is dropped or run twice.

## CI profiles and the runner budget

Every repository of the account shares one pool of about 20 hosted runners, and a run of every CI
job takes about 1,000 runner-minutes. On 2026-12-15, eleven open pull requests queued about 300
jobs, and the run on `main` waited hours for a runner. So `.github/workflows/ci.yml` picks one of
three profiles, and a pull request no longer runs every interpreter.

| profile | when it runs | what it adds or leaves out | runner-minutes |
| --- | --- | --- | --- |
| `pr` | each push to a pull request that is not a draft | the `every` tier on 3.11 only; the property differential of the studies the change edits | about 500, more when the change edits a study |
| `push` | each push to `main` | the `pr` jobs on the merged commit, without the property differential | about 500 |
| `full` | daily on `main`, by hand, or on a pull request labelled `full-ci` | the `every` tier on 3.11, 3.12, and 3.13 with the newest releases, and the whole property differential | about 1,300 |

A pull request verifies the library and the studies it changes. A study is changed when the
pull request edits its artifacts, a module under `tests/` that its manifest records or that its
runner or property module imports, or its clause bindings (`tests/studies/evidence/ci_scope.py`). These are not a
change to a study: `src/cleverly`, `tests/studies/evidence/`, `tests/conftest.py`, and data that a
study reads from outside its own artifact directory, such as a pilot's table. The fast
tests still recompute every study's published verdicts on every pull request, so a library change
that moves one fails there. The whole property differential and the every-cell recomputation of the
[budgeted studies](#studies-verified-on-a-subset) run on `main`.

| run on `main` | when | why that often |
| --- | --- | --- |
| `push` | each merge | it catches two merges that each passed alone and fail together |
| `full` | daily, skipped when the commit already had one | from 15 to 21 December 2026 it found a failure that only the newest releases showed; a day holds about ten merges to trace a failure through, and a week about 65 |
| `verification` | weekly, skipped when nothing it reads changed | from July to December 2026 it failed twice, and the fast tests failed on both faults too |

GitHub may drop a scheduled run when its runners are busy. A push to `main` therefore starts a
`full` run when none has started there in 26 hours, and that run replaces the push's own.

When a run on `main` fails or times out, it opens an issue titled `Red main: ci push run`, `Red
main: ci full run` or `Red main: verification run`, or comments on the open one. A `ci` run on
`main` also opens the third when no `verification` run has passed in 8 days. The next green run of
that kind closes the issue, and a green `full` run of the newest commit closes the `push` issue
too. Red `main` is a bug: fix it before feature or study work.

Some failures now show only after a merge: a difference between interpreters, a new release of a
dependency, and a change to shared code that moves the property differential of a study the pull
request did not edit. Run the `full` profile before the merge when your change is likely to cause
one. That covers a change to `requires-python`, a dependency floor or `uv.lock`, the packaging, the
shared evidence code, and library code that study summaries call. Add the `full-ci` label to the
pull request (`.github/workflows/full-ci-label.yml` starts the run, unless the commit already has
one that is waiting, running or green; on a draft, marking it ready starts the run), or start it
yourself:

```text
gh workflow run ci.yml --ref <branch> -f profile=full
```

A release needs a green `full` run and a green `verification` run on the commit it tags.

The pool is shared, so a run costs every other open pull request time. Keep CI for the merge
signal:

- Run the `static` tier and the targeted tests locally before you push, and push fixes together rather than one at a
  time. Each push to a pull request starts a new run and cancels the old one.
- Open a pull request when the change is ready to merge. Mark one as a draft while you still
  expect to push to it: a draft runs no tests, and marking it ready starts its run.
- Do not merge `main` into an open pull request unless GitHub shows a conflict or a failing check
  needs it. The merge restarts the run.
- When a run fails on a flaky runner, re-run the failed jobs rather than the whole run.

## Memory in the fast suite

A CI shard runs four workers on a 16 GB runner, and every worker imports every test module of its
tier while it collects. When the workers fill the runner, the longitudinal memory guard refuses the next
guarded fit, or the runner dies with no log. `tests/memory_budget.py` keeps the suite inside it:

- Load nothing large at import. Read a committed pilot through `tests.pilot_rows.Pilot`, and
  build a table that fits an exact law on first use, not as a module constant.
- A test may raise its worker's memory by at most 1.5 GiB over its start. The `tests` job records
  every test's memory and fails when an unlisted test goes over, naming it. Read the rows in
  blocks or load fewer columns. A test that cannot do so goes in `HEAVY` with its measured rise,
  and the `HEAVY` tests on one machine take turns. A test whose fit a memory guard refuses
  beside a `HEAVY` test goes in `GUARDED` and takes the same turns.
- A module whose module-scoped fixture holds more than a few hundred MB is one `xdist_group`, so
  one worker builds it once.
- A worker keeps one study's frames between that study's evidence checks and frees them after the
  last one (`tests/conftest.py`). The turns above cover what a test uses while it runs, not what a
  worker keeps afterwards, so do not cache a study's rows in another module.

To read a run's figures locally, set `CLEVERLY_MEMORY_REPORT` to a directory, run the tests, and
run `python -m tests.memory_budget <directory>`.

## Choose affected studies

A change reaches a study when it can move that study's inputs, fits, or verdicts. Classify each
registered study the change reaches:

| class | when | action |
| --- | --- | --- |
| rerun | the change is meant to fix the study, or gives strong reason to believe its passing result is false ([the two reasons](method-benchmarking.md#when-a-study-reruns)) | regenerate it; use a targeted rerun only when its eligibility conditions hold |
| stands | the change can move the study's numbers, but neither reason holds | add a row to `tests/canonical/recorded-before.md` and a **Recorded before** note; no rerun |
| unaffected | documentation, formatting, comments, type annotations, presentation that preserves fitted arrays, or validation that exits before estimator construction | fast tests only |

Use the [implementation validation grid](../technical-reference/method-evidence/validation-grid.md)
to find the rows for a method. Read each row's coverage limits before classifying it.

Record each class in the pull request: the rerun studies with their reason and command, and the
standing studies with their judgement. For regenerated evidence, also name the artifacts that moved
and those that stayed byte-identical.

## Targeted reruns

Use a targeted rerun when an audit identifies every affected replication before fitting replacement samples.
A seed collision repair can meet this condition without refitting samples whose seeds stay unchanged.
When the conditions below hold, the study can reuse unchanged fits.

| condition | required evidence |
| --- | --- |
| bounded change | identify affected replication keys from inputs or code, before reading replacement outcomes |
| fixed design | preserve the laws, learners, sample sizes, budgets, margins, pairing, and reading rules |
| reusable evidence | pin the original artifact commit and verify every inherited artifact hash |
| unchanged path | show that inherited samples and fitted quantities retain their result-determining inputs and code |
| independent fits | construct fresh estimators and learners for each replication; exclude shared training state and execution-order dependence |
| runtime | match the original runtime for replacement fits; independently investigate any unexplained replay difference |
| complete accounting | replace every affected key exactly once; retain every unaffected row and all declared counts |
| dependent fits | rerun both sides of an affected paired comparison and every dependent fit |
| analysis | recompute all affected summaries, bootstrap intervals, controls, and verdicts from the complete combined rows |
| provenance | distinguish inherited evidence from replacement fits and recomputed analyses in the manifest |
| verification | independently check the selection, preserved evidence, replacement fits, complete analysis, and manifest |

Select replacement seeds from the declared allocation rule. Do not select samples from their fitted results.

Keep an unchanged replay witness when it can test the claimed reuse boundary.
A replay witness supports the code audit. It does not establish that every inherited fit is unchanged.
Declare any numerical replay tolerance before fitting. Require exact agreement for keys, counts, and discrete decisions.
Passing a tolerance alone does not explain a runtime or source difference.

Retain primary and reference files as exact bytes when the change cannot affect them.
Retain unaffected replication rows exactly, even when recompressing their complete file changes its hash.
Publish failed or unresolved verdicts under the original acceptance rules.
Do not repair a failed fit by dropping its row or drawing a more favorable sample.

Use a complete rerun when the audit cannot bound the change or verify the inherited evidence.
Estimator changes that affect every fit usually require this route.
Changing a runtime, learner, law, or reference can also invalidate the claimed reuse boundary.

[Method benchmarking](method-benchmarking.md#targeted-regeneration-record) defines the provenance record.
Record the targeted command, selected keys, baseline, preserved artifacts, and validation in the pull request.

## Result-neutral study edits

A study manifest records the Python modules that produced the run. A Python hash difference does
not fail the fast tests because a comment or extracted helper can change the bytes without changing
the result. Rerun only when the edit gives a
[reason to rerun](method-benchmarking.md#when-a-study-reruns).

Reference Dockerfiles and R sources follow a stricter rule. The fast suite refuses an undeclared
hash difference. Rerun a reference edit that gives a reason to rerun. Record any other edit in
`tests/canonical/provenance-revisions.md` without rewriting the recorded manifest hash.

Read [method benchmarking](method-benchmarking.md#what-makes-a-study-stale) for the complete
provenance contract.

## Resume a study run

`tests/canonical/regenerate.py` keeps the scratch of each run outside the repository. An R
reference stores the result of each group as a checkpoint. A rerun of the same command reuses the
Python phase, the calibration and each checkpoint. The rerun prints what it reused.

A failure checkpoint is reused like a result: the rerun does not refit a group whose comparator
call failed. The Python phase stores each replicate as a checkpoint too, so a rerun refits only
the replicates that the stopped run did not finish. The property phase does the same, with one
checkpoint for each fit of each property loop. The
[failure rule](method-benchmarking.md#comparator-fitting-failures) says which errors stop the
phase.

A run shares its cache with a rerun only when the two have one *resume key*. The key holds the
declared study without its output path, `HEAD` and the tree state. It also holds the reference
sources, the R harness, the content of the samples and the truth, n, the replicate count and the
Python versions. A change to any of these starts a new cache.

| item | location or command |
| --- | --- |
| host scratch | `%LOCALAPPDATA%/cleverly/runs/<slug>/<key>/` on Windows, `~/.cache/cleverly/runs/<slug>/<key>/` elsewhere. `--cache DIR` replaces it |
| R checkpoints | `/cache/<slug>/<key>/<runner>__<output>/` in the Docker volume `cleverly-cache` |
| Python checkpoints | `checkpoints/<implementation>/<label>/` in the host scratch. The label is `primary`, `properties`, or `properties/<name>` |
| discard the cache of this key | add `--fresh` |
| refit the Python phase | add `--refresh-python`. It also discards the Python checkpoints |
| reuse the committed subject rows | add `--reuse-subject`. It applies to a study with no reference process to run, for example one whose [comparator runs are pending](method-benchmarking.md#comparator-runs-pending) |
| host lock | `_lock` in the host scratch. A second driver on one key refuses and names the holder. The driver removes the lock of a dead process |
| container lock | the container name `cleverly-<slug>-<key>-<leaf>`. Docker refuses a second live container of one name |
| the RM39 smoke | `python -m tests.canonical.harness_fixture.smoke` |

A run that completes deletes its key directory in the volume and its default host scratch. It does
not delete a `--cache` directory. A declared run keeps both until its pull request merges, for
audit. The run prints both paths, and the implementer records them in the row's progress file.
Delete them after the merge with these commands:

```text
docker run --rm -v cleverly-cache:/cache alpine rm -rf /cache/<slug>/<key>
rmdir /s /q "%LOCALAPPDATA%\cleverly\runs\<slug>\<key>"
```

The driver sizes the R workers from measured memory. A calibration run fits the first group of
each scenario in a fresh fork. It measures the peak and the private memory of each fork.
The harness then sets the workers to 0.85 of the available memory over 1.25 times the per-worker
cost.

A runner can declare `Reference(worker_memory_mb=...)` as a floor, or
`Reference(memory_override=(factor, share, reason))`. At its start, a phase logs the memory, the
calibration, the plan and its binding reason. Each retry pass logs `MemAvailable` and the workers.

| event | what the run does |
| --- | --- |
| a killed worker | the next pass halves the workers and fits the group again, alone |
| a second kill of one group | the phase stops with exit 3 and names the group. A rerun resumes |
| a pass that makes no progress | the phase stops with exit 3. A rerun resumes |
| a container killed whole (exit 137) | the driver runs the container once more with `CLEVERLY_R_WORKER_CAP` at half the last workers |
| a second container kill | the run stops. A rerun resumes |

Give the study machine a memory limit in `.wslconfig`, so a memory overrun kills a container and
not the host. The log line `MemTotal ... MemAvailable ... cgroup limit ...` shows what the
container saw.

Run the RM39 smoke after an edit to `tests/canonical/study_harness.R`, to a fixture runner, or to
the `tmle3` Dockerfile. The smoke runs in Docker, because CI installs no R. It commits its results
and `tests/canonical/harness_fixture/fixture-manifest.json`. The fast suite fails until the
manifest names the current bytes of each of those files.

## Check that a migration moved no byte

`tests/canonical/python_phase_identity.py` runs each study in two fresh interpreters: one in a
worktree of the base commit and one in this checkout. Use it when a change moves the fitting
loops of a study and must leave every committed byte as it was. The primary phase compares the
samples, the truth rows, and the subject rows. Add `--phase properties` to compare the property
phase. The head runs with a systematic prefix of one replicate, so the two-call split of
`fit_replicates` runs at two replicates. Add `--prefix default --budget 21` to run the split as
a study runs it.

```text
git worktree add /tmp/base <base commit>
python -m tests.canonical.python_phase_identity --phase properties --mode budget \
    --base /tmp/base --out /tmp/identity
```

| mode | what it compares |
| --- | --- |
| `budget` | the rows of each module whose `generate_property_rows` caps its replicates (`budget=`, `replicates=` or `cap=`), byte for byte. The wall-clock columns in `TIMING_COLUMNS` stay out of the comparison |
| `batches` | the rows of each module that declares `sampling_batches()`, with each cell cut to `--budget` replicates, byte for byte |
| `payload` | the call sequence of every property loop of every module. The base patches `map_parallel` and the head patches `fit_properties`. The payloads, the `n_jobs` value, and the worker source must agree, except for the modules in `WORKER_EXCEPTIONS`. A `run_cells` loop compares its cells and sample seeds through `CoverageStudy`. A module that re-keys its fits maps both sides to one form first (`KEY_PROJECTIONS`). The mode also compares the rows of the truncated run, and it records an error of the module's post-processing in `note.txt` |
| `labels` | the labels of the head's `fit_properties` calls: unique, and `properties` or `properties/<name>` |
| `--fail R` | the head only. Every fit of replicate `R` raises `LinAlgError` inside the driver's collector. The rows must equal the rows of a run with no failure minus the recorded cells. Every other `noise_control` row must stay unchanged. The stamps must equal the records, and `reconcile` must pass |

A study without a committed property artifact is covered by the same runs against the base code.
Any difference stops the work. Do not record a difference as expected unless the change declares
it.

The all-study property differential of the failure accounting runs as the `property-differential`
job of `.github/workflows/ci.yml`. The
[property failure rules](method-benchmarking.md#property-fitting-failures) describe it.

## Notebook artifacts

A committed notebook stores the outputs of a run rather than recomputing them. The fast suite
checks that its stamp still matches its code cells and stored outputs. This detects an edit after
stamping, but the unkeyed hashes do not prove that one payload produced the other. Re-execute with
`python scripts/execute_notebook.py <path>`. The command needs network access.

The stamp it writes has two halves. The gated half covers the notebook alone, and the fast suite
asserts it equal. The recorded half fingerprints the repository context of the run. The fast suite
asserts only that it is present and well formed, so a library edit fails no digest check.
`tests/notebooks.py` gives the reason, and it is the reason a study manifest does not gate its
Python module hashes either.

A hash comparison cannot see a library change that moved a published number while every cell kept
its bytes. The fast tier therefore compares the text each tutorial notebook's cells print with the
text the notebook stores, and the slow tier does the same for the refit cells
(`tests/notebook_freshness.py`). The comparison allows a relative difference of 1e-4, the machine
noise in a fitted value, and one last-digit rounding change per cell beyond it, so
a library release that rounds differently passes and a moved result fails. A cell listed in its
callback's `HARDWARE_SENSITIVE_CELLS` allows 1e-2, because its learner rounds with the CPU. When it fails,
re-execute the notebook and update the prose; never pin a library to keep an old output.
`python scripts/execute_notebook.py <path> --check` re-executes a notebook, reports each cell
whose printed text moved, and writes nothing. A notebook's stamp must also name the current
package version, so the release pull request re-executes every notebook.

## Add a validation study

Follow [method benchmarking](method-benchmarking.md) to register a new study. Pair each positive
claim with a control that must fail the same instrument.
