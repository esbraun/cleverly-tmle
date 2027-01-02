# Contributing

This page tells you how to set up `cleverly`, which checks your change has to pass, and where each
working rule is written down. Read [pull requests](pull-requests.md) before you open one. That page
gives the commit style, the pull request body, and what each CI job checks.

## What to expect

One person maintains `cleverly`, so a review can take several days. Open an issue before you start
a large change. An early conversation is cheaper than a rejected branch.

The public API of `cleverly` can still change between releases. A result that one
release saves loads in another release with a `VersionMismatchWarning`, and the load does not
migrate it. Do not add compatibility code for an earlier release. The "Compatibility" section of
`CLAUDE.md` states the rule.

The [roadmap](../roadmap.md) is the single planning contract. It groups open work by topic,
with fixes first and a tier for each item. It keeps work that needs new fundamental theory in a
separate future grid. Read its
[eligibility rule](../roadmap.md#eligibility) before you propose a new method. `cleverly`
accepts established methods and natural extensions of established theory.

The eligibility rule names three acceptance routes: an established method, an acceptable
implementation comparison, and a natural extension. A missing comparator never blocks a method,
as [theory and comparators](../architecture-invariants.md#theory-and-comparators) states. A
comparator run that has not finished does not block a method either. The method merges when its
Python studies pass, and a later change registers the comparator results.

## Set up your environment

```bash
git clone --filter=blob:none --no-checkout https://github.com/esbraun/cleverly-tmle.git
cd cleverly-tmle
lean=$(git show origin/main:./.lean-checkout) &&
  printf '%s\n' "$lean" | git sparse-checkout set --no-cone --stdin
git checkout main
uv venv
uv pip install -e ".[dev,docs]"
```

The `dev` extra pins Ruff and mypy to exact versions, and `uv.lock` resolves them. CI and `nox`
install the same extra. Do not restate a tool version anywhere else.

Runtime libraries are not pinned tightly, and their versions float between releases. Each
library dependency has a floor and no upper bound. `uv.lock` records the versions most CI jobs
install, and the Python 3.13 `every` row of the `tests` job installs the newest releases instead. A test
must tolerate the rounding changes a new library version can bring, such as a value that prints
one last digit apart, and fail only when the evidence or the behavior really changes. The
published study tables compare that way in `tests/unit/test_method_evidence.py`.

Pin a library version only when a release breaks a method or the build. Name the failure in a
comment beside the upper bound in `pyproject.toml`.

The `docs` extra adds Sphinx. Install it so you can run the documentation build directly, which is
faster than the isolated `nox` session.

If an editable install points at another worktree, the test suite refuses to run and names both
paths. Reinstall the current checkout to fix that.

## Keep checkouts small

A full checkout is about 3.9 GB, nearly all of it the row data of validation studies, and a full
clone adds several GB of history. The setup above downloads neither. It makes a lean checkout of
about 0.4 GB, which holds all code, all documentation and the summary tables of every study. Git
fetches an old file when a command first reads it. The commands need Git 2.36 or later. On
Windows, run them in Git Bash, and keep the `./` in `origin/main:./.lean-checkout`, because Git
Bash rewrites the name without it.

**Keep one clone per machine**, and add a worktree for each branch. A second clone repeats the
history. A worktree copies the lean patterns of the checkout you create it from.

```bash
git fetch origin main
git worktree add -b agent/my-topic ../cleverly-my-topic origin/main
```

To make an existing checkout lean, run `git fetch origin main` in its top folder, then the
`lean=...` command above. Files with local changes stay on disk. This shrinks the files, not the
history in `.git`: only a new clone does that, and you delete the old one after every branch and
stash in it is pushed.

**Bring a study's data back** before you run, register or test that study. Keep the
quotes and the final `/**`: without it the pattern matches the folder and brings nothing back. The
path has no leading slash, because Git Bash would rewrite one.

```bash
git sparse-checkout add 'tests/canonical/<study>/**'
```

`git sparse-checkout disable` brings everything back, in this worktree only. You need it to run
the whole fast suite, or to regenerate every method page at once. Run both commands in the top
folder of the worktree. The data they fetch stays in the clone's history folder, once for all
worktrees.

A lean checkout changes what some commands can tell you:

- A test that reads an absent file fails, as a missing file, a refusal or a different number, and a
  few tests skip a check whose file is absent. Name the test files your change needs, with their
  studies' data back, because some modules read a study when pytest collects them.
  `tests/canonical/property_differential.py` reads every study, so it needs a full checkout.
- Pytest ends its report with a "lean checkout" note: do not read a pass of an artifact test there
  as a verdict. CI uses a full checkout and decides.
- The shared study driver, the manifest writer, the interval audits and
  `python -m tests.studies.evidence.document` refuse a study whose committed files are partly
  absent.
- `git add` refuses a new file that the patterns leave out and exits with status 1, but it still
  stages the rest. Bring the study back with the command above, then add the file again.
- `git ls-tree -l`, `git log -p` and `git blame` over study data fetch every old version they
  read. Limit them to the paths you need.

**Remove a worktree when its branch has merged**, with `git worktree remove <path>`. Git refuses
when the worktree holds changes or untracked files, but it deletes ignored files without a word,
so read `git status --ignored` first.

A new study keeps to these patterns by itself when its row data is `.parquet`, `.csv.gz` or
`.jsonl`. `tests/unit/test_lean_checkout.py` fails when a lean checkout grows past its limit.

## Pick a branch name

Branch from `main`. Use a lowercase prefix and a hyphenated topic.

| prefix | use it for | example |
| --- | --- | --- |
| `agent/` | a change to the library or to the tests | `agent/ltmle-crossfit-evidence` |
| `docs/` | a change to documentation only | `docs/simplify-navigation-and-structure` |
| `evidence/` | a new registered validation study | `evidence/msm-studies` |

The remote holds `main` alone. Delete your branch after it merges.

## Run the checks

| command | what it gates |
| --- | --- |
| `ruff check .` | the lint rules in `pyproject.toml` |
| `ruff format --check .` | formatting, including every Python fence in a Markdown file |
| `mypy` | types in `src/cleverly` and in `scripts` |
| `CLEVERLY_TEST_TIER=static pytest -q -n auto --dist loadgroup tests/unit` | links, lists, ledgers and source scans, in about two minutes. CI starts no long job until it passes |
| `pytest -q -n auto --dist loadgroup` | the fast suite, which is the default handoff gate |
| `pytest -q -n auto --dist loadgroup -m slow` | the slow tier: each tutorial notebook with its refit cells |
| `python -m tests.prose` | a report on the reader-facing prose. It changes nothing and fails nothing |
| `nox -s docs` | the documentation build, with every Sphinx warning as an error |
| `python -m build`, then package checks | distribution metadata, contents, and clean installs |

`nox` with no argument runs the `lint`, `typecheck`, `docs`, `tests`, and `slow` sessions. Those
sessions mirror the CI jobs, so a green `nox` run predicts a green pull request.

Do not run a study regeneration beside the fast suite. Each process expects the machine's cores.
[Fast tests and validation studies](testing-strategy.md) explains the design behind the commands.

Read [releases](releases.md) before you change `src/cleverly/_version.py` or create a tag.

## Choose the checks your change needs

| your change | run |
| --- | --- |
| documentation, or a docstring | `ruff format --check .`, `python -m tests.prose --path <file>`, `pytest -q -n auto --dist loadgroup`, `nox -s docs` |
| library code, or a test | `ruff check .`, `ruff format --check .`, `mypy`, `pytest -q -n auto --dist loadgroup`, then `python -m tests.docs_impact --worktree` and the [docs review](pull-requests.md#bring-the-docs-up-to-date) |
| a regenerated evidence artifact | the row above. The fast suite recomputes each study's verdicts from the artifacts you commit |
| a notebook artifact, or a tutorial callback | `python scripts/execute_notebook.py <path>`, then the documentation row above, then `pytest -q tests/unit/test_documentation_runtime.py -k <stem> -m slow` |

Run the `static` tier before every push, whatever the change. The fast suite is the handoff gate
for every row. It recomputes registered-study verdicts from
committed artifacts, so the statistical evidence is checked in minutes rather than hours.

The notebook command executes every cell and replaces the stored outputs. The TWINS notebook needs
network access, because it downloads a pinned dataset. The tutorial notebooks run offline. The
command then writes a stamp with two halves, and only one half can fail the fast suite.
[Example notebooks](example-notebooks.md) gives the page outline, the rules, and the procedure for
a tutorial notebook.

| stamp half | covers | the fast suite |
| --- | --- | --- |
| gated | the notebook's own code cells and stored outputs, its schema, and the repair command | asserts it equal |
| recorded | the shipped package source, the dependency lock, and the generator | asserts it present and well formed |
| recorded | the commit, the version, and the generator's file list | asserts the file list matches this checkout |

Edit a code cell and the gated half fails until you run the command again. Rename a notebook and
the recorded command fails for the same reason. Edit library code and no digest gate fails. The
recorded half fingerprints the run's repository context. It does not reconstruct a dirty tree or
constrain the tree you work in. `tests/notebooks.py` gives the reason for the split.

A hash comparison cannot see a library change that moved a published number while every cell kept
its bytes, so the fast tier also compares what each tutorial notebook's cells print now with what
the notebook stores (`tests/notebook_freshness.py`). The fast tier runs every cell but the refit
cells, which the slow tier adds. The comparison allows a relative difference of 1e-4, the machine
noise in a learner fit's sixth figure, and one last-place rounding per cell beyond it. A cell
that the callback lists in `HARDWARE_SENSITIVE_CELLS`, such as a boosted fit, allows 1e-2 and any
number of last-place roundings. The
TWINS notebook downloads its data, so it is checked statically instead. A library change that moves
a published number therefore fails that notebook's semantic test.

Re-execute the notebook, read the difference, and update the prose that quotes the number; do not
pin a library to keep an old output. The stamp's version must also equal the package version, so a
release pull request re-executes every notebook. Run `python scripts/execute_notebook.py <path>
--check` to see what moved without writing anything.

Rerun a registered study only when the change is meant to fix it or gives strong reason to believe
its passing result is false. A study the change only moves keeps its result and gets a **Recorded
before** note. [Fast tests and validation studies](testing-strategy.md#choose-affected-studies)
gives the classes.

## Write documentation

[Writing for readers](writing-for-readers.md) holds the writing rules. It names the reader of each
documentation area: a data scientist new to causal inference for the examples, the getting-started
pages, and the user guide; a statistician for the technical reference; and contributors for these
development pages. Write for that reader. On a data-scientist page, lead with the answer, and define
each technical term in plain words where it first appears. Use a table only when the reader compares
items across the same columns. When you rewrite a whole data-scientist page, or write a new one, run
the guide's reader review before you open the pull request.

`docs/README.md` is the source map. It states which document holds which record. It also states the
examples contract: a new method entry needs a new tutorial, and the two link to each other in both
directions.

The user guide is grouped by the stage of an analysis, and each page sits under one sidebar heading
of `docs/user-guide/index.md`, directly or through one topic page under `docs/user-guide/topics/`.
A new guide page joins exactly one of them, with a bullet in the index's "Find the page for your
task" and, under a topic, a row in that topic's question table.
`tests/unit/test_user_guide_navigation.py` checks that the three agree.

Follow these steps when you change a document.

1. Rewrite the text your change touches. Do not sweep unrelated pages.
2. Run `python -m tests.prose --path <file>` and read every finding in the text you changed.
3. Fix each sentence where the change improves its meaning or clarity.

The report is advice. No check reads it, and a sentence that a finding does not improve stays as it
is, with no record. A mechanical edit that breaks a sentence defeats the report's purpose.

## Write docstrings

Docstrings are numpydoc, and `sphinx.ext.napoleon` is not installed. Write `name : type` always,
and give one entry for each parameter. The documentation job builds with `-W`, so a malformed
docstring breaks the published site.

An example runs in the fast tier. Pass explicit learners to every fit, because the default learner
library costs 30 to 120 seconds per fit. `.claude/rules/docstrings.md` gives the complete docstring
rules.

## Write a summary

A printed summary is for the person who ran the analysis. Model it on statsmodels: a title, a
header of facts in two columns, the estimates table, numbered warnings and notes, and longer
sections only at `detail="full"`. Build it from `cleverly._summary`, never with hand-made
strings.

1. Take every label, note text, and plain name from `cleverly._summary.vocabulary`. A new note
   gets a code in `NOTE_CODES` and a template in `NOTE_TEXTS`. A number in a note comes through a
   placeholder from the constant that sets it, never written into the template.
2. Build the estimates table with `cleverly._summary._estimates.estimates_table`. It is the one
   place a summary applies the inference-status rule of
   [the invariants](../architecture-invariants.md), so a spread that is not a standard error
   never prints under that name.
3. Leave library bookkeeping out at both details: hashes, fingerprints, versions, time stamps,
   seeds, run ids, registry or roadmap ids, cache keys, and the internals of the targeting step.
   They stay on the object.
4. Say what a condition means for the reader's number, in plain words, and keep every condition
   the statement needs. A note that only restates a warning replaces it
   (`RESTATED_WARNINGS`).
5. Keep a configuration object's generated repr. A fitted object's one-line repr comes from
   `short_repr`, and an object with a rounded repr names its content through `_cache_token`, so
   two different objects never share an assessment cache key.
6. Add fixtures to a module in `tests/unit/summary_fixtures/`, compact and with explicit
   learners, so `tests/unit/test_summary_contract.py` checks fidelity against `to_frame()`, width,
   escaping, and the absence of internals for every one. Each new note code fires on a fixture,
   or on a literal check when no compact fit reaches it.

## Add a method, or a validation study

Read [method benchmarking strategy](method-benchmarking.md) first. Its governing rule is that a row
is not written. It is earned by registering a study.

| step | where |
| --- | --- |
| confirm the method is eligible | [eligibility](../roadmap.md#eligibility) in the roadmap, and [theory and comparators](../architecture-invariants.md#theory-and-comparators) |
| register the study, with margins declared before the run | `tests/studies/evidence/registry.py` |
| name every key the study reports | `tests/studies/evidence/descriptions.py` |
| generate the published tables | `python -m tests.studies.evidence.document` |
| declare each refutation, validation and sensitivity operation for a new result family | `ASSESSMENT_CAPABILITIES` in `src/cleverly/assessment.py` |
| add a kind of fit for each new result class, fitted method, engine, target family, registered estimand or support-key value, with the rows it must run | `KINDS` in `tests/unit/_capability_sweep_support.py` |
| add a route for each new estimator, fitted method, result class and engine, with the changes of units, order and weights it must not react to, and a reason for each change left out | `ROUTES` and `OMISSIONS` in `tests/unit/test_estimator_invariances.py` |
| add each new result class to the plot result matrix, and pin every plot's outcome on it | `FAMILIES` and `EXPECTED` in `tests/unit/test_plotting_result_matrix.py` |

Decide plot and assessment support for every new estimator, target or option before you write
it, and record the decision in the plan. Each public plot and each refutation, validation and
sensitivity operation is either supported, with a test that draws or runs it, or refused with a
`Refusal` whose code and text say why. A refusal for missing work (`IMPLEMENTATION_GAP` or
`INFERENCE_GAP`) also names its roadmap item. `tests/unit/test_sweep_coverage.py` fails when a
fit result class, fitted method, engine, target family, registered estimand or support-key value
has no kind in `KINDS`, and the capability sweep then asks every operation about that kind. An
element that cannot have a kind yet goes in that test's `UNSWEPT`, with a reason and the row that
adds it.

The plot result matrix runs every plot on one fit of each result class and on every kind in
`KINDS`. Each plot must draw or refuse with a reason, never crash. A new kind is therefore
plotted as soon as it joins `KINDS`, and a new result class fails the matrix until it has a
fit there.

Pair each positive claim with a control that fails. A double-robustness claim needs a both-wrong
nuisance control. A type-I error claim needs a nonzero-effect power control.

Quote no measured number by hand. The generator writes each table between its generated sentinels,
and a fast test checks the result against the committed artifacts.

## Add an optional dependency

Put a new extra inside the `dev` extra, or give it a CI job that installs it and runs its tests. An
extra that no session installs makes its tests skip, and a skipped correctness check reads exactly
like a passing one.

The `torch` extra is the example of the second route. It stays out of `dev`, because the PyTorch
wheel is large, and the `torch-tests` job of `.github/workflows/ci.yml` installs the CPU wheel and
runs `pytest -m torch` with `CLEVERLY_REQUIRE_TORCH=1`. Under that variable a missing torch fails
the torch test modules instead of skipping them (`tests/unit/_torch_support.py`). Mark each test
that needs the extra with `pytest.mark.torch`, and keep it out of the shared sweeps, such as
`KINDS` of `tests/unit/_capability_sweep_support.py`, which the fast suite builds without torch.

The `study` extra takes the same route for study-only tooling, the CatBoost member of study
blip-projection's Super Learner: `pytest.mark.study`, `CLEVERLY_REQUIRE_STUDY=1` and the
`study-tests` job (`tests/unit/_study_support.py`). It stays out of `dev` because catboost caps
numpy and pandas below their next major versions, which would hold back the `latest` jobs. A
study runner installs it with `uv sync --extra dev --extra study`.

## AI-assisted contributions

AI-assisted work is welcome, and this project uses it. You own the correctness of what you submit,
and you answer each review finding yourself.

- Add a `Co-Authored-By:` trailer when a tool wrote part of the change. That is the convention here.
- Check every citation against the source, and every measured number against the artifact that
  produced it.
- A generated statistical claim clears the same evidence gate as any other claim.
- Add a nonzero witness or a deliberate-mutation control wherever a sign, mask, guard, or
  counterfactual block can vanish at the truth. An exact-law check is blind to a term that
  disappears at the truth.

`CLAUDE.md` holds the working agreements a coding agent needs, and `AGENTS.md` points at it. The
rules for documentation and docstrings are in `.claude/rules/`, which Claude Code loads only when
a session reads a file they cover.

## Report a bug

The project has no issue templates yet. Include these items in the issue.

| item | why it is needed |
| --- | --- |
| the `cleverly` version and commit hash | a release can differ from later Git snapshots |
| your Python version | the supported versions are 3.11, 3.12, and 3.13 |
| your dataframe backend | some code paths differ between pandas and polars |
| the learners you passed | estimator behaviour depends on the learner, not on `cleverly` alone |
| a runnable script, with compact data | a reproducer that runs in seconds gets a faster answer |
| the full traceback | the message alone rarely names the failing module |

## License

`cleverly` is under the MIT License. Your contribution to the project is licensed under the
same terms.

One directory differs. `tests/canonical/` is under the GNU General Public License v3.0,
because its R runners call reference packages in the same process. A contribution to that
directory is licensed under the GPL. No published distribution carries it.
