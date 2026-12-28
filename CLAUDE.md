# Working on cleverly

`cleverly` is under active development. Treat the current architecture as
provisional: inspect the code and tests before changing it, and do not preserve an implementation
shape solely because this file, a plan, or an investigation note once described it. Code and tests
determine current behavior.

This file collects working agreements for coding agents. Related guidance is routed below:

| for | read |
| --- | --- |
| setup, development commands, the public overview | `README.md` |
| making a change, and the checks it needs | `docs/development/contributing.md` |
| opening a pull request, and the commit style | `docs/development/pull-requests.md` |
| where technical documentation lives | `docs/README.md` |
| cross-module constraints not derivable from one implementation | `docs/architecture-invariants.md` |
| fast tests and selective validation studies | `docs/development/testing-strategy.md` |
| designing and registering a validation study | `docs/development/method-benchmarking.md` |
| which instrument covers which estimand | `docs/technical-reference/evidence.md` |
| what each shipped method was validated against | `docs/technical-reference/index.md` |

## Compatibility

`cleverly` keeps no backward compatibility: not for saved results, pickled
objects, or `CausalStudy` objects, and not for the public API.

- Do not write migration code, pickle backfills, `__setstate__` field renames, re-stamps of saved
  artifacts, deprecated aliases, or refusals that exist only to name a removed keyword. Remove or
  rename the old thing, and update its callers, tests, and docs in the same change.
- `result.save()` and `cleverly.estimators.serialize.dumps()` record the version that wrote an
  artifact. On a different version, `cleverly.load()` and `loads()` emit
  `VersionMismatchWarning` and load the artifact as saved. That warning is the whole
  cross-version contract (`cleverly._saved_version`).
- Do not add a test that loads an old-format artifact, and do not open a roadmap item for one,
  other than the tests of the warning itself in `tests/unit/test_serialization.py`.
- Cache keys, study provenance hashes, and branches on external library versions are not
  compatibility code. Keep them.

## Scientific changes

- Exact-law checks are blind to terms that vanish at the truth. When a sign, mask, guard, or
  counterfactual block can disappear, add a nonzero witness or a deliberate-mutation control that
  fails when that component is wrong.
- Refuse unsupported but well-posed compositions explicitly and explain what is missing. Do not
  silently return a convenient approximation to a different estimand.
- Apply [Theory and comparators](docs/architecture-invariants.md#theory-and-comparators). A missing
  comparator never blocks a method, a study, or a release. Missing fundamental theory blocks only
  the claim it affects. A comparator never replaces missing theory.

## Checkouts and disk space

Keep one clone per machine, lean, and one worktree per branch. A full checkout is about 3.9 GB and
a lean one 0.4 GB. [Keep checkouts small](docs/development/contributing.md#keep-checkouts-small)
gives the commands.

- Never make a second clone, and never a full checkout for work that does not need study row data.
  `git worktree add` from the lean clone is lean by itself.
- Before you run, register or test a study, run
  `git sparse-checkout add 'tests/canonical/<study>/**'` in its worktree.
- The fast suite is a handoff gate only in a full checkout (`git sparse-checkout disable`). In a
  lean one, run targeted tests and let CI run the suite: tests that read absent study data fail,
  and a pass of one is not a verdict.
- Remove the worktree once its branch has merged, after you read `git status --ignored`. Write
  caches and scratch outside the checkout, and delete them when the job ends.

## Tests and tooling

- Read `docs/development/testing-strategy.md` before choosing checks. The fast suite
  (`pytest -q -n auto --dist loadgroup`) is the default handoff gate. A shipped method is
  validated by its rows in the implementation validation grid. The fast suite recomputes their
  verdicts from committed artifacts. Rerun a study only when a change is meant to fix it or
  gives strong reason to believe its passing result is false. A change that can only move a
  study's numbers is no reason: the result stands, with a row in
  `tests/canonical/recorded-before.md`.
  [When a study reruns](docs/development/method-benchmarking.md#when-a-study-reruns) gives the rule.
- Before every push, run the `static` tier, also in a lean checkout:
  `CLEVERLY_TEST_TIER=static pytest -q -n auto --dist loadgroup tests/unit`. It takes about two
  minutes, and CI starts no long test job until it passes.
- Test what a user meets or what an algorithm must do. Do not add a test that guards wording, a
  retired name, a hand-kept count or a second copy of a list.
  [Tests that do not belong](docs/development/testing-strategy.md#tests-that-do-not-belong) lists
  the cases.
- CI runs each test module in one tier (`tests/tiers.py`): first and once when it only reads files
  (`static`), on every interpreter when it checks the library, once on 3.13 when its subject is a
  committed artifact or a declaration. A new module that imports study code joins a tier list,
  and every test group of the last two tiers stays within `tests/ci-budget.json`.
  [CI tiers and the time budget](docs/development/testing-strategy.md#ci-tiers-and-the-time-budget)
  gives the rules.
- CI runs on a shared pool of about 20 runners. A pull request runs the cut-down `pr` profile:
  the fast tests, and the heavy re-checks of only the studies it changes. The full interpreter
  matrix and the whole property differential run on `main` daily, and every cell of the largest
  studies weekly. A red or overdue run there opens a `Red main` issue. Label a pull request
  `full-ci` when its change can differ by interpreter or dependency version, or edits shared
  evidence code or library code that study summaries call.
  [CI profiles and the runner budget](docs/development/testing-strategy.md#ci-profiles-and-the-runner-budget)
  gives the policy, including how to keep runs few.
- The `slow` marker holds only the tutorial notebooks' refit cells. After a notebook or callback
  change, also run `pytest -q tests/unit/test_documentation_runtime.py -k <stem> -m slow`.
- A refactor is not a reason to regenerate a study. The Python module hashes in a study's
  `manifest.json` record the run; no test gates them, so cleaning shared code under
  `tests/studies/evidence/` is free. `tests/unit/test_study_provenance.py` does check that the
  module list is complete. The container and R-runner hashes *are* gated. Declare a
  result-neutral edit in `tests/canonical/provenance-revisions.md` rather than rewriting a
  recorded hash, which would leave the manifest describing bytes that never ran.
  `docs/development/method-benchmarking.md` says how to tell the two kinds of change apart.
- Use `cleverly.utils.quantiles.beta_quantile` for every beta quantile, including study designs
  and tests; the `static` tier finds a direct call. For new studies also run the
  [selected property checks](docs/development/testing-strategy.md#fast-tests-and-validation-studies)
  with their committed rows present.
- Libraries are not pinned aggressively; versions float. A test must tolerate rounding changes
  from library versions and fail only on a real change. Pin a version only when a release breaks
  a method. `docs/development/contributing.md` states the policy.
- Ruff and mypy are pinned once in `pyproject.toml`'s `dev` extra, which resolves to
  `cleverly[all]` plus tooling. For a new extra, follow
  [Add an optional dependency](docs/development/contributing.md#add-an-optional-dependency).
- Ruff *formats* the Python examples in Markdown, so run it over the whole tree. Its linter does
  not read Markdown at all, and the formatter skips any block it cannot parse. Neither one sees a
  syntax error in an example.
- Follow `docs/development/pull-requests.md` when you prepare a handoff. The `docs` CI job builds
  the site with `-W` on every pull request, so run `nox -s docs` before you hand off.

## Documentation and docstrings

The rules for writing documentation are in `.claude/rules/documentation.md`, and the rules for
docstrings are in `.claude/rules/docstrings.md`. Claude Code loads each one when a session reads a
file it covers (`README.md` and `docs/`, or `src/`). Any other agent reads the file before it
edits those paths.

Before you open a pull request, bring the docs it affects up to date: run
`python -m tests.docs_impact --worktree --body-file <draft body>`, fix every page it lists, and
waive in the body, with a true reason, only what needs no change.
[Bring the docs up to date](docs/development/pull-requests.md#bring-the-docs-up-to-date) is the
procedure. A new module must join an area of `tests/docs_map.py`.
