# Contributing to cleverly

`cleverly` is a Python library for causal studies built on targeted maximum likelihood estimation.
One person maintains it, so a review can take several days. Open an issue before you start a large
change.

The full guides live in the documentation site.

| for | read |
| --- | --- |
| setup, branch names, the checks, documentation and docstring rules | [Contributing](https://esbraun.github.io/cleverly-tmle/development/contributing.html) |
| the commit style, the pull request body, what CI does and does not check | [Pull requests](https://esbraun.github.io/cleverly-tmle/development/pull-requests.html) |
| the version rule, package checks, tags, and Trusted Publishing | [Releases](https://esbraun.github.io/cleverly-tmle/development/releases.html) |
| which checks a change needs | [Fast tests and validation studies](https://esbraun.github.io/cleverly-tmle/development/testing-strategy.html) |
| designing and registering a validation study | [Method benchmarking strategy](https://esbraun.github.io/cleverly-tmle/development/method-benchmarking.html) |

The sources are `docs/development/contributing.md` and `docs/development/pull-requests.md`.

## Set up

```bash
git clone --filter=blob:none --no-checkout https://github.com/esbraun/cleverly-tmle.git
cd cleverly-tmle
lean=$(git show origin/main:./.lean-checkout) &&
  printf '%s\n' "$lean" | git sparse-checkout set --no-cone --stdin
git checkout main
uv venv
uv pip install -e ".[dev,docs]"
```

This leaves out the row data of the validation studies, about 3.5 GB. "Keep checkouts small" in
`docs/development/contributing.md` says how to bring a study's data back. On Windows, use Git Bash.

## Run the checks

```bash
ruff check .
ruff format --check .
python -m tests.prose
mypy
pytest -q -n auto --dist loadgroup
sphinx-build -W --keep-going -b html docs docs/_build/html
```

`nox` with no argument runs the `lint`, `typecheck`, `docs`, and `tests` sessions, which mirror the
CI jobs. `nox -s docs` runs the last command in an isolated environment, which is what CI uses. Run
the test suite before you open a pull request. A selected study regeneration expects the whole
machine, so do not run it beside the test suite.

`python -m tests.prose` reports on the reader-facing prose. It changes nothing and it fails
nothing. Fix each finding, or record `accepted: <reason>` against it in `tests/prose-report.md`.
The fast tier fails only on a finding with no recorded judgment.

## Working agreements

`CLAUDE.md` holds the working agreements that no other file states and no test enforces. Read it
before you change scientific code, documentation prose, or a docstring.

## License

`cleverly` is under the [MIT License](LICENSE). Your contribution to the project is licensed
under the same terms.

One directory differs. `tests/canonical/` is under the
[GNU General Public License v3.0](tests/canonical/LICENSE), because its R runners call
reference packages in the same process. A contribution to that directory is licensed under
the GPL. No published distribution carries it.
