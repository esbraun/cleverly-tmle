r"""Every worked example in the reader-facing documentation actually runs.

**Compiling a block is not running it, and the gap is where the bugs were.**  Its sibling
:mod:`tests.unit.test_documentation_examples` compiles each ``python`` fence, which catches a
fence that is not Python at all.  It cannot catch a fence that is *valid* Python naming something
the package does not have, and that is the failure this module was added for.  Six shipped
examples were broken in exactly that way and passed every gate the repository had:

* ``estimate.se`` in the quickstart and ``point.se`` in the results guide -- the attribute is
  :attr:`~cleverly.inference.ParameterEstimate.std_error`, and both rendered as the first thing a
  new reader copies;
* ``diagnostics.support().summary()`` on a modified-treatment-policy result, where ``support()``
  returns a mapping of policy name to report rather than one report;
* the same call on a longitudinal result, where the three stage reports carry ``to_frame`` and no
  ``summary`` at all -- three consecutive lines, none of which could run;
* ``Stochastic(0.6, ...)``, which passes a float where a density *function* is required;
* a design stratifying on ``region`` without adjusting for it, which the data container refuses.

The last two are the argument for registering the *guide* pages and not only the self-contained
examples: both live on a page whose fences assume a ``study`` from the surrounding prose, so a
check limited to documents that build their own data would have run neither.

**What this checks and what it deliberately does not.**  The general gate is a smoke check on
*executability*: the assertion is that the block raises nothing.  A bounded gate runs every
tutorial under ``docs/examples`` at its documented size and replaces its smaller smoke pass.  A
tutorial is a Markdown page or an executed notebook, and a notebook's code cells run in order in
one namespace, offline, without a kernel.  Each tutorial's explicit callback lives in its own
module in :mod:`tests.unit.tutorial_semantics`, and checks identification metadata, display
identities, and the seeded relations that the page narrates.  A notebook tutorial also has its
narrated decimals compared against its stored outputs.  None of this turns one seeded example
into statistical evidence.
``docs/architecture-invariants.md`` keeps that rule, and method claims still need an ordinary fast
test or a registered study.

**The smoke blocks are shrunk, and only in two declared ways.**  :class:`Shrink` rewrites the
``n=`` argument of a ``make_*`` generator call and the ``density_bins=`` argument, and rewrites
nothing else.  Learners, fold counts, seeds, estimands and interventions run exactly as the reader
reads them, because those are what the example is *about* -- a rewrite that reached them would
leave this module checking a configuration nobody is shown.

**Documents are discovered, then executable Markdown is registered because it needs a prelude.**
A guide page picks up ``study`` or ``result`` from the surrounding prose rather than building it,
so :data:`PRELUDES` gives each one the names its fences assume. Every reader-facing Python fence
must have an entry. A new example therefore enters one of the two runtime gates through the
shared document set rather than through somebody remembering a directory or the current
notebook's name.

**A reader-facing notebook carries an execution stamp instead, and half of that stamp is
gated.** ``tests/notebooks.py`` says which half and why. The gated half covers the notebook's
own code cells and stored outputs, so this module asserts it equal. The recorded half names the
repository context, so this module asserts it present and well formed and never asserts it equal.
The stamp is not provenance-complete, and this module does not claim that it
is: it reaches no markdown cell, no cell metadata such as the ``tags`` ``myst-nb`` reads, and no
notebook metadata such as ``kernelspec``.
A digest comparison cannot see a library change that moves a published number while every cell
keeps its bytes.  The semantic gate therefore also compares what each executed cell prints with
the cell's stored text (:mod:`tests.notebook_freshness`), and the slow gate does the same for the
refit cells.  ``python scripts/execute_notebook.py <path> --check`` is the kernel-backed version,
which also reaches the TWINS notebook.
"""

from __future__ import annotations

import ast
import contextlib
import importlib.util
import io
import ipaddress
import json
import os
import re
import socket
import sys
from collections.abc import Callable, Collection, Mapping
from pathlib import Path
from typing import Any

import nbformat
import pytest

from tests.documents import NOTEBOOKS, READER_FACING, ROOT, needs_torch, python_blocks
from tests.notebook_calls import unbound_calls
from tests.notebook_freshness import is_figure_repr, stored_cell_text, unreproduced
from tests.notebooks import (
    GATED_DIGESTS,
    GENERATOR_MODULES,
    RECORDED_DIGESTS,
    RECORDED_IDENTITY,
    UNKNOWN,
    code_cells,
    notebook_execution_stamp,
)
from tests.unit.tutorial_semantics import (
    _FIGURE_REPRS,
    EXAMPLES,
    GO_DEEPER,
    NOT_TUTORIALS,
    STATIC_ONLY,
    RefitNamespace,
    _output_text,
    assert_protocol_recorded,
    callback,
    callback_module,
    callback_modules,
    changed_fields,
    covers,
    markdown_text,
    module_name,
    narrated_decimals,
    narrated_notebooks,
    narration_mismatches,
    notebook_code,
    refit_bound,
    refit_cells,
    scoped_narration_mismatches,
    split_unprinted,
    stored_text,
    tutorials,
)

#: numpy's print options at import, which each notebook run restores as a fresh kernel has them.
_NUMPY_PRINT_DEFAULTS = __import__("numpy").get_printoptions()

#: Small enough that the whole module is a fast-tier cost, large enough that a fit converges.
SMALL_N = 200

#: Conditional-density bins.  The documented value is tuned for a readable support report on a
#: few thousand rows; at :data:`SMALL_N` it is only a cost.
SMALL_BINS = 8

#: MyST forms that render Python but :func:`tests.documents.python_blocks` does not execute.
#: The runtime gate supports one house form, so a new alias must fail rather than bypass it.
ALTERNATE_PYTHON_BLOCK = re.compile(
    r"^(?:```(?:py|python3|ipython3)[ \t]*$|~~~(?:py|python)[ \t]*$|"
    r"```\{(?:code-block|code-cell)\}[ \t]+(?:python|ipython3)[ \t]*$|"
    r"\.\. code-block:: python[ \t]*$)",
    re.MULTILINE,
)


class Shrink(ast.NodeTransformer):
    """Replace two size arguments, and leave every other part of the example alone.

    ``n=`` is narrowed to calls named ``make_*`` on purpose: it is a common keyword, and a
    blanket rewrite would silently resize things like ``n_folds`` or a user's own helper. A
    clustered sample keeps its size, or it would hold too few clusters to cross-fit.
    """

    def visit_Call(self, node: ast.Call) -> ast.AST:
        self.generic_visit(node)
        name = node.func.attr if isinstance(node.func, ast.Attribute) else None
        if name is None and isinstance(node.func, ast.Name):
            name = node.func.id
        clustered = any(keyword.arg == "cluster_size" for keyword in node.keywords)
        for keyword in node.keywords:
            if not isinstance(keyword.value, ast.Constant):
                continue
            resized = name is not None and name.startswith("make_") and not clustered
            if keyword.arg == "n" and resized:
                keyword.value = ast.copy_location(ast.Constant(SMALL_N), keyword.value)
            elif keyword.arg == "density_bins":
                keyword.value = ast.copy_location(ast.Constant(SMALL_BINS), keyword.value)
        return node


def shrunk(code: str, name: str) -> Any:
    """Compile one block with the two size rewrites applied."""
    tree = Shrink().visit(ast.parse(code))
    return compile(ast.fix_missing_locations(tree), name, "exec")


# ------------------------------------------------------------------------- the preludes

#: A point-treatment frame carrying every column the design guides name: a binary outcome so
#: ratio estimands are defined, plus the weight, cluster, stratum and continuous-dose roles.
_FRAME = """
import numpy as np
from cleverly.datasets import make_binary_outcome

frame, truth = make_binary_outcome(n=200, seed=101)
_rng = np.random.default_rng(101)
_n = len(frame)
frame = frame.assign(
    sampling_weight=_rng.uniform(0.5, 1.5, _n),
    household=_rng.integers(0, 40, _n),
    region=_rng.integers(0, 3, _n),
    dose=_rng.normal(2.0, 1.0, _n),
)
frame["analysis_weight"] = np.where(frame["A"] == 1, 1.0 + frame["W1"].abs(), 1.0)
"""

_STUDY = (
    _FRAME
    + """
from cleverly import CausalStudy, PointTreatment

study = CausalStudy(
    frame,
    design=PointTreatment(
        outcome="Y", treatment="A", adjustment=("W1", "W2", "W3")
    ),
)
dose_study = CausalStudy(
    frame,
    design=PointTreatment(
        outcome="Y", treatment="dose", adjustment=("W1", "W2"), treatment_kind="continuous"
    ),
)
"""
)

_EFFECT = (
    _STUDY
    + """
from cleverly import ATE

effect = study.identify(ATE())
"""
)

#: ``CounterfactualMean`` rather than ``ATE`` so the result carries two parameters and the
#: guide's ``if len(names) >= 2`` contrast branch is reached rather than skipped.
_RESULT = (
    _STUDY
    + """
from cleverly import CounterfactualMean
from sklearn.linear_model import LinearRegression, LogisticRegression

result = study.estimate(
    CounterfactualMean(),
    outcome_learner=LinearRegression(),
    treatment_learner=LogisticRegression(max_iter=1000),
    random_state=3,
)
"""
)

#: ``docs/user-guide/trial-with-external-data.md`` reads a file the reader owns, so ``read_csv``
#: returns a small pooled frame of the columns the guide names: a trial of about 150 rows and
#: external rows whose outcomes carry a shift that depends on ``prior_visits``. The prelude patches
#: through ``_monkeypatch`` so the replacement ends with the test and does not reach other tests
#: that run on the same worker.
_TRIAL = """
import numpy as np
import pandas as pd

_rng = np.random.default_rng(5)
_n = 500
_risk, _age, _prior = _rng.normal(size=(3, _n))
_in_trial = _rng.binomial(1, 1 / (1 + np.exp(1.0 - 0.5 * _risk)))
_program = np.where(
    _in_trial == 1, _rng.binomial(1, 0.5, _n), _rng.binomial(1, 1 / (1 + np.exp(-_risk)))
)
_pooled = pd.DataFrame(
    {
        "in_trial": _in_trial,
        "program": _program,
        "score": 50
        + 5 * _program
        + 3 * _risk
        + 2 * _age
        + (1 - _in_trial) * (3 + 2 * _prior)
        + _rng.normal(0, 8, _n),
        "risk": _risk,
        "age": _age,
        "prior_visits": _prior,
    }
)
_monkeypatch.setattr(pd, "read_csv", lambda *args, **kwargs: _pooled)
"""

#: A trial-like frame for ``docs/user-guide/conditional-effects.md``: an ``age`` modifier inside
#: the declared domain (18, 90), an effect that grows with age, and an external ``risk_score``
#: that is a fixed function of ``age`` and ``W2``, with a second external score ``age_score`` of
#: ``age`` alone for the ``compare=`` example, and a binary intermediate ``Z`` the treatment moves
#: for the controlled-direct-effect example.
_CONDITIONAL = """
import numpy as np
import pandas as pd
from scipy.special import expit

_rng = np.random.default_rng(7)
_n = 400
age = _rng.uniform(18, 90, _n)
W2 = _rng.normal(size=_n)
W3 = _rng.binomial(1, 0.5, _n)
A = _rng.binomial(1, expit(0.3 * W2 - 0.2 * W3))
Y = _rng.binomial(1, expit(-0.5 + 0.4 * W2 + A * (age - 50) / 40))
frame = pd.DataFrame(
    {"Y": Y, "A": A, "age": age, "W2": W2, "W3": W3, "risk_score": 0.01 * (age - 50) + 0.05 * W2}
)
frame["age_score"] = 0.012 * (age - 50)
frame["Z"] = _rng.binomial(1, expit(0.8 * A - 0.3 * W2))
"""

#: A real event at each of the two adjacent seconds makes the two risks distinct.
_CONTINUOUS_SURVIVAL = """
import pandas as pd

from cleverly import CausalStudy, RegimeContrast, TimeToEvent

_rows = []
for _a in (0, 1):
    for _x in (0, 1):
        for _time in (1209600, 1209601):
            _rows.extend([(_a, _x, _time, 1)] * (20 - 5 * _a))
        _rows.extend([(_a, _x, 2419200, 0)] * (60 + 10 * _a))
_data = pd.DataFrame(_rows, columns=["A", "x", "time", "event"])
_design = TimeToEvent(
    time="time", event="event", treatment="A", baseline=("x",), grid="continuous"
)
_target = RegimeContrast(
    {"treated": 1, "control": 0}, reference="control", horizons=(1209600, 1209601)
)
result = CausalStudy(_data, design=_design).estimate(_target, cross_fit=False, random_state=7)
"""

#: Document -> the code its fences assume was already run.  An empty string means the document
#: builds everything it uses.  Tutorials under ``docs/examples`` hold that standard without an
#: entry here: :data:`TUTORIALS` discovers them, so converting one to a notebook edits no
#: shared registry.
PRELUDES: dict[str, str] = {
    "README.md": "",
    "docs/api/plotting.md": _RESULT,
    "docs/getting-started/installation.md": "",
    "docs/getting-started/quickstart.md": "",
    "docs/technical-reference/adaptive-iptw.md": "",
    "docs/technical-reference/blip-projections.md": "",
    "docs/technical-reference/continuous-time-survival.md": _CONTINUOUS_SURVIVAL,
    "docs/technical-reference/dose-response.md": "",
    "docs/technical-reference/dr-tmle/supported-estimands.md": "",
    "docs/technical-reference/longitudinal-tmle.md": "",
    "docs/technical-reference/nuisance-learners.md": "",
    "docs/technical-reference/parametric-gformula.md": "",
    "docs/technical-reference/riesz-tmle.md": "",
    "docs/technical-reference/sequential-baselines.md": "",
    "docs/technical-reference/structural-dynamic-effects.md": "",
    "docs/technical-reference/validation-methods.md": "",
    "docs/user-guide/longitudinal.md": "",
    "docs/user-guide/survival.md": "",
    "docs/user-guide/survival-exact-times.md": "",
    "docs/user-guide/survival-competing-events.md": "",
    "docs/user-guide/survival-fitting.md": "",
    "docs/user-guide/longitudinal-plans.md": "",
    "docs/user-guide/longitudinal-estimators.md": "",
    "docs/user-guide/reading-output.md": "",
    "docs/user-guide/refutation.md": "",
    "docs/user-guide/settings.md": "",
    "docs/user-guide/run-time-and-memory.md": _EFFECT,
    "docs/user-guide/rank-exposures.md": "",
    "docs/user-guide/mediation.md": "",
    "docs/user-guide/conditional-effects.md": _CONDITIONAL,
    "docs/user-guide/data-design.md": _FRAME,
    "docs/user-guide/estimands.md": _STUDY,
    "docs/user-guide/learned-rules.md": _STUDY,
    "docs/user-guide/policies.md": _STUDY,
    "docs/user-guide/methods-learners.md": _EFFECT,
    "docs/user-guide/results-assessment.md": _RESULT,
    "docs/user-guide/inference.md": _RESULT,
    "docs/user-guide/plots.md": _RESULT,
    "docs/user-guide/assessment.md": _RESULT,
    "docs/user-guide/sensitivity.md": _RESULT,
    "docs/user-guide/trial-with-external-data.md": _TRIAL,
    "docs/workflow.md": "",
}

TWINS_NOTEBOOK = ROOT / "docs/examples/twins-causal-inference.ipynb"


# ---------------------------------------------------------------- semantic tutorial assertions

#: Tutorial sources, Markdown or notebook.  Each has one reviewed callback module in
#: :mod:`tests.unit.tutorial_semantics`, and none needs a prelude.
TUTORIALS = tuple(tutorials())


def _tutorial_id(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def test_every_tutorial_has_one_semantic_assertion() -> None:
    """Every tutorial, and no index page, enters the documented-size gate through one module.

    The comparison runs in both directions.  A tutorial with no module never runs at its
    documented size, and a module with no tutorial is a callback that checks nothing.
    """
    stems = [path.stem for path in TUTORIALS]
    duplicated = sorted({stem for stem in stems if stems.count(stem) > 1})
    assert not duplicated, (
        f"tutorial(s) {duplicated} exist as both Markdown and a notebook. A converted tutorial "
        "replaces its Markdown source, so delete the .md file"
    )
    assert len(TUTORIALS) >= 9, "the tutorial discovery found fewer pages than the program has"
    expected = {module_name(stem) for stem in (*stems, *STATIC_ONLY)}
    present = callback_modules()
    assert present == expected, (
        f"tutorial(s) without a callback module: {sorted(expected - present)}; "
        f"callback module(s) without a tutorial: {sorted(present - expected)}"
    )
    for stem in stems:
        assert callable(getattr(callback_module(stem), "check", None)), (
            f"tests/unit/tutorial_semantics/{module_name(stem)}.py defines no check(namespace)"
        )
    # A static-only module is never executed, so a check there would read as a gate that runs.
    assert STATIC_ONLY <= NOT_TUTORIALS
    for stem in STATIC_ONLY:
        module = callback_module(stem)
        assert not hasattr(module, "check") and callable(module.check_stored), (
            f"tests/unit/tutorial_semantics/{module_name(stem)}.py must define check_stored() "
            "and no check(namespace), because no offline gate executes the notebook"
        )
    assert not {_tutorial_id(path) for path in TUTORIALS} & set(PRELUDES), (
        "a tutorial builds everything it uses, so it takes no PRELUDES entry"
    )
    # The exclusion is by name, so a renamed TWINS notebook must fail here rather than enter an
    # offline gate it cannot pass.
    assert TWINS_NOTEBOOK.is_file() and TWINS_NOTEBOOK.stem in NOT_TUTORIALS


def documented() -> set[str]:
    """Every reader-facing document that carries Python, as repository-relative posix paths."""
    return {path.relative_to(ROOT).as_posix() for path in READER_FACING if python_blocks(path)}


def test_every_documented_example_is_registered() -> None:
    """A new example is covered by discovery, not by being remembered.

    A notebook stores its Python in cells rather than in a fence, so it never enters
    :func:`documented` and needs no exemption here.  Its own gate is
    :func:`test_every_notebook_has_an_internally_consistent_execution_artifact`, parametrized over
    the same document set.  A tutorial is registered by discovery through :data:`TUTORIALS`.
    """
    unregistered = documented() - set(PRELUDES) - {_tutorial_id(path) for path in TUTORIALS}
    assert not unregistered, (
        f"reader-facing document(s) with Python and no runtime gate: {sorted(unregistered)}. "
        f"Add a PRELUDES entry for Markdown, or commit a stamped notebook artifact"
    )


def test_every_python_example_uses_the_executable_house_fence() -> None:
    """A MyST Python alias must not render while bypassing the runtime gate."""
    unsupported = [
        path.relative_to(ROOT).as_posix()
        for path in READER_FACING
        if path.suffix in {".md", ".rst"}
        and ALTERNATE_PYTHON_BLOCK.search(path.read_text(encoding="utf-8"))
    ]
    assert not unsupported, (
        f"Python blocks in {unsupported} bypass tests.documents.python_blocks; use ```python"
    )


@pytest.mark.parametrize(
    "opening",
    (
        "```py",
        "```python3",
        "```ipython3",
        "~~~python",
        "```{code-block} python",
        "```{code-cell} ipython3",
        ".. code-block:: python",
    ),
)
def test_each_rendered_python_alias_is_recognized_as_unsupported(opening: str) -> None:
    """The house-syntax guard needs a witness for every alias it refuses."""
    assert ALTERNATE_PYTHON_BLOCK.search(f"# Example\n{opening}\nprint(1)\n```")


def test_the_registry_names_real_documents() -> None:
    """The negative control: a rename would otherwise empty this module silently."""
    assert len(PRELUDES) >= 10
    assert all(path.is_file() for path in TUTORIALS)
    assert NOTEBOOKS, "the reader-facing notebook set is unexpectedly empty"
    for relative in PRELUDES:
        assert (ROOT / relative).is_file(), f"{relative} is registered but does not exist"


@pytest.mark.parametrize(
    "path",
    NOTEBOOKS,
    ids=lambda path: path.relative_to(ROOT).as_posix(),
)
def test_every_notebook_has_an_internally_consistent_execution_artifact(path: Path) -> None:
    """Every notebook's stamp still matches its successful stored code and output payload."""
    notebook = nbformat.read(path, as_version=4)
    code = code_cells(notebook)
    relative = path.relative_to(ROOT).as_posix()
    assert code, f"{relative} has no code cells"

    unexecuted = [cell["id"] for cell in code if cell.get("execution_count") is None]
    errors = [
        (cell["id"], output.get("ename"), output.get("evalue"))
        for cell in code
        for output in cell.get("outputs", ())
        if output.get("output_type") == "error"
    ]
    counts = [cell.get("execution_count") for cell in code]
    execution = notebook.get("metadata", {}).get("cleverly_execution", {})
    expected = notebook_execution_stamp(notebook, path)

    assert not unexecuted, f"unexecuted cell(s) in {relative}: {unexecuted}"
    assert not errors, f"error output(s) in {relative}: {errors}"
    assert counts == list(range(1, len(code) + 1)), (
        f"execution counts in {relative} are not contiguous: {counts}"
    )
    assert execution.get("schema_version") == expected["schema_version"], (
        f"{relative} carries stamp schema {execution.get('schema_version')!r} and this checkout "
        f"writes {expected['schema_version']}; restamp the notebook"
    )
    assert execution.get("command") == expected["command"], (
        f"{relative} records the command {execution.get('command')!r} and now sits at a path "
        f"whose command is {expected['command']!r}; restamp the notebook"
    )
    assert execution.get("gated") == expected["gated"], (
        f"{relative} changed after its execution stamp was written. Both digests here are "
        f"computed from the notebook alone, so this gate detects internal edits rather than "
        f"proving which process produced them. Run the command arguments {expected['command']}"
    )


@pytest.mark.parametrize(
    "path",
    NOTEBOOKS,
    ids=lambda path: path.relative_to(ROOT).as_posix(),
)
def test_every_notebook_records_its_repository_context(path: Path) -> None:
    """The recorded half fingerprints the run's repository context.

    Asserted present and well formed, and deliberately not asserted equal.  An equality gate
    over the shipped source tree and the dependency lock fails the default handoff gate on any
    one-character library edit, and the only repair is a networked re-execution that refits
    every estimator.  ``tests/studies/evidence/manifest.py`` takes the same position for a study
    manifest, and ``docs/development/method-benchmarking.md`` states the rule: re-execution is
    what keeps an artifact honest, and a hash comparison is not re-execution.

    These three digests fingerprint the run rather than the current working tree.  A stamp
    rewritten without a re-execution carries them forward unchanged.  Recomputing them would
    attach the current context to outputs that it did not produce.

    ``generator_files`` is the exception, and it is checked against the current definition
    rather than carried.  A digest is only recomputable by whoever still has the formula behind
    it, so a changed file set strands the value it produced: the stamp's first
    ``generator_sha256`` folded one file, the generator became two, and the stored digest then
    matched no checkout in history.  Nothing saw it, because a stranded digest and a live one
    are the same 64 characters.  Comparing the recorded set to :data:`GENERATOR_MODULES` turns
    that silence into an instruction.
    """
    notebook = nbformat.read(path, as_version=4)
    relative = path.relative_to(ROOT).as_posix()
    recorded = notebook.get("metadata", {}).get("cleverly_execution", {}).get("recorded", {})

    assert set(recorded) == set(RECORDED_DIGESTS) | set(RECORDED_IDENTITY), (
        f"{relative} records {sorted(recorded)} and the stamp defines "
        f"{sorted(set(RECORDED_DIGESTS) | set(RECORDED_IDENTITY))}; restamp the notebook"
    )
    malformed = sorted(
        field
        for field, digest in recorded.items()
        if field in RECORDED_DIGESTS and not re.fullmatch(r"[0-9a-f]{64}", str(digest))
    )
    assert not malformed, (
        f"{relative} records {malformed} as something other than a SHA-256 digest, so the "
        f"stamp no longer carries a valid repository-context fingerprint"
    )

    assert recorded["generator_files"] == list(GENERATOR_MODULES), (
        f"{relative} folded {recorded['generator_files']} into its generator digest and this "
        f"checkout defines {list(GENERATOR_MODULES)}. The current schema cannot interpret that "
        f"stored generator digest. Re-execute the notebook rather than carrying the value forward"
    )
    assert str(recorded["cleverly_commit"]) == UNKNOWN or re.fullmatch(
        r"[0-9a-f]{40}", str(recorded["cleverly_commit"])
    ), f"{relative} records a commit that is neither a revision nor {UNKNOWN!r}"
    assert isinstance(recorded["cleverly_version"], str) and recorded["cleverly_version"]
    if recorded["cleverly_commit"] == UNKNOWN:
        assert recorded["cleverly_worktree_clean"] is None
    else:
        assert isinstance(recorded["cleverly_worktree_clean"], bool)


@pytest.mark.parametrize(
    "path",
    sorted(path for path in NOTEBOOKS if "docs/examples" in path.as_posix()),
    ids=lambda path: path.relative_to(ROOT).as_posix(),
)
def test_every_notebook_was_executed_on_the_current_version(path: Path) -> None:
    """A notebook's stored outputs come from the package version this checkout builds.

    Unlike the digests above, the version changes only in a release pull request, which bumps
    ``src/cleverly/_version.py``.  That pull request therefore re-executes every notebook, as
    ``docs/development/releases.md`` lists, and no other pull request is affected.  Without the
    gate, 14 notebooks printed ``cleverly 0.2.4`` four releases later, and a stored output a
    library change had moved went unseen.  The stamp and the ``setup`` cell's printed version
    line must both name the current version.
    """
    import cleverly

    notebook = nbformat.read(path, as_version=4)
    relative = path.relative_to(ROOT).as_posix()
    recorded = notebook.get("metadata", {}).get("cleverly_execution", {}).get("recorded", {})
    remedy = (
        "Re-execute it with scripts/execute_notebook.py (a release pull request re-executes "
        "every notebook; a pull request opened before a release brings in main and re-executes "
        "its notebook)"
    )
    assert recorded.get("cleverly_version") == cleverly.__version__, (
        f"{relative} was executed on cleverly {recorded.get('cleverly_version')} and this "
        f"checkout is {cleverly.__version__}. {remedy}"
    )
    printed = re.findall(
        r"^cleverly (\S+)$",
        "".join(
            stored_cell_text(cell.get("outputs", ()))
            for cell in notebook["cells"]
            if cell.get("id") == "setup"
        ),
        re.MULTILINE,
    )
    assert printed == [cleverly.__version__], (
        f"{relative}'s setup cell prints cleverly {printed} and this checkout is "
        f"{cleverly.__version__}. {remedy}"
    )


def test_the_stamp_splits_into_a_gated_half_and_a_recorded_half() -> None:
    """The two halves are disjoint, and every digest belongs to exactly one of them.

    Without this, a digest moved from ``recorded`` to ``gated`` would keep passing:
    :func:`test_every_notebook_identifies_the_checkout_that_ran_it` would stop seeing it and
    report nothing missing.
    """
    stamp = notebook_execution_stamp(nbformat.read(TWINS_NOTEBOOK, as_version=4), TWINS_NOTEBOOK)

    assert not GATED_DIGESTS & RECORDED_DIGESTS
    assert not GATED_DIGESTS & RECORDED_IDENTITY
    assert not RECORDED_DIGESTS & RECORDED_IDENTITY
    assert set(stamp["gated"]) == set(GATED_DIGESTS)
    assert set(stamp["recorded"]) == set(RECORDED_DIGESTS) | set(RECORDED_IDENTITY)


@pytest.mark.parametrize("stem", sorted(STATIC_ONLY))
def test_every_static_only_notebook_calls_the_current_api(stem: str) -> None:
    """Each ``cleverly`` call of a notebook the fast tier cannot run binds to today's signature.

    The TWINS notebook needs the network, so no offline gate executes it; without this, a
    renamed keyword it passes would surface only at the next re-execution
    (:mod:`tests.notebook_calls` says what resolves).
    """
    failures = unbound_calls(notebook_code(EXAMPLES / f"{stem}.ipynb"))
    assert not failures, f"{stem} makes calls the current API refuses: {failures}"


def test_the_static_binding_refuses_a_renamed_keyword_and_a_missing_name() -> None:
    """The mutation controls: each broken call fails, and the intact one passes.

    They cover a constructor, a module attribute, and methods on a fit result and on its
    ``diagnostics`` attribute, and on what ``sensitivity`` returns.
    """
    setup = (
        "setup",
        "from cleverly import CrossFitting, ModelSpec\nimport cleverly\n"
        "folds = CrossFitting(n_folds=5)\n",
    )
    assert unbound_calls([setup]) == []
    renamed = ("fit", "CrossFitting(n_splits=5)\n")
    assert len(unbound_calls([setup, renamed])) == 1
    missing = ("fit", "cleverly.NoSuchEstimator()\n")
    assert len(unbound_calls([setup, missing])) == 1
    spread = ("fit", "options = {'n_splits': 5}\nCrossFitting(**options)\n")
    assert unbound_calls([setup, spread]) == [], "a spread call cannot be bound and is skipped"

    # A fit result: estimate() returns a union of result classes, named only for type checking.
    fit = (
        "fit",
        "from cleverly import ATE, CausalStudy\nstudy = CausalStudy(protocol, design=design)\n"
        "effect = study.identify(ATE())\nresult = effect.estimate(method=method)\n"
        "result.summary()\nresult.diagnostics.refute(estimand='ate')\n"
        "result.sensitivity.evalue(estimand='ate')\n",
    )
    assert unbound_calls([fit]) == []
    # A union member that accepts the call is enough: CurveDiagnostics.refute takes **kwargs, so
    # refute() cannot fail statically, while truncation_curve() has a fixed signature on both.
    # The sensitivity facade forwards *args and **kwargs, so its own calls are skipped, and the
    # class it returns is checked instead.
    for broken in (
        "result.summary(no_such_option=1)\n",
        "result.diagnostics.truncation_curve(no_such_option=1)\n",
        "result.assess(no_such_option=1)\n",
        "bound = result.sensitivity.evalue(estimand='ate')\nbound.summary(no_such_option=1)\n",
        "result.no_such_method()\n",
    ):
        assert len(unbound_calls([fit, ("later", broken)])) == 1, broken
    rebound = ("later", "result = 3\nresult.summary(no_such_option=1)\n")
    assert unbound_calls([fit, rebound]) == [], "a rebinding forgets the old type"


@pytest.mark.parametrize("stem", sorted(STATIC_ONLY))
def test_every_static_only_notebook_keeps_its_pinned_outputs(stem: str) -> None:
    """A notebook the offline tier cannot execute keeps the stored outputs its readings rely on.

    The assertions live in the notebook's own module, so the author who owns the notebook owns
    them.  They read committed text only.
    """
    callback_module(stem).check_stored()


#: The ``text/plain`` reprs of a figure or an axes object, which carry no values to compare.
#: A matplotlib object repr with its memory address, which moves on every run.
_MEMORY_ADDRESS_REPR = re.compile(r"<matplotlib\..* at 0x")


@pytest.mark.parametrize(
    "path",
    NOTEBOOKS,
    ids=lambda path: path.relative_to(ROOT).as_posix(),
)
def test_every_published_figure_has_a_non_image_companion(path: Path) -> None:
    """An image-only result cannot participate in the deterministic ``--check`` comparison."""
    notebook = nbformat.read(path, as_version=4)
    unsupported = []
    for cell in code_cells(notebook):
        has_image = any(
            mime.startswith("image/")
            for output in cell.get("outputs", ())
            for mime in output.get("data", {})
        )
        if not has_image:
            continue
        has_companion = any(
            str(output.get("text", "")).strip()
            or any(
                not mime.startswith("image/")
                and (mime != "text/plain" or not str(payload).lstrip().startswith(_FIGURE_REPRS))
                for mime, payload in output.get("data", {}).items()
            )
            for output in cell.get("outputs", ())
        )
        if not has_companion:
            unsupported.append(cell["id"])

    assert not unsupported, (
        f"{path.relative_to(ROOT).as_posix()} has image-only cell(s) {unsupported}; publish the "
        "plotted values as text, HTML, or JSON so --check can compare them"
    )


@pytest.mark.parametrize(
    "path",
    NOTEBOOKS,
    ids=lambda path: path.relative_to(ROOT).as_posix(),
)
def test_no_stored_output_prints_a_matplotlib_memory_address(path: Path) -> None:
    """A repr such as ``<matplotlib.lines.Line2D at 0x7f...>`` moves on every run.

    A cell that ends in a bare plot call stores one, and ``--check`` then reports a moved output
    each time. Bind the figure to a name instead.

    Parameters
    ----------
    path : Path
        The notebook to read.
    """
    notebook = nbformat.read(path, as_version=4)
    moving = [
        cell["id"]
        for cell in code_cells(notebook)
        for output in cell.get("outputs", ())
        for payload in output.get("data", {}).values()
        if _MEMORY_ADDRESS_REPR.search(str(payload))
    ]
    assert not moving, (
        f"{path.relative_to(ROOT).as_posix()} stores a matplotlib memory address in cell(s) "
        f"{moving}; bind the figure to a name so the cell does not end in an expression"
    )


def test_a_figure_repr_is_not_a_cells_last_line_and_a_memory_address_is_found() -> None:
    """The callbacks' text skips a figure repr beside an image, and the address test sees one."""
    figure = {"image/png": "", "text/plain": "<Figure size 700x450 with 1 Axes>"}
    assert _output_text({"data": figure}) == ""
    assert _output_text({"data": {"text/plain": "<Figure size 700x450 with 1 Axes>"}})
    assert _MEMORY_ADDRESS_REPR.search("<matplotlib.lines.Line2D at 0x7f3a>")
    assert not _MEMORY_ADDRESS_REPR.search("<Figure size 700x450 with 1 Axes>")


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("import torch", True),
        ("import torch.nn as nn", True),
        ("from torch import nn", True),
        ("import torchvision", False),
        ("from cleverly.learners.torch import TDTransformer", False),
    ],
)
def test_a_block_needs_torch_only_when_it_imports_torch(code: str, expected: bool) -> None:
    """The harness skips such a block without the extra, so the test must not over-reach."""
    assert needs_torch(code) is expected


def _run_document(
    relative: str,
    tmp_path: Path,
    monkeypatch: Any,
    *,
    transform: Callable[[str, str], Any],
    namespace_name: str,
) -> dict[str, Any]:
    """Run one document's prelude and fences, in order, in one returned namespace.

    The scratch directory matters: several examples end by calling ``result.save(...)``, and a
    check that littered the working tree would be its own kind of failure.

    Both gates use this harness. Their callers select disjoint documents and transforms: the
    smoke gate shrinks non-tutorial blocks, while the semantic gate compiles tutorials as written.
    ``namespace_name`` names the namespace each gate builds, so a traceback says which one ran.
    A tutorial has no :data:`PRELUDES` entry and runs with an empty prelude. A block that
    imports PyTorch runs only where the optional extra is installed
    (:func:`tests.documents.needs_torch`); the ``torch``-marked tests run it in CI.
    """
    monkeypatch.chdir(tmp_path)
    document = ROOT / relative
    namespace: dict[str, Any] = {"__name__": namespace_name, "_monkeypatch": monkeypatch}
    exec(compile(PRELUDES.get(relative, ""), f"<prelude for {relative}>", "exec"), namespace)

    torch_installed = importlib.util.find_spec("torch") is not None
    for line, code in python_blocks(document):
        name = f"{relative}:{line}"
        if needs_torch(code) and not torch_installed:
            # The optional extra is absent; the torch-marked tests run this block.
            continue
        try:
            exec(transform(code, name), namespace)
        except Exception as error:  # pragma: no cover - the failure is the message
            pytest.fail(f"{name} raised {type(error).__name__}: {error}")
    return namespace


# ------------------------------------------------------------------- notebook tutorials offline

#: The name a notebook cell's last bare expression is routed through.  Dunder-wrapped so no
#: tutorial can collide with it.
DISPLAY_HOOK = "__cleverly_display__"


def _render(*values: Any) -> None:
    """Build the representations a kernel would publish, and discard them.

    A kernel renders a cell's last expression through ``repr`` and, where the object has one,
    ``_repr_html_``.  A library change that breaks either one breaks the published cell, so the
    offline gate calls both rather than only evaluating the expression.
    """
    for value in values:
        if value is None or isinstance(value, type):
            continue
        repr(value)
        html = getattr(value, "_repr_html_", None)
        if callable(html):
            html()


def displayed(code: str, name: str) -> Any:
    """Compile one notebook cell so its last bare expression is rendered, as a kernel does.

    A cell that is not plain Python raises :class:`SyntaxError` here.  IPython magics and shell
    escapes are the usual cause, and the offline gate has no kernel to run them.
    """
    tree = ast.parse(code, filename=name)
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        last = tree.body[-1]
        hook = ast.Call(func=ast.Name(DISPLAY_HOOK, ast.Load()), args=[last.value], keywords=[])
        tree.body[-1] = ast.copy_location(ast.Expr(hook), last)
    return compile(ast.fix_missing_locations(tree), name, "exec")


def refuse_network(monkeypatch: Any) -> None:
    """Make any non-loopback socket connection raise for the rest of one test.

    Tutorials run in the offline fast tier, and a documentation build renders stored outputs
    without a network.  A tutorial that downloads data passes on a connected laptop and fails
    on a runner that blocks egress, so the gate refuses the connection everywhere.
    """
    original_connect = socket.socket.connect
    original_connect_ex = socket.socket.connect_ex

    def _checked(sock: socket.socket, address: Any) -> None:
        if sock.family not in (socket.AF_INET, socket.AF_INET6):
            return
        host = str(address[0])
        try:
            loopback = ipaddress.ip_address(host.split("%")[0]).is_loopback
        except ValueError:
            loopback = host == "localhost"
        if not loopback:
            raise OSError(f"the tutorial gate runs offline; a tutorial tried to reach {address!r}")

    def connect(sock: socket.socket, address: Any) -> None:
        _checked(sock, address)
        original_connect(sock, address)

    def connect_ex(sock: socket.socket, address: Any) -> int:
        _checked(sock, address)
        return original_connect_ex(sock, address)

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket.socket, "connect_ex", connect_ex)


def _headless_matplotlib(monkeypatch: Any) -> None:
    """Select the non-interactive backend, so ``plt.show()`` cannot open a window and block."""
    monkeypatch.setenv("MPLBACKEND", "Agg")
    if importlib.util.find_spec("matplotlib") is not None:
        import matplotlib

        matplotlib.use("Agg")
        # A kernel's inline backend closes each cell's figures once it displays them, so a
        # notebook never holds more than one cell's figures open there. Running every cell in one
        # namespace keeps them all open until the run ends, and pyplot's warning past 20 open
        # figures is then the harness's artefact, not the notebook's.
        monkeypatch.setitem(matplotlib.rcParams, "figure.max_open_warning", 0)


def _close_figures() -> None:
    """Release every figure a notebook opened, so the next test starts with none."""
    pyplot = sys.modules.get("matplotlib.pyplot")
    if pyplot is not None:
        pyplot.close("all")


def _fresh_kernel_state(monkeypatch: Any) -> None:
    """Reset the display state a kernel starts fresh with, before a notebook runs.

    Notebooks run one after another in a pytest worker, and a ``pd.set_option`` in one would
    otherwise reach the next.  pandas also reads the terminal width when ``display.width`` allows
    it, so ``COLUMNS`` is fixed at a kernel's 80.  ``reset_option`` alone is not enough: pandas
    picks its ``max_columns`` default when it is imported, 0 (fit the terminal) in a terminal
    process and 20 in a kernel, so the kernel's values are set explicitly.
    """
    monkeypatch.setenv("COLUMNS", "80")
    monkeypatch.setenv("LINES", "24")
    if importlib.util.find_spec("pandas") is not None:
        import warnings

        import pandas

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pandas.reset_option("all")
        pandas.set_option("display.max_columns", 20)
        pandas.set_option("display.max_rows", 60)
        pandas.set_option("display.width", 80)
    import numpy

    numpy.set_printoptions(**_NUMPY_PRINT_DEFAULTS)


def _plain_text(value: Any) -> str:
    """The ``text/plain`` a kernel would store for ``value``, through IPython's printer."""
    try:
        from IPython.lib.pretty import pretty
    except ImportError:  # pragma: no cover - IPython ships with the dev extra's ipykernel
        return repr(value)
    return str(pretty(value))


@contextlib.contextmanager
def _one_native_thread() -> Any:
    """Cap OpenMP and BLAS at one thread, as ``scripts/execute_notebook.py`` runs the kernel.

    A learner's floating-point reductions then do not depend on the CI machine's core count, so
    the fresh run can print what the stored run printed.  The callback runs under the same cap,
    because a callback that recomputes a value exactly must reduce in the same order.
    ``threadpool_limits`` caps only the libraries already loaded, so the environment variables
    the kernel gets are also set here, for a native library a cell loads for the first time.
    """
    from threadpoolctl import threadpool_limits

    from scripts.execute_notebook import SINGLE_THREAD_ENVIRONMENT

    saved = {name: os.environ.get(name) for name in SINGLE_THREAD_ENVIRONMENT}
    os.environ.update(SINGLE_THREAD_ENVIRONMENT)
    try:
        with threadpool_limits(limits=1):
            yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _run_notebook(
    relative: str,
    tmp_path: Path,
    monkeypatch: Any,
    *,
    skip: Collection[str] = (),
    printed: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Run a notebook's code cells in order, in one namespace, without a kernel.

    Execution happens in a scratch directory with the Agg backend and the display state a fresh
    kernel has.  The caller caps native threads (:func:`_one_native_thread`).  The namespace carries ``display`` because a kernel
    provides it as a builtin.  A cell in ``skip`` is compiled, so a magic or a syntax error
    still fails, and is not executed.  When ``printed`` is given, it receives, per executed
    cell, the text a kernel would store: what the cell prints and the plain text of each value
    it displays, figures left out (:mod:`tests.notebook_freshness`).
    """
    monkeypatch.chdir(tmp_path)
    _headless_matplotlib(monkeypatch)
    _fresh_kernel_state(monkeypatch)

    def render(*values: Any) -> None:
        _render(*values)
        for value in values:
            if value is None or isinstance(value, type):
                continue
            text = _plain_text(value)
            if not is_figure_repr(text):
                print(text)

    namespace: dict[str, Any] = {
        "__name__": "__doc_semantic_example__",
        DISPLAY_HOOK: render,
        "display": render,
    }
    try:
        for cell_id, code in notebook_code(ROOT / relative):
            name = f"{relative}:{cell_id}"
            try:
                compiled = displayed(code, name)
            except SyntaxError as error:
                pytest.fail(
                    f"{name} is not plain Python ({error}). The offline gate runs cells "
                    "without a kernel, so remove IPython magics and shell escapes"
                )
            if cell_id in skip:
                continue
            buffer = io.StringIO()
            try:
                with contextlib.redirect_stdout(buffer):
                    exec(compiled, namespace)
            except Exception as error:  # pragma: no cover - the failure is the message
                pytest.fail(f"{name} raised {type(error).__name__}: {error}")
            if printed is not None:
                printed[cell_id] = buffer.getvalue()
    finally:
        _close_figures()
    return namespace


def _assert_stored_text_reproduces(path: Path, printed: Mapping[str, str]) -> None:
    """Each executed cell prints what the notebook stores, up to machine noise and one rounding.

    The rule and what it leaves out are in :mod:`tests.notebook_freshness`.  A moved cell means
    the stored output, and the prose that reads it, describe a result the code no longer gives:
    re-execute the notebook (``scripts/execute_notebook.py``), read the difference, and update
    the prose.  Never pin a library to keep an old output.
    """
    notebook = nbformat.read(path, as_version=4)
    stored = {
        cell["id"]: stored_cell_text(cell.get("outputs", ()))
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    }
    module = callback_module(path.stem)
    exempt = getattr(module, "UNREPRODUCED_CELLS", {})
    hardware = getattr(module, "HARDWARE_SENSITIVE_CELLS", {})
    moved, stale = unreproduced(stored, printed, exempt, hardware)
    assert not moved, (
        f"{_tutorial_id(path)}: a fresh run prints different output from the stored one in "
        f"{moved}. Re-execute the notebook with scripts/execute_notebook.py, read the difference, "
        "and update every reading that quotes a moved number"
    )
    assert not stale, (
        f"UNREPRODUCED_CELLS or HARDWARE_SENSITIVE_CELLS in tests/unit/tutorial_semantics/"
        f"{module_name(path.stem)}.py names {stale}, which now reproduce or no longer exist"
    )
    for cell, reason in exempt.items():
        assert str(reason).strip(), f"UNREPRODUCED_CELLS gives no reason for {cell}"
    for cell, reason in hardware.items():
        assert str(reason).strip(), f"HARDWARE_SENSITIVE_CELLS gives no reason for {cell}"


@pytest.mark.parametrize("relative", sorted(PRELUDES), ids=lambda name: name)
def test_every_nonsemantic_example_runs(relative: str, tmp_path: Path, monkeypatch: Any) -> None:
    """Each registered non-tutorial document runs once at the shrunken size."""
    _run_document(
        relative,
        tmp_path,
        monkeypatch,
        transform=shrunk,
        namespace_name="__doc_example__",
    )


@pytest.mark.parametrize("path", TUTORIALS, ids=_tutorial_id)
def test_tutorial_semantics_at_documented_size(
    path: Path, tmp_path: Path, monkeypatch: Any
) -> None:
    """Reviewed seeded tutorials satisfy their claims at the displayed sample size.

    A Markdown tutorial runs its fences and a notebook tutorial runs its code cells.  Both run
    offline, and both hand their namespace to the tutorial's own callback module.  A notebook's
    refit cells are compiled and not executed here, and ``check`` cannot read what they bind:
    :func:`test_tutorial_refits_at_documented_size` runs them.
    """
    relative = _tutorial_id(path)
    refuse_network(monkeypatch)
    with _one_native_thread():
        _semantic_run(path, relative, tmp_path, monkeypatch)


def _semantic_run(path: Path, relative: str, tmp_path: Path, monkeypatch: Any) -> None:
    """The body of :func:`test_tutorial_semantics_at_documented_size`."""
    printed: dict[str, str] = {}
    if path.suffix == ".ipynb":
        namespace: dict[str, Any] = RefitNamespace(
            _run_notebook(relative, tmp_path, monkeypatch, skip=refit_cells(path), printed=printed),
            refit_bound(path),
        )
    else:
        namespace = _run_document(
            relative,
            tmp_path,
            monkeypatch,
            transform=lambda code, name: compile(code, name, "exec"),
            namespace_name="__doc_semantic_example__",
        )
    callback(path.stem)(namespace)
    if path.suffix == ".ipynb":
        _assert_stored_text_reproduces(path, printed)


#: The notebook tutorials with at least one refit cell, which the slow gate executes whole.
REFIT_TUTORIALS = tuple(path for path in TUTORIALS if path.suffix == ".ipynb" and refit_cells(path))


@pytest.mark.slow
@pytest.mark.parametrize("path", REFIT_TUTORIALS, ids=_tutorial_id)
def test_tutorial_refits_at_documented_size(path: Path, tmp_path: Path, monkeypatch: Any) -> None:
    """A notebook runs every cell, refit cells included, and both callbacks hold.

    This is the slow tier (``pytest -m slow``).  It runs what the fast gate skips, in the
    notebook's own order, so the refit cells see the state a reader's kernel gives them.
    """
    relative = _tutorial_id(path)
    refuse_network(monkeypatch)
    printed: dict[str, str] = {}
    with _one_native_thread():
        namespace = _run_notebook(relative, tmp_path, monkeypatch, printed=printed)
        callback(path.stem)(namespace)
        callback_module(path.stem).check_refits(namespace)
    _assert_stored_text_reproduces(path, printed)


def test_a_check_refits_callback_has_refit_cells_to_check() -> None:
    """A module defines ``check_refits`` only for a notebook with a refit cell.

    The other direction is not required: without ``check_refits`` the slow gate still runs every
    cell and ``check``.  A ``check_refits`` with no refit cell is a check that no gate calls.
    """
    with_refits = {path.stem for path in REFIT_TUTORIALS}
    stray = sorted(
        path.stem
        for path in TUTORIALS
        if callable(getattr(callback_module(path.stem), "check_refits", None))
        and path.stem not in with_refits
    )
    assert not stray, f"check_refits(namespace) with no refit cell to check: {stray}"


def test_the_slow_tier_is_deselected_by_default_and_run_by_its_own_job() -> None:
    """The default run skips ``slow``, and the CI ``slow-tests`` job selects it.

    Without the first, the fast command would pay for the refits again.  Without the second, no
    gate would run them at all.
    """
    import tomllib

    options = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["pytest"]
    assert '-m "not slow"' in options["ini_options"]["addopts"]
    assert any(marker.startswith("slow:") for marker in options["ini_options"]["markers"])
    workflow = (ROOT / ".github" / "workflows" / "ci.yml").read_text()
    tests_job = workflow.split("\n  tests:", 1)[1].split("\n  # ", 1)[0]
    slow_job = workflow.split("\n  slow-tests:", 1)[1].split("\n  # ", 1)[0]
    pytest_lines = [line for line in tests_job.splitlines() if "pytest" in line]
    assert pytest_lines and not any(" -m " in line for line in pytest_lines)
    slow_lines = [line for line in slow_job.splitlines() if "pytest" in line]
    assert any(re.search(r" -m slow\b", line) for line in slow_lines)
    # No path filter: the only gate is the one every job has, which skips a draft.
    gates = [line.strip() for line in slow_job.splitlines() if "if:" in line]
    assert gates == ["if: needs.scope.outputs.run == 'true'"], "the slow tier runs on every change"


def test_the_derived_refit_cells_are_the_reviewed_ones() -> None:
    """Pin the derived refit cells of each notebook tutorial.

    Each notebook's callback module declares ``REFIT_CELLS``, so each author edits one file when a
    notebook gains or loses a refit cell.  The pin keeps a classification change visible: a cell
    that silently left the fast gate would otherwise go unnoticed until the slow job ran.  A
    notebook module without the pin fails here rather than defaulting to no refit cells.
    """
    notebooks = [path for path in TUTORIALS if path.suffix == ".ipynb"]
    missing = [
        path.stem for path in notebooks if not hasattr(callback_module(path.stem), "REFIT_CELLS")
    ]
    assert not missing, f"callback modules without REFIT_CELLS: {missing}"
    derived = {path.stem: list(refit_cells(path)) for path in notebooks}
    pinned = {path.stem: list(callback_module(path.stem).REFIT_CELLS) for path in notebooks}
    assert derived == pinned


def test_the_refit_rule_follows_reads_and_ignores_rebinding(tmp_path: Path) -> None:
    """The derived rule marks a reader of a refit name, and not a cell that rebinds the name."""
    sources = (
        "fit = 1\nname = 'a'",
        "checks = fit.refute(n_replicates=20)\nname = 'b'",
        "print(checks)",
        "for name in ('x',):\n    print(name, fit)",
        "name = 'c'\nprint(name)",
        "rows = [row for row in checks]",
        "fit = 2\nprint(fit)",
        "table = {k: v for k, v in fit.items()}",
        "simulated_confounding(fit)",
        "from cleverly.validation import refute as check_it",
        "check_it(fit)",
        "warm = [fit for fit in range(3)]",
        "print(fit)",
        "try:\n    caught = refute(fit)\nexcept ValueError as error:\n    pass",
        "print(error, caught)",
        "class K:\n    caught = 1",
        "print(caught)",
        "[last := item for item in checks]",
        "print(last)",
        "boot = fit.estimate(n_bootstrap=200)",
        "method = Inference(n_bootstrap=99)",
        "print(boot)",
    )
    cells = [nbformat.v4.new_code_cell(source, id=f"c{i}") for i, source in enumerate(sources)]
    path = tmp_path / "probe.ipynb"
    nbformat.write(nbformat.v4.new_notebook(cells=cells), path)
    assert refit_cells(path) == {
        "c1": "calls refute",
        "c2": "reads 'checks' from 'c1'",
        "c5": "reads 'checks' from 'c1'",
        "c8": "calls simulated_confounding",
        "c10": "calls check_it",
        "c13": "calls refute",
        "c14": "reads 'caught' from 'c13', 'error' from 'c13'",
        "c16": "reads 'caught' from 'c13'",
        "c17": "reads 'checks' from 'c1'",
        "c18": "reads 'last' from 'c17'",
        "c19": "passes n_bootstrap=",
        "c20": "passes n_bootstrap=",
        "c21": "reads 'boot' from 'c19'",
    }
    # ``row`` and the second ``fit`` are comprehension variables, local to their comprehension.
    assert set(refit_bound(path)) == {"checks", "rows", "caught", "error", "last", "boot", "method"}
    guarded = RefitNamespace({"checks": None, "fit": 2}, refit_bound(path))
    with pytest.raises(KeyError, match="check_refits"):
        guarded["checks"]
    assert guarded["fit"] == 2


@pytest.mark.parametrize("path", narrated_notebooks(), ids=_tutorial_id)
def test_every_narrated_decimal_matches_a_stored_output(path: Path) -> None:
    """Each decimal a notebook's prose writes is one of its stored outputs, rounded.

    The check covers each tutorial notebook and each :data:`STATIC_ONLY` notebook, because it
    needs no execution.

    The execution stamp ties the stored outputs to the code cells.  This ties the prose to the
    stored outputs, so a re-execution that moves a number fails here until the prose follows.
    It reads committed text only, so a platform difference in a fresh run cannot move it.
    """
    markdown = markdown_text(path)
    module = callback_module(path.stem)
    unprinted: dict[str, str] = dict(getattr(module, "UNPRINTED_DECIMALS", {}))
    derived = getattr(module, "DERIVED_DECIMALS", {})
    exempt = {**unprinted, **dict.fromkeys(derived, "derived")}
    missing = narration_mismatches(markdown, stored_text(path), exempt)
    assert not missing, (
        f"{_tutorial_id(path)} narrates {missing}, and no stored output prints a value that "
        "rounds to it. Print the number the prose reads, correct the prose, or give the reason "
        f"in UNPRINTED_DECIMALS in tests/unit/tutorial_semantics/{module_name(path.stem)}.py"
    )
    page, _ = split_unprinted(unprinted)
    stale = sorted(page - set(narrated_decimals(markdown)))
    assert not stale, f"UNPRINTED_DECIMALS names {stale}, which the prose no longer writes"
    for literal, reason in unprinted.items():
        assert reason.strip(), f"UNPRINTED_DECIMALS gives no reason for {literal}"


@pytest.mark.parametrize("path", narrated_notebooks(), ids=_tutorial_id)
def test_every_narrated_decimal_reads_an_output_in_its_own_section(path: Path) -> None:
    """Each decimal a reading writes is printed by a code cell of its own section.

    :func:`test_every_narrated_decimal_matches_a_stored_output` accepts a decimal that any
    stored output prints, so a reading that quotes 0.090 passed against an unrelated 0.090
    printed three sections away while its own cell printed 0.088.  Here a reading may quote only
    the code cells of its innermost section and the cells directly in the sections around it
    (:func:`~tests.unit.tutorial_semantics.narration_scopes`).  The opening and the conclusion
    summarize the page and read every cell.  A reading that really quotes another section names
    that cell, literal by literal, in its callback module's ``NARRATION_SOURCES``.
    """
    module = callback_module(path.stem)
    missing, stale = scoped_narration_mismatches(
        path,
        getattr(module, "UNPRINTED_DECIMALS", {}),
        getattr(module, "NARRATION_SOURCES", {}),
        getattr(module, "DERIVED_DECIMALS", {}),
    )
    where = f"tests/unit/tutorial_semantics/{module_name(path.stem)}.py"
    assert not missing, (
        f"{_tutorial_id(path)} narrates {missing}, and no code cell in the reading's section "
        "prints a value that rounds to it. Correct the reading, move it next to the output it "
        f"reads, or name the code cell that prints it in NARRATION_SOURCES in {where}"
    )
    assert not stale, f"{where} has stale or failing entries: {stale}"


def test_the_section_scope_refuses_a_number_printed_only_in_another_section(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """PL-S3's shape fails, a declared cross-reference passes, and an undeclared one still fails.

    A summary cell reads the main path only: a number it quotes from a lesson under "Go deeper"
    fails until ``NARRATION_SOURCES`` declares it.

    Each kind of stale ``NARRATION_SOURCES`` entry is reported, a cell-scoped
    ``UNPRINTED_DECIMALS`` key exempts its own cell only, and a ``DERIVED_DECIMALS`` entry fails
    once its source number moves.
    """
    import tests.unit.tutorial_semantics as semantics

    def code(cell_id: str, text: str) -> dict[str, Any]:
        return {
            "cell_type": "code",
            "id": cell_id,
            "source": "",
            "outputs": [{"output_type": "stream", "name": "stdout", "text": text}],
        }

    def markdown(cell_id: str, text: str) -> dict[str, Any]:
        return {"cell_type": "markdown", "id": cell_id, "source": text}

    notebook = {
        "cells": [
            markdown("title", "# Page\n\nThe answer is 0.163."),
            markdown("h-one", "## First\n"),
            code("policy", "policy value 0.090\n"),
            code("estimate", "estimate 0.163\n"),
            markdown("interpret", "## Conclusion\n\nThe effect is 0.163."),
            markdown("h-deeper", "## Go deeper\n\n### Bounds\n"),
            code("gamma", "lower limit 0.088\nupper 2.337\n"),
            markdown("gamma-reading", "The limit stays above zero, at 0.090, up to 2.3."),
        ]
    }
    path = tmp_path / "page.ipynb"
    path.write_text(json.dumps(notebook), encoding="utf-8")
    monkeypatch.setattr(semantics, "_notebook", lambda _: notebook)

    missing, stale = scoped_narration_mismatches(path)
    assert missing == ["gamma-reading: 0.090"], "a number printed only in another section fails"
    assert not stale

    declared = {"gamma-reading": {"0.090": "policy"}}
    assert scoped_narration_mismatches(path, declared=declared) == ([], [])

    notebook["cells"][7]["source"] = "At 0.090 and 0.163, up to 2.3."
    missing, _ = scoped_narration_mismatches(path, declared=declared)
    assert missing == ["gamma-reading: 0.163"], "a second, undeclared literal still fails"

    notebook["cells"][7]["source"] = "The limit stays above zero, at 0.088, up to 2.3."
    for entry in (
        {"gamma-reading": {"0.090": "policy"}},  # the literal is gone from the cell
        {"gamma-reading": {"0.088": "gamma"}},  # the source is already in scope
        {"gamma-reading": {"0.088": "policy"}},  # in scope anyway, so the entry is not used
        {"no-such-cell": {"0.088": "gamma"}},  # the markdown cell is gone
    ):
        _, stale = scoped_narration_mismatches(path, declared=entry)
        assert stale, entry
    notebook["cells"][7]["source"] = "The policy value is 0.091."
    _, stale = scoped_narration_mismatches(path, declared={"gamma-reading": {"0.091": "policy"}})
    assert stale, "the named cell does not print the literal"

    # A cell-scoped exemption covers its own cell only, and goes stale when the cell drops it.
    notebook["cells"][7]["source"] = "The limit is 0.088; a band of 0.7 to 1.3 is usual."
    notebook["cells"][1]["source"] = "## First\n\nThe CI starts at 0.7."
    missing, stale = scoped_narration_mismatches(
        path, unprinted={"gamma-reading: 0.7": "band", "1.3": "band"}
    )
    assert missing == ["h-one: 0.7"] and not stale, "another cell's 0.7 is still checked"
    notebook["cells"][1]["source"] = "## First\n"
    _, stale = scoped_narration_mismatches(path, unprinted={"h-one: 0.7": "gone"})
    assert stale, "a cell-scoped key whose cell no longer writes the literal is stale"

    # A derived literal holds only while its source prints the number it is derived from.
    notebook["cells"][7]["source"] = "The limit is 0.088, about 8.8% and a size of 2.3."
    derived = {"gamma-reading: 8.8": ("gamma", "0.088", "percent")}
    assert scoped_narration_mismatches(path, derived=derived) == ([], [])
    notebook["cells"][6]["outputs"][0]["text"] = "lower limit 0.091\nupper 2.337\n"
    missing, stale = scoped_narration_mismatches(path, derived=derived)
    assert "gamma-reading: 8.8" in missing and stale, "a moved source number fails"
    notebook["cells"][6]["outputs"][0]["text"] = "lower limit 0.088\nupper 2.337\n"
    wrong = {"gamma-reading: 8.8": ("gamma", "0.088", "magnitude")}
    assert scoped_narration_mismatches(path, derived=wrong)[1], "a derivation that does not round"

    # A summary cell reads only the main path, so a lesson's number needs a declaration.
    notebook["cells"][7]["source"] = "The limit stays above zero, at 0.088, up to 2.3."
    notebook["cells"][4]["source"] = "## Conclusion\n\nThe effect is 0.163 and the bound 0.088."
    missing, _ = scoped_narration_mismatches(path)
    assert missing == ["interpret: 0.088"], "a summary quoting a lesson fails undeclared"
    assert scoped_narration_mismatches(path, declared={"interpret": {"0.088": "gamma"}}) == ([], [])


@pytest.mark.parametrize("path", narrated_notebooks(), ids=_tutorial_id)
def test_every_notebook_passes_the_gated_reader_measures(path: Path) -> None:
    """Each example notebook keeps its main path within budget and passes the other gated measures.

    The main path is everything before the "Go deeper" heading, outside dropdowns and code; the
    budget is 2,000 words, or 2,600 for the four pages that carry two or three analyses
    (``scripts/render_for_reader_review.py``, the one home of the rule).  A page over budget is
    trimmed, and a new check or analysis goes after "Go deeper"
    (``docs/development/writing-for-readers.md``).  Because the gate trusts the heading, the
    page must have exactly one level-two "Go deeper" heading, after its ``interpret`` cell.
    """
    from scripts.render_for_reader_review import BUDGETS, DEFAULT_BUDGET, measure, read_cells

    cells = read_cells(path)
    report = measure(cells, BUDGETS.get(path.stem, DEFAULT_BUDGET))
    assert not report.failures, (
        f"{_tutorial_id(path)} fails {report.failures}: {report.main_words} main-path words of "
        f"{report.budget}, repeated bold openers {report.repeated_openers}, step numbers "
        f"{report.step_numbers}. Trim the main path, or move a check or analysis after Go deeper"
    )
    deeper = [
        (index, line)
        for index, cell in enumerate(cells)
        if cell.cell_type == "markdown"
        for line in cell.source.splitlines()
        if GO_DEEPER.match(line)
    ]
    assert len(deeper) == 1 and deeper[0][1].startswith("## "), (
        f"{_tutorial_id(path)} has Go deeper headings {[line for _, line in deeper]}; the page "
        "outline asks for exactly one, at level two"
    )
    interpret = [index for index, cell in enumerate(cells) if cell.cell_id == "interpret"]
    assert interpret and deeper[0][0] > interpret[0], (
        f"{_tutorial_id(path)} puts Go deeper before its interpret cell, which would end the "
        "main path before the conclusion"
    )


def test_the_narration_check_reads_precision_and_refuses_a_moved_number() -> None:
    """The narration gate accepts a rounded value and refuses one a re-execution moved.

    Without the refusal, a helper that accepted everything would pass every notebook.
    """
    outputs = "estimate: -0.2634\nchange: +0.110\nCI=(-0.417, 0.417)\n"
    assert not narration_mismatches("The estimate is about -0.26. The bound is 0.42.", outputs)
    assert not narration_mismatches("The estimate is about \N{MINUS SIGN}0.26.", outputs)
    assert not narration_mismatches("The change is +0.11.", outputs)
    assert narration_mismatches("The estimate is about 0.26.", outputs) == ["0.26"]
    assert narration_mismatches("The change is -0.11.", outputs) == ["-0.11"]
    assert narration_mismatches("The estimate is about 0.25.", outputs) == ["0.25"]
    assert narration_mismatches("The estimate is -0.263.", outputs) == []
    assert narration_mismatches("The estimate is -0.264.", outputs) == ["-0.264"]
    prose = "Use `alpha=0.07`, R 4.5.2, and [a](https://example.org/v1.23/)."
    assert narrated_decimals(prose) == []
    assert not narration_mismatches("A law value 0.73.", outputs, {"0.73": "a law parameter"})


def test_the_narration_check_reads_scientific_notation_at_its_precision() -> None:
    """A scientific literal matches an output that prints it at that precision, in either form.

    The tolerance is half a unit in the mantissa's last place, scaled by the exponent.  A rounded
    fixed-point output such as ``0.0005`` does not show ``5.0875e-04``, so the check refuses it.
    """
    outputs = "epsilon: 5.114e-04\nscore: 0.0005\nshift 0.0004227\ncoarse 4.2e-03\n"
    assert narrated_decimals("The step is 5.114e-04 and 1.23E-04.") == ["5.114e-04", "1.23E-04"]
    assert narration_mismatches("The step is 1.23e-04.", outputs) == ["1.23e-04"]
    assert not narration_mismatches("The step is 5.114e-04.", outputs)
    assert not narration_mismatches("The step is 5.114e-04.", "epsilon 0.0005114")
    assert not narration_mismatches("The step is \N{MINUS SIGN}5.114e-04.", "eps -5.114e-04")
    assert narration_mismatches("The step is 5.114e-04.", "eps -5.114e-04") == ["5.114e-04"]
    assert narration_mismatches("The score is 5.0875e-04.", outputs) == ["5.0875e-04"]
    assert narration_mismatches("The score is 2.9606e-19.", "score 0.0000") == ["2.9606e-19"]
    assert not narration_mismatches("The shift is 4.227e-04.", outputs)
    assert narration_mismatches("The shift is 4.228e-04.", outputs) == ["4.228e-04"]
    assert narration_mismatches("The level is 4.20e-03.", outputs) == ["4.20e-03"]
    assert not narration_mismatches("The level is 4.2e-03.", outputs)
    assert narrated_decimals("Set `tol=1.5e-08` as in [a](https://e.org/2.1e-3).") == []
    unprinted = {"5.0875e-04": "removed later"}
    assert not narration_mismatches("The score is 5.0875e-04.", outputs, unprinted)


def test_the_shared_callback_helpers_refuse_what_they_must(tmp_path: Path) -> None:
    """Each helper every callback leans on fails on the case a callback relies on it to catch.

    A ``covers`` that returned ``True``, a ``changed_fields`` that returned an empty set, or a
    protocol check that read no output would pass every callback that uses it.
    """
    from dataclasses import replace
    from types import SimpleNamespace

    from cleverly.datasets import navigation_protocol

    estimate = SimpleNamespace(ci=(1.0, 2.0))
    assert covers(estimate, 1.0) and covers(estimate, 2.0) and covers((1.0, 2.0), 1.5)
    assert not covers(estimate, 2.5) and not covers((1.0, 2.0), 0.5)

    program = navigation_protocol()
    assert changed_fields(program, program) == set()
    moved = replace(program, horizon="60 days after discharge", interference_unit="Navigator team")
    assert changed_fields(moved, program) == {"horizon", "interference_unit"}

    notebook = tmp_path / "protocol.ipynb"
    notebook.write_text(
        '{"cells": [{"cell_type": "code", "id": "protocol", "source": "", "outputs": '
        f'[{{"output_type": "stream", "name": "stdout", "text": "{program.fingerprint}"}}]}}]}}',
        encoding="utf-8",
    )
    carried = SimpleNamespace(provenance=SimpleNamespace(protocol_fingerprint=program.fingerprint))
    assert assert_protocol_recorded(notebook, "protocol", program, carried) == program.fingerprint
    with pytest.raises(AssertionError, match="prints neither the protocol fingerprint"):
        assert_protocol_recorded(notebook, "protocol", moved)
    # A cell that prints every field passes without the fingerprint, and one that drops a
    # field fails.
    fields = "\\n".join(moved.summary_lines()).replace('"', '\\"')
    printed = tmp_path / "fields.ipynb"
    printed.write_text(
        '{"cells": [{"cell_type": "code", "id": "protocol", "source": "", "outputs": '
        f'[{{"output_type": "stream", "name": "stdout", "text": "{fields}"}}]}}]}}',
        encoding="utf-8",
    )
    assert assert_protocol_recorded(printed, "protocol", moved) == moved.fingerprint
    with pytest.raises(AssertionError, match=r"nor .Ward."):
        assert_protocol_recorded(printed, "protocol", replace(moved, interference_unit="Ward"))
    stale = SimpleNamespace(provenance=SimpleNamespace(protocol_fingerprint=moved.fingerprint))
    with pytest.raises(AssertionError):
        assert_protocol_recorded(notebook, "protocol", program, carried, stale)


def test_the_offline_gate_renders_the_last_expression_and_refuses_the_network(
    monkeypatch: Any,
) -> None:
    """Both notebook-harness guards fail when their target behaviour appears."""

    class Broken:
        def _repr_html_(self) -> str:
            raise RuntimeError("the HTML representation broke")

    namespace: dict[str, Any] = {DISPLAY_HOOK: _render, "Broken": Broken}
    # A class is not rendered, and an assignment has no last expression to render.
    exec(displayed("value = Broken()\nBroken", "<witness>"), namespace)
    with pytest.raises(RuntimeError, match="HTML representation"):
        exec(displayed("value = Broken()\nvalue", "<witness>"), namespace)
    with pytest.raises(SyntaxError):
        displayed("%matplotlib inline\n", "<witness>")

    refuse_network(monkeypatch)
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        with pytest.raises(OSError, match="runs offline"):
            probe.connect(("192.0.2.1", 80))
    finally:
        probe.close()
