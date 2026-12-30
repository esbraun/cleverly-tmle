"""Shared fixtures and helpers.

The fast tier keeps runtime down with small explicit parametric SuperLearners wherever
the test is about estimator machinery rather than flexible learning.
"""

from __future__ import annotations

import contextlib
import inspect
import json
import os
import platform
import re
import sys
import time
import zlib
from collections.abc import Callable, Iterator, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import cleverly
from cleverly.estimators import CTMLE, TMLE
from cleverly.estimators.ctmle import CTMLEStrategy
from cleverly.learners import SuperLearner
from tests import ci_timings, few_folds, memory_budget, tiers
from tests.studies.fold_floor import few_folds_allowed

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _close_figures() -> Iterator[None]:
    """Close every pyplot figure a test leaves open.

    pyplot keeps a figure until it is closed, and an executed docstring or document example
    rarely closes its own. Left open, they build up across one xdist worker until matplotlib's
    more-than-20-figures warning fires, which the warning filter turns into a failure of
    whichever later test happens to open the next figure.
    """
    yield
    pyplot = sys.modules.get("matplotlib.pyplot")
    if pyplot is not None:
        pyplot.close("all")


@pytest.fixture(autouse=True)
def _reset_fit_counters() -> None:
    """Start every test with the class-level fit counters of the refusal tests at zero.

    ``NeverFit.calls`` and ``Counting.calls`` count fits across every clone, so they live on the
    class and outlive a test. A test that resets them in a helper called inside the refused call,
    such as ``effect(...).estimate(**never())``, never reaches the reset when the refusal fires
    earlier, at ``identify``. It then read the count a previous test on the same xdist worker
    left, and failed only when that test had fitted one.
    """
    support = sys.modules.get("tests.unit._natural_course_support")
    if support is not None:
        support.NeverFit.calls = 0
        support.Counting.calls = 0


@pytest.fixture(autouse=True, scope="module")
def _few_folds(request: pytest.FixtureRequest) -> Iterator[None]:
    """Let the modules of ``tests/few-fold-modules.txt`` fit one split of two to four folds."""
    if few_folds.allowed(request.path):
        with few_folds_allowed():
            yield
    else:
        yield


@pytest.fixture(autouse=True)
def _empty_support_classifications() -> None:
    """Start every test with no stored support classification (``_support.classify_key``).

    The store lives for the process, so without this a test's result could depend on which
    tests ran before it on the same xdist worker.
    """
    from cleverly import _support

    _support._CLASSIFIED.clear()


def _check_source_matches_checkout() -> None:
    """Refuse to run these tests against a *different* checkout's ``src/cleverly``.

    One editable install is shared by every ``git worktree`` of this repository, and it
    points at whichever tree it was installed from.  So ``pytest`` run inside a worktree
    collects that worktree's tests and imports the *other* tree's source, and the run is
    a verdict on neither branch.  It does not look like a configuration error: it looks
    like twenty ordinary failures, because tests that arrived with a branch are asserting
    against a package that does not have it yet.  That is what happened -- a docs-only
    change appeared to break ``LongitudinalData.from_frame``, and the traceback's
    ``..\\..\\..\\..\\Documents\\Projects`` prefix was the only tell.

    Failing here rather than in a test is deliberate.  The mismatch invalidates the whole
    run, so there is nothing a ``-k`` or ``-m`` selection should be able to leave behind.

    An installed (non-source) copy is left alone.  Only a sibling checkout is refused,
    which is the mistake with no other symptom.
    """
    imported = Path(cleverly.__file__).resolve().parent
    if imported == (ROOT / "src" / "cleverly").resolve():
        return
    if imported.parent.name != "src":
        return  # a wheel or a plain install, deliberately not a checkout
    raise pytest.UsageError(
        f"tests here belong to {ROOT}, but `import cleverly` resolves to {imported}. "
        f"The editable install points at another checkout of this repository, so this "
        f"run would report that tree's behaviour under this tree's tests. Either "
        f'reinstall from here (`uv pip install -e ".[dev]"`) or pin the import for '
        f'one run (`PYTHONPATH="{ROOT / "src"}"`).'
    )


def pytest_configure(config: pytest.Config) -> None:
    _check_source_matches_checkout()
    config.pluginmanager.register(_GroupSuffix(), "cleverly-xdist-group-suffix")
    timings = os.environ.get(ci_timings.TIMINGS_ENV, "").strip()
    if timings:
        config.pluginmanager.register(TimingRecorder(Path(timings)), "cleverly-ci-timings")
    # Registered last, so its hook wraps the timing one: a heavy test's wait for the memory lock
    # is not counted as the test's own time.
    config.pluginmanager.register(
        memory_budget.Recorder(os.environ.get(memory_budget.ENV)), "cleverly-memory-budget"
    )


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter) -> None:
    """Say so when the checkout is lean: some evidence tests then read less than CI does."""
    from tests.studies.evidence.checkout import omitted

    try:
        missing = omitted(ROOT / "tests" / "canonical")
    except RuntimeError as error:
        terminalreporter.write_line(str(error))
        return
    if missing:
        terminalreporter.write_sep("=", "lean checkout", yellow=True)
        terminalreporter.write_line(
            f"{len(missing)} committed study files are not on disk, such as {missing[0]}. "
            "A failure that comes from one is not a defect, and a pass of a test that reads "
            "study artifacts is not a verdict. To bring one study back: "
            "git sparse-checkout add 'tests/canonical/<study>/**'"
        )


class _GroupSuffix:
    """Give each ``xdist_group`` test the ``@group`` id that ``--dist loadgroup`` schedules by.

    pytest-xdist marks a grouped test by writing ``<id>@<group>`` to ``item._nodeid``. pytest 9.2
    reads the id from ``item._id``, so that write no longer reached the id: every test was
    scheduled alone, a study's evidence checks spread over every worker, and each worker read
    the study's rows and recomputed its summary at once. This hook runs after xdist's and
    writes the suffix where the installed pytest reads it, the same id xdist means to give.
    """

    @pytest.hookimpl(trylast=True)
    def pytest_collection_modifyitems(
        self, config: pytest.Config, items: list[pytest.Item]
    ) -> None:
        """Suffix every grouped test that has no group in its id yet (workers only)."""
        if not getattr(config.option, "loadgroup", False):
            return
        for item in items:
            names = {
                str(mark.args[0] if mark.args else mark.kwargs.get("name", "default"))
                for mark in item.iter_markers("xdist_group")
            }
            nodeid = item.nodeid
            if not names or nodeid.rfind("@") > nodeid.rfind("]"):
                continue
            suffixed = f"{nodeid}@{'_'.join(sorted(names))}"
            if hasattr(item, "_id"):
                from _pytest.nodeid import coerce_node_id

                item._id = coerce_node_id(suffixed)
            else:
                item._nodeid = suffixed


def pytest_ignore_collect(collection_path: Path, config: pytest.Config) -> bool | None:
    """Leave the other tier's test modules unimported (``CLEVERLY_TEST_TIER``).

    ``_keep_this_tier`` would deselect their tests after collection. Importing them first cost
    every worker of a shard their modules and data for the whole run.
    """
    tier = os.environ.get(tiers.TIER_ENV, "").strip()
    if tier not in tiers.TIERS or not re.fullmatch(r"test_.*\.py", collection_path.name):
        return None
    return True if tiers.tier_of(collection_path) != tier else None


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Run one study's evidence checks together, on one xdist worker.

    The evidence module reads and summarizes the same immutable artifacts in several tests,
    and it holds the frames of one study at a time. So this hook does two things:

    - It marks each study's tests with one ``xdist_group``. ``tryfirst`` matters: xdist reads
      the marker in its own hook of this name, and without it xdist ran first and saw no mark.
    - It sorts the module's tests by study, keeping their order otherwise, so that a serial
      run also meets each study once.

    Grouping changes scheduling and not correctness.
    """
    positions = [i for i, item in enumerate(items) if item.path.name == "test_method_evidence.py"]

    def slug(item: pytest.Item) -> str:
        callspec = getattr(item, "callspec", None)
        study = callspec.params.get("study") if callspec is not None else None
        return "" if study is None else str(study.slug)

    ordered = sorted((items[i] for i in positions), key=slug)
    for position, item in zip(positions, ordered, strict=True):
        items[position] = item
        if slug(item):
            item.add_marker(pytest.mark.xdist_group(slug(item)))
    _keep_budgeted_studies(config, items)
    _keep_this_tier(config, items)
    _keep_this_shard(config, items)


def _study_slug(item: pytest.Item) -> str | None:
    """The slug of the study a test is a case of, from its ``study`` or ``slug`` parameter."""
    callspec = getattr(item, "callspec", None)
    if callspec is None:
        return None
    study = callspec.params.get("study")
    return str(study.slug) if study is not None else callspec.params.get("slug")


def pytest_runtest_teardown(item: pytest.Item, nextitem: pytest.Item | None) -> None:
    """Free a study's frames once its last evidence check on this worker has ended.

    ``test_method_evidence.py`` keeps the frames of one study between its checks. Kept until the
    next study's, the largest study's 2 GB stayed in the worker through every other module's tests.
    """
    if item.path.name != "test_method_evidence.py":
        return
    if nextitem is None or nextitem.path != item.path or _study_slug(nextitem) != _study_slug(item):
        item.module.forget_the_study()  # type: ignore[attr-defined]


def _keep_budgeted_studies(config: pytest.Config, items: list[pytest.Item]) -> None:
    """In the all-cells run, deselect the ``verification`` tests of an unbudgeted study.

    The ``verification`` CI job sets ``CLEVERLY_VERIFY_ALL_CELLS=1`` and recomputes the studies
    the fast tier subsets (:mod:`tests.studies.evidence.verification`).  The fast tier already
    recomputes every other study whole, so the job runs the budgeted studies' tests alone.
    """
    from tests.studies.evidence import verification

    if os.environ.get(verification.ALL_CELLS_ENV) != "1":
        return

    dropped = [
        item
        for item in items
        if item.get_closest_marker("verification") is not None
        and _study_slug(item) not in verification.VERIFICATION_BUDGETS
    ]
    if dropped:
        config.hook.pytest_deselected(items=dropped)
        items[:] = [item for item in items if item not in set(dropped)]


def _keep_this_tier(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Deselect the tests of the other tier (``CLEVERLY_TEST_TIER``, ``tests.tiers``)."""
    tier = os.environ.get(tiers.TIER_ENV, "").strip()
    if not tier:
        return
    if tier not in tiers.TIERS:
        raise ValueError(f"{tiers.TIER_ENV}={tier!r} is none of {tiers.TIERS}")
    kept = [item for item in items if tiers.tier_of(item.path) == tier]
    if len(kept) < len(items):
        config.hook.pytest_deselected(items=[i for i in items if tiers.tier_of(i.path) != tier])
        items[:] = kept


# CI splits one pytest run across runners: `CLEVERLY_TEST_SHARD=i/N` keeps the i-th of N shards. A
# shard is a set of scheduling units: an `xdist_group` stays whole (the group exists to put its
# tests on one worker) and an ungrouped test is a unit of its own. The units are balanced by the
# seconds each took on CI (`tests/ci-durations.json`, `tests.ci_timings.balance`), longest first
# onto the lightest shard, so the N shards run every test once and finish at about the same
# time. Without the table a unit goes to the shard its CRC-32 names.
SHARD_ENV = "CLEVERLY_TEST_SHARD"


def shard_of(unit: str, count: int) -> int:
    """The 1-based shard that runs ``unit`` out of ``count`` when there is no timing table."""
    return zlib.crc32(unit.encode()) % count + 1


def parse_shard(value: str | None = None) -> tuple[int, int] | None:
    """Read ``i/N`` from ``value`` (default: the environment), or None when unset."""
    text = (os.environ.get(SHARD_ENV, "") if value is None else value).strip()
    if not text:
        return None
    try:
        index, count = (int(part) for part in text.split("/"))
    except ValueError as error:
        raise ValueError(f"{SHARD_ENV}={text!r} is not of the form i/N") from error
    if not 1 <= index <= count:
        raise ValueError(f"{SHARD_ENV}={text!r} names no shard of {count}")
    return index, count


def scheduling_unit(item: pytest.Item) -> str:
    """The unit a shard keeps whole: the test's ``xdist_group``, else the test itself."""
    marker = item.get_closest_marker("xdist_group")
    group = None if marker is None else (marker.args or [marker.kwargs.get("name")])[0]
    if group is not None:
        return str(group)
    nodeid = item.nodeid
    # Under `--dist loadgroup` an id may carry its group's `@` suffix; the unit is the bare id.
    return nodeid if nodeid.rfind("@") < nodeid.rfind("]") else nodeid.rsplit("@", 1)[0]


def _keep_this_shard(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Deselect the tests that another CI shard runs (``CLEVERLY_TEST_SHARD=i/N``)."""
    shard = parse_shard()
    if shard is None:
        return
    index, count = shard
    units = [scheduling_unit(item) for item in items]
    table = ci_timings.load_table()
    if table is None:
        assignment = {unit: shard_of(unit, count) for unit in units}
    else:
        assignment = ci_timings.balance(units, count, *table)
    timings = os.environ.get(ci_timings.TIMINGS_ENV, "").strip()
    if timings:
        tier = os.environ.get(tiers.TIER_ENV, "").strip() or "all"
        ci_timings.write_assignment(Path(timings), f"tests-{tier}", f"{index}/{count}", units)
    kept: list[pytest.Item] = []
    dropped: list[pytest.Item] = []
    for item, unit in zip(items, units, strict=True):
        (kept if assignment[unit] == index else dropped).append(item)
    if dropped:
        config.hook.pytest_deselected(items=dropped)
        items[:] = kept


class TimingRecorder:
    """Time each test's whole protocol, setup and teardown included, and sum it by unit.

    Registered when ``CLEVERLY_TEST_TIMINGS`` names a directory (``tests.ci_timings``). Each
    process writes one file there, ``<shard>-<worker>-<pid>.json``, holding ``python``,
    ``shard`` and ``units``: seconds per :func:`scheduling_unit`. A module- or session-scoped
    fixture's setup counts toward the test that first needed it, which is where a shard pays
    for it too.
    """

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.seconds: dict[str, float] = {}

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_protocol(self, item: pytest.Item) -> Iterator[None]:
        """Add the time this test took to its unit."""
        start = time.perf_counter()
        yield
        unit = scheduling_unit(item)
        self.seconds[unit] = self.seconds.get(unit, 0.0) + time.perf_counter() - start

    def pytest_sessionfinish(self, session: pytest.Session) -> None:
        """Write this process's file, if it ran anything."""
        if not self.seconds:
            return
        workerinput: dict[str, Any] = getattr(session.config, "workerinput", {})
        worker = str(workerinput.get("workerid", "main"))
        shard = os.environ.get(SHARD_ENV, "") or os.environ.get("PROPERTY_DIFFERENTIAL_PART", "")
        self.directory.mkdir(parents=True, exist_ok=True)
        name = f"{shard.replace('/', 'of') or 'all'}-{worker}-{os.getpid()}.json"
        payload = {
            "python": platform.python_version(),
            "shard": shard,
            "tier": os.environ.get(tiers.TIER_ENV, "").strip() or "all",
            "units": {unit: round(seconds, 3) for unit, seconds in sorted(self.seconds.items())},
        }
        (self.directory / name).write_text(json.dumps(payload, indent=0), encoding="utf-8")


class _AdaptiveMean(BaseEstimator):
    """The old parametric fallback candidate, expressed as one estimator object."""

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> _AdaptiveMean:
        self.model_ = (
            DummyClassifier(strategy="prior")
            if np.unique(np.asarray(y)).size <= 2
            else DummyRegressor(strategy="mean")
        )
        self.model_.fit(X, y, sample_weight=sample_weight)
        return self

    def predict(self, X: Any) -> Any:
        return self.model_.predict(X)

    def predict_proba(self, X: Any) -> Any:
        return self.model_.predict_proba(X)


class _AdaptiveGLM(BaseEstimator):
    """Linear or effectively unpenalized logistic regression, selected from ``y``."""

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> _AdaptiveGLM:
        if np.unique(np.asarray(y)).size <= 2:
            self.model_ = Pipeline(
                [
                    ("scale", StandardScaler()),
                    ("model", LogisticRegression(C=1e6, max_iter=1000)),
                ]
            )
            fit_kwargs = {} if sample_weight is None else {"model__sample_weight": sample_weight}
            self.model_.fit(X, y, **fit_kwargs)
        else:
            self.model_ = LinearRegression().fit(X, y, sample_weight=sample_weight)
        return self

    def predict(self, X: Any) -> Any:
        return self.model_.predict(X)

    def predict_proba(self, X: Any) -> Any:
        return self.model_.predict_proba(X)


#: Estimator settings for the fast tier: parametric nuisances, few folds, seeded.
#:
#: The outcome ensemble names ``meta_learner="nnls"``. Draw-specific readings across the fast
#: tier (a draw where a bound binds, a measured margin) were taken with that combination rule
#: on continuous outcomes, before ``"auto"`` moved to ``"cc_ls"`` for regression. The fixture
#: is a test learner, not a subject: ``tests/unit/test_super_learner_refit_and_simplex.py``
#: tests the meta-learners themselves.
FAST_KWARGS: dict[str, Any] = {
    "outcome_learner": SuperLearner(
        library=[
            ("mean", _AdaptiveMean()),
            ("glm", _AdaptiveGLM()),
        ],
        task=None,
        meta_learner="nnls",
        n_folds=3,
        clip=(0.0, 1.0),
        random_state=None,
    ),
    "treatment_learner": SuperLearner(
        library=[
            ("mean", DummyClassifier(strategy="prior")),
            (
                "glm",
                Pipeline(
                    [
                        ("scale", StandardScaler()),
                        ("model", LogisticRegression(C=1e6, max_iter=1000)),
                    ]
                ),
            ),
        ],
        task="classification",
        n_folds=3,
        clip=(0.0, 1.0),
        random_state=None,
    ),
    "n_folds": 5,
    "learner_folds": 3,
    "random_state": 0,
    "simultaneous": False,
}


#: Fit every nuisance on all the rows. The setting a test reaches for when its subject is
#: not cross-fitting: a refutation, a sensitivity analysis, a diagnostic, a serialization
#: round trip. A cross-fitted fit of a continuous outcome needs a declared ``q_bounds``,
#: and the Gaussian laws here have unbounded support, so a test that neither declares one
#: nor turns cross-fitting off is refused before its first learner.
IN_SAMPLE: dict[str, Any] = {"cross_fit": False}

#: The known support of the bounded laws below, for a fit that *is* about cross-fitting.
#: Pass it only with a bounded or binary outcome: :meth:`cleverly.estimators.TMLE._scaler`
#: refuses ``q_bounds`` on a binary outcome, and declaring a finite support for a Gaussian
#: law would state something the law does not satisfy.
BOUNDED: dict[str, Any] = {"q_bounds": (0.0, 1.0)}


def bounded_frame(n: int = 200, seed: int = 0, **kwargs: Any) -> Any:
    """A proportion-outcome law a cross-fitted fit can declare the support of.

    :func:`~cleverly.datasets.make_nonlinear_bounded` draws ``Y`` from a Beta law, so its
    support is ``(0, 1)`` by construction and :data:`BOUNDED` states a fact rather than an
    assumption. Use it where a Gaussian fixture would have been cross-fitted.

    Parameters
    ----------
    n : int, default=200
        Rows to draw.
    seed : int, default=0
        Seed of the draw.
    **kwargs : Any
        Passed to :func:`~cleverly.datasets.make_nonlinear_bounded`.

    Returns
    -------
    tuple
        The frame and its truth mapping, as the generator returns them.
    """
    from cleverly.datasets import make_nonlinear_bounded

    return make_nonlinear_bounded(n=n, seed=seed, **kwargs)


def fast_tmle(**overrides: Any) -> TMLE:
    """A quick, reproducible estimator for tests.

    :data:`FAST_KWARGS` sets no ``cross_fit`` key, so a fit takes :class:`cleverly.TMLE`'s
    own default of ``True`` at the ``n_folds=5`` declared above. A caller whose subject is
    not cross-fitting passes ``**IN_SAMPLE``, and one whose subject is it passes a bounded
    or binary law. Deciding the switch here would put every caller's subject on one line
    neither of them wrote.
    """
    return TMLE(**{**FAST_KWARGS, **overrides})


def linear_in_sample(**overrides: Any) -> dict[str, Any]:
    """Explicit linear learners, fitted on every row, with no simultaneous bands.

    The block a test passes when its subject is what a fit *reports* rather than how it
    learns: a refusal, a renamed column, a round trip. Each call builds a fresh pair of
    learners, so no fit can carry another test's fitted state.
    """
    return {
        "outcome_learner": LinearRegression(),
        "treatment_learner": LogisticRegression(max_iter=1000),
        "cross_fit": False,
        "simultaneous": False,
        "random_state": 0,
        **overrides,
    }


def linear_ctmle(strategy: CTMLEStrategy, **overrides: Any) -> CTMLE:
    """A collaborative estimator on :func:`linear_in_sample`, for the given ``strategy``."""
    return CTMLE(strategy=strategy, **linear_in_sample(**overrides))


def linear_drtmle(**overrides: Any) -> dict[str, Any]:
    """Explicit linear learners for every ``DRTMLE`` nuisance, with no simultaneous bands.

    The fit cross-fits, which is the ``DRTMLE`` default, so a caller names ``n_folds``.
    Each call builds fresh learners.
    """
    return {
        "outcome_learner": LinearRegression(),
        "treatment_learner": LogisticRegression(max_iter=1000),
        "reduced_outcome_learner": LinearRegression(),
        "reduced_mechanism_residual_learner": LinearRegression(),
        "reduced_treatment_learner": LogisticRegression(max_iter=1000),
        "learner_folds": 2,
        "random_state": 0,
        "simultaneous": False,
        **overrides,
    }


#: One configuration per selector path, for a claim that must hold on all five.  Three
#: selection folds keep each search in the fast tier.  The ordered path ranks by a
#: logistic preorder, so a test can pass any covariate set without an explicit ``ordering``.
#: The lasso grid ends above 0, so no small fixture meets a separated unpenalized end, and
#: the learners path declares one candidate, so it selects.
SELECTOR_CONFIGS: dict[str, dict[str, Any]] = {
    "greedy": {"selection_folds": 3},
    "ordered": {"selection_folds": 3, "preorder": "logistic"},
    "discrete": {"selection_folds": 3, "candidates": ((), ("W1",))},
    "lasso": {"selection_folds": 3, "lambdas": (0.1, 0.03, 0.01)},
    "learners": {
        "selection_folds": 3,
        "treatment_candidates": (LogisticRegression(C=0.01, max_iter=1000),),
    },
}


def mean_one_weights(n: int, spread: tuple[float, float] = (0.5, 1.5)) -> Any:
    """``n`` nonconstant observation weights whose mean is exactly one.

    :func:`cleverly.data.validate.check_weights` returns ``w * (n / w.sum())``, so a
    profile whose mean is already one survives the constructor unchanged. That is what a
    weighted fixture wants: the stored mass is the mass the test wrote down, and a test
    that compares a hand computation against the estimator is comparing the same numbers.

    The profile is nonconstant for the opposite reason. A weight factor multiplied by a
    constant one is invisible, so a formula check run on unit weights agrees with a copy
    of the code that never reads the mass. Widening ``spread`` about one keeps the mean and
    increases the margin a mutation control has over its gate.
    """
    low, high = spread
    if not np.isclose(0.5 * (low + high), 1.0):
        raise ValueError(f"spread {spread} is not centred on one")
    return np.linspace(low, high, n)


def unweight(monkeypatch: pytest.MonkeyPatch, cls: type, method: str) -> None:
    """Run one production method against unit weights, unchanged otherwise.

    This is the deliberate-mutation control the fixed-weight compositions rest on. A
    weighted fit whose components silently ignore the row mass reports a number that reads
    like a weighted answer, so each component gets a case that unweights that component
    alone and asserts the result moves.

    ``np.ones_like`` has mean one, so the normalisation
    :func:`cleverly.data.validate.check_weights` applies is a no-op and the only difference
    is the mass the patched method sees.

    The mass reaches a method one of two ways, and the helper reads the signature to tell
    which. A method that takes a ``data`` argument gets a replaced argument. A method that
    reads ``self.data`` gets the attribute swapped for the duration of the call, which is
    what ``_Selector`` needs: :meth:`_Selector.target` reads ``self.data.weights`` twice,
    and a patch that covered one read would leave the other weighted.

    Either way the swap reaches whatever the patched method calls, so a case is a *dynamic
    extent* and not one function body. Two cases nest when one patched method delegates to
    another, and a caller that relies on the cases being disjoint has to say so.
    """
    original = getattr(cls, method)
    signature = inspect.signature(original)

    if "data" in signature.parameters:

        def unweighted(self: Any, *args: Any, **kwargs: Any) -> Any:
            bound = signature.bind(self, *args, **kwargs)
            data = bound.arguments["data"]
            bound.arguments["data"] = replace(data, weights=np.ones_like(data.weights))
            return original(*bound.args, **bound.kwargs)
    else:

        def unweighted(self: Any, *args: Any, **kwargs: Any) -> Any:
            saved = self.data
            self.data = replace(saved, weights=np.ones_like(saved.weights))
            try:
                return original(self, *args, **kwargs)
            finally:
                self.data = saved

    monkeypatch.setattr(cls, method, unweighted)


def assert_scale_normalizes_away(
    build: Callable[[float], Any],
    scales: Sequence[float] = (1.0, 13.0),
) -> list[Any]:
    """Fit the same weighted design at several common weight scales, and say what that shows.

    ``build(scale)`` returns a fitted result whose weight column is ``scale`` times one
    fixed mean-one profile. :func:`cleverly.data.validate.check_weights` divides the column
    by its own mean, so every scale produces the *same stored array* to within floating
    point. The first assertion states that up front rather than leaving a reader to infer
    it: a cell-by-cell comparison of two surfaces built on identical numbers passes for any
    deterministic implementation, weighted or not, so it is not evidence about weighting.

    What the comparison can still show is on the other two assertions. ``weight_spec.scale``
    records the mean of the column as supplied, so the normalisation stays recoverable. And
    every reported estimate agrees across the scales, which fails for an implementation that
    reads the raw column instead of the normalised one.

    Returns the fitted results, in ``scales`` order, so a caller can go on to compare
    whatever the scale is meant to leave alone.
    """
    results = [build(float(scale)) for scale in scales]
    reference = results[0]
    for scale, result in zip(scales, results, strict=True):
        spec = result.data.weight_spec
        assert spec is not None, f"scale {scale} produced a result carrying no weight_spec"
        assert spec.scale == pytest.approx(scale), (
            f"weight_spec.scale is {spec.scale} for a column supplied at {scale}"
        )
        # Stated, not hidden: the stored mass is scale-free, so everything below runs on
        # one set of numbers and cannot separate a weighted fit from an unweighted one.
        np.testing.assert_allclose(
            result.data.weights, reference.data.weights, rtol=0.0, atol=1e-15
        )
        for alias, estimate in result.estimates.items():
            assert estimate.psi == pytest.approx(reference.estimates[alias].psi, abs=1e-12), (
                f"{alias} moved between weight scales {scales[0]} and {scale}; the fit is "
                f"reading the raw weight column rather than the normalised one"
            )
    return results


class OracleTreatment(BaseEstimator):
    """A treatment model that returns the data-generating propensity exactly.

    Used to isolate the estimator from nuisance-estimation error: with the truth
    plugged in, any remaining discrepancy is the estimator's own.
    """

    #: A known mechanism fits nothing, so :func:`cleverly._support.learner_family` reads it as
    #: parametric and a few-cluster fit with it carries no ``adaptive_nuisance``.
    cleverly_learner_family = "parametric"

    def __init__(self, dgp: Any) -> None:
        self.dgp = dgp

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> OracleTreatment:
        self.classes_ = np.array([0.0, 1.0])
        return self

    def predict_proba(self, X: Any) -> Any:
        p = np.clip(np.asarray(self.dgp.propensity(np.asarray(X, dtype=float))), 1e-9, 1 - 1e-9)
        return np.column_stack([1.0 - p, p])


class ConstantProbability(BaseEstimator):
    """A binary classifier that predicts ``P(label = 1) = p`` on every row.

    A test uses it where a fitted model would only come *close* to a known value: a
    mechanism pinned to a known wrong value, or an intermediate density pinned to its
    truth.  Every term the test computes from ``p`` is then exact.
    """

    #: A fixed finite-dimensional fit, or cell means on a discrete design (X129).
    cleverly_learner_family = "donsker"

    def __init__(self, p: float) -> None:
        self.p = p

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> ConstantProbability:
        self.classes_ = np.array([0.0, 1.0])
        return self

    def predict_proba(self, X: Any) -> Any:
        p = np.full(np.asarray(X, dtype=float).shape[0], self.p)
        return np.column_stack([1.0 - p, p])


class OracleOutcome(BaseEstimator):
    """An outcome model returning the true conditional mean given ``[A, W]``.

    Only valid for a binary outcome, where the estimator does not rescale ``Y`` and the
    true conditional mean is directly on the ``[0, 1]`` scale the fluctuation uses.
    """

    #: The law's exact function, not a fit (X129).
    cleverly_learner_family = "known"

    def __init__(self, dgp: Any) -> None:
        self.dgp = dgp

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> OracleOutcome:
        self.classes_ = np.array([0.0, 1.0])
        return self

    def _mean(self, X: Any) -> Any:
        design = np.asarray(X, dtype=float)
        a, w = design[:, 0], design[:, 1:]
        one = np.asarray(self.dgp.outcome_mean(w, 1.0, None), dtype=float)
        zero = np.asarray(self.dgp.outcome_mean(w, 0.0, None), dtype=float)
        return np.clip(np.where(a == 1.0, one, zero), 1e-9, 1.0 - 1e-9)

    def predict_proba(self, X: Any) -> Any:
        p = self._mean(X)
        return np.column_stack([1.0 - p, p])

    def predict(self, X: Any) -> Any:
        return self._mean(X)


class OracleOutcomeContinuous(BaseEstimator):
    """The true conditional mean for a *continuous* outcome, on the scaled scale.

    The estimator maps ``Y`` onto ``[0, 1]`` before fitting ``Qbar``, so an oracle for a
    continuous outcome cannot simply return the structural mean -- it has to apply the same
    affine map, and it does not know the map in advance because the scaler is derived from
    the observed outcome range.  Recovering it by regressing the scaled outcome the
    estimator hands over on the raw structural mean is exact: both are affine images of the
    same quantity, so the fit is a line through the points rather than an approximation.

    :class:`OracleOutcome` is the binary counterpart, where the scaler is the identity and
    none of this is needed.
    """

    #: The law's exact function, not a fit (X129).
    cleverly_learner_family = "known"

    def __init__(self, dgp: Any) -> None:
        self.dgp = dgp

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> OracleOutcomeContinuous:
        design = np.asarray(X, dtype=float)
        raw = self._raw_mean(design)
        keep = np.isfinite(y)
        slope, intercept = np.polyfit(raw[keep], np.asarray(y)[keep], 1)
        self._slope, self._intercept = float(slope), float(intercept)
        return self

    def _raw_mean(self, design: Any) -> Any:
        a, w = design[:, 0], design[:, 1:]
        one = np.asarray(self.dgp.outcome_mean(w, 1.0, None), dtype=float)
        zero = np.asarray(self.dgp.outcome_mean(w, 0.0, None), dtype=float)
        return np.where(a == 1.0, one, zero)

    def predict(self, X: Any) -> Any:
        design = np.asarray(X, dtype=float)
        return np.clip(self._intercept + self._slope * self._raw_mean(design), 1e-9, 1 - 1e-9)


class OracleOutcomeUnit(BaseEstimator):
    """The true conditional mean for an outcome the estimator does not rescale.

    Between :class:`OracleOutcome` and :class:`OracleOutcomeContinuous`, and it exists
    because a *bounded* continuous law sits between the two cases they cover.  A
    proportion has a known support, so a fit declares ``q_bounds=(0, 1)`` and
    :meth:`~cleverly.estimators.TMLE._scaler` builds the identity scaler from it.  The
    structural mean is then already on the scale ``Qbar`` is fitted on, and returning it
    is *exact* -- where :class:`OracleOutcomeContinuous` has to recover an affine map it
    cannot know in advance, and pays one regression's worth of arithmetic for a map that
    is the identity here.

    Two guards, because the class is exact only under two conditions and each fails in a
    way the other cannot see.

    :meth:`fit` refuses a law whose conditional means leave ``(0, 1)``.  That is the
    condition on the *law*: a Gaussian outcome mean of 2.5 is not a unit-interval mean,
    and clipping it would return one law's oracle while the study sampled another.

    The condition on the *fit* is that the scaler is the identity, and a learner cannot
    see the scaler: it is handed the already-scaled outcome, and a scaler derived from the
    observed range maps that outcome into ``[1/12, 11/12]``, which is a subset of the
    values the identity produces.  No input distinguishes them.  A study therefore asserts
    it on the fitted result instead, through
    :func:`tests.studies.bounded_cv_laws.assert_unit_outcome_scaler`.
    """

    #: The law's exact function, not a fit (X129).
    cleverly_learner_family = "known"

    def __init__(self, dgp: Any) -> None:
        self.dgp = dgp

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> OracleOutcomeUnit:
        del y, sample_weight
        means = self._mean(np.asarray(X, dtype=float))
        low, high = float(np.min(means)), float(np.max(means))
        if not (low > 0.0 and high < 1.0):
            raise ValueError(
                f"OracleOutcomeUnit returns the structural mean unchanged, which is the "
                f"fitted quantity only for an outcome the estimator does not rescale. This "
                f"law's conditional mean reaches [{low:.4g}, {high:.4g}], outside the open "
                f"unit interval. Use OracleOutcomeContinuous for an unbounded outcome."
            )
        self.classes_ = np.array([0.0, 1.0])
        return self

    def _mean(self, design: Any) -> Any:
        a, w = design[:, 0], design[:, 1:]
        one = np.asarray(self.dgp.outcome_mean(w, 1.0, None), dtype=float)
        zero = np.asarray(self.dgp.outcome_mean(w, 0.0, None), dtype=float)
        return np.where(a == 1.0, one, zero)

    def predict(self, X: Any) -> Any:
        return self._mean(np.asarray(X, dtype=float))

    def predict_proba(self, X: Any) -> Any:
        p = self.predict(X)
        return np.column_stack([1.0 - p, p])


class OracleMissingness(BaseEstimator):
    """A missingness model returning the true ``P(Delta = 1 | A, W)``.

    Its design matrix is ``[A, W]``, not ``W`` -- the mechanism is allowed to depend on
    treatment, and the estimator predicts it at both arms -- so this follows
    :class:`OracleOutcome`'s convention of reading the arm out of the first column, not
    :class:`OracleTreatment`'s.
    """

    #: The law's exact function, not a fit (X129).
    cleverly_learner_family = "known"

    def __init__(self, dgp: Any) -> None:
        self.dgp = dgp

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> OracleMissingness:
        self.classes_ = np.array([0.0, 1.0])
        return self

    def predict_proba(self, X: Any) -> Any:
        design = np.asarray(X, dtype=float)
        a, w = design[:, 0], design[:, 1:]
        one = np.asarray(self.dgp.missingness(w, 1.0), dtype=float)
        zero = np.asarray(self.dgp.missingness(w, 0.0), dtype=float)
        p = np.clip(np.where(a == 1.0, one, zero), 1e-9, 1.0 - 1e-9)
        return np.column_stack([1.0 - p, p])


class OracleIntermediate(BaseEstimator):
    """An intermediate model returning the true ``P(Z = 1 | A, W)``.

    Fitted on :meth:`~cleverly.data.causal_data.CausalData.treatment_design` -- ``[A, W]``
    -- and predicted at both arms, so it follows :class:`OracleMissingness`'s convention of
    reading the arm out of the first column rather than :class:`OracleTreatment`'s.
    """

    #: The law's exact function, not a fit (X129).
    cleverly_learner_family = "known"

    def __init__(self, dgp: Any) -> None:
        self.dgp = dgp

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> OracleIntermediate:
        self.classes_ = np.array([0.0, 1.0])
        return self

    def predict_proba(self, X: Any) -> Any:
        design = np.asarray(X, dtype=float)
        a, w = design[:, 0], design[:, 1:]
        one = np.asarray(self.dgp.intermediate_mean(w, 1.0), dtype=float)
        zero = np.asarray(self.dgp.intermediate_mean(w, 0.0), dtype=float)
        p = np.clip(np.where(a == 1.0, one, zero), 1e-9, 1.0 - 1e-9)
        return np.column_stack([1.0 - p, p])


class OracleDoseMechanism(BaseEstimator):
    """``P(Delta = 1 | A, W)`` or ``P(Z = 1 | A, W)`` when ``A`` is a *dose*.

    The arm-indexed oracles above read the arm out of the design's first column and then
    ask the law for one arm at a time, because there are only ever two of them.  A modified
    treatment policy assigns a different dose to every unit, so the design's first column is
    a vector of treatments rather than a label -- and the mechanism has to be answered at
    all of them at once.  That is the whole difference, and it is the reason this cannot be
    :class:`OracleMissingness` with a wider ``arms`` tuple.

    ``role`` selects which of the law's accessors to call, so one class serves both
    mechanisms; they have the same signature and differ only in what they mean.
    """

    #: The law's exact function, not a fit (X129).
    cleverly_learner_family = "known"

    def __init__(self, dgp: Any, role: str = "missingness") -> None:
        self.dgp = dgp
        self.role = role

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> OracleDoseMechanism:
        self.classes_ = np.array([0.0, 1.0])
        return self

    def predict_proba(self, X: Any) -> Any:
        design = np.asarray(X, dtype=float)
        dose, w = design[:, 0], design[:, 1:]
        answer = getattr(self.dgp, self.role)
        p = np.clip(np.asarray(answer(w, dose), dtype=float), 1e-9, 1.0 - 1e-9)
        return np.column_stack([1.0 - p, p])


class OracleDoseOutcome(BaseEstimator):
    """``E[Y | A, W]`` -- or ``E[Y | A, Z, W]`` -- when ``A`` is a dose.

    Reads the level out of the design's last column when the fit carries an intermediate,
    exactly as :class:`OracleDirectOutcome` does, and passes ``None`` when it does not --
    which on the crossed shift law is a *different regression* rather than a default, since
    a fit without ``intermediate=`` learns ``Qbar`` with ``Z`` marginalised out.

    ``has_intermediate`` has to be declared rather than inferred: the width of the design
    is not enough to tell an intermediate column from a further covariate.
    """

    #: The law's exact function, not a fit (X129).
    cleverly_learner_family = "known"

    def __init__(self, dgp: Any, has_intermediate: bool = False) -> None:
        self.dgp = dgp
        self.has_intermediate = has_intermediate

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> OracleDoseOutcome:
        self.classes_ = np.array([0.0, 1.0])
        return self

    def _mean(self, X: Any) -> Any:
        design = np.asarray(X, dtype=float)
        dose = design[:, 0]
        if not self.has_intermediate:
            return np.clip(
                np.asarray(self.dgp.outcome_mean(design[:, 1:], dose, None), dtype=float),
                1e-9,
                1.0 - 1e-9,
            )
        w, z = design[:, 1:-1], design[:, -1]
        values = np.empty(design.shape[0], dtype=float)
        for level in (0.0, 1.0):
            rows = z == level
            if not rows.any():
                continue
            values[rows] = np.asarray(
                self.dgp.outcome_mean(w[rows], dose[rows], level), dtype=float
            )
        return np.clip(values, 1e-9, 1.0 - 1e-9)

    def predict_proba(self, X: Any) -> Any:
        p = self._mean(X)
        return np.column_stack([1.0 - p, p])

    def predict(self, X: Any) -> Any:
        return self._mean(X)


class OracleDirectOutcome(BaseEstimator):
    """An outcome model returning the true ``E[Y | A, Z, W]`` for a direct-effect fit.

    A controlled-direct-effect fit trains the outcome model on ``[A, W, Z]`` and predicts
    it at ``[a, W, z]`` for a *fixed* level ``z``, so the design carries the intermediate
    in its last column -- which is why :class:`OracleOutcome`, which reads everything after
    the arm as covariates, cannot be reused here.  Reading ``z`` per row rather than from a
    stored level is deliberate: the same object serves the observed design and both
    counterfactual ones.

    Only valid for a binary outcome, for the reason :class:`OracleOutcome` gives.
    """

    #: The law's exact function, not a fit (X129).
    cleverly_learner_family = "known"

    def __init__(self, dgp: Any) -> None:
        self.dgp = dgp

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> OracleDirectOutcome:
        self.classes_ = np.array([0.0, 1.0])
        return self

    def _mean(self, X: Any) -> Any:
        design = np.asarray(X, dtype=float)
        a, w, z = design[:, 0], design[:, 1:-1], design[:, -1]
        values = np.empty(design.shape[0], dtype=float)
        for arm in (0.0, 1.0):
            for level in (0.0, 1.0):
                rows = (a == arm) & (z == level)
                if not rows.any():
                    continue
                values[rows] = np.asarray(self.dgp.outcome_mean(w[rows], arm, level), dtype=float)
        return np.clip(values, 1e-9, 1.0 - 1e-9)

    def predict_proba(self, X: Any) -> Any:
        p = self._mean(X)
        return np.column_stack([1.0 - p, p])

    def predict(self, X: Any) -> Any:
        return self._mean(X)


def aipw_ate(
    y: Any,
    a: Any,
    propensity: Any,
    q_one: Any,
    q_zero: Any,
    *,
    delta: Any = None,
    missingness: Any = None,
) -> float:
    """The augmented IPW (one-step) ATE, computed independently of the estimator.

    A second implementation of the same estimating equation, written out longhand:
    with the same nuisance inputs, TMLE and AIPW solve the identical efficient score
    equation and must agree up to the second-order difference between a substitution
    estimator and a one-step correction.

    ``delta`` and ``missingness`` extend that cross-check to missing outcomes.  Pass the
    observed-outcome indicator and an ``(n, 2)`` array of ``P(Delta = 1 | A = a, W)``:
    the indicator multiplies the residual term and the arm's observation probability
    joins the propensity in its denominator.  ``y`` is then read only where ``delta`` is
    one, so it may be anything (zero, ``nan``) elsewhere.
    """
    y = np.asarray(y, dtype=float)
    a = np.asarray(a, dtype=float)
    g = np.asarray(propensity, dtype=float)
    q1 = np.asarray(q_one, dtype=float)
    q0 = np.asarray(q_zero, dtype=float)
    if delta is None:
        d, pi0, pi1 = np.ones_like(y), np.ones_like(y), np.ones_like(y)
    else:
        d = np.asarray(delta, dtype=float).reshape(-1)
        pi = np.ones((y.shape[0], 2)) if missingness is None else np.asarray(missingness, float)
        pi0, pi1 = pi[:, 0], pi[:, 1]
    # Read Y only where it exists, so an unobserved NaN cannot propagate through the
    # multiply-by-zero that the Delta factor is.
    residual = np.where(d == 1.0, y, 0.0)
    contribution = (
        q1
        - q0
        + a * d / (g * pi1) * (residual - q1)
        - (1.0 - a) * d / ((1.0 - g) * pi0) * (residual - q0)
    )
    return float(np.mean(contribution))


def binary_means(*args: Any, **kwargs: Any) -> tuple[float, Any, float, Any]:
    """``(psi1, IC1, psi0, IC0)`` from :func:`counterfactual_means`' arm mapping.

    Most of the influence-curve tests are *about* the two-arm contrast -- the Gateaux
    derivative of the ATE, the second-order remainder, the ``IC_ate == IC_ey1 - IC_ey0``
    identity -- and read better naming the two arms than indexing a mapping twice. The
    arm-general shape is exercised directly by the multi-arm tests rather than by making
    every binary test spell it out.
    """
    from cleverly.inference.influence import counterfactual_means

    means = counterfactual_means(*args, **kwargs)
    one, zero = means[1.0], means[0.0]
    return one.psi, one.influence_curve, zero.psi, zero.influence_curve


def binary_mean_parts(*args: Any, **kwargs: Any) -> tuple[Any, Any]:
    """``(parts_one, parts_zero)`` from :func:`counterfactual_mean_parts`' arm mapping."""
    from cleverly.inference.influence import counterfactual_mean_parts

    parts = counterfactual_mean_parts(*args, **kwargs)
    return parts[1.0], parts[0.0]


def assert_estimate_coherent(
    estimate: Any,
    *,
    variance_from_curve: bool = True,
) -> None:
    r"""Everything a :class:`~cleverly.inference.ParameterEstimate` owes itself.

    Six fields of a reported estimate are *derived* -- ``std_error`` from ``variance``,
    ``ci`` and ``pvalue`` from ``psi`` and ``std_error``, ``score`` from the curve -- so
    each of them can be checked against the state the result carries, in the same process,
    with no simulation and no truth to compare to. The evidence rule is recorded in
    ``docs/architecture-invariants.md``. This is the check that settled the
    uncentred-curve question after two revisions had filed it behind
    a cross-language fixture: "recompute the recorded number from the returned state in the
    same process", thirty lines and one fit.  This is that check, written once so that
    every test producing an estimate can spend a line on it.

    What it pins, in the order the mistakes actually happen:

    * **the variance is the variance of the curve that was returned**, times the arm
      leverage multiplier of an estimate that carries one.  Everything
      downstream -- the delta method, the cluster-robust variance, the simultaneous bands,
      the score diagnostic -- reads the curve rather than the variance, so a curve that has
      drifted from its variance makes those four disagree with the reported interval while
      each stays internally consistent.  Pass ``variance_from_curve=False`` for a
      ``targeting_scheme="fold"`` fit, whose variance is
      :func:`~cleverly.inference.cluster.cross_validated_variance` by construction --
      averaged over validation folds rather than taken over the pooled curve -- and for a
      clustered fit, whose cluster assignment the estimate does not carry;
    * **the interval and the p-value agree about the null.**  A Wald interval excludes the
      null exactly when ``p < alpha``, and the two are computed by different code down
      different branches for a ratio, where the interval is built on the log scale and
      exponentiated.  A scale confusion in either shows up here and in almost nothing else;
    * **NaN propagates rather than resolving to a number.**  Where the variance is not
      usable, ``std_error``, both interval endpoints and the p-value are all ``nan`` -- not
      zero, not a placeholder, and not an interval of width zero that reads as a certainty.

    It deliberately does *not* assert that ``score`` is small: whether targeting solved the
    score equation is a claim about the fit, which :mod:`cleverly.validation.score` makes
    with a tolerance, and folding it in here would make a diagnostic into an invariant.
    """
    import math
    import typing

    name = estimate.name
    ic = np.asarray(estimate.influence_curve, dtype=float)
    assert ic.ndim == 1, f"{name}: influence curve has shape {ic.shape}"
    assert ic.shape[0] == estimate.n, (
        f"{name}: curve has {ic.shape[0]} rows for an estimate reporting n={estimate.n}"
    )
    assert 0 < estimate.alpha < 1, f"{name}: alpha={estimate.alpha}"
    # Read off the Literal rather than written down, so a scale added there without a
    # branch below fails here rather than falling silently into the difference case.
    from cleverly.inference.influence import Scale

    assert estimate.scale in typing.get_args(Scale), f"{name}: scale={estimate.scale!r}"
    if estimate.scale == "ratio":
        assert estimate.log_psi is not None, f"{name}: a ratio with no log_psi"

    se = estimate.std_error
    low, high = estimate.ci
    pvalue = estimate.pvalue

    if not math.isfinite(se) or se <= 0.0:
        # The diff-diff rule, and the reason it is one assertion rather than three: an
        # unusable standard error that leaves a finite interval behind reads as a precise
        # answer rather than as a missing one.
        assert math.isnan(low) and math.isnan(high) and math.isnan(pvalue), (
            f"{name}: std_error={se} but ci={(low, high)} and p={pvalue}; "
            f"a non-usable variance has to reach every field it feeds"
        )
        return

    if variance_from_curve:
        from cleverly.inference.cluster import influence_variance

        recomputed = influence_variance(ic)
        # The arm leverage correction (X151-F5) multiplies the curve's variance; a refit
        # route's variance already reads the leverage and takes no multiplier.
        leverage = estimate.leverage
        if leverage is not None and leverage.scales_variance:
            recomputed *= leverage.multiplier
        assert estimate.variance == pytest.approx(recomputed, rel=1e-12), (
            f"{name}: reported variance {estimate.variance!r} is not the variance of the "
            f"curve it returned ({recomputed!r}); everything downstream reads the curve"
        )

    assert low < high, f"{name}: interval {(low, high)} is not ordered"
    centre = math.exp(estimate.log_psi) if estimate.scale == "ratio" else estimate.psi
    assert low <= centre <= high, f"{name}: interval {(low, high)} does not contain {centre}"

    null = 1.0 if estimate.scale == "ratio" else 0.0
    excludes_null = not (low <= null <= high)
    assert excludes_null == (pvalue < estimate.alpha), (
        f"{name}: interval {(low, high)} {'excludes' if excludes_null else 'contains'} the "
        f"null at {null} while p={pvalue} against alpha={estimate.alpha}. The interval and "
        f"the p-value are the same statement twice; on a ratio they are computed down "
        f"different branches, and this is where a scale confusion in either surfaces"
    )
    assert 0.0 <= pvalue <= 1.0, f"{name}: p={pvalue}"


def uncorrected_variance(estimate: Any) -> float:
    """``estimate``'s variance before its arm leverage multiplier (X151-F5).

    The variance its influence curve gives, for a test whose subject is the rule that builds
    that variance. A refit variance (``scales_variance`` false) takes no multiplier and is
    returned as it is.
    """
    leverage = estimate.leverage
    factor = 1.0 if leverage is None or not leverage.scales_variance else leverage.multiplier
    return float(estimate.variance) / float(factor)


@pytest.fixture
def without_sparse_arm_label(monkeypatch: pytest.MonkeyPatch) -> None:
    """Set both arm support floors to zero, for a test whose subject is another label.

    A small test fit often has an arm whose inverse-propensity weights sit on few effective
    rows, and the sparse-arm label (X151-F5) would then mask the label the test reads. The
    leverage correction itself still applies. ``tests/unit/test_arm_leverage.py`` tests the
    floors. A fixture of module scope fits before this one runs, so it does not see the patch.
    """
    from cleverly.estimators import _arm_leverage

    monkeypatch.setattr(_arm_leverage, "ARM_SUPPORT_FLOOR", 0.0)
    monkeypatch.setattr(_arm_leverage, "ARM_SUPPORT_FLOOR_IN_SAMPLE", 0.0)
    monkeypatch.setattr(_arm_leverage, "ATT_ARM_FLOOR", 0.0)


@pytest.fixture(scope="module")
def module_without_sparse_arm_label() -> Iterator[None]:
    """:func:`without_sparse_arm_label` for a whole module, its module-scoped fits included.

    Use it as ``pytestmark = pytest.mark.usefixtures("module_without_sparse_arm_label")`` in a
    module whose shared fits are small and whose subject is another label or status.
    """
    from cleverly.estimators import _arm_leverage

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_arm_leverage, "ARM_SUPPORT_FLOOR", 0.0)
        patch.setattr(_arm_leverage, "ARM_SUPPORT_FLOOR_IN_SAMPLE", 0.0)
        patch.setattr(_arm_leverage, "ATT_ARM_FLOOR", 0.0)
        yield


@pytest.fixture
def without_longitudinal_width(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every regression of a longitudinal fit counts as narrow enough for its rows.

    For a test whose panel is small and whose subject is another part of the label.
    ``test_design_width_longitudinal.py`` holds the width itself, and
    ``test_design_width_studies.py`` checks it on the fits of every study at their own sizes.
    """
    from cleverly import _support

    monkeypatch.setattr(_support, "open_regressions", lambda *_: ())


@pytest.fixture(scope="module")
def module_without_longitudinal_width() -> Iterator[None]:
    """:func:`without_longitudinal_width` for a whole module, its module-scoped fits included."""
    from cleverly import _support

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_support, "open_regressions", lambda *_: ())
        yield


@pytest.fixture(scope="class")
def class_without_sparse_arm_label() -> Iterator[None]:
    """:func:`without_sparse_arm_label` for one class, its class-scoped fits included."""
    from cleverly.estimators import _arm_leverage

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_arm_leverage, "ARM_SUPPORT_FLOOR", 0.0)
        patch.setattr(_arm_leverage, "ARM_SUPPORT_FLOOR_IN_SAMPLE", 0.0)
        patch.setattr(_arm_leverage, "ATT_ARM_FLOOR", 0.0)
        yield


@pytest.fixture
def without_arm_leverage(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fit without the arm leverage correction and the sparse-arm label (X151-F5).

    For a test that pins numbers recorded before X151-F5 to check that another change moves
    none of them. ``TMLE._leveraged`` returns the estimates it is given, so neither the
    multiplier, the degrees-of-freedom cap nor the label applies. ``tests/unit/
    test_arm_leverage.py`` tests the correction. A fixture of module scope fits before this
    one runs, so it does not see the patch.
    """
    from cleverly.estimators.tmle import TMLE

    monkeypatch.setattr(
        TMLE, "_leveraged", lambda self, estimates, *args, **kwargs: dict(estimates)
    )


@pytest.fixture
def without_propensity_calibration(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fit without the calibrated variance propensity (X151-F18).

    For a test that pins the curve at the fitted mechanism: a hand rebuild of the curve, a
    parity with an engine that reads its own mechanism (``CTMLE``, ``RieszTMLE``, a regime or
    the composite route), or numbers recorded before X151-F18. Unlike
    ``calibrate_propensity=False`` it adds no support qualifier, so a supported fit stays
    supported. ``tests/unit/test_propensity_calibration.py`` tests the calibration.
    """
    from cleverly.estimators.tmle import TMLE

    monkeypatch.setattr(TMLE, "_calibrates_variance", False)


@pytest.fixture(scope="module")
def module_without_arm_leverage() -> Iterator[None]:
    """:func:`without_arm_leverage` for a whole module, its module-scoped fits included."""
    from cleverly.estimators.tmle import TMLE

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(TMLE, "_leveraged", lambda self, estimates, *args, **kwargs: dict(estimates))
        yield


@pytest.fixture
def exact_grid_law(monkeypatch: pytest.MonkeyPatch) -> None:
    """Turn off the undeclared-atom refusal (R-b4) for a fit on an exact grid law.

    The exact oracles have finite support, so every grid dose is a recorded point mass and
    R-b4 refuses the fit.  The fixture sets the private seam
    ``cleverly.interventions.policy._ATOM_CHECK`` to ``False``.  The seam gates the refusal
    only: the fit still runs the shipped density, ratio and design code.  No public object
    reaches the seam (``tests/unit/test_mtp_atoms.py``, T-s1).
    """
    import cleverly.interventions.policy as policy_module

    monkeypatch.setattr(policy_module, "_ATOM_CHECK", False)


@pytest.fixture(scope="module")
def exact_grid_law_module() -> Any:
    """:func:`exact_grid_law` for a module-scoped fixture that fits a grid law."""
    import cleverly.interventions.policy as policy_module

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(policy_module, "_ATOM_CHECK", False)
        yield


#: The modules that build a projection's pieces and pass them to the leverage correction.
_CORRECTED_MODULES = (
    "cleverly.inference.influence",
    "cleverly.inference._projection_leverage",
    "cleverly.effect_curves",
)


@pytest.fixture(scope="module")
def first_order_projections() -> Iterator[None]:
    """:func:`_first_order_curves` for every test of a module."""
    with _first_order_curves():
        yield


@pytest.fixture
def first_order_projection() -> Iterator[None]:
    """:func:`_first_order_curves` for one test, which builds its own fit."""
    with _first_order_curves():
        yield


@contextlib.contextmanager
def _first_order_curves() -> Iterator[None]:
    """Projection curves without the leverage correction, summed from the pieces it reads.

    An exact-law check compares a curve with a Gateaux derivative, which is the first-order
    curve.  The correction moves it by a term of order one over the rows.  The curve here is the
    sum of the pieces and not the builder's own array, so a module that uses this fixture also
    checks every sign, mask and map of the pieces.
    """
    from cleverly.inference import _projection_leverage as leverage

    shipped = leverage.correct

    def uncorrected(
        pieces: Any, jacobian: Any, n: int, *, fixed: Any = None, **settings: Any
    ) -> leverage.Corrected:
        design = shipped(pieces, jacobian, n, fixed=fixed, **settings).design
        return leverage.Corrected(leverage.first_order_curve(pieces, jacobian, n, fixed), design)

    with pytest.MonkeyPatch.context() as patch:
        for name in _CORRECTED_MODULES:
            patch.setattr(f"{name}.correct", uncorrected)
        yield
