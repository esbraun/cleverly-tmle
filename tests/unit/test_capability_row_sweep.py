"""Every kind of fit answers every row that a request resolves as available.

RM23 found capability rows that read ``available`` while their call refused. A combined
report then ran the row and published "the operation declined this request", or raised
and returned no report. Each defect was a kind of fit that no test had asked the row
about. This module asks every row about every kind in
:data:`tests.unit._capability_sweep_support.KINDS`, with every cost paid and every
argument a row waits on supplied.

A sweep that refuses nothing would pass on a row refused by mistake, so each kind names
the rows that must answer. A sweep that sees nothing would pass on every defect, so each
mutation in :data:`~tests.unit._capability_sweep_support.MUTATIONS` restores one pre-RM23
answer and must make the sweep fail on exactly the kinds it names, with a problem that
matches its signature.
"""

from __future__ import annotations

import re
from typing import Any

import pytest

from cleverly import _assessment_cache as cache_module
from cleverly.assessment import replayability
from tests.unit._capability_sweep_support import (
    KINDS,
    MUTATIONS,
    SEAMS,
    STUDY_TWINS,
    problems,
    ran,
    sweep,
    sweep_arguments,
)
from tests.unit._container_arrays_support import containers_of, writable_arrays

#: The kinds whose result keeps no data container.
HOLD_NO_DATA = frozenset({"dose_response", "exposure_ranking_no_fits"})


@pytest.mark.parametrize("kind", list(KINDS))
# The subject is capability routing: the sweep's small fits sit below the X151-F5 arm floors, whose
# label withholds the marginal bounds row that each kind must run.
@pytest.mark.usefixtures("without_sparse_arm_label")
def test_every_row_a_request_resolves_available_answers_it(
    kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = KINDS[kind].build()
    arguments = sweep_arguments(result, KINDS[kind].arguments)
    # The assessment cache's budget rules, checked on every kind at no extra fit cost
    # (tests/unit/test_assessment_cache_budget.py): with no budget nothing is sized, and no
    # answer the eviction rule allows made a nondeterminism mark in its own computation.
    sized: list[Any] = []
    marked: list[tuple[str, frozenset[str]]] = []
    classify = cache_module._classify
    measure = cache_module._payload_nbytes

    def record(result: Any, operation: str, args: Any, kwargs: Any, **options: Any) -> bool:
        allowed = options["evictable"]
        if allowed is None:
            allowed = cache_module._may_evict(result, operation, args, kwargs)
        if allowed and options["marks"]:
            marked.append((operation, frozenset(options["marks"])))
        return classify(result, operation, args, kwargs, **options)

    monkeypatch.setattr(cache_module, "_classify", record)
    monkeypatch.setattr(
        cache_module, "_payload_nbytes", lambda value: sized.append(value) or measure(value)
    )
    assert problems(result, arguments) == []
    assert marked == []
    assert sized == []
    # No array of the study's data takes a write, whatever kind of fit holds it (X346).
    assert bool(containers_of(result)) is (kind not in HOLD_NO_DATA)
    assert writable_arrays(result) == []
    # The nonzero witness: the rows this kind must run did run.
    answered = ran(result, arguments)
    assert KINDS[kind].must_run <= answered
    if result.assessment_family == "point":
        # A fit passed the refit preflight, and a reconfigured kind is one it refuses.
        assert replayability(result).refit_nuisances is KINDS[kind].refits


@pytest.mark.parametrize(("kind", "twin"), list(STUDY_TWINS.items()))
def test_a_study_kind_answers_the_rows_its_engine_twin_answers(kind: str, twin: str) -> None:
    """X123: an option declared on the method object reaches the same result as the engine's."""
    assert KINDS[kind].must_run == KINDS[twin].must_run
    answered = {}
    for name in (kind, twin):
        result = KINDS[name].build()
        answered[name] = ran(result, sweep_arguments(result, KINDS[name].arguments))
    assert answered[kind] == answered[twin]


def test_each_build_is_a_fresh_copy_of_one_fit() -> None:
    """The tests share each kind's fit, and never a report or a facade another one filled."""
    first, second = KINDS["ordinary"].build(), KINDS["ordinary"].build()
    assert first is not second
    assert first.estimator is second.estimator and first.data is second.data
    first.diagnostics.run_all()
    assert first.assessment_cache
    assert second.assessment_cache == {}
    assert "diagnostics" not in vars(second)


@pytest.mark.parametrize(
    ("kind", "inner"),
    [
        ("curve_projection", lambda result: [result.fit]),
        ("curve_ep", lambda result: [result.fit.nuisance_fit]),
        ("exposure_ranking", lambda result: list(result.kept_fits.values())),
    ],
)
def test_each_build_copies_the_fits_a_facade_reads(kind: str, inner: Any) -> None:
    """A curve's producing fit and a run's candidate fits hold the caches their facades fill.

    Each build copies them, so a report one test filled on an inner fit cannot answer for
    another build: the copies start with empty caches and no memoized facade. A kept
    ranking fit rebuilds its design on each read, so its copies share the data's arrays
    rather than the data object.
    """
    first, second = KINDS[kind].build(), KINDS[kind].build()
    first.diagnostics.support()
    assert all(fit.assessment_cache for fit in inner(first))
    for old, new in zip(inner(first), inner(second), strict=True):
        assert old is not new
        if kind == "exposure_ranking":
            assert old.data.treatment is new.data.treatment
        else:
            assert old.data is new.data
        assert new.assessment_cache == {}
        assert "diagnostics" not in vars(new)


class _Recorder:
    """A stand-in for ``pytest.MonkeyPatch`` that records each target and patches nothing."""

    def __init__(self) -> None:
        self.targets: set[tuple[Any, str]] = set()

    def setattr(self, owner: Any, name: str, value: Any) -> None:
        self.targets.add((owner, name))

    def delattr(self, owner: Any, name: str) -> None:
        self.targets.add((owner, name))


class TestEachMutationRestoresAMismatch:
    """Each mutation makes the sweep fail on exactly the kinds it names."""

    @pytest.mark.parametrize("name", list(MUTATIONS))
    def test_each_mutation_names_its_kinds_and_patches_a_seam(self, name: str) -> None:
        """A mutation outside the seams would test code the fixes did not add."""
        mutation = MUTATIONS[name]
        assert mutation.fails_on <= set(KINDS), mutation.describe
        if name != "M0":
            assert mutation.fails_on, mutation.describe
            assert mutation.signature, mutation.describe
        recorder = _Recorder()
        mutation.apply(recorder)  # type: ignore[arg-type]
        assert recorder.targets, mutation.describe
        assert recorder.targets <= set(SEAMS), mutation.describe

    # The cached fits were built with the X151-F5 floors lifted, so their replays must be too.
    @pytest.mark.usefixtures("without_sparse_arm_label")
    @pytest.mark.parametrize("kind", list(KINDS))
    @pytest.mark.parametrize("name", list(MUTATIONS))
    def test_the_sweep_fails_on_exactly_the_named_kinds(
        self, name: str, kind: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mutation = MUTATIONS[name]
        # Built before the mutation, so the fit runs unmutated. The copy has an empty
        # report cache and no memoized facade, so no answer computed before the mutation
        # can hide it.
        result = KINDS[kind].build()
        mutation.apply(monkeypatch)
        found = sweep(result, KINDS[kind].arguments)
        if kind in mutation.fails_on:
            # The failure is the mutated component's, and not a stale seam's.
            signed = [problem for problem in found if re.search(mutation.signature, problem)]
            assert signed, (mutation.describe, found)
        else:
            assert found == [], mutation.describe


def test_a_floor_fit_bounds_the_ate_and_refuses_an_arm_mean() -> None:
    """X54 B1: at the in-sample TMLE floor the marginal row answers the measured ATE and reads
    ``unavailable`` for an arm mean under ``few_cluster_estimand_plugin``, as its call does."""
    result = KINDS["floor_mixed_tmle"].build()
    assert result["ey1"].inference == "few_cluster_estimand_plugin"
    for estimand, runs in (("ate", True), ("ey1", False)):
        arguments = sweep_arguments(result)
        arguments["marginal_bounds"] = {"estimand": estimand}
        assert problems(result, arguments) == []
        assert ("marginal_bounds" in ran(result, arguments)) is runs
        row = result.sensitivity._capability_for_arguments(
            "marginal_bounds", {"estimand": estimand}
        )
        assert row.available is runs
        if not runs:
            assert row.refusal is not None and row.refusal.roadmap == "F28"


@pytest.mark.parametrize("kind", list(KINDS))
def test_shown_interval_has_reading(kind: str) -> None:
    from cleverly._inference_status import STATUS_RECORDS
    from tests.caution_homes import HOMES

    result = KINDS[kind].build()
    estimates = getattr(result, "estimates", {})
    for e in estimates.values() if hasattr(estimates, "values") else ():
        raw = getattr(e, "inference", None)
        if raw not in STATUS_RECORDS or STATUS_RECORDS[raw].interval != "shown":
            continue
        code = HOMES[raw]
        assert any(c.code == code for c in e.cautions) or any(
            code in text and "not checked" in text for text in e.assumptions
        ), (kind, e.name, raw)
        if kind == "dose_response":
            # The outcome is yes/no, whose few events a tail count would misread.
            assert not any(c.code == "heavy_tail" for c in e.cautions)
        if kind == "riesz:direct-ate":
            text = " ".join(str(result.summary()).split())
            assert text.count("Overlap could not be checked.") == 1
            assert sum("poor_overlap not checked" in text for text in e.assumptions) == 1
