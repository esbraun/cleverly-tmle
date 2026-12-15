"""Regression tests for the diagnostics-core audit findings X178-F2, F4, F5 and F6.

F2: the derived E-value of a guarded DR-TMLE or an AdaptiveIPTW fit refits a reduced
regression, so its row is a refit, deferred by the default combined run and pinned in the cache. F4: a validation report
retrieves a check's report by name. F5: a coverage study's failure note counts failures out of
the declared draws. F6: a checkpoint file records its version and refuses a stranger payload.
"""

from __future__ import annotations

import pickle
import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

import cleverly
from cleverly.datasets import make_binary_outcome, nonlinear_dgp
from cleverly.estimators import TMLE
from cleverly.exceptions import VersionMismatchWarning
from cleverly.learners import _fitting
from cleverly.validation import CoverageStudy, DirectoryCheckpoint
from tests.unit._capability_sweep_support import (
    fit_ctmle_derivative,
    fit_drtmle,
    fit_iptw_known,
)


def _quiet(build: Callable[[], Any]) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return build()


@contextmanager
def _counted_fits(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[int]]:
    """Count the nuisance learner fits made inside the block."""
    count = [0]
    original = _fitting.note_learner_fit

    def counting() -> None:
        count[0] += 1
        original()

    monkeypatch.setattr(_fitting, "note_learner_fit", counting)
    try:
        yield count
    finally:
        monkeypatch.setattr(_fitting, "note_learner_fit", original)


def _tmle_binary() -> Any:
    frame, _ = make_binary_outcome(n=240, seed=11)
    return (
        TMLE(
            outcome_learner=LogisticRegression(max_iter=1000),
            treatment_learner=LogisticRegression(max_iter=1000),
            cross_fit=False,
            estimands=("ate",),
            random_state=0,
        )
        .fit(frame, outcome="Y", treatment="A")
        .single()
    )


#: Fits whose E-value reads a derived risk ratio, with whether that ratio refits a learner.
#: Guarded DR-TMLE refits its reduced regressions; AdaptiveIPTW refits the reduced regression
#: of the outcome on the propensity in each targeting round; TMLE and C-TMLE retarget only.
#: The estimand names a request that reaches the derived branch: the AdaptiveIPTW fit also
#: reports a risk ratio, which its default request reads directly.
_DERIVED: dict[str, tuple[Callable[[], Any], bool, str | None]] = {
    "drtmle": (fit_drtmle, True, None),
    "adaptive_iptw": (fit_iptw_known, True, "ate"),
    "tmle": (_tmle_binary, False, None),
    "ctmle_derivative": (fit_ctmle_derivative, False, None),
}


@pytest.fixture(scope="module")
def fits() -> dict[str, Any]:
    return {name: _quiet(build) for name, (build, _, _) in _DERIVED.items()}


@pytest.fixture(scope="module")
def drtmle(fits: dict[str, Any]) -> Any:
    return fits["drtmle"]


@pytest.mark.parametrize("kind", list(_DERIVED))
def test_an_evalue_row_is_a_refit_exactly_when_its_ratio_fits_a_learner(
    kind: str, fits: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    result, estimand = fits[kind], _DERIVED[kind][2]
    row = result.sensitivity._capability_for_arguments("evalue", {"estimand": estimand})
    result.assessment_cache.clear()
    with _counted_fits(monkeypatch) as count:
        value = _quiet(lambda: result.sensitivity.evalue(estimand))
    assert (count[0] > 0) is _DERIVED[kind][1]
    if _DERIVED[kind][1]:
        assert (row.execution, row.cost) == ("refit", "expensive")
        assert "was refit" in value.note or "were refit" in value.note
        pinned = {e.operation: e.evictable for e in result.assessment_cache.info()}
        assert pinned.get("sensitivity.evalue") is False
        assert pinned.get("sensitivity.derived_risk_ratio") is False
    else:
        assert row.execution in ("summarize", "retarget") and row.cost == "cheap"


@pytest.mark.parametrize("kind", ["drtmle", "adaptive_iptw"])
def test_the_default_run_defers_a_refitting_evalue_and_fits_nothing(
    kind: str, fits: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    result, estimand = fits[kind], _DERIVED[kind][2]
    arguments = {} if estimand is None else {"evalue": {"estimand": estimand}}
    result.assessment_cache.clear()
    with _counted_fits(monkeypatch) as count:
        report = _quiet(lambda: result.assess(arguments=arguments))
    # The witness that the count reaches the derived ratio is the test above.
    assert count[0] == 0
    item = report.sensitivity["evalue"]
    assert item.status.value == "deferred"
    assert any("include_refits=True" in step for step in item.next_steps)


def test_a_validation_report_retrieves_a_check_by_name(drtmle: Any) -> None:
    report = _quiet(drtmle.validate)
    ran = report.reports()
    assert ran
    name = next(iter(ran))
    assert report.report(name) is ran[name]
    with pytest.raises(KeyError):
        report.report("no such check")


class _Flaky(LinearRegression):
    """Fails on the draws whose first outcome exceeds 0.5."""

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> _Flaky:
        if np.asarray(y)[0] > 0.5:
            raise np.linalg.LinAlgError("planted failure")
        return super().fit(X, y, sample_weight=sample_weight)


def _study(learner: type = LinearRegression, **options: Any) -> CoverageStudy:
    return CoverageStudy(
        dgp=nonlinear_dgp(),
        estimator=lambda: TMLE(
            outcome_learner=learner(),
            treatment_learner=LogisticRegression(max_iter=1000),
            cross_fit=False,
        ),
        n=200,
        estimands=("ate",),
        seed=0,
        **options,
    )


def test_the_failure_note_counts_out_of_the_declared_draws() -> None:
    result = _quiet(lambda: _study(_Flaky, n_replicates=12).run())
    assert 0 < result.n_failed < 12
    assert result.n_replicates + result.n_failed == 12
    assert f"{result.n_failed} of 12" in str(result.summary())


def test_a_checkpoint_records_its_version_and_warns_once(tmp_path: Any) -> None:
    _quiet(lambda: _study(n_replicates=3, checkpoint=DirectoryCheckpoint(tmp_path)).run())
    paths = sorted(tmp_path.glob("replication-*.pkl"))
    assert len(paths) == 3
    for path in paths:
        stored = pickle.loads(path.read_bytes())
        assert stored["cleverly_version"] == cleverly.__version__
        stored["cleverly_version"] = "0.0.0"
        path.write_bytes(pickle.dumps(stored))
    checkpoint = DirectoryCheckpoint(tmp_path)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        loaded = [checkpoint.load(index) for index in range(3)]
    assert [type(w.message) for w in caught] == [VersionMismatchWarning]
    assert all(outcome for outcome in loaded)


def test_a_study_resumes_from_another_versions_checkpoint_with_one_warning(
    tmp_path: Any,
) -> None:
    first = _quiet(lambda: _study(n_replicates=3, checkpoint=DirectoryCheckpoint(tmp_path)).run())
    for path in tmp_path.glob("replication-*.pkl"):
        stored = pickle.loads(path.read_bytes())
        stored["cleverly_version"] = "0.0.0"
        path.write_bytes(pickle.dumps(stored))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        resumed = _study(n_replicates=3, checkpoint=DirectoryCheckpoint(tmp_path)).run()
    assert sum(isinstance(w.message, VersionMismatchWarning) for w in caught) == 1
    assert resumed.replications == first.replications


def test_a_checkpoint_refuses_a_stranger_payload(tmp_path: Any) -> None:
    (tmp_path / "replication-000000000.pkl").write_bytes(pickle.dumps({"not": "an outcome"}))
    with pytest.raises(ValueError, match="not a replication outcome"):
        DirectoryCheckpoint(tmp_path).load(0)


@pytest.mark.parametrize("kind", ["drtmle", "known_score", "iptw_known"])
def test_every_filed_answer_copies_without_duplicating_the_fit(kind: str) -> None:
    """X178-F7: each answer a full battery files can be handed out as a copy, and the copy
    shares the fit's own objects (fitted learners, data, results) rather than duplicating them."""
    from cleverly._assessment_cache import _detached, _is_stop, _unpack_cached
    from tests.unit.test_assessment_cache_budget import KINDS, _fill

    result = _quiet(KINDS[kind].build)
    _fill(result)
    assert result.assessment_cache
    for key, stored in list(result.assessment_cache.items()):
        value = _unpack_cached(stored)
        copy = _detached(value)
        assert pickle.dumps(copy) == pickle.dumps(value), key
        if hasattr(value, "__dict__") and not _is_stop(value):
            for name, part in vars(value).items():
                if _is_stop(part):
                    assert getattr(copy, name) is part, (key, name)
