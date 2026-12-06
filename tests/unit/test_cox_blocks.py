"""The Cox fit takes its information as two matrix products and halves steps on the likelihood.

The information is the Breslow sum over event times of the risk sets' second moments less their
means' outer products. The fit swaps the sums over event times and rows (X139), which is the same
quantity in another summation order, so it agrees with the one-array construction below to
rounding, not byte for byte. The reference is kept here so the comparison does not depend on the
code under test; it builds the ``(n, q, q)`` products and handles delayed entry through the same
risk sets.
"""

from __future__ import annotations

import dataclasses
import tracemalloc
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from cleverly.exceptions import ConvergenceWarning, DataError
from cleverly.survival import CoxHazard, StratifiedNelsonAalen, cox
from cleverly.survival.cox import _at_risk, _risk_sets, _RiskSets

Parts = tuple[float, np.ndarray, np.ndarray]


def _reference_parts(beta: np.ndarray, Z: np.ndarray, sets: _RiskSets) -> Parts:
    """The one-array construction: the ``(n, q, q)`` products in a single running sum."""
    eta = Z @ beta
    shift = float(np.max(eta)) if eta.size else 0.0
    risk = np.exp(eta - shift)
    zs = Z[sets.order]
    rs = risk[sets.order]
    s0 = _at_risk(risk, rs, sets)
    s1 = _at_risk(risk[:, None] * Z, rs[:, None] * zs, sets)
    s2 = _at_risk(
        risk[:, None, None] * Z[:, :, None] * Z[:, None, :],
        rs[:, None, None] * zs[:, :, None] * zs[:, None, :],
        sets,
    )
    zbar = s1 / s0[:, None]
    loglik = float(np.sum(eta[sets.event_sum_rows]) - np.sum(sets.deaths * (np.log(s0) + shift)))
    grad = Z[sets.event_sum_rows].sum(axis=0) - (sets.deaths[:, None] * zbar).sum(axis=0)
    info = (
        sets.deaths[:, None, None] * (s2 / s0[:, None, None] - zbar[:, :, None] * zbar[:, None, :])
    ).sum(axis=0)
    return loglik, grad, info


def _close(got: np.ndarray, want: np.ndarray, rtol: float) -> bool:
    """Agreement relative to the largest entry, the scale the Newton solve reads."""
    scale = max(1.0, float(np.max(np.abs(want)))) if want.size else 1.0
    return bool(np.max(np.abs(got - want), initial=0.0) <= rtol * scale)


def _sample(
    n: int = 600, p: int = 4, seed: int = 20261115, ties: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = np.column_stack([rng.binomial(1, 0.5, n), rng.normal(size=(n, p - 1))])
    T = rng.exponential(1 / (0.1 * np.exp(0.3 * X[:, 1] - 0.4 * X[:, 0])))
    C = rng.exponential(1 / 0.05, n)
    time = np.minimum(T, C)
    if ties:
        time = np.round(time, 1)
    return X, time, (T <= C).astype(float)


def _fit(
    model: CoxHazard,
    X: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
    monkeypatch: pytest.MonkeyPatch,
    parts: Callable[..., Parts] | None = None,
    entry: np.ndarray | None = None,
) -> tuple[CoxHazard, list[tuple[str, str]]]:
    """Fit, with the reference construction in place of both likelihood functions if asked."""
    with monkeypatch.context() as patch:
        if parts is not None:
            patch.setattr(cox, "_loglik_parts", parts)
            patch.setattr(cox, "_loglik", lambda beta, Z, sets: parts(beta, Z, sets)[0])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.fit(X, time, event, entry)
    return model, [(item.category.__name__, str(item.message)) for item in caught]


def _calendar_sample(
    n: int, p: int, seed: int, span: float = 100.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The design, times, events and calendar-time entries of ``_calendar_sets``."""
    rng = np.random.default_rng(seed)
    X = np.column_stack([rng.binomial(1, 0.5, n), rng.normal(size=(n, p - 1))])
    entry = rng.uniform(0.0, span, n)
    window = rng.exponential(1 / np.exp(0.3 * X[:, 1] - 0.4 * X[:, 0]))
    return X, entry + window, (rng.uniform(size=n) < 0.8).astype(float), entry


def _separated() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Failure order is a monotone function of one covariate: its coefficient runs toward
    # infinity. Trials past the resolved range are halved unevaluated, so the fit stops
    # unconverged at the range's edge and reports a monotone partial likelihood.
    rng = np.random.default_rng(0)
    n = 200
    W = rng.normal(size=n)
    X = np.column_stack([rng.binomial(1, 0.5, n), W])
    return X, np.exp(-5.0 * W), np.ones(n)


def _heavy_tailed() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # A Cauchy covariate makes a full Newton step overshoot, so at least one halving trial
    # is rejected and the halving loop runs for real.
    rng = np.random.default_rng(5)
    n = 300
    X = np.column_stack([rng.binomial(1, 0.5, n), rng.standard_cauchy(n)])
    T = rng.exponential(1 / (0.1 * np.exp(0.3 * np.clip(X[:, 1], -3, 3) - 0.4 * X[:, 0])))
    C = rng.exponential(20.0, n)
    return X, np.minimum(T, C), (T <= C).astype(float)


def _singular() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # A duplicated covariate makes the information singular, so the Newton step takes the
    # least-squares route, which reads both triangles.
    X, time, event = _sample(n=300, p=3, seed=7)
    return np.column_stack([X, X[:, 1]]), time, event


def _with_nan_times() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X, time, event = _sample(n=300, p=3, seed=9)
    time = time.copy()
    time[[4, 17]] = np.nan
    return X, time, event


CASES: dict[str, Callable[[], tuple[CoxHazard, tuple[np.ndarray, ...]]]] = {
    "main": lambda: (CoxHazard("main"), _sample()),
    "interaction": lambda: (CoxHazard("interaction"), _sample(p=6)),
    "ties": lambda: (CoxHazard("main"), _sample(ties=True)),
    "penalty": lambda: (CoxHazard("interaction", penalty=1.0), _sample(p=5)),
    "treatment": lambda: (CoxHazard("treatment"), _sample()),
    "nan times": lambda: (CoxHazard("main"), _with_nan_times()),
    "boundary": lambda: (CoxHazard("main"), _separated()),
    "halving": lambda: (CoxHazard("main"), _heavy_tailed()),
    "singular": lambda: (CoxHazard("main"), _singular()),
    # Each late row's H is a small difference of two large running sums (plan 4.2).
    "calendar entry": lambda: (CoxHazard("main"), _calendar_sample(2000, 6, 6)),
}


def _hazards(model: CoxHazard, X: np.ndarray) -> np.ndarray:
    grid = np.linspace(0.0, float(np.nanmax(model.baseline_times_)), 9)
    with np.errstate(all="ignore"):  # a boundary fit's hazards overflow, identically
        return np.asarray(model.cumulative_hazard(X[:25], grid))


@pytest.mark.parametrize(
    "one_row_blocks", [False, True], ids=["production blocks", "one-row blocks"]
)
@pytest.mark.parametrize("case", list(CASES))
def test_the_fit_matches_the_one_array_construction(
    case: str, one_row_blocks: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Production blocks are one block on these small fixtures; one-row blocks run every running
    # sum and product through as many blocks as the design has rows.
    if one_row_blocks:
        monkeypatch.setattr(cox, "_BLOCK_BYTES", 1)
    model, (X, time, event, *rest) = CASES[case]()
    entry = rest[0] if rest else None
    reference, reference_warnings = _fit(
        CoxHazard(model.terms, model.penalty),
        X,
        time,
        event,
        monkeypatch,
        _reference_parts,
        entry,
    )
    fitted, fitted_warnings = _fit(model, X, time, event, monkeypatch, entry=entry)
    assert fitted.converged_ == reference.converged_
    assert fitted.monotone_likelihood_ == reference.monotone_likelihood_
    np.testing.assert_array_equal(fitted.baseline_times_, reference.baseline_times_)
    got, want = _hazards(fitted, X), _hazards(reference, X)
    finite = np.isfinite(want)
    np.testing.assert_array_equal(np.isfinite(got), finite)
    if case == "boundary":
        # Along a separating direction the stopping point is set by the resolved range, not by
        # a score root, so the path's rounding moves it further; the hazards stay at their limit.
        np.testing.assert_allclose(got[finite], want[finite], rtol=1e-7)
    else:
        # 100x the largest pilot difference over these cases and both block settings
        # (cleverly-beta-plans rows/X139/evidence/pilot.txt): 2.9e-14 for the hazards, 7.1e-14
        # for the jumps and 3.1e-13 for the coefficients, all on calendar entry, where the
        # reference's own sums lose precision.
        np.testing.assert_allclose(got[finite], want[finite], rtol=3e-12)
        if case != "singular":  # a duplicated column's split between its copies is arbitrary
            np.testing.assert_allclose(fitted.coef_, reference.coef_, rtol=3e-11, atol=1e-12)
        np.testing.assert_allclose(fitted.baseline_jumps_, reference.baseline_jumps_, rtol=1e-11)

    # The package's own warnings are identical; NumPy's floating-point warnings draw from the
    # same messages.
    def own(caught: list[tuple[str, str]]) -> list[tuple[str, str]]:
        return [item for item in caught if item[0] != "RuntimeWarning"]

    assert own(fitted_warnings) == own(reference_warnings)
    assert set(fitted_warnings) <= set(reference_warnings)


def _entry_sets(
    n: int, p: int, seed: int, *, ties: bool, nan: bool = False
) -> tuple[np.ndarray, _RiskSets]:
    """A design and risk sets with delayed entry that changes most risk sets."""
    X, time, event = _sample(n=n, p=p, seed=seed, ties=ties)
    if ties:
        # Rounding makes some event times 0, and an event at 0 with entry 0 has an empty risk set.
        time = time + 0.1
    rng = np.random.default_rng(seed + 1)
    entry = np.where(rng.uniform(size=n) < 0.5, rng.uniform(0.0, 1.0, n) * time, 0.0)
    if ties:
        # Some rows enter exactly at another row's event time: not at risk there.
        early = np.flatnonzero((event > 0) & (time <= np.quantile(time, 0.2)))
        hit = rng.choice(early, size=10, replace=False)
        late = rng.choice(np.flatnonzero(time > np.quantile(time, 0.5)), size=10, replace=False)
        entry[late] = time[hit]
    if nan:
        time = time.copy()
        time[[3, 11]] = np.nan
    return X, _risk_sets(time, event, entry)


def _calendar_sets(n: int, p: int, seed: int, span: float = 100.0) -> tuple[np.ndarray, _RiskSets]:
    """Calendar-time entry: entries spread over ``span``, short windows after each.

    A late row's risk window covers few event times while the running sums of ``d / S0`` before
    its entry and its exit are both large, so its ``H`` is a small difference of two large sums.
    """
    X, time, event, entry = _calendar_sample(n, p, seed, span)
    return X, _risk_sets(time, event, entry)


SETS: dict[str, Callable[[], tuple[np.ndarray, _RiskSets]]] = {
    "plain": lambda: (_sample(p=6)[0], _risk_sets(*_sample(p=6)[1:])),
    "ties": lambda: (_sample(ties=True)[0], _risk_sets(*_sample(ties=True)[1:])),
    "entry": lambda: _entry_sets(600, 6, 3, ties=False),
    "entry and ties": lambda: _entry_sets(600, 6, 4, ties=True),
    "entry and nan times": lambda: _entry_sets(600, 6, 5, ties=False, nan=True),
    "calendar entry": lambda: _calendar_sets(2000, 6, 6),
}


@pytest.mark.parametrize("terms", ["treatment", "continuous column", "main", "interaction"])
@pytest.mark.parametrize("block_bytes", [1, 3 * 8 * 11, 10**9], ids=["1 row", "3 rows", "all"])
@pytest.mark.parametrize("case", list(SETS))
def test_the_information_is_the_breslow_sum(
    case: str, block_bytes: int, terms: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    X, sets = SETS[case]()
    if terms == "continuous column":
        # One column whose sums round, unlike the 0/1 treatment's: NumPy sums a single column
        # pairwise, so the score is bitwise only if the event sum is taken in one call.
        Z = cox._design(X[:, 1:], "treatment")
    else:
        Z = cox._design(X, terms)  # type: ignore[arg-type]
    beta = np.asarray(np.random.default_rng(1).normal(scale=0.2, size=Z.shape[1]))
    monkeypatch.setattr(cox, "_BLOCK_BYTES", block_bytes)
    got = cox._loglik_parts(beta, Z, sets)
    want = _reference_parts(beta, Z, sets)
    assert got[0] == want[0]
    assert cox._loglik(beta, Z, sets) == got[0]
    # The running sums and the event sum fold each block's carry in before adding the block,
    # so the score is the reference's, bit for bit, at any block size.
    assert got[1].tobytes() == want[1].tobytes()
    assert _close(got[2], want[2], 1e-13)
    np.testing.assert_allclose(got[2], got[2].T, rtol=0, atol=1e-13 * np.max(np.abs(got[2])))


def test_the_entry_term_is_seen() -> None:
    # Nonzero witness: dropping the entry correction from the information moves it by more than
    # three percent here, so the comparison above can see a wrong entry term. Mutation: a copy of
    # the production function without the correction fails the comparison.
    import inspect
    import textwrap

    X, sets = SETS["entry and ties"]()
    Z = cox._design(X, "main")
    beta = np.asarray(np.random.default_rng(1).normal(scale=0.2, size=Z.shape[1]))
    want = _reference_parts(beta, Z, sets)[2]
    plain = _reference_parts(
        beta, Z, dataclasses.replace(sets, entry_order=None, entry_start=None)
    )[2]
    assert np.max(np.abs(plain - want)) > 0.03 * np.max(np.abs(want))
    source = textwrap.dedent(inspect.getsource(cox._loglik_parts))
    correction = (
        "H_high[sets.entry_order] -= entry_high\n        H_low[sets.entry_order] -= entry_low"
    )
    assert correction in source
    namespace = dict(vars(cox))
    exec(source.replace(correction, "pass"), namespace)
    assert not _close(namespace["_loglik_parts"](beta, Z, sets)[2], want, 1e-6)


def test_an_entry_after_the_follow_up_time_is_refused() -> None:
    # Both shipped learners refuse it. Such a row would leave risk sets it never entered; the entry term of the information
    # assumes every row's entry is at most its time, so the fit refuses rather than run on it.
    rng = np.random.default_rng(3)
    X = rng.normal(size=(50, 2))
    time = rng.exponential(size=50) + 0.5
    event = rng.binomial(1, 0.7, size=50).astype(float)
    entry = np.full(50, 0.1)
    CoxHazard("main").fit(X, time, event, entry)
    entry[7] = time[7]
    CoxHazard("main").fit(X, time, event, entry)  # entering at the time: never at risk, allowed
    entry[7] = time[7] + 0.1
    with pytest.raises(DataError, match="1 row"):
        CoxHazard("main").fit(X, time, event, entry)
    with pytest.raises(DataError, match="1 row"):
        StratifiedNelsonAalen().fit(X, time, event, entry)


def test_a_block_that_is_skipped_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    # Deliberate mutation of a copy of the production function: its product loop stops one
    # block early, which the comparison with the reference sees.
    import inspect
    import textwrap

    source = textwrap.dedent(inspect.getsource(cox._loglik_parts))
    loop = "for lo in range(0, n, step):"
    assert loop in source
    namespace = dict(vars(cox))
    exec(source.replace(loop, "for lo in range(0, n - step, step):"), namespace)
    X, sets = SETS["plain"]()
    Z = cox._design(X, "interaction")
    beta = np.asarray(np.random.default_rng(1).normal(scale=0.1, size=Z.shape[1]))
    namespace["_BLOCK_BYTES"] = 50 * 8 * Z.shape[1]
    want = _reference_parts(beta, Z, sets)[2]
    assert _close(cox._loglik_parts(beta, Z, sets)[2], want, 1e-13)
    assert not _close(namespace["_loglik_parts"](beta, Z, sets)[2], want, 1e-6)


def _cancellation_data(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A covariate that tracks follow-up, so late risk sets' means sit many SDs from zero."""
    rng = np.random.default_rng(seed)
    n = 3000
    A = rng.binomial(1, 0.5, n)
    time = rng.exponential(size=n) ** 2
    tracking = np.log(time) + 0.05 * rng.normal(size=n)
    near_copy = tracking + 1e-4 * rng.normal(size=n)  # nearly collinear with it
    X = np.column_stack([A, tracking, near_copy, rng.normal(size=n)])
    return X, time, (rng.uniform(size=n) < 0.7).astype(float)


def test_far_risk_set_means_keep_the_information(monkeypatch: pytest.MonkeyPatch) -> None:
    # Summing the two products before subtracting could lose digits when the risk-set means are
    # far from the design's centre against the spread within each set. Here the latest risk
    # sets' means of the tracking covariate are more than five of their SDs from zero.
    X, time, event = _cancellation_data(17)
    sets = _risk_sets(time, event)
    model = CoxHazard("main", penalty=1e-3)
    Z = model.fit(X[:, :2], time, event)._standardize(cox._design(X[:, :2], "main"))
    risk = np.exp(Z @ model._zs_beta)
    late = sets.start[-20]
    tail = Z[sets.order][late:, 1]
    assert abs(np.average(tail, weights=risk[sets.order][late:])) > 5 * tail.std()
    for columns in (slice(0, 2), slice(0, 4)):
        Zc = cox._design(X[:, columns], "main")
        Zc = (Zc - Zc.mean(axis=0)) / Zc.std(axis=0)
        beta = np.asarray(np.random.default_rng(2).normal(scale=0.1, size=Zc.shape[1]))
        assert _close(
            cox._loglik_parts(beta, Zc, sets)[2], _reference_parts(beta, Zc, sets)[2], 1e-10
        )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted, _ = _fit(CoxHazard("main", penalty=1e-3), X, time, event, monkeypatch)
        reference, _ = _fit(
            CoxHazard("main", penalty=1e-3), X, time, event, monkeypatch, _reference_parts
        )
    np.testing.assert_allclose(fitted.coef_, reference.coef_, rtol=1e-8)
    np.testing.assert_allclose(_hazards(fitted, X), _hazards(reference, X), rtol=1e-10)


def test_the_hard_cases_reach_the_paths_they_name(monkeypatch: pytest.MonkeyPatch) -> None:
    # The boundary fixture must stop unconverged with a monotone partial likelihood, the
    # singular one must reach the least-squares step, and the halving one must reject a trial;
    # otherwise their witnesses above would not cover those paths.
    model, (X, time, event) = CASES["boundary"]()
    _, caught = _fit(model, X, time, event, monkeypatch)
    assert not model.converged_
    assert model.monotone_likelihood_
    assert any("monotone partial likelihood" in text for _, text in caught)
    calls = []
    original = np.linalg.lstsq

    def counting(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return original(*args, **kwargs)

    model, (X, time, event) = CASES["singular"]()
    with monkeypatch.context() as patch:
        patch.setattr(np.linalg, "lstsq", counting)
        _fit(model, X, time, event, monkeypatch)
    assert calls
    # More trials than accepted steps: some trial was rejected and its step halved.
    counts = {"parts": 0, "trials": 0}
    parts, loglik = cox._loglik_parts, cox._loglik

    def counted_parts(*args: Any) -> Parts:
        counts["parts"] += 1
        return parts(*args)

    def counted_trial(*args: Any) -> float:
        counts["trials"] += 1
        return loglik(*args)

    model, (X, time, event) = CASES["halving"]()
    with monkeypatch.context() as patch:
        patch.setattr(cox, "_loglik_parts", counted_parts)
        patch.setattr(cox, "_loglik", counted_trial)
        _fit(model, X, time, event, monkeypatch)
    assert counts["trials"] > counts["parts"] - 1


def test_a_wrong_trial_likelihood_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    # Deliberate mutation of the halving trial's likelihood: a value one unit low makes the
    # trial reject steps the true likelihood accepts, and the fit moves.
    model, (X, time, event) = CASES["main"]()
    reference, _ = _fit(CoxHazard("main"), X, time, event, monkeypatch, _reference_parts)
    original = cox._loglik

    def low(beta: np.ndarray, Z: np.ndarray, sets: _RiskSets) -> float:
        return original(beta, Z, sets) - 1.0

    with monkeypatch.context() as patch:
        patch.setattr(cox, "_loglik", low)
        mutated, _ = _fit(model, X, time, event, monkeypatch)
    assert not np.allclose(_hazards(mutated, X), _hazards(reference, X), rtol=1e-6)


def test_the_information_needs_no_n_by_q_by_q_array_and_no_n_by_q_product(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    X, time, event = _sample(n=5_000, p=20)
    Z = cox._design(X, "interaction")  # q = 39
    sets = _risk_sets(time, event)
    beta = np.zeros(Z.shape[1])
    monkeypatch.setattr(cox, "_BLOCK_BYTES", 2**20)

    def peak(parts: Callable[..., Parts]) -> int:
        tracemalloc.start()
        try:
            parts(beta, Z, sets)
            return tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

    blocked = peak(cox._loglik_parts)
    # The running sums at the event times and their means, (M, q) each, and one block.
    assert blocked < 3 * 8 * Z.shape[0] * Z.shape[1] + 4 * 2**20
    assert peak(_reference_parts) > 10 * blocked


def test_halving_trials_build_no_second_moments(monkeypatch: pytest.MonkeyPatch) -> None:
    # Each Newton step builds the information once; a trial reads the likelihood alone.
    X, time, event = _sample(p=6)
    calls = {"parts": 0, "loglik": 0}
    parts, loglik = cox._loglik_parts, cox._loglik

    def counted_parts(beta: np.ndarray, Z: np.ndarray, sets: _RiskSets) -> Parts:
        calls["parts"] += 1
        return parts(beta, Z, sets)

    def counted_loglik(beta: np.ndarray, Z: np.ndarray, sets: _RiskSets) -> float:
        calls["loglik"] += 1
        return loglik(beta, Z, sets)

    monkeypatch.setattr(cox, "_loglik_parts", counted_parts)
    monkeypatch.setattr(cox, "_loglik", counted_loglik)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        CoxHazard("interaction").fit(X, time, event)
    # Without the split, every trial would be a second-moment pass as well.
    assert calls["loglik"] >= 1
    assert calls["parts"] <= calls["loglik"] + 1


def test_a_continuous_survival_fit_agrees(monkeypatch: pytest.MonkeyPatch) -> None:
    # The default hazard library selects among the treatment-only, main-terms and interaction
    # Cox models by cross-validated partial likelihood; the fit is compared with the same fit
    # under the one-array construction, in this process.
    from cleverly.survival import ContinuousSurvivalTMLE
    from tests.unit.test_continuous_survival import _sample as survival_sample

    def run() -> tuple[tuple[str, bytes, bytes], ...]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = ContinuousSurvivalTMLE(
                [1.0, 2.0], n_folds=2, learner_folds=3, random_state=0
            ).fit(
                survival_sample(400, seed=11),
                time="time",
                event="event",
                treatment="Z",
                baseline=["X3"],
            )
        return np.array([[e.psi, e.std_error] for _, e in fit.items()])

    got = run()
    with monkeypatch.context() as patch:
        patch.setattr(cox, "_loglik_parts", _reference_parts)
        patch.setattr(cox, "_loglik", lambda beta, Z, sets: _reference_parts(beta, Z, sets)[0])
        want = run()
    np.testing.assert_allclose(got, want, rtol=1e-9)


def test_the_hazard_selection_agrees(monkeypatch: pytest.MonkeyPatch) -> None:
    # The selection's losses and choice, not only the estimates downstream of them.
    X, time, event = _sample(n=400, p=4, seed=13)
    library = [CoxHazard("treatment"), CoxHazard("main"), CoxHazard("interaction")]
    folds = np.arange(X.shape[0]) % 3

    def run() -> tuple[bytes, int, str]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            chosen = cox.select_hazard(library, X, time, event, folds)
        return np.asarray(chosen.losses), chosen.chosen, chosen.chosen_name

    got = run()
    with monkeypatch.context() as patch:
        patch.setattr(cox, "_loglik_parts", _reference_parts)
        patch.setattr(cox, "_loglik", lambda beta, Z, sets: _reference_parts(beta, Z, sets)[0])
        want = run()
    np.testing.assert_allclose(got[0], want[0], rtol=1e-10)
    assert got[1:] == want[1:]


def _rounding_floor_data(seed: int, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, 4))
    X[:, 0] = rng.integers(0, 2, n)
    T = (rng.exponential(size=n) / np.exp(X @ np.array([-0.4, 0.5, 0.3, 0.3]))) ** (1 / 1.5)
    C = (rng.exponential(size=n) / (0.8 * np.exp(X @ np.array([-0.2, 0.3, 0.4, 0.0])))) ** (1 / 1.5)
    return X, np.minimum(T, C), (T <= C).astype(float)


def test_a_large_fit_at_its_maximum_is_converged(monkeypatch: pytest.MonkeyPatch) -> None:
    """At about 6,000 events the summed score floors near 1e-8 from rounding alone.

    The halving loop takes zero-gain steps there until the iteration cap, and an absolute score
    bound below the floor flagged the fit unconverged at its maximum. A fit that reaches the cap
    with its score below the tolerance per event is converged. Mutation: no per-event bound;
    the same data and coefficients are flagged unconverged again.

    The whole-step rule (``_GAIN_ROUNDING``) now ends such fits first, at the step tolerance, so
    it is switched off here: the per-event bound stays the backstop for a stall the rule does not
    reach, such as a step above ``_WHOLE_STEP``.
    """
    monkeypatch.setattr(cox, "_GAIN_ROUNDING", 0.0)
    X, time, event = _rounding_floor_data(1, 12000)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        fitted = CoxHazard("main").fit(X, time, event)
    assert fitted.converged_
    monkeypatch.setattr(cox, "_SCORE_TOL_PER_EVENT", 0.0)
    with pytest.warns(ConvergenceWarning, match="did not reach a score"):
        absolute = CoxHazard("main").fit(X, time, event)
    assert not absolute.converged_
    np.testing.assert_array_equal(absolute.coef_, fitted.coef_)


@pytest.mark.parametrize("terms", ["treatment", "main", "interaction"])
def test_the_fit_leaves_the_caller_s_array_alone(terms: str) -> None:
    # The interaction design is standardized in place; "treatment" is a view of X and "main"
    # may be X itself, so standardizing either in place would overwrite the caller's data.
    X, time, event = _sample(p=4)
    before = X.copy()
    CoxHazard(terms).fit(X, time, event)  # type: ignore[arg-type]
    np.testing.assert_array_equal(X, before)


def _long_double_information(beta: np.ndarray, Z: np.ndarray, sets: _RiskSets) -> np.ndarray:
    """The per-event-time information with every sum in extended precision."""
    L = np.longdouble
    Zl = Z.astype(L)
    eta = Zl @ beta.astype(L)
    risk = np.exp(eta - eta.max())

    def at_risk(values: np.ndarray) -> np.ndarray:
        def tail(order: np.ndarray, start: np.ndarray) -> np.ndarray:
            v = values[order]
            cum = np.cumsum(v[::-1], axis=0)[::-1]
            return np.concatenate([cum, np.zeros((1, *v.shape[1:]), dtype=L)])[start]

        out = tail(sets.order, sets.start)
        if sets.entry_order is not None:
            assert sets.entry_start is not None
            out = out - tail(sets.entry_order, sets.entry_start)
        return out

    s0 = at_risk(risk)
    zbar = at_risk(risk[:, None] * Zl) / s0[:, None]
    s2 = at_risk(risk[:, None, None] * Zl[:, :, None] * Zl[:, None, :])
    d = sets.deaths.astype(L)
    info = (d[:, None, None] * (s2 / s0[:, None, None] - zbar[:, :, None] * zbar[:, None, :])).sum(
        0
    )
    return np.asarray(info, dtype=float)


@pytest.mark.skipif(np.finfo(np.longdouble).eps >= 1e-17, reason="no extended precision here")
def test_calendar_entry_keeps_the_information_as_precise_as_the_per_event_sum() -> None:
    """Under calendar-time entry a late row's ``H`` is a small difference of two large sums.

    The two running sums are compensated, so the information is at least as close to an
    extended-precision reference as the per-event-time construction. Mutation: plain running
    sums lose that.
    """
    import inspect
    import textwrap

    X, sets = _calendar_sets(20_000, 3, 8, span=1000.0)
    Z = (X - X.mean(axis=0)) / X.std(axis=0)
    beta = np.array([0.3, -0.2, 0.1])
    exact = _long_double_information(beta, Z, sets)
    scale = float(np.max(np.abs(exact)))

    def error(info: np.ndarray) -> float:
        return float(np.max(np.abs(info - exact))) / scale

    base = error(_reference_parts(beta, Z, sets)[2])
    assert error(cox._loglik_parts(beta, Z, sets)[2]) <= 2 * base
    source = textwrap.dedent(inspect.getsource(cox._prefix_rows))
    compensated = "return high, np.cumsum(error)"
    assert compensated in source
    namespace = dict(vars(cox))
    exec(source.replace(compensated, "return high, np.zeros_like(high)"), namespace)
    plain = dict(vars(cox))
    plain["_prefix_rows"] = namespace["_prefix_rows"]
    exec(textwrap.dedent(inspect.getsource(cox._loglik_parts)), plain)
    assert error(plain["_loglik_parts"](beta, Z, sets)[2]) > 2 * base


def test_the_running_sums_hold_two_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    # The guard counts two blocks of the running sums (``_memory.COX_BLOCKS``): a block's rows
    # taken and their product, summed in place. The traced peak grows with the block size at
    # that slope; a third block kept beside them (mutation: drop ``del product`` or ``del taken``,
    # or sum the rows in a loop whose names outlive it) makes it about three. One start per row,
    # as at a high event rate, so every block picks rows while the rows taken could still live.
    rng = np.random.default_rng(11)
    n, q = 40_000, 40
    Z = rng.normal(size=(n, q))
    weights = rng.uniform(size=n)
    rows = rng.permutation(n)
    start = np.sort(rng.integers(0, n, size=n))
    peaks = {}
    for size in (2**20, 2**22):
        monkeypatch.setattr(cox, "_BLOCK_BYTES", size)
        tracemalloc.start()
        try:
            cox._tail_rows(weights, Z, rows, start)
            peaks[size] = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
    assert peaks[2**22] - peaks[2**20] <= 2.2 * (2**22 - 2**20)
