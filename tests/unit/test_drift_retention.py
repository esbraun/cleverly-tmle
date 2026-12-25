"""The drift correction's carried products and kernel scan keep the baseline's arithmetic.

X168-F7 stores the fixed products ``r`` and ``l`` packed (their zero columns dropped) and frees
the reductions and the previous fit early; its tests below compare the packed code against
verbatim copies of the full-width ``fit_coefficients`` and ``clever_covariates``.

X106 part J3a.  ``fit_coefficients`` carries each ``B_k`` and ``D_k`` product forward one factor
per horizon step and releases every fitted regression once it is multiplied in; the kernel
smoother bins with one ``bincount`` and scans the bandwidths with a shared right-bin index.  Each
change is meant to be bitwise, so each is compared here against a verbatim copy of the code it
replaced, on fixtures whose products are nonzero, with a mutation control that shows the
comparison can fail.
"""

from __future__ import annotations

import gc
import pickle
import tracemalloc
import weakref
from typing import Any

import numpy as np
import pytest

from cleverly.longitudinal import SurvivalDRTMLE, _kernel, drift
from cleverly.longitudinal._kernel import BINS
from cleverly.utils.bounds import OutcomeFloor
from tests.unit.test_survival_drtmle import ARMS, container, glm, sample_frame

GB = (0.01, 1.0)


# ------------------------------------------------------------------ verbatim baseline code


def _baseline_fit_coefficients(
    reductions: drift._Reductions, tau: int, g_lower: float
) -> drift._Coefficients:
    """``fit_coefficients`` as it stood before X106 J3a (main 70ccd44), drift on."""
    view = reductions.view
    n = view.n
    hits = {"q": 0, "B": 0, "D": 0}
    a = np.zeros((n, tau))
    c = np.zeros((n, tau))
    r = [np.zeros((n, tau)) for _ in range(tau)]
    l_terms = [np.zeros((n, tau)) for _ in range(tau)]
    e_l = {t: reductions.e_l(t) for t in range(1, tau + 1)}
    if np.any([np.any(value != 0.0) for value in e_l.values()]):
        for t in range(1, tau + 1):
            u = [reductions.u(t, m) for m in range(t)]
            v = [reductions.v(t, m) for m in range(1, t)]
            a[:, t - 1] = drift._forward(u, n) * drift._forward(v, n) * e_l[t]
            for k in range(t):
                r[k][:, t - 1] = drift._forward(v[k:], n) * drift._forward(u[k:], n) * e_l[t]
    e_r = {k: reductions.e_r(k) for k in range(tau)}
    e_a = reductions.e_a()
    q_raw = reductions.q(g_lower)
    q = np.clip(q_raw, g_lower, 1.0 - g_lower)
    hits["q"] = int(np.sum(q != q_raw))
    floor = drift.DENOMINATOR_FLOOR
    for t in range(1, tau + 1):
        for k in range(t):
            if not np.any(e_r[k] != 0.0):
                continue
            b_prod = drift._forward([reductions.b(k, m) for m in range(k + 1, t)], n)
            d_prod = drift._forward([reductions.d(k, m) for m in range(k, t)], n)
            hits["B"] += int(np.sum(b_prod < floor))
            hits["D"] += int(np.sum(d_prod < floor))
            l_terms[t - 1][:, k] = -e_r[k] / (np.maximum(b_prod, floor) * np.maximum(d_prod, floor))
        if np.any(e_a != 0.0):
            index = drift._a_term_index(t)
            d_full = drift._forward([reductions.d(index, m) for m in range(t)], n)
            b_full = drift._forward([reductions.b(index, m) for m in range(1, t)], n)
            hits["B"] += int(np.sum(b_full < floor))
            hits["D"] += int(np.sum(d_full < floor))
            c[:, t - 1] = e_a / (q * np.maximum(d_full, floor) * np.maximum(b_full, floor))
    return drift._Coefficients(a, tuple(r), tuple(l_terms), c, hits)


def _baseline_clever_covariates(
    state: drift._State, coefficients: drift._Coefficients, tau: int, g_bounds: tuple[float, float]
) -> drift.Covariates:
    """``clever_covariates`` as it stood before X168-F7 (main 90ae450c): full-width ``r``, ``l``."""
    raw = state.pi(tau)
    pi = drift.bound(raw, *g_bounds)
    hits = int(np.sum(pi[:, 1:] != raw[:, 1:]))
    survival = state.survival(tau)
    n = raw.shape[0]
    h_a = (coefficients.a / pi[:, 1:]).sum(axis=1)
    h_r = np.zeros((n, tau))
    for k in range(tau):
        weight = raw[:, k : k + 1] / (pi[:, k + 1 : k + 2] * pi[:, 1:])
        h_r[:, k] = (coefficients.r[k] * weight).sum(axis=1)
    h_l = np.zeros((n, tau))
    for t in range(1, tau + 1):
        inner = (
            drift._ratio(survival[:, t - 1 : t], survival[:, :t]) * coefficients.l[t - 1][:, :t]
        ).sum(axis=1) + survival[:, t - 1] * coefficients.c[:, t - 1]
        h_l[:, t - 1] = drift._ratio(survival[:, tau], survival[:, t]) * inner
    z = drift._ratio(survival[:, tau : tau + 1], survival[:, 1:]) / pi[:, 1:]
    return drift.Covariates(h_a, h_r, h_l, z, hits)


def _unpacked(packed: drift._Coefficients) -> drift._Coefficients:
    """The packed ``r``, ``l`` laid back out full width, zeros where the packing dropped them."""
    n, tau = packed.a.shape
    r = [np.zeros((n, tau)) for _ in range(tau)]
    l_terms = [np.zeros((n, tau)) for _ in range(tau)]
    for k, block in enumerate(packed.r):
        r[k][:, k:] = block
    for t, block in enumerate(packed.l, start=1):
        l_terms[t - 1][:, :t] = block
    return drift._Coefficients(packed.a, tuple(r), tuple(l_terms), packed.c, packed.hits)


def _baseline_bin(
    x: np.ndarray, y: np.ndarray, low: float, width: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    position = (x - low) / width
    left = np.clip(np.floor(position).astype(np.intp), 0, BINS - 2)
    right_weight = np.clip(position - left, 0.0, 1.0)
    left_weight = 1.0 - right_weight
    counts = np.zeros(BINS)
    sums = np.zeros(BINS)
    np.add.at(counts, left, left_weight)
    np.add.at(counts, left + 1, right_weight)
    np.add.at(sums, left, left_weight * y)
    np.add.at(sums, left + 1, right_weight * y)
    return left, left_weight, right_weight, np.stack([counts, sums])


def _baseline_loo_error(
    y: np.ndarray,
    left: np.ndarray,
    left_weight: np.ndarray,
    right_weight: np.ndarray,
    sums: np.ndarray,
    kernel: np.ndarray,
) -> float:
    near = kernel[BINS - 1]
    step = kernel[BINS]
    own_left = near * left_weight + step * right_weight
    own_right = step * left_weight + near * right_weight
    fits = np.zeros(y.size)
    for bins, own, weight in ((left, own_left, left_weight), (left + 1, own_right, right_weight)):
        denominator = sums[0, bins] - own
        numerator = sums[1, bins] - own * y
        safe = denominator > 1e-300
        ratio = np.where(safe, numerator / np.where(safe, denominator, 1.0), np.nan)
        fits += weight * ratio
    residual = y - fits
    finite = np.isfinite(residual)
    if not finite.any():
        return float("inf")
    worst = float(np.max(np.abs(residual[finite]))) + 1.0
    return float(np.mean(np.where(finite, residual, worst) ** 2))


# ------------------------------------------------------------------------------ fixtures


def _views(data: Any, horizons: list[float]) -> dict[int, drift.PaperView]:
    """The paper views of a fit's own out-of-fold nuisances, by arm code."""
    estimator = SurvivalDRTMLE(
        ARMS,
        reference="a0",
        outcome_learner=glm(),
        treatment_learner=glm(),
        censoring_learner=glm(),
        n_folds=2,
        random_state=0,
        horizons=horizons,
    )
    captured: dict[int, drift.PaperView] = {}

    def spy(prepared: Any, plans: Any, mechanism: Any, initial: Any, **kwargs: Any) -> Any:
        for code in (0, 1):
            captured[code] = drift.paper_view(
                prepared,
                mechanism,
                initial,
                code,
                alpha=kwargs["alpha"],
                g_bounds=kwargs["g_bounds"],
            )
        raise _Captured

    original = drift.run_drift
    drift.run_drift = spy  # type: ignore[assignment]
    try:
        with pytest.raises(_Captured):
            estimator.fit(data)
    finally:
        drift.run_drift = original  # type: ignore[assignment]
    return captured


class _Captured(Exception):
    """Stops the fit once the views are captured."""


@pytest.fixture(scope="module")
def nine_node_views() -> dict[int, drift.PaperView]:
    return _views(container(sample_frame(600, 31, n_times=9)), [9.0])


def _held(view: drift.PaperView, *, treatment: bool, censoring: tuple[int, ...]) -> drift.PaperView:
    held_censoring = np.array(view.held_censoring, dtype=bool, copy=True)
    held_censoring[list(censoring)] = True
    return drift.PaperView(
        **{**view.__dict__, "held_treatment": treatment, "held_censoring": held_censoring}
    )


def _pair(view: drift.PaperView, tau: int) -> tuple[Any, Any, Any, Any]:
    def reductions() -> drift._Reductions:
        state = drift._State(view.g_a.copy(), view.g_r.copy(), view.h.copy())
        return drift._Reductions(view, state, tau, GB)

    ours, theirs = reductions(), reductions()
    new = drift.fit_coefficients(ours, tau, GB[0])
    old = _baseline_fit_coefficients(theirs, tau, GB[0])
    return new, old, ours, theirs


def _assert_same(new: drift._Coefficients, old: drift._Coefficients) -> None:
    assert [x.shape for x in new.r] == [(old.a.shape[0], len(old.r) - k) for k in range(len(old.r))]
    assert [x.shape for x in new.l] == [(old.a.shape[0], t + 1) for t in range(len(old.l))]
    new = _unpacked(new)
    assert new.a.tobytes() == old.a.tobytes()
    assert new.c.tobytes() == old.c.tobytes()
    assert [x.tobytes() for x in new.r] == [x.tobytes() for x in old.r]
    assert [x.tobytes() for x in new.l] == [x.tobytes() for x in old.l]
    assert new.hits == old.hits


# ---------------------------------------------------------------------------------- tests


@pytest.mark.parametrize("tau", [1, 2, 5, 8, 9])
@pytest.mark.parametrize("code", [0, 1])
def test_carried_products_are_the_baseline_products(
    nine_node_views: dict[int, drift.PaperView], tau: int, code: int
) -> None:
    new, old, ours, theirs = _pair(nine_node_views[code], tau)
    _assert_same(new, old)
    # Same regressions, fitted once each, in the same order: the record order is public.
    assert ours.records == theirs.records
    # Nothing a later horizon step reads is left cached: only the families read once.
    assert all(key[0] in ("e_L", "e_R", "e_A", "q") for key in ours._cache)
    if tau > 1:
        # Nonzero witness: every product the change touches carries weight on the fixture.
        assert np.any(new.c != 0.0) and any(np.any(x != 0.0) for x in new.l[1:])
        assert any(np.any(x != 0.0) for x in new.r)


@pytest.mark.parametrize(
    ("treatment", "censoring"), [(True, ()), (False, (0, 3)), (True, (1, 2, 4))]
)
def test_held_factors_skip_the_same_branches(
    nine_node_views: dict[int, drift.PaperView], treatment: bool, censoring: tuple[int, ...]
) -> None:
    """A held treatment zeroes ``e_A``; a held censoring node zeroes its ``e_R(k)`` branch."""
    view = _held(nine_node_views[1], treatment=treatment, censoring=censoring)
    new, old, ours, theirs = _pair(view, 7)
    _assert_same(new, old)
    assert ours.records == theirs.records
    if treatment:
        assert not np.any(new.c)
    for k in censoring:
        assert all(not np.any(x[:, k]) for x in _unpacked(new).l)


def test_the_comparison_sees_a_one_ulp_factor(
    nine_node_views: dict[int, drift.PaperView], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mutation control: a carried factor off by one ulp makes the products differ."""
    view = nine_node_views[1]
    original = drift._Reductions.b

    def nudged(self: drift._Reductions, k: int, m: int) -> np.ndarray:
        value = original(self, k, m)
        return np.nextafter(value, 2.0) if (k, m) == (0, 3) else value

    state = drift._State(view.g_a.copy(), view.g_r.copy(), view.h.copy())
    old = _baseline_fit_coefficients(drift._Reductions(view, state, 6, GB), 6, GB[0])
    monkeypatch.setattr(drift._Reductions, "b", nudged)
    state = drift._State(view.g_a.copy(), view.g_r.copy(), view.h.copy())
    new = drift.fit_coefficients(drift._Reductions(view, state, 6, GB), 6, GB[0])
    assert new.c.tobytes() != old.c.tobytes()


def test_regressions_are_released_after_the_products(monkeypatch: pytest.MonkeyPatch) -> None:
    """Few regressions stay cached, and the peak net of the fixed products is O(tau).

    The baseline cached every regression to the end of the horizon, about 2 tau^2 arrays
    (146 entries at tau = 8); the fixed products ``r`` and ``l`` are another 2 tau^2.
    """
    rng = np.random.default_rng(5)
    n, tau = 4000, 8
    k = tau + 1
    view = drift.PaperView(
        arm=rng.binomial(1, 0.5, n).astype(float),
        g_a=rng.uniform(0.3, 0.7, n),
        g_r=rng.uniform(0.0, 0.1, (n, k)),
        h=rng.uniform(0.05, 0.2, (n, k)),
        at_risk=np.ones((n, k), dtype=bool),
        events=rng.binomial(1, 0.1, (n, k)).astype(float),
        eligible=np.ones((n, k), dtype=bool),
        censored=rng.binomial(1, 0.05, (n, k)).astype(float),
        held_treatment=False,
        held_censoring=np.zeros(k, dtype=bool),
        held_hazard=np.zeros(k, dtype=bool),
        margin=5e-4,
        floors={t: OutcomeFloor.fixed(0.9995) for t in range(1, k + 1)},
        widest=OutcomeFloor.fixed(0.9995),
    )

    def regress(x: np.ndarray, y: np.ndarray, rows: np.ndarray) -> np.ndarray:
        return 0.5 * x + 0.01

    def run(function: Any) -> tuple[int, int, int]:
        state = drift._State(view.g_a.copy(), view.g_r.copy(), view.h.copy())
        reductions = drift._Reductions(view, state, tau, GB, regress)
        held = [0]
        original = drift._Reductions.fit

        def counting(self: drift._Reductions, *args: Any) -> np.ndarray:
            value = original(self, *args)
            held[0] = max(held[0], len(self._cache))
            return value

        monkeypatch.setattr(drift._Reductions, "fit", counting)
        tracemalloc.start()
        try:
            function(reductions, tau, GB[0])
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
            monkeypatch.undo()
        return len(reductions._cache), held[0], peak

    array = 8 * n
    fixed = tau * (tau + 1) * array  # packed r and l (X168-F7)
    theirs_fixed = 2 * tau * tau * array  # full width
    left, most, peak = run(drift.fit_coefficients)
    theirs_left, _, theirs_peak = run(_baseline_fit_coefficients)
    assert left <= 2 * tau + 2  # e_L, e_R, e_A and q only
    assert theirs_left > 8 * left  # the baseline kept every regression (146 at tau = 8)
    assert most <= 4 * tau + 2  # the e_L, e_R families (2 tau) and one horizon step of u, v
    # The traced bounds leave room for a library's extra temporary; the entry counts above
    # are the exact guard.
    assert peak - fixed <= 16 * tau * array
    assert theirs_peak - theirs_fixed > 1.5 * (peak - fixed)


def test_the_loo_shortcut_is_seen(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mutation control for the all-finite early exit: taking it when only some residuals
    are finite changes the error on an input with a gap."""
    rng = np.random.default_rng(9)
    x = np.concatenate([rng.uniform(0.0, 1.0, 3000), [3.0, 7.5]])
    y = rng.binomial(1, 0.5, x.size).astype(float)
    order = np.lexsort((y, x))
    x, y = x[order], y[order]
    low, width = float(x[0]), float(x[-1] - x[0]) / (BINS - 1)
    left, left_weight, right_weight, binned = _kernel._bin(x, y, low, width)
    bandwidth = float(_kernel.bandwidth_grid(x, width)[0])
    kernel = _kernel._kernel(bandwidth, width)
    sums = _kernel._convolve(binned, kernel)
    honest = _kernel._loo_error(y, left, left + 1, left_weight, right_weight, sums, kernel)
    assert honest == _baseline_loo_error(y, left, left_weight, right_weight, sums, kernel)
    # The residuals the scan scores, as both bodies compute them.
    near, step = kernel[BINS - 1], kernel[BINS]
    fits = np.zeros(y.size)
    own_l = near * left_weight + step * right_weight
    own_r = step * left_weight + near * right_weight
    for bins, own, weight in ((left, own_l, left_weight), (left + 1, own_r, right_weight)):
        denominator = sums[0, bins] - own
        safe = denominator > 1e-300
        ratio = np.where(safe, (sums[1, bins] - own * y) / np.where(safe, denominator, 1.0), np.nan)
        fits += weight * ratio
    residual = y - fits
    assert np.isfinite(residual).any() and not np.isfinite(residual).all()
    # The early exit taken on ``finite.any()`` would score mean(residual**2): not finite.
    mutated = float(np.mean(residual**2))
    assert np.isfinite(honest) and not np.isfinite(mutated)


def test_bincount_binning_is_the_add_at_binning() -> None:
    rng = np.random.default_rng(3)
    cases = [
        rng.uniform(-1.0, 1.0, 5000),
        np.round(rng.uniform(0.0, 1.0, 5000), 2),  # ties
        np.concatenate([np.full(4000, 0.5), rng.uniform(0.0, 1.0, 1000)]),  # one dense bin
        np.linspace(0.0, 1.0, 20),  # both clip edges, the smallest smoothed subpopulation
    ]
    for x in cases:
        y = rng.binomial(1, 0.4, x.size).astype(float)
        order = np.lexsort((y, x))
        x, y = x[order], y[order]
        low, width = float(x[0]), float(x[-1] - x[0]) / (BINS - 1)
        ours = _kernel._bin(x, y, low, width)
        theirs = _baseline_bin(x, y, low, width)
        for one, two in zip(ours, theirs, strict=True):
            assert one.tobytes() == two.tobytes()


@pytest.mark.parametrize("gap", [False, True])
def test_loo_scan_is_the_baseline_scan(gap: bool) -> None:
    """All residuals finite, and a gap that leaves rows with no leave-one-out fit."""
    rng = np.random.default_rng(9)
    x = rng.uniform(0.0, 1.0, 3000)
    if gap:
        # Isolated rows far from the rest: removing one empties its bins at small bandwidths.
        x = np.concatenate([x, [3.0, 7.5]])
    y = rng.binomial(1, 0.3 + 0.4 * np.clip(x, 0.0, 1.0)).astype(float)
    order = np.lexsort((y, x))
    x, y = x[order], y[order]
    low, width = float(x[0]), float(x[-1] - x[0]) / (BINS - 1)
    left, left_weight, right_weight, binned = _kernel._bin(x, y, low, width)
    masked = []
    for bandwidth in _kernel.bandwidth_grid(x, width):
        kernel = _kernel._kernel(float(bandwidth), width)
        sums = _kernel._convolve(binned, kernel)
        ours = _kernel._loo_error(y, left, left + 1, left_weight, right_weight, sums, kernel)
        theirs = _baseline_loo_error(y, left, left_weight, right_weight, sums, kernel)
        assert np.float64(ours).tobytes() == np.float64(theirs).tobytes()
        own = kernel[BINS - 1] * left_weight + kernel[BINS] * right_weight
        masked.append(bool(np.any(sums[0, left] - own <= 1e-300)))
    # Reach: the gap fixture takes the masked branch at some bandwidths, the other never.
    assert any(masked) == gap


def test_observation_weights_are_still_refused() -> None:
    """The change list leaves the weights refusal in place: weighted reductions are not built."""
    frame = sample_frame(400, 33)
    frame["w"] = np.where(frame["W1"] > 0, 2.5, 1.0)
    data = container(frame, weights="w")
    assert data.is_weighted
    assert drift.drift_design_refusal(data, ARMS) is drift.WEIGHTS_REFUSAL


# ------------------------------------------------------------- end to end, against the baseline


def _baseline_loo_wrapper(
    y: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    left_weight: np.ndarray,
    right_weight: np.ndarray,
    sums: np.ndarray,
    kernel: np.ndarray,
) -> float:
    return _baseline_loo_error(y, left, left_weight, right_weight, sums, kernel)


def _with_baseline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Swap in the verbatim baseline code of every function J3a and X168-F7 changed."""
    monkeypatch.setattr(drift, "fit_coefficients", _baseline_fit_coefficients_entry)
    monkeypatch.setattr(drift, "clever_covariates", _baseline_clever_covariates)
    monkeypatch.setattr(_kernel, "_bin", _baseline_bin)
    monkeypatch.setattr(_kernel, "_loo_error", _baseline_loo_wrapper)


def _baseline_fit_coefficients_entry(
    reductions: drift._Reductions, tau: int, g_lower: float, *, drift: bool = True
) -> drift._Coefficients:
    if not drift:
        return _unpacked(_ORIGINAL_FIT_COEFFICIENTS(reductions, tau, g_lower, drift=False))
    return _baseline_fit_coefficients(reductions, tau, g_lower)


_ORIGINAL_FIT_COEFFICIENTS = drift.fit_coefficients


def _target(view: drift.PaperView, tau: int, **overrides: Any) -> bytes:
    settings: dict[str, Any] = {
        "label": "a1",
        "g_bounds": GB,
        "max_iter": 200,
        "n_folds": 2,
        "warn": False,
        **overrides,
    }
    return pickle.dumps(drift.target_drift(view, tau, **settings))


@pytest.mark.parametrize(
    "case",
    ["plain", "held censoring 0 and 3", "held treatment", "drift off", "regress device"],
)
def test_target_drift_is_the_baseline_target_drift(
    nine_node_views: dict[int, drift.PaperView], monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """Every field of the targeted fit (state, curve, covariates, record) is byte-equal."""
    view = nine_node_views[1]
    overrides: dict[str, Any] = {}
    if case == "held censoring 0 and 3":
        view = _held(view, treatment=False, censoring=(0, 3))
    elif case == "held treatment":
        view = _held(view, treatment=True, censoring=())
    elif case == "drift off":
        overrides["drift"] = False
    elif case == "regress device":
        overrides["regress"] = lambda x, y, rows: np.clip(0.5 * x + 0.01, 0.0, 1.0)
    ours = _target(view, 6, **overrides)
    with monkeypatch.context() as patched:
        _with_baseline(patched)
        theirs = _target(view, 6, **overrides)
    assert ours == theirs


@pytest.mark.filterwarnings("ignore::cleverly.SparseInfluenceWarning")
def test_the_public_fit_is_the_baseline_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    """psi, variance and influence curve of every estimate, and every drift record."""
    data = container(sample_frame(600, 31, n_times=5))

    def digest() -> tuple[Any, ...]:
        result = SurvivalDRTMLE(
            ARMS,
            reference="a0",
            outcome_learner=glm(),
            treatment_learner=glm(),
            censoring_learner=glm(),
            n_folds=2,
            random_state=0,
        ).fit(data)
        estimates = {
            name: (
                np.float64(e.psi).tobytes(),
                np.float64(e.variance).tobytes(),
                np.asarray(e.influence_curve).tobytes(),
            )
            for name, e in result.estimates.items()
        }
        return estimates, pickle.dumps(sorted(result.drift.items(), key=lambda kv: str(kv[0])))

    ours = digest()
    with monkeypatch.context() as patched:
        _with_baseline(patched)
        theirs = digest()
    assert ours == theirs


def test_the_order_sensitive_skip_is_reached(nine_node_views: dict[int, drift.PaperView]) -> None:
    """Premise: held censoring at node 0 with estimated treatment skips k = 0 while e_A is
    nonzero, so the e_A term fits D_0 before B_0 itself."""
    view = _held(nine_node_views[1], treatment=False, censoring=(0, 3))
    new, _, ours, _ = _pair(view, 7)
    assert np.any(new.c != 0.0)
    families = [record.family for record in ours.records if record.index == 0]
    assert families.index("d") < families.index("b")


def test_the_cache_is_empty_before_the_targeting_loop(
    nine_node_views: dict[int, drift.PaperView], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Guard for ``release_all``: the loop reads only the fixed products."""
    seen: list[drift._Reductions] = []
    sizes: list[int] = []
    fit_original, covariates_original = drift.fit_coefficients, drift.clever_covariates

    def fit_spy(reductions: drift._Reductions, *args: Any, **kwargs: Any) -> Any:
        seen.append(reductions)
        return fit_original(reductions, *args, **kwargs)

    def covariates_spy(*args: Any, **kwargs: Any) -> Any:
        sizes.append(len(seen[-1]._cache))
        return covariates_original(*args, **kwargs)

    monkeypatch.setattr(drift, "fit_coefficients", fit_spy)
    monkeypatch.setattr(drift, "clever_covariates", covariates_spy)
    _target(nine_node_views[1], 6)
    assert sizes and set(sizes) == {0}


def test_another_e_a_index_reads_the_baseline_ranges(
    nine_node_views: dict[int, drift.PaperView], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The check-5 mutation sets the e_A index to t; its products are the baseline's."""
    monkeypatch.setattr(drift, "_a_term_index", lambda t: t)
    new, old, _, _ = _pair(nine_node_views[1], 5)
    _assert_same(new, old)
    assert np.any(new.c != 0.0)


# ------------------------------------------------------------ X168-F7: packed r and l, freed state


def _synthetic_view(n: int, tau: int, seed: int) -> drift.PaperView:
    """A view with every factor estimated and nonzero, so every product carries weight."""
    rng = np.random.default_rng(seed)
    k = tau + 1
    return drift.PaperView(
        arm=rng.binomial(1, 0.5, n).astype(float),
        g_a=rng.uniform(0.3, 0.7, n),
        g_r=rng.uniform(0.0, 0.1, (n, k)),
        h=rng.uniform(0.05, 0.2, (n, k)),
        at_risk=np.ones((n, k), dtype=bool),
        events=rng.binomial(1, 0.1, (n, k)).astype(float),
        eligible=np.ones((n, k), dtype=bool),
        censored=rng.binomial(1, 0.05, (n, k)).astype(float),
        held_treatment=False,
        held_censoring=np.zeros(k, dtype=bool),
        held_hazard=np.zeros(k, dtype=bool),
        margin=5e-4,
        floors={t: OutcomeFloor.fixed(0.9995) for t in range(1, k + 1)},
        widest=OutcomeFloor.fixed(0.9995),
    )


def _regress(x: np.ndarray, y: np.ndarray, rows: np.ndarray) -> np.ndarray:
    return np.clip(0.4 * x + 0.02 * np.sin(7.0 * x) + 0.01, 0.0, 1.0)


def _coefficient_pair(view: drift.PaperView, tau: int) -> tuple[Any, Any, drift._State]:
    def reductions() -> drift._Reductions:
        state = drift._State(view.g_a.copy(), view.g_r.copy(), view.h.copy())
        return drift._Reductions(view, state, tau, GB, _regress)

    new = drift.fit_coefficients(reductions(), tau, GB[0])
    old = _baseline_fit_coefficients(reductions(), tau, GB[0])
    # A state off the initial one, as the loop's later iterations see.
    state = drift._State(view.g_a * 0.97, view.g_r * 1.1, view.h * 0.93)
    return new, old, state


def _covariate_bytes(covariates: drift.Covariates) -> tuple[bytes, ...]:
    return (
        covariates.h_a.tobytes(),
        covariates.h_r.tobytes(),
        covariates.h_l.tobytes(),
        covariates.z.tobytes(),
        str(covariates.floor_hits).encode(),
    )


@pytest.mark.parametrize("tau", [4, 9, 12, 20])
def test_packed_covariates_are_the_full_width_covariates(tau: int) -> None:
    """Eq. (9) from the packed products is the full-width code's, bit for bit (sign bits too).

    tau 9 and up is where dropping the zero columns would regroup NumPy's pairwise row sum.
    """
    view = _synthetic_view(1500, tau, 40 + tau)
    new, old, state = _coefficient_pair(view, tau)
    _assert_same(new, old)
    # Nonzero witness: the products the packing moves carry weight.
    assert all(np.any(block != 0.0) for block in new.r) and np.any(new.l[-1] != 0.0)
    ours = drift.clever_covariates(state, new, tau, GB)
    theirs = _baseline_clever_covariates(state, old, tau, GB)
    assert _covariate_bytes(ours) == _covariate_bytes(theirs)


def test_summing_the_packed_block_alone_is_seen() -> None:
    """Mutation control: the row sum over the packed block, without the full-width scratch,
    is not the baseline's sum at tau 9."""
    tau = 9
    view = _synthetic_view(1500, tau, 49)
    new, old, state = _coefficient_pair(view, tau)
    theirs = _baseline_clever_covariates(state, old, tau, GB)
    raw = state.pi(tau)
    pi = drift.bound(raw, *GB)
    h_r = np.zeros_like(theirs.h_r)
    for k in range(tau):
        weight = raw[:, k : k + 1] / (pi[:, k + 1 : k + 2] * pi[:, 1:])
        h_r[:, k] = (new.r[k] * weight[:, k:]).sum(axis=1)
    np.testing.assert_allclose(h_r, theirs.h_r, rtol=1e-12)  # the same value to rounding
    assert h_r.tobytes() != theirs.h_r.tobytes()  # but not the same bits


def test_skipping_the_leading_zero_columns_is_seen(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mutation control: a scratch whose leading columns are not rewritten for each k (stale
    products from the previous k left in them) changes H_R."""
    tau = 9
    view = _synthetic_view(1500, tau, 50)
    new, old, state = _coefficient_pair(view, tau)
    theirs = _baseline_clever_covariates(state, old, tau, GB)
    original = np.multiply

    def skip_zero_writes(a: Any, b: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(a, float) and a == 0.0 and "out" in kwargs:
            return kwargs["out"]
        return original(a, b, *args, **kwargs)

    monkeypatch.setattr(drift.np, "multiply", skip_zero_writes)
    ours = drift.clever_covariates(state, new, tau, GB)
    monkeypatch.undo()
    assert ours.h_r.tobytes() != theirs.h_r.tobytes()


def test_the_packed_products_hold_tau_tau_plus_one_columns() -> None:
    """Memory witness (X168-F7): ``a``, ``c``, ``r`` and ``l`` own exactly
    8 n (tau (tau + 1) + 2 tau) bytes, 180 n floats at tau 12; the full-width layout held
    2 n tau^2 + 2 n tau, 312 n floats."""
    n, tau = 2000, 12
    new, old, _ = _coefficient_pair(_synthetic_view(n, tau, 60), tau)
    arrays = [new.a, new.c, *new.r, *new.l]
    assert all(array.base is None for array in arrays)  # owned, not views of a full array
    assert sum(array.nbytes for array in arrays) == 8 * n * (tau * (tau + 1) + 2 * tau)
    assert sum(array.nbytes for array in [old.a, old.c, *old.r, *old.l]) == 8 * n * 312


def test_the_reductions_die_before_the_targeting_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    """``target_drift`` holds no reference to its ``_Reductions`` once eq. (9) is formed."""
    refs: list[weakref.ref[drift._Reductions]] = []
    alive: list[bool] = []
    fit_original, covariates_original = drift.fit_coefficients, drift.clever_covariates

    def fit_spy(reductions: drift._Reductions, *args: Any, **kwargs: Any) -> Any:
        refs.append(weakref.ref(reductions))
        return fit_original(reductions, *args, **kwargs)

    def covariates_spy(*args: Any, **kwargs: Any) -> Any:
        gc.collect()
        alive.append(refs[-1]() is not None)
        return covariates_original(*args, **kwargs)

    monkeypatch.setattr(drift, "fit_coefficients", fit_spy)
    monkeypatch.setattr(drift, "clever_covariates", covariates_spy)
    drift.target_drift(
        _synthetic_view(800, 6, 70),
        6,
        label="a1",
        g_bounds=GB,
        max_iter=5,
        n_folds=2,
        warn=False,
        regress=_regress,
    )
    assert alive and not any(alive)


@pytest.mark.filterwarnings("ignore::cleverly.SparseInfluenceWarning")
def test_the_previous_fit_dies_before_the_next_horizon(monkeypatch: pytest.MonkeyPatch) -> None:
    """``run_drift`` drops each horizon's ``DriftFit`` before the next horizon's loop."""
    fits: list[weakref.ref[drift.DriftFit]] = []
    alive_at_entry: list[bool] = []
    original = drift.target_drift

    def spy(*args: Any, **kwargs: Any) -> drift.DriftFit:
        gc.collect()
        alive_at_entry.append(bool(fits) and fits[-1]() is not None)
        fit = original(*args, **kwargs)
        fits.append(weakref.ref(fit))
        return fit

    monkeypatch.setattr(drift, "target_drift", spy)
    SurvivalDRTMLE(
        ARMS,
        reference="a0",
        horizons=(2, 4),
        outcome_learner=glm(),
        treatment_learner=glm(),
        censoring_learner=glm(),
        n_folds=2,
        random_state=0,
    ).fit(container(sample_frame(400, 31, n_times=4)))
    assert len(alive_at_entry) == 4 and not any(alive_at_entry)
