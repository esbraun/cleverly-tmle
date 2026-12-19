"""The table-free pooled hazard learner fits the table's logistic model (X142 Part I-a).

:class:`~cleverly.learners.PooledHazardLogistic` fits the binned density's pooled hazard model
from the units' covariates and bins, without the long table. Every check compares it with
scikit-learn's ``newton-cholesky`` at ``tol=1e-14`` on the explicit table
(:func:`~cleverly.learners.density._long_expansion`), the exact optimum of the same objective.
The fixtures carry the nonzero witnesses the plan names (rows/X142/remaining/I/plan.md):

- units in the last bin, every record of which has no event, so a dropped risk mask or an
  own-bin record read as ``y = 0`` moves the fit;
- unequal weights, some of them zero;
- a penalty strong enough (``C = 0.05``) that scaling it by ``n`` moves the coefficients, and a
  baseline hazard far from one half (log-odds about -4), so a penalized intercept moves them;
- training folds where no unit reaches the top bins, so prediction there extrapolates through
  the index.
"""

from __future__ import annotations

import pickle
import tracemalloc
import warnings
from typing import Any, cast

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly import _ratio_route as route_module
from cleverly.exceptions import ConvergenceWarning, MethodConfigurationError
from cleverly.learners import Folds, PooledHazardLogistic, fit_conditional_density, make_folds
from cleverly.learners import density as density_module
from cleverly.learners._fitting import clone_learner
from cleverly.learners._sklearn_logistic import ALPHA_PENALTY
from cleverly.learners._training_share import _TrainingShare
from cleverly.learners.pooled_hazard import (
    fit_hazard_learner,
    is_table_free,
    table_free_bytes,
)
from cleverly.learners.screeners import ScreenedLearner, learner_for_rows
from cleverly.longitudinal._memory_guard import LongitudinalMemoryError

RTOL, ATOL = 1e-6, 1e-8


class _Reference(LogisticRegression):
    """scikit-learn's exact Newton fit, the reference of every comparison."""


class _IndexReference(LogisticRegression):
    """The reference on the index-only design."""

    bin_design = "index"


def _reference(C: float, index_only: bool = False) -> LogisticRegression:
    kind = _IndexReference if index_only else _Reference
    penalty = {"alpha": 0.0 if np.isinf(C) else 1.0 / C} if ALPHA_PENALTY else {"C": C}
    return kind(solver="newton-cholesky", tol=1e-14, max_iter=1000, **penalty)


def _draw(
    n: int, p: int, k: int, *, weights: bool, seed: int = 0, baseline: float = -1.5
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Covariates, bins with a covariate-dependent hazard, and unequal weights (some zero)."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, p))
    slope = rng.normal(size=p) * 0.6
    hazard = 1.0 / (1.0 + np.exp(-(baseline + x @ slope)))
    bins = np.minimum(rng.geometric(hazard) - 1, k)
    s = None
    if weights:
        s = rng.uniform(0.2, 3.0, size=n)
        s[rng.random(n) < 0.05] = 0.0
    return x, bins.astype(np.int64), s


def _table_fit(
    x: np.ndarray, bins: np.ndarray, k: int, s: np.ndarray | None, C: float, index_only: bool
) -> tuple[LogisticRegression, bool]:
    """The reference on the table; without a penalty, one-hot drops the collinear index."""
    design, target, source = density_module._long_expansion(x, bins, k, index_only)
    drop = np.isinf(C) and not index_only
    if drop:
        design = np.delete(design, x.shape[1], axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = _reference(C, index_only).fit(
            design, target, sample_weight=None if s is None else s[source]
        )
    return model, drop


def _table_hazards(
    model: LogisticRegression, x: np.ndarray, k: int, index_only: bool, drop: bool
) -> np.ndarray:
    columns = []
    for b in range(k):
        block = density_module._bin_block(np.full(x.shape[0], b, dtype=np.int64), k, index_only)
        design = np.column_stack([x, block])
        if drop:
            design = np.delete(design, x.shape[1], axis=1)
        columns.append(model.predict_proba(design)[:, 1])
    return np.column_stack(columns)


CASES = [
    # n, p, K, weights, C, index-only
    (200, 1, 3, False, 1.0, False),
    (200, 5, 12, True, 0.05, False),
    (2000, 1, 40, True, 1.0, False),
    (2000, 5, 12, True, 0.05, True),
    (2000, 5, 40, False, 1.0, True),
    (2000, 5, 12, True, np.inf, True),
    (2000, 1, 3, True, np.inf, False),
    (2000, 5, 12, False, np.inf, False),
]


@pytest.mark.parametrize(("n", "p", "k", "weighted", "C", "index_only"), CASES)
def test_the_fit_is_the_table_fit(
    n: int, p: int, k: int, weighted: bool, C: float, index_only: bool
) -> None:
    x, bins, s = _draw(n, p, k, weights=weighted, seed=n + p + k)
    assert (bins == k).any(), "the fixture must hold units with no event"
    model = PooledHazardLogistic(
        C=C, tol=1e-12, bin_design="index" if index_only else None
    ).fit_hazards(x, bins, k, s)
    reference, drop = _table_fit(x, bins, k, s, C, index_only)
    np.testing.assert_allclose(
        model.predict_hazards(x), _table_hazards(reference, x, k, index_only, drop), rtol=RTOL
    )
    if not drop:
        np.testing.assert_allclose(
            np.r_[model.intercept_, model.coef_[0]],
            np.r_[reference.intercept_, reference.coef_[0]],
            rtol=RTOL,
            atol=ATOL,
        )
    # The coefficients over the table's columns predict on the table as the hazards do.
    design, _, source = density_module._long_expansion(x, bins, k, index_only)
    at = model.predict_hazards(x)[source, design[:, p].astype(int)]
    np.testing.assert_allclose(model.predict_proba(design)[:, 1], at, rtol=1e-12)


def test_a_penalized_intercept_and_an_n_scaled_penalty_would_move_the_fit() -> None:
    """The witness of the two penalty mutations: a rare event and a strong penalty."""
    x, bins, s = _draw(2000, 3, 12, weights=True, seed=7, baseline=-4.0)
    model = PooledHazardLogistic(C=0.05, tol=1e-12).fit_hazards(x, bins, 12, s)
    reference, _ = _table_fit(x, bins, 12, s, 0.05, False)
    assert model.intercept_[0] < -3.0
    np.testing.assert_allclose(model.intercept_, reference.intercept_, rtol=RTOL)
    np.testing.assert_allclose(model.coef_[0], reference.coef_[0], rtol=RTOL, atol=ATOL)


def test_unreached_top_bins_extrapolate_through_the_index() -> None:
    x, bins, s = _draw(600, 2, 20, weights=True, seed=3)
    bins = np.minimum(bins, 14)
    model = PooledHazardLogistic(tol=1e-12).fit_hazards(x, bins, 20, s)
    reference, _ = _table_fit(x, bins, 20, s, 1.0, False)
    np.testing.assert_allclose(
        model.predict_hazards(x), _table_hazards(reference, x, 20, False, False), rtol=RTOL
    )
    # The indicators of bins no unit reached are zero, so those hazards follow c + d b.
    assert np.all(model.coef_[0, 2 + 15 :] == pytest.approx(0.0, abs=1e-12))


def test_unreached_bins_without_a_penalty_take_the_last_reached_hazard() -> None:
    x, bins, s = _draw(800, 2, 10, weights=True, seed=6)
    bins = np.minimum(bins, 6)
    assert s is not None
    with pytest.warns(ConvergenceWarning) as caught:
        model = PooledHazardLogistic(C=np.inf, tol=1e-12).fit_hazards(x, bins, 10, s)
    messages = [str(entry.message) for entry in caught]
    assert any("reaches bin(s) 7 to 9" in text for text in messages)
    # The last reached bin holds only events (no unit is censored), which warns too.
    assert any("bin(s) 6 hold no event, or only events" in text for text in messages)
    hazards = model.predict_hazards(x)
    np.testing.assert_allclose(hazards[:, 7:], np.repeat(hazards[:, 6:7], 3, axis=1))
    # The reached bins are the table fit's, without the index or the unreached indicators.
    design, target, source = density_module._long_expansion(x, bins, 7)
    reference = _reference(np.inf).fit(np.delete(design, 2, axis=1), target, s[source])
    expected = _table_hazards(reference, x, 7, False, True)
    np.testing.assert_allclose(hazards[:, :7], expected, rtol=RTOL)


def test_a_line_search_with_no_decrease_warns(monkeypatch: pytest.MonkeyPatch) -> None:
    from cleverly.learners import pooled_hazard

    monkeypatch.setattr(pooled_hazard, "_ARMIJO", 1e6)
    x, bins, _ = _draw(300, 2, 5, weights=False)
    with pytest.warns(ConvergenceWarning, match="line search found no decrease"):
        PooledHazardLogistic().fit_hazards(x, bins, 5)


def test_an_event_free_bin_without_a_penalty_warns() -> None:
    x, bins, _ = _draw(400, 2, 8, weights=False, seed=5)
    bins[bins == 3] = 4
    with pytest.warns(ConvergenceWarning, match=r"bin\(s\) 3 hold no event"):
        PooledHazardLogistic(C=np.inf).fit_hazards(x, bins, 8)


def test_plain_fit_is_a_logistic_regression() -> None:
    rng = np.random.default_rng(2)
    x = rng.normal(size=(500, 4))
    y = np.where(rng.random(500) < 1 / (1 + np.exp(-x[:, 0])), "b", "a")
    s = rng.uniform(0.5, 2.0, size=500)
    for C in (1.0, 0.05, np.inf):
        model = PooledHazardLogistic(C=C, tol=1e-12).fit(x, y, sample_weight=s)
        reference = _reference(C).fit(x, y, sample_weight=s)
        np.testing.assert_allclose(model.coef_, reference.coef_, rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(model.intercept_, reference.intercept_, rtol=RTOL)
        np.testing.assert_array_equal(model.classes_, reference.classes_)
        np.testing.assert_allclose(model.predict_proba(x), reference.predict_proba(x), rtol=RTOL)


def test_plain_fit_on_a_collinear_table_warns_and_reaches_the_hazards() -> None:
    x, bins, s = _draw(800, 2, 6, weights=True, seed=11)
    assert s is not None
    design, target, source = density_module._long_expansion(x, bins, 6)
    with pytest.warns(ConvergenceWarning, match="Hessian is singular"):
        model = PooledHazardLogistic(C=np.inf, tol=1e-12).fit(design, target, s[source])
    reference, drop = _table_fit(x, bins, 6, s, np.inf, False)
    np.testing.assert_allclose(
        model.predict_proba(design)[:, 1],
        _table_hazards(reference, x, 6, False, drop)[source, design[:, 2].astype(int)],
        rtol=1e-5,
    )


def test_it_clones_and_pickles() -> None:
    learner = PooledHazardLogistic(C=0.3, tol=1e-9, max_iter=17, bin_design="index")
    clone = clone_learner(learner)
    assert clone.get_params() == learner.get_params()
    x, bins, _ = _draw(200, 2, 5, weights=False)
    fitted = pickle.loads(pickle.dumps(clone.fit_hazards(x, bins, 5)))
    assert fitted.predict_hazards(x).shape == (200, 5)
    assert fitted.cleverly_learner_family == "donsker"


def test_the_type_test_reads_through_the_wrappers_and_not_an_attribute() -> None:
    class _Screen:
        def support(self, rows: Any = None) -> np.ndarray:
            return np.array([True, False, True])

    inner = PooledHazardLogistic()
    assert is_table_free(inner)
    assert is_table_free(_TrainingShare(ScreenedLearner(inner, cast(Any, _Screen()))))
    assert is_table_free(ScreenedLearner(_TrainingShare(inner), cast(Any, _Screen())))
    assert not is_table_free(ScreenedLearner(LogisticRegression(), cast(Any, _Screen())))
    assert not is_table_free(LogisticRegression())


# ------------------------------------------------------------------ wrappers


def _thin_table_fit(
    share: _TrainingShare,
    x: np.ndarray,
    bins: np.ndarray,
    k: int,
    s: np.ndarray,
    units: np.ndarray,
    groups: np.ndarray | None,
) -> _TrainingShare:
    """The share refit on the table, as the density fits every other learner."""
    design, target, source = density_module._long_expansion(x, bins, k)
    return share.fit(
        design,
        target,
        s[source],
        groups=None if groups is None else groups[source],
        units=units[source],
    )


@pytest.mark.parametrize("kind", ["units", "clusters", "strata", "design"])
@pytest.mark.parametrize("share", [0.5, 0.02])
def test_a_share_refit_keeps_the_units_the_table_refit_keeps(kind: str, share: float) -> None:
    x, bins, s = _draw(600, 3, 10, weights=True, seed=13)
    assert s is not None
    units = np.arange(600, dtype=np.int64) * 2 + 1
    groups = (np.arange(600) // 7).astype(np.int64) if kind == "clusters" else None
    draw = np.random.default_rng(8)
    extra: dict[str, Any] = {}
    if kind == "strata":
        extra["unit_strata"] = draw.integers(0, 3, 1200)
    elif kind == "design":
        extra["unit_groups"] = np.arange(1200) // 5
        extra["unit_strata"] = draw.integers(0, 2, 240)
    wrapped = _TrainingShare(PooledHazardLogistic(tol=1e-12), share=share, seed=4, **extra)
    free = fit_hazard_learner(wrapped, x, bins, 10, s, units=units, groups=groups)
    table = _thin_table_fit(clone_learner(wrapped), x, bins, 10, s, units, groups)
    assert free.padded_units_ == table.padded_units_
    assert free.n_trained_ == table.n_trained_
    design, _, _ = density_module._long_expansion(x, bins, 10)
    np.testing.assert_allclose(
        free.predict_proba(design), table.predict_proba(design), rtol=RTOL, atol=ATOL
    )
    np.testing.assert_allclose(
        density_module._hazard_matrix(free, x, 10),
        density_module._hazard_matrix(table, x, 10),
        rtol=RTOL,
    )


class _FixedScreen:
    """A screen whose support depends on the training units, as a fold's screen does."""

    def support(self, rows: Any = None) -> np.ndarray:
        keep = np.array([True, False, True, True])
        if rows is not None and int(np.min(rows)) > 0:
            keep[3] = False
        return keep


@pytest.mark.parametrize("order", ["screen", "screen-share"])
def test_a_screened_fit_is_the_fit_on_the_screened_table(order: str) -> None:
    x, bins, s = _draw(500, 4, 8, weights=True, seed=17)
    assert s is not None
    rows = np.arange(1, 501, dtype=np.int64)
    base = PooledHazardLogistic(tol=1e-12)
    screen = cast(Any, _FixedScreen())
    learner: Any = {
        "screen": ScreenedLearner(base, screen),
        "screen-share": ScreenedLearner(_TrainingShare(base, share=0.6, seed=1), screen),
    }[order]
    free = fit_hazard_learner(learner, x, bins, 8, s, units=rows)
    kept = np.arange(500)
    if order != "screen":
        thinned = _TrainingShare(base, share=0.6, seed=1)._rows(
            bins, None, rows, [bins >= 1, bins <= 7]
        )
        assert thinned is not None and thinned.size < 500
        kept = thinned
    # The screen is outermost (a share wraps the template, the fit screens it): it reads
    # every training unit, and the share then thins them.
    support = screen.support(rows)
    expected = clone_learner(base).fit_hazards(x[kept][:, support], bins[kept], 8, s[kept])
    np.testing.assert_allclose(
        free.predict_hazards(x), expected.predict_hazards(x[:, support]), rtol=RTOL
    )
    if order == "screen":
        # The table route gives the same model through its screen pipeline.
        design, target, source = density_module._long_expansion(x, bins, 8)
        pipeline = learner_for_rows(ScreenedLearner(_reference(1.0), screen), rows, design.shape[1])
        pipeline.fit(design, target, model__sample_weight=s[source])
        np.testing.assert_allclose(
            density_module._hazard_matrix(free, x, 8),
            density_module._hazard_matrix(pipeline, x, 8),
            rtol=RTOL,
        )


# ------------------------------------------------------------------ the density


@pytest.mark.parametrize("index_only", [False, True], ids=["one-hot", "index"])
def test_the_density_is_the_table_density(index_only: bool) -> None:
    rng = np.random.default_rng(23)
    w = rng.normal(size=(900, 3))
    a = w @ np.array([0.6, -0.3, 0.2]) + rng.normal(size=900)
    weights = rng.uniform(0.5, 2.0, size=900)
    folds = make_folds(900, n_folds=3, random_state=0)
    design = "index" if index_only else None
    free, _ = fit_conditional_density(
        PooledHazardLogistic(tol=1e-12, bin_design=design), w, a, weights, folds, n_bins=12
    )
    table, _ = fit_conditional_density(_reference(1.0, index_only), w, a, weights, folds, n_bins=12)
    np.testing.assert_allclose(
        free.bin_probabilities, table.bin_probabilities, rtol=RTOL, atol=1e-12
    )


@pytest.mark.parametrize("levels", [2, 3])
def test_a_vector_node_matches_the_table_learner(levels: int) -> None:
    """A dose beside a categorical component: the dose density without the table, and the
    cells by the same learner (binary by its own solver, three cells multinomial)."""
    import pandas as pd

    from cleverly.data import CausalData
    from cleverly.estimators import TMLE
    from cleverly.interventions import JointPolicy, Shift

    rng = np.random.default_rng(0)
    n = 600
    w = rng.normal(size=n)
    f = rng.integers(0, levels, n).astype(float)
    d = w + f + rng.normal(size=n)
    y = (rng.random(n) < 1 / (1 + np.exp(-0.3 * d))).astype(float)
    frame = pd.DataFrame({"W": w, "F": f, "D": d, "Y": y})
    data = _quiet(
        lambda: CausalData.from_frame(
            frame, outcome="Y", treatment=["D", "F"], covariates=["W"], continuous_treatment=["D"]
        )
    )

    def fit(learner: Any) -> Any:
        policy = JointPolicy("up", components={"D": Shift(0.5, cap=20.0)}, policy_kind="known")
        return _quiet(
            lambda: (
                TMLE(
                    policies=[policy],
                    outcome_learner=LogisticRegression(),
                    treatment_learner=learner,
                    density_bins=8,
                    random_state=0,
                )
                .fit(data)
                .single()
            )
        )

    free = fit(PooledHazardLogistic(tol=1e-12))
    table = fit(_reference(1.0))
    for key, estimate in table.estimates.items():
        assert free.estimates[key].psi == pytest.approx(estimate.psi, rel=RTOL)


def test_three_classes_fit_the_multinomial_logistic_regression() -> None:
    rng = np.random.default_rng(4)
    x = rng.normal(size=(400, 3))
    y = rng.integers(0, 3, 400).astype(float)
    s = rng.uniform(0.5, 2.0, 400)
    for C in (0.5, np.inf):
        model = PooledHazardLogistic(C=C, tol=1e-12).fit(x, y, sample_weight=s)
        reference = _reference(C).fit(x, y, sample_weight=s)
        np.testing.assert_allclose(model.predict_proba(x), reference.predict_proba(x), rtol=RTOL)
        np.testing.assert_array_equal(model.predict(x), reference.predict(x))


def test_the_hazard_matrix_reads_the_fitted_hazards() -> None:
    """A model fitted without the table predicts from the covariates, never from a table."""
    x, bins, _ = _draw(300, 2, 6, weights=False)
    model = PooledHazardLogistic().fit_hazards(x, bins, 6)
    expected = model.predict_hazards(x)

    def refuse(_: Any) -> Any:
        raise AssertionError("predicted on a table")

    model.predict_proba = refuse  # type: ignore[method-assign, assignment]
    np.testing.assert_array_equal(density_module._hazard_matrix(model, x, 6), expected)


def test_the_fit_builds_no_table_and_stays_under_its_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The fit and its prediction, up to the density's reading, stay within the guard's term.

    The reading after them is counted by its own term, as on the table route.
    """
    rng = np.random.default_rng(29)
    n, p, bins_wanted = 50_000, 20, 40
    w = rng.normal(size=(n, p))
    a = w[:, 0] + rng.normal(size=n)
    folds = Folds.single(n)
    mechanism, _, _ = density_module.density_fit_memory(
        PooledHazardLogistic(), a, [folds], p, n_bins=bins_wanted
    )
    grid = density_module._grid(a, None, bins_wanted, None, None)
    records, columns, _ = density_module._table_size(LogisticRegression(), p, grid, None)
    seen: list[int] = []
    original = density_module.ConditionalDensity

    class _Spy(original):  # type: ignore[misc, valid-type]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            seen.append(tracemalloc.get_traced_memory()[1])
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(density_module, "ConditionalDensity", _Spy)
    tracemalloc.start()
    try:
        fit_conditional_density(PooledHazardLogistic(), w, a, np.ones(n), folds, n_bins=40)
    finally:
        tracemalloc.stop()
    peak = seen[0]
    assert peak <= mechanism < 1.5 * peak
    assert peak < records * columns * 8 / 2
    fit = table_free_bytes(n, p, grid.n_hazards) + 8 * n * grid.n_total
    assert fit < records * columns * 8 / 10
    assert mechanism >= fit


def test_the_guard_counts_the_table_free_fit() -> None:
    rng = np.random.default_rng(31)
    a = rng.normal(size=2000)
    grid = density_module._grid(a, None, 20, None, None)
    with pytest.raises(MethodConfigurationError, match="table-free hazard fit"):
        density_module._refuse_unaffordable(
            1, 1, 2000, grid.n_total, 5, False, table_free=True, retained=1 << 62
        )
    table = density_module._table_at(PooledHazardLogistic(), 5, grid, None)
    assert table is not None
    bins = density_module.bin_edges(a, 10).size - 1
    assert table(10) == density_module._table_free_density(2000, 5, bins, 1)
    assert table(10) >= table_free_bytes(2000, 5, bins - 1) + 8 * 2000 * bins


# ------------------------------------------------------------------ the estimators


def _quiet(build: Any) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return build()


def test_a_point_tmle_dose_fit_matches_the_table_fit() -> None:
    from cleverly.datasets import make_shift_dose
    from cleverly.estimators import TMLE
    from cleverly.interventions import Shift

    frame, _ = make_shift_dose(n=400, seed=0)

    def fit(learner: Any, ratio: Any, bins: int | None) -> Any:
        return _quiet(
            lambda: (
                TMLE(
                    policies=[Shift(0.5, cap=5.0)],
                    outcome_learner=LinearRegression(),
                    treatment_learner=learner,
                    ratio=ratio,
                    density_bins=bins,
                    cross_fit=False,
                    simultaneous=False,
                    random_state=0,
                )
                .fit(frame, outcome="Y", treatment="A")
                .single()
            )
        )

    for bins in (8, None):
        free = fit(PooledHazardLogistic(tol=1e-12), None, bins)
        table = fit(_reference(1.0), "density", bins)
        assert free.config.ratio_route.route == "density"
        if bins is None:
            # The policy on a continuous dose resolves to the density for this learner.
            assert free.config.ratio_route.reason == route_module.TABLE_FREE
        for key, estimate in table.estimates.items():
            assert free.estimates[key].psi == pytest.approx(estimate.psi, rel=RTOL)
    with pytest.raises(MethodConfigurationError, match="table-free hazard learner"):
        TMLE(
            policies=[Shift(0.5, cap=5.0)],
            ratio="classifier",
            treatment_learner=PooledHazardLogistic(),
        )


def test_a_longitudinal_mtp_fit_matches_the_table_fit() -> None:
    from cleverly.longitudinal import LTMLE
    from tests.studies import longitudinal_mtp_common as panel_law

    frame = panel_law.sample_continuous(300, 0)

    def fit(learner: Any, ratio: Any, **extra: Any) -> Any:
        return _quiet(
            lambda: LTMLE(
                {"natural": panel_law.NATURAL, "up": panel_law.UP},
                reference="natural",
                outcome_learner=LogisticRegression(max_iter=1000),
                pseudo_learner=LinearRegression(),
                treatment_learner=learner,
                n_folds=1,
                ratio=ratio,
                simultaneous=False,
                random_state=0,
                **extra,
            ).fit(
                frame,
                outcome="Y",
                treatment=["A1", "A2"],
                baseline=["W"],
                time_varying=[[], ["L2"]],
                continuous_treatment=["A1", "A2"],
            )
        )

    free = fit(PooledHazardLogistic(tol=1e-12), None)
    table = fit(_reference(1.0), "density")
    for key, estimate in table.estimates.items():
        assert free.estimates[key].psi == pytest.approx(estimate.psi, rel=RTOL)
    # The table-free families count the fit (X142 part I-b): the refusal names another
    # treatment learner for the classifier route and no longer says it counts a table.
    for design in (None, "index"):
        with pytest.raises(LongitudinalMemoryError) as free_refusal:
            fit(PooledHazardLogistic(bin_design=design), None, max_memory_bytes=1)
        message = str(free_refusal.value)
        assert 'ratio="classifier" with another treatment learner' in message
        assert "does not build" not in message
    # Behind a screen it keeps a table-backed family, which over-counts it, and the refusal
    # says so.
    from cleverly.learners.screeners import ScreenedLearner

    with pytest.raises(LongitudinalMemoryError) as wrapped_refusal:
        fit(ScreenedLearner(PooledHazardLogistic(), None), None, max_memory_bytes=1)
    assert "does not build" in str(wrapped_refusal.value)
    with pytest.raises(LongitudinalMemoryError) as table_refusal:
        fit(_reference(1.0), "density", max_memory_bytes=1)
    assert "PooledHazardLogistic" not in str(table_refusal.value)


def test_the_swaps_name_the_learner_on_the_classifier_route() -> None:
    from types import SimpleNamespace

    from cleverly.validation import _learner_assessment as assessment

    result = SimpleNamespace(
        config=SimpleNamespace(ratio_route=route_module.RatioRoute("classifier", "requested"))
    )
    lines = assessment._route_sentences(result, {"free": PooledHazardLogistic()})
    assert "free is a table-free hazard learner, PooledHazardLogistic" in lines[1]
    density = SimpleNamespace(
        config=SimpleNamespace(ratio_route=route_module.RatioRoute("density", "requested"))
    )
    assert len(assessment._route_sentences(density, {"free": PooledHazardLogistic()})) == 1
