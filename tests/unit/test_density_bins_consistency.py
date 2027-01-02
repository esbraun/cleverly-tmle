"""The default bin count grows with n, so the binned density ratio is consistent.

A modified treatment policy reads the ratio ``g(a - delta) / g(a)`` from a binned density.  At a
fixed bin count the ratio's error in the tail bins does not shrink as ``n`` grows: the
``longitudinal-mtp`` study found it.  The witness here gives the binned density its exact bin
probabilities, so the only error left is the grid and its reading, and checks that the tail
error falls by more than a factor of :data:`FALL` from ``n = 1,000`` to ``n = 100,000`` under the
default core count, the refined grid and the polygon reading.  Three mutations each fail it:
the core held at 20 bins, the equal-mass grid without its refinement, and a width cap read
from the whole range rather than the interior core bins.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from scipy.stats import norm

from cleverly.exceptions import MethodConfigurationError
from cleverly.learners import density as density_module
from cleverly.learners.density import (
    ConditionalDensity,
    _equal_mass_edges,
    bin_occupancy,
    default_density_bins,
    hazard_design_bytes,
)

DELTA = 0.5
#: Tail points of the standard normal dose between its 95% and 99% quantiles.
TAIL = np.linspace(norm.ppf(0.95), norm.ppf(0.99), 50)


def _tail_error(n: int, seed: int = 20261071) -> float:
    """Mean |binned ratio - true ratio| on the tail points, with exact bin probabilities."""
    dose = np.random.default_rng(seed).standard_normal(n)
    edges = density_module.bin_edges(dose, density_module.default_density_bins(n))
    probabilities = np.diff(norm.cdf(edges))
    probabilities = probabilities / probabilities.sum()
    rows = np.tile(probabilities, (TAIL.size, 1))
    density = ConditionalDensity(rows, edges, bin_occupancy(dose, edges))
    binned = density.density_at(TAIL - DELTA) / density.density_at(TAIL)
    true = norm.pdf(TAIL - DELTA) / norm.pdf(TAIL)
    return float(np.mean(np.abs(binned - true)))


def test_the_default_count_follows_the_declared_rule() -> None:
    assert default_density_bins(500) == 20
    assert default_density_bins(1_000) == 20
    assert default_density_bins(8_000) == 40
    assert default_density_bins(1_000_000) == 200
    counts = [default_density_bins(n) for n in (10**3, 10**4, 10**5, 10**6)]
    assert counts == sorted(counts) and counts[-1] > counts[0]


#: The witness's fall: the error at ``n = 100,000`` over the error at ``n = 1,000``.  Measured
#: 0.0037 with the default count, refined grid and reading; 0.041 with the core held at 20
#: bins, 0.21 on the unrefined equal-mass grid, and 0.015 with a range-based width cap.
FALL = 0.007


def test_the_tail_error_shrinks_with_n() -> None:
    small, large = _tail_error(1_000), _tail_error(100_000)
    assert large < FALL * small


def test_a_fixed_count_leaves_the_tail_error_in_place(monkeypatch: pytest.MonkeyPatch) -> None:
    """The mutation: 20 core bins at every n.  The witness above then fails."""
    monkeypatch.setattr(density_module, "default_density_bins", lambda n: 20)
    small, large = _tail_error(1_000), _tail_error(100_000)
    assert large > FALL * small


def test_the_unrefined_equal_mass_grid_fails_the_witness(monkeypatch: pytest.MonkeyPatch) -> None:
    """The mutation: no outer refinement.  The equal-mass tail bins widen with n."""
    monkeypatch.setattr(density_module, "_refine", lambda values, core: core)
    small, large = _tail_error(1_000), _tail_error(100_000)
    assert large > FALL * small


def test_a_range_based_width_cap_fails_the_witness(monkeypatch: pytest.MonkeyPatch) -> None:
    """The mutation: ``h`` read from the whole range, which the extreme doses widen."""
    monkeypatch.setattr(
        density_module, "_width_cap", lambda core: float(core[-1] - core[0]) / (core.size - 1)
    )
    small, large = _tail_error(1_000), _tail_error(100_000)
    assert large > FALL * small


def test_an_explicit_count_is_honoured() -> None:
    """``density_bins=`` set by a user is passed through unchanged."""
    from sklearn.linear_model import LogisticRegression

    from cleverly.learners import Folds
    from cleverly.learners.density import fit_conditional_density

    rng = np.random.default_rng(3)
    w = rng.standard_normal((400, 1))
    a = w[:, 0] + rng.standard_normal(400)
    folds = Folds.single(400)
    fitted, report = fit_conditional_density(
        LogisticRegression(max_iter=500), w, a, np.ones(400), folds, n_bins=7
    )
    assert report.core_bins == 7
    assert np.all(np.isin(_equal_mass_edges(a, 7, None), fitted.edges))
    default, report = fit_conditional_density(
        LogisticRegression(max_iter=500), w, a, np.ones(400), folds
    )
    assert report.core_bins == default_density_bins(400)
    assert np.all(np.isin(_equal_mass_edges(a, default_density_bins(400), None), default.edges))


def _dose_fit(n: int, **settings: object) -> object:
    from sklearn.linear_model import LogisticRegression

    from cleverly.learners import Folds
    from cleverly.learners.density import fit_conditional_density

    rng = np.random.default_rng(5)
    w = rng.standard_normal((n, 1))
    a = w[:, 0] + rng.standard_normal(n)
    return fit_conditional_density(
        LogisticRegression(max_iter=500), w, a, np.ones(n), Folds.single(n), **settings
    )


def test_the_default_grows_above_one_thousand_rows_through_the_fit() -> None:
    """The mutation: ``n_bins = 20`` in ``fit_conditional_density`` fails both checks."""
    _, diagnostics = _dose_fit(2_000)
    assert diagnostics.core_bins == default_density_bins(2_000) == 26


def test_the_default_grows_above_one_thousand_rows_through_a_tmle_fit() -> None:
    import pandas as pd
    from sklearn.linear_model import LogisticRegression

    from cleverly.estimators import TMLE
    from cleverly.interventions import Shift

    rng = np.random.default_rng(0)
    n = 2_000
    w = rng.standard_normal(n)
    a = w + rng.standard_normal(n)
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-(a + w) / 3.0))).astype(float)
    frame = pd.DataFrame({"W": w, "A": a, "Y": y})
    result = (
        TMLE(
            policies=[Shift(0.5, cap=float(a.max()))],
            outcome_learner=LogisticRegression(),
            treatment_learner=LogisticRegression(max_iter=500),
            n_folds=2,
            ratio="density",
        )
        .fit(frame, outcome="Y", treatment="A", covariates=["W"])
        .single()
    )
    assert result.nuisance.diagnostics["density"].core_bins == 26


def test_a_design_larger_than_the_free_memory_is_refused_before_allocation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The refusal names the design's size and a bin count whose design fits."""
    monkeypatch.setattr(density_module, "available_memory", lambda: 4 * 1024**2)
    with pytest.raises(MethodConfigurationError, match=r"needs 0\.\d GiB .* Pass density_bins="):
        _dose_fit(2_000)
    monkeypatch.setattr(density_module, "available_memory", lambda: None)
    _, diagnostics = _dose_fit(2_000)
    assert diagnostics.core_bins == 26


def test_the_size_estimate_matches_the_design_the_fit_builds() -> None:
    """Equal-mass bins: the estimate is within 5% of the exact table, and grows as n^(5/3)."""
    rng = np.random.default_rng(6)
    n, k = 4_000, default_density_bins(4_000)
    a = rng.standard_normal(n)
    bins = np.clip(np.digitize(a, _equal_mass_edges(a, k, None)) - 1, 0, k - 1)
    design, _, _ = density_module._long_expansion(rng.standard_normal((n, 2)), bins, k - 1)
    assert hazard_design_bytes(n, k, 2) == pytest.approx(design.nbytes, rel=0.05)
    ratio = hazard_design_bytes(80_000, default_density_bins(80_000), 2) / hazard_design_bytes(
        10_000, default_density_bins(10_000), 2
    )
    assert ratio == pytest.approx(8.0 ** (5.0 / 3.0), rel=0.15)


@pytest.mark.parametrize("edges", [None, [-3.0, -0.5, 0.5, 3.0]])
def test_zero_mass_gap_does_not_join_the_tails(edges):
    from sklearn.linear_model import LogisticRegression

    from cleverly.learners.crossfit import Folds

    a = np.r_[np.linspace(-2, -1, 500), np.linspace(1, 2, 500), 0.0]
    weights = np.ones(a.size)
    weights[-1] = -0.0

    def density(n):
        return density_module.fit_conditional_density(
            LogisticRegression(max_iter=500),
            a[:n, None] ** 2,
            a[:n],
            weights[:n],
            Folds(assignment=np.arange(n) % 5, n_folds=5),
            edges=edges,
        )[0]

    expected, actual = density(1000), density(1001)
    np.testing.assert_array_equal(actual.edges, expected.edges)
    np.testing.assert_array_equal(actual.occupied, expected.occupied)
    np.testing.assert_allclose(
        actual.bin_probabilities[:-1], expected.bin_probabilities, atol=1e-12, rtol=0
    )


def test_preview_and_fit_count_only_positive_hazard_records(monkeypatch):
    from sklearn.linear_model import LogisticRegression

    from cleverly.learners.crossfit import Folds

    a = np.r_[np.linspace(-2.0, 2.0, 1000), 7.0]
    w = np.ones(a.size)
    w[0] = 1e-100
    w[-1] = 0
    x = a[:, None] ** 2
    folds = Folds.single(a.size)
    learner = LogisticRegression(max_iter=500)
    edges = density_module.bin_edges(a[:-1], 20)
    bins = np.clip(np.digitize(a[:-1], edges) - 1, 0, len(edges) - 2)
    design, _, _ = density_module._long_expansion(x[:-1], bins, len(edges) - 2)

    def preview():
        return density_module.plan_conditional_density(learner, a, w, folds, n_covariates=1)

    def fit():
        return density_module.fit_conditional_density(learner, x, a, w, folds)[0]

    monkeypatch.setattr(density_module, "available_memory", lambda: design.nbytes - 1)
    for call in (preview, fit):
        with pytest.raises(MethodConfigurationError, match="Pass density_bins="):
            call()
    monkeypatch.setattr(density_module, "available_memory", lambda: design.nbytes + 1)
    preview()
    np.testing.assert_array_equal(fit().edges, edges)


def _excluded_doses(extra: int = 40) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A sample, and the same sample with rows of weight zero whose doses lie far outside it."""
    rng = np.random.default_rng(421_001)
    n = 400
    w = rng.normal(size=n)
    a = 2.5 + 0.5 * w + rng.normal(size=n)
    frame = pd.DataFrame(
        {
            "W": w,
            "A": a,
            "B": 2.0 + 0.3 * a + rng.normal(size=n),
            "M": np.where(rng.random(n) < 0.3, 0.0, a),
            "F": rng.integers(0, 2, n).astype(float),
            "Y": rng.binomial(1, expit(-0.8 + 0.3 * a + 0.3 * w)),
            "wt": 1.05 + 0.3 * (np.arange(n) % 3),
        }
    )
    assert extra <= n
    padding = frame.iloc[:extra].assign(wt=0.0, Y=1 - frame.Y.iloc[:extra])
    for name in ("A", "B", "M"):
        padding[name] = rng.uniform(-9.0, 14.0, extra)
    return frame, pd.concat([frame, padding], ignore_index=True)


@pytest.mark.parametrize("route", ["policy", "msm", "atoms", "joint", "LTMLE", "SDR", "panel"])
def test_excluded_doses_reach_no_decision_of_a_density_route(route: str) -> None:
    from sklearn.linear_model import LinearRegression, LogisticRegression

    from cleverly.data import CausalData
    from cleverly.estimators import TMLE
    from cleverly.exceptions import PositivityWarning
    from cleverly.interventions import JointPolicy, Scale, Shift
    from cleverly.longitudinal import LTMLE, SDR
    from cleverly.msm import MSM

    learner = LogisticRegression(C=np.inf, max_iter=5000, tol=1e-10)
    shared = {
        "outcome_learner": learner,
        "treatment_learner": learner,
        "random_state": 421,
        "simultaneous": False,
    }
    natural, up = Shift(0.0, cap=None), Shift(0.2, cap=None)
    joint = JointPolicy("up", components={"A": up}, policy_kind="known")

    def fit(frame: pd.DataFrame) -> Any:
        if route in ("LTMLE", "SDR", "panel"):
            first: Any = (["F", "A"]) if route == "panel" else "A"
            same: Any = JointPolicy("same", components={}, policy_kind="known")
            plans = (
                {"same": [same, natural], "up": [joint, up]}
                if route == "panel"
                else {"same": natural, "up": up}
            )
            return (SDR if route == "SDR" else LTMLE)(
                plans,
                reference="same",
                pseudo_learner=LinearRegression(),
                n_folds=1,
                ratio="density",
                **shared,
            ).fit(
                frame,
                outcome="Y",
                treatment=[first, "B"],
                baseline=["W"],
                time_varying=[[], []],
                continuous_treatment=["A", "B"],
                weights="wt",
            )
        declared: dict[str, Any] = {"treatment": "M" if route == "atoms" else "A"}
        if route == "joint":
            declared = {"treatment": ["F", "A"], "continuous_treatment": ["A"]}
        else:
            declared["treatment_kind"] = "continuous"
        policies = {"atoms": [Scale(1.1, cap=None)], "joint": [joint]}.get(route, [up])
        target: dict[str, Any] = (
            {"msm": MSM.linear(doses=(1.5, 2.5, 3.5))}
            if route == "msm"
            else {"policies": policies, "ratio": "density"}
        )
        data = CausalData.from_frame(frame, outcome="Y", covariates=["W"], weights="wt", **declared)
        atoms = {"dose_atoms": [0.0]} if route == "atoms" else {}
        return TMLE(**target, cross_fit=False, **shared).fit(data, **atoms).single()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PositivityWarning)
        frames = _excluded_doses()
        alone, padded = (fit(frame) for frame in frames)
    n, rows = (len(frame) for frame in frames)
    assert alone.estimates and padded.estimates.keys() == alone.estimates.keys()
    for name, expected in alone.estimates.items():
        actual = padded.estimates[name]
        assert abs(actual.psi - expected.psi) < 1e-4 * expected.std_error
        curve = np.asarray(actual.influence_curve)
        assert (curve.size, np.size(expected.influence_curve)) == (rows, n)
        np.testing.assert_array_equal(curve[n:], 0.0)
        np.testing.assert_allclose(
            curve[:n] * n / curve.size,
            expected.influence_curve,
            rtol=0,
            atol=1e-3 * np.std(expected.influence_curve),
        )
        assert actual.inference == expected.inference


@pytest.mark.parametrize("nominal", [None, 8])
def test_the_panel_bin_count_ignores_excluded_doses(nominal: int | None) -> None:
    from cleverly.longitudinal import LongitudinalData
    from cleverly.longitudinal._memory_guard import refined_bins

    alone, padded = (
        refined_bins(
            LongitudinalData.from_frame(
                frame,
                outcome="Y",
                treatment=["A", "B"],
                baseline=["W"],
                time_varying=[[], []],
                continuous_treatment=["A", "B"],
                weights="wt",
            ),
            nominal,
        )
        # As many excluded rows as others, so the default count at every row would differ too.
        for frame in _excluded_doses(extra=400)
    )
    assert padded == alone
