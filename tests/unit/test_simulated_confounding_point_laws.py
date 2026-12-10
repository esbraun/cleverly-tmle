"""The point laws of X82 part F (a) to (d) for the simulated common cause.

(a) A multi-arm treatment swaps the two arms of a declared pair in the upper latent tail.
(b) A clustered fit declares the level of the latent: one value per row, per cluster, or a
mix with a declared intra-cluster correlation.
(c) A categorical benchmark covariate calibrates as one block of its indicators, on an
unpenalized fit.
(d) Estimated observation weights stay fixed on their rows in every cell.

Each law has a witness that reads the perturbed data or the calibration directly, and a
mutation control that shows the witness can fail.
"""

from __future__ import annotations

import importlib
import warnings
from statistics import NormalDist
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from cleverly import (
    ATC,
    ATE,
    ATT,
    CausalStudy,
    CounterfactualMean,
    CrossFitting,
    OddsRatio,
    PointTreatment,
    PopulationAttributableFraction,
    PopulationAttributableRisk,
    RegimeMean,
    RiskRatio,
    TMLEMethod,
)
from cleverly.datasets import make_multi_arm
from cleverly.exceptions import CapabilityError
from cleverly.interventions import Static
from cleverly.sensitivity import ConfounderStrengthGrid, simulated_confounding
from cleverly.sensitivity.simulated_confounding import (
    NONCONVERGENCE_METHOD,
    SEPARATION_METHOD,
    _binary_calibration,
    _block_continuous_calibration,
    _continuous_calibration,
    _draw_latent,
    swapped_mechanism,
)
from tests.unit._confounding_support import forbid_draw_and_refit
from tests.unit._simulated_confounding_support import _dense_classes_separate

#: The module, which the function ``cleverly.sensitivity.simulated_confounding`` shadows.
surface_module = importlib.import_module("cleverly.sensitivity.simulated_confounding")

_IN_SAMPLE = TMLEMethod(cross_fitting=CrossFitting(enabled=False))


def _estimate(study: CausalStudy, target: Any, *, binary: bool = False) -> Any:
    return study.identify(target).estimate(
        method=_IN_SAMPLE,
        outcome_learner=LogisticRegression(max_iter=1000) if binary else LinearRegression(),
        treatment_learner=LogisticRegression(max_iter=1000),
        random_state=5,
    )


def _capture_refits(monkeypatch: pytest.MonkeyPatch, result: Any) -> list[Any]:
    """Record the data of every refit the surface runs, and run it."""
    seen: list[Any] = []
    estimator = result.estimator
    original = estimator.refit

    def refit(data: Any, *args: Any, **kwargs: Any) -> Any:
        seen.append(data)
        return original(data, *args, **kwargs)

    monkeypatch.setattr(estimator, "refit", refit)
    return seen


def _tail(latent: np.ndarray, strength: float) -> np.ndarray:
    """The published tail mask, restated without the production helper."""
    return latent >= NormalDist().inv_cdf(1.0 - strength)


# ------------------------------------------------------------------ (a) multi-arm


@pytest.fixture(scope="module")
def arms() -> Any:
    frame, _ = make_multi_arm(n=400, seed=13)
    study = CausalStudy(
        frame,
        design=PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2", "W3")),
    )
    return _estimate(study, ATE(reference="low"))


def _contrast(result: Any) -> str:
    return next(name for name in result.estimates if name.startswith("ate[high"))


GRID = ConfounderStrengthGrid(treatment=(0.0, 0.15, 0.3), outcome=(0.0, 0.2))


def test_the_pair_order_does_not_change_the_swap(arms: Any) -> None:
    """The swap reads the tail mask only, so naming ``(a, b)`` or ``(b, a)`` is one law."""
    alias = _contrast(arms)
    forward = simulated_confounding(
        arms, alias, grid=GRID, random_state=4, arm_pair=("high", "low")
    )
    backward = simulated_confounding(
        arms, alias, grid=GRID, random_state=4, arm_pair=("low", "high")
    )
    assert forward.arm_pair == ("high", "low")
    assert backward.arm_pair == ("low", "high")
    assert [cell.estimate for cell in forward.cells] == [cell.estimate for cell in backward.cells]
    moved = [cell for cell in forward.cells if cell.treatment_strength != 0.0]
    assert all(cell.estimate != forward.original_estimate for cell in moved)
    # The association reads the indicator of the first arm, so it changes sign.
    for left, right in zip(forward.cells, backward.cells, strict=True):
        assert left.induced_treatment_association == pytest.approx(
            -right.induced_treatment_association, abs=1e-12
        )


def test_a_one_way_swap_breaks_the_pair_order_witness(
    arms: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mutation control: moving arm ``a`` to ``b`` alone makes the order matter."""

    def one_way(values: np.ndarray, mask: np.ndarray, pair: tuple[float, float]) -> np.ndarray:
        out = values.copy()
        out[mask & (values == pair[0])] = pair[1]
        return out

    monkeypatch.setattr(surface_module, "_swap_arms", one_way)
    alias = _contrast(arms)
    forward = simulated_confounding(
        arms, alias, grid=GRID, random_state=4, arm_pair=("high", "low")
    )
    backward = simulated_confounding(
        arms, alias, grid=GRID, random_state=4, arm_pair=("low", "high")
    )
    gaps = [
        abs(left.estimate - right.estimate)
        for left, right in zip(forward.cells, backward.cells, strict=True)
    ]
    assert max(gaps) > 1e-3


def test_the_swap_keeps_the_third_arm_and_exchanges_the_pair(
    arms: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _capture_refits(monkeypatch, arms)
    surface = simulated_confounding(
        arms,
        _contrast(arms),
        grid=ConfounderStrengthGrid(treatment=(0.0, 0.3), outcome=(0.0,)),
        random_state=4,
    )
    data = arms.data
    latent = np.random.default_rng(surface.latent_seed).normal(size=data.n)
    high = float(data.treatment_levels.index("high"))
    low = float(data.treatment_levels.index("low"))
    mid = float(data.treatment_levels.index("medium"))
    (replacement,) = seen
    original = data.treatment
    swapped = replacement.treatment
    tail = _tail(latent, 0.3)
    third = original == mid
    assert np.array_equal(swapped[third], original[third])
    expected = original.copy()
    expected[tail & (original == high)] = low
    expected[tail & (original == low)] = high
    assert np.array_equal(swapped, expected)
    assert np.any(swapped != original)


def test_a_cycle_through_every_arm_moves_the_third_arm(
    arms: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mutation control: a ``K``-cycle in the tail fails the third-arm witness."""

    def cycle(values: np.ndarray, mask: np.ndarray, pair: tuple[float, float]) -> np.ndarray:
        out = values.copy()
        out[mask] = (values[mask] + 1.0) % 3.0
        return out

    monkeypatch.setattr(surface_module, "_swap_arms", cycle)
    seen = _capture_refits(monkeypatch, arms)
    simulated_confounding(
        arms,
        _contrast(arms),
        grid=ConfounderStrengthGrid(treatment=(0.0, 0.3), outcome=(0.0,)),
        random_state=4,
    )
    mid = float(arms.data.treatment_levels.index("medium"))
    third = arms.data.treatment == mid
    assert np.any(seen[0].treatment[third] != arms.data.treatment[third])


def test_an_arm_mean_needs_its_pair_and_a_pair_must_match_the_contrast(arms: Any) -> None:
    alias = _contrast(arms)
    with pytest.raises(ValueError, match="disagrees with the contrast"):
        simulated_confounding(arms, alias, grid=GRID, arm_pair=("medium", "low"))
    with pytest.raises(ValueError, match="names two different arms"):
        simulated_confounding(arms, alias, grid=GRID, arm_pair=("high", "high"))
    with pytest.raises(ValueError, match="names two different arms"):
        simulated_confounding(arms, alias, grid=GRID, arm_pair=("high", "absent"))


def test_an_arm_mean_of_a_multi_arm_fit_swaps_its_declared_pair() -> None:
    frame, _ = make_multi_arm(n=400, seed=13)
    study = CausalStudy(
        frame,
        design=PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2", "W3")),
    )
    result = _estimate(study, CounterfactualMean(treatment="high"))
    (alias,) = result.estimates
    with pytest.raises(ValueError, match="pass arm_pair="):
        simulated_confounding(result, alias, grid=GRID)
    surface = simulated_confounding(
        result, alias, grid=GRID, random_state=4, arm_pair=("high", "medium")
    )
    assert surface.complete
    assert surface.arm_pair == ("high", "medium")


_MULTI_ARM_TARGETS = (
    ("att", lambda: ATT(reference="low"), "gaussian"),
    ("atc", lambda: ATC(reference="low"), "gaussian"),
    ("rr", lambda: RiskRatio(reference="low"), "binomial"),
    ("or", lambda: OddsRatio(reference="low"), "binomial"),
    ("par", lambda: PopulationAttributableRisk(reference="low"), "binomial"),
    ("paf", lambda: PopulationAttributableFraction(reference="low"), "binomial"),
    ("regime", lambda: RegimeMean((Static("high", name="h"),)), "gaussian"),
)


@pytest.mark.parametrize(("label", "target", "family"), _MULTI_ARM_TARGETS, ids=lambda v: v)
def test_every_arm_target_of_a_multi_arm_fit_runs_its_declared_pair(
    label: str, target: Any, family: str
) -> None:
    """Each eligible target reads the swap, and a nonzero cell moves its estimate."""
    frame, _ = make_multi_arm(n=300, seed=13, family=family)
    study = CausalStudy(
        frame,
        design=PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2", "W3")),
    )
    result = _estimate(study, target(), binary=family == "binomial")
    alias = next(name for name in result.estimates if "medium" not in name)
    grid = ConfounderStrengthGrid(treatment=(0.0, 0.25), outcome=(0.0,))
    surface = simulated_confounding(
        result, alias, grid=grid, random_state=4, arm_pair=("high", "low")
    )
    assert surface.complete, label
    zero, moved = surface.cells
    assert zero.estimate == pytest.approx(surface.original_estimate, rel=1e-10, abs=1e-12)
    assert moved.estimate != pytest.approx(surface.original_estimate, rel=1e-6, abs=1e-9)


def test_the_swapped_mechanism_mixes_the_pair_and_keeps_the_rest() -> None:
    """The known mechanism of the swap, ``(1 - s) g_a + s g_b``, on a fixed matrix."""
    declared = np.array([[0.2, 0.3, 0.5], [0.6, 0.1, 0.3]])
    out = swapped_mechanism(declared, 0.25, (0, 2))
    assert out[:, 0] == pytest.approx(0.75 * declared[:, 0] + 0.25 * declared[:, 2])
    assert out[:, 2] == pytest.approx(0.75 * declared[:, 2] + 0.25 * declared[:, 0])
    assert np.array_equal(out[:, 1], declared[:, 1])
    assert out.sum(axis=1) == pytest.approx(1.0)


def test_a_known_multi_arm_mechanism_is_carried_into_each_swapped_cell(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(3)
    n = 360
    w = rng.normal(size=n)
    probabilities = np.column_stack((np.full(n, 0.3), np.full(n, 0.3), np.full(n, 0.4)))
    codes = np.array([rng.choice(3, p=row) for row in probabilities])
    labels = np.array(["a", "b", "c"])[codes]
    frame = pd.DataFrame(
        {
            "W": w,
            "A": labels,
            "Y": w + codes + rng.normal(size=n),
            "pa": probabilities[:, 0],
            "pb": probabilities[:, 1],
            "pc": probabilities[:, 2],
        }
    )
    study = CausalStudy(
        frame,
        design=PointTreatment(
            outcome="Y",
            treatment="A",
            adjustment=("W",),
            treatment_probabilities={"a": "pa", "b": "pb", "c": "pc"},
        ),
    )
    result = _estimate(study, ATE(reference="a"))
    alias = next(name for name in result.estimates if name.startswith("ate[c"))
    seen = _capture_refits(monkeypatch, result)
    surface = simulated_confounding(
        result,
        alias,
        grid=ConfounderStrengthGrid(treatment=(0.0, 0.2), outcome=(0.0,)),
        random_state=4,
    )
    assert surface.known_mechanism_carried
    (replacement,) = seen
    carried = np.asarray(replacement.known_treatment.values)
    first, second = (result.data.treatment_levels.index(arm) for arm in ("c", "a"))
    expected = probabilities.copy()
    expected[:, first] = 0.8 * probabilities[:, first] + 0.2 * probabilities[:, second]
    expected[:, second] = 0.8 * probabilities[:, second] + 0.2 * probabilities[:, first]
    assert carried == pytest.approx(expected, abs=1e-12)


# ------------------------------------------------------------------ (b) latent level


def _clustered_frame(*, constant_treatment: bool, seed: int = 9) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    clusters = np.repeat(np.arange(40), 8)
    n = clusters.size
    w = rng.normal(size=n)
    if constant_treatment:
        a = rng.binomial(1, 0.5, size=40)[clusters]
    else:
        a = rng.binomial(1, 1 / (1 + np.exp(-w)))
    y = w + a + rng.normal(size=40)[clusters] + rng.normal(size=n)
    return pd.DataFrame({"W": w, "A": a, "Y": y, "cl": clusters})


def _clustered_fit(*, constant_treatment: bool) -> Any:
    study = CausalStudy(
        _clustered_frame(constant_treatment=constant_treatment),
        design=PointTreatment(outcome="Y", treatment="A", adjustment=("W",), cluster="cl"),
    )
    return _estimate(study, ATE())


def test_a_cluster_latent_is_constant_within_each_cluster() -> None:
    cluster = np.repeat(np.arange(5), 4)
    latent = _draw_latent(cluster.size, 11, cluster, "cluster", None)
    for code in range(5):
        assert np.unique(latent[cluster == code]).size == 1
    assert np.unique(latent).size == 5


def test_a_mixed_latent_is_the_declared_composition() -> None:
    cluster = np.repeat(np.arange(5), 4)
    latent = _draw_latent(cluster.size, 11, cluster, "mixed", 0.36)
    generator = np.random.default_rng(11)
    shared = generator.normal(size=5)[cluster]
    expected = 0.6 * shared + 0.8 * generator.normal(size=cluster.size)
    assert latent == pytest.approx(expected, abs=1e-15)


def test_a_row_latent_keeps_the_unclustered_stream() -> None:
    assert np.array_equal(
        _draw_latent(30, 11, None, "row", None), np.random.default_rng(11).normal(size=30)
    )


def test_a_cluster_latent_read_by_row_fails_the_constancy_witness() -> None:
    """Mutation control: a draw indexed by row is not constant within a cluster."""
    cluster = np.repeat(np.arange(5), 4)
    latent = np.random.default_rng(11).normal(size=cluster.size)
    assert any(np.unique(latent[cluster == code]).size > 1 for code in range(5))


def test_a_clustered_surface_reads_the_latent_at_its_declared_level(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = _clustered_fit(constant_treatment=False)
    seen = _capture_refits(monkeypatch, result)
    surface = simulated_confounding(
        result,
        grid=ConfounderStrengthGrid(treatment=(0.0,), outcome=(0.0, 0.5)),
        random_state=4,
        latent_level="cluster",
    )
    (replacement,) = seen
    implied = (result.data.outcome - replacement.outcome) / 0.5
    for code in np.unique(result.data.cluster):
        rows = result.data.cluster == code
        assert np.ptp(implied[rows]) == pytest.approx(0.0, abs=1e-12)
    assert surface.latent_level == "cluster"
    assert surface.n_clusters == 40
    settings = surface.summary(detail="full").section("Settings").lines
    assert "Latent level: cluster over 40 clusters." in settings


def test_a_clustered_fit_must_declare_its_latent_level() -> None:
    result = _clustered_fit(constant_treatment=False)
    grid = ConfounderStrengthGrid(treatment=(0.0, 0.1), outcome=(0.0,))
    with pytest.raises(ValueError, match="declare latent_level="):
        simulated_confounding(result, grid=grid)
    with pytest.raises(ValueError, match="strictly between 0 and 1"):
        simulated_confounding(result, grid=grid, latent_level="mixed")
    with pytest.raises(ValueError, match="sets the correlation of latent_level='mixed'"):
        simulated_confounding(result, grid=grid, latent_level="row", latent_rho=0.3)
    with pytest.raises(ValueError, match="must be one of"):
        simulated_confounding(result, grid=grid, latent_level="unit")


def test_an_unclustered_fit_takes_the_row_level_only(arms: Any) -> None:
    alias = _contrast(arms)
    with pytest.raises(ValueError, match="needs a clustered fit"):
        simulated_confounding(arms, alias, grid=GRID, latent_level="cluster")


@pytest.mark.parametrize(("level", "rho"), [("row", None), ("mixed", 0.5)])
def test_a_row_varying_latent_cannot_move_a_cluster_level_treatment(
    monkeypatch: pytest.MonkeyPatch, level: str, rho: float | None
) -> None:
    """The refusal fires before any draw, and only when a cell moves the treatment."""
    result = _clustered_fit(constant_treatment=True)
    forbid_draw_and_refit(monkeypatch, result.estimator)
    with pytest.raises(CapabilityError, match="constant within every cluster"):
        simulated_confounding(
            result,
            grid=ConfounderStrengthGrid(treatment=(0.0, 0.1), outcome=(0.0,)),
            latent_level=level,  # type: ignore[arg-type]
            latent_rho=rho,
        )


@pytest.mark.parametrize(("level", "rho"), [("row", None), ("mixed", 0.5)])
def test_an_outcome_only_row_latent_runs_on_a_cluster_level_treatment(
    monkeypatch: pytest.MonkeyPatch, level: str, rho: float | None
) -> None:
    """An outcome-only grid changes no treatment, so a row-varying latent is well posed."""
    result = _clustered_fit(constant_treatment=True)
    seen = _capture_refits(monkeypatch, result)
    surface = simulated_confounding(
        result,
        grid=ConfounderStrengthGrid(treatment=(0.0,), outcome=(0.0, 0.3)),
        random_state=4,
        latent_level=level,  # type: ignore[arg-type]
        latent_rho=rho,
    )
    assert surface.complete
    assert seen
    for replacement in seen:
        assert np.array_equal(replacement.treatment, result.data.treatment)


def test_a_cluster_latent_flips_whole_clusters(monkeypatch: pytest.MonkeyPatch) -> None:
    result = _clustered_fit(constant_treatment=True)
    seen = _capture_refits(monkeypatch, result)
    simulated_confounding(
        result,
        grid=ConfounderStrengthGrid(treatment=(0.0, 0.3), outcome=(0.0,)),
        random_state=4,
        latent_level="cluster",
    )
    (replacement,) = seen
    flipped = replacement.treatment != result.data.treatment
    assert np.any(flipped)
    for code in np.unique(result.data.cluster):
        rows = result.data.cluster == code
        assert np.unique(flipped[rows]).size == 1


# ------------------------------------------------------------------ (c) categorical block


def _categorical_frame(levels: tuple[str, str, str], seed: int = 21) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 500
    w = rng.normal(size=n)
    g = rng.integers(0, 3, size=n)
    a = rng.binomial(1, 1 / (1 + np.exp(-(0.4 * w + 0.9 * (g == 1) - 0.7 * (g == 2)))))
    y = w + a + 0.8 * (g == 2) - 0.5 * (g == 1) + rng.normal(size=n)
    return pd.DataFrame({"W": w, "G": np.array(levels)[g], "A": a, "Y": y})


def _categorical_fit(levels: tuple[str, str, str]) -> Any:
    study = CausalStudy(
        _categorical_frame(levels),
        design=PointTreatment(outcome="Y", treatment="A", adjustment=("W", "G")),
    )
    return _estimate(study, ATE())


def _block_strengths(result: Any) -> dict[str, float]:
    surface = simulated_confounding(
        result,
        grid=ConfounderStrengthGrid(treatment=(0.0,), outcome=(0.0,)),
        benchmark_covariates=("G",),
        random_state=4,
    )
    return {row.role: row.strength for row in surface.calibrations}


def test_a_block_calibration_does_not_depend_on_the_reference_level() -> None:
    """``"a"`` sorts first and is dropped; renamed ``"z"`` it sorts last and ``"b"`` drops."""
    first = _categorical_fit(("a", "b", "c"))
    second = _categorical_fit(("z", "b", "c"))
    assert first.data.encodings[0].dropped_level != second.data.encodings[0].dropped_level
    left, right = _block_strengths(first), _block_strengths(second)
    assert left["treatment"] > 0.0
    assert left["outcome"] > 0.0
    assert left["treatment"] == pytest.approx(right["treatment"], rel=1e-8)
    assert left["outcome"] == pytest.approx(right["outcome"], rel=1e-8)


def _penalized_block_fraction(result: Any) -> float:
    data = result.data
    design = StandardScaler().fit_transform(data.covariates)
    block = [data.covariate_names.index(name) for name in data.encodings[0].generated]
    model = LogisticRegression(max_iter=1000).fit(design, data.treatment)
    removed = design.copy()
    removed[:, block] = 0.0
    return float(np.mean(model.predict(removed) != model.predict(design)))


def test_a_penalized_block_fit_depends_on_the_reference_level() -> None:
    """Mutation control: the default L2 fit gives a different block strength per reference."""
    first = _categorical_fit(("a", "b", "c"))
    second = _categorical_fit(("z", "b", "c"))
    assert _penalized_block_fraction(first) != pytest.approx(
        _penalized_block_fraction(second), rel=1e-6
    )


def test_a_one_column_block_is_the_absolute_numeric_strength() -> None:
    rng = np.random.default_rng(2)
    column = rng.binomial(1, 0.4, size=200).astype(float)
    target = 0.7 * column + rng.normal(size=200)
    weights = np.ones(200)
    block = _block_continuous_calibration(column[:, None], target, weights)
    numeric = _continuous_calibration(column, target, weights)
    assert block == pytest.approx(abs(numeric), rel=1e-10)
    assert block > 0.0


def test_a_separated_calibration_reports_nan_and_says_why() -> None:
    rng = np.random.default_rng(8)
    design = rng.normal(size=(120, 2))
    target = (design[:, 0] > 0.0).astype(float)
    strength, method = _binary_calibration(design, target, [0], np.ones(120))
    assert np.isnan(strength)
    assert method == SEPARATION_METHOD
    overlap = (design[:, 0] + rng.normal(size=120) > 0.0).astype(float)
    strength, method = _binary_calibration(design, overlap, [0], np.ones(120))
    assert np.isfinite(strength)
    assert method == "unpenalized logistic class-prediction change fraction"


def test_quasi_complete_and_one_class_separation_report_nan() -> None:
    """No MLE exists when one class is separated, though other rows overlap."""
    rng = np.random.default_rng(8)
    n = 300
    design = rng.normal(size=(n, 2))
    # Binary, quasi-complete: x0 = -1 gives 0 and x0 = 1 gives 1; x0 = 0 holds both.
    design[:, 0] = rng.integers(-1, 2, size=n).astype(float)
    target = np.where(design[:, 0] == 0.0, rng.random(n) < 0.5, design[:, 0] > 0.0)
    target = target.astype(float)
    assert not np.all(target == (design[:, 0] > 0.0))
    # Mutation control: the optimizer stops at its tolerance with a finite fit, so a guard
    # on fitted probabilities near one would miss this separation.
    fitted = LogisticRegression(C=np.inf, max_iter=1000).fit(design, target)
    assert fitted.n_iter_[0] < fitted.max_iter
    own = fitted.predict_proba(design)[np.arange(n), target.astype(int)]
    assert float(own.max()) < 1.0 - 1e-8
    strength, method = _binary_calibration(design, target, [0], np.ones(n))
    assert np.isnan(strength)
    assert method == SEPARATION_METHOD
    # Multinomial: class 2 sits alone at x0 > 1, classes 0 and 1 overlap below it.
    spread = rng.normal(size=(n, 2))
    three = np.where(spread[:, 0] > 1.0, 2.0, (rng.random(n) < 0.5).astype(float))
    strength, method = _binary_calibration(spread, three, [0], np.ones(n))
    assert np.isnan(strength)
    assert method == SEPARATION_METHOD


def test_an_unconverged_calibration_is_not_called_separation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(8)
    design = rng.normal(size=(200, 2))
    target = (design[:, 0] + rng.normal(size=200) > 0.0).astype(float)
    original = surface_module.logistic_regression

    def stalled(**kwargs: Any) -> Any:
        return original(**{**kwargs, "max_iter": 1})

    monkeypatch.setattr(surface_module, "logistic_regression", stalled)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        strength, method = _binary_calibration(design, target, [0], np.ones(200))
    assert np.isnan(strength)
    assert method == NONCONVERGENCE_METHOD


def test_the_summary_counts_the_separated_calibrations() -> None:
    rng = np.random.default_rng(8)
    n = 300
    w = rng.normal(size=n)
    v = rng.normal(size=n)
    a = rng.binomial(1, 0.5, size=n)
    frame = pd.DataFrame({"W": w, "V": v + 5.0 * a, "A": a, "Y": w + a + rng.normal(size=n)})
    frame.loc[frame["A"] == 1, "V"] = np.abs(frame.loc[frame["A"] == 1, "V"]) + 10.0
    frame.loc[frame["A"] == 0, "V"] = -np.abs(frame.loc[frame["A"] == 0, "V"])
    study = CausalStudy(
        frame, design=PointTreatment(outcome="Y", treatment="A", adjustment=("W", "V"))
    )
    result = study.identify(ATE()).estimate(
        method=_IN_SAMPLE,
        outcome_learner=LinearRegression(),
        treatment_learner=LogisticRegression(max_iter=1000),
        random_state=5,
        g_bounds=(0.01, 0.99),
    )
    surface = simulated_confounding(
        result,
        grid=ConfounderStrengthGrid(treatment=(0.0,), outcome=(0.0,)),
        benchmark_covariates=("V",),
        random_state=4,
    )
    rows = {row.role: row for row in surface.calibrations}
    assert np.isnan(rows["treatment"].strength)
    assert (
        surface.summary()
        .note("calibration_nan")
        .text.startswith("Calibration: 1 of 2 strengths are nan")
    )


def test_an_indicator_is_refused_with_its_logical_covariate() -> None:
    result = _categorical_fit(("a", "b", "c"))
    indicator = result.data.encodings[0].generated[0]
    with pytest.raises(CapabilityError, match=f"{indicator!r} is one indicator of 'G'"):
        simulated_confounding(
            result,
            grid=ConfounderStrengthGrid(treatment=(0.0,), outcome=(0.0,)),
            benchmark_covariates=(indicator,),
        )


# ------------------------------------------------------------------ (d) estimated weights


def _weighted_frame(seed: int = 17) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 600
    w = rng.binomial(1, 0.45, size=n).astype(float)
    a = rng.binomial(1, 0.35 + 0.3 * w)
    y = w + a * (1.0 + 2.0 * w) + rng.normal(size=n)
    return pd.DataFrame({"W": w, "A": a, "Y": y, "wt": np.where(w > 0, 3.0, 0.5)})


def _weighted_fit(estimated: bool) -> Any:
    study = CausalStudy(
        _weighted_frame(),
        design=PointTreatment(
            outcome="Y",
            treatment="A",
            adjustment=("W",),
            weights="wt",
            weights_estimated=estimated,
        ),
    )
    return study.identify(ATE()).estimate(
        method=_IN_SAMPLE,
        outcome_learner=make_pipeline(
            PolynomialFeatures(2, interaction_only=True), LinearRegression()
        ),
        treatment_learner=LogisticRegression(C=np.inf, max_iter=1000),
        random_state=5,
    )


def _plug_in(data: Any, weighted: bool) -> float:
    """The saturated plug-in ATE of ``data``, with or without its row weights."""
    w = data.covariates[:, data.covariate_names.index("W")]
    a, y = data.treatment, data.outcome
    cell = {
        (arm, level): float(np.mean(y[(a == arm) & (w == level)]))
        for arm in (0.0, 1.0)
        for level in (0.0, 1.0)
    }
    contrast = np.array([cell[1.0, level] - cell[0.0, level] for level in w])
    weights = data.weights if weighted else np.ones(data.n)
    return float(np.average(contrast, weights=weights))


def test_estimated_weights_stay_on_their_rows_and_the_cell_is_the_weighted_plug_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = _weighted_fit(estimated=True)
    assert result.data.declares_estimated_weights
    # Zero strength: a refit of the unperturbed data reproduces the weighted estimate.
    again = result.estimator.refit(result.data, random_state=result.estimator.random_state)
    assert again["ate"].psi == pytest.approx(result["ate"].psi, rel=1e-12)
    assert result["ate"].psi == pytest.approx(_plug_in(result.data, weighted=True), rel=1e-8)
    seen = _capture_refits(monkeypatch, result)
    surface = simulated_confounding(
        result,
        grid=ConfounderStrengthGrid(treatment=(0.0, 0.2), outcome=(0.0, 0.4)),
        random_state=4,
    )
    assert surface.complete
    assert surface.weights_estimated
    assert any("declared estimated" in line for line in surface.population_lines())
    for replacement, cell in zip(seen, surface.cells[1:], strict=True):
        assert np.array_equal(replacement.weights, result.data.weights)
        assert cell.estimate == pytest.approx(_plug_in(replacement, weighted=True), rel=1e-8)
        # Mutation control: the same calculation without the weights is another number,
        # so a refit that dropped them would fail the equality above.
        assert abs(cell.estimate - _plug_in(replacement, weighted=False)) > 1e-3


def test_fixed_weights_report_no_estimated_weight_line() -> None:
    result = _weighted_fit(estimated=False)
    surface = simulated_confounding(
        result,
        grid=ConfounderStrengthGrid(treatment=(0.0, 0.2), outcome=(0.0,)),
        random_state=4,
    )
    assert not surface.weights_estimated
    assert not any("declared estimated" in line for line in surface.population_lines())


# --------------------------------------------------------------------------------------
# The separation programme by constraint generation (X143, audit finding X175-F2)


def _first_pairs(n: int, n_classes: int, p: int) -> np.ndarray:
    """The pairs the restricted programme starts from, as the implementation picks them."""
    pairs = n * (n_classes - 1)
    batch = max(surface_module._SEPARATION_BATCH, 2 * n_classes * (p + 1))
    return np.unique(np.linspace(0, pairs - 1, min(pairs, batch)).astype(np.intp))


def _separation_law(kind: str, n: int = 3000, p: int = 6) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(31)
    design = rng.normal(size=(n, p))
    if kind == "overlap":
        target = (rng.random(n) < 1.0 / (1.0 + np.exp(-design[:, :3].sum(axis=1)))).astype(float)
    elif kind == "separable":
        target = (design[:, 0] + 0.5 * design[:, 1] > 0.2).astype(float)
    elif kind == "quasi":
        design[:, 0] = rng.integers(-1, 2, size=n).astype(float)
        target = np.where(design[:, 0] == 0.0, rng.random(n) < 0.5, design[:, 0] > 0.0)
        target = target.astype(float)
    elif kind == "rare":
        # Five events in 3,000 rows that no linear rule isolates.
        target = np.zeros(n)
        target[rng.choice(n, size=5, replace=False)] = 1.0
    elif kind == "rare_separable":
        target = (design[:, 0] > np.sort(design[:, 0])[-6]).astype(float)
    elif kind == "constant_column":
        design[:, 1] = 1.0
        target = (rng.random(n) < 1.0 / (1.0 + np.exp(-design[:, 0]))).astype(float)
    elif kind == "three_overlap":
        target = np.digitize(design[:, :2].sum(axis=1) + rng.normal(size=n), [-0.5, 0.5])
        target = target.astype(float)
    elif kind == "three_separable":
        target = np.digitize(design[:, :2].sum(axis=1), [-0.5, 0.5]).astype(float)
    elif kind == "three_one_class_alone":
        target = np.where(design[:, 0] > 1.0, 2.0, (rng.random(n) < 0.5).astype(float))
    else:  # pragma: no cover - a typo in the parametrization
        raise AssertionError(kind)
    return design, target


def _recording_linprog(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, float]]:
    """Record each restricted programme's row count and optimum."""
    import scipy.optimize

    records: list[tuple[int, float]] = []
    original = scipy.optimize.linprog

    def recording(*args: Any, **kwargs: Any) -> Any:
        solved = original(*args, **kwargs)
        records.append((int(kwargs["A_ub"].shape[0]), float(-solved.fun)))
        return solved

    monkeypatch.setattr(scipy.optimize, "linprog", recording)
    return records


@pytest.mark.parametrize(
    ("kind", "separates"),
    [
        ("overlap", False),
        ("separable", True),
        ("quasi", True),
        ("rare", False),
        ("rare_separable", True),
        ("constant_column", False),
        ("three_overlap", False),
        ("three_separable", True),
        ("three_one_class_alone", True),
    ],
)
def test_constraint_generation_returns_the_dense_programmes_verdict(
    kind: str, separates: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every law has more pairs than the first restricted programme can hold.

    On a separable law the last restricted optimum is the dense optimum.
    """
    design, target = _separation_law(kind)
    n_classes = np.unique(target).size
    assert design.shape[0] * (n_classes - 1) > _first_pairs(*design.shape[:1], n_classes, 6).size
    records = _recording_linprog(monkeypatch)
    assert _dense_classes_separate(design, target) is separates
    dense = records[-1][1]
    records.clear()
    assert surface_module._classes_separate(design, target) is separates
    if separates:
        assert records[-1][1] == pytest.approx(dense, rel=1e-9)


def test_skipping_the_feasibility_check_changes_the_verdict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mutation control: a non-separable law whose first restricted programme separates.

    A restricted programme is a relaxation, so accepting its solution unchecked can only call
    a non-separable law separated. The rows outside the first programme hold three labels
    on the wrong side of the rule that separates the rest, so the whole law overlaps and has
    a finite fit, while the first programme's optimum is far above the threshold.
    """
    n, p = 3000, 2
    rng = np.random.default_rng(5)
    design = rng.normal(size=(n, p))
    target = (design[:, 0] > 0.0).astype(float)
    outside = np.setdiff1d(np.arange(n), _first_pairs(n, 2, p))
    flipped = outside[np.argsort(np.abs(design[outside, 0]))[-3:]]
    target[flipped] = 1.0 - target[flipped]
    assert not _dense_classes_separate(design, target)
    records = _recording_linprog(monkeypatch)
    assert not surface_module._classes_separate(design, target)
    assert records[0][1] > surface_module._SEPARATION_TOLERANCE * n
    assert len(records) > 1
    monkeypatch.setattr(surface_module, "_MARGIN_FEASIBILITY", np.inf)
    assert surface_module._classes_separate(design, target)


@pytest.mark.parametrize(("gap", "separates"), [(1e-5, False), (1e-10, True)])
def test_an_overlap_outside_the_first_programme_is_found_at_any_width(
    gap: float, separates: bool
) -> None:
    """Two rows outside the first programme overlap across the separating rule by ``gap``.

    At 1e-5 the law overlaps; at 1e-10 the crossing lies inside the solver's feasibility
    tolerance and both programmes read it as quasi-separated. Widths between those (the
    band 3e-8 to 1e-7, where the dense solve itself flips) are not part of the contract.
    """
    n, p = 3000, 3
    rng = np.random.default_rng(17)
    design = rng.normal(size=(n, p))
    design[:, 0] = np.where(np.abs(design[:, 0]) < 0.05, 0.05, design[:, 0])
    target = (design[:, 0] > 0.0).astype(float)
    first, second = np.setdiff1d(np.arange(n), _first_pairs(n, 2, p))[[10, 11]]
    # Two rows that differ only in the sign of x0, labelled against it: no rule separates
    # them except within ``gap`` of each other.
    design[second, 1:] = design[first, 1:]
    design[first, 0], target[first] = -gap, 1.0
    design[second, 0], target[second] = gap, 0.0
    assert _dense_classes_separate(design, target) is separates
    assert surface_module._classes_separate(design, target) is separates


def test_a_single_class_raises_in_both_programmes() -> None:
    design, _ = _separation_law("overlap", n=200)
    target = np.ones(200)
    with pytest.raises(ValueError):
        _dense_classes_separate(design, target)
    with pytest.raises(ValueError, match="at least two classes"):
        surface_module._classes_separate(design, target)


def test_the_separation_programme_holds_a_small_share_of_the_pairs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Work guard: at 20,000 overlapping rows the largest programme holds under 10% of pairs.

    The dense programme handed the solver every pair, about 110 KB of solver memory a row.
    """
    rng = np.random.default_rng(3)
    design = rng.normal(size=(20_000, 50))
    target = (rng.random(20_000) < 1.0 / (1.0 + np.exp(-design[:, :3].sum(axis=1)))).astype(float)
    records = _recording_linprog(monkeypatch)
    assert not surface_module._classes_separate(design, target)
    assert records
    assert max(rows for rows, _ in records) < 0.10 * 20_000


@pytest.mark.parametrize(("n", "p", "share"), [(20_000, 50, 0.15), (6_000, 150, 0.40)])
def test_a_near_separated_law_stays_within_its_round_and_pair_budget(
    monkeypatch: pytest.MonkeyPatch, n: int, p: int, share: float
) -> None:
    """Work guard: one flipped label on a separable law, the case that needs rounds.

    At 20,000 x 50 the flip makes the law overlap; at 6,000 x 150 another direction still
    separates it. Each verdict is the dense programme's, and each takes more than one round.
    """
    rng = np.random.default_rng(7)
    design = rng.normal(size=(n, p))
    target = (design[:, 0] + 0.3 * design[:, 1] > 0.0).astype(float)
    flipped = rng.integers(n)
    target[flipped] = 1.0 - target[flipped]
    expected = _dense_classes_separate(design, target)
    assert expected is (p == 150)
    records = _recording_linprog(monkeypatch)
    assert surface_module._classes_separate(design, target) is expected
    assert 1 < len(records) <= 10
    assert max(rows for rows, _ in records) <= share * n


def test_the_calibration_fits_each_binary_target_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Three covariates against a binary treatment and a binary outcome: two separation tests."""
    rng = np.random.default_rng(12)
    n = 400
    frame = pd.DataFrame(rng.normal(size=(n, 3)), columns=["W1", "W2", "W3"])
    frame["A"] = (rng.random(n) < 1.0 / (1.0 + np.exp(-frame["W1"]))).astype(int)
    frame["Y"] = (rng.random(n) < 1.0 / (1.0 + np.exp(-frame["W2"] - frame["A"]))).astype(int)
    study = CausalStudy(
        frame,
        design=PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2", "W3")),
    )
    result = study.identify(ATE()).estimate(
        method=_IN_SAMPLE,
        outcome_learner=LogisticRegression(max_iter=1000),
        treatment_learner=LogisticRegression(max_iter=1000),
        random_state=5,
    )
    calls = {"separate": 0}
    original = surface_module._classes_separate

    def counted(*args: Any) -> bool:
        calls["separate"] += 1
        return original(*args)

    monkeypatch.setattr(surface_module, "_classes_separate", counted)
    designs: list[Any] = []
    original_model = surface_module._binary_model

    def recorded_model(design: Any, *args: Any) -> Any:
        designs.append(design)
        return original_model(design, *args)

    monkeypatch.setattr(surface_module, "_binary_model", recorded_model)
    surface = simulated_confounding(
        result,
        grid=ConfounderStrengthGrid(treatment=(0.0,), outcome=(0.0,)),
        benchmark_covariates=("W1", "W2", "W3"),
        random_state=4,
    )
    assert calls["separate"] == 2
    # Memory guard: on a fully recorded fit both targets read the one standardized design,
    # with no masked copy.
    assert len(designs) == 2 and designs[0] is designs[1]
    assert len(surface.calibrations) == 6
    design = StandardScaler().fit_transform(result.data.covariates)
    for row in surface.calibrations:
        target = result.data.treatment if row.role == "treatment" else result.data.outcome
        index = result.data.covariate_names.index(row.covariate)
        assert (row.strength, row.method) == _binary_calibration(
            design, target, [index], result.data.weights
        )
    assert any(row.strength > 0.0 for row in surface.calibrations)
