r"""The unordered-pair cache of ``fit_fold_mechanisms`` changes no slab entry that a reader reads.

Entry ``k`` of a leave-two-folds-out slab, at a row of fold ``m != k``, is the prediction of a
model trained on the rows outside ``{k, m}``; entry ``m`` at a row of fold ``k`` is the
prediction of a model trained on the same rows, in the same order, with the same weights and
cluster codes.  The shipped construction fits that model once per unordered pair.  The
construction it replaced, kept here as :func:`_reference_fold_mechanisms`, fitted it twice, once
per ordered pair, and also refitted the production model inside slab ``k`` at fold ``k``'s rows.

* Off the diagonal, the shipped slabs equal the reference slabs bit for bit, for every
  mechanism, learner and data shape below.  On the diagonal, the shipped slab holds the
  production array, which the reference's refit equals to rounding.
* The diagonal is unread: writing ``NaN`` there leaves every estimate, curve, record field and
  score bit for bit the same.  Two deliberate mutations of the off-diagonal entries move an
  estimate, so the check has power.
* One and two jobs give the same slabs, bit for bit.
* A counting learner fits ``K (K - 1) / 2`` models per estimated mechanism inside
  ``fit_fold_mechanisms``, and the ``plan()`` rows of the leave-two-folds-out mechanisms price
  exactly those fits.
"""

from __future__ import annotations

import dataclasses
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from cleverly import SuperLearner
from cleverly._typing import FloatArray
from cleverly.data.causal_data import CausalData
from cleverly.estimators import AdaptiveIPTW
from cleverly.estimators import iptw as iptw_module
from cleverly.estimators._nuisance import (
    FoldMechanisms,
    KnownPropensity,
    NuisanceEstimates,
    _mechanism_columns,
    _mechanism_designs,
    cross_fit_predictions,
    fit_fold_mechanisms,
)
from tests.unit import _planned_fits_support as counting

FIELDS = ("propensity", "treatment_observation", "missingness")


def _reference_fold_mechanisms(
    data: CausalData,
    nuisance: NuisanceEstimates,
    *,
    treatment_learner: Any,
    missingness_learner: Any,
    n_jobs: int = 1,
) -> FoldMechanisms:
    """The per-fold construction that the pair cache replaced, as it shipped at 3adb64f.

    One full ``K``-fold cross-fit per fold ``k``, with fold ``k`` removed from every training
    set: ``K * K`` models per estimated mechanism, ``K`` of them refits of production models.
    """
    folds = nuisance.folds
    arms = nuisance.arms
    assignment = np.asarray(folds.assignment)
    groups = data.cluster
    recorded = data.treatment_recorded if data.has_missing_treatment else None
    fill = data.arm_codes[0] if recorded is not None else None
    eligible = np.ones(data.n, dtype=bool) if recorded is None else np.asarray(recorded, bool)
    estimated_treatment = (
        treatment_learner is not None
        and nuisance.fits_treatment
        and not isinstance(nuisance.propensity, KnownPropensity)
    )
    propensity: list[FloatArray] = []
    observation: list[FloatArray] = []
    missingness: list[FloatArray] = []
    for fold in range(folds.n_folds):
        without = assignment != fold
        if estimated_treatment:
            mechanism, _ = cross_fit_predictions(
                treatment_learner,
                data.mechanism_covariates,
                data.treatment,
                data.weights,
                folds,
                task="classification",
                predict_designs={"g": data.mechanism_covariates},
                fit_mask=eligible & without,
                groups=groups,
                clip=(0.0, 1.0),
                classes=arms,
                n_jobs=n_jobs,
            )
            propensity.append(mechanism["g"])
        if nuisance.treatment_observation is not None:
            assert recorded is not None
            seen, _ = cross_fit_predictions(
                missingness_learner,
                data.covariates,
                np.asarray(recorded, dtype=float),
                data.weights,
                folds,
                task="classification",
                predict_designs={"pi_a": data.covariates},
                fit_mask=without,
                groups=groups,
                clip=(0.0, 1.0),
                n_jobs=n_jobs,
            )
            observation.append(seen["pi_a"])
        if nuisance.missingness is not None:
            design = (
                data.missingness_design()
                if fill is None
                else data.treatment_design(missing_as=fill)
            )
            response, _ = cross_fit_predictions(
                missingness_learner,
                design,
                data.observed.astype(float),
                data.weights,
                folds,
                task="classification",
                predict_designs=_mechanism_designs(data, arms, None, design),
                fit_mask=eligible & without,
                groups=groups,
                clip=(0.0, 1.0),
                n_jobs=n_jobs,
            )
            missingness.append(_mechanism_columns(response, arms, None))
    known = (
        np.stack([nuisance.propensity.values] * folds.n_folds)
        if isinstance(nuisance.propensity, KnownPropensity)
        else None
    )
    return FoldMechanisms(
        propensity=np.stack(propensity) if propensity else known,
        treatment_observation=np.stack(observation) if observation else None,
        missingness=np.stack(missingness) if missingness else None,
    )


# ------------------------------------------------------------------------------- fixtures


def _expit(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _frame(shape: str, n: int = 300, seed: int = 7) -> pd.DataFrame:
    """A frame for ``shape``: two covariates, a treatment, an outcome and the shape's columns."""
    rng = np.random.default_rng(seed)
    w1, w2 = rng.normal(size=n), rng.normal(size=n)
    if shape == "three_arms":
        logits = np.column_stack([np.zeros(n), 0.5 * w1, -0.4 * w2])
        p = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
        a = (rng.uniform(size=n)[:, None] > np.cumsum(p, axis=1)).sum(axis=1).astype(float)
    else:
        a = rng.binomial(1, _expit(0.4 * w1 - 0.3 * w2)).astype(float)
    y = w1 + 0.5 * w2 + a + rng.normal(scale=0.5, size=n)
    frame = pd.DataFrame({"Y": y, "A": a, "W1": w1, "W2": w2})
    if shape in ("delta", "both", "natural_course"):
        frame["Delta"] = rng.binomial(1, _expit(1.2 + 0.5 * w1 - 0.3 * a)).astype(float)
        frame.loc[frame["Delta"] == 0.0, "Y"] = np.nan
    if shape in ("treatment_delta", "both"):
        frame["DeltaA"] = rng.binomial(1, _expit(1.4 - 0.4 * w2)).astype(float)
        frame.loc[frame["DeltaA"] == 0.0, "A"] = np.nan
    if shape == "weights":
        frame["wt"] = rng.uniform(0.5, 2.0, size=n)
    if shape == "cluster":
        frame["id"] = rng.integers(0, 75, size=n)
    return frame


#: Each data shape: the fit's column arguments beyond the outcome, treatment and covariates,
#: and its estimands (``None`` takes the defaults).
SHAPES: dict[str, tuple[dict[str, str], list[str] | None]] = {
    "complete": ({}, ["ey1", "ey0"]),
    "delta": ({"delta": "Delta"}, ["ey1", "ey0"]),
    "treatment_delta": ({"treatment_delta": "DeltaA"}, ["ey1", "ey0"]),
    "both": ({"delta": "Delta", "treatment_delta": "DeltaA"}, ["ey1", "ey0"]),
    "three_arms": ({}, None),
    "natural_course": ({"delta": "Delta"}, ["ey_obs"]),
    "weights": ({"weights": "wt"}, ["ey1", "ey0"]),
    "cluster": ({"id": "id"}, ["ey1", "ey0"]),
}


def _super_learner() -> SuperLearner:
    return SuperLearner(
        library=[
            LogisticRegression(max_iter=1000),
            DecisionTreeClassifier(max_depth=3, random_state=1),
        ],
        task="classification",
        n_folds=3,
        random_state=2,
    )


#: Each mechanism learner: the learner, and the estimator settings it needs.  The learner fits
#: every estimated mechanism (the observation learner falls back to it).
LEARNERS: dict[str, tuple[Callable[[], Any], dict[str, Any]]] = {
    "logistic": (lambda: LogisticRegression(max_iter=1000), {}),
    "forest": (
        lambda: RandomForestClassifier(n_estimators=10, max_depth=3, random_state=3),
        {},
    ),
    "super_learner": (_super_learner, {}),
    "screened": (lambda: LogisticRegression(max_iter=1000), {"screen_treatment": True}),
}


def _fit(
    shape: str,
    learner: str,
    *,
    n_folds: int = 3,
    n_jobs: int = 1,
    frame: pd.DataFrame | None = None,
    treatment_learner: Any = None,
    missingness_learner: Any = None,
) -> Any:
    columns, estimands = SHAPES[shape]
    make, settings = LEARNERS[learner]
    estimator = AdaptiveIPTW(
        treatment_learner=make() if treatment_learner is None else treatment_learner,
        missingness_learner=missingness_learner,
        reduced_outcome_learner=LinearRegression(),
        cross_fit=True,
        n_folds=n_folds,
        simultaneous=False,
        random_state=0,
        n_jobs=n_jobs,
        estimands=estimands,
        **settings,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return estimator.fit(
            _frame(shape) if frame is None else frame,
            outcome="Y",
            treatment="A",
            covariates=["W1", "W2"],
            **columns,
        ).single()


@dataclasses.dataclass
class Capture:
    """What one fit handed ``fit_fold_mechanisms``, and what it got back."""

    nuisance: NuisanceEstimates | None = None
    shipped: FoldMechanisms | None = None
    reference: FoldMechanisms | None = None


def _held(nuisance: NuisanceEstimates) -> list[np.ndarray]:
    return [nuisance.folds.test_index(k) for k in range(nuisance.folds.n_folds)]


def _production(nuisance: NuisanceEstimates, field: str) -> np.ndarray | None:
    if field == "propensity":
        return np.asarray(nuisance.propensity.values, dtype=float)
    value = getattr(nuisance, field)
    return None if value is None else np.asarray(value, dtype=float)


def _off_diagonal(nuisance: NuisanceEstimates, slab: np.ndarray) -> np.ndarray:
    """``(K, n)`` True at every entry ``[k, i]`` with row ``i`` outside fold ``k``."""
    off = np.ones(slab.shape[:2], dtype=bool)
    for k, rows in enumerate(_held(nuisance)):
        off[k, rows] = False
    return off


def _run_capturing(
    monkeypatch: pytest.MonkeyPatch, fit: Callable[[], Any], *, reference: bool = True
) -> tuple[Any, Capture]:
    capture = Capture()

    def spy(data: CausalData, nuisance: NuisanceEstimates, **kwargs: Any) -> FoldMechanisms:
        capture.nuisance = nuisance
        capture.shipped = fit_fold_mechanisms(data, nuisance, **kwargs)
        if reference:
            capture.reference = _reference_fold_mechanisms(data, nuisance, **kwargs)
        return capture.shipped

    monkeypatch.setattr(iptw_module, "fit_fold_mechanisms", spy)
    result = fit()
    monkeypatch.undo()
    assert capture.shipped is not None, "the fit built no fold mechanisms"
    return result, capture


# ------------------------------------------------------------- 1, 2: slab bit-identity


@pytest.mark.parametrize("learner", list(LEARNERS))
@pytest.mark.parametrize("shape", list(SHAPES))
def test_the_pair_cache_reproduces_the_per_fold_slabs(
    shape: str, learner: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Off the diagonal the slabs are the reference's; on it they are the production arrays."""
    _, capture = _run_capturing(monkeypatch, lambda: _fit(shape, learner))
    nuisance, shipped, reference = capture.nuisance, capture.shipped, capture.reference
    assert nuisance is not None and shipped is not None and reference is not None
    compared = 0
    for field in FIELDS:
        new, old = getattr(shipped, field), getattr(reference, field)
        assert (new is None) == (old is None), field
        if new is None:
            continue
        compared += 1
        assert new.shape == old.shape, field
        off = _off_diagonal(nuisance, new)
        assert np.array_equal(new[off], old[off]), field
        assert not np.isnan(new).any(), field
        production = _production(nuisance, field)
        assert production is not None
        for k, rows in enumerate(_held(nuisance)):
            assert np.array_equal(new[k][rows], production[rows]), (field, k)
            # The reference refitted the production model there and gets the production array
            # to rounding only: the screened learner's refit with missing outcomes moved in the
            # last digit on a CI runner, where the shipped slabs, which copy the array, cannot.
            np.testing.assert_allclose(
                old[k][rows], production[rows], rtol=1e-12, atol=1e-15, err_msg=f"{field}, {k}"
            )
    expected = {
        "complete": 1,
        "delta": 2,
        "treatment_delta": 2,
        "both": 3,
        "three_arms": 1,
        "natural_course": 1,
        "weights": 1,
        "cluster": 1,
    }[shape]
    assert compared == expected


def test_a_known_mechanism_is_stacked_and_not_refitted(monkeypatch: pytest.MonkeyPatch) -> None:
    """A declared mechanism is the same in every slab entry, as the reference had it."""
    frame = _frame("complete")
    p1 = _expit(0.4 * frame["W1"].to_numpy() - 0.3 * frame["W2"].to_numpy())
    estimator = AdaptiveIPTW(
        treatment_learner=LogisticRegression(max_iter=1000),
        reduced_outcome_learner=LinearRegression(),
        cross_fit=True,
        n_folds=3,
        simultaneous=False,
        random_state=0,
        estimands=["ey1", "ey0"],
    )

    def fit() -> Any:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return estimator.fit(
                frame,
                outcome="Y",
                treatment="A",
                covariates=["W1", "W2"],
                treatment_probabilities=np.column_stack([1.0 - p1, p1]),
            )

    _, capture = _run_capturing(monkeypatch, fit)
    assert capture.shipped is not None and capture.reference is not None
    assert capture.nuisance is not None
    assert isinstance(capture.nuisance.propensity, KnownPropensity)
    assert capture.shipped.propensity is not None
    assert np.array_equal(capture.shipped.propensity, capture.reference.propensity)
    for entry in capture.shipped.propensity:
        assert np.array_equal(entry, capture.nuisance.propensity.values)


# ------------------------------------------------- 3: the diagonal is unread, with power


def _replacing(
    monkeypatch: pytest.MonkeyPatch,
    edit: Callable[[NuisanceEstimates, str, np.ndarray], np.ndarray],
) -> None:
    """Patch the fit to pass every slab through ``edit(nuisance, field, slab)``."""

    def patched(data: CausalData, nuisance: NuisanceEstimates, **kwargs: Any) -> FoldMechanisms:
        slabs = fit_fold_mechanisms(data, nuisance, **kwargs)
        return FoldMechanisms(
            **{
                field: None
                if getattr(slabs, field) is None
                else edit(nuisance, field, np.array(getattr(slabs, field), dtype=float))
                for field in FIELDS
            }
        )

    monkeypatch.setattr(iptw_module, "fit_fold_mechanisms", patched)


def _nan_diagonal(nuisance: NuisanceEstimates, field: str, slab: np.ndarray) -> np.ndarray:
    del field
    for k, rows in enumerate(_held(nuisance)):
        slab[k][rows] = np.nan
    return slab


def _pooled(nuisance: NuisanceEstimates, field: str, slab: np.ndarray) -> np.ndarray:
    """Every entry from the model that left out only the row's own fold: the pooled design."""
    production = _production(nuisance, field)
    assert production is not None
    return np.stack([production] * slab.shape[0])


def _swapped_pair(nuisance: NuisanceEstimates, field: str, slab: np.ndarray) -> np.ndarray:
    """Pair ``{0, 1}``'s two predictions written under each other's slab index.

    The scattered prediction at fold 1's rows lands in slab 1 and the companion at fold 0's
    rows in slab 0, on the diagonal; the two off-diagonal entries keep the production arrays
    the slabs start from.
    """
    production = _production(nuisance, field)
    assert production is not None
    held = _held(nuisance)
    slab[0][held[1]] = production[held[1]]
    slab[1][held[0]] = production[held[0]]
    return slab


def _same(left: Any, right: Any) -> bool:
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_same(left[k], right[k]) for k in left)
    if isinstance(left, (tuple, list)) and left and not isinstance(left[0], (int, float)):
        return len(left) == len(right) and all(
            _same(a, b) for a, b in zip(left, right, strict=True)
        )
    if isinstance(left, (float, int, np.ndarray, tuple, list)):
        return bool(np.array_equal(np.asarray(left), np.asarray(right), equal_nan=True))
    return bool(left == right)


def _readout(result: Any) -> dict[str, Any]:
    """Every estimate, curve, standard error and ``extra["adaptive_iptw"]`` field."""
    record = result.extra["adaptive_iptw"]
    fields = {
        f.name: getattr(record, f.name)
        for f in dataclasses.fields(record)
        if f.name != "diagnostics"
    }
    return {
        "psi": {name: estimate.psi for name, estimate in result.estimates.items()},
        "se": {name: estimate.plugin_std_error for name, estimate in result.estimates.items()},
        "curves": {
            name: np.asarray(curve, dtype=float) for name, curve in result.influence_curves.items()
        },
        "record": fields,
    }


def _largest_move(left: Any, right: Any) -> float:
    return max(abs(left.estimates[name].psi - right.estimates[name].psi) for name in left.estimates)


@pytest.mark.parametrize("shape", list(SHAPES))
def test_the_diagonal_is_unread(shape: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """``NaN`` on the diagonal leaves every reported number bit for bit the same."""
    baseline = _fit(shape, "forest")
    _replacing(monkeypatch, _nan_diagonal)
    blinded = _fit(shape, "forest")
    before, after = _readout(baseline), _readout(blinded)
    assert before.keys() == after.keys()
    for key in before:
        assert _same(before[key], after[key]), key


@pytest.mark.parametrize(
    ("edit", "shape"),
    [(_pooled, "complete"), (_pooled, "both"), (_swapped_pair, "both")],
    ids=["pooled-complete", "pooled-both", "swapped-pair-both"],
)
def test_a_wrong_off_diagonal_entry_moves_an_estimate(
    edit: Callable[[NuisanceEstimates, str, np.ndarray], np.ndarray],
    shape: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The unread-diagonal check has power: a wrong off-diagonal entry moves the estimate."""
    baseline = _fit(shape, "forest")
    _replacing(monkeypatch, edit)
    mutated = _fit(shape, "forest")
    assert _largest_move(baseline, mutated) > 1e-8


# --------------------------------------------------------------------- 4: n_jobs


@pytest.mark.parametrize("shape", ["both", "three_arms"])
def test_two_jobs_give_the_same_slabs(shape: str, monkeypatch: pytest.MonkeyPatch) -> None:
    _, one = _run_capturing(monkeypatch, lambda: _fit(shape, "forest"), reference=False)
    _, two = _run_capturing(monkeypatch, lambda: _fit(shape, "forest", n_jobs=2), reference=False)
    assert one.shipped is not None and two.shipped is not None
    for field in FIELDS:
        left, right = getattr(one.shipped, field), getattr(two.shipped, field)
        assert (left is None) == (right is None), field
        if left is not None:
            assert np.array_equal(left, right), field


# ------------------------------------------------------------- 5: the fit count and the plan


@pytest.mark.parametrize("n_folds", [3, 10])
@pytest.mark.parametrize("shape", ["complete", "both", "natural_course"])
def test_each_mechanism_fits_once_per_pair_and_the_plan_prices_it(
    shape: str, n_folds: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    pairs = n_folds * (n_folds - 1) // 2
    frame = _frame(shape, n=900)
    treatment = counting.logistic("treatment_learner")
    observation = counting.logistic("missingness_learner")
    inside: dict[str, int] = {}

    def spy(data: CausalData, nuisance: NuisanceEstimates, **kwargs: Any) -> FoldMechanisms:
        before = dict(counting.COUNTS)
        slabs = fit_fold_mechanisms(data, nuisance, **kwargs)
        for label in ("treatment_learner", "missingness_learner"):
            inside[label] = counting.COUNTS[label] - before.get(label, 0)
        return slabs

    counting.reset()
    monkeypatch.setattr(iptw_module, "fit_fold_mechanisms", spy)
    _fit(
        shape,
        "logistic",
        n_folds=n_folds,
        frame=frame,
        treatment_learner=treatment,
        missingness_learner=observation,
    )
    monkeypatch.undo()
    mechanisms = {
        "complete": {"treatment_learner": 1, "missingness_learner": 0},
        "both": {"treatment_learner": 1, "missingness_learner": 2},
        "natural_course": {"treatment_learner": 0, "missingness_learner": 1},
    }[shape]
    assert inside == {label: pairs * count for label, count in mechanisms.items()}

    columns, estimands = SHAPES[shape]
    estimator = AdaptiveIPTW(
        treatment_learner=counting.logistic("treatment_learner"),
        missingness_learner=counting.logistic("missingness_learner"),
        reduced_outcome_learner=LinearRegression(),
        cross_fit=True,
        n_folds=n_folds,
        simultaneous=False,
        random_state=0,
        estimands=estimands,
    )
    plan = estimator._planned_fits(
        frame, outcome="Y", treatment="A", covariates=["W1", "W2"], **columns
    )
    priced = {
        row.role: row.fits for row in plan.rows if row.scope.startswith("leave-two-folds-out")
    }
    for row in plan.rows:
        if row.scope.startswith("leave-two-folds-out"):
            assert "per pair of outer folds" in row.scope
            assert row.bound == "exact"
    assert {role: priced.get(role, 0) for role in inside} == inside
