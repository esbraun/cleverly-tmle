"""The hazard selection fits a subclass of a shipped hazard learner as itself.

``cox._clone`` used to rebuild any :class:`~cleverly.survival.CoxHazard` as
``CoxHazard(terms, penalty)`` and any :class:`~cleverly.survival.StratifiedNelsonAalen` as
``StratifiedNelsonAalen(by)``, so a user's subclass was replaced by its base class and its
overrides never ran.  Each witness below fits a subclass whose ``cumulative_hazard`` doubles
the base class's, through the selection and through the longitudinal engine's weight seam, and
fails on the old rebuild (mutation M8).  The fitted-copy check fails when the copy keeps the
fitted state (mutation M9).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from cleverly.survival import CoxHazard, StratifiedNelsonAalen, select_hazard
from cleverly.survival._longitudinal_nuisance import fit_hazard
from cleverly.survival.cox import _clone


class _DoubledCox(CoxHazard):
    def __init__(self, terms: Any = "main", penalty: float = 0.0, tag: str = "x") -> None:
        super().__init__(terms, penalty)
        self.tag = tag

    def cumulative_hazard(self, X: Any, times: Any) -> Any:
        return 2.0 * super().cumulative_hazard(X, times)


class _WeightedCox(_DoubledCox):
    """Takes the private seam's row weights, as a user learner under the seam must."""

    def fit(self, X: Any, time: Any, event: Any, entry: Any = None, weight: Any = None) -> Any:
        self.weighted = weight is not None
        return super().fit(X, time, event, entry=entry)


class _DoubledNelsonAalen(StratifiedNelsonAalen):
    def cumulative_hazard(self, X: Any, times: Any) -> Any:
        return 2.0 * super().cumulative_hazard(X, times)


def _rows(n: int = 120, seed: int = 0) -> tuple[Any, Any, Any]:
    rng = np.random.default_rng(seed)
    X = np.column_stack([rng.integers(0, 2, n), rng.normal(size=n)])
    time = rng.exponential(size=n)
    event = rng.integers(0, 2, n).astype(float)
    return X, time, event


def test_the_selection_fits_a_cox_subclass_as_itself() -> None:
    X, time, event = _rows()
    times = np.array([0.2, 0.5, 1.0])
    model = select_hazard([_DoubledCox("main", tag="kept")], X, time, event, None).model
    assert type(model) is _DoubledCox and model.tag == "kept"
    plain = select_hazard([CoxHazard("main")], X, time, event, None).model
    np.testing.assert_allclose(
        model.cumulative_hazard(X, times), 2.0 * plain.cumulative_hazard(X, times), rtol=1e-12
    )


def test_the_selection_fits_a_nelson_aalen_subclass_as_itself() -> None:
    X, time, event = _rows()
    model = select_hazard([_DoubledNelsonAalen((0,))], X, time, event, None).model
    assert type(model) is _DoubledNelsonAalen and model.by == (0,)


def test_the_weight_seam_fits_a_cox_subclass_as_itself() -> None:
    X, time, event = _rows()
    entry = np.zeros_like(time)
    folds = np.zeros(time.size, dtype=int)
    found = fit_hazard([_WeightedCox("main")], X, time, event, entry, folds, np.ones(time.size))
    assert type(found.model) is _WeightedCox and found.model.weighted


def test_a_copy_of_a_fitted_learner_is_unfitted() -> None:
    X, time, event = _rows()
    fitted = _DoubledCox("interaction", 0.5, tag="t").fit(X, time, event)
    fresh = _clone(fitted)
    assert type(fresh) is _DoubledCox
    assert (fresh.terms, fresh.penalty, fresh.tag) == ("interaction", 0.5, "t")
    assert not [name for name in vars(fresh) if name.startswith("_") or name.endswith("_")]
    assert fitted.coef_ is not None


def test_a_plain_learner_fits_as_before() -> None:
    X, time, event = _rows()
    times = np.array([0.3, 0.9])
    learner = CoxHazard("main", 0.1)
    copied = _clone(learner).fit(X, time, event)
    direct = CoxHazard("main", 0.1).fit(X, time, event)
    assert type(copied) is CoxHazard
    assert np.array_equal(copied.cumulative_hazard(X, times), direct.cumulative_hazard(X, times))
