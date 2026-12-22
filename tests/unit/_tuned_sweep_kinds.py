"""Small fits of the X75 compositions of data-tuned caps and fitted policies, for the sweep.

Each builder fits in seconds with explicit linear learners, on the laws the unit tests of
those compositions read: the point law of ``tests/law_q_point.py`` with baseline strata, a
missing outcome or an intermediate; law Q2A of ``tests/law_q_atoms.py`` for a dose with
atoms; law Q of ``tests/law_q_tuned.py`` for the longitudinal kinds.  The names are the
kinds of the plan's section 6: ``shift+tuned``, ``shift+tuned+strata``,
``shift+tuned+missing``, ``cde+tuned``, ``shift+tuned+atoms``, ``shift+fitted``,
``ltmle_tuned_atoms``, ``ltmle_fitted``, ``ltmle_fold_average_stopping`` and
``ltmle_tuned_repeats``.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly.estimators import TMLE
from cleverly.interventions import DoseQuantile, FittedPolicy, Shift
from cleverly.longitudinal import LTMLE, DynamicRegimen
from tests import law_q_atoms as law_atoms
from tests import law_q_point as lawp
from tests import law_q_tuned as lawq

POINT_COLUMNS: dict[str, Any] = {
    "outcome": "Y",
    "treatment": "A",
    "covariates": ["W"],
    "treatment_kind": "continuous",
}
PANEL_COLUMNS: dict[str, Any] = {
    "outcome": "Y",
    "treatment": ["A1", "A2"],
    "baseline": ["W"],
    "time_varying": [[], ["L2"]],
    "continuous_treatment": ["A1", "A2"],
}


def _quiet(build: Callable[[], Any]) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return build()


def _point(**overrides: Any) -> dict[str, Any]:
    return {
        "q_bounds": (0.0, 1.0),
        "outcome_learner": LinearRegression(),
        "treatment_learner": LogisticRegression(max_iter=500),
        "density_bins": 10,
        "random_state": 0,
        "simultaneous": False,
        "n_folds": 2,
        "cross_fit": False,
        **overrides,
    }


def _tuned(target: str = "population") -> list[Any]:
    return [
        Shift(1.0, cap=DoseQuantile(0.5), target=target, name="tuned"),
        Shift(0.0, cap=None, name="natural course"),
    ]


def fit_shift_tuned() -> Any:
    """A dose-quantile cap on the population target, in sample."""
    frame = lawp.sample(400, 3)
    return _quiet(lambda: TMLE(policies=_tuned(), **_point()).fit(frame, **POINT_COLUMNS).single())


def fit_shift_tuned_strata() -> Any:
    """The cap tuned within each baseline stratum (X75 part (b))."""
    frame = lawp.sample(400, 3)
    frame = frame.assign(S=(frame["W"] > 0.0).astype(int))
    columns = {**POINT_COLUMNS, "covariates": ["W", "S"]}
    return _quiet(
        lambda: TMLE(policies=_tuned(), **_point()).fit(frame, strata=["S"], **columns).single()
    )


def fit_shift_tuned_missing() -> Any:
    """A missing outcome whose response reads the dose (X75 part (c)), in sample."""
    frame = lawp.sample(400, 3)
    rng = np.random.default_rng(3)
    p = 1.0 / (1.0 + np.exp(-(1.0 - 0.8 * frame["A"] + 0.3 * frame["W"])))
    frame = frame.assign(D=(rng.uniform(size=len(frame)) < p).astype(int))
    frame.loc[frame["D"] == 0, "Y"] = np.nan
    return _quiet(
        lambda: TMLE(policies=_tuned(), **_point()).fit(frame, delta="D", **POINT_COLUMNS).single()
    )


def fit_cde_tuned() -> Any:
    """A binary intermediate (X75 part (d)): the result at ``Z = 0``."""
    frame = lawp.sample(400, 3)
    rng = np.random.default_rng(4)
    a, w = frame["A"].to_numpy(), frame["W"].to_numpy()
    z = (rng.uniform(size=a.size) < 1.0 / (1.0 + np.exp(-(0.6 * a + 0.2 * w)))).astype(int)
    frame = frame.assign(Z=z)
    return _quiet(
        lambda: TMLE(policies=_tuned(), **_point()).fit(frame, intermediate="Z", **POINT_COLUMNS)[
            0.0
        ]
    )


def fit_shift_tuned_atoms() -> Any:
    """Law Q2A: ``Shift(1.0)`` moves atom 0 onto atom 1 below a quantile cap (X75 part (a))."""
    frame = law_atoms.sample(600, 21, law_atoms.Q2A)
    policies = [
        Shift(1.0, cap=DoseQuantile(0.9), target="population", name="tuned"),
        Shift(0.0, cap=None, name="natural course"),
    ]
    return _quiet(
        lambda: (
            TMLE(policies=policies, **_point(density_bins=20))
            .fit(frame, dose_atoms=(0.0, 1.0), **POINT_COLUMNS)
            .single()
        )
    )


def _point_median_shift(frame: Any) -> Shift:
    """The fitted policy's fit: the shift capped at the training rows' median dose."""
    return Shift(1.0, cap=float(np.median(frame["A"])))


def fit_shift_fitted() -> Any:
    """A :class:`~cleverly.interventions.FittedPolicy`, cross-fitted on two folds."""
    frame = lawp.sample(400, 3)
    policies = [
        FittedPolicy("fitted", fit=_point_median_shift, target="fold_average"),
        Shift(0.0, cap=None, name="natural course"),
    ]
    return _quiet(
        lambda: (
            TMLE(policies=policies, **_point(cross_fit=True)).fit(frame, **POINT_COLUMNS).single()
        )
    )


def _panel(**overrides: Any) -> dict[str, Any]:
    return {
        "q_bounds": (0.0, 1.0),
        "outcome_learner": LinearRegression(),
        "pseudo_learner": LinearRegression(),
        "treatment_learner": LogisticRegression(max_iter=500),
        "density_bins": 10,
        "random_state": 0,
        "simultaneous": False,
        "n_folds": 2,
        **overrides,
    }


def _natural() -> DynamicRegimen:
    return DynamicRegimen("natural", (Shift(0.0, cap=None), Shift(0.0, cap=None)))


def _panel_fit(regimens: list[Any], frame: pd.DataFrame, **overrides: Any) -> Any:
    columns = {**PANEL_COLUMNS, **overrides.pop("columns", {})}
    return _quiet(
        lambda: LTMLE([*regimens, _natural()], **_panel(**overrides)).fit(frame, **columns)
    )


def atoms_panel(n: int = 400, seed: int = 3) -> pd.DataFrame:
    """Law Q with 15% of node 2's doses set to 0 and 15% to 1, by a fixed-seed draw."""
    frame = lawq.sample(n, seed)
    rng = np.random.default_rng(seed + 100)
    draw = rng.uniform(size=n)
    a2 = frame["A2"].to_numpy().copy()
    a2[draw < 0.15] = 0.0
    a2[(draw >= 0.15) & (draw < 0.30)] = 1.0
    return frame.assign(A2=a2)


def fit_ltmle_tuned_atoms() -> Any:
    """Node 2 tuned at a dose with atoms 0 and 1, on the population target, in sample."""
    regimen = DynamicRegimen(
        "tuned",
        (Shift(0.0, cap=None), Shift(1.0, cap=DoseQuantile(0.9), target="population")),
    )
    return _panel_fit(
        [regimen], atoms_panel(), n_folds=1, columns={"dose_atoms": {"A2": (0.0, 1.0)}}
    )


def _a1_median(frame: Any) -> Shift:
    return Shift(1.0, cap=float(np.median(frame["A1"])))


def _a2_median(frame: Any) -> Shift:
    return Shift(1.0, cap=float(np.median(frame["A2"])))


def fit_ltmle_fitted() -> Any:
    """A fitted policy at each node, cross-fitted on five folds, as its study ran."""
    regimen = DynamicRegimen(
        "fitted",
        (
            FittedPolicy("n1", fit=_a1_median, target="fold_average"),
            FittedPolicy("n2", fit=_a2_median, target="fold_average"),
        ),
    )
    return _panel_fit([regimen], lawq.sample(400, 3), n_folds=5)


def _quantile_regimen(target: str) -> DynamicRegimen:
    return DynamicRegimen(
        "tuned",
        (
            Shift(1.0, cap=DoseQuantile(0.5), target=target),
            Shift(1.0, cap=DoseQuantile(0.5), target=target),
        ),
    )


def fit_ltmle_fold_average_stopping() -> Any:
    """The fold-average target under a declared stopping rule (X75 part (f))."""
    return _panel_fit(
        [_quantile_regimen("fold_average")], lawq.sample(400, 3), stopping="sample_size"
    )


def fit_ltmle_tuned_repeats() -> Any:
    """The population target over two splits (X75 part (g))."""
    return _panel_fit([_quantile_regimen("population")], lawq.sample(400, 3), repeats=2)


#: Each kind's builder.
FITS: dict[str, Callable[[], Any]] = {
    "shift+tuned": fit_shift_tuned,
    "shift+tuned+strata": fit_shift_tuned_strata,
    "shift+tuned+missing": fit_shift_tuned_missing,
    "cde+tuned": fit_cde_tuned,
    "shift+tuned+atoms": fit_shift_tuned_atoms,
    "shift+fitted": fit_shift_fitted,
    "ltmle_tuned_atoms": fit_ltmle_tuned_atoms,
    "ltmle_fitted": fit_ltmle_fitted,
    "ltmle_fold_average_stopping": fit_ltmle_fold_average_stopping,
    "ltmle_tuned_repeats": fit_ltmle_tuned_repeats,
}
