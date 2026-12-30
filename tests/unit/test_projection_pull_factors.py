"""The pulls that a point fit hands to the leverage correction, against its shipped solvers.

A pull says how the fitted values of a piece move when its outcomes do.  It is absent from the
first-order curve, so no exact-law check reads it.  Each test here moves every outcome a little,
refits with a learner that reads no outcome, and compares the move of the targeted means and of
the coefficients with ``D B^-1 U'`` times the move of what they were fitted to.
:mod:`tests.unit.test_longitudinal_projection_pieces` holds the longitudinal families.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import LogisticRegression

from cleverly import CausalStudy, ConditionalContrast, PointTreatment, effect_curves
from cleverly.bases import Linear, Modifiers
from cleverly.effect_modification import EffectModification
from cleverly.estimators import TMLE
from cleverly.inference import influence
from cleverly.msm import MSM

STEP = 1e-3
BOUNDS = (0.0, 6.0)
BASIS = Linear(["V", "X"])
MODIFIERS = Modifiers(["V", "X"])


class Fixed(BaseEstimator, RegressorMixin):
    """The true mean, a little off, whatever the outcome is: an outcome moves the targeting alone."""

    def fit(self, x: Any, y: Any, sample_weight: Any = None) -> Fixed:
        self.span_ = BOUNDS[1] if np.max(y) <= 1.0 else 1.0
        return self

    def predict(self, x: Any) -> np.ndarray:
        a, v, w = np.asarray(x, dtype=float).T[:3]
        return np.asarray((mean(a, v, w) + 0.02 * np.sin(3.0 * w)) / self.span_)


def mean(a: np.ndarray, v: np.ndarray, x: np.ndarray) -> np.ndarray:
    return 2.0 + 0.6 * a + 0.4 * v + 0.3 * a * v + 0.2 * x


def arms_alone(a: Any, w: Any) -> np.ndarray:
    """One column an arm, so that each row loads one column of the covariate."""
    dose = np.broadcast_to(np.asarray(a, dtype=float), (len(w),))
    return np.column_stack([1.0 - dose, dose])


@dataclass(frozen=True)
class Seen:
    """What one correction read, and the coefficients of its fit."""

    pieces: list[Any]
    beta: np.ndarray
    arms: dict[float, np.ndarray]


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    rng = np.random.default_rng(5)
    n = 600
    v = rng.binomial(1, 0.3, n).astype(float)
    x = rng.normal(size=n)
    a = rng.binomial(1, expit(0.5 * x - 0.4 * v)).astype(float)
    # A small residual: the covariate of the log ratio reads the targeted means, which the pull
    # holds fixed, and the gap that leaves is of the residual's order.
    y = mean(a, v, x) + 0.03 * rng.normal(size=n)
    return pd.DataFrame(
        {
            "V": v,
            "X": x,
            "A": a,
            "Y": y,
            "w": rng.uniform(0.4, 1.8, size=n),
            "S": rng.integers(0, 2, n),
            "score": 0.2 * x + 0.1 * v,
        }
    )


def _spied(owner: Any, run: Any, monkeypatch: pytest.MonkeyPatch) -> tuple[Any, list[list[Any]]]:
    calls: list[list[Any]] = []
    shipped = owner.correct

    def spy(pieces: Any, *args: Any, **settings: Any) -> Any:
        calls.append(list(pieces))
        return shipped(pieces, *args, **settings)

    with monkeypatch.context() as patch:
        patch.setattr(owner, "correct", spy)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return run(), calls


CASES: dict[str, dict[str, Any]] = {
    "difference": {"modification": "difference"},
    "difference, linear": {"modification": "difference", "fluctuation": "linear"},
    "difference, folds": {"modification": "difference", "targeting_scheme": "fold"},
    "difference, strata": {"modification": "difference", "strata": "S"},
    "log ratio": {"modification": "log_ratio"},
    "working model": {"link": "identity"},
    "working model, log link": {"link": "log"},
    "arm means, weighted form": {
        "msm": MSM(design=arms_alone, terms=("0", "1"), design_kind="known"),
        "target_weights": True,
    },
    "working model, strata": {"link": "log", "strata": "S"},
}


def _fit(frame: pd.DataFrame, case: str, monkeypatch: pytest.MonkeyPatch) -> Seen:
    settings = dict(CASES[case])
    scale, link = settings.pop("modification", None), settings.pop("link", None)
    strata = settings.pop("strata", None)
    folds = settings.get("targeting_scheme") == "fold"
    if scale is not None:
        settings["effect_modification"] = EffectModification(BASIS, MODIFIERS, scale)
    elif link is not None:
        settings["msm"] = MSM.linear(modifiers=("V",), link=link)
    estimator = TMLE(
        outcome_learner=Fixed(),
        treatment_learner=LogisticRegression(),
        q_bounds=BOUNDS,
        cross_fit=folds,
        n_folds=5,
        random_state=0,
        simultaneous=False,
        tol=1e-13,
        max_iter=500,
        **settings,
    )
    columns = {"outcome": "Y", "treatment": "A", "covariates": ["V", "X", "S"], "weights": "w"}
    if strata is not None:
        columns["strata"] = strata
    result, calls = _spied(influence, lambda: estimator.fit(frame, **columns).single(), monkeypatch)
    (group,) = [g for g in result.fluctuations if g.startswith(("effect_mod", "msm"))]
    arms = result.fluctuations[group].targeted.arms
    low, high = BOUNDS
    names = [name for name in result.estimates if name.startswith(("cate_", "log_crr", "msm"))]
    names = names[: calls[0][0].loading.shape[0]]
    return Seen(
        # The first call corrects the marginal coefficients.
        calls[0],
        np.array([result.estimates[name].psi for name in names]),
        {float(a): low + (high - low) * np.asarray(arms[a], dtype=float) for a in arms},
    )


def _around(frame: pd.DataFrame, run: Any) -> tuple[Any, Any, Any, np.ndarray]:
    noise = np.random.default_rng(8).normal(size=len(frame)) * STEP
    y = frame["Y"].to_numpy()
    low, base, high = (run(frame.assign(Y=y + s * noise)) for s in (-1, 0, 1))
    return low, base, high, 2.0 * noise


def _arrays(piece: Any, mutation: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``U``, ``D`` and the block of each row."""
    n = piece.rows.size if piece.rows is not None else piece.design.shape[0]
    rows = np.arange(n)

    def read(value: Any) -> np.ndarray:
        return np.asarray(value(rows) if callable(value) else value, dtype=float)

    pull = read(piece.pull)
    if mutation == "flat":
        pull = np.ones_like(pull)
    fold = np.zeros(n, dtype=int) if piece.fold is None or mutation == "pooled" else piece.fold
    design = read(piece.design)
    return design * read(piece.score)[:, :, None], design * pull[:, :, None], fold


def _solved(u: np.ndarray, d: np.ndarray, moved: np.ndarray) -> np.ndarray:
    """``B^-1 U' dZ``."""
    pull = np.einsum("irq,irs->qs", u, d)
    return np.linalg.lstsq(pull, np.einsum("irq,ir->q", u, moved), rcond=None)[0]


def _gap(shown: np.ndarray, expected: np.ndarray) -> float:
    return float(np.linalg.norm(shown - expected) / np.linalg.norm(expected))


def _fluctuation_gap(seen: tuple[Any, Any, Any, np.ndarray], mutation: str = "none") -> float:
    """The move of the targeted mean at the received arm against what the piece implies."""
    low, base, high, moved = seen
    u, d, fold = _arrays(base.pieces[0], mutation)
    # The residual is the outcome less its targeted mean.
    shown = moved - (high.pieces[0].residual - low.pieces[0].residual)[:, 0]
    expected = np.zeros_like(moved)
    for code in np.unique(fold):
        own = fold == code
        expected[own] = (d[own] @ _solved(u[own], d[own], moved[own, None]))[:, 0]
    return _gap(shown, expected)


def _projection_gap(
    seen: tuple[Any, Any, Any, np.ndarray], ratio: bool, mutation: str = "none"
) -> float:
    """The move of the coefficients against what the projection's piece implies."""
    low, base, high, _ = seen
    u, d, _ = _arrays(base.pieces[1], mutation)
    move = {a: high.arms[a] - low.arms[a] for a in base.arms}
    if ratio:
        e = expit(base.pieces[1].design[:, 0] @ base.beta)
        # The residual (q1 + q0) e - q1 falls as the fitted value should rise.
        cells = (move[1.0] - (move[0.0] + move[1.0]) * e)[:, None]
    elif u.shape[1] == 1:
        cells = (move[1.0] - move[0.0])[:, None]
    else:
        cells = np.column_stack([move[0.0], move[1.0]])
    return _gap(high.beta - low.beta, _solved(u, d, cells))


@pytest.mark.parametrize("case", CASES)
def test_the_pulls_are_the_moves_of_the_solvers(
    case: str, frame: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _around(frame, lambda rows: _fit(rows, case, monkeypatch))
    ratio = case == "log ratio"
    assert _fluctuation_gap(seen) < (0.01 if ratio else 1e-5)
    assert _projection_gap(seen, ratio) < 1e-5
    # Each factor that is not constant is visible.
    if "linear" not in case:
        assert _fluctuation_gap(seen, "flat") > (0.02 if ratio else 1e-2)
    if ratio or CASES[case].get("link") == "log":
        assert _projection_gap(seen, ratio, "flat") > 1e-2
    if "folds" in case or "strata" in case:
        assert np.unique(seen[1].pieces[0].fold).size == (5 if "folds" in case else 2)
        assert _fluctuation_gap(seen, "pooled") > 1e-2


@pytest.mark.parametrize("scale", ["difference", "log_ratio"])
def test_the_calibration_of_a_score_moves_as_its_projection(
    scale: str, frame: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    def run(rows: pd.DataFrame) -> Seen:
        study = CausalStudy(rows, design=PointTreatment("Y", "A", ["V", "X"], weights="w"))
        effect = study.identify(ConditionalContrast(MODIFIERS, scale=scale, model=BASIS))
        read: list[Any] = []
        shipped = effect_curves._corrected_scores

        def spy(fit: Any, data: Any, pooled: Any, *args: Any) -> Any:
            read.append(pooled)
            return shipped(fit, data, pooled, *args)

        with monkeypatch.context() as patch:
            patch.setattr(effect_curves, "_corrected_scores", spy)
            found, calls = _spied(
                effect_curves,
                lambda: effect.assess_score(
                    "score",
                    computed_from=["V", "X"],
                    score_kind="external",
                    outcome_learner=Fixed(),
                    treatment_learner=LogisticRegression(),
                    q_bounds=BOUNDS,
                    n_folds=5,
                    random_state=0,
                    tol=1e-13,
                ),
                monkeypatch,
            )
        beta = np.array([e.psi for name, e in found.estimates.items() if "calibration" in name])
        # The calibration is solved in the centred and scaled score.
        raw = np.column_stack([np.ones(len(rows)), rows["score"]])
        beta = np.linalg.lstsq(calls[0][1].design[:, 0, :], raw @ beta, rcond=None)[0]
        return Seen(calls[0], beta, {1.0: read[0].q_t, 0.0: read[0].q_r})

    seen = _around(frame, run)
    ratio = scale == "log_ratio"
    assert _fluctuation_gap(seen) < (0.01 if ratio else 1e-5)
    assert _projection_gap(seen, ratio) < 1e-5
    assert _fluctuation_gap(seen, "flat") > 1e-2
    if ratio:
        assert _projection_gap(seen, ratio, "flat") > 1e-2
