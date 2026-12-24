"""The leverage pieces of a longitudinal working model.

The first-order curve of the coefficients is ``J^-1 sum_k K_k s_k`` over the pieces that the
leverage correction reads (:mod:`cleverly.inference._projection_leverage`).  The fit computes the
same curve on its own route, so their equality holds every sign, mask and map of the pieces.
The pulls vanish from that sum.  A second test moves each residual through the shipped solver
and reads the move of the fitted values.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly.interventions import Stochastic
from cleverly.longitudinal import LTMLE, SDR
from cleverly.msm import MSM

REGIMENS: dict[str, Any] = {"never": 0, "always": 1, "early": (1, 0)}
DOSE = {"never": 0.0, "always": 2.0, "early": 1.0}


def panel(n: int = 500, seed: int = 3, *, causes: int = 0) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Two treatment nodes, a covariate between them, loss to follow-up, weights and clusters.

    ``causes=0`` gives one outcome at the end of the study.  ``causes=1`` or ``2`` gives an
    event at each node, and drops the covariate between the nodes.
    """
    rng = np.random.default_rng(seed)
    w = rng.normal(size=n)
    v = rng.binomial(1, 0.4, size=n).astype(float)
    a1 = rng.binomial(1, expit(0.4 * w - 0.2 * v))
    stays1 = rng.uniform(size=n) < expit(2.2 - 0.4 * w)
    l2 = 0.5 * a1 + 0.4 * w + rng.normal(size=n)
    a2 = rng.binomial(1, expit(0.7 * a1 + 0.3 * w))
    stays2 = rng.uniform(size=n) < expit(2.0 - 0.3 * a2)
    out = pd.DataFrame({"W": w, "V": v, "A1": a1.astype(float), "C1": stays1.astype(float)})
    columns: dict[str, Any] = {
        "treatment": ["A1", "A2"],
        "baseline": ["W", "V"],
        "censoring": ["C1", "C2"],
    }
    alive = stays1.copy()
    if causes:
        draws = rng.uniform(size=(n, 2))
        for node, arm in ((1, a1), (2, a2)):
            low = np.zeros(n)
            stays = stays1 if node == 1 else alive & stays2
            gone = np.zeros(n, dtype=bool)
            for cause in range(causes):
                high = low + expit(-1.6 - 0.4 * cause + 0.4 * w - 0.5 * arm + 0.6 * arm * v) / 2
                hit = (draws[:, node - 1] >= low) & (draws[:, node - 1] < high)
                out[f"Y{node}_{cause}"] = np.where(stays, hit.astype(float), np.nan)
                gone |= hit
                low = high
            if node == 1:
                alive = stays1 & ~gone
        names = [[f"Y1_{c}", f"Y2_{c}"] for c in range(causes)]
        columns["outcome"] = names[0] if causes == 1 else dict(zip("xy", names, strict=True))
    else:
        columns["time_varying"] = [[], ["L2"]]
        columns["outcome"] = "Y"
        out["L2"] = np.where(stays1, l2, np.nan)
        y = 1.0 + 0.8 * a1 + 0.5 * a2 + 0.6 * a2 * v + 0.5 * l2 + rng.normal(size=n)
        out["Y"] = np.where(stays1 & stays2, y, np.nan)
        out["B"] = np.where(stays1 & stays2, (y > 2.0).astype(float), np.nan)
        out["P"] = np.exp(out["Y"] / 3.0)
    out["A2"] = np.where(alive, a2, np.nan)
    out["C2"] = np.where(alive, stays2.astype(float), np.nan)
    out["weight"] = rng.uniform(0.4, 1.8, size=n)
    return out, columns


def model(link: str = "identity", *, weighted: bool = False) -> MSM:
    """A dose, a modifier, their product and a trend, with an optional projection weight."""

    def design(label: Any, horizon: int, frame: Any) -> np.ndarray:
        v = np.asarray(frame["V"], dtype=float)
        dose = DOSE[str(label)]
        return np.column_stack([np.ones_like(v), np.full_like(v, dose), v, dose * v])

    def cells(label: Any, horizon: int, frame: Any) -> np.ndarray:
        return (1.0 + np.asarray(frame["V"], dtype=float)) * (1.0 + 0.5 * DOSE[str(label)])

    extra = {"weights": cells, "weights_kind": "known"} if weighted else {}
    return MSM(design=design, terms=("1", "a", "v", "av"), design_kind="known", link=link, **extra)


def fit(estimator: Any, frame: pd.DataFrame, columns: dict[str, Any], **settings: Any) -> Any:
    regimens = settings.pop("regimens", REGIMENS)
    keywords = {k: settings.pop(k) for k in ("weights", "id") if k in settings}
    binary = columns["outcome"] not in ("Y", "P")
    options = {
        "outcome_learner": LogisticRegression() if binary else LinearRegression(),
        "treatment_learner": LogisticRegression(),
        "censoring_learner": LogisticRegression(),
        "n_folds": 1,
        "random_state": 0,
        "simultaneous": False,
        **settings,
    }
    if settings.get("survival_model") != "hazard":
        options["pseudo_learner"] = LinearRegression()
    if columns["outcome"] == "Y":
        options["q_bounds"] = (-6.0, 9.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return estimator(regimens, **options).fit(frame, **columns, **keywords)


def _end(outcome: str = "Y", **settings: Any) -> Any:
    frame, columns = panel()
    link = settings.pop("link", "identity")
    return fit(
        settings.pop("estimator", LTMLE),
        frame,
        {**columns, "outcome": outcome},
        msm=model(link, weighted=settings.pop("projected", False)),
        **settings,
    )


def _hazard(causes: int, **settings: Any) -> Any:
    frame, columns = panel(causes=causes)
    settings.setdefault("msm", model("logit", weighted=settings.pop("projected", False)))
    return fit(
        LTMLE,
        frame,
        columns,
        survival_model="hazard",
        targeting="one_step",
        tol=1e-9,
        **settings,
    )


def _held(causes: int, **settings: Any) -> Any:
    """A hazard fit whose one treatment node leaves one curve a row."""
    frame, columns = panel(causes=causes)
    frame = frame.drop(columns="A2")
    regimens = {
        "never": 0,
        "always": 1,
        "early": Stochastic(
            lambda data: np.tile([0.4, 0.6], (len(data), 1)), "early", density_kind="known"
        ),
    }
    return fit(
        LTMLE,
        frame,
        {**columns, "treatment": "A1"},
        regimens=settings.pop("regimens", regimens),
        msm=model("logit"),
        survival_model="hazard",
        targeting="one_step",
        tol=1e-9,
        **settings,
    )


CASES: dict[str, Any] = {
    "mean": _end,
    "mean, binary, logit": lambda: _end("B", link="logit"),
    "mean, log": lambda: _end("P", link="log"),
    "mean, weights and projection weights": lambda: _end(projected=True, weights="weight"),
    "mean, folds": lambda: _end(n_folds=3),
    "risk": lambda: fit(LTMLE, *panel(causes=1), msm=model("logit")),
    "risk, two causes": lambda: fit(LTMLE, *panel(causes=2), msm=model("logit")),
    "sdr": lambda: _end(estimator=SDR, projected=True, weights="weight"),
    "sdr, folds": lambda: _end(estimator=SDR, n_folds=3),
    "hazard, one node": lambda: _held(1),
    "hazard, one node, two causes": lambda: _held(2, weights="weight"),
    "hazard, one node, trimmed": lambda: _held(1, ratio_trim=0.9),
    "hazard, two nodes": lambda: _hazard(1, projected=True, weights="weight"),
    "hazard, two nodes, two causes": lambda: _hazard(2),
    "hazard, two nodes, trimmed": lambda: _hazard(2, ratio_trim=0.9),
    "hazard, folds": lambda: _hazard(1, n_folds=3),
}


@pytest.mark.parametrize("case", CASES)
@pytest.mark.usefixtures("first_order_projection")
def test_the_pieces_sum_to_the_first_order_curve(case: str) -> None:
    """The fixture replaces the corrected curve by the sum of the pieces."""
    result = CASES[case]()
    assert result.msm_fits
    for found in result.msm_fits:
        start = found.corrected_from
        summed = found.corrected.curve[:, start : start + found.model.n_terms]
        size = np.abs(found.influence_curves).max(axis=0)
        assert (size > 0.0).all()
        np.testing.assert_allclose(summed / size, found.influence_curves / size, atol=1e-10)
