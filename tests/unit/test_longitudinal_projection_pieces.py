"""The leverage pieces of a longitudinal working model.

The first-order curve of the coefficients is ``J^-1 sum_k K_k s_k`` over the pieces that the
leverage correction reads (:mod:`cleverly.inference._projection_leverage`).  The fit computes the
same curve on its own route, so their equality holds every sign, mask and map of the pieces.
The pulls vanish from that sum.  A second test moves each residual through the shipped solver
and reads the move of the fitted values.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly.inference import _projection_leverage as leverage
from cleverly.interventions import Stochastic
from cleverly.longitudinal import LTMLE, SDR
from cleverly.longitudinal import hazard as hazard_module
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
        options.setdefault("pseudo_learner", LinearRegression())
    if columns["outcome"] == "Y":
        options.setdefault("q_bounds", (-6.0, 9.0))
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
    "mean, folds": lambda: _end(n_folds=5),
    "risk": lambda: fit(LTMLE, *panel(causes=1), msm=model("logit")),
    "risk, two causes": lambda: fit(LTMLE, *panel(causes=2), msm=model("logit")),
    "sdr": lambda: _end(estimator=SDR, projected=True, weights="weight"),
    "sdr, folds": lambda: _end(estimator=SDR, n_folds=5),
    "hazard, one node": lambda: _held(1),
    "hazard, one node, two causes": lambda: _held(2, weights="weight"),
    "hazard, one node, trimmed": lambda: _held(1, ratio_trim=0.9),
    "hazard, two nodes": lambda: _hazard(1, projected=True, weights="weight"),
    "hazard, two nodes, two causes": lambda: _hazard(2),
    "hazard, two nodes, trimmed": lambda: _hazard(2, ratio_trim=0.9),
    "hazard, folds": lambda: _hazard(1, n_folds=5),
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


# ------------------------------------------------------------------------ the pulls


class Fixed(BaseEstimator, RegressorMixin):
    """A regression on the unit scale that reads no outcome, so an outcome moves the targeting alone."""

    def fit(self, x: Any, y: Any, sample_weight: Any = None) -> Fixed:
        return self

    def predict(self, x: Any) -> np.ndarray:
        values = np.nan_to_num(np.asarray(x, dtype=float))
        return np.asarray(0.5 + 0.4 * np.tanh(values.sum(axis=1)), dtype=float)


def _spied(run: Callable[[], Any], monkeypatch: pytest.MonkeyPatch) -> tuple[Any, list[Any]]:
    """A fit and the pieces its leverage correction read."""
    seen: list[Any] = []
    shipped = leverage.correct

    def spy(pieces: Any, *args: Any, **settings: Any) -> Any:
        seen.extend(pieces)
        return shipped(pieces, *args, **settings)

    with monkeypatch.context() as patch:
        patch.setattr(leverage, "correct", spy)
        return run(), seen


def _arrays(piece: Any, mutation: str) -> tuple[np.ndarray, np.ndarray]:
    """``U`` and ``D`` of a piece, as ``(n, R, q)`` arrays."""
    rows = np.arange(piece.rows.size if piece.rows is not None else piece.design.shape[0])

    def read(value: Any) -> np.ndarray:
        return np.asarray(value(rows) if callable(value) else value[rows], dtype=float)

    design, score = read(piece.design), read(piece.score)
    if piece.pull is None:
        moved = np.asarray(
            np.einsum("irs,isq->irq", _event_covariance(piece.covariance.hazards), design)
        )
    else:
        moved = design * read(piece.pull)[:, :, None]
        if mutation == "no pull":
            moved = design
    if mutation == "no weight":
        score = (score != 0.0).astype(float)
    return design * score[:, :, None], moved


def _event_covariance(hazards: np.ndarray) -> np.ndarray:
    n, times, causes = hazards.shape
    out = np.zeros((n, times, causes, times, causes))
    for t in range(times):
        out[:, t, :, t] = np.eye(causes) * hazards[:, t, None] - np.einsum(
            "ij,il->ijl", hazards[:, t], hazards[:, t]
        )
    return out.reshape(n, times * causes, times * causes)


def _pulled(score: np.ndarray, moved: np.ndarray, outcome: np.ndarray) -> np.ndarray:
    """``D B^-1 U' dZ``: the move of the fitted values that the piece implies."""
    pull = np.einsum("irq,irs->qs", score, moved)
    step = np.linalg.lstsq(pull, np.einsum("irq,ir->q", score, outcome), rcond=None)[0]
    return np.asarray(moved @ step, dtype=float)


def _gap(shown: np.ndarray, expected: np.ndarray) -> float:
    return float(np.linalg.norm(shown - expected) / np.linalg.norm(expected))


STEP = 1e-3


def _mean_moves(
    monkeypatch: pytest.MonkeyPatch, mutation: str, link: str = "identity"
) -> list[float]:
    """The gap of each piece of an iterated-mean fit, over a small change of every outcome."""
    frame, columns = panel(400)
    move = np.random.default_rng(8).normal(size=len(frame)) * STEP
    bounds = (-6.0, 9.0) if link == "identity" else (0.0, 40.0)
    span = bounds[1] - bounds[0]

    def run(outcome: np.ndarray) -> Any:
        return fit(
            LTMLE,
            frame.assign(Y=outcome),
            columns,
            msm=model(link, weighted=True),
            q_bounds=bounds,
            weights="weight",
            outcome_learner=Fixed(),
            pseudo_learner=Fixed(),
            tol=1e-12,
        )

    y = frame["Y" if link == "identity" else "P"].to_numpy()
    (low, _), (high, _) = (_spied(lambda s=s: run(y + s * move), monkeypatch) for s in (-1, 1))
    base, pieces = _spied(lambda: run(y), monkeypatch)

    def cells(result: Any, field: str, node: int) -> np.ndarray:
        found = result.msm_fits[0]
        return span * np.column_stack(
            [np.asarray(getattr(cell.steps[node], field), dtype=float) for cell in found.fits]
        )

    gaps = []
    for node in (0, 1):
        score, moved = _arrays(pieces[node], mutation)
        outcome = np.nan_to_num(
            cells(high, "pseudo_outcome", node) - cells(low, "pseudo_outcome", node)
        )
        shown = cells(high, "targeted", node) - cells(low, "targeted", node)
        gaps.append(_gap(np.nan_to_num(shown), _pulled(score, moved, outcome)))
    score, moved = _arrays(pieces[2], mutation)
    outcome = cells(high, "targeted", 0) - cells(low, "targeted", 0)
    found = base.msm_fits[0].model
    shown = found.fitted(high.msm_fits[0].beta) - found.fitted(low.msm_fits[0].beta)
    gaps.append(_gap(shown, _pulled(score, moved, outcome)))
    return gaps


def test_the_pull_of_each_node_is_the_move_of_its_solver(monkeypatch: pytest.MonkeyPatch) -> None:
    assert max(_mean_moves(monkeypatch, "none")) < 1e-6


def test_a_pull_without_its_slope_or_weight_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    # The projection's own slope is 1 on the identity link, so the first mutation is a node's.
    assert min(_mean_moves(monkeypatch, "no pull")[:2]) > 1e-2
    assert min(_mean_moves(monkeypatch, "no weight")) > 1e-3


def test_the_projection_of_a_log_link_has_its_slope(monkeypatch: pytest.MonkeyPatch) -> None:
    assert max(_mean_moves(monkeypatch, "none", "log")) < 1e-5
    assert _mean_moves(monkeypatch, "no pull", "log")[2] > 1e-2


@pytest.mark.parametrize("causes", [1, 2])
def test_the_walk_moves_as_one_piece(causes: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """One piece for each node, or for each cause, implies another move.

    The covariate of the walk depends on the hazards, which the pull holds fixed, so the move
    agrees up to the mean of that change times the residuals.
    """
    frame, columns = panel(4000, causes=causes)
    shipped = hazard_module.walk_curve
    noise = np.random.default_rng(8).normal(size=(len(frame), 2, causes)) * STEP

    def run(sign: int) -> Any:
        def moved(state: Any, inputs: Any, *args: Any, **settings: Any) -> Any:
            events = np.where(inputs.at_risk[:, :, None], inputs.events + sign * noise, 0.0)
            return shipped(state, replace(inputs, events=events), *args, **settings)

        with monkeypatch.context() as patch:
            patch.setattr(hazard_module, "walk_curve", moved)
            return _spied(
                lambda: fit(
                    LTMLE,
                    frame,
                    columns,
                    msm=model("logit"),
                    survival_model="hazard",
                    targeting="one_step",
                    tol=1e-11,
                ),
                monkeypatch,
            )

    (first, (low, low_cells)), (_, (base, cells)), (last, (high, high_cells)) = map(run, (-1, 0, 1))
    # The projection: its residual is the plug-in risk less the fitted one.
    fitted = np.column_stack(
        [
            b.model.fitted(b.beta) - a.model.fitted(a.beta)
            for a, b in zip(first.msm_fits, last.msm_fits, strict=True)
        ]
    )
    plugged = fitted + high_cells.residual - low_cells.residual
    assert _gap(fitted, _pulled(*_arrays(cells, "none"), plugged)) < 1e-4
    assert _gap(fitted, _pulled(*_arrays(cells, "no pull"), plugged)) > 1e-2
    shown = (high.covariance.hazards - low.covariance.hazards).reshape(len(frame), -1)
    outcome = np.where(base.covariance.hazards != 0.0, 2.0 * noise, 0.0).reshape(len(frame), -1)
    score, moved = _arrays(base, "none")

    def apart(groups: np.ndarray) -> np.ndarray:
        """The move when the residuals of each group solve equations of their own."""
        total = np.zeros_like(shown)
        for group in np.unique(groups):
            own = np.flatnonzero(groups == group)
            total[:, own] = _pulled(score[:, own], moved[:, own], outcome[:, own])
        return total

    node, cause = np.repeat([0, 1], causes), np.tile(np.arange(causes), 2)
    together = apart(np.zeros(2 * causes))
    assert _gap(shown, together) < 0.02
    assert _gap(shown, apart(node)) > 0.2
    if causes > 1:
        assert _gap(shown, apart(cause)) > 0.3


def test_a_contrast_across_causes_reads_the_joint_piece(monkeypatch: pytest.MonkeyPatch) -> None:
    """The plug-ins of two causes compete, so the rows that decide a difference read both."""
    frame, columns = panel(500, causes=2)
    names = ["msm_regimen[1, x]", "msm_regimen[1, y]"]

    def deciding() -> tuple[float, Any]:
        result = fit(
            LTMLE,
            frame,
            columns,
            msm=model("logit"),
            survival_model="hazard",
            targeting="one_step",
        )
        contrast = result.contrast(lambda t: t[0] - t[1], names)
        (part,) = contrast.deciding
        return part.deciding_df, result

    joint, result = deciding()
    first, second = (result.estimates[name].deciding[0] for name in names)
    assert first.design is second.design
    by_hand = first.design.deciding_dfs(first.coefficients - second.coefficients)[0]
    assert joint == pytest.approx(float(by_hand), rel=1e-7)

    shipped = hazard_module.working_model_piece

    def apart(*args: Any, **settings: Any) -> Any:
        piece = shipped(*args, **settings)
        cells = piece.covariance.matrix.shape[0] // 2
        own = np.kron(np.eye(2), np.ones((cells, cells)))
        return replace(
            piece, covariance=replace(piece.covariance, matrix=own * piece.covariance.matrix)
        )

    with monkeypatch.context() as patch:
        patch.setattr(hazard_module, "working_model_piece", apart)
        separate, _ = deciding()
    assert abs(separate / joint - 1.0) > 1e-3


def test_three_draws_of_an_unsolved_score_report_one_label_of_few_rows() -> None:
    """The rows that decide a coefficient differ by draw, and the median reads the fewest.

    A step bound of ``1e-4`` leaves the scores unsolved, so every draw is stamped again.
    """
    rng = np.random.default_rng(0)
    n = 600
    w, v = rng.normal(size=n), np.zeros(n)
    v[rng.choice(n, 36, replace=False)] = 1.0
    a1 = (rng.random(n) < expit(0.3 * w)).astype(float)
    c1 = (rng.random(n) < expit(2.5 + 0.3 * w)).astype(float)
    l2 = 0.5 * w + 0.4 * a1 + rng.normal(size=n)
    a2 = (rng.random(n) < expit(0.3 * l2)).astype(float)
    c2 = c1 * (rng.random(n) < expit(2.5 + 0.3 * l2))
    y = (rng.random(n) < expit(0.4 * (w + l2 + a2) + 0.5 * (a1 + v - 1.0))).astype(float)
    frame = pd.DataFrame({"W": w, "V": v, "A1": a1, "C1": c1, "L2": l2, "A2": a2, "C2": c2, "Y": y})
    frame.loc[c1 == 0.0, ["L2", "A2"]] = np.nan
    frame.loc[c2 == 0.0, "Y"] = np.nan

    def design(label: Any, horizon: Any, history: Any) -> np.ndarray:
        level = np.asarray(history["V"], dtype=float)
        return np.column_stack([np.ones(level.size), np.full(level.size, label == "always"), level])

    model = MSM(
        design=design,
        terms=("1", "always", "V"),
        weights=lambda label, horizon, history: np.ones(len(history)),
        design_kind="known",
        weights_kind="known",
    )
    fitted = LTMLE(
        {"always": 1, "never": 0},
        msm=model,
        n_folds=5,
        repeats=3,
        step_bound=1e-4,
        random_state=1,
        simultaneous=False,
        outcome_learner=LogisticRegression(),
        pseudo_learner=LinearRegression(),
        treatment_learner=LogisticRegression(),
        censoring_learner=LogisticRegression(),
    ).fit(
        frame,
        outcome="Y",
        treatment=["A1", "A2"],
        baseline=["W", "V"],
        time_varying=[[], ["L2"]],
        censoring=["C1", "C2"],
    )
    thin = fitted.estimates["msm_regimen[V]"]
    counts = [draw.estimates[thin.name].deciding[0].deciding_df for draw in fitted._repeats]
    assert len({round(count, 1) for count in counts}) == 3
    assert thin.stamped_df == pytest.approx(min(counts))
    assert thin.inference == "sparse_arm_plugin"
    assert "Targeting did not solve" in thin.support.reason
    assert thin.support.reason.count("Few rows decide") == 1
