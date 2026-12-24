"""A longitudinal working model that reads a cell whose outcomes are all equal (X319).

In a cell without an event the fitted mean runs to 0 and so do the residuals.  The influence curve
then holds no variance of the cell, so the interval of a coefficient that only such cells set is
narrow and centred far from the truth.  The point fits withhold it as
``constant_arm_cell_plugin``.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly.inference._projection_leverage import constant_cells
from cleverly.longitudinal import LTMLE, SDR, BlipProjection
from cleverly.msm import MSM

WITHHELD = "few_deciding_units_plugin"
TERMS = ("1", "a", "v", "av")


def _saturated() -> np.ndarray:
    """Two regimens over the two patterns of ``V``, three rows a pattern: ``(6, 2, 4)``."""
    v = np.repeat([0.0, 1.0], 3)
    one = np.ones(6)
    return np.stack([np.column_stack([one, a * one, v, a * v]) for a in (0.0, 1.0)], axis=1)


def test_a_constant_cell_is_the_share_of_the_inverse_design() -> None:
    design, weights = _saturated(), np.ones((6, 2))
    observed = np.ones((6, 2), dtype=bool)
    values = np.tile([[0.0], [1.0], [0.0]], (2, 2))
    assert constant_cells(design, weights, observed, values) == ()
    values[3:, 1] = 0.0
    cells = np.vstack([design[row, cell] for row in (0, 3) for cell in (0, 1)])
    inverse = np.linalg.inv(cells)
    ((part, whole),) = constant_cells(design, weights, observed, values)
    assert part == pytest.approx(np.outer(inverse[:, 3], inverse[:, 3]), abs=1e-12)
    assert whole == pytest.approx(inverse @ inverse.T)
    assert np.flatnonzero(np.diag(part) > 1e-12).tolist() == [3]
    # The units of a term scale the forms and not the share.
    units = np.array([1.0, 1e6, 1e-6, 10.0])
    ((scaled, total),) = constant_cells(design * units, weights, observed, values)
    assert np.diag(scaled) / np.diag(total) == pytest.approx(np.diag(part) / np.diag(whole))
    # Any constant is one, and so is a cell that shows no outcome.
    values[3:, 1] = 1.0
    assert constant_cells(design, weights, observed, values)[0][0] == pytest.approx(part)
    values[4, 1] = 0.0
    assert constant_cells(design, weights, observed, values) == ()
    observed[3:, 1] = False
    assert constant_cells(design, weights, observed, values)[0][0] == pytest.approx(part)
    # A cell without projection weight is no part of the model.
    alone = weights.copy()
    alone[3:, 1] = 0.0
    assert constant_cells(design[:, :, :3], alone, observed, values) == ()


def test_a_model_that_pools_the_constant_cell_is_not_withheld() -> None:
    """Without the product the other cells set every coefficient, and a continuous modifier pools."""
    design, weights = _saturated()[:, :, :3], np.ones((6, 2))
    observed = np.ones((6, 2), dtype=bool)
    values = np.tile([[0.0], [1.0], [0.0]], (2, 2))
    values[3:, 1] = 0.0
    assert constant_cells(design, weights, observed, values) == ()
    continuous = _saturated()
    continuous[:, :, 2] = np.arange(6.0)[:, None]
    assert constant_cells(continuous, weights, observed, values) == ()


# ---- whole fits ----------------------------------------------------------------------------------


def _model(link: str) -> MSM:
    def design(label: Any, horizon: int, frame: Any) -> np.ndarray:
        v = np.asarray(frame["V"], dtype=float)
        dose = float(label != "never")
        return np.column_stack([np.ones_like(v), np.full_like(v, dose), v, dose * v])

    return MSM(design=design, terms=TERMS, design_kind="known", link=link)


def _panel(outcome: str, *, silent: bool) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Two nodes with loss to follow-up; ``silent`` empties the treated cell of events.

    Only the rows that follow the treated regimen under observation lose their events, so a rule
    that read the rows of the pattern without the regimen, or those lost first, would miss it.
    """
    rng = np.random.default_rng(5)
    n = 600
    w, v = rng.normal(size=n), rng.binomial(1, 0.4, n).astype(float)
    a = rng.binomial(1, 0.5, (n, 2)).astype(float)
    stays = rng.random((n, 2)) < 0.9
    treated = (a[:, 0] == 1.0) & (v == 1.0) & stays[:, 0]
    frame = pd.DataFrame({"W": w, "V": v, "A1": a[:, 0], "C1": stays[:, 0].astype(float)})
    columns: dict[str, Any] = {
        "treatment": ["A1", "A2"],
        "baseline": ["W", "V"],
        "censoring": ["C1", "C2"],
    }
    if outcome == "end":
        y = (rng.random(n) < expit(0.3 * w - 0.4 * a[:, 1])).astype(float)
        if silent:
            y[treated & (a[:, 1] == 1.0) & stays[:, 1]] = 0.0
        open_ = stays[:, 0]
        frame["Y"] = np.where(stays.all(axis=1), y, np.nan)
        columns["outcome"] = "Y"
    else:
        one, two = (rng.random((n, 2)) < 0.25 for _ in range(2))
        two &= ~one
        if silent:
            one[treated, 0] = False
            one[treated & (a[:, 1] == 1.0) & stays[:, 1], 1] = False
        gone = (one | two)[:, 0]
        open_ = stays[:, 0] & ~gone
        for name, event in (("one", one), ("two", two)):
            frame[f"{name}1"] = np.where(stays[:, 0], event[:, 0].astype(float), np.nan)
            later = np.where(open_, event[:, 1], event[:, 0]).astype(float)
            seen = stays[:, 0] & (gone | stays[:, 1])
            frame[f"{name}2"] = np.where(seen, later, np.nan)
        columns["outcome"] = {name: [f"{name}1", f"{name}2"] for name in ("one", "two")}
    frame["A2"] = np.where(open_, a[:, 1], np.nan)
    frame["C2"] = np.where(open_, stays[:, 1].astype(float), np.nan)
    return frame, columns


def _fit(estimator: Any, frame: pd.DataFrame, columns: dict[str, Any], **settings: Any) -> Any:
    options = {
        "outcome_learner": LogisticRegression(),
        "treatment_learner": LogisticRegression(),
        "censoring_learner": LogisticRegression(),
        "n_folds": 1,
        "random_state": 0,
        "simultaneous": False,
    }
    if settings.get("survival_model") != "hazard":
        options["pseudo_learner"] = LinearRegression()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return estimator(**(options | settings)).fit(frame, **columns)


REGIMENS = {"never": 0, "always": 1}
FITS: dict[str, Any] = {
    "mean": lambda s: _fit(LTMLE, *_panel("end", silent=s), regimens=REGIMENS, msm=_model("logit")),
    "sdr": lambda s: _fit(SDR, *_panel("end", silent=s), regimens=REGIMENS, msm=_model("identity")),
    "risk": lambda s: _fit(
        LTMLE, *_panel("risk", silent=s), regimens=REGIMENS, msm=_model("logit")
    ),
    "hazard": lambda s: _fit(
        LTMLE,
        *_panel("risk", silent=s),
        regimens=REGIMENS,
        msm=_model("logit"),
        survival_model="hazard",
        targeting="one_step",
        tol=1e-2,
    ),
}


@pytest.mark.parametrize("name", FITS)
def test_the_coefficient_that_reads_the_silent_cell_alone_is_withheld(name: str) -> None:
    result = FITS[name](True)
    causes = ("",) if name in ("mean", "sdr") else (", one", ", two")
    held = {
        key
        for key, estimate in result.estimates.items()
        if key.startswith("msm_regimen") and not estimate.supplies_inference
    }
    assert held == {f"msm_regimen[av{causes[0]}]"}
    silent = result.estimates[f"msm_regimen[av{causes[0]}]"]
    assert silent.inference == WITHHELD
    slope = f"msm_regimen[a{causes[0]}]"
    reads = result.contrast(lambda t: t[0] + t[1], [slope, f"msm_regimen[av{causes[0]}]"])
    assert not reads.supplies_inference


@pytest.mark.parametrize("name", FITS)
def test_the_same_model_with_events_keeps_every_interval(name: str) -> None:
    result = FITS[name](False)
    assert all(estimate.supplies_inference for estimate in result.estimates.values())


def test_a_third_regimen_sets_the_coefficient_beside_the_silent_cell() -> None:
    """Four terms over six cells: the cells with events set every coefficient."""
    result = _fit(
        LTMLE,
        *_panel("end", silent=True),
        regimens={**REGIMENS, "early": (1, 0)},
        msm=_model("logit"),
    )
    assert result.estimates["msm_regimen[av]"].supplies_inference


@pytest.mark.parametrize("silent", [True, False])
def test_a_blip_that_reads_the_silent_cell_is_withheld(silent: bool) -> None:
    frame, columns = _panel("end", silent=False)
    if silent:
        # The blip of node 2 compares its two levels among every row with V = 1.
        frame.loc[(frame["V"] == 1.0) & (frame["A2"] == 1.0) & frame["Y"].notna(), "Y"] = 0.0
    result = _fit(BlipProjection, frame, columns, nodes=[2], features={2: ["V"]})
    held = {key for key, item in result.estimates.items() if not item.supplies_inference}
    assert len(held) == int(silent)
    assert all("V" in key for key in held)
