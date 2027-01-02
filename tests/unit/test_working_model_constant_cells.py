"""A longitudinal working model that reads a cell whose outcomes are all equal (X319).

In a cell without an event the fitted mean runs to 0 and so do the residuals.  The influence curve
then holds no variance of the cell, so the interval of a coefficient that only such cells set is
narrow and centred far from the truth.  The point fits withhold it as
``constant_arm_cell_plugin``.
"""

from __future__ import annotations

import warnings
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import optimize
from scipy.special import expit
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly.inference import _projection_leverage as leverage
from cleverly.inference._projection_leverage import constant_cells
from cleverly.longitudinal import LTMLE, SDR, BlipProjection
from cleverly.longitudinal.msm import cell_outcomes
from cleverly.msm import LINKS, MSM

WITHHELD = "few_deciding_units_plugin"
#: The logistic fluctuation has no finite solution beside a silent cell, which says so first.
SEPARATED = "separated_score_plugin"
HELD = (WITHHELD, SEPARATED)
TERMS = ("1", "a", "v", "av")


def _forms(entry: Any) -> tuple[np.ndarray, np.ndarray]:
    """The quadratic forms of the part a combination reads and of the whole."""
    return entry.read @ entry.read.T, entry.whole @ entry.whole.T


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
    ((part, whole),) = map(_forms, constant_cells(design, weights, observed, values))
    assert part == pytest.approx(np.outer(inverse[:, 3], inverse[:, 3]), abs=1e-12)
    assert whole == pytest.approx(inverse @ inverse.T)
    assert np.flatnonzero(np.diag(part) > 1e-12).tolist() == [3]
    # The untreated cell is read by V and, with the other sign, by the product.
    other = np.tile([[0.0], [1.0], [0.0]], (2, 2))
    other[3:, 0] = 0.0
    ((crossed, _),) = map(_forms, constant_cells(design, weights, observed, other))
    assert crossed == pytest.approx(np.outer(inverse[:, 2], inverse[:, 2]), abs=1e-12)
    # The units of a term scale the forms and not the share.
    units = np.array([1.0, 1e6, 1e-6, 10.0])
    ((scaled, total),) = map(_forms, constant_cells(design * units, weights, observed, values))
    assert np.diag(scaled) / np.diag(total) == pytest.approx(np.diag(part) / np.diag(whole))
    # Any constant is one, and so is a cell that shows no outcome.
    values[3:, 1] = 1.0
    assert _forms(constant_cells(design, weights, observed, values)[0])[0] == pytest.approx(part)
    values[4, 1] = 0.0
    assert constant_cells(design, weights, observed, values) == ()
    observed[3:, 1] = False
    assert _forms(constant_cells(design, weights, observed, values)[0])[0] == pytest.approx(part)
    # A cell without projection weight is no part of the model.
    alone = weights.copy()
    alone[3:, 1] = 0.0
    assert constant_cells(design[:, :, :3], alone, observed, values) == ()


def test_a_model_that_pools_the_constant_cell_is_not_withheld() -> None:
    """Without the product the other cells set every coefficient, and a continuous modifier pools.

    Every row of the continuous modifier is a cell of its own, so every cell is silent.
    """
    design, weights = _saturated()[:, :, :3], np.ones((6, 2))
    observed = np.ones((6, 2), dtype=bool)
    values = np.tile([[0.0], [1.0], [0.0]], (2, 2))
    values[3:, 1] = 0.0
    assert constant_cells(design, weights, observed, values) == ()
    continuous = _saturated()
    continuous[:, :, 2] = np.arange(6.0)[:, None]
    continuous[:, 1, 3] = np.arange(6.0)
    assert constant_cells(continuous, weights, observed, values) == ()
    # Rows 0 and 1 of the second regimen have the only events: the slope there has no finite value.
    values[:, 1] = [1.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    ((part, _),) = map(_forms, constant_cells(continuous, weights, observed, values))
    assert np.flatnonzero(np.diag(part) > 1e-12).tolist() == [1, 3]


def _by_dose(values: list[float]) -> tuple[Any, ...]:
    """Four doses in one pattern of ``V``, one outcome a dose, beside a pattern that varies."""
    dose, v = np.arange(4.0), np.repeat([1.0, 0.0, 0.0], 4)
    dose = np.tile(dose, 3)
    design = np.column_stack([np.ones(12), dose, v, v * dose])[:, None, :]
    outcomes = np.r_[values, np.zeros(4), np.ones(4)][:, None]
    return design, np.ones((12, 1)), np.ones((12, 1), dtype=bool), outcomes


@pytest.mark.parametrize(
    ("values", "held"),
    [
        ([0.0, 0.0, 0.0, 0.0], [2, 3]),  # one value
        ([0.0, 0.0, 1.0, 1.0], [2, 3]),  # separated by dose
        ([0.0, 1.0, 0.0, 1.0], []),  # both values, and no direction separates them
        ([1.0, 0.0, 0.0, 1.0], []),
        ([0.2, 0.7, 0.1, 0.4], []),  # a continuous outcome, one row a cell
    ],
)
def test_silent_cells_that_disagree_keep_the_coefficient(
    values: list[float], held: list[int]
) -> None:
    """Two terms over four silent cells: they pull against each other unless one line splits them."""
    found = constant_cells(*_by_dose(values))
    assert [
        j for part, _ in map(_forms, found) for j in np.flatnonzero(np.diag(part) > 1e-12)
    ] == held


def test_a_share_between_nought_and_one_has_its_hand_value() -> None:
    """The mean of two cells, one of them silent, reads half of its variance there."""
    design = np.eye(2)[None].repeat(3, axis=0)
    values = np.array([[0.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    entry = constant_cells(design, np.ones((3, 2)), np.ones((3, 2), bool), values)
    ((part, whole),) = map(_forms, entry)
    for a, share in (([1.0, 1.0], 0.5), ([1.0, 3.0], 0.1), ([0.0, 1.0], 0.0)):
        assert (a @ part @ a) / (a @ whole @ a) == pytest.approx(share)
    # In units of a tenth of the first term the same combination has a tenth of the coefficient.
    entry = constant_cells(design * [10.0, 1.0], np.ones((3, 2)), np.ones((3, 2), bool), values)
    ((part, whole),) = map(_forms, entry)
    a = np.array([10.0, 1.0])
    assert (a @ part @ a) / (a @ whole @ a) == pytest.approx(0.5)


def test_two_silent_cells_of_one_direction_share_it() -> None:
    """At one unit of variance a cell, the doses 1 and 2 give the slope a variance of 1/5."""
    design = np.array([[[1.0, 0.0]], [[1.0, 0.0]], [[0.0, 1.0]], [[0.0, 2.0]]])
    values = np.array([[0.0], [1.0], [0.0], [0.0]])
    entry = constant_cells(design, np.ones((4, 1)), np.ones((4, 1), bool), values)
    ((part, whole),) = map(_forms, entry)
    assert np.diag(part) == pytest.approx([0.0, 0.2])
    assert np.diag(whole) == pytest.approx([1.0, 0.2])


def test_a_lone_silent_cell_of_a_continuous_outcome_is_unread() -> None:
    """No other cell reads the second term, so the model fits the constant exactly."""
    design = np.eye(2)[None].repeat(3, axis=0)
    values = np.array([[0.1, 0.5], [0.9, 0.5], [0.4, 0.5]])
    entry = constant_cells(design, np.ones((3, 2)), np.ones((3, 2), bool), values)
    ((part, _),) = map(_forms, entry)
    assert np.diag(part) == pytest.approx([0.0, 1.0])


def test_a_part_of_the_rows_ends_the_search_and_never_withholds() -> None:
    rng = np.random.default_rng(0)
    n = 5_000
    v = np.zeros(n)
    v[rng.choice(n, 40, replace=False)] = 1.0
    a = rng.integers(0, 2, n)
    design = np.stack(
        [np.column_stack([np.ones(n), np.full(n, d), v, d * v]) for d in (0.0, 1.0)], axis=1
    )
    observed = a[:, None] == np.arange(2)
    y = rng.integers(0, 2, n).astype(float)
    settings = design, np.ones((n, 2)), observed
    assert constant_cells(*settings, np.repeat(y[:, None], 2, axis=1)) == ()
    y[(v == 1.0) & (a == 1)] = 0.0
    ((part, _),) = map(_forms, constant_cells(*settings, np.repeat(y[:, None], 2, axis=1)))
    assert np.flatnonzero(np.diag(part) > 1e-12).tolist() == [3]


def _cone(cells: np.ndarray, sign: np.ndarray, silent: np.ndarray) -> np.ndarray:
    """The separated cells by one program a cell, over all of the cells at once."""
    sides = cells[silent] * sign[silent, None]
    fixed = cells[~silent]
    out = np.zeros(silent.size, dtype=bool)
    for place, row in zip(np.flatnonzero(silent), sides, strict=True):
        best = optimize.linprog(
            -row,
            A_ub=-sides,
            b_ub=np.zeros(len(sides)),
            A_eq=fixed if len(fixed) else None,
            b_eq=np.zeros(len(fixed)) if len(fixed) else None,
            bounds=[(-1e3, 1e3)] * cells.shape[1],
        )
        out[place] = -best.fun > 1e-4
    return out


@pytest.mark.parametrize("held", [1, 256])
def test_the_separated_cells_are_those_of_one_program_a_cell(
    held: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On small designs of whole numbers, which hold every kind of separation."""
    monkeypatch.setattr(leverage, "_WORKING_CELLS", held)
    rng = np.random.default_rng(3)
    some = 0
    for _ in range(80):
        cells = np.unique(rng.integers(-2, 3, (rng.integers(3, 14), 3)).astype(float), axis=0)
        sign = rng.choice([-1.0, 1.0], len(cells))
        silent = rng.random(len(cells)) < 0.85
        expected = _cone(cells, sign, silent)
        found = leverage._separated(cells, silent, ~silent, sign)
        assert np.array_equal(found, expected)
        some += bool(expected.any()) and not expected.all()
    assert some >= 10


@pytest.mark.parametrize("silent", [True, False])
def test_a_large_fit_with_a_continuous_modifier_solves_small_programs(
    silent: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every row is a cell there, so one program over all of them would need n by n numbers."""
    sizes, shipped = [], leverage._inside

    def spied(moved: np.ndarray) -> Any:
        sizes.append(len(moved))
        return shipped(moved)

    monkeypatch.setattr(leverage, "_inside", spied)
    rng = np.random.default_rng(1)
    n = 20_000
    v, x, a = np.zeros(n), rng.normal(size=n), rng.integers(0, 2, n)
    v[rng.choice(n, 60, replace=False)] = 1.0
    y = rng.integers(0, 2, n).astype(float)
    if silent:
        y[(v == 1.0) & (a == 1)] = 0.0
    design = np.stack(
        [np.column_stack([np.ones(n), np.full(n, d), v, d * v, x, d * x]) for d in (0.0, 1.0)],
        axis=1,
    )
    found = constant_cells(
        design, np.ones((n, 2)), a[:, None] == np.arange(2), np.repeat(y[:, None], 2, axis=1)
    )
    held = [j for part, _ in map(_forms, found) for j in np.flatnonzero(np.diag(part) > 1e-12)]
    assert held == ([3] if silent else [])
    assert sizes and max(sizes) <= 1_024


@pytest.mark.parametrize("gap", [1e-2, 1e-4, 1e-6])
def test_two_separated_groups_close_together_are_found_whole(gap: float) -> None:
    x = np.r_[np.linspace(-1.0, -gap / 2.0, 150), np.linspace(gap / 2.0, 1.0, 150)]
    cells = np.column_stack([np.ones(300), x])
    every = np.ones(300, dtype=bool)
    assert leverage._separated(cells, every, ~every, np.sign(x)).all()
    crossed = np.sign(x)
    crossed[[149, 150]] *= -1.0
    assert not leverage._separated(cells, every, ~every, crossed).any()


def test_a_program_without_an_answer_withholds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(leverage, "_inside", lambda moved: (None, np.zeros(len(moved))))
    assert constant_cells(*_by_dose([0.0, 1.0, 0.0, 1.0]))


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
@pytest.mark.parametrize("levels", [False, True])
def test_the_coefficient_that_reads_the_silent_cell_alone_is_withheld(
    name: str, levels: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(LTMLE, "_check_levels", levels)
    monkeypatch.setattr(SDR, "_check_levels", levels)
    result = FITS[name](True)
    causes = ("",) if name in ("mean", "sdr") else (", one", ", two")
    held = {
        key
        for key, estimate in result.estimates.items()
        if key.startswith("msm_regimen") and not estimate.supplies_inference
    }
    assert held == {f"msm_regimen[av{causes[0]}]"}
    silent = result.estimates[f"msm_regimen[av{causes[0]}]"]
    assert silent.inference in (("constant_node_plugin",) if levels else HELD)
    slope = f"msm_regimen[a{causes[0]}]"
    reads = result.contrast(lambda t: t[0] + t[1], [slope, f"msm_regimen[av{causes[0]}]"])
    assert not reads.supplies_inference


def _counts(zeros: bool, outcome: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """One node with four doses; with ``zeros`` the outcomes are 0 at ``V = 1`` above dose 0."""
    rng = np.random.default_rng(3)
    v = np.repeat([1.0, 0.0], [160, 640])
    dose = np.arange(800) % 4
    y = rng.binomial(8, expit(-1.0 + 0.2 * dose), 800) + 1.0
    if zeros:
        y[(v == 1.0) & (dose > 0)] = 0.0
    frame = pd.DataFrame(
        {"W": rng.normal(size=800), "V": v, "A": dose, "Y": y / 12.0 if outcome == "share" else y}
    )
    return frame, {"treatment": ["A"], "baseline": ["W", "V"], "outcome": "Y"}


@pytest.mark.parametrize("zeros", [True, False])
@pytest.mark.parametrize(
    ("outcome", "link", "top"),
    [
        ("count", "log", 12.0),
        ("share", "logit", 1.0),
        ("count", "again log", 12.0),
        ("share", "again logit", 1.0),
    ],
)
@pytest.mark.parametrize("levels", [False, True])
def test_cells_at_an_end_of_the_range_of_the_link_withhold_the_slope(
    levels: bool, zeros: bool, outcome: str, link: str, top: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(LTMLE, "_check_levels", levels)
    # A link that a user registers has the range that it declares.
    monkeypatch.setitem(LINKS, link, replace(LINKS[link.removeprefix("again ")], name=link))

    def design(label: Any, horizon: int, frame: Any) -> np.ndarray:
        v = np.asarray(frame["V"], dtype=float)
        dose = float(str(label)[1:])
        return np.column_stack([np.ones_like(v), np.full_like(v, dose), v, dose * v])

    result = _fit(
        LTMLE,
        *_counts(zeros, outcome),
        regimens={f"d{dose}": dose for dose in range(4)},
        msm=MSM(design=design, terms=TERMS, design_kind="known", link=link),
        outcome_learner=LinearRegression(),
        q_bounds=(0.0, top),
    )
    if levels and zeros:
        assert result["msm_regimen[av]"].inference == "constant_node_plugin"
    held = {key for key, item in result.estimates.items() if not item.supplies_inference}
    if not levels:
        assert held == {key for key, item in result.estimates.items() if item.inference in HELD}
    assert ("msm_regimen[av]" in held) is zeros
    assert not held & {"msm_regimen[1]", "msm_regimen[a]"}


@pytest.mark.parametrize("name", FITS)
def test_the_same_model_with_events_keeps_every_interval(name: str) -> None:
    result = FITS[name](False)
    assert all(estimate.supplies_inference for estimate in result.estimates.values())


@pytest.mark.parametrize("levels", [False, True])
def test_a_third_regimen_sets_the_coefficient_beside_the_silent_cell(
    levels: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The equation pools cells but a level is checked separately in each regimen."""
    monkeypatch.setattr(LTMLE, "_check_levels", levels)
    result = _fit(
        LTMLE,
        *_panel("end", silent=True),
        regimens={**REGIMENS, "early": (1, 0)},
        msm=_model("logit"),
    )
    if levels:
        assert result["msm_regimen[av]"].inference == "constant_node_plugin"
    else:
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


def _held(result: Any) -> set[str]:
    return {key for key, item in result.estimates.items() if not item.supplies_inference}


@pytest.mark.parametrize("name", ["risk", "hazard"])
def test_the_second_cause_reads_its_own_cell(name: str) -> None:
    frame, columns = _panel("risk", silent=True)
    columns["outcome"] = {cause: columns["outcome"][cause] for cause in ("two", "one")}
    hazard = {"survival_model": "hazard", "targeting": "one_step", "tol": 1e-2}
    result = _fit(
        LTMLE,
        frame,
        columns,
        regimens=REGIMENS,
        msm=_model("logit"),
        **(hazard if name == "hazard" else {}),
    )
    assert _held(result) == {"msm_regimen[av, one]"}


def test_the_outcomes_of_a_cell_are_the_followers_events() -> None:
    """Counted from the frame: a horizon-2 cell shows its events of visit 1, of either cause."""
    frame, columns = _panel("risk", silent=False)
    result = _fit(LTMLE, frame, columns, regimens=REGIMENS, msm=_model("logit"), horizons=[1, 2])
    a1, a2 = frame["A1"].to_numpy(), frame["A2"].to_numpy()
    for msm_fit in result.msm_fits:
        observed, values = cell_outcomes(result.data, msm_fit.fits)
        for k, cell in enumerate(msm_fit.model.cells):
            level = float(cell.label == "always")
            first = (a1 == level) & (frame["C1"] == 1.0)
            gone = (frame["one1"] == 1.0) | (frame["two1"] == 1.0)
            both = first & (gone | ((a2 == level) & (frame["C2"] == 1.0)))
            shown = (first if cell.horizon == 1 else both).to_numpy()
            assert np.array_equal(observed[:, k], shown)
            event = frame[f"{msm_fit.cause}{cell.horizon}"].to_numpy()
            assert np.array_equal(values[shown, k], event[shown])
            assert (gone & first).sum() > 20 and not values[~shown, k].any()


@pytest.mark.parametrize("blip", [False, True])
def test_a_row_of_no_weight_fills_no_cell(blip: bool) -> None:
    frame, columns = _panel("end", silent=False)
    treated = (frame["V"] == 1.0) & (frame["A2"] == 1.0) & frame["Y"].notna()
    if not blip:
        treated &= frame["A1"] == 1.0
    frame.loc[treated, "Y"] = 0.0
    row = frame.index[treated][0]
    frame.loc[row, "Y"] = 1.0
    frame["weight"] = 1.0
    settings: dict[str, Any] = (
        {"nodes": [2], "features": {2: ["V"]}}
        if blip
        else {"regimens": REGIMENS, "msm": _model("logit")}
    )
    estimator = BlipProjection if blip else LTMLE
    assert not _held(_fit(estimator, frame, {**columns, "weights": "weight"}, **settings))
    frame.loc[row, "weight"] = 0.0
    held = _held(_fit(estimator, frame, {**columns, "weights": "weight"}, **settings))
    assert len(held) == 1


def test_a_blip_of_several_slots_withholds_the_silent_one() -> None:
    """Node 1 has a slot for each horizon, and only the first horizon has no event of the cause."""
    frame, columns = _panel("risk", silent=False)
    settings = {"nodes": [1], "features": {1: ["V"]}, "horizons": [1, 2]}
    assert not _held(_fit(BlipProjection, frame, columns, **settings))
    # The treated events of visit 1 are of the other cause, and those of visit 2 stay.
    moved = (frame["V"] == 1.0) & (frame["A1"] == 1.0) & (frame["one1"] == 1.0)
    frame.loc[moved, ["one1", "one2"]] = 0.0
    frame.loc[moved, ["two1", "two2"]] = 1.0
    held = _held(_fit(BlipProjection, frame, columns, **settings))
    assert held == {"blip_projection[A1:1.0:V, one @ t=1]"}


@pytest.mark.parametrize("last", [1e-3, 1e-5, 1e-6])
def test_three_groups_that_compete_for_one_direction_are_found_whole(last: float) -> None:
    rows = [[0.5, 0, 0, 0], [0.6, 0, 0, 0], [0.7, 0, 0, 0], [0, 0.7, 0, 0], [0, 0.8, 0, 0],
            [0, 0, 1, 0], [0, 0, 0, 1], [-1, -1, -1, last]]  # fmt: skip
    cells = np.array(rows)
    cells = cells / np.linalg.norm(cells, axis=0)
    every = np.ones(8, dtype=bool)
    assert leverage._separated(cells, every, ~every, np.ones(8)).all()


def test_a_failed_program_is_no_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    failed = optimize.OptimizeResult(x=np.zeros(6), status=4)
    monkeypatch.setattr(leverage, "linprog", lambda *a, **k: failed)
    assert leverage._farthest(np.eye(3), np.ones(3)) is None


@pytest.mark.parametrize("limits", [(), (0.0,)])
def test_zero_cells_of_a_count_are_separated_under_a_log_link(limits: tuple[float, ...]) -> None:
    dose = np.array([0.0, 0.0, 0.0, 1.0, 2.0])
    design = np.column_stack([np.ones(5), dose])[:, None, :]
    values = np.array([1.0, 2.0, 4.0, 0.0, 0.0])[:, None]
    found = constant_cells(design, np.ones((5, 1)), np.ones((5, 1), bool), values, limits)
    held = [j for part, _ in map(_forms, found) for j in np.flatnonzero(np.diag(part) > 1e-12)]
    assert held == ([1] if limits else [])


def test_the_table_of_a_blip_shows_a_withheld_coefficient_without_an_interval() -> None:
    frame, columns = _panel("end", silent=False)
    frame.loc[(frame["V"] == 1.0) & (frame["A2"] == 1.0) & frame["Y"].notna(), "Y"] = 0.0
    result = _fit(BlipProjection, frame, columns, nodes=[2], features={2: ["V"]})
    table = result.blip(2).set_index("feature")
    shown = table[["std_error", "ci_lower", "ci_upper"]].notna().all(axis=1)
    assert shown.to_dict() == {"intercept": True, "V": False}
    assert table["estimate"].notna().all()


@pytest.mark.parametrize("name", ["mean", "sdr"])
@pytest.mark.parametrize("rows", [600, 100])
def test_the_truncation_curve_replays_what_few_rows_decide(name: str, rows: int) -> None:
    """The fitted bound repeats the fit's labels, or the curve refuses a mismatch."""
    frame, columns = _panel("end", silent=rows == 600)
    estimator, link = (LTMLE, "logit") if name == "mean" else (SDR, "identity")
    result = _fit(estimator, frame.iloc[:rows], columns, regimens=REGIMENS, msm=_model(link))
    if rows == 600:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(estimator, "_check_levels", False)
            original = _fit(
                estimator, frame.iloc[:rows], columns, regimens=REGIMENS, msm=_model(link)
            )
        assert original["msm_regimen[av]"].inference == (SEPARATED if name == "mean" else WITHHELD)
    status = "constant_node_plugin" if rows == 600 else "sparse_arm_plugin"
    assert status in {estimate.inference for estimate in result.estimates.values()}
    curve = result.diagnostics.truncation_curve([result.config.g_bounds])
    replayed = curve.to_frame().set_index("estimand")
    for key, estimate in result.estimates.items():
        assert replayed.loc[key, "psi"] == estimate.psi
