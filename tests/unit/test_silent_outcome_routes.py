"""Fits whose working model rests on rows of one outcome value (X343).

Each route builds its own record of the rows that show it an outcome, from its own weights and
designs.  Every law here has a small group of rows, or of high doses, whose outcomes are all 0 or
vary.  The arithmetic is in ``test_silent_outcomes.py``.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression

import cleverly
from cleverly import CausalStudy, ConditionalContrast, PointTreatment, plotting
from cleverly._inference_status import (
    CONSTANT_OUTCOME_REASON,
    SEPARATED_SCORE_STATUS,
    SPARSE_ROWS_REASON,
    TRUNCATED_CUMULATIVE_STATUS,
)
from cleverly._summary import vocabulary
from cleverly._summary._estimates import plain_status_reason
from cleverly.bases import Linear, Modifiers
from cleverly.data import CausalData
from cleverly.effect_modification import EffectModification
from cleverly.estimators import DRTMLE, TMLE
from cleverly.exceptions import CapabilityError
from cleverly.inference import _projection_leverage as leverage
from cleverly.inference._projection_leverage import DecidingCombination
from cleverly.inference._silent_outcomes import LABELLED_SHARE, WITHHELD_SHARE
from cleverly.interventions import Incremental
from cleverly.longitudinal import IPSI, LTMLE, SDR, BlipProjection, LongitudinalData
from cleverly.msm import MSM
from cleverly.plotting import _core

FEW = "few_deciding_units_plugin"
ROWS = 600


def quiet(call: Callable[[], Any]) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return call()


def frame(size: int, *, events: bool, dose: bool = False, seed: int = 0) -> pd.DataFrame:
    """The first ``size`` rows are the group, or the high doses, and follow each regimen alike.

    With ``events`` a third of them have one, spread over the four treatment paths.  The outcome
    is there as one value at the end (``Y``), as two nodes of one event (``S1``, ``S2``) and as
    two nodes of two causes (``R1``, ``D1``, ``R2``, ``D2``), in which the group has events of
    the second cause in every law.
    """
    rng = np.random.default_rng(seed)
    n = ROWS
    index = np.arange(n)
    thin = index < size
    v = thin.astype(float)
    if dose:
        v = np.where(thin, rng.uniform(0.9, 1.0, n), rng.uniform(0.0, 0.02, n))
    out = pd.DataFrame({"V": v, "X": rng.normal(size=n), "g": index // 2})
    out["A1"], out["A2"] = (index % 2).astype(float), (index // 2 % 2).astype(float)
    hit = (index % 3 == 0) if events else np.zeros(n, dtype=bool)
    out["Y"] = np.where(thin, hit, rng.uniform(size=n) < 0.3).astype(float)
    first = np.where(thin, hit & (index % 2 == 0), rng.uniform(size=n) < 0.2)
    second = np.where(thin, hit, rng.uniform(size=n) < 0.2)
    other = np.where(thin, index % 5 == 1, rng.uniform(size=n) < 0.1)
    out["S1"], out["S2"] = first.astype(float), np.where(first, np.nan, second)
    out["B2"] = np.where(first, np.nan, out["A2"])
    gone = first | (other & (index % 2 == 0))
    out["R1"], out["D1"] = first.astype(float), (gone & ~first).astype(float)
    out["R2"] = np.where(gone, np.nan, second)
    out["D2"] = np.where(gone, np.nan, other & ~second)
    out["C2"] = np.where(gone, np.nan, out["A2"])
    out["stay"] = (rng.uniform(size=n) < 0.95) | thin
    out["w"] = np.exp(0.4 * rng.normal(size=n))
    return out


# ------------------------------------------------------------------ the routes


def by_regimen(label: Any, horizon: Any, data: Any) -> np.ndarray:
    v = np.asarray(data["V"], dtype=float)
    on = float(any(part in str(label) for part in ("always", "high")))
    return np.column_stack([np.ones_like(v), np.full_like(v, on), v])


MODEL = MSM(design=by_regimen, terms=("1", "d", "v"), design_kind="known", link="identity")


def sequential(
    data: pd.DataFrame,
    estimator: Any = LTMLE,
    leading: Any = None,
    *,
    columns: Mapping[str, Any] | None = None,
    **settings: Any,
) -> Any:
    names: dict[str, Any] = {
        "outcome": "Y",
        "treatment": ["A1", "A2"],
        "baseline": ["V", "X"],
        **(columns or {}),
    }
    options: dict[str, Any] = {
        "outcome_learner": LogisticRegression(C=1e6),
        "pseudo_learner": LinearRegression(),
        "treatment_learner": DummyClassifier(),
        "n_folds": 1,
        "random_state": 0,
        "simultaneous": False,
    }
    if estimator is not BlipProjection:
        options["msm"] = MODEL
    if settings.get("survival_model") == "hazard":
        options.pop("pseudo_learner")
        options |= {"targeting": "one_step", "tol": 1e-2}
    leading = {"never": 0, "always": 1} if leading is None else leading
    panel = LongitudinalData.from_frame(data, **names)
    return quiet(lambda: estimator(leading, **(options | settings)).fit(panel))


COLUMNS = ("id", "weights", "replicates", "treatment_probabilities")


def point(data: pd.DataFrame, estimator: Any = TMLE, **settings: Any) -> Any:
    columns = {k: settings.pop(k) for k in COLUMNS if k in settings}
    options: dict[str, Any] = {
        "outcome_learner": LogisticRegression(C=1e6),
        "treatment_learner": DummyClassifier(),
        "cross_fit": False,
        "random_state": 0,
        "simultaneous": False,
    }
    if "msm" not in settings:
        options["effect_modification"] = EffectModification(
            Linear(["V", "X"]), Modifiers(["V", "X"]), "difference"
        )
    container = CausalData.from_frame(
        data.assign(p=0.5), outcome="Y", treatment="A1", covariates=["V", "X"], **columns
    )
    return quiet(lambda: estimator(**(options | settings)).fit(container).single())


def score(data: pd.DataFrame, scale: str = "difference") -> Any:
    study = CausalStudy(
        data[["V", "A1", "Y"]].assign(S=data["V"]),
        design=PointTreatment(outcome="Y", treatment="A1", adjustment=("V",)),
    )
    effect = study.identify(
        ConditionalContrast(Modifiers(["V"]), scale=scale, model=Linear(["V"]))  # type: ignore[arg-type]
    )
    return quiet(
        lambda: effect.assess_score(
            "S",
            computed_from=["V"],
            score_kind="external",
            scale=scale,
            outcome_learner=LogisticRegression(C=1e6),
            treatment_learner=DummyClassifier(),
            cross_fit=False,
            random_state=0,
        )
    )


SURVIVAL = {"outcome": ["S1", "S2"], "treatment": ["A1", "B2"]}
COMPETING = {"outcome": {"r": ["R1", "R2"], "d": ["D1", "D2"]}, "treatment": ["A1", "C2"]}
TILTS = {"low": Incremental(0.5), "high": Incremental(2.0)}


def _censored(data: pd.DataFrame) -> Any:
    held = data.assign(K1=data["stay"].astype(float), K2=1.0)
    held.loc[~data["stay"], ["A2", "K2", "Y"]] = np.nan
    return sequential(
        held,
        BlipProjection,
        [2],
        features={2: ["V"]},
        columns={"censoring": ["K1", "K2"]},
        censoring_learner=DummyClassifier(),
    )


ROUTES: dict[str, Callable[[pd.DataFrame], Any]] = {
    "LTMLE": sequential,
    "SDR": lambda data: sequential(data, SDR),
    "IPSI": lambda data: sequential(data, IPSI, TILTS),
    "survival": lambda data: sequential(data, columns=SURVIVAL),
    "hazard": lambda data: sequential(data, columns=SURVIVAL, survival_model="hazard"),
    "competing": lambda data: sequential(data, columns=COMPETING, survival_model="hazard"),
    "blip": lambda data: sequential(data, BlipProjection, [2], features={2: ["V"]}),
    "blip, censored": _censored,
    "working model": lambda data: point(data, msm=MSM.linear(modifiers=("V",), interaction=False)),
    "projection": point,
    "doubly robust": lambda data: point(
        data,
        DRTMLE,
        outcome_learner=LinearRegression(),
        treatment_probabilities={1: "p", 0: "p"},
    ),
    "score": score,
}


#: The coefficient of the group on each route: of the first cause, and the slope of a score.
SLOPES = {"competing": "msm_regimen[v, r]", "score": "calibration[S]"}


def slope(route: str, data: pd.DataFrame) -> Any:
    result = ROUTES[route](data)
    ends = ("[V]", "[v]", ":V]", ":v]")
    names = [n for n in result.estimates if n == SLOPES.get(route) or n.endswith(ends)]
    assert len(names) == 1
    return result.estimates[names[0]]


@pytest.mark.parametrize("law", ["group of 24", "40 high doses", "80 high doses"])
@pytest.mark.parametrize("route", ROUTES)
def test_each_route_withholds_what_rows_of_one_value_decide(route: str, law: str) -> None:
    size, dose = int("".join(filter(str.isdigit, law))), "dose" in law
    silent = slope(route, frame(size, events=False, dose=dose))
    # A group of its own column has no finite logistic targeting step, and that status comes first.
    first = route in ("LTMLE", "survival", "working model") and not dose
    status = SEPARATED_SCORE_STATUS if first else FEW
    assert (silent.inference, silent.supplies_inference) == (status, False)
    assert silent.deciding[0].silent
    varying = slope(route, frame(size, events=True, dose=dose))
    assert varying.supplies_inference
    assert varying.deciding[0].silent_share < LABELLED_SHARE


def test_a_clipped_bound_takes_the_place_of_the_status_of_a_silent_coefficient() -> None:
    """A bound that hides too much comes first, and the silent reading stays on the estimate."""
    data = frame(40, events=False, dose=True)
    means = sequential(data, msm=None, g_bounds=0.4).estimates.values()
    assert any(item.inference == TRUNCATED_CUMULATIVE_STATUS for item in means)
    for bound, status in ((0.4, TRUNCATED_CUMULATIVE_STATUS), (0.2, FEW)):
        item = sequential(data, g_bounds=bound).estimates["msm_regimen[v]"]
        assert (item.inference, item.supplies_inference) == (status, False)
        assert item.deciding[0].silent


# ------------------------------------------------------------------ the loadings


def _expected(cells: list[tuple[np.ndarray, np.ndarray]], w: np.ndarray, design: Any) -> Any:
    """``w_i sum_c H_ic x_ic'`` times the inverse Jacobian of the least-squares projection."""
    jacobian = sum((w[:, None] * x).T @ x for x in design) / w.size
    total = sum((w * h)[:, None] * x for h, x in cells)
    kept = np.any(np.stack([h != 0.0 for h, _ in cells]), axis=0)
    return (total @ np.linalg.inv(jacobian).T)[kept]


def _loadings(estimate: Any) -> list[np.ndarray]:
    return [block.loadings for block in estimate.deciding[0].design.outcomes]


@pytest.mark.parametrize("route", ["LTMLE", "LTMLE, weighted", "SDR", "IPSI", "blip"])
def test_the_loading_of_an_end_of_study_outcome_is_the_inverse_weight_times_the_design(
    route: str,
) -> None:
    data = frame(24, events=True)
    first, second, v = (data[c].to_numpy() for c in ("A1", "A2", "V"))
    w = data["w"].to_numpy() / data["w"].mean() if "weighted" in route else np.ones(ROWS)
    one = np.ones(ROWS)
    rows = [np.column_stack([one, on * one, v]) for on in (0.0, 1.0)]
    if route == "blip":
        design = np.column_stack([one, v])
        cells = [((2.0 * second - 1.0) * 2.0, design)]
        result, rows = ROUTES[route](data), [design]
    elif route == "IPSI":
        # The odds ratio over the mean of its two values, at each node, with a probability of 1/2.
        ratio = [
            np.where(a == 1.0, d, 1.0) * 2.0 / (1.0 + d)
            for d in (0.5, 2.0)
            for a in (first, second)
        ]
        cells = [(ratio[0] * ratio[1], rows[0]), (ratio[2] * ratio[3], rows[1])]
        result = ROUTES[route](data)
    else:
        chance = [np.average(a, weights=w) for a in (first, second)]
        weight = [
            (first == on) * (second == on) / np.prod([p if on else 1.0 - p for p in chance])
            for on in (0.0, 1.0)
        ]
        cells = list(zip(weight, rows, strict=True))
        columns = {"weights": "w"} if "weighted" in route else None
        result = sequential(data, SDR if route == "SDR" else LTMLE, columns=columns)
    estimate = next(iter(result.estimates.values()))
    (found,) = _loadings(estimate)
    assert np.max(np.abs(found)) > 1.0
    assert found == pytest.approx(_expected(cells, w, rows), rel=1e-6, abs=1e-8)


def test_the_loading_of_a_survival_node_sums_the_horizons_that_read_it() -> None:
    data = frame(24, events=True)
    result = sequential(data, columns=SURVIVAL, horizons=[1, 2])
    first, second, v = (data[c].to_numpy() for c in ("A1", "B2", "V"))
    risk = np.isfinite(second)
    p = np.mean(second[risk])
    one = np.ones(ROWS)
    rows = [np.column_stack([one, on * one, v]) for on in (0.0, 1.0)]
    early = [((first == on) * 2.0, rows[int(on)]) for on in (0.0, 1.0)]
    late = [
        ((first == on) * (second == on) * 2.0 / (p if on else 1.0 - p), rows[int(on)])
        for on in (0.0, 1.0)
    ]
    found = _loadings(next(iter(result.estimates.values())))
    # Two horizons read node 1, and one reads node 2.  A row counts once at a node.
    assert len(found) == 2 and len(found[0]) == ROWS
    for block, cells in zip(found, ([*early, *early], late), strict=True):
        expected = _expected(cells, one, rows * 2)
        assert block == pytest.approx(expected, rel=1e-6, abs=1e-8)


@pytest.mark.parametrize("route", ["projection", "working model"])
def test_the_loading_of_a_point_fit_is_the_inverse_weight_times_the_design(route: str) -> None:
    data = frame(24, events=True)
    a, v, x, one = data["A1"].to_numpy(), data["V"].to_numpy(), data["X"].to_numpy(), np.ones(ROWS)
    if route == "projection":
        design = np.column_stack([one, v, x])
        cells, rows = [((2.0 * a - 1.0) * 2.0, design)], [design]
    else:
        rows = [np.column_stack([one, on * one, v]) for on in (0.0, 1.0)]
        cells = [((a == on) * 2.0, rows[int(on)]) for on in (0.0, 1.0)]
    (found,) = _loadings(next(iter(ROUTES[route](data).estimates.values())))
    assert np.max(np.abs(found)) > 1.0
    assert found == pytest.approx(_expected(cells, one, rows), rel=1e-6, abs=1e-8)


@pytest.fixture
def walks(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """The arguments and the result of each record that a hazard fit builds."""
    from cleverly.longitudinal.hazard import MSMTargets

    calls: list[Any] = []
    original = MSMTargets.outcome_rows

    def kept(self: Any, *args: Any) -> Any:
        out = original(self, *args)
        calls.append((self, *args[:4], out))
        return out

    monkeypatch.setattr(MSMTargets, "outcome_rows", kept)
    return calls


@pytest.mark.parametrize("horizons", [[2], [1, 2]])
def test_the_loading_of_a_hazard_fit_is_the_one_its_walk_solved(
    walks: list[Any], horizons: list[int]
) -> None:
    """A coefficient of one cause loads on the events of the other one too."""
    result = sequential(
        frame(24, events=True), columns=COMPETING, survival_model="hazard", horizons=horizons
    )
    ((targets, state, inputs, seen, piece, blocks),) = walks
    solved = piece.design(np.arange(ROWS)).reshape(ROWS, 2, 2, -1)
    assert [block.cause for block in blocks] == [0, 0, 1, 1]
    for block, (cause, node) in zip(blocks, ((0, 0), (0, 1), (1, 0), (1, 1)), strict=True):
        whole = solved[:, node, cause]
        at = np.any(whole != 0.0, axis=1)
        assert block.loadings == pytest.approx(whole[at], rel=1e-9, abs=1e-12)
        other = slice(3 * (1 - cause), 3 * (1 - cause) + 3)
        assert np.max(np.abs(block.loadings[:, other])) > (0.01 if node < max(horizons) - 1 else -1)
    # The map that carries a silent part is linear, and gives the whole loading for the design.
    design = targets.model.design
    everywhere = np.ones((ROWS, design.shape[1], 2), dtype=bool)
    whole = targets._walk_design(state, inputs, seen)
    for one, two in zip(
        targets._walk_design(state, inputs, seen, design, everywhere), whole, strict=True
    ):
        assert one == pytest.approx(two, rel=1e-12)
    parts = np.random.default_rng(0).uniform(size=(1, design.shape[1], 1))
    halves = [
        targets._walk_design(state, inputs, seen, design * share, everywhere)
        for share in (parts, 1.0 - parts)
    ]
    for place, total in enumerate(whole):
        assert halves[0][place] + halves[1][place] == pytest.approx(total, rel=1e-9, abs=1e-12)
    assert len(result.estimates) == 6


def test_a_competing_event_shows_the_outcome_of_the_later_nodes_at_its_own() -> None:
    """The group has no event of the first cause.  Its rows leave at node 1 by the second."""
    data = frame(24, events=False)
    result = sequential(data, columns=COMPETING, survival_model="hazard", horizons=[2])
    first, second = result.estimates["msm_regimen[v, r]"].deciding[0].design.outcomes[:2]
    assert not first.values[first.codes][:24].any()
    left = np.flatnonzero(data["D1"][:24] == 1.0)
    assert left.size and first.silent.tolist() == left.tolist()
    risk = np.flatnonzero(np.isfinite(data["R2"]) & (data["A1"] == data["C2"]))
    assert risk[second.silent].tolist() == [i for i in risk if i < 24]


# ------------------------------------------------------------------ the reported variance


# ------------------------------------------------------------------ the silent parts


def by_cell(label: Any, horizon: Any, data: Any) -> np.ndarray:
    base = by_regimen(label, horizon, data)
    return np.column_stack([base, base[:, 1] * base[:, 2]])


SATURATED = MSM(design=by_cell, terms=("1", "d", "v", "dv"), design_kind="known")


def _one_cell(size: int = 48) -> pd.DataFrame:
    """The treated rows of the group all have the event, a third of them at node 1."""
    data = frame(size, events=True, seed=3)
    index = np.arange(ROWS)
    cell = (index < size) & (data["A1"] == 1.0)
    data["Y"] = np.where(cell, 1.0, data["Y"])
    # An outcome of the followers alone: the others of the group's treated rows vary at node 2.
    first = np.where(cell, index % 3 == 0, data["S1"] == 1.0)
    data["S1"] = first.astype(float)
    data["B2"] = np.where(first, np.nan, data["A2"])
    late = np.where(cell, data["A2"] == 1.0, index % 5 < 2)
    data["S2"] = np.where(first, np.nan, late)
    return data


def _weighted_model(estimator: Any, **settings: Any) -> Callable[[pd.DataFrame], Any]:
    columns = {"weights": "w", **settings.pop("columns", {})}
    return lambda data: sequential(data, estimator, msm=SATURATED, columns=columns, **settings)


def _group_projection(scale: str) -> Callable[[pd.DataFrame], Any]:
    model = EffectModification(Linear(["V"]), Modifiers(["V"]), scale)  # type: ignore[arg-type]
    return lambda data: point(data, effect_modification=model, weights="w")


CELLS: dict[str, Callable[[pd.DataFrame], Any]] = {
    "LTMLE": _weighted_model(LTMLE),
    "SDR": _weighted_model(SDR),
    "survival": _weighted_model(LTMLE, columns=SURVIVAL, horizons=[2]),
    "hazard": _weighted_model(LTMLE, columns=SURVIVAL, survival_model="hazard", horizons=[2]),
    "blip": lambda data: sequential(
        data, BlipProjection, [2], features={2: ["V"]}, columns={"weights": "w"}
    ),
    "working model": lambda data: point(
        data, msm=MSM.linear(modifiers=("V",), interaction=True), weights="w"
    ),
    "projection": _group_projection("difference"),
    "log-ratio projection": _group_projection("log_ratio"),
    "score": score,
}


@pytest.mark.parametrize("route", CELLS)
def test_the_part_of_a_silent_cell_is_its_whole_loading(route: str) -> None:
    """In a saturated model the cell alone reads its direction, so no other row has a part."""
    data = _one_cell()
    group, first, second = data["V"] == 1.0, data["A1"] == 1.0, data["A2"] == 1.0
    cells = [group & first & second]
    if route in ("survival", "hazard"):
        # At node 1 the rows with the event, whatever they would have taken next.
        early = data["S1"] == 1.0
        cells = [group & first & early, group & first & second & ~early]
    elif route == "blip":
        data["Y"] = np.where(group, second, data["Y"]).astype(float)
        cells = [group & second, group & ~second]
    elif route not in ("LTMLE", "SDR"):
        cells = [group & first]
    estimate = list(CELLS[route](data).estimates.values())[-1]
    blocks = estimate.deciding[0].design.outcomes
    rows = [int(cell.sum()) for cell in cells]
    assert [block.silent.size for block in blocks] == ([sum(rows)] if route == "blip" else rows)
    for block in blocks:
        whole = block.loadings[block.silent]
        assert np.max(np.abs(whole)) > 0.1
        assert block.parts == pytest.approx(whole, rel=1e-6, abs=1e-6 * np.max(np.abs(whole)))
        if route == "score":
            # The risk column has a rule of its own.
            assert not np.any(block.loadings[:, 0])


@pytest.mark.parametrize("route", ["LTMLE", "SDR", "projection", "log-ratio projection"])
def test_the_plain_loading_leaves_out_both_weights_and_nothing_else(route: str) -> None:
    """The scale is the observation weight over the chance of the treatment path."""
    data = _one_cell()
    (block,) = next(iter(CELLS[route](data).estimates.values())).deciding[0].design.outcomes
    follows = np.ones(ROWS, dtype=bool)
    chance = 0.5
    if route in ("LTMLE", "SDR"):
        follows, chance = (data["A1"] == data["A2"]).to_numpy(), 0.25
    w = data["w"].to_numpy()[follows] / data["w"].mean()
    assert block.scale * chance / w == pytest.approx(np.ones(w.size), rel=0.15)


@pytest.mark.parametrize("route", ["LTMLE", "working model", "projection"])
def test_the_share_does_not_change_with_the_unit_of_a_cost(route: str) -> None:
    rng = np.random.default_rng(4)
    amount = np.where(np.arange(ROWS) < 8, 0.0, rng.uniform(0.5, 1.5, ROWS))
    shares = []
    for unit in (1.0, 1_000.0):
        data = frame(8, events=False)
        data["Y"] *= unit * amount
        cost = {"outcome_learner": LinearRegression(), "q_bounds": (0.0, 2.0 * unit)}
        if route == "LTMLE":
            result = sequential(data, **cost)
        elif route == "projection":
            result = point(data, **cost)
        else:
            result = point(data, msm=MSM.linear(modifiers=("V",), interaction=False), **cost)
        shares.append([e.deciding[0].silent_share for e in result.estimates.values()])
    assert max(shares[0]) > WITHHELD_SHARE
    assert shares[1] == pytest.approx(shares[0], rel=1e-6)


@pytest.mark.parametrize(("treated", "terms"), [(4, 6), (8, 10), (20, 25)])
def test_an_arm_with_fewer_rows_than_the_model_has_terms_is_read(treated: int, terms: int) -> None:
    rng = np.random.default_rng(treated)
    names = [f"M{j}" for j in range(terms)]
    data = pd.DataFrame(rng.normal(size=(200, terms)), columns=names)
    data["A"] = (np.arange(200) < treated).astype(float)
    data["Y"] = (np.arange(200) % 2).astype(float)
    model = EffectModification(Linear(names), Modifiers(names), "difference")
    container = CausalData.from_frame(data, outcome="Y", treatment="A", covariates=names)
    result = quiet(
        lambda: (
            TMLE(
                effect_modification=model,
                outcome_learner=LinearRegression(),
                treatment_learner=DummyClassifier(),
                cross_fit=False,
                random_state=0,
                simultaneous=False,
            )
            .fit(container)
            .single()
        )
    )
    assert len(result.estimates) == terms + 1


def test_a_regimen_of_weight_0_adds_no_row_to_a_hazard_fit() -> None:
    def weigh(label: Any, horizon: Any, data: Any) -> np.ndarray:
        return np.full(len(np.asarray(data["V"])), float(str(label) in ("never", "always")))

    model = replace(MODEL, weights=weigh, weights_kind="known")
    plans = {"never": 0, "always": 1, "early": [1, 0], "late": [0, 1]}
    found = []
    for leading in (dict(list(plans.items())[:2]), plans):
        result = sequential(
            frame(24, events=False), LTMLE, leading, msm=model, columns=SURVIVAL,
            survival_model="hazard",
        )  # fmt: skip
        found.append(result.estimates["msm_regimen[v]"].deciding[0])
    one, two = (part.design.outcomes for part in found)
    assert [b.codes.size for b in one] == [b.codes.size for b in two]
    assert one[1].codes.size < 400
    assert found[1].silent_share == pytest.approx(found[0].silent_share, rel=0.02)


# ------------------------------------------------------------------ the variance


def _jk(data: pd.DataFrame, **settings: Any) -> tuple[pd.DataFrame, Any]:
    from cleverly import ReplicateDesign
    from tests.unit.test_replicate_weights import _jk1

    unit = np.arange(ROWS) % 60
    table = _jk1(unit)
    names = [f"r{j}" for j in range(table.shape[1])]
    held = pd.concat([data.assign(one=1.0), pd.DataFrame(table, columns=names)], axis=1)
    return held, ReplicateDesign(tuple(names), "JK1", **settings)


@pytest.mark.parametrize("form", ["rows", "weights", "clusters", "replicates"])
@pytest.mark.parametrize("kind", ["point", "longitudinal"])
def test_the_share_reads_the_variance_that_the_fit_reports(form: str, kind: str) -> None:
    data = frame(24, events=True)
    columns: dict[str, Any] = {
        "rows": {},
        "weights": {"weights": "w"},
        "clusters": {"id": "g"},
        "replicates": {},
    }[form]
    if form == "replicates":
        data, columns["replicates"] = _jk(data)
        columns["weights"] = "one"
    result = point(data, **columns) if kind == "point" else sequential(data, columns=columns)
    for estimate in result.estimates.values():
        (part,) = estimate.deciding
        a = part.coefficients
        read = a @ part.design.variance @ a
        assert read == pytest.approx(estimate.std_error**2, rel=1e-9)


@pytest.mark.parametrize("form", ["refits", "jackknife"])
def test_a_variance_that_needs_refits_reads_the_linearized_form(form: str) -> None:
    """The refits come after the record, which holds the variance of the corrected curve."""
    data = frame(24, events=True)
    model: dict[str, Any] = {
        "msm": MSM.linear(modifiers=("V",), interaction=False),
        "estimands": ["msm"],
        "treatment_learner": LogisticRegression(),
    }
    if form == "refits":
        data, design = _jk(data)
        columns: dict[str, Any] = {"replicates": design, "weights": "one"}
        settings: dict[str, Any] = {"replicate_variance": "refit"}
        same = point(data, **columns, **model)
    else:
        data = data.assign(g=np.arange(ROWS) % 60)
        columns, settings = {"id": "g"}, {"cluster_variance": "jackknife"}
        model |= {"cross_fit": True, "n_folds": 2}
        same = point(data, **columns, **model)
    result = point(data, **columns, **settings, **model)
    for name, estimate in result.estimates.items():
        read, other = (e.deciding[0].design.variance for e in (estimate, same.estimates[name]))
        assert read == pytest.approx(other, rel=1e-9)
        assert estimate.std_error != same.estimates[name].std_error


def _scaled(estimate: Any, share: float) -> DecidingCombination:
    """The estimate's combination in a record whose reported variance gives it ``share``."""
    (part,) = estimate.deciding
    held = part.silent_share
    assert 0.0 < held < 1.0
    factor = held / (1.0 - held) * (1.0 - share) / share
    design = replace(part.design, variance=part.design.variance * factor)
    return DecidingCombination(design, part.coefficients)


def test_the_share_shows_labels_or_withholds() -> None:
    estimate = slope("LTMLE", frame(40, events=False, dose=True))
    read = {share: _scaled(estimate, share) for share in (0.005, 0.05, 0.15)}
    assert [part.silent_share for part in read.values()] == pytest.approx(list(read))
    assert [part.silent for part in read.values()] == [False, False, True]
    assert [part.silent_label for part in read.values()] == [False, True, False]
    assert [part.deciding_df > 0.0 for part in read.values()] == [True, True, False]


# ------------------------------------------------------------------ contrasts and curves


def test_a_contrast_of_two_causes_reads_one_record() -> None:
    """The group has no event of the first cause, and events of the second."""
    result = ROUTES["competing"](frame(24, events=False))
    names = ["msm_regimen[v, r]", "msm_regimen[v, d]"]
    records = {id(e.deciding[0].design) for e in result.estimates.values()}
    assert len(records) == 1
    assert result.estimates[names[1]].supplies_inference
    for sign in (1.0, -1.0):
        contrast = result.contrast(lambda t, sign=sign: t[0] + sign * t[1], names)
        assert (contrast.inference, contrast.supplies_inference) == (FEW, False)
        assert contrast.deciding[0].silent
    shown = ROUTES["competing"](frame(24, events=True)).contrast(lambda t: t[0] - t[1], names)
    assert shown.supplies_inference


def test_a_contrast_of_two_causes_keeps_its_record_beside_replicate_refits() -> None:
    """Such a fit reports the first-order curves, cause by cause, and one record of both."""
    data, design = _jk(frame(24, events=False))
    result = sequential(
        data,
        columns={**COMPETING, "replicates": design, "weights": "one"},
        survival_model="hazard",
        replicate_variance="refit",
        treatment_learner=LogisticRegression(),
        competing_learner=LogisticRegression(),
    )
    names = ["msm_regimen[v, r]", "msm_regimen[v, d]"]
    parts = [result.estimates[name].deciding[0] for name in names]
    assert parts[0].design is parts[1].design
    difference = DecidingCombination(parts[0].design, parts[0].coefficients - parts[1].coefficients)
    assert difference.silent
    assert not result.contrast(lambda t: t[0] - t[1], names).supplies_inference


@pytest.fixture(scope="module")
def curve() -> Any:
    """A projection with a group of 24 rows and no event among them."""
    return point(frame(24, events=False))


def test_a_curve_withholds_labels_and_shows_its_points(curve: Any) -> None:
    grid = {"V": np.linspace(0.0, 1.0, 401), "X": np.zeros(401)}
    drawn = curve.effect_curve()
    model = drawn.model
    read = model.references(grid)
    table = drawn.predict(grid, interval=True)
    labelled = (read.silent > LABELLED_SHARE) & (read.silent <= WITHHELD_SHARE)
    gone = read.silent > WITHHELD_SHARE
    assert not gone[0] and labelled.any() and gone[-1]
    assert np.array_equal(read.withheld, gone)
    assert np.array_equal(np.isnan(table["ci_lower"]), gone)
    supports = model.point_supports(grid)
    said = np.array([CONSTANT_OUTCOME_REASON in item.reason for item in supports])
    assert np.array_equal(said, labelled)
    counted = np.array([SPARSE_ROWS_REASON in item.reason for item in supports])
    assert np.array_equal(counted[~gone], read.sparse[~gone])
    assert "one outcome value" in model.band_refusal(grid)
    # The same point as a contrast of the coefficients.
    at = int(np.flatnonzero(labelled)[0])
    names = ["cate_projection[(intercept)]", "cate_projection[V]"]
    dose = grid["V"][at]
    contrast = curve.contrast(lambda t: t[0] + dose * t[1], names)
    assert contrast.supplies_inference
    assert contrast.deciding[0].silent_share == pytest.approx(read.silent[at], rel=1e-6)
    assert CONSTANT_OUTCOME_REASON in contrast.support.reason
    assert (SPARSE_ROWS_REASON in contrast.support.reason) == bool(read.sparse[at])


def test_a_band_refusal_names_each_point_to_leave_out() -> None:
    """One group without an event, and one of 20 rows with events, which has a t reference."""
    data = frame(24, events=False).assign(X=0.0)
    data.loc[24:43, ["X", "Y"]] = np.column_stack([np.ones(20), np.arange(20) // 2 % 2])
    model = point(data).effect_curve().model
    grid = {"V": np.array([0.0, 0.0, 1.0]), "X": np.array([0.0, 1.0, 0.0])}
    read = model.references(grid)
    assert np.isfinite(read.df[1]) and read.withheld.tolist() == [False, False, True]
    text = model.band_refusal(grid)
    assert "at grid point 1," in text and "at grid point 2 " in text
    assert model.band_refusal({name: value[:1] for name, value in grid.items()}) is None


def test_a_loaded_result_withholds_the_same_contrasts(curve: Any, tmp_path: Any) -> None:
    curve.save(tmp_path / "fit.pkl")
    loaded = cleverly.load(tmp_path / "fit.pkl")
    names = ["cate_projection[(intercept)]", "cate_projection[V]"]
    for dose in (0.0, 0.1, 1.0):
        one, two = (r.contrast(lambda t, d=dose: t[0] + d * t[1], names) for r in (curve, loaded))
        assert (one.inference, one.ci if one.supplies_inference else None) == (
            two.inference,
            two.ci if two.supplies_inference else None,
        )
        assert one.deciding[0].silent_share == two.deciding[0].silent_share


def test_a_replay_at_another_truncation_bound_reads_the_rule_again(curve: Any) -> None:
    table = quiet(lambda: curve.diagnostics.truncation_curve(bounds=[0.05, 0.1]).to_frame())
    withheld = table.set_index("estimand")["std_err"].isna()
    assert withheld["cate_projection[V]"].all()
    assert not withheld["cate_projection[X]"].any()


def test_the_joint_test_and_the_band_leave_out_a_withheld_coefficient() -> None:
    result = point(frame(24, events=False, dose=True), simultaneous=True)
    assert result.estimates["cate_projection[X]"].supplies_inference
    with pytest.raises(CapabilityError):
        result.heterogeneity_test()
    assert result.simultaneous is None or "cate_projection[V]" not in result.simultaneous.bands


# ------------------------------------------------------------------ laws of one route


def test_a_late_node_without_an_event_withholds_beside_an_early_one_with_events() -> None:
    data = frame(24, events=True, dose=True)
    data.loc[: 24 - 1, "S1"] = (np.arange(24) == 6).astype(float)
    data.loc[: 24 - 1, "S2"] = np.where(np.arange(24) == 6, np.nan, 0.0)
    data["B2"] = np.where(data["S1"] == 1.0, np.nan, data["A2"])
    result = sequential(data, columns=SURVIVAL, horizons=[2])
    assert result.estimates["msm_regimen[v]"].inference == FEW


def test_one_side_without_an_event_withholds_an_interaction() -> None:
    """Of the group, the rows of one regimen have events and those of the other have none."""

    def crossed(label: Any, horizon: Any, data: Any) -> np.ndarray:
        base = by_regimen(label, horizon, data)
        return np.column_stack([base, base[:, 1] * base[:, 2]])

    data = frame(48, events=True, dose=True)
    data.loc[(data["V"] > 0.5) & (data["A1"] == 1.0) & (data["A2"] == 1.0), "Y"] = 0.0
    model = MSM(design=crossed, terms=("1", "d", "v", "dv"), design_kind="known")
    result = sequential(data, msm=model)
    shown = {name[-3:]: e.supplies_inference for name, e in result.estimates.items()}
    assert not shown["dv]"]
    assert result.estimates["msm_regimen[v]"].supplies_inference


@pytest.mark.parametrize("arm", [0.0, 1.0])
def test_one_arm_without_an_event_withholds_a_projection(arm: float) -> None:
    data = frame(48, events=True)
    data.loc[(data["V"] == 1.0) & (data["A1"] == arm), "Y"] = 0.0
    estimate = point(data).estimates["cate_projection[V]"]
    assert estimate.deciding[0].silent
    assert not estimate.supplies_inference


@pytest.mark.parametrize("link", ["identity", "log"])
def test_a_group_at_one_value_inside_the_range_is_found(link: str) -> None:
    """The outcome is a count of 0 to 4, and each row of the group has a 2."""
    data = frame(24, events=False)
    rng = np.random.default_rng(3)
    data["Y"] = np.where(data["V"] == 1.0, 2.0, rng.poisson(1.0, ROWS).clip(0, 4))
    settings = {
        "msm": replace(MODEL, link=link),  # type: ignore[arg-type]
        "outcome_learner": LinearRegression(),
        "q_bounds": (0.0, 4.0),
    }
    assert sequential(data, **settings).estimates["msm_regimen[v]"].inference == FEW
    data.loc[: 24 - 1, "Y"] = np.tile([1.0, 2.0, 3.0, 2.0, 1.0], 5)[:24]
    assert sequential(data, **settings).estimates["msm_regimen[v]"].supplies_inference


def test_a_large_group_without_an_event_keeps_its_interval() -> None:
    """Three hundred rows without an event bound the risk near 1%."""
    estimate = slope("LTMLE", frame(300, events=False, dose=True))
    assert estimate.supplies_inference


def test_a_path_of_mixed_treatment_decides_an_incremental_policy() -> None:
    """A pinned limit: a row on an unmixed path has .6 of the loading of a mixed one.

    Six of the 48 rows are on one, and hold a twentieth of the sum of squares.  Their events do
    not count.
    """
    data = frame(48, events=False)
    data.loc[6:47, "A2"] = 1.0 - data.loc[6:47, "A1"]
    data.loc[:5, "A2"] = data.loc[:5, "A1"]
    data.loc[:5, "Y"] = 1.0
    assert ROUTES["IPSI"](data).estimates["msm_regimen[v]"].inference == FEW


def test_a_group_read_through_a_product_alone_is_found() -> None:
    """With ``v x`` and no ``v`` the group sets the coefficient by its rows of large ``x``."""

    def product(label: Any, horizon: Any, data: Any) -> np.ndarray:
        base = by_regimen(label, horizon, data)
        x = np.asarray(data["X"], dtype=float)
        return np.column_stack([base[:, :2], x, base[:, 2] * x])

    model = MSM(design=product, terms=("1", "d", "x", "vx"), design_kind="known")
    result = sequential(frame(24, events=False), msm=model)
    assert result.estimates["msm_regimen[vx]"].inference == FEW
    assert result.estimates["msm_regimen[x]"].supplies_inference


def _doses(size: int, *, events: bool) -> Any:
    """A continuous dose, uniform on 0 to 1 and read from .1 to .9, beside the group."""
    data = frame(size, events=events)
    data["A1"] = np.arange(ROWS) * 0.6180339887 % 1.0
    if events:
        data.loc[: size - 1, "Y"] = (np.arange(size) % 3 == 0).astype(float)
    container = CausalData.from_frame(
        data,
        outcome="Y",
        treatment="A1",
        covariates=["V", "X"],
        treatment_kind="continuous",
    )
    engine = TMLE(
        msm=MSM.linear(doses=(0.1, 0.9), modifiers=("V",), interaction=False),
        outcome_learner=LogisticRegression(C=1e6),
        treatment_learner=LogisticRegression(),
        cross_fit=False,
        random_state=0,
        simultaneous=False,
    )
    return data, quiet(lambda: engine.fit(container).single())


def test_a_continuous_dose_is_read_at_the_doses_received() -> None:
    data, silent = _doses(24, events=False)
    name = next(n for n in silent.estimates if "[V]" in n)
    estimate = silent.estimates[name]
    # The group has no finite logistic targeting step, and that status comes first.
    assert (estimate.inference, estimate.supplies_inference) == (SEPARATED_SCORE_STATUS, False)
    assert estimate.deciding[0].silent
    (block,) = estimate.deciding[0].design.outcomes
    dose = data["A1"].to_numpy()
    assert block.codes.size == np.sum((dose >= 0.1) & (dose <= 0.9))
    assert _doses(24, events=True)[1].estimates[name].supplies_inference


# ------------------------------------------------------------------ the slope of a score


def _scores(law: str) -> Any:
    data = frame(48, events=law != "none", dose=True)
    if law == "one arm":
        data.loc[(data["V"] > 0.5) & (data["A1"] == 1.0), "Y"] = 0.0
    return score(data)


@pytest.mark.parametrize("law", ["none", "one arm"])
def test_the_slope_of_a_score_names_the_rows_of_one_value(law: str) -> None:
    from cleverly.effect_curves import SCORE_REASONS

    assessment = _scores(law)
    found = assessment.estimates["calibration[S]"]
    assert (found.inference, found.supplies_inference) == (FEW, False)
    assert SCORE_REASONS["silent_outcome"][5:] in found.support.reason
    assert SCORE_REASONS["few_deciding"] not in found.support.reason
    both = _scores("both").estimates["calibration[S]"]
    assert both.supplies_inference
    assert "one outcome value" not in both.support.reason


def test_a_log_ratio_score_without_an_event_loses_its_slope_or_stops() -> None:
    from cleverly.exceptions import CleverlyError

    found = score(frame(48, events=False, dose=True), "log_ratio").estimates["calibration[S]"]
    assert (found.inference, found.supplies_inference) == (FEW, False)
    # A group of its own column has no finite targeting step at all.
    with pytest.raises(CleverlyError) as caught:
        score(frame(24, events=False), "log_ratio")
    assert "separation" in repr(caught.value.refusal) + str(caught.value)


# ------------------------------------------------------------------ what the rule leaves alone


@pytest.mark.parametrize("route", ROUTES)
def test_no_estimate_and_no_standard_error_moves(
    route: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = frame(24, events=True)
    ruled = ROUTES[route](data)
    monkeypatch.setattr(
        leverage, "silent_variances", lambda blocks, a: np.zeros(np.atleast_2d(a).shape[0])
    )
    plain = ROUTES[route](data)
    for name, estimate in ruled.estimates.items():
        other = plain.estimates[name]
        assert (estimate.psi, estimate.std_error) == (other.psi, other.std_error)
        assert np.array_equal(estimate.influence_curve, other.influence_curve)
        if estimate.supplies_inference:
            assert estimate.ci == other.ci


def test_rows_that_inform_nothing_change_nothing() -> None:
    """A row of weight 0 with another value, and a row whose outcome is missing."""
    data = frame(24, events=False)
    extra = data.iloc[[3, 7]].copy()
    extra["Y"], extra["w"] = 1.0, 0.0
    more = pd.concat([data.assign(w=1.0), extra], ignore_index=True)
    for route in (point, sequential):
        settings: dict[str, Any] = (
            {"weights": "w"} if route is point else {"columns": {"weights": "w"}}
        )
        plain, padded = route(data), route(more, **settings)
        for name, estimate in plain.estimates.items():
            other = padded.estimates[name]
            assert estimate.supplies_inference == other.supplies_inference
            assert [b.codes.size for b in estimate.deciding[0].design.outcomes] == [
                b.codes.size for b in other.deciding[0].design.outcomes
            ]


def test_a_repeated_fit_reads_each_split() -> None:
    found = point(frame(24, events=False), cross_fit=True, repeats=3)
    estimate = found.estimates["cate_projection[V]"]
    assert estimate.inference == FEW
    shares = [part.silent_share for part in estimate.deciding]
    assert len(set(shares)) == 3 and min(shares) > WITHHELD_SHARE


def test_one_split_that_withholds_withholds_the_estimate() -> None:
    from cleverly.inference.influence import deciding_reference

    silent = slope("LTMLE", frame(24, events=False, dose=True)).deciding[0]
    varying = slope("LTMLE", frame(24, events=True, dose=True)).deciding[0]
    assert deciding_reference([varying, varying])[0] != FEW
    assert deciding_reference([varying, silent, varying])[0] == FEW


@pytest.mark.parametrize("wide", [1.0, 6.0])
def test_the_costs_of_other_cells_do_not_hide_a_silent_cell(wide: float) -> None:
    """Rare large costs in one of four cells, none of them seen, and costs near .1 elsewhere.

    The costs of the cell that the estimate reads with it vary ``wide`` times as much as the rest.
    """
    data = frame(300, events=False)
    silent = (data["V"] == 1.0) & (data["A1"] == 1.0)
    noise = np.random.default_rng(1).uniform(-0.01, 0.01, ROWS)
    noise = np.where((data["V"] == 0.0) & (data["A1"] == 0.0), wide * noise, noise)
    data["Y"] = np.where(silent, 0.0, 0.1 + noise)
    settings: dict[str, Any] = {
        "outcome_learner": LinearRegression(),
        "outcome_by_arm": True,
        "q_bounds": (0.0, 15.0),
        "effect_modification": EffectModification(Linear(["V"]), Modifiers(["V"]), "difference"),
    }
    assert not point(data, **settings).estimates["cate_projection[V]"].supplies_inference
    data.loc[np.flatnonzero(silent)[0], "Y"] = 15.0
    assert point(data, **settings).estimates["cate_projection[V]"].supplies_inference


def test_a_contrast_of_two_records_takes_the_worse_status() -> None:
    from cleverly.inference.influence import derived_deciding

    silent = slope("LTMLE", frame(24, events=False, dose=True))
    varying = slope("LTMLE", frame(24, events=True, dose=True))
    read = derived_deciding([silent, varying], [1.0, -1.0])
    assert read is not None and read.withheld == FEW
    read = derived_deciding([varying, varying], [1.0, -1.0])
    assert read is not None and read.withheld is None


def test_a_direction_read_by_a_silent_cell_of_each_value_is_missed() -> None:
    """Neither value alone reads the direction of the group, so its events hide its silence."""
    data = frame(24, events=False)
    group = data["V"] == 1.0
    data["Y"] = np.where(group, data["A1"], data["Y"])
    found = sequential(data).estimates["msm_regimen[v]"]
    assert found.supplies_inference


def test_the_reports_of_silent_estimates_say_why(curve: Any) -> None:
    withheld = curve.estimates["cate_projection[V]"]
    labelled = curve.contrast(
        lambda t: t[0] + 0.06 * t[1], ["cate_projection[(intercept)]", "cate_projection[V]"]
    )
    assert LABELLED_SHARE < labelled.deciding[0].silent_share <= WITHHELD_SHARE
    assert vocabulary.CONSTANT_OUTCOME in plain_status_reason(labelled)
    # The record of the deciding rows says it too, without the text of the support label.
    bare = replace(labelled, support=replace(labelled.support, reason=""))
    assert vocabulary.CONSTANT_OUTCOME in plain_status_reason(bare)
    assert vocabulary.CONSTANT_OUTCOME not in plain_status_reason(replace(bare, deciding=()))
    drawn = _core.note_text(plotting.forest(withheld))
    assert "one outcome value" in drawn
