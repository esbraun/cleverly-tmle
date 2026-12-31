"""The risk rows of a score assessment: their correction, and the cells no outcome informs (X336)."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer

from cleverly import CausalStudy, ConditionalContrast, PointTreatment, ReplicateDesign
from cleverly import _score_cells as cells
from cleverly import effect_curves as ec
from cleverly.bases import Modifiers
from cleverly.exceptions import CapabilityError, DataError
from cleverly.inference._projection_leverage import combine
from cleverly.inference.results import smooth_contrast
from tests.unit.test_replicate_weights import _jk1, _jkn

FEW = "few_deciding_units_plugin"
CONSTANT = "constant_arm_cell_plugin"
RISK = "risk_difference"
SCALES = ("difference", "log_ratio")
DECLARED = ("cluster", "weights", "replicates", "missingness")


def frame(
    s: np.ndarray, *, binary: bool = True, seed: int = 0, z: np.ndarray | None = None
) -> pd.DataFrame:
    """A randomized draw with the score ``s``, which modifies the effect."""
    rng = np.random.default_rng(seed)
    n = s.size
    w, a = rng.uniform(-1.0, 1.0, n), rng.permutation(np.arange(n) % 2)
    mean = -0.4 + 0.6 * w + a * (0.3 + 0.8 * s)
    y = rng.binomial(1, expit(mean)) if binary else 2.0 + mean + rng.normal(size=n)
    out = pd.DataFrame({"Y": y, "A": a, "W": w, "S": s, "psu": np.arange(n) % 40, "wt": 1.0})
    return out if z is None else out.assign(Z=z)


def assess(data: pd.DataFrame, scale: str = "difference", **settings: Any) -> Any:
    declared = {k: settings.pop(k) for k in DECLARED if k in settings}
    study = CausalStudy(
        data,
        design=PointTreatment(outcome="Y", treatment="A", adjustment=("W", "S"), **declared),
    )
    if "Z" in data:
        settings |= {"compare": "Z", "compare_computed_from": ["W"]}
    binary = set(np.unique(data["Y"].dropna())) <= {0, 1}
    options: dict[str, Any] = {
        "computed_from": ["S"],
        "score_kind": "external",
        "scale": scale,
        "outcome_learner": LogisticRegression() if binary else LinearRegression(),
        "treatment_learner": LogisticRegression(),
        "cross_fit": False,
        "random_state": 0,
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return study.identify(ConditionalContrast(Modifiers(["S"]))).assess_score(
            "S", **(options | settings)
        )


def pattern(n: int, *values: float) -> np.ndarray:
    return np.asarray(values)[np.arange(n) // 2 % len(values)]


# ---- The correction -----------------------------------------------------------------------------


@pytest.mark.parametrize("scale", SCALES)
def test_each_curve_is_the_explicit_correction(scale: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """With one residual a row and its model variance, a unit's root is ``(1 - h)^(-1/2)``."""
    n = 300
    data = frame(pattern(n, 0.0, 0.5, 1.0), z=np.linspace(0.0, 1.0, n))
    held: dict[str, Any] = {}
    shipped = ec._corrected_scores

    def spy(fit: Any, rows: Any, pooled: Any, *args: Any) -> Any:
        held["pooled"] = pooled
        return shipped(fit, rows, pooled, *args)

    monkeypatch.setattr(ec, "_corrected_scores", spy)
    found = assess(data, scale)
    pooled = held["pooled"]
    a, y = data["A"].to_numpy(), data["Y"].to_numpy()
    treated = a == 1
    inverse = pooled.weight_t + pooled.weight_r
    q = np.column_stack([pooled.q_t, pooled.q_r])
    own = np.where(treated, q[:, 0], q[:, 1])

    def leverage(rows: np.ndarray, variance: np.ndarray) -> np.ndarray:
        gram = (rows * variance[:, None]).T @ rows
        return variance * np.sum(rows * np.linalg.solve(gram, rows.T).T, axis=1)

    clever = np.where(treated[:, None], pooled.numerators_t, pooled.numerators_r)
    h = leverage(clever * inverse[:, None], own * (1.0 - own))
    residual = inverse * (y - own) / np.sqrt(1.0 - h)
    ate = float(np.mean(q[:, 0] - q[:, 1]))
    best = float(np.log(q[:, 0].mean() / q[:, 1].mean()))
    risks = []
    for name in ("S", "Z"):
        s = data[name].to_numpy()
        if scale == "difference":
            tau = q[:, 0] - q[:, 1]
            omega = np.column_stack([-2.0 * (s - ate), 2.0 * (s - ate)])
            plug_in = s**2 - 2.0 * s * tau + 2.0 * ate * tau
        else:
            at = [np.column_stack([np.logaddexp(0, -v), np.logaddexp(0, v)]) for v in (s, best)]
            omega = at[0] - at[1]
            plug_in = np.sum(q * omega, axis=1)
        curve = np.where(treated, omega[:, 0], omega[:, 1]) * residual
        curve = curve + (plug_in - plug_in.mean()) / np.sqrt(1.0 - 1.0 / n)
        risks.append(curve)
        report = found if name == "S" else found.compared
        np.testing.assert_allclose(report[RISK].influence_curve, curve, rtol=1e-7, atol=1e-9)
        phi = np.column_stack([np.ones(n), s])
        if scale == "difference":
            sign, direction, jacobian = 1.0, np.where(treated, 1.0, -1.0), phi.T @ phi / n
            left = tau - phi @ np.linalg.lstsq(phi, tau, rcond=None)[0]
            slope = np.ones(n)
        else:
            beta = [report["calibration[(intercept)]"].psi, report[f"calibration[{name}]"].psi]
            e, total = expit(phi @ beta), q.sum(axis=1)
            sign, direction, slope = -1.0, np.where(treated, e - 1.0, e), total * e * (1.0 - e)
            left, jacobian = total * e - q[:, 0], phi.T @ (slope[:, None] * phi) / n
        # The working variance of the projection is constant, and its pull is the slope.
        along = np.linalg.solve(phi.T @ (slope[:, None] * phi), phi.T).T
        fitted = 1.0 - 2.0 * slope * np.sum(phi * along, axis=1)
        fitted += slope**2 * np.sum((along @ (phi.T @ phi)) * along, axis=1)
        bracket = direction * residual + left / np.sqrt(fitted)
        expected = sign * np.linalg.solve(jacobian, (phi * bracket[:, None]).T).T
        for column, label in enumerate(("(intercept)", name)):
            shown = report[f"calibration[{label}]"].influence_curve
            np.testing.assert_allclose(shown, expected[:, column], rtol=1e-7, atol=1e-9)
    paired = found[f"{RISK}[S - Z]"]
    np.testing.assert_allclose(paired.influence_curve, risks[0] - risks[1], rtol=1e-7, atol=1e-9)
    (part,) = paired.deciding
    single = [report[RISK].deciding[0] for report in (found, found.compared)]
    apart = combine([(1.0, single[0]), (-1.0, single[1])])
    assert part.row_count == pytest.approx(apart.row_count, rel=1e-6)


def test_the_working_variance_of_a_paired_row_reads_the_covariance_of_two_scores() -> None:
    """The plug-in terms of two scores that nearly agree cancel in their paired row."""
    n = 600
    s = pattern(n, 0.0, 0.5, 1.0)
    found = assess(frame(s, z=s + 0.02 * np.random.default_rng(5).normal(size=n)))
    (paired,), (single,) = (found[name].deciding for name in (f"{RISK}[S - Z]", RISK))
    held = [part.design.units.quadratic(part.coefficients).sum() for part in (paired, single)]
    assert 0.0 < held[0] < 0.01 * held[1]


@pytest.mark.parametrize("scale", SCALES)
def test_a_paired_row_of_two_scores_that_nearly_agree(scale: str) -> None:
    """Its variance falls with the square of the distance, down to where no digit is left."""
    n = 1_200
    rng = np.random.default_rng(100)
    s, noise = rng.uniform(size=n), rng.normal(size=n)
    columns = pd.DataFrame(_jk1(np.arange(n) % 40), columns=[f"r{j}" for j in range(40)])
    design = ReplicateDesign(tuple(columns), "JK1")

    def row(distance: float) -> Any:
        data = pd.concat([frame(s, z=s + distance * noise), columns], axis=1)
        return assess(data, scale, weights="wt", replicates=design)[f"{RISK}[S - Z]"]

    limit = row(1e-3).std_error / 1e-3
    assert row(1e-5).std_error == pytest.approx(1e-5 * limit, rel=0.01)
    for distance in (1e-6, 3e-7, 1e-8, 1e-10):
        if scale == "log_ratio" and distance == 1e-10:
            with pytest.raises(DataError, match="too close for one fit"):
                row(distance)
            continue
        found = row(distance)
        if found.supplies_inference:
            assert found.std_error == pytest.approx(distance * limit, rel=0.01)


def test_a_replicate_design_reads_the_units_of_each_row() -> None:
    n = 800
    data = frame(pattern(n, 0.0, 1.0))
    rare = data["psu"].to_numpy() < 6
    # The score is 1 in six sampling units alone.
    data = frame(rare.astype(float))
    columns = pd.DataFrame(_jk1(data["psu"].to_numpy()), columns=[f"r{j}" for j in range(40)])
    design = ReplicateDesign(tuple(columns), "JK1")
    result = assess(pd.concat([data, columns], axis=1), weights="wt", replicates=design)
    clustered = assess(data, cluster="psu")
    for label, estimate in result.estimates.items():
        other = clustered.estimates[label]
        assert estimate.supplies_inference and estimate.design_df == 39
        assert estimate.std_error == pytest.approx(other.std_error, rel=2e-3)
        assert estimate.reference_df == pytest.approx(estimate.deciding[0].deciding_df)
    assert result["calibration[S]"].reference_df < 9.0
    emptied = data.assign(A=np.where(rare, 1, data["A"]))
    held = assess(pd.concat([emptied, columns], axis=1), weights="wt", replicates=design)
    assert held["calibration[S]"].inference == held[RISK].inference == FEW
    assert held["calibration[(intercept)]"].supplies_inference


@pytest.mark.parametrize(
    "variance",
    [{"cluster_variance": "jackknife", "cross_fit": True}, {"replicate_variance": "refit"}],
)
def test_a_refit_variance_is_refused_before_any_learner(variance: dict[str, Any]) -> None:
    class Untouched(LogisticRegression):
        def fit(self, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError("a learner was fitted")

    with pytest.raises(CapabilityError, match="does not refit its own fluctuation"):
        assess(
            frame(pattern(200, 0.0, 1.0)),
            cluster="psu",
            outcome_learner=Untouched(),
            treatment_learner=Untouched(),
            **variance,
        )


# ---- Cells without information ------------------------------------------------------------------


def shown(result: Any) -> dict[str, str | None]:
    """The withheld status of each row, or ``None``."""
    return {
        label: None if e.supplies_inference else e.inference
        for label, e in result.estimates.items()
    }


@pytest.mark.parametrize("binary", [True, False])
def test_an_empty_cell_of_a_binary_score(binary: bool) -> None:
    data = frame(pattern(1_200, 0.0, 1.0), binary=binary)
    assert set(shown(assess(data)).values()) == {None}
    data.loc[data["S"] == 1.0, "A"] = 1
    held = assess(data)
    assert shown(held) == {RISK: FEW, "calibration[(intercept)]": None, "calibration[S]": FEW}
    assert held.status == "experimental" and np.isfinite(held[RISK].psi)
    assert ec.SCORE_REASONS["few_deciding"] in held.status_reason
    assert held[RISK].support.label == "experimental"


@pytest.mark.parametrize("arm", [0, 1])
def test_a_constant_cell_of_a_binary_score(arm: int) -> None:
    data = frame(pattern(1_200, 0.0, 1.0))
    cell = np.flatnonzero((data["S"] == 1.0) & (data["A"] == arm))
    data.loc[cell, "Y"] = 1
    held = assess(data)
    assert shown(held) == {
        RISK: CONSTANT,
        "calibration[(intercept)]": None,
        "calibration[S]": CONSTANT,
    }
    assert ec.SCORE_REASONS["constant_cell"] in held.status_reason
    # One other outcome in the cell shows every row again.
    data.loc[cell[0], "Y"] = 0
    assert set(shown(assess(data)).values()) == {None}


@pytest.mark.parametrize("unit", [1e-6, 5e-11, 1e10])
def test_the_unit_of_a_score_moves_no_label_of_its_calibration(unit: float) -> None:
    data = frame(pattern(1_200, 0.0, 1.0))
    data.loc[(data["S"] == 0.0) & (data["A"] == 0), "Y"] = 1
    labels = shown(assess(data))
    assert labels["calibration[(intercept)]"] == labels["calibration[S]"] == CONSTANT
    scaled = shown(assess(data.assign(S=unit * data["S"])))
    calibration = {k: v for k, v in scaled.items() if k != RISK}
    assert calibration == {k: v for k, v in labels.items() if k != RISK}


@pytest.mark.parametrize("arm", [0, 1])
def test_a_constant_cell_of_a_binary_score_stops_a_log_ratio(arm: int) -> None:
    """Its fluctuation reads the cell alone, so it diverges and no row is reported."""
    data = frame(pattern(1_200, 0.0, 1.0))
    data.loc[(data["S"] == 1.0) & (data["A"] == arm), "Y"] = 1
    with pytest.raises(DataError, match="separation_suspected"):
        assess(data, "log_ratio")


@pytest.mark.parametrize("scale", SCALES)
@pytest.mark.parametrize("arm", [0, 1])
@pytest.mark.parametrize("kind", ["empty", "constant"])
def test_a_silent_cell_of_a_score_with_five_values(scale: str, arm: int, kind: str) -> None:
    """The calibration pools the five cells, and the risk row reads each one."""
    data = frame(pattern(2_000, -1.0, -0.5, 0.0, 0.5, 1.0))
    assert set(shown(assess(data, scale)).values()) == {None}
    top = data["S"] == 1.0
    if kind == "empty":
        data.loc[top, "A"] = 1 - arm
    else:
        data.loc[top & (data["A"] == arm), "Y"] = 1
    held = shown(assess(data, scale))
    assert held.pop(RISK) == (FEW if kind == "empty" else CONSTANT)
    assert set(held.values()) == {None}


def test_two_constant_cells_of_one_arm() -> None:
    """The treated outcomes are all 0 at one value and all 1 at the other."""
    data = frame(pattern(800, 0.0, 1.0))
    treated = data["A"] == 1
    data.loc[treated, "Y"] = data.loc[treated, "S"].astype(int)
    assert set(shown(assess(data)).values()) == {CONSTANT}


@pytest.mark.parametrize("arm", [0, 1])
def test_a_constant_arm_withholds_every_row(arm: int) -> None:
    n = 600
    data = frame(np.linspace(0.0, 1.0, n), z=pattern(n, 0.0, 0.3))
    data.loc[data["A"] == arm, "Y"] = 1
    held = assess(data)
    # The rows of one outcome value can carry over a tenth of the variance, and that status is first.
    for found in (shown(held), shown(held.compared)):
        assert CONSTANT in found.values()
        assert set(found.values()) <= {CONSTANT, FEW}


def two_scores(joint_only: bool) -> pd.DataFrame:
    n = 1_600
    s, z = pattern(n, 0.0, 0.0, 1.0, 1.0), pattern(n, 0.0, 1.0, 0.0, 1.0)
    data = frame(s, z=z if joint_only else np.linspace(-1.0, 1.0, n))
    hole = (data["S"] == 1.0) & ((data["Z"] == 0.0) if joint_only else True)
    data.loc[hole, "A"] = 1
    return data


def test_a_joint_empty_cell_withholds_the_paired_row_alone() -> None:
    held = assess(two_scores(True))
    assert shown(held)[f"{RISK}[S - Z]"] == FEW
    assert shown(held)[RISK] is None and set(shown(held.compared).values()) == {None}


def test_a_continuous_score_does_not_hide_the_empty_arm_of_the_other() -> None:
    held = assess(two_scores(False))
    assert shown(held)[f"{RISK}[S - Z]"] == shown(held)[RISK] == FEW
    # The row of the continuous score reads its own patterns alone, as the page says.
    assert set(shown(held.compared).values()) == {None}


def test_a_joint_cell_where_two_nested_scores_agree_moves_nothing() -> None:
    n = 1_600
    s = pattern(n, 0.0, 0.0, 1.0, 2.0)
    z = np.where(s == 2.0, 2.0, pattern(n, 0.0, 0.5, 0.5, 0.0))
    data = frame(s, z=z)
    data.loc[s == 2.0, "A"] = 1
    held = assess(data)
    assert shown(held)[RISK] == FEW
    assert shown(held)[f"{RISK}[S - Z]"] is None


@pytest.mark.parametrize(("rows", "status"), [(2, None), (60, FEW)])
def test_a_rare_value_is_withheld_only_when_it_can_move_the_row(
    rows: int, status: str | None
) -> None:
    n = 2_000
    s = pattern(n, 0.0, 0.5, 1.0)
    s[: 2 * rows : 2] = 1.5
    data = frame(s)
    data.loc[data["S"] == 1.5, "A"] = 1
    assert shown(assess(data))[RISK] == status


def _proportion(n: int = 1_000) -> pd.DataFrame:
    """Five rows at one value of the score, all treated, and an outcome in [0, 1]."""
    s = pattern(n, 0.0, 0.5, 1.0)
    s[:5] = 1.5
    data = frame(s)
    data["Y"] = np.random.default_rng(0).beta(2.0, 5.0, n)
    data.loc[data["S"] == 1.5, "A"] = 1
    return data


@pytest.mark.parametrize("scale", SCALES)
def test_declared_bounds_are_the_range_of_a_continuous_outcome(scale: str) -> None:
    held = assess(_proportion(), scale, q_bounds=(0.0, 1.0))
    assert shown(held)[RISK] == FEW


def test_an_outcome_without_declared_bounds_moves_by_its_standard_deviation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = _proportion()
    data["wt"] = np.random.default_rng(1).lognormal(0.0, 1.0, len(data))
    held: list[float] = []
    shipped = ec.outcome_room

    def spy(predictions: Any, reach: float, *limits: float) -> Any:
        held.append(reach)
        assert limits == (-np.inf, np.inf)
        return shipped(predictions, reach, *limits)

    monkeypatch.setattr(ec, "outcome_room", spy)
    assert shown(assess(data, weights="wt"))[RISK] is None
    y, w = data["Y"].to_numpy(), data["wt"].to_numpy()
    expected = np.sqrt(np.average((y - np.average(y, weights=w)) ** 2, weights=w))
    assert held[0] == pytest.approx(expected, rel=1e-12)
    assert abs(held[0] / np.std(y) - 1.0) > 0.005


def test_a_cell_whose_outcomes_are_all_missing_is_empty() -> None:
    data = frame(pattern(1_200, 0.0, 1.0))
    seen = np.random.default_rng(2).random(len(data)) < 0.9
    settings = {"missingness": "seen", "missingness_learner": LogisticRegression()}

    def hide(rows: np.ndarray) -> pd.DataFrame:
        return data.assign(seen=rows.astype(int), Y=np.where(rows, data["Y"], np.nan))

    assert set(shown(assess(hide(seen), **settings)).values()) == {None}
    gone = seen & ~((data["S"] == 1.0) & (data["A"] == 0)).to_numpy()
    held = assess(hide(gone), **settings)
    assert shown(held)[RISK] == shown(held)["calibration[S]"] == FEW


def test_the_limit_is_a_quarter_of_the_standard_error(monkeypatch: pytest.MonkeyPatch) -> None:
    data = frame(pattern(1_200, 0.0, 1.0))
    error = assess(data)[RISK].std_error
    for share, status in ((0.249, None), (0.251, FEW)):
        found = cells.SilentCells(np.ones((1_200, 2), bool), np.zeros((1_200, 2), bool))
        reply = (found, share * error)
        monkeypatch.setattr(ec._SilentScores, "risk", lambda self, index, r=reply: r)
        assert shown(assess(data))[RISK] == status


# ---- The bound ----------------------------------------------------------------------------------


def _lt(theta: Any) -> Any:
    return np.logaddexp(0.0, -np.asarray(theta))


def _lr(theta: Any) -> Any:
    return np.logaddexp(0.0, np.asarray(theta))


def _bound(
    rng: np.random.Generator, scale: str, *, at_constant: bool
) -> tuple[float, float, float]:
    """The bound, its linear part, and the largest move found by brute force."""
    count = int(rng.integers(2, 6))
    share, s = rng.dirichlet(np.ones(count)), rng.normal(size=count)
    if scale == "difference":
        q, low, high = rng.normal(size=(count, 2)), -np.inf, np.inf
    else:
        q, low, high = rng.uniform(0.05, 0.95, (count, 2)), 0.0, 1.0
    means = share @ q
    if at_constant:
        s[0] = means[0] - means[1] if scale == "difference" else np.log(means[0] / means[1])
    silent = rng.random((count, 2)) < 0.4
    silent[0, 0] |= at_constant
    if scale == "difference":
        ate = means[0] - means[1]
        loading = np.column_stack([-2.0 * (s - ate), 2.0 * (s - ate)])
        slopes = (-2.0 * ate, 2.0 * ate)

        def row(mean: np.ndarray) -> float:
            tau = mean[:, 0] - mean[:, 1]
            return float(share @ (s**2 - 2.0 * s * tau) + (share @ tau) ** 2)
    else:
        c = float(np.log(means[0] / means[1]))
        loading = np.column_stack([_lt(s) - _lt(c), _lr(s) - _lr(c)])
        slopes = (float(_lt(c)), float(_lr(c)))

        def row(mean: np.ndarray) -> float:
            first, second = share @ mean
            entropy = cells._constant_risk(float(first), float(second), "log_ratio")
            return float(share @ (mean[:, 0] * _lt(s) + mean[:, 1] * _lr(s))) - entropy

    weights = share * count
    room = cells.outcome_room(q, 1.0, low, high)

    def gap() -> float:
        return cells.constant_gap(weights, silent, room, q, slopes, scale=scale, low=low, high=high)

    bound = cells.risk_move(weights, silent, loading, room, gap)
    linear = cells.risk_move(weights, silent, loading, room)
    here, worst = row(q), 0.0
    for trial in range(200):
        u = rng.random((count, 2)) if trial % 2 else rng.integers(0, 2, (count, 2))
        moved = q + np.where(silent, room[0] + (room[1] - room[0]) * u, 0.0)
        worst = max(worst, abs(row(moved) - here))
    return bound, linear, worst


@pytest.mark.parametrize("scale", SCALES)
def test_no_move_of_the_silent_cells_exceeds_the_bound(scale: str) -> None:
    rng = np.random.default_rng(0)
    found = np.array([_bound(rng, scale, at_constant=k % 4 == 0) for k in range(300)])
    bound, linear, worst = found.T
    assert np.all(worst <= bound * (1.0 + 1e-9) + 1e-12)
    # It is reached, and the part that is not linear in the means is needed.
    assert np.max(worst[bound > 0] / bound[bound > 0]) > 0.99
    assert np.max(worst - linear) > 0.01


@pytest.mark.parametrize("scale", SCALES)
def test_a_score_at_the_best_constant_is_withheld_by_the_curvature(
    scale: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The derivative there is 0, so only the curvature of the constant's risk shows the cell."""
    n = 2_000
    data = frame(pattern(n, 0.0, 1.0, 2.0))
    data.loc[data["S"] == 1.0, "A"] = 1
    for _ in range(12):
        # The estimate of the constant moves with the score, so the fixed point is iterated.
        found = assess(data, scale)
        q = _means(data, scale, monkeypatch)
        best = q[0] - q[1] if scale == "difference" else float(np.log(q[0] / q[1]))
        middle = ~data["S"].isin([0.0, 2.0])
        if abs(data.loc[middle, "S"].iloc[0] - best) < 1e-6:
            break
        data.loc[middle, "S"] = best
    assert shown(found)[RISK] == FEW
    monkeypatch.setattr(ec, "constant_gap", lambda *args, **settings: 0.0)
    assert shown(assess(data, scale))[RISK] is None


def _means(data: pd.DataFrame, scale: str, monkeypatch: pytest.MonkeyPatch) -> np.ndarray:
    """The targeted arm means of an assessment."""
    held: list[np.ndarray] = []
    shipped = ec.outcome_room

    def spy(predictions: np.ndarray, *args: Any) -> Any:
        held.append(predictions.mean(axis=0))
        return shipped(predictions, *args)

    with monkeypatch.context() as patch:
        patch.setattr(ec, "outcome_room", spy)
        assess(data, scale)
    return held[0]


def test_a_bound_that_is_not_finite_withholds() -> None:
    silent, loading = np.ones((4, 2), bool), np.full((4, 2), np.nan)
    room = (-np.ones((4, 2)), np.ones((4, 2)))
    assert cells.risk_move(np.ones(4), silent, loading, room) == np.inf
    assert cells.risk_move(np.ones(4), ~silent, loading, room) == 0.0
    # Both arm means can reach 0, where the constant of a log ratio has no value.
    q = np.full((4, 2), 0.2)
    room = cells.outcome_room(q, 1.0, 0.0, 1.0)
    gap = cells.constant_gap(
        np.ones(4), silent, room, q, (0.7, 0.7), scale="log_ratio", low=0.0, high=1.0
    )
    assert np.isfinite(gap) and gap > 0.0


def test_a_set_with_many_patterns_is_not_read() -> None:
    n = 22 * 4
    arm, y = np.arange(n) % 2 * 1.0, np.ones(n)
    for count, read in ((10, True), (11, False)):
        values = (np.arange(n) // 2 % count).astype(float)[:, None]
        found = cells.silent_cells([values], arm, np.ones(n, bool), y, binary=True)
        assert found.constant.any() == read
    values = np.array([0.0, 0.0, 1.0, 1.0])[:, None]
    weight = np.array([True, True, True, False])
    found = cells.silent_cells(
        [values], np.array([1.0, 0.0, 1.0, 0.0]), weight, np.zeros(4), binary=False
    )
    # The one untreated row at the second value has no weight.
    assert found.empty.tolist() == [[False, False], [False, False], [False, True], [False, False]]


SL, IN, RD = "calibration[S]", "calibration[(intercept)]", RISK
UNITS = (1e-12, 1e-10, 1e-8, 1e8, 1e10, 1e12)


def held(data: pd.DataFrame, scale: str, monkeypatch: pytest.MonkeyPatch, **kw: Any) -> Any:
    calls, shipped = [], ec.score_assessment
    with monkeypatch.context() as m:
        m.setattr(ec, "score_assessment", lambda *a, **k: calls.append((a, k)) or shipped(*a, **k))
        assess(data, scale, **kw)
    (fit, rows, scores), options = calls[0]
    return (
        lambda s: shipped(fit, rows, {**scores, "S": s}, **options),
        np.asarray(scores["S"], float),
        rows,
    )


@pytest.mark.parametrize("form", ["unit", "level", "stamp"])
@pytest.mark.parametrize("clustered", [False, True])
def test_t2_a_change_of_unit_or_level_on_the_difference_scale(
    form: str, clustered: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = frame(pattern(1200, 0.0, 0.3, 1.0))
    call, s, rows = held(
        data, "difference", monkeypatch, **({"cluster": "psu"} if clustered else {})
    )
    base = call(s)
    for unit, level in {
        "unit": [(u, 0.0) for u in UNITS],
        "level": [(1.0, 1e3), (1e-8, 1.0)],
        "stamp": [(3.6e12, 1.7e18)],
    }[form]:
        a = call(level + unit * s)
        e, o = a[SL], base[SL]
        mid = s.mean()
        centre = level + unit * mid
        tol = 1e-9 if form == "unit" else 1e-6
        assert (e.psi * unit, e.std_error * unit) == pytest.approx((o.psi, o.std_error), rel=tol)
        np.testing.assert_allclose(
            e.influence_curve * unit, o.influence_curve, atol=tol * o.influence_curve.std()
        )
        assert (
            e.deciding_df == (o.deciding_df and pytest.approx(o.deciding_df, rel=tol))
            and e.support.label == o.support.label
        )
        line = smooth_contrast(
            a.estimates,
            lambda x, centre=centre: float(x @ [1.0, centre]),
            [IN, SL],
            n=len(s),
            cluster=rows.cluster,
            gradient=lambda x, centre=centre: np.array([1.0, centre]),
        )
        want = smooth_contrast(
            base.estimates,
            lambda x, mid=mid: float(x @ [1.0, mid]),
            [IN, SL],
            n=len(s),
            cluster=rows.cluster,
            gradient=lambda x, mid=mid: np.array([1.0, mid]),
        )
        if (form != "stamp" and unit != 1e-8) or form == "unit":
            assert (line.psi, line.std_error) == pytest.approx((want.psi, want.std_error), rel=1e-6)
        if form == "unit":
            own = a[SL].deciding[0]
            ref = base[SL].deciding[0]
            assert own.design.row_counts(own.coefficients)[0] == pytest.approx(
                ref.row_count, rel=1e-6
            )
            for label in (IN, SL):
                p, q = a[label].deciding[0], base[label].deciding[0]
                scaled = p.design.units.quadratic(p.coefficients).sum() * (
                    unit**2 if label == SL else 1.0
                )
                assert scaled == pytest.approx(
                    q.design.units.quadratic(q.coefficients).sum(), rel=1e-6
                )


@pytest.mark.parametrize("scale", ["difference", "log_ratio"])
def test_t4_rows_of_no_weight_take_no_part(scale: str, monkeypatch: pytest.MonkeyPatch) -> None:
    data = frame(pattern(1200, 0.0, 1.0))
    data["wt"] = np.where(data.index % 12 == 0, 0.0, 1.0 + data.index % 3)
    call, s, _ = held(data, scale, monkeypatch, weights="wt")
    off = data.wt.to_numpy() == 0
    base = call(s)
    for value in (0.5, 1e18, 1e200):
        a = call(np.where(off, value, s))
        for label in (RD, IN, SL):
            assert (a[label].psi, a[label].std_error) == pytest.approx(
                (base[label].psi, base[label].std_error), rel=1e-9
            )


def pair_of(data: pd.DataFrame, scale: str, monkeypatch: pytest.MonkeyPatch, **kw: Any) -> Any:
    """The assessment as a function of both scores, at one fit."""
    calls, shipped = [], ec.score_assessment
    with monkeypatch.context() as m:
        m.setattr(ec, "score_assessment", lambda *a, **k: calls.append((a, k)) or shipped(*a, **k))
        assess(data, scale, **kw)
    (fit, rows, _), options = calls[0]
    return lambda s, z: shipped(
        fit, rows, {"S": np.asarray(s, float), "Z": np.asarray(z, float)}, **options
    )


def test_t4_the_order_of_the_rows_changes_nothing_beside_rows_of_no_weight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The two scores are so close that the multiplicity of one row would set the rank."""
    d = frame(pattern(600, 0.0, 1.0), seed=0)
    d.loc[300:, "wt"] = 0
    s = 0.15 + 0.25 * d.W[:300]
    out = []
    for first in (s.idxmin(), (s - 0.15).abs().idxmin()):
        r = d.loc[[first, *d.index.drop(first)]].reset_index(drop=True)
        x = 0.15 + 0.25 * r.W
        out.append(pair_of(r, "log_ratio", monkeypatch, weights="wt")(x, x + 2e-6))
    assert out[0].span["rank"] == out[1].span["rank"]
    for one, two in zip(*(a.rows() for a in out), strict=True):
        assert (one[2].psi, one[2].plugin_std_error) == pytest.approx(
            (two[2].psi, two[2].plugin_std_error), rel=1e-4
        )


def test_t4_two_scores_that_differ_only_on_rows_of_no_weight_are_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    d = frame(pattern(600, 0.0, 1.0))
    d.loc[::10, "wt"] = 0
    with pytest.raises(DataError, match="same value"):
        pair_of(d, "difference", monkeypatch, weights="wt")(d.S, np.where(d.wt == 0, 0.5, d.S))


@pytest.mark.parametrize("which", [0, 1])
@pytest.mark.parametrize("scale", ["difference", "log_ratio"])
def test_t5_refusals_at_their_edges(
    scale: str, which: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    d = frame(pattern(600, 0.0, 1.0))
    run = pair_of(d, scale, monkeypatch)
    b = d.S.to_numpy()
    w = d.W.to_numpy()

    def call(x: np.ndarray) -> Any:
        return run(*((x, w) if which == 0 else (w, x)))

    name = "SZ"[which]
    eps = 2.0**-52
    for bad in (np.ones(600), 1.0 + 16 * eps * b):
        with pytest.raises(DataError, match=f"'{name}' is constant"):
            call(bad)

    def of(r: Any) -> Any:
        return r["calibration[S]"] if which == 0 else r.compared["calibration[Z]"]

    if scale == "difference":
        assert of(call(1.0 + 17 * eps * b)).psi * 17 * eps == pytest.approx(
            of(call(b)).psi, rel=1e-9
        )
    else:
        call(1.0 + 17 * eps * b)
    for bad in (np.nextafter(1e30, np.inf) * b, 1.99999e-30 * b):
        with pytest.raises(DataError, match=f"'{name}'.*other units"):
            call(bad)
    call(1e30 * b)
    call(2.00001e-30 * b)


def test_t6_two_scores_in_reciprocal_units(monkeypatch: pytest.MonkeyPatch) -> None:
    d = frame(pattern(1200, 0.0, 1.0)).assign(
        S=lambda x: 0.15 + 0.25 * x.W, Z=lambda x: 0.08 + 0.22 * x.W**2 + 0.02 * x.S
    )
    calls, shipped = [], ec.score_assessment
    with monkeypatch.context() as m:
        m.setattr(ec, "score_assessment", lambda *a, **k: calls.append((a, k)) or shipped(*a, **k))
        assess(d, "difference")
    (f, D, s), k = calls[0]
    base = shipped(f, D, s, **k)
    for u in (1e-10, 1e10):
        a = shipped(f, D, {"S": u * s["S"], "Z": s["Z"] / u}, **k)
        for x, y, c in (
            (a[SL], base[SL], u),
            (a.compared["calibration[Z]"], base.compared["calibration[Z]"], 1 / u),
        ):
            assert (x.psi * c, x.std_error * c) == pytest.approx((y.psi, y.std_error), rel=1e-8)


@pytest.mark.parametrize("scale", ["difference", "log_ratio"])
def test_t10_the_paired_row_of_two_small_scores(
    scale: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With opposite scores both losses are linear in the unit, so the paired row scales exactly."""
    d = frame(pattern(1200, 0.0, 1.0))
    run = pair_of(d, scale, monkeypatch)
    b = d.S.to_numpy()
    label = f"{RD}[S - Z]"
    base = run(b, -b)[label]
    for unit in (1e-8, 1e-20, 1e-29):
        e = run(unit * b, -unit * b)[label]
        assert e.psi / unit == pytest.approx(base.psi, rel=1e-6)
        assert e.std_error / unit == pytest.approx(base.std_error, rel=1e-6)
        assert e.deciding[0].row_count == pytest.approx(base.deciding[0].row_count, rel=1e-4)
        size = [
            p.design.units.quadratic(p.coefficients).sum()
            for p in (e.deciding[0], base.deciding[0])
        ]
        assert size[0] / unit**2 == pytest.approx(size[1], rel=1e-6)
        assert e.support.label == base.support.label


@pytest.mark.parametrize("shift,seed", [(1e-5, 21), (1e-5, 26), (3e-6, 7), (1e-4, 0), (1e-5, 42)])
def test_t11_a_rank_that_moves_between_rounds_settles(
    shift: float, seed: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two scores a constant apart: one direction is as thin as the cut, and beta moves it across."""
    d = frame(pattern(240, 0.0, 1.0), seed=seed)
    s = 0.15 + 0.25 * d.W
    a = pair_of(d.assign(S=s), "log_ratio", monkeypatch, cross_fit=True, n_folds=10)(s, s + shift)
    assert a.status == a.compared.status == "supported" and a.span["out_of_span"] < 1e-8


@pytest.mark.parametrize("z", [lambda b: 1.0 - b, lambda b: 0.3 * b + 0.1])
def test_t12_scores_that_carry_the_same_information_share_one_span(
    z: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two binary scores of one split: every column is a function of the arm and the cell."""
    d = frame(pattern(600, 0.0, 1.0))
    b = d.S.to_numpy()
    run = pair_of(d, "log_ratio", monkeypatch)
    a = run(b, z(b))
    assert a.span["rank"] == 4 and a.span["reduced"] == 0

    def line(r: Any, x: np.ndarray) -> np.ndarray:
        return r["calibration[(intercept)]"].psi + r[f"calibration[{r.column}]"].psi * x

    assert line(a, b) == pytest.approx(line(a.compared, z(b)), abs=1e-8)


@pytest.mark.parametrize("unit", [1e-12, 1e12])
def test_t13_a_score_in_another_unit_leaves_the_rows_of_the_other_alone(
    unit: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On the difference scale S in any unit gives Z the same three rows."""
    d = frame(pattern(1200, 0.0, 1.0))
    w = d.W.to_numpy()
    z = 0.08 + 0.22 * w**2
    run = pair_of(d, "difference", monkeypatch)
    base, a = run(0.15 + 0.25 * w, z).compared, run(unit * (0.15 + 0.25 * w), z).compared
    for label, e in a.estimates.items():
        o = base[label]
        # The leverage of the plug-in terms is joint, so the error may move a little.
        assert e.psi == pytest.approx(o.psi, rel=1e-8) and e.plugin_std_error == pytest.approx(
            o.plugin_std_error, rel=1e-3
        )
        assert (e.inference, e.support.label) == (o.inference, o.support.label)
        assert e.deciding[0].row_count == pytest.approx(o.deciding[0].row_count, rel=0.01)


@pytest.mark.parametrize("seed", [76, 161])
def test_t13_an_interval_is_not_withheld_for_the_size_of_the_other_score(
    seed: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    d = frame(pattern(240, 0.0, 1.0), seed=seed)
    w = d.W
    s = 0.15 + 0.25 * w
    z = 0.08 + 0.22 * w**2 + 0.02 * d.S
    run = pair_of(d.assign(S=s), "log_ratio", monkeypatch, cross_fit=True, n_folds=10)
    assert (
        run(s, z).compared[RD].supplies_inference
        and run(1e4 * s, z / 1e4).compared[RD].supplies_inference
    )


def split_design(x: np.ndarray) -> Any:
    w, arm = np.asarray(x)[:, :1], np.asarray(x)[:, 1:]
    split = (abs(w) > 0.5) * 1.0
    return np.column_stack([w, split, arm, arm * split])


RIGHT = make_pipeline(FunctionTransformer(split_design), LogisticRegression(C=1e3, max_iter=500))


def near(
    kind: str, learner: Any, n: int, seed: int, scale: str, monkeypatch: pytest.MonkeyPatch
) -> Any:
    """A law whose treated regression jumps at |W| = .5, and two scores that differ by eps u(W)."""
    d = frame(pattern(n, 0.0, 1.0), seed=seed)
    w = d.W.to_numpy()
    split = (abs(w) > 0.5) * 1.0
    d.Y = np.random.default_rng(700 + seed).binomial(1, 1 / (1 + np.exp(1 - 3 * split * d.A)))
    run = pair_of(d.assign(S=split), scale, monkeypatch, outcome_learner=learner)
    u = 2 * split - 1 if kind == "split" else 1 + 0.3 * w**2
    return lambda eps: run(0.15 + 0.25 * w, 0.15 + 0.25 * w + eps * u)


@pytest.mark.parametrize("scale", ["difference", "log_ratio"])
def test_t15_scores_whose_difference_the_fit_lost_are_refused(
    scale: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The regressions are right and the paired equation holds by chance, but the error would be a third of the true one."""
    call = near("split", RIGHT, 1200, 2, scale, monkeypatch)
    label = f"{RD}[S - Z]"
    with pytest.raises(DataError, match="'S' and 'Z' are too close"):
        call(1e-11)
    wide, close = call(1e-6)[label], call(1e-8)[label]
    assert close.psi * 1e2 == pytest.approx(
        wide.psi, rel=1e-3
    ) and close.std_error * 1e2 == pytest.approx(wide.std_error, rel=1e-3)


def columns(x: np.ndarray) -> Any:
    x = np.asarray(x, float)
    names, arm = x[:, :-1], x[:, -1:]
    both = np.column_stack([names, names**2])
    return np.column_stack([both, arm, arm * both])


def lost_direction(law: str, seed: int, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Two scores that differ by eps (X + size B).  The fit keeps X and drops B, and B != 0 only on rows with X = 0."""
    rng = np.random.default_rng(seed)
    n = 4000
    unit = np.arange(n) % 400
    kw = {"cross_fit": True, "n_folds": 10, "q_bounds": (-60.0, 60.0)}
    shared = law in ("cluster", "replicates")
    m, at = (400, unit) if shared else (n, np.arange(n))
    if law == "replicates":
        at = unit // 2 * 2  # two units of a stratum are alike, and share a noise of opposite signs
    loud = rng.random(m) < 0.5
    x = np.where(loud, 0.0, rng.uniform(-1, 1, m))[at]
    b = np.where(loud, rng.choice([-1.0, 1.0], m), 0.0)[at]
    size, quiet, wide = {
        "noise": (0.005, 0.001, 1.0),
        "small": (1e-6, 0.001, 1.0),
        "wrong": (0.004, 1.0, 1.0),
        "silent": (0.05, 1.0, 0.0),
        "replicates": (0.0012, 1.0, 1.0),
    }.get(law, (0.003, 1.0, 1.0))
    noise = rng.normal(size=n)
    if shared:
        noise = np.where(
            b != 0,
            rng.normal(size=m)[at] * np.where((law == "replicates") & (unit % 2 == 1), -1, 1),
            noise,
        )
    a = rng.binomial(1, 0.5, m)[at]
    y = (
        a * (0.15 + 0.1 * x + (0.5 * b if law == "wrong" else 0.0))
        + np.where(b != 0, wide, quiet) * noise
    )
    d = pd.DataFrame({"Y": y, "A": a, "W": b, "S": 0.15 + 0.25 * x, "unit": unit, "wt": 1.0})
    if law == "cluster":
        kw["cluster"] = "unit"
    if law == "replicates":
        d["stratum"] = unit % 40 // 2
        reps = pd.DataFrame(
            _jkn(unit % 40, d.stratum.to_numpy()), columns=[f"r{j}" for j in range(40)]
        )
        d = pd.concat([d, reps], axis=1)
        kw |= {"weights": "wt", "replicates": ReplicateDesign(tuple(reps), "JKn", strata="stratum")}
    fit = (
        LinearRegression()
        if law == "wrong"
        else make_pipeline(FunctionTransformer(columns), LinearRegression())
    )
    call = pair_of(d, "difference", monkeypatch, outcome_learner=fit, **kw)
    seen, shipped = [], ec._pair_lost
    monkeypatch.setattr(ec, "_pair_lost", lambda *a: seen.append(shipped(*a)) or seen[-1])
    s = d.S.to_numpy()
    return lambda eps: call(s, s + eps * (x + size * b)), seen


@pytest.mark.parametrize(
    "law, seed", [("noise", 0), ("wrong", 0), ("cluster", 2), ("replicates", 1)]
)
def test_t15_a_small_lost_part_that_carries_an_error_is_refused(
    law: str, seed: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Less than 1% of the clever covariate is lost, but it holds the noise, a bias, or an error that units share."""
    call, seen = lost_direction(law, seed, monkeypatch)
    with pytest.raises(DataError, match="too close"):
        call(1e-10)
    assert seen[-1][0] < ec._PAIR_OUTSIDE_BOUND
    call(1e-3)


def test_t15_a_lost_part_without_residuals_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """The outcome is exact where the lost direction stands, so its error reads as 0."""
    call, seen = lost_direction("silent", 0, monkeypatch)
    with pytest.raises(DataError, match="too close"):
        call(1e-11)
    assert seen[-1][1] < ec._PAIR_ERROR_BOUND


def test_t15_a_lost_part_that_changes_nothing_is_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    call, seen = lost_direction("small", 0, monkeypatch)
    label = f"{RD}[S - Z]"
    close, wide = call(1e-10)[label], call(1e-3)[label]
    assert 0 < seen[0][1] < ec._PAIR_ERROR_BOUND and close.std_error * 1e7 == pytest.approx(
        wide.std_error, rel=1e-2
    )


@pytest.mark.parametrize("scale", SCALES)
@pytest.mark.parametrize("cells", [8, 30])
def test_a_paired_row_without_design_variance_keeps_its_answer(cells: int, scale: str) -> None:
    """Identical clusters leave a standard error of 0 up to rounding, which no lost part can be read against.

    The second score is a function of the first, so the span drops a column and loses nothing."""
    if cells == 8:
        one = pd.DataFrame(
            {
                "Y": [1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0],
                "A": [0.0, 0.0, 1.0, 1.0] * 2,
                "W": [-1.0, 1.0] * 4,
                "S": [0.0] * 4 + [1.0] * 4,
            }
        )
    else:
        one = frame(pattern(cells, 0.0, 1.0), seed=5)[["Y", "A", "W", "S"]]
    d = pd.concat([one] * 80, ignore_index=True).assign(psu=np.repeat(np.arange(80), cells))
    for z in (-d.S, 0.3 * d.S + 0.1):
        found = assess(d.assign(Z=z), scale, cluster="psu")
        assert found.span["rank"] < found.span["columns"]
        assert found[f"{RISK}[S - Z]"].plugin_std_error < 1e-12
        assert found.status == "experimental"
    # A difference that the span did drop is refused all the same.
    with pytest.raises(DataError, match="too close"):
        assess(d.assign(Z=d.S + 1e-11 * d.W), scale, cluster="psu")


@pytest.mark.parametrize("scale", SCALES)
@pytest.mark.parametrize("factor", [1e3, 1e4])
def test_unequal_weights_leave_a_redundant_pair_without_design_variance(
    factor: float, scale: str
) -> None:
    """The weights magnify the rounding of the lost part, so its size cannot tell what was lost."""
    one = frame(pattern(30, 0.0, 1.0), seed=5)
    d = pd.concat([one] * 40, ignore_index=True).assign(psu=np.repeat(np.arange(40), 30))
    d = d.assign(Z=-d.S, wt=np.where(d.S == 1.0, 1.0, factor))
    assert assess(d, scale, cluster="psu", weights="wt").status == "experimental"


@pytest.mark.parametrize(
    "scale, first, rank",
    [("difference", "W", 2), ("log_ratio", "W", 6), ("log_ratio", "S", 7)],
)
def test_the_directions_of_two_scores_are_counted_by_algebra(
    scale: str, first: str, rank: int
) -> None:
    """A score of many values with a linear copy, and one of two values beside one of many."""
    one = frame(pattern(30, 0.0, 1.0), seed=6)
    d = pd.concat([one] * 80, ignore_index=True).assign(psu=np.repeat(np.arange(80), 30))
    d = d.assign(S=d[first], Z=-d.W)
    found = assess(d, scale, cluster="psu")
    assert found.span["rank"] == rank < found.span["columns"]
    assert found.status == "experimental"


@pytest.mark.parametrize("scale", SCALES)
@pytest.mark.parametrize(
    "first, second, ranks",
    [
        ([0.0, 0.5, 2.0], [0.0, -0.5, -2.0], (2, 5)),
        ([0.0, 0.5, 2.0, 2.0], [1.0, 0.0, 0.0, 3.0], (3, 7)),
    ],
)
def test_a_pair_of_few_values_without_design_variance_keeps_its_row(
    first: list[float], second: list[float], ranks: tuple[int, int], scale: str
) -> None:
    """The arms of each column differ by a linear function, so few cells hold fewer directions."""
    one = frame(pattern(48, *first), z=pattern(48, *second), seed=6)
    d = pd.concat([one] * 40, ignore_index=True).assign(psu=np.repeat(np.arange(40), 48))
    found = assess(d, scale, cluster="psu", weights="wt")
    assert found.span["rank"] == ranks[scale == "log_ratio"]
    assert found.status == "experimental"


def test_rounding_in_the_standard_error_does_not_refuse_a_linear_pair() -> None:
    """The log-ratio rounds leave a standard error above 16 roundings, so its size depends on the row order."""
    one = frame(pattern(40, *(np.array([-9.0, -3.0, 3.0, 7.0]) / 8)), seed=14)
    d = pd.concat([one] * 40, ignore_index=True).assign(psu=np.repeat(np.arange(40), 40))
    d = d.assign(Z=d.S + 0.25)
    for order in range(4):
        rows = d.sample(frac=1, random_state=order).reset_index(drop=True)
        assert assess(rows, "log_ratio", cluster="psu").status == "experimental"


def balanced(copies: int) -> tuple[np.ndarray, ...]:
    """Score, arm, a sign that lives where the score is 0, and the sign of the noise."""
    s, a, b, r = np.tile(np.indices((2, 2, 2, 2)).reshape(4, -1), copies).astype(float)
    return s, a, (2 * b - 1) * (1 - s), 2 * r - 1


@pytest.mark.parametrize("scale", SCALES)
@pytest.mark.parametrize("form", ["apart", "close"])
def test_a_real_difference_that_was_lost_without_design_variance_is_refused(
    form: str, scale: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Less than 1% of the clever covariate is lost, and no standard error can judge it.

    One second score is far from the first and not quite linear in it.  The other is linear up to
    rounding, but so close that the rounding is a part of the difference."""
    s, a, b, r = balanced(40)
    y = 0.5 + 0.1 * (2 * a - 1) * b + 0.05 * r
    d = pd.DataFrame({"Y": y, "A": a, "W": b, "S": s, "psu": np.arange(s.size) // 16})
    seen, shipped = [], ec._pair_lost
    monkeypatch.setattr(ec, "_pair_lost", lambda *x: seen.append(shipped(*x)) or seen[-1])
    if form == "close":
        s = s + 1.0
        z = s + 1e-12 * s + 2e-15 * b
    else:
        z = -s + 1e-11 * b
    with pytest.raises(DataError, match="too close"):
        assess(d.assign(S=s, Z=z), scale, cluster="psu", q_bounds=(0.0, 1.0))
    assert seen[0][0] < ec._PAIR_OUTSIDE_BOUND


def test_a_small_design_variance_above_rounding_still_judges_the_lost_part(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One outcome differs by 1e-8, and the lost direction does no harm, so the row is kept."""
    s, a, b, r = balanced(40)
    d = pd.DataFrame({"Y": 0.5 + 0.05 * r, "A": a, "W": b, "S": s, "psu": np.arange(s.size) // 16})
    d.loc[9, "Y"] += 1e-8
    seen, shipped = [], ec._pair_lost
    monkeypatch.setattr(
        ec, "_pair_lost", lambda *x: seen.append((x[-1], shipped(*x))) or seen[-1][1]
    )
    assess(d.assign(Z=-s + 1e-11 * b), cluster="psu", q_bounds=(0.0, 1.0))
    held, (_, error) = seen[0]
    assert not held and error < ec._PAIR_ERROR_BOUND


def test_a_tiny_lost_part_is_judged_by_its_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """The lost share is 5e-13, and the noise there is so much larger that it is the whole error."""
    s, a, b, r = balanced(80)
    s = 0.5 * s
    y = 0.5 + (2 * a - 1) * (0.5 * s + 0.15 * b) + r * np.where(s > 0, 1e-14, 0.05)
    d = pd.DataFrame({"Y": y, "A": a, "W": b, "S": s})
    gap = 0.5 + 1e-15 - 0.5
    seen, shipped = [], ec._pair_lost
    monkeypatch.setattr(ec, "_pair_lost", lambda *x: seen.append(shipped(*x)) or seen[-1])
    with pytest.raises(DataError, match="too close"):
        assess(d.assign(Z=s + 2 * s * gap + gap * 5e-13 * b), q_bounds=(0.0, 1.0))
    assert seen[0][0] < 1e-11 and seen[0][1] > 1.0


def test_two_scores_that_nearly_agree_and_differ_only_without_an_outcome_are_refused() -> None:
    d = frame(pattern(600, 0.0, 1.0)).assign(S=lambda x: 0.15 + 0.25 * x.W)
    absent = np.arange(600) % 7 == 0
    d = d.assign(D=1 - absent, Z=d.S + 1e-12 * absent * np.sign(d.W))
    d.loc[absent, "Y"] = np.nan
    with pytest.raises(DataError, match="too close"):
        assess(d, missingness="D")


def test_t16_a_fitted_curve_is_recognised_on_the_rows_that_have_a_weight() -> None:
    d = frame(pattern(500, 0.0, 1.0), seed=381)
    d.loc[::5, "wt"] = 0
    curve = 0.3 * d.W.to_numpy()
    design = PointTreatment(outcome="Y", treatment="A", adjustment=("W", "S"), weights="wt")
    effect = CausalStudy(d.assign(X=np.where(d.wt == 0, 9.0, curve)), design=design).identify(
        ConditionalContrast(Modifiers(["S"]))
    )
    effect._register_curve(curve)
    for read in (effect.assess_score, effect.targeting_curve):
        with pytest.raises(CapabilityError, match="fitted on"):
            read("X", computed_from=["W"], score_kind="external")
