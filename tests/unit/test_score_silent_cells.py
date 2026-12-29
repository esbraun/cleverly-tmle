"""The risk rows of a score assessment: their correction, and the cells no outcome informs (X336)."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly import CausalStudy, ConditionalContrast, PointTreatment, ReplicateDesign
from cleverly import _score_cells as cells
from cleverly import effect_curves as ec
from cleverly.bases import Modifiers
from cleverly.exceptions import CapabilityError, DataError
from tests.unit.test_replicate_weights import _jk1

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
    np.testing.assert_array_equal(
        part.coefficients, single[0].coefficients - single[1].coefficients
    )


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
    if unit == 1e-6:
        assert calibration == {k: v for k, v in labels.items() if k != RISK}
    # In the other units the fluctuation loses a direction, and the rows of one outcome value then
    # carry the whole variance.  That status comes first, and no interval returns.
    assert set(calibration.values()) <= {CONSTANT, FEW}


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
