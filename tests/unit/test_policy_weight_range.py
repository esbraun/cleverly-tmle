"""A dose with weight zero cannot extend the observed range or supply an atom."""

import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from cleverly.exceptions import DataError, PositivityWarning


def _excluded_doses() -> tuple[pd.DataFrame, pd.DataFrame]:
    """A sample, and the same sample with rows of weight zero whose doses lie far outside it."""
    rng = np.random.default_rng(421_001)
    n, extra = 400, 40
    w = rng.normal(size=n)
    a = 2.5 + 0.5 * w + rng.normal(size=n)
    frame = pd.DataFrame(
        {
            "W": w,
            "A": a,
            "B": 2.0 + 0.3 * a + rng.normal(size=n),
            "M": np.where(rng.random(n) < 0.3, 0.0, a),
            "F": rng.integers(0, 2, n).astype(float),
            "Y": rng.binomial(1, expit(-0.8 + 0.3 * a + 0.3 * w)),
            "wt": 1.05 + 0.3 * (np.arange(n) % 3),
        }
    )
    padding = frame.iloc[:extra].assign(wt=0.0, Y=1 - frame.Y.iloc[:extra])
    for name in ("A", "B", "M"):
        padding[name] = rng.uniform(-9.0, 14.0, extra)
    return frame, pd.concat([frame, padding], ignore_index=True)


def _fit(frame: pd.DataFrame, route: str, ratio: str = "classifier") -> Any:
    from sklearn.linear_model import LinearRegression, LogisticRegression

    from cleverly.data import CausalData
    from cleverly.estimators import TMLE
    from cleverly.interventions import JointPolicy, Scale, Shift
    from cleverly.longitudinal import LTMLE, SDR
    from cleverly.msm import MSM

    learner = LogisticRegression(C=np.inf, max_iter=5000, tol=1e-10)
    shared = {
        "outcome_learner": learner,
        "treatment_learner": learner,
        "random_state": 421,
        "simultaneous": False,
    }
    natural, up = Shift(0.0, cap=None), Shift(0.2, cap=None)
    joint = JointPolicy("up", components={"A": up}, policy_kind="known")

    if route.startswith("curve"):
        from cleverly.estimators.dose_response import DoseResponse, DoseResponseTMLE

        return DoseResponseTMLE(
            DoseResponse.spanning((1.5, 3.5), 3, fractions=(0.3,)),
            outcome_learner=learner,
            treatment_learner=learner,
            random_state=421,
            cross_fit=False,
        ).fit(
            frame,
            outcome="Y",
            treatment="A",
            covariates=["W", "F"],
            weights="wt",
            strata=["F"] if route == "curve_strata" else None,
        )
    if route in ("LTMLE", "SDR", "panel"):
        first: Any = (["F", "A"]) if route == "panel" else "A"
        same: Any = JointPolicy("same", components={}, policy_kind="known")
        plans = (
            {"same": [same, natural], "up": [joint, up]}
            if route == "panel"
            else {"same": natural, "up": up}
        )
        return (SDR if route == "SDR" else LTMLE)(
            plans,
            reference="same",
            pseudo_learner=LinearRegression(),
            n_folds=1,
            ratio=ratio,
            **shared,
        ).fit(
            frame,
            outcome="Y",
            treatment=[first, "B"],
            baseline=["W"],
            time_varying=[[], []],
            continuous_treatment=["A", "B"],
            weights="wt",
        )
    declared: dict[str, Any] = {"treatment": "M" if route == "atoms" else "A"}
    if route == "joint":
        declared = {"treatment": ["F", "A"], "continuous_treatment": ["A"]}
    else:
        declared["treatment_kind"] = "continuous"
    policies = {"atoms": [Scale(1.1, cap=None)], "joint": [joint]}.get(route, [up])
    target: dict[str, Any] = (
        {"msm": MSM.linear(doses=(1.5, 2.5, 3.5))}
        if route == "msm"
        else {"policies": policies, "ratio": ratio}
    )
    data = CausalData.from_frame(frame, outcome="Y", covariates=["W"], weights="wt", **declared)
    atoms = {"dose_atoms": [0.0]} if route == "atoms" else {}
    return TMLE(**target, cross_fit=False, **shared).fit(data, **atoms).single()


@pytest.mark.parametrize(
    ("route", "ratio"),
    [
        (r, k)
        for r in ("policy", "atoms", "joint", "LTMLE", "SDR", "panel")
        for k in ("density", "classifier")
    ]
    + [(r, "density") for r in ("msm", "curve", "curve_strata")],
)
def test_excluded_doses_reach_no_decision_of_a_density_route(route: str, ratio: str) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        alone, padded = (_fit(frame, route, ratio) for frame in _excluded_doses())
    n = 400
    for name, expected in alone.estimates.items():
        actual = padded.estimates[name]
        assert abs(actual.psi - expected.psi) < 1e-4 * expected.std_error
        curve = np.asarray(actual.influence_curve)
        np.testing.assert_array_equal(curve[n:], 0.0)
        np.testing.assert_allclose(
            curve[:n] * n / curve.size,
            expected.influence_curve,
            rtol=0,
            atol=1e-3 * np.std(expected.influence_curve),
        )
        assert actual.inference == expected.inference


@pytest.mark.parametrize("engine", ["LTMLE", "SDR", "hazard"])
def test_excluded_rows_do_not_set_the_ratio_trim(engine: str) -> None:
    """The threshold, the estimates, the status and the shares of a trimmed fit."""
    from sklearn.linear_model import LinearRegression, LogisticRegression

    from cleverly.longitudinal import LTMLE, SDR

    rng = np.random.default_rng(432)
    n = 400
    frame = pd.DataFrame({"W": rng.normal(size=n), "wt": 1.05 + 0.3 * (np.arange(n) % 3)})
    frame["A"] = rng.binomial(1, expit(frame.W)).astype(float)
    frame["Y1"] = rng.binomial(1, expit(-1.5 + 0.3 * frame.W))
    frame["B"] = rng.binomial(1, expit(frame.W + frame.A - 0.5)).astype(float)
    frame["Y2"] = np.maximum(frame.Y1, rng.binomial(1, expit(-1.0 + 0.4 * frame.W)))
    # Excluded rows whose own histories make the received treatments unlikely.
    padding = frame.iloc[:80].assign(wt=0.0, W=3.0, A=0.0, B=0.0)
    learner = LogisticRegression(C=np.inf, max_iter=5000, tol=1e-10)
    options: dict[str, Any] = (
        {"survival_model": "hazard"}
        if engine == "hazard"
        else {"pseudo_learner": LinearRegression()}
    )
    outcome: Any = "Y2"
    if engine == "hazard":
        frame.loc[frame.Y1 == 1, "B"] = np.nan
        padding.loc[padding.Y1 == 1, "B"] = np.nan
        outcome = ["Y1", "Y2"]

    def fit(data: pd.DataFrame) -> Any:
        return (SDR if engine == "SDR" else LTMLE)(
            {"always": 1, "never": 0},
            reference="never",
            outcome_learner=learner,
            treatment_learner=learner,
            n_folds=1,
            random_state=1,
            simultaneous=False,
            ratio_trim=0.9,
            **options,
        ).fit(
            data,
            outcome=outcome,
            treatment=["A", "B"],
            baseline=["W"],
            time_varying=[[], []],
            weights="wt",
        )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        alone, padded = fit(frame), fit(pd.concat([frame, padding], ignore_index=True))
    assert alone.fits and alone.estimates.keys() == padded.estimates.keys()
    for left, right in zip(alone.fits.values(), padded.fits.values(), strict=True):
        assert left.trimmed_share > 0.0
        assert right.trim_threshold == pytest.approx(left.trim_threshold, rel=1e-7)
        assert right.trimmed_share == pytest.approx(left.trimmed_share, rel=1e-12)
    for name, expected in alone.estimates.items():
        assert padded.estimates[name].psi == pytest.approx(expected.psi, abs=1e-7)
        assert padded.estimates[name].inference == expected.inference
    shares = [r.diagnostics.support().to_frame()["share_trimmed"] for r in (alone, padded)]
    np.testing.assert_allclose(shares[1], shares[0], rtol=1e-12)


def test_excluded_extremes_do_not_hide_excursions() -> None:
    def excursions(frame: pd.DataFrame) -> set[str]:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _fit(frame, "policy")
        return {str(w.message) for w in caught if w.category is PositivityWarning}

    alone, padded = map(excursions, _excluded_doses())
    assert alone and alone == padded


@pytest.mark.parametrize("panel", [False, True])
@pytest.mark.parametrize("vector", [False, True])
@pytest.mark.parametrize("folds", [1, 5])
def test_excluded_atom_has_no_mass(panel: bool, vector: bool, folds: int) -> None:
    from cleverly.estimators import TMLE
    from cleverly.interventions import JointPolicy, Scale
    from cleverly.longitudinal import LTMLE
    from tests.dose_declarations import NeverFit

    _, frame = _excluded_doses()
    frame.loc[frame.wt == 0, "A"] = 0.0
    if folds == 5:
        # Exactly one positive row holds the atom. One training fold lacks it.
        frame.loc[0, "A"] = 0.0
    move = Scale(1.1, cap=None)
    policy = JointPolicy("up", components={"A": move}, policy_kind="known") if vector else move
    dose: Any = ["F", "A"] if vector else "A"
    options: dict[str, Any] = {
        "treatment_learner": NeverFit(),
        "outcome_learner": NeverFit(),
        "random_state": 421,
    }
    match = "training rows of outer fold" if folds == 5 else "no row at risk"
    with pytest.raises(DataError, match=match):
        if panel:
            LTMLE({"up": policy}, n_folds=folds, pseudo_learner=NeverFit(), **options).fit(
                frame,
                outcome="Y",
                treatment=[dose],
                baseline=["W"],
                time_varying=[[]],
                continuous_treatment=["A"],
                weights="wt",
                dose_atoms={"A": (0.0,)},
            )
        else:
            TMLE(policies=[policy], cross_fit=folds > 1, n_folds=max(5, folds), **options).fit(
                frame,
                outcome="Y",
                treatment=dose,
                covariates=["W"],
                weights="wt",
                dose_atoms={"A": (0.0,)} if vector else (0.0,),
                **({"continuous_treatment": ["A"]} if vector else {"treatment_kind": "continuous"}),
            )


def test_step_range_and_retention_use_the_same_fold(monkeypatch: pytest.MonkeyPatch) -> None:
    from sklearn.linear_model import LogisticRegression

    from cleverly.interventions import Shift, policy
    from cleverly.learners import Folds, density_ratio

    # Different lower edges, an atom, a zero and a row outside the risk set in each half.
    a = np.array([1.0, 2.0, -3.0, -7.0, -9.0, 4.0, 5.0, -3.0, -8.0, -10.0])
    weights = np.tile([1.0, 2.0, 1.0, -0.0, 1.0], 2)
    folds = Folds(np.repeat([0, 1], 5), 2)
    branch = policy.policy_branches(Shift(0.5, cap=None))[0][1]
    step = policy._policy_steps(
        [[branch]], lambda: pd.DataFrame(index=range(a.size)), a.size, None, a, (-3.0,)
    )
    seen = []
    original = density_ratio.fit_learner

    def record(learner: Any, design: Any, *args: Any, **kwargs: Any) -> Any:
        seen.append(design.shape[1])
        return original(learner, design, *args, **kwargs)

    def columns(dose: Any, rows: Any, fold: int, train: Any) -> Any:
        block = step(dose, rows, fold, train)
        edge = 4.0 if fold == 0 else 1.0
        np.testing.assert_array_equal(block[:, 0], dose >= edge + 0.5)
        # Only a zero-weight row varies in this second column.
        return np.column_stack([block, weights[rows] == 0])

    monkeypatch.setattr(density_ratio, "fit_learner", record)
    density_ratio.classifier_ratio(
        LogisticRegression(),
        np.zeros((a.size, 1)),
        a,
        [(1.0, a + 0.5)],
        weights,
        folds,
        evaluate_at=[a],
        fit_mask=a > -9,
        steps=columns,
        atoms=(-3.0,),
        dose_columns=(0,),
    )
    assert seen == [4, 4]  # dose, atom, first step, history


@pytest.mark.parametrize("vector", [False, True])
def test_point_preflight_counts_only_contributing_atoms(vector: bool) -> None:
    from cleverly.data import CausalData
    from cleverly.interventions import JointPolicy, Scale, policy

    _, frame = _excluded_doses()
    frame.loc[frame.wt == 0, "A"] = 0.0
    data = CausalData.from_frame(
        frame,
        outcome="Y",
        treatment=["F", "A"] if vector else "A",
        covariates=["W"],
        weights="wt",
        **({"continuous_treatment": ["A"]} if vector else {"treatment_kind": "continuous"}),
    )
    move = Scale(1.1, cap=None)
    check = policy.preflight_vector_policies if vector else policy.preflight_point_policies
    policies = [JointPolicy("up", components={"A": move}, policy_kind="known") if vector else move]
    with pytest.raises(DataError, match="dose_atoms declares"):
        check(
            policies,
            data.with_dose_declarations(dose_atoms={"A": (0.0,)} if vector else (0.0,)),
            ratio="classifier",
            density_bins=None,
        )
    # A point mass present only among excluded rows cannot trigger the converse refusal.
    check(policies, data, ratio="classifier", density_bins=None)
