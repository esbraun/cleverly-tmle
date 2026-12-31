"""A working model whose rows do not identify its projection or a targeting update (X333).

The fluctuation of a rare feature can have many solutions that fit its rows equally well.  Where a
prediction reads the difference between them, the estimate depends on how the feature is coded.
The fits here are free of every other source of that dependence: the propensity is constant and the
outcome regression is least squares, whose predictions a recoding does not change.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly import effect_curves
from cleverly.bases import Linear, Modifiers
from cleverly.effect_modification import EffectModification
from cleverly.estimators import CTMLE, DRTMLE, TMLE, targeting
from cleverly.estimators._projection_rank import (
    ProjectionRows,
    refuse_unidentified_projection,
    unidentified_terms,
    unidentified_update,
)
from cleverly.exceptions import DataError, _UnidentifiedProjectionError
from cleverly.inference import BootstrapResult, run_bootstrap
from cleverly.inference.bootstrap import bootstrap_band
from cleverly.learners.crossfit import random_partition
from cleverly.msm import MSM

N = 300
CODINGS = ((0.0, 1.0), (1.0, 0.0), (37.2, 41.9))
FOLDS = [test for _, test in random_partition(N, 5, seed=0)]
TERMS = ("one", "a", "V", "a:V")


def _interaction(arm: Any, data: Any) -> np.ndarray:
    v = np.asarray(data["V"], dtype=float)
    a = np.full(v.size, float(arm)) if np.ndim(arm) == 0 else np.asarray(arm, dtype=float)
    return np.column_stack([np.ones(v.size), a, v, a * v])


def _additive(arm: Any, data: Any) -> np.ndarray:
    return _interaction(arm, data)[:, :3]


def msm(link: str = "identity", *, additive: bool = False, **settings: Any) -> dict[str, Any]:
    design, terms = (_additive, TERMS[:3]) if additive else (_interaction, TERMS)
    return {"msm": MSM(design=design, terms=terms, link=link, design_kind="known", **settings)}


def contrast(scale: str = "difference", **pair: Any) -> dict[str, Any]:
    return {
        "effect_modification": EffectModification(Linear(["V"]), Modifiers(["V"]), scale, **pair)
    }


def frame(rare: Any, *, treated: Any = None, arms: int = 2, seed: int = 0) -> pd.DataFrame:
    """``N`` rows with ``V = 1`` on the rows ``rare``, whose arms are ``treated`` when given."""
    rng = np.random.default_rng(seed)
    a = rng.integers(0, arms, N).astype(float)
    v = np.zeros(N)
    v[rare] = 1.0
    if treated is not None:
        a[rare] = treated
    w = rng.normal(size=N)
    y = 5.0 + 0.5 * w + (a == 1) * (1.0 + v) + 0.5 * v + rng.normal(size=N)
    return pd.DataFrame({"Y": y, "A": a, "V": v, "W": w})


def coded(data: pd.DataFrame, coding: tuple[float, float]) -> pd.DataFrame:
    low, high = coding
    return data.assign(V=low + (high - low) * data["V"])


def fit(data: pd.DataFrame, estimator: Any = TMLE, columns: Any = None, **settings: Any) -> Any:
    options: dict[str, Any] = {
        "outcome_learner": LinearRegression(),
        "treatment_learner": DummyClassifier(),
        "n_folds": 5,
        "random_state": 0,
        "simultaneous": False,
        "q_bounds": (0.0, 20.0),
    }
    covariates = [name for name in ("V", "W", "S", "U") if name in data]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return estimator(**(options | settings)).fit(
            data, outcome="Y", treatment="A", covariates=covariates, **(columns or {})
        )


def slope(result: Any, coding: tuple[float, float]) -> float:
    """The last coefficient, which a recoding of ``V`` only rescales, per unit of the feature."""
    return float(list(result.estimates.values())[-1].psi) * (coding[1] - coding[0])


def unchecked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(TMLE, "_preflight_projection_rank", lambda *args, **kwargs: None)


class NoFit(RegressorMixin, ClassifierMixin, BaseEstimator):
    """A learner no refusal may reach."""

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Any:
        raise AssertionError("a learner was fitted before the refusal")

    def predict(self, X: Any) -> Any:
        raise AssertionError("a learner predicted before the refusal")

    predict_proba = predict


NEVER = {"outcome_learner": NoFit(), "treatment_learner": NoFit()}


def refused(data: pd.DataFrame, match: str, **settings: Any) -> None:
    """The fit is refused at every coding, before any learner."""
    for coding in CODINGS:
        with pytest.raises(DataError, match=match):
            fit(coded(data, coding), **(NEVER | settings))


# ---- The two rules on arrays --------------------------------------------------------------------


@pytest.mark.parametrize("unit", [1e-6, 1.0, 1e6])
def test_a_gram_matrix_is_judged_free_of_the_units(unit: float) -> None:
    rng = np.random.default_rng(0)
    x = np.column_stack([np.ones(50), unit * rng.normal(size=50), unit * rng.normal(size=50)])
    assert unidentified_terms(x.T @ x) == ()
    x[:, 2] = 3.0 * x[:, 1]
    assert unidentified_terms(x.T @ x) == (1, 2)
    x[:, 2] = 0.0
    assert unidentified_terms(x.T @ x) == (2,)


def test_a_prediction_is_determined_exactly_inside_the_span() -> None:
    fitted = np.array([[1.0, 37.2, 0.0], [1.0, 37.2, 0.0]])
    inside, outside = np.array([[2.0, 74.4, 0.0]]), np.array([[1.0, 41.9, 0.0]])
    assert unidentified_update(fitted, lambda: iter([inside])) is None
    assert unidentified_update(fitted, lambda: iter([inside, outside])) == (1, (0, 1))
    assert unidentified_update(fitted, lambda: iter([np.array([[1.0, 37.2, 1e-9]])])) == (0, (2,))
    # No fitted row determines nothing, and no prediction needs nothing.
    assert unidentified_update(fitted[:0], lambda: iter([inside])) == (0, (0, 1))
    assert unidentified_update(fitted[:0], lambda: iter([inside[:0]])) is None


def test_a_row_of_weight_zero_is_not_predicted() -> None:
    from cleverly.data import CausalData

    data = frame([0, 1], treated=0.0)
    data["wt"] = np.where(data["V"] == 1.0, 0.0, 1.0)
    design = _interaction(1.0, data)
    rows = ProjectionRows(
        TERMS,
        _interaction(data["A"], data),
        np.ones(N, dtype=bool),
        ("at arm 1",),
        lambda _: (design, np.ones(N)),
        checks_projection=False,
    )
    folds = (random_partition(N, 5, seed=0),)
    names: dict[str, Any] = {"outcome": "Y", "treatment": "A", "covariates": ["V", "W"]}
    weighted = CausalData.from_frame(data, weights="wt", **names)
    refuse_unidentified_projection(rows, weighted, folds, by_fold=True)
    with pytest.raises(_UnidentifiedProjectionError):
        refuse_unidentified_projection(
            rows, CausalData.from_frame(data, **names), folds, by_fold=True
        )


@pytest.mark.parametrize("weighed", [True, False])
def test_an_arm_of_projection_weight_zero_is_not_predicted(weighed: bool) -> None:
    from cleverly.data import CausalData

    data = frame([0, 1], treated=0.0)
    rows = ProjectionRows(
        TERMS,
        _interaction(data["A"], data),
        np.ones(N, dtype=bool),
        ("at arm 1",),
        lambda _: (_interaction(1.0, data), 1.0 - weighed * data["V"].to_numpy()),
        checks_projection=False,
    )
    causal = CausalData.from_frame(data, outcome="Y", treatment="A", covariates=["V", "W"])
    folds = (random_partition(N, 5, seed=0),)
    if weighed:
        refuse_unidentified_projection(rows, causal, folds, by_fold=True)
    else:
        with pytest.raises(_UnidentifiedProjectionError):
            refuse_unidentified_projection(rows, causal, folds, by_fold=True)


# ---- R2: an update that its rows do not identify ------------------------------------------------


def one_arm_fold() -> pd.DataFrame:
    """Fold 0 holds the feature in arm 0 alone, and every other fold holds it in both."""
    rare = np.concatenate([test[:4] for test in FOLDS])
    return frame(rare, treated=np.r_[np.zeros(4), np.tile([0.0, 1.0], 8)])


@pytest.mark.parametrize("link", ["identity", "log"])
def test_a_fold_that_holds_the_feature_in_one_arm_is_refused(
    link: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = one_arm_fold()
    refused(
        data,
        r"validation fold 0 cannot update it at arm 1.*targeting_scheme='pooled'",
        targeting_scheme="fold",
        **msm(link),
    )
    # The default scheme spreads the update over the folds, and does not read the coding.
    pooled = [slope(fit(coded(data, c), **msm(link)).single(), c) for c in CODINGS]
    assert pooled == pytest.approx([pooled[0]] * 3, rel=1e-6)
    unchecked(monkeypatch)
    moved = [
        slope(fit(coded(data, c), targeting_scheme="fold", **msm(link)).single(), c)
        for c in CODINGS
    ]
    assert np.ptp(moved) > 0.01 * abs(moved[0])


def test_the_refusal_names_the_repeat() -> None:
    refused(
        one_arm_fold(), "validation fold 0 of repeat 0", targeting_scheme="fold", repeats=2, **msm()
    )


def test_an_additive_model_fits_the_same_split() -> None:
    """Without the interaction the arm-0 rows and the rest span every predicted row."""
    data, settings = one_arm_fold(), {"targeting_scheme": "fold", **msm(additive=True)}
    values = [slope(fit(coded(data, c), **settings).single(), c) for c in CODINGS]
    assert values == pytest.approx([values[0]] * 3, rel=1e-6)


@pytest.mark.parametrize("scale", ["difference", "log_ratio"])
@pytest.mark.parametrize("scheme", ["fold", "pooled"])
def test_a_third_arm_does_not_inform_a_contrast(scale: str, scheme: str) -> None:
    rare = np.concatenate([test[:3] for test in FOLDS])
    pair = contrast(scale, treatment=1.0, reference=0.0)
    every = frame(rare, treated=np.tile([0.0, 1.0, 2.0], 5), arms=3)
    fit(every, targeting_scheme=scheme, **pair)
    held = frame(rare, treated=2.0, arms=3)
    if scheme == "fold":
        # One fold alone keeps its rare rows in the third arm.
        held = frame(rare, treated=np.r_[[2.0] * 3, np.tile([0.0, 1.0, 2.0], 4)], arms=3)
    refused(held, "at the contrasted arms 1.0 and 0.0", targeting_scheme=scheme, **pair)


@pytest.mark.parametrize("estimator", [DRTMLE, CTMLE])
def test_the_other_estimators_of_a_projection_refuse_it(estimator: Any) -> None:
    pair = contrast(treatment=1.0, reference=0.0)
    if estimator is CTMLE:
        pair |= {"strategy": "oat", "oat_design": "per_arm"}
    rare = np.arange(24)
    refused(frame(rare, treated=2.0, arms=3), "at the contrasted arms", estimator=estimator, **pair)
    every = frame(rare, treated=np.tile([0.0, 1.0, 2.0], 8), arms=3)
    if estimator is DRTMLE:
        values = [slope(fit(coded(every, c), estimator, **pair).single(), c) for c in CODINGS]
        for value in values[1:]:
            assert value == pytest.approx(values[0], rel=1e-6)
    else:
        fit(every, estimator, **pair)


def with_level(data: pd.DataFrame, rare_at: float) -> pd.DataFrame:
    z = np.random.default_rng(1).integers(0, 2, N).astype(float)
    return data.assign(Z=np.where(data["V"] == 1.0, rare_at, z))


@pytest.mark.parametrize("axis", [msm(), contrast()], ids=["msm", "contrast"])
def test_the_other_level_of_an_intermediate_does_not_inform_the_effect(axis: Any) -> None:
    data = with_level(frame(np.arange(24), treated=np.tile([0.0, 1.0], 12)), 0.0)
    level = {"columns": {"intermediate": "Z"}, "intermediate_learner": LogisticRegression()}
    refused(data, "an observed outcome and Z at 1 ", **level, **axis)
    # The level that holds the rare rows is identified, and a retarget to the other one is not.
    estimator = TMLE(
        outcome_learner=LinearRegression(),
        treatment_learner=DummyClassifier(),
        intermediate_learner=LogisticRegression(),
        cross_fit=False,
        q_bounds=(0.0, 20.0),
        random_state=0,
        **axis,
    )
    from cleverly.data import CausalData

    held = CausalData.from_frame(
        data, outcome="Y", treatment="A", covariates=["V", "W"], intermediate="Z"
    )
    result = estimator.refit(held, intermediate_value=0.0)
    names = tuple(result.config.estimands)
    with pytest.raises(_UnidentifiedProjectionError, match="Z at 1 "):
        result.estimator.retarget(held, result.nuisance, estimands=names, intermediate_value=1.0)


def test_a_dose_outside_the_range_does_not_inform_the_model() -> None:
    def data(low: float) -> pd.DataFrame:
        rng = np.random.default_rng(0)
        out = frame(np.arange(40))
        dose = rng.uniform(-1.0, 1.0, N)
        dose[:40] = rng.uniform(low, low + 0.4, 40)
        return out.assign(A=dose, Y=5.0 + dose + rng.normal(size=N))

    settings = {
        **msm(doses=(-0.5, 0.5)),
        "cross_fit": False,
        "columns": {"treatment_kind": "continuous"},
    }
    with pytest.raises(DataError, match=r"cannot be updated at dose .*\['V', 'a:V'\]"):
        fit(data(0.6), **(NEVER | settings))
    fit(data(-0.2), **settings)


def test_pooled_and_in_sample_updates_need_the_feature_in_each_arm() -> None:
    rare = np.arange(20)
    refused(frame(rare, treated=0.0), "at arm 1.*Merge the rare level", **msm())
    data = frame(rare, treated=np.tile([0.0, 1.0], 10))
    data["seen"] = 1.0 - (data["V"] * data["A"])
    data.loc[data["seen"] == 0.0, "Y"] = np.nan
    missing = {"columns": {"delta": "seen"}, "missingness_learner": LogisticRegression()}
    refused(data, "at arm 1", cross_fit=False, **missing, **msm())


def test_pooled_advice_is_not_given_where_pooling_fails_too() -> None:
    data = frame(np.arange(20), treated=0.0)
    with pytest.raises(DataError) as error:
        fit(data, targeting_scheme="fold", **NEVER, **msm())
    assert "pooled" not in str(error.value)


@pytest.mark.parametrize("axis", [msm(), contrast(treatment=1.0, reference=0.0)])
def test_each_stratum_updates_from_its_own_rows(axis: Any) -> None:
    rare = np.arange(24)
    data = frame(rare, treated=np.tile([0.0, 1.0, 0.0, 1.0, 1.0, 0.0], 4), arms=3)
    data["S"] = np.arange(N) % 2
    strata = {"columns": {"strata": "S"}}
    fit(data, **strata, **axis)
    data.loc[(data["V"] == 1.0) & (data["S"] == 1), "A"] = 2.0
    refused(data, "inside baseline stratum S=1", **strata, **axis)


def test_rows_of_weight_zero_do_not_inform_an_update() -> None:
    data = frame(np.arange(24), treated=np.tile([0.0, 1.0], 12))
    data["wt"] = np.where((data["V"] == 1.0) & (data["A"] == 1.0), 0.0, 1.0)
    refused(data, "cannot be updated at arm 1", columns={"weights": "wt"}, **msm())
    # The other arm's rare rows are enough for a contrast, which both arms share.
    fit(data, columns={"weights": "wt"}, **contrast())


def test_an_arm_of_projection_weight_zero_does_not_inform_an_update() -> None:
    def weights(arm: Any, data: Any) -> np.ndarray:
        return np.ones(len(data["V"])) * (np.asarray(arm) != 2.0)

    # On this basis the third arm's rows span the other arms' predictions.
    shared: dict[str, Any] = {
        "design": lambda arm, x: _additive(arm, x)[:, [0, 2]],
        "terms": ("one", "V"),
        "design_kind": "known",
    }
    data = frame(np.arange(24), treated=2.0, arms=3)
    fit(data, msm=MSM(**shared))
    refused(data, "at arm 0", msm=MSM(**shared, weights=weights, weights_kind="known"))


# ---- R3: a projection that only rows of weight 0 identify ---------------------------------------


@pytest.mark.parametrize("link", ["identity", "log", "logit"])
@pytest.mark.parametrize("strata", [False, True])
def test_rows_of_weight_zero_do_not_identify_a_projection(link: str, strata: bool) -> None:
    rare = np.arange(24)
    data = frame(rare, treated=np.tile([0.0, 0.0, 1.0, 1.0], 6))
    if link == "logit":
        data["Y"] = (data["Y"] > data["Y"].median()).astype(float)
    data["S"] = np.arange(N) % 2
    alone = (data["V"] == 1.0) & ((data["S"] == 1) | (not strata))
    data["wt"] = np.where(alone, 0.0, 1.0)
    columns = {"weights": "wt", **({"strata": "S"} if strata else {})}
    settings = {"q_bounds": None} if link == "logit" else {}
    refused(
        data if strata else data.drop(columns="S"),
        "do not identify the terms .*S=1, so the projection" if strata else "so the projection",
        columns=columns,
        **settings,
        **msm(link),
    )


def test_a_model_collinear_on_every_row_keeps_its_own_message() -> None:
    data = frame(np.arange(24)).assign(V=lambda f: 2.0 * f["A"])
    model = MSM(
        design=lambda arm, x: np.column_stack([np.ones(len(x["V"])), np.ones(len(x["V"]))]),
        terms=("one", "again"),
        design_kind="known",
    )
    with pytest.raises(DataError, match="collinear across the arms"):
        fit(data, msm=model, **NEVER)


# ---- R5: the bootstrap --------------------------------------------------------------------------


def test_a_lost_replicate_is_the_same_at_every_coding() -> None:
    """With three rare rows in each arm some resamples leave a cell empty."""
    data = frame(np.arange(6), treated=np.tile([0.0, 1.0], 3))
    results = [
        fit(coded(data, c), cross_fit=False, n_bootstrap=40, **msm()).single() for c in CODINGS
    ]
    first, *others = [result.bootstrap for result in results]
    assert 0 < first.n_unidentified <= first.n_failed < 20
    draws = first.draws["msm[a:V]"]
    for coding, other in zip(CODINGS[1:], others, strict=True):
        assert (other.n_failed, other.n_unidentified) == (first.n_failed, first.n_unidentified)
        assert other.draws["msm[a:V]"] * (coding[1] - coding[0]) == pytest.approx(draws, rel=1e-6)
    summary = results[0].estimates["msm[a:V]"].bootstrap
    assert np.isfinite(summary.ci).all() and summary.withheld_reason is None
    assert "did not identify" in str(first.summary())


@pytest.mark.parametrize("scale", ["difference", "log_ratio"])
def test_a_stratum_that_loses_the_feature_counts(scale: str) -> None:
    """Each stratum holds one rare row, so most resamples leave one of them without it."""
    data = one_row_an_arm().assign(S=np.arange(N) % 2)
    settings = {"columns": {"strata": "S"}, "cross_fit": False, "n_bootstrap": 60}
    result = fit(data, **settings, **contrast(scale)).single()
    assert result.bootstrap.n_unidentified == result.bootstrap.n_failed > 30
    for estimate in result.estimates.values():
        assert np.isnan(estimate.bootstrap.ci).all()


def test_a_stratum_recovers_identified_draws_after_scaling() -> None:
    stratum = np.arange(N) % 2
    data = frame([0, 1, 2, 3]).assign(S=stratum)
    data["V"] = 100 + 20 * stratum + (1 + 0.4 * stratum) * data["V"]
    settings = {"columns": {"strata": "S"}, "cross_fit": False, "n_bootstrap": 60}
    result = fit(data, **settings, **msm(additive=True)).single()
    assert result.bootstrap.n_unidentified == result.bootstrap.n_failed == 18
    for name, estimate in result.estimates.items():
        assert np.isfinite(estimate.bootstrap.ci).all()
        assert result.contrast(lambda x: x[0], [name]).bootstrap.ci == pytest.approx(
            estimate.bootstrap.ci
        )


@pytest.mark.parametrize("axis", [msm("log"), contrast("log_ratio")], ids=["msm", "contrast"])
def test_the_coefficient_table_holds_a_withheld_interval(axis: Any) -> None:
    result = fit(one_row_an_arm(), cross_fit=False, **axis).single()
    for scale in ("link", "ratio"):
        table = result.coefficients(scale=scale)
        assert np.isfinite(table["psi"]).all() and table["std_err"].isna().any()


def one_row_an_arm() -> pd.DataFrame:
    return frame([0, 1], treated=[0.0, 1.0])


def test_the_interval_is_withheld_when_most_resamples_lose_the_feature(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The resamples without the feature and those with it in one arm count together."""
    result = fit(one_row_an_arm(), cross_fit=False, n_bootstrap=60, **msm()).single()
    replicates = result.bootstrap
    assert replicates.n_unidentified > 30 and replicates.n_failed == replicates.n_unidentified
    reason = f"{replicates.n_unidentified} of 60 resamples did not identify"
    for name, estimate in result.estimates.items():
        assert np.isfinite(estimate.psi)
        assert np.isnan([estimate.bootstrap.std_error, *estimate.bootstrap.ci]).all()
        assert reason in estimate.bootstrap.withheld_reason
        assert reason in estimate.bootstrap.support.reason
        assert np.isfinite(replicates.draws[name]).sum() == 60 - replicates.n_failed
    derived = result.contrast(lambda t: t[0], ["msm[a]"]).bootstrap
    assert np.isnan([derived.std_error, *derived.ci]).all()
    assert reason in derived.withheld_reason and reason in derived.support.reason
    assert reason in " ".join(str(replicates.summary()).split())
    with pytest.raises(ValueError, match="is withheld"):
        replicates.plot("msm[a]")
    with pytest.raises(DataError, match="is withheld"):
        bootstrap_band(replicates, {"msm[a]": 0.0}, {"msm[a]": 1.0}, alpha=0.05)
    # Either kind of loss alone is at most half of the resamples.
    monkeypatch.setattr("cleverly.msm._UnidentifiedProjectionError", DataError)
    apart = fit(one_row_an_arm(), cross_fit=False, n_bootstrap=60, **msm()).single().bootstrap
    assert apart.n_failed == replicates.n_failed
    assert 0 < apart.n_unidentified <= 30
    assert replicates.n_unidentified - apart.n_unidentified <= 30


@pytest.mark.parametrize(("lost", "shown"), [(100, True), (101, False)])
def test_the_line_is_half_of_the_requested_resamples(lost: int, shown: bool) -> None:
    drawn = BootstrapResult(
        {"m": np.arange(200.0 - lost)}, 200, lost, "iid", n_unidentified=lost
    ).interval("m")
    assert np.isfinite(drawn.ci).all() == shown == np.isfinite(drawn.std_error)
    assert (drawn.withheld_reason is None) is shown


def refit_failing(errors: list[Exception | None]) -> Callable[[Any], Any]:
    pending = iter(errors)

    def refit(sample: Any) -> dict[str, tuple[float, float]]:
        del sample
        error = next(pending)
        if error is not None:
            raise error
        return {"m": (1.0, 1.0)}

    return refit


def replicated(errors: list[Exception | None]) -> BootstrapResult:
    from cleverly.data import CausalData

    data = CausalData.from_frame(frame([]), outcome="Y", treatment="A", covariates=["W"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run_bootstrap(data, refit_failing(errors), n_replicates=len(errors), random_state=0)


def test_other_failures_do_not_count_toward_the_line() -> None:
    rank, other = _UnidentifiedProjectionError("rank"), ValueError("learner")
    result = replicated([rank, rank, other, other, other, None, None])
    assert (result.n_failed, result.n_unidentified) == (5, 2)
    assert result.withheld_reason is None


def test_losing_every_resample_names_the_cause() -> None:
    rank, other = _UnidentifiedProjectionError("rank"), ValueError("learner")
    with pytest.raises(RuntimeError, match="no resample identified the working model's terms"):
        replicated([rank] * 3)
    with pytest.raises(RuntimeError, match="The rows of 1 of them did not identify"):
        replicated([rank, other, other])
    with pytest.raises(RuntimeError, match=r"too unstable to bootstrap\. Check"):
        replicated([other] * 3)


# ---- R6: when the log-ratio alternation stops ----------------------------------------------------


UNITS = ((0.0, 1.0), (0.0, 50_000.0), (0.0, 250_000.0))


def coefficient_shift(designs: Any, old: np.ndarray, new: np.ndarray) -> float:
    """The shift on the coefficients, which reads the units of the basis."""
    del designs
    return float(np.max(np.abs(new - old)) / (1.0 + np.max(np.abs(old))))


@pytest.mark.parametrize("route", ["pooled", "fold", "strata"])
def test_the_log_ratio_loop_stops_at_the_same_round_in_every_unit(
    route: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    rare = np.concatenate([test[:2] for test in FOLDS])
    data = frame(rare, treated=np.tile([0.0, 1.0], 5))
    settings = contrast("log_ratio")
    if route == "strata":
        data["S"] = np.arange(N) % 2
        data.loc[data["V"] == 1.0, "S"] = np.repeat([0, 1], 5)
        settings |= {"columns": {"strata": "S"}}
    else:
        settings |= {"targeting_scheme": route}

    def slopes() -> np.ndarray:
        return np.array(
            [
                [e.psi * c[1] for name, e in fit(coded(data, c), **settings).single().estimates.items()
                 if "V" in name]
                for c in UNITS
            ]
        )  # fmt: skip

    values = slopes()
    assert values[1:] == pytest.approx(np.vstack([values[0]] * 2), rel=1e-9)
    monkeypatch.setattr(targeting, "fitted_shift", coefficient_shift)
    read = slopes()
    assert np.max(np.abs(read[1:] / read[0] - 1.0)) > 1e-9


def test_the_score_loop_stops_on_the_calibrated_scores(monkeypatch: pytest.MonkeyPatch) -> None:
    """The first round that moves the calibrated scores by at most ``tol`` is the last one."""
    data = frame(np.arange(60), treated=np.tile([0.0, 1.0], 30))
    result = fit(data, **contrast("log_ratio")).single()
    tol = result.config.targeting_spec.tol
    # A score far from 0 with a small spread: its intercept and slope are large and nearly cancel.
    score = 3.0 + 0.002 * data["W"].to_numpy()
    axis = effect_curves._axis("S", score, np.ones(N))
    rounds: list[tuple[float, float]] = []

    def spy(designs: Any, old: np.ndarray, new: np.ndarray) -> float:
        design = np.column_stack([np.ones(N), axis.z])
        own = np.max(np.abs(design @ (new - old))) / (1.0 + np.max(np.abs(design @ old)))
        read = targeting.fitted_shift(designs, old, new)
        assert read == pytest.approx(own, rel=1e-6, abs=1e-15)
        rounds.append((read, coefficient_shift(designs, axis.back @ old, axis.back @ new)))
        return read

    monkeypatch.setattr(effect_curves, "fitted_shift", spy)
    effect_curves._alternate_log_ratio(result, result.data, [axis], (1.0, 0.0))
    fitted, coefficients = np.array(rounds).T
    assert fitted[-1] <= tol and np.all(fitted[:-1] > tol)
    # The same rounds read on the coefficients would stop at another one.
    assert np.argmax(coefficients <= tol) != len(rounds) - 1 or coefficients[-1] > tol


@pytest.mark.parametrize("strata", [False, True])
def test_the_stop_does_not_read_rows_of_weight_zero(strata: bool) -> None:
    """A row of weight 0 far from the others takes no part, so no round is added for it."""
    data = frame(np.arange(60), treated=np.tile([0.0, 1.0], 30)).assign(wt=1.0)
    data["S"] = np.arange(N) % 2
    far = pd.DataFrame({"Y": 5.0, "A": [0.0, 1.0], "V": 1e6, "W": 0.0, "wt": 0.0, "S": [0, 1]})
    columns = {"weights": "wt", **({"strata": "S"} if strata else {})}
    drop = [] if strata else ["S"]
    settings = {"cross_fit": False, "columns": columns, **contrast("log_ratio")}
    alone, beside = (
        fit(x.drop(columns=drop), **settings).single()
        for x in (data, pd.concat([data, far], ignore_index=True))
    )
    near, far_off = (
        [
            [shift for _, _, shift in fluctuation.projection.trace]
            for fluctuation in result.fluctuations.values()
            if fluctuation.projection is not None
        ]
        for result in (alone, beside)
    )
    assert len(near) == (2 if strata else 1)
    for one, other in zip(near, far_off, strict=True):
        assert other == pytest.approx(one, rel=1e-3, abs=1e-12)


def test_a_refit_that_returns_text_breaks_the_contract() -> None:
    from cleverly.data import CausalData

    data = CausalData.from_frame(frame([]), outcome="Y", treatment="A", covariates=["W"])
    returned = iter(["oops", {"m": (1.0, 1.0)}, {"m": (2.0, 1.0)}])
    with pytest.raises(AttributeError):
        run_bootstrap(data, lambda _: next(returned), n_replicates=3, random_state=0)  # type: ignore[arg-type,return-value]


def test_a_part_just_past_the_line_names_its_terms() -> None:
    fitted = np.ones((30, 2))
    found = unidentified_update(fitted, lambda: iter([np.array([[1.0, 1.0000023]])]))
    assert found == (0, (0, 1))


# ---- R1: a fold without the feature has no projection of its own --------------------------------


def missing_fold() -> pd.DataFrame:
    """Fold 0 holds no row of the feature, and every other fold holds it in both arms."""
    rare = np.concatenate([test[:4] for test in FOLDS[1:]])
    return frame(rare, treated=np.tile([0.0, 1.0], 8))


def coefficients(result: Any, coding: tuple[float, float]) -> tuple[float, float]:
    """The last coefficient and its standard error, per unit of the feature."""
    last = list(result.estimates.values())[-1]
    return slope(result, coding), last.plugin_std_error * abs(coding[1] - coding[0])


def leaves_out_a_fold(data: pd.DataFrame, reason: str, **settings: Any) -> Any:
    """The fit reports the same estimate at every coding and leaves the projection out by fold."""
    reported = []
    for coding in CODINGS:
        result = fit(coded(data, coding), **({"targeting_scheme": "fold"} | settings)).single()
        assert result.estimates and not result.cv_targeting.fold_evaluated
        assert not result.cv_targeting.fold_estimates and not result.cv_targeting.variance
        reported.append(coefficients(result, coding))
    assert np.array(reported) == pytest.approx(np.tile(reported[0], (3, 1)), rel=1e-6)
    assert np.isfinite(reported).all()
    with pytest.warns(UserWarning, match=f"omitted from the fold-evaluated report: .*{reason}"):
        # ``fit`` silences warnings, so the report is built again on the stored nuisances.
        result.estimator.retarget(
            result.data, result.nuisance, estimands=tuple(result.config.estimands)
        )
    return result


AXES = {
    "difference": contrast(),
    "log_ratio": contrast("log_ratio"),
    "identity": msm(),
    "log": msm("log"),
}
MISSING = r"\['V'\] does not vary in validation fold 0, so"


@pytest.mark.parametrize("axis", AXES.values(), ids=AXES)
def test_a_fold_without_the_feature_leaves_the_estimate(axis: Any) -> None:
    result = leaves_out_a_fold(missing_fold(), MISSING, **axis)
    projection = next(iter(result.fluctuations.values())).projection
    if projection is not None:
        # The fold's covariate reads a fitted value, and its coefficients are not unique.
        assert [np.isnan(fold.beta).all() for fold in projection.folds] == [True] + [False] * 4
        assert np.isfinite(projection.beta).all()


@pytest.mark.parametrize("axis", AXES.values(), ids=AXES)
@pytest.mark.parametrize("stopping", ["relative", "scaled_var", "sample_size"])
def test_a_fold_of_weight_zero_keeps_its_initial_fit(axis: Any, stopping: str) -> None:
    data = missing_fold().assign(wt=1.0)
    data.loc[FOLDS[1], "wt"] = 0.0
    result = leaves_out_a_fold(
        data,
        r"fold 0; validation fold 1 holds no row of positive weight, so",
        columns={"weights": "wt"},
        stopping=stopping,
        **axis,
    )
    fluctuation = next(iter(result.fluctuations.values()))
    empty = fluctuation.folds[1]
    assert not empty.epsilon.any() and empty.converged and len(empty.trace) == 1
    assert fluctuation.converged
    initial = result.nuisance.outcome
    for arm, values in initial.arms.items():
        assert np.array_equal(fluctuation.targeted.arms[arm][FOLDS[1]], values[FOLDS[1]])
    if fluctuation.projection is not None:
        assert len(fluctuation.projection.folds) == len(FOLDS)


SOLVES: dict[str, dict[str, Any]] = {
    "logistic": {},
    "linear": {"fluctuation": "linear"},
    "scaled_var": {"stopping": "scaled_var"},
    "sample_size": {"stopping": "sample_size"},
}


def _two_modifiers(arm: Any, data: Any) -> np.ndarray:
    one, a, v, av = _interaction(arm, data).T
    u = np.asarray(data["U"], dtype=float)
    return np.column_stack([one, a, v, av, u, a * u])


def _beside_a_continuous_modifier(axis: str) -> dict[str, Any]:
    if axis in ("difference", "log_ratio"):
        both = ["V", "U"]
        return {"effect_modification": EffectModification(Linear(both), Modifiers(both), axis)}
    terms = (*TERMS, "U", "a:U")
    return {"msm": MSM(design=_two_modifiers, terms=terms, link=axis, design_kind="known")}


@pytest.mark.parametrize("axis", AXES)
@pytest.mark.parametrize("settings", SOLVES.values(), ids=SOLVES)
def test_a_continuous_modifier_beside_the_feature_keeps_its_slope(
    axis: str, settings: dict[str, Any]
) -> None:
    """The dependent columns of the fold's update leave its predictions unique in floats too."""
    for seed in (4, 7):
        u = np.random.default_rng(100 + seed).normal(size=N)
        rare = np.concatenate([test[:4] for test in FOLDS[1:]])
        data = frame(rare, treated=np.tile([0.0, 1.0], 8), seed=seed).assign(U=u)
        data["Y"] += u * data["A"]
        slopes = []
        for coding in ((0.0, 1.0), (5.0, 6.0), (37.2, 41.9), (60.0, 61.0)):
            result = fit(
                coded(data, coding),
                targeting_scheme="fold",
                **settings,
                **_beside_a_continuous_modifier(axis),
            ).single()
            assert all(f.converged for f in next(iter(result.fluctuations.values())).folds)
            last = list(result.estimates.values())[-1]
            slopes.append(last.psi / last.plugin_std_error)
        assert slopes == pytest.approx([slopes[0]] * 4, abs=1e-6)


@pytest.mark.parametrize("axis", AXES)
def test_a_fold_that_barely_identifies_its_update_solves_it(axis: str) -> None:
    """Two modifiers that nearly coincide in one fold leave a real direction, which is solved."""
    rng = np.random.default_rng(0)
    data = frame([0]).assign(V=rng.normal(size=N), U=rng.normal(size=N))
    data.loc[FOLDS[0], "U"] = data["V"][FOLDS[0]] + 1e-5 * rng.normal(size=FOLDS[0].size)
    result = fit(data, targeting_scheme="fold", **_beside_a_continuous_modifier(axis)).single()
    assert not result.cv_targeting.fold_evaluated
    assert all(fold.converged for fold in next(iter(result.fluctuations.values())).folds)


@pytest.mark.parametrize("axis", AXES)
@pytest.mark.parametrize("settings", SOLVES.values(), ids=SOLVES)
def test_a_real_direction_beside_a_missing_feature_is_solved(
    axis: str, settings: dict[str, Any]
) -> None:
    """``U`` spreads so little in one fold that a shift nearly hides it, there with no ``V``."""
    test, z = FOLDS[0], np.random.default_rng(3).normal(size=N)
    data = frame(np.concatenate([rows[:30] for rows in FOLDS[1:]]))
    data.loc[test, "Y"] += 2.0 * z[test] * data["A"][test]
    # At the smallest spread the linear solve meets the digits that the shift costs ``U``.
    for spread in (1e-5, 1e-6, *([] if settings else [1e-9])):
        slopes = []
        for shift in (0.0, 1.0):
            narrow = data.assign(U=z + shift)
            narrow.loc[test, "U"] = shift + spread * z[test]
            result = fit(
                narrow,
                targeting_scheme="fold",
                **(settings | {"outcome_learner": DummyRegressor()}),
                **_beside_a_continuous_modifier(axis),
            ).single()
            fluctuation = next(iter(result.fluctuations.values()))
            assert fluctuation.folds[0].converged
            if axis != "log_ratio":
                # The contrast's covariate is ``(2a - 1) phi / g``, and an interaction holds it.
                a = data["A"].to_numpy()[test]
                g = result.nuisance.propensity.arm(1.0)[test]
                score = z[test] * (2.0 * a - 1.0) / np.where(a == 1.0, g, 1.0 - g)
                residual = data["Y"].to_numpy()[test] / 20.0 - fluctuation.targeted.observed[test]
                assert abs(np.mean(score * residual)) < 1e-7
            last = list(result.estimates.values())[-1]
            slopes.append(last.psi / last.plugin_std_error)
        assert slopes[1] == pytest.approx(slopes[0], abs=1e-6)


@pytest.mark.parametrize("settings", SOLVES.values(), ids=SOLVES)
def test_a_log_ratio_reads_every_direction_of_a_fold_with_the_feature(
    settings: dict[str, Any],
) -> None:
    """Every fold holds ``V``, and the coefficients of one are too close to call, not absent."""
    test, z = FOLDS[0], np.random.default_rng(3).normal(size=N)
    data = frame(np.concatenate([rows[:30] for rows in FOLDS]))
    data.loc[test, "Y"] += 2.0 * z[test] * data["A"][test]
    slopes = []
    for shift in (0.0, 1.0):
        narrow = data.assign(U=z + shift)
        narrow.loc[test, "U"] = shift + 1e-5 * z[test]
        result = fit(
            narrow,
            targeting_scheme="fold",
            **(settings | {"outcome_learner": DummyRegressor()}),
            **_beside_a_continuous_modifier("log_ratio"),
        ).single()
        assert bool(result.cv_targeting.fold_evaluated) == (shift == 0.0)
        last = list(result.estimates.values())[-1]
        slopes.append(last.psi / last.plugin_std_error)
    assert slopes[1] == pytest.approx(slopes[0], abs=1e-6)


def test_a_log_ratio_updates_every_direction_that_its_projection_reads() -> None:
    """The fold fails the rule of the coefficients and passes that of the design, by a little."""
    test, z = FOLDS[0], np.random.default_rng(3).normal(size=N)
    data = frame(np.concatenate([rows[:30] for rows in FOLDS]))
    a, v = data["A"].to_numpy()[test], data["V"].to_numpy()[test]
    plain = np.column_stack([np.ones(len(test)), a, v, a * v])
    left = z[test] - plain @ np.linalg.lstsq(plain, z[test], rcond=None)[0]
    data.loc[test, "Y"] = data["Y"].drop(test).mean() + 0.03 * left * (2.0 * a - 1.0)
    moved = []
    for shift in (0.0, 1.0):
        # Both codings hold the same rounded deviations.
        narrow = data.assign(U=z + shift)
        narrow.loc[test, "U"] = shift + ((1.0 + 1e-9 * z[test]) - 1.0)
        result = fit(
            narrow,
            targeting_scheme="fold",
            outcome_learner=DummyRegressor(),
            **_beside_a_continuous_modifier("log_ratio"),
        ).single()
        targeted = next(iter(result.fluctuations.values())).targeted
        moved.append(targeted.arms[1.0][test] - targeted.arms[0.0][test])
    # The raw solve leaves the direction out, and the difference of the arms is then constant.
    assert np.ptp(moved[0]) > 1e-3
    np.testing.assert_allclose(moved[1], moved[0], atol=1e-6)


def test_a_logit_model_reports_past_a_fold_of_weight_zero() -> None:
    rng = np.random.default_rng(0)
    data = missing_fold().assign(Y=rng.binomial(1, 0.5, N).astype(float), wt=1.0)
    data.loc[FOLDS[1], "wt"] = 0.0
    values = [
        slope(
            fit(
                coded(data, coding),
                targeting_scheme="fold",
                q_bounds=None,
                columns={"weights": "wt"},
                outcome_learner=DummyClassifier(),
                **msm("logit"),
            ).single(),
            coding,
        )
        for coding in CODINGS
    ]
    assert values == pytest.approx([values[0]] * 3, rel=1e-5)


def test_a_fold_identified_after_scaling_is_evaluated_again_on_retarget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(0)
    v = 5e3 * rng.normal(size=N)
    v[FOLDS[0]] *= 10.0
    data = frame([0]).assign(V=v)
    result = fit(data, targeting_scheme="fold", **msm(additive=True)).single()
    assert result.cv_targeting.fold_evaluated
    detailed = TMLE._retarget_detailed
    reports = []

    def capture(*args: Any, **kwargs: Any) -> Any:
        output = detailed(*args, **kwargs)
        reports.append(output[2])
        return output

    monkeypatch.setattr(TMLE, "_retarget_detailed", capture)
    with warnings.catch_warnings(record=True) as caught:
        result.estimator.retarget(
            result.data, result.nuisance, estimands=tuple(result.config.estimands)
        )
    assert reports[0].fold_estimates == result.cv_targeting.fold_estimates
    assert not any("omitted from the fold-evaluated report" in str(w.message) for w in caught)


def test_collinear_terms_are_named_together() -> None:
    """Two features that coincide in one fold both vary there."""
    from cleverly.estimators._projection_rank import folds_without_projection
    from cleverly.msm import MSMSet

    rng = np.random.default_rng(0)
    design = np.column_stack([np.ones(N), rng.normal(size=(N, 2))])
    design[FOLDS[2], 2] = 2.0 * design[FOLDS[2], 1]
    model = MSMSet(
        terms=("one", "u", "v"), design=design[:, None, :], weights=np.ones((N, 1)), arms=(0.0,)
    )
    found = folds_without_projection(model, np.ones(N), FOLDS, repeat=1)
    assert found == {2: "['u', 'v'] are collinear, or nearly so, in validation fold 2 of repeat 1"}


def test_a_feature_that_varies_only_at_weight_zero_is_named_so() -> None:
    from cleverly.estimators._projection_rank import folds_without_projection
    from cleverly.msm import MSMSet

    design = np.column_stack([np.ones(N), np.arange(N) % 2])
    model = MSMSet(
        terms=("one", "u"), design=design[:, None, :], weights=np.ones((N, 1)), arms=(0.0,)
    )
    weights = np.ones(N)
    weights[FOLDS[1][design[FOLDS[1], 1] == 1.0]] = 0.0
    found = folds_without_projection(model, weights, FOLDS)
    assert found == {1: "['u'] does not vary in the rows of positive weight of validation fold 1"}


def test_one_draw_with_such_a_fold_leaves_the_combined_report_out() -> None:
    data = frame(np.arange(8))
    causes = []
    for seed in range(6):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = (
                TMLE(
                    outcome_learner=LinearRegression(),
                    treatment_learner=DummyClassifier(),
                    targeting_scheme="fold",
                    n_folds=5,
                    repeats=2,
                    q_bounds=(0.0, 20.0),
                    random_state=seed,
                    simultaneous=False,
                    **contrast(),
                )
                .fit(data, outcome="Y", treatment="A", covariates=["V", "W"])
                .single()
            )
        messages = [str(item.message) for item in caught]
        omitted = [text for text in messages if "fold-evaluated report" in text]
        causes.append(len(omitted))
        assert bool(omitted) != bool(result.cv_targeting.fold_evaluated)
        assert not any("in some cross-fitting repeats" in text for text in messages)
        assert result.estimates
    # One of the two draws alone has such a fold for some seed.
    assert 1 in causes


def test_the_warning_names_the_repeat() -> None:
    settings: dict[str, Any] = {"targeting_scheme": "fold", "repeats": 2}
    data = frame([0, 1, 2, 3], treated=[0.0, 1.0, 0.0, 1.0])
    estimator = TMLE(
        outcome_learner=LinearRegression(),
        treatment_learner=DummyClassifier(),
        q_bounds=(0.0, 20.0),
        random_state=0,
        simultaneous=False,
        **settings,
        **contrast(),
    )
    with pytest.warns(UserWarning, match="does not vary in validation fold . of repeat 1"):
        estimator.fit(data, outcome="Y", treatment="A", covariates=["V", "W"])
    slopes = [slope(fit(coded(data, c), **settings, **contrast()).single(), c) for c in CODINGS]
    assert slopes == pytest.approx([slopes[0]] * 3, rel=1e-6)


@pytest.mark.parametrize("scale", ["difference", "log_ratio"])
def test_the_one_step_estimate_does_not_read_the_fold_report(
    scale: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = {"targeting_scheme": "fold", "targeting": "one_step", **contrast(scale)}
    left_out = fit(missing_fold(), **settings).single()
    assert not left_out.cv_targeting.fold_evaluated
    if scale == "difference":
        # The report of the fold is what ended this fit.
        with monkeypatch.context() as patch:
            patch.setattr(
                "cleverly.estimators._projection_rank.unidentified_terms", lambda gram: ()
            )
            with pytest.raises(np.linalg.LinAlgError):
                fit(missing_fold(), **settings)
    monkeypatch.setattr(TMLE, "_fold_estimates", lambda *args, **kwargs: {})
    unread = fit(missing_fold(), **settings).single()
    assert [e.psi for e in unread.estimates.values()] == [
        e.psi for e in left_out.estimates.values()
    ]


@pytest.mark.parametrize("scale", ["difference", "log_ratio"])
def test_clusters_that_hold_the_feature_can_miss_a_fold(scale: str) -> None:
    # Four clusters of three rows hold the feature, so one of the five folds holds none.
    data = frame(np.arange(12), treated=np.tile([0.0, 1.0], 6)).assign(id=np.arange(N) // 3)
    leaves_out_a_fold(
        data,
        r"\['V'\] does not vary in validation fold",
        columns={"id": "id"},
        **contrast(scale),
    )


@pytest.mark.parametrize("scale", ["difference", "log_ratio"])
def test_a_controlled_direct_effect_leaves_the_fold_out(scale: str) -> None:
    from cleverly.data import CausalData

    data = missing_fold().assign(Z=np.arange(N) % 2)
    # Each other fold holds the feature at both levels of Z.
    data.loc[np.concatenate([test[:4] for test in FOLDS[1:]]), "Z"] = np.tile([0, 0, 1, 1], 4)
    reported = []
    for coding in CODINGS:
        estimator = TMLE(
            outcome_learner=LinearRegression(),
            treatment_learner=DummyClassifier(),
            intermediate_learner=DummyClassifier(),
            targeting_scheme="fold",
            n_folds=5,
            q_bounds=(0.0, 20.0),
            random_state=0,
            simultaneous=False,
            **contrast(scale),
        )
        held = CausalData.from_frame(
            coded(data, coding),
            outcome="Y",
            treatment="A",
            covariates=["V", "W"],
            intermediate="Z",
        )
        with pytest.warns(UserWarning, match=MISSING):
            result = estimator.refit(held, intermediate_value=1.0)
        assert not result.cv_targeting.fold_evaluated
        reported.append(coefficients(result, coding))
    assert np.array(reported) == pytest.approx(np.tile(reported[0], (3, 1)), rel=1e-6)


def test_a_dose_model_leaves_the_fold_out() -> None:
    rng = np.random.default_rng(0)
    data = missing_fold().assign(wt=1.0)
    # Every row of the feature received a dose inside the range the model reads.
    data["A"] = rng.uniform(-1.0, 1.0, N) * np.where(data["V"] == 1.0, 0.4, 1.0)
    data["Y"] = 5.0 + data["A"] * (1.0 + data["V"]) + rng.normal(size=N)
    data.loc[FOLDS[1], "wt"] = 0.0
    result = fit(
        data,
        targeting_scheme="fold",
        columns={"treatment_kind": "continuous", "weights": "wt"},
        **msm(doses=(-0.5, 0.5), additive=True),
    ).single()
    assert not result.cv_targeting.fold_evaluated
    assert not next(iter(result.fluctuations.values())).folds[1].epsilon.any()
    assert np.isfinite([e.psi for e in result.estimates.values()]).all()


# ---- R4: a bootstrap replicate builds no fold report --------------------------------------------


@pytest.mark.parametrize("scale", ["difference", "log_ratio"])
def test_a_replicate_with_a_singular_fold_is_kept(scale: str) -> None:
    data = frame([test[0] for test in FOLDS], treated=[0.0, 1.0, 0.0, 1.0, 0.0])
    draws = []
    for coding in CODINGS[:2]:
        settings = {"targeting_scheme": "fold", "n_bootstrap": 40, **contrast(scale)}
        result = fit(coded(data, coding), **settings).single()
        lost = result.bootstrap.n_failed
        assert lost == result.bootstrap.n_unidentified < 5
        draws.append(list(result.bootstrap.draws.values())[-1] * (coding[1] - coding[0]))
    assert draws[1] == pytest.approx(draws[0], rel=1e-6)


def test_a_replicate_builds_no_fold_report(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    build = TMLE._fold_estimates

    def counted(self: Any, *args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return build(self, *args, **kwargs)

    monkeypatch.setattr(TMLE, "_fold_estimates", counted)
    rare = np.concatenate([test[:4] for test in FOLDS])
    data = frame(rare, treated=np.tile([0.0, 1.0], 10))
    result = fit(data, targeting_scheme="fold", n_bootstrap=4, **contrast()).single()
    assert result.bootstrap.n_failed == 0
    assert len(calls) == len(FOLDS)
    assert result.cv_targeting.fold_evaluated


@pytest.mark.parametrize("scheme", ["pooled", "fold"])
def test_a_replicate_of_a_fold_evaluated_fit_reports_the_fold_average(
    scheme: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """There the fold report is the estimate, so a replicate cannot leave it out."""
    data = frame(np.arange(0, N, 2)).assign(wt=np.linspace(0.2, 2.0, N))
    settings: dict[str, Any] = {
        "estimands": ("ate",),
        "targeting_scheme": scheme,
        "cv_evaluation": True,
        "n_bootstrap": 4,
    }

    def draws() -> np.ndarray:
        result = fit(data, columns={"weights": "wt"}, **settings).single()
        return np.asarray(result.bootstrap.draws["ate"])

    skipped = draws()
    retarget = TMLE._retarget_detailed

    def reported(self: Any, *args: Any, **kwargs: Any) -> Any:
        return retarget(self, *args, **(kwargs | {"fold_report": True}))

    monkeypatch.setattr(TMLE, "_retarget_detailed", reported)
    assert np.array_equal(draws(), skipped)
