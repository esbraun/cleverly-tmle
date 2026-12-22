"""The arm leverage correction and label on the compositions that skipped them (X151-F5 0.2.12).

The plans repository's ``rows/X151/fixes/F5/v0212/plan.md``, section 2.1, states the rule. A
composition whose clever covariate is an arm indicator over a propensity (a deterministic
regime) is corrected on the rows that follow it. Elsewhere (a contrast of regimes that share
rows, an incremental tilt and the other compositions, the longitudinal engines) the estimate
takes the sparse-arm label where the smallest row count among the arms its clever covariate
divides by is under the floor, so a well-supported fit is unchanged. Each check pairs a sparse
fit with a balanced one, and the mutation that returns the report unchanged (the early return
these compositions had) fails it.
"""

from __future__ import annotations

import sys
import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest

from cleverly._inference_status import ARM_SUPPORT_FLOOR, SPARSE_ARM_STATUS
from cleverly.estimators import TMLE
from cleverly.interventions import Incremental, Rule, Static
from tests.conftest import FAST_KWARGS

TMLE_MODULE = sys.modules[TMLE.__module__]


def _frame(n: int, intercept: float, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    p1 = 1.0 / (1.0 + np.exp(-(intercept + 1.0 * x)))
    a = rng.binomial(1, p1)
    return pd.DataFrame({"x": x, "a": a, "y": rng.binomial(1, 0.3 + 0.2 * a)})


def _fit(frame: pd.DataFrame, **options: Any) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted = TMLE(**{**FAST_KWARGS, **options}).fit(
            frame, outcome="y", treatment="a", covariates=["x"]
        )
    return fitted.single() if hasattr(fitted, "single") else fitted


def _dynamic(threshold: float, name: str) -> Rule:
    return Rule(lambda w: np.where(w["x"] > threshold, 1, 0), name=name, rule_kind="known")


# A regime's curve reads the bounded fitted mechanism: the calibrated variance propensity
# (X151-F18) does not apply to regimes. The arm fit it is compared with turns the calibration off
# too, so both read the same weights.
@pytest.fixture(scope="module")
def plain() -> Any:
    return _fit(_frame(400, -1.2), estimands=("ey1", "ey0", "ate"), calibrate_propensity=False)


@pytest.fixture(scope="module")
def regimes() -> Any:
    return _fit(
        _frame(400, -1.2),
        interventions=[Static(1, name="treat"), Static(0, name="ctrl"), _dynamic(0.8, "dyn")],
    )


def test_a_static_regime_takes_the_arm_means_factor_and_label(plain: Any, regimes: Any) -> None:
    arm = plain.estimates["ey1"].leverage
    regime = regimes.estimates["ey_regime[treat]"].leverage
    assert arm is not None and regime is not None
    assert regime.label_count == pytest.approx(arm.label_count, rel=1e-10)
    assert regime.multiplier == pytest.approx(arm.multiplier, rel=1e-10)
    assert regime.df == pytest.approx(arm.df, rel=1e-10)
    assert regimes.estimates["ey_regime[treat]"].inference == plain.estimates["ey1"].inference


def test_two_static_regimes_give_the_ates_factor(plain: Any) -> None:
    """Two static regimes alone target the arm columns, so their residual shares are the ATE's."""
    statics = _fit(
        _frame(400, -1.2), interventions=[Static(1, name="treat"), Static(0, name="ctrl")]
    )
    ate = plain.estimates["ate"].leverage
    contrast = statics.estimates["ate_regime[ctrl vs treat]"].leverage
    assert ate is not None and contrast is not None
    assert len(contrast.arms) == 2
    assert contrast.multiplier == pytest.approx(ate.multiplier, rel=1e-6)
    assert contrast.label_count == pytest.approx(ate.label_count, rel=1e-10)
    assert sorted(contrast.shares) == pytest.approx(sorted(ate.shares), rel=1e-6)


def test_a_dynamic_regime_reads_its_own_followers(plain: Any, regimes: Any) -> None:
    dynamic = regimes.estimates["ey_regime[dyn]"].leverage
    one, zero = plain.estimates["ey1"].leverage, plain.estimates["ey0"].leverage
    assert dynamic is not None and one is not None and zero is not None
    assert not np.isclose(dynamic.multiplier, one.multiplier, rtol=1e-4)
    assert not np.isclose(dynamic.multiplier, zero.multiplier, rtol=1e-4)
    # The mutation: the early return leaves the regime mean uncorrected.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(TMLE, "_leveraged", lambda self, estimates, *a, **k: dict(estimates))
        skipped = _fit(
            _frame(400, -1.2),
            interventions=[Static(1, name="treat"), Static(0, name="ctrl"), _dynamic(0.8, "dyn")],
        )
    assert skipped.estimates["ey_regime[dyn]"].leverage is None


def test_two_dynamic_regimes_that_share_rows_give_a_labelled_contrast() -> None:
    """A sparse treated arm (P(A = 1) about 0.08) and two rules that treat nearly everyone: the
    followers share most rows, so the contrast has no derived factor and is labelled."""
    fitted = _fit(
        _frame(300, -2.8, seed=2),
        interventions=[_dynamic(-2.5, "most"), _dynamic(-2.0, "nearly")],
    )
    contrast = fitted.estimates["ate_regime[nearly vs most]"]
    assert contrast.leverage is None
    assert contrast.inference == SPARSE_ARM_STATUS
    assert "not derived" in contrast.support.reason


def test_an_incremental_tilt_is_labelled_below_the_floor_only() -> None:
    sparse = _fit(_frame(250, -3.0, seed=1), incremental=[Incremental(2.0)])
    balanced = _fit(_frame(400, 0.0, seed=1), incremental=[Incremental(2.0)])
    assert {e.inference for e in sparse.estimates.values()} == {SPARSE_ARM_STATUS}
    assert SPARSE_ARM_STATUS not in {e.inference for e in balanced.estimates.values()}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(TMLE, "_leveraged", lambda self, estimates, *a, **k: dict(estimates))
        skipped = _fit(_frame(250, -3.0, seed=1), incremental=[Incremental(2.0)])
    assert SPARSE_ARM_STATUS not in {e.inference for e in skipped.estimates.values()}


# ------------------------------------------------- baseline strata


def _sparse_stratum(n: int = 4000, n_sparse: int = 80, seed: int = 3) -> pd.DataFrame:
    """A stratum ``S = 1`` of 80 rows, about 12 of them treated, beside a balanced ``S = 0``.

    The weights of the two strata are of one size, so a count over the whole sample stays far
    above every floor and only the count inside ``S = 1`` is under one.
    """
    rng = np.random.default_rng(seed)
    s = (np.arange(n) >= n - n_sparse).astype(int)
    x = rng.uniform(size=n)
    a = rng.binomial(1, np.where(s == 1, 0.2, 0.5))
    y = rng.binomial(1, 0.3 + 0.2 * a)
    return pd.DataFrame({"x": x, "S": s, "a": a, "y": y})


def _stratified_fit(**options: Any) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted = TMLE(**{**FAST_KWARGS, **options}).fit(
            _sparse_stratum(), outcome="y", treatment="a", covariates=["x", "S"], strata=["S"]
        )
    return fitted.single()


def _by_stratum(result: Any) -> dict[str, set[str]]:
    """The statuses of the marginal estimates and of each stratum's."""
    out: dict[str, set[str]] = {"all": set(), "S=0": set(), "S=1": set()}
    for name, estimate in result.estimates.items():
        scope = next((s for s in ("S=0", "S=1") if name.endswith(f"[{s}]")), "all")
        out[scope].add(estimate.inference)
    assert all(out.values())
    return out


def _learned_rule() -> dict[str, Any]:
    from cleverly.bases import Modifiers
    from cleverly.interventions import LearnedRule

    modifiers = Modifiers(["S"], levels={"S": (0, 1)})
    rule = LearnedRule(loss="ep", modifiers=modifiers)
    return {"learned_rule": rule, "cv_evaluation": True, "n_folds": 2}


def _msm() -> dict[str, Any]:
    from cleverly.msm import MSM

    return {"msm": MSM.linear()}


def _policy() -> dict[str, Any]:
    from cleverly.interventions import RiskRatioTilt

    return {"policies": [RiskRatioTilt(2.0, name="tilt")]}


@pytest.mark.parametrize(
    "options",
    [
        pytest.param(lambda: {"incremental": [Incremental(2.0)], "cross_fit": False}, id="ipsi"),
        pytest.param(_learned_rule, id="learned_rule"),
        pytest.param(_msm, id="msm"),
        pytest.param(_policy, id="policy"),
    ],
)
def test_a_composition_counts_each_stratums_own_rows(options: Any) -> None:
    result = _stratified_fit(**options())
    statuses = _by_stratum(result)
    assert statuses["S=1"] == {SPARSE_ARM_STATUS}
    assert SPARSE_ARM_STATUS not in statuses["all"] | statuses["S=0"]
    for name, estimate in result.estimates.items():
        if name.endswith("[S=1]"):
            assert estimate.support.label == "experimental"
            assert "on the rows of S=1" in estimate.support.reason


def test_a_static_regime_takes_the_arm_means_factor_in_every_stratum() -> None:
    """The regime that treats everyone is the treated arm, inside a stratum as on the sample."""
    arms = _stratified_fit(estimands=("ey1", "ey0", "ate"), calibrate_propensity=False)
    regimes = _stratified_fit(interventions=[Static(1, name="treat"), Static(0, name="ctrl")])
    names = {
        "ey1": "ey_regime[treat]",
        "ey0": "ey_regime[ctrl]",
        "ate": "ate_regime[ctrl vs treat]",
    }
    for suffix in ("", "[S=0]", "[S=1]"):
        for arm_name, regime_name in names.items():
            arm, regime = arms[arm_name + suffix], regimes[regime_name + suffix]
            assert regime.leverage is not None, regime_name + suffix
            assert regime.leverage.label_count == pytest.approx(arm.leverage.label_count, rel=1e-10)
            assert regime.leverage.multiplier == pytest.approx(arm.leverage.multiplier, rel=1e-6)
            assert regime.inference == arm.inference
    # The witnesses: the sparse stratum is labelled and corrected, and no other scope is.
    assert _by_stratum(regimes)["S=1"] >= {SPARSE_ARM_STATUS}
    assert regimes["ey_regime[treat][S=1]"].inference == SPARSE_ARM_STATUS
    assert regimes["ey_regime[treat][S=1]"].leverage.multiplier > 1.1
    assert SPARSE_ARM_STATUS not in _by_stratum(regimes)["all"] | _by_stratum(regimes)["S=0"]


def test_a_regime_no_row_of_a_stratum_follows_is_labelled_there() -> None:
    """An empty scope has no count to read, which must not pass for a large one."""
    frame = _sparse_stratum()
    against = frame.loc[(frame["S"] == 1) & (frame["a"] == 0), "x"].to_numpy()
    treated = frame.loc[(frame["S"] == 1) & (frame["a"] == 1), "x"].to_numpy()

    def opposite(w: Any) -> Any:
        # In S = 1 it assigns the arm each row did not take; in S = 0 it treats everyone.
        return np.where(np.isin(w["x"], treated) & ~np.isin(w["x"], against), 0, 1)

    result = _stratified_fit(
        interventions=[Static(0, name="ctrl"), Rule(opposite, name="none", rule_kind="known")]
    )
    lone = result["ey_regime[none][S=1]"]
    assert lone.inference == SPARSE_ARM_STATUS and lone.leverage is None
    assert result["ate_regime[none vs ctrl][S=1]"].inference == SPARSE_ARM_STATUS
    assert result["ey_regime[none][S=0]"].inference != SPARSE_ARM_STATUS


# ------------------------------------------------- the labelled compositions (review 1, M4)


def _composition_frame(n: int, intercept: float, seed: int = 1) -> pd.DataFrame:
    """A binary treatment with ``P(A = 1)`` set by ``intercept``, a binary modifier ``v``, a
    binary intermediate ``Z`` and a treatment-recording flag ``DeltaA`` (85% recorded)."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    v = rng.binomial(1, 0.5, n).astype(float)
    a = rng.binomial(1, 1.0 / (1.0 + np.exp(-(intercept + x))))
    z = rng.binomial(1, 0.5, n).astype(float)
    y = rng.binomial(1, 0.3 + 0.2 * a + 0.1 * z)
    return pd.DataFrame(
        {"x": x, "v": v, "a": a, "y": y, "Z": z, "DeltaA": rng.binomial(1, 0.85, n)}
    )


def _composition_fit(kind: str, frame: pd.DataFrame) -> Any:
    from sklearn.linear_model import LogisticRegression

    from cleverly.bases import Linear, Modifiers
    from cleverly.effect_modification import EffectModification
    from cleverly.interventions import LearnedRule, RiskRatioTilt
    from cleverly.msm import MSM

    options: dict[str, Any] = dict(FAST_KWARGS)
    keywords: dict[str, Any] = {"outcome": "y", "treatment": "a", "covariates": ["x", "v"]}
    if kind == "learned_rule":
        modifiers = Modifiers(["v"], levels={"v": (0.0, 1.0)})
        options["learned_rule"] = LearnedRule(loss="ep", modifiers=modifiers)
    elif kind == "policies":
        options["policies"] = [RiskRatioTilt(2.0, name="tilt")]
    elif kind == "msm":
        options["msm"] = MSM.linear()
    elif kind == "effect_modification":
        options["effect_modification"] = EffectModification(
            Linear(["v"]), Modifiers(["v"]), "difference"
        )
    elif kind == "treatment_observation":
        frame = frame.assign(a=frame["a"].where(frame["DeltaA"] == 1))
        options.update(
            missingness_learner=LogisticRegression(max_iter=1000),
            cross_fit=False,
            estimands=("ey1", "ey0", "ate"),
        )
        keywords["treatment_delta"] = "DeltaA"
    elif kind == "intermediate":
        keywords["intermediate"] = "Z"
    keep = {keywords.get("intermediate"), keywords.get("treatment_delta")}
    frame = frame.drop(columns=[c for c in ("Z", "DeltaA") if c not in keep])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted = TMLE(**options).fit(frame, **keywords)
    if kind == "intermediate":
        fitted = fitted[0.0]
    return fitted.single() if hasattr(fitted, "single") else fitted


#: Each labelled composition and the size of its balanced frame: the treatment-observation fit
#: is in sample (floor ``ARM_SUPPORT_FLOOR_IN_SAMPLE``, 160) with 15% of treatments unrecorded,
#: and its smallest arm count reads about 155 at n = 1,600 and 420 at n = 4,000.
LABELLED = {
    "learned_rule": 500,
    "policies": 500,
    "msm": 500,
    "effect_modification": 500,
    "treatment_observation": 4000,
    "intermediate": 500,
}


@pytest.mark.parametrize("kind", list(LABELLED))
def test_a_labelled_composition_is_labelled_below_the_floor_only(kind: str) -> None:
    """A sparse treated arm (P(A = 1) about 0.08) labels every estimate of the composition with
    the reason that the correction is not derived for it; a balanced fit labels none. The
    mutation that returns the report unchanged for the composition (its old early return in
    ``_leveraged``) leaves the sparse fit unlabelled and fails."""
    sparse = _composition_fit(kind, _composition_frame(300, -2.9))
    assert {e.inference for e in sparse.estimates.values()} == {SPARSE_ARM_STATUS}, kind
    assert all(e.leverage is None for e in sparse.estimates.values())
    balanced = _composition_fit(kind, _composition_frame(LABELLED[kind], 0.0))
    assert SPARSE_ARM_STATUS not in {e.inference for e in balanced.estimates.values()}, kind
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            TMLE, "_composition_labelled", lambda self, estimates, *a, **k: dict(estimates)
        )
        skipped = _composition_fit(kind, _composition_frame(300, -2.9))
    assert SPARSE_ARM_STATUS not in {e.inference for e in skipped.estimates.values()}, kind


def _hand_count(
    a: np.ndarray, w: np.ndarray, prop: Any, mechanism: Any, scope: np.ndarray, extra: Any
) -> float:
    """The smallest arm share of ``w / (g d)`` over each arm's rows in ``scope``, by hand."""
    from cleverly.inference.influence import arm_variance_share

    out = np.inf
    for arm in (0.0, 1.0):
        mask = scope & (a == arm)
        j = prop.column_for(arm)
        d: Any = 1.0 if extra is None else (extra[mask] if extra.ndim == 1 else extra[mask, j])
        out = min(out, arm_variance_share(w[mask] / (mechanism[mask, j] * d)))
    return float(out)


@pytest.mark.parametrize("kind", ["treatment_observation", "intermediate"])
def test_a_divided_composition_counts_its_own_rows_and_divisor(kind: str) -> None:
    """The two compositions with a divisor read it and their rows (review 1, M4): the count is
    the smallest arm share of w / (g d) over the arm's rows in scope, with d = P(Delta_A = 1 | W)
    on the rows with a recorded treatment, or d = P(Z = z | A, W) on the rows at Z = z. The count
    without the divisor, or over every row of the arm, differs."""
    from cleverly.estimators import _arm_leverage

    calls: list[dict[str, Any]] = []
    mechanisms: list[Any] = []
    original_count, original_base = _arm_leverage.composition_count, _arm_leverage._base_mechanism

    def base(*args: Any, **kwargs: Any) -> Any:
        mechanisms.append(original_base(*args, **kwargs))
        return mechanisms[-1]

    def count(nuisance: Any, data: Any, config: Any, **kwargs: Any) -> float:
        value = original_count(nuisance, data, config, **kwargs)
        calls.append({**kwargs, "nuisance": nuisance, "data": data, "value": value})
        calls[-1]["mechanism"] = mechanisms[-1]
        return value

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(TMLE_MODULE, "composition_count", count)
        patch.setattr(_arm_leverage, "_base_mechanism", base)
        _composition_fit(kind, _composition_frame(600, -1.0))
    assert calls
    levels = set()
    for call in calls:
        data, nuisance = call["data"], call["nuisance"]
        divisor = np.asarray(call["divisor"], dtype=float)
        rows = np.asarray(call["rows"], dtype=bool)
        a = np.nan_to_num(np.asarray(data.treatment, dtype=float), nan=-1.0)
        if kind == "treatment_observation":
            assert np.array_equal(rows, np.asarray(data.treatment_recorded, bool))
            np.testing.assert_allclose(divisor, np.asarray(nuisance.treatment_observation, float))
        else:
            # One fit per level z of Z: its rows are the rows at Z = z.
            z = np.asarray(data.intermediate, dtype=float)
            (level,) = {float(v) for v in z[rows]}
            assert np.array_equal(rows, z == level)
            levels.add(level)
        w = np.asarray(data.weights, dtype=float)
        prop, mechanism = nuisance.propensity, call["mechanism"]

        assert call["value"] == pytest.approx(
            _hand_count(a, w, prop, mechanism, rows, divisor), rel=1e-10
        )
        assert not np.isclose(
            call["value"], _hand_count(a, w, prop, mechanism, rows, None), rtol=1e-6
        )
        if kind == "intermediate":
            # Every row of the arm, at either level of Z, is not the composition's scope.
            assert not np.isclose(
                call["value"], _hand_count(a, w, prop, mechanism, a >= 0.0, divisor), rtol=1e-6
            )
    if kind == "intermediate":
        assert levels == {0.0, 1.0}


def _plain_estimate(name: str = "ey1", n: int = 40) -> Any:
    from cleverly.inference import make_estimate

    t = np.arange(n, dtype=float)
    curve = np.sin(1.3 * t) + 0.2 * np.cos(0.7 * t)
    return make_estimate(name, 0.4, curve - curve.mean(), n=n, rule_widened=False)


def test_a_composition_without_a_count_is_labelled() -> None:
    """A composition whose draw exposes no fitted arm mechanism (a Riesz representer, an unfitted
    propensity) has no count: it reads ``nan`` and is labelled with the uncorrected reason, where
    it used to read ``inf`` and pass unlabelled (review 1, S1). ``inf``, no arm in scope, is
    unchanged."""
    from types import SimpleNamespace

    from cleverly.estimators._arm_leverage import composition_count, label_sparse_arms

    riesz = SimpleNamespace(riesz=object(), propensity=None)
    assert np.isnan(composition_count(riesz, None, None))  # type: ignore[arg-type]
    report = {"ey1": _plain_estimate()}
    labelled = label_sparse_arms(report, ("ey1",), float("nan"), 20.0, None, what="rows")
    assert labelled["ey1"].inference == SPARSE_ARM_STATUS
    unread = label_sparse_arms(report, ("ey1",), float("inf"), 20.0, None, what="rows")
    assert unread["ey1"].inference == report["ey1"].inference


@pytest.mark.parametrize("draws", [(500.0, float("nan")), (float("nan"), 500.0)])
def test_a_draw_without_a_count_labels_the_report(
    monkeypatch: pytest.MonkeyPatch, draws: tuple[float, float]
) -> None:
    """Of two draws, one with a count well above the floor and one without a count, the report
    is labelled whichever comes first (review 2, m-new-1). ``min()`` keeps a ``nan`` only when
    it comes first, so the mutation that drops the guard leaves the finite-first order
    unlabelled."""
    from types import SimpleNamespace

    module = sys.modules[TMLE.__module__]
    counts = iter(draws)
    monkeypatch.setattr(module, "composition_count", lambda *args, **kwargs: next(counts))
    monkeypatch.setattr(module, "_regime_rows", lambda nuisance, data: None)
    draw = SimpleNamespace(treatment_observation=None, intermediate=None)
    report = {"ey1": _plain_estimate()}
    labelled = TMLE._composition_labelled(
        TMLE(**FAST_KWARGS),
        report,
        SimpleNamespace(strata=None, n=4),  # type: ignore[arg-type]
        SimpleNamespace(cross_fit=True),  # type: ignore[arg-type]
        [draw, draw],  # type: ignore[list-item]
        [None, None],
        None,
        None,
    )
    assert labelled["ey1"].inference == SPARSE_ARM_STATUS
    assert report["ey1"].inference != SPARSE_ARM_STATUS


@pytest.mark.parametrize("effective_n", [0.0, -1.0, float("nan")])
def test_a_history_no_row_follows_is_labelled(effective_n: float) -> None:
    """A regimen whose final-node count is 0 (no row follows it) is below the floor, and an
    undefined count is "no count"; both are labelled (review 1, S1). They used to be skipped."""
    from types import SimpleNamespace

    from cleverly.longitudinal.estimator import sparse_history_labels

    report = {"ey_regimen[never]": _plain_estimate("ey_regimen[never]")}
    followed = SimpleNamespace(effective_n=500.0)
    empty = SimpleNamespace(effective_n=effective_n)
    out = sparse_history_labels(report, [{"ey_regimen[never]": (followed, empty)}], None)
    assert out["ey_regimen[never]"].inference == SPARSE_ARM_STATUS
    kept = sparse_history_labels(report, [{"ey_regimen[never]": (followed,)}], None)
    assert kept["ey_regimen[never]"].inference == report["ey_regimen[never]"].inference


def test_a_policy_reads_only_the_arms_it_assigns() -> None:
    """A categorical policy's count reads the rows its clever covariate is nonzero on: an arm it
    never assigns (ratio 0 on that arm's rows) is out of scope (review 1, S2). A risk-ratio tilt
    of a binary treatment assigns both arms, so it reads every row."""
    from types import SimpleNamespace

    ratio = np.array([[0.0], [1.4], [0.8], [0.0], [2.0]])
    policy = SimpleNamespace(policies=SimpleNamespace(is_discrete=True, ratio=ratio), regimes=None)
    rows = TMLE_MODULE._regime_rows(policy, None)
    assert rows.tolist() == [False, True, True, False, True]
    from cleverly.interventions import RiskRatioTilt

    seen: list[Any] = []
    original = TMLE_MODULE._regime_rows

    def recording(nuisance: Any, data: Any) -> Any:
        seen.append(original(nuisance, data))
        return seen[-1]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(TMLE_MODULE, "_regime_rows", recording)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            TMLE(**FAST_KWARGS, policies=[RiskRatioTilt(2.0, name="tilt")]).fit(
                _composition_frame(300, -1.0).drop(columns=["Z", "DeltaA"]),
                outcome="y",
                treatment="a",
                covariates=["x", "v"],
            )
    assert seen and all(r is not None and r.all() for r in seen)


# ---------------------------------------------------------------------------- longitudinal


def _ltmle_fit(frame: pd.DataFrame) -> Any:
    from sklearn.linear_model import LinearRegression, LogisticRegression

    from cleverly.longitudinal import LTMLE

    estimator = LTMLE(
        {"always": 1, "never": 0},
        n_folds=1,
        random_state=3,
        g_bounds=0.001,
        outcome_learner=LinearRegression(),
        treatment_learner=LogisticRegression(max_iter=1000),
        censoring_learner=LogisticRegression(max_iter=1000),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return estimator.fit(
            frame,
            outcome="Y",
            treatment=["A1", "A2"],
            baseline=["W1", "W2"],
            time_varying=[[], ["L2"]],
            censoring=["C1", "C2"],
        )


def _longitudinal(share_treated: float | None) -> pd.DataFrame:
    from cleverly.datasets import make_longitudinal

    frame = make_longitudinal(n=500, seed=0)[0]
    if share_treated is not None:
        flip = np.random.default_rng(1).uniform(size=len(frame)) < share_treated
        for column in ("A1", "A2"):
            frame.loc[flip & frame[column].notna(), column] = 1
    return frame


def test_a_sparse_ltmle_history_is_labelled_and_a_balanced_one_is_not() -> None:
    import cleverly.longitudinal.estimator as estimator_module

    sparse = _ltmle_fit(_longitudinal(0.8))
    assert sparse.fits["never"].effective_n < ARM_SUPPORT_FLOOR < sparse.fits["always"].effective_n
    assert sparse.estimates["ey_regimen[never]"].inference == SPARSE_ARM_STATUS
    assert sparse.estimates["ate_regimen[never vs always]"].inference == SPARSE_ARM_STATUS
    assert sparse.estimates["ey_regimen[always]"].inference != SPARSE_ARM_STATUS
    balanced = _ltmle_fit(_longitudinal(None))
    assert min(fit.effective_n for fit in balanced.fits.values()) > ARM_SUPPORT_FLOOR
    assert SPARSE_ARM_STATUS not in {e.inference for e in balanced.estimates.values()}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(estimator_module, "_SPARSE_HISTORY_ENGINES", frozenset())
        skipped = _ltmle_fit(_longitudinal(0.8))
    assert skipped.estimates["ey_regimen[never]"].inference != SPARSE_ARM_STATUS


def _ipsi_fit() -> Any:
    from sklearn.linear_model import LinearRegression, LogisticRegression

    from cleverly.datasets import make_longitudinal
    from cleverly.longitudinal import IPSI

    frame = make_longitudinal(n=500, seed=0)[0]
    estimator = IPSI(
        [Incremental(1.0), Incremental(20.0)],
        n_folds=1,
        random_state=3,
        outcome_learner=LinearRegression(),
        treatment_learner=LogisticRegression(max_iter=1000),
        censoring_learner=LogisticRegression(max_iter=1000),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return estimator.fit(
            frame,
            outcome="Y",
            treatment=["A1", "A2"],
            baseline=["W1", "W2"],
            time_varying=[[], ["L2"]],
            censoring=["C1", "C2"],
        )


def test_an_ipsi_history_is_labelled_below_the_floor_only() -> None:
    """Review 1, M5: the longitudinal IPSI divides by the cumulative mechanism through its
    incremental weights, so it reads the LTMLE count (the Kish count of ``w / prod g`` times the
    shift) and takes the label below the floor. The floor is read at call time, so lifting it
    between the two regimens' counts is the nonzero witness; dropping ``"ipsi"`` from the
    engines unlabels it."""
    import cleverly.longitudinal.estimator as estimator_module
    from cleverly.estimators import _arm_leverage

    fit = _ipsi_fit()
    counts = {name: f.effective_n for name, f in fit.fits.items()}
    assert counts["odds x20"] < 200.0 < counts["natural course"]
    assert min(counts.values()) > ARM_SUPPORT_FLOOR
    assert SPARSE_ARM_STATUS not in {e.inference for e in fit.estimates.values()}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_arm_leverage, "ARM_SUPPORT_FLOOR", 200.0)
        lifted = _ipsi_fit()
        patch.setattr(estimator_module, "_SPARSE_HISTORY_ENGINES", frozenset({"tmle", "sdr"}))
        skipped = _ipsi_fit()
    assert lifted.estimates["ey_regimen[odds x20]"].inference == SPARSE_ARM_STATUS
    assert (
        lifted.estimates["ate_regimen[odds x20 vs natural course]"].inference == SPARSE_ARM_STATUS
    )
    assert lifted.estimates["ey_regimen[natural course]"].inference != SPARSE_ARM_STATUS
    assert SPARSE_ARM_STATUS not in {e.inference for e in skipped.estimates.values()}


def test_the_continuous_time_engine_is_exempt_and_reads_its_follower_floor() -> None:
    """Review 1, M5: ``ContinuousLongitudinalTMLE``'s clever covariate is a weight on each
    (unit, grid time) cell, ``1 / max(prod pi * S_c(u-), floor)``, which moves with the censoring
    survival inside a node, so no one per-regime count of ``w / prod g`` is defined. The engine
    is exempt from the label, the reference says so, and a regime with few followers already
    reads experimental through the support rule."""
    from pathlib import Path

    import cleverly.survival.longitudinal as engine
    from cleverly.survival import longitudinal_result as labels

    assert not hasattr(engine, "label_sparse_arms")
    assert not hasattr(engine, "sparse_history_labels")
    page = Path(__file__).resolve().parents[2] / "docs" / "technical-reference" / "inference.md"
    text = " ".join(page.read_text(encoding="utf-8").split())
    assert "`ContinuousLongitudinalTMLE` is exempt" in text
    reason = labels.few_followers_reason("never", labels.LONGITUDINAL_FOLLOWERS - 1, 5.0)
    support = labels.continuous_longitudinal_support(
        scale="level",
        n=labels.LONGITUDINAL_N,
        causes=2,
        cross_fitted=True,
        settings=dict(labels.LONGITUDINAL_DEFAULTS),
        event_share=0.3,
        variance_rel_sd=0.0,
        followers={"never": labels.LONGITUDINAL_FOLLOWERS - 1},
        past_cap={"never": (3, 0.0)},
        last=5.0,
        bounded_share=0.0,
        jump_bounded=False,
        visit_bounded=False,
    )
    assert reason in (support.reason or "")


def test_the_scope_sentence_names_the_continuous_treatment_exemption() -> None:
    """The non-discrete treatment is exempt (plan 2.1): no arm, so no row count for the label or
    the factor. The reference names it, so the exemption is a stated scope and not a silent skip."""
    from pathlib import Path

    page = Path(__file__).resolve().parents[2] / "docs" / "technical-reference" / "inference.md"
    text = " ".join(page.read_text(encoding="utf-8").split())
    assert (
        "A continuous treatment has no arm and no row count, so a density-ratio estimand is "
        "outside the correction's scope and is neither corrected nor labelled." in text
    )
